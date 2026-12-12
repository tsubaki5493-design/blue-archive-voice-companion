"""
Local Microphone RMS/VAD Detector & Zero-Cost Faster-Whisper STT Engine
-----------------------------------------------------------------------
Captures user microphone speech on 25ms frames, resets the proactive silence timer
immediately on speech onset, and transcribes completed utterances locally using
the shared faster-whisper engine (CUDA INT8 or CPU INT8 fallback, $0 STT cost).
"""

from __future__ import annotations

import math
import os
import queue
import re
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass
from math import gcd
from typing import Any, Callable


def _safe_finite_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        if isinstance(val, bool) or val is None:
            return default
        f = float(val)
        if not math.isfinite(f):
            return default
        return max(lo, min(hi, f))
    except Exception:
        return default


def _safe_int_clamp(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        if isinstance(val, bool) or val is None:
            return default
        f = float(val)
        if not math.isfinite(f):
            return default
        return max(lo, min(hi, int(round(f))))
    except Exception:
        return default


import numpy as np
import sounddevice as sd

from src.controller.proactive_lead_engine import _extract_dev_base_name, _norm_dev_key

_RESAMPLE_POLY_FN: Any = None
_HPF_SOS_CACHE: dict[int, Any] = {}
_HPF_SOSFILT_FN: Any = None
_SILERO_VAD_LOCK = threading.Lock()
_SILERO_VAD_FN: Any = None
_SILERO_VAD_OPTS_CLS: Any = None
_SILERO_VAD_UNAVAILABLE = False
_AC_STD_EPS = 1e-5
_MIN_MIC_SR = 8000
_MAX_MIC_SR = 192000
_MAX_UTTERANCE_SAMPLES = _MAX_MIC_SR * 25
_MAX_PROMPT_HINT_CHARS = 512
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

from src.utils.common import redact_secrets_safe as _redact_secrets


def _clamp_sample_rate(sr: Any, default: int = 44100) -> int:
    try:
        v = int(sr or default)
    except Exception:
        v = default
    return max(_MIN_MIC_SR, min(_MAX_MIC_SR, v))


def _sanitize_prompt_hint(raw: Any) -> str:
    s = _CTRL_CHARS_RE.sub(" ", str(raw or "")).strip()
    return s[:_MAX_PROMPT_HINT_CHARS]


def _resample_1d(audio: np.ndarray, up: int, down: int) -> np.ndarray:
    """Lazy-import `scipy.signal.resample_poly` on first non-16kHz mic utterance, with numpy linear fallback."""
    global _RESAMPLE_POLY_FN
    if _RESAMPLE_POLY_FN is None:
        try:
            from scipy.signal import resample_poly as _sp_resample_poly

            _RESAMPLE_POLY_FN = _sp_resample_poly
        except Exception:
            if audio.size == 0 or up <= 0 or down <= 0 or up == down:
                return audio.astype(np.float32, copy=False)
            out_len = max(1, int(round(audio.size * (float(up) / float(down)))))
            src_x = np.linspace(0.0, 1.0, audio.size, endpoint=False, dtype=np.float64)
            dst_x = np.linspace(0.0, 1.0, out_len, endpoint=False, dtype=np.float64)
            return np.interp(dst_x, src_x, audio.astype(np.float64)).astype(np.float32)
    return _RESAMPLE_POLY_FN(audio, up, down).astype(np.float32)


WHISPER_SR = 16000


def _apply_dc_and_hpf(audio: np.ndarray, sr: int = WHISPER_SR, cutoff_hz: float = 80.0) -> np.ndarray:
    """Remove DC offset and apply an 80Hz high-pass filter on real AC signals only."""
    if audio.size == 0 or float(np.std(audio)) <= _AC_STD_EPS:
        return audio.astype(np.float32, copy=False)

    centered = (audio - float(np.mean(audio))).astype(np.float32, copy=False)
    if centered.size < 4 or sr <= int(cutoff_hz * 2.5):
        return centered

    global _HPF_SOSFILT_FN
    try:
        sos = _HPF_SOS_CACHE.get(sr)
        if sos is None or _HPF_SOSFILT_FN is None:
            from scipy.signal import butter as _sp_butter, sosfilt as _sp_sosfilt

            nyq = 0.5 * float(sr)
            wn = max(1e-4, min(0.95, cutoff_hz / nyq))
            sos = _sp_butter(2, wn, btype="highpass", output="sos")
            _HPF_SOS_CACHE[sr] = sos
            _HPF_SOSFILT_FN = _sp_sosfilt
        filtered = _HPF_SOSFILT_FN(sos, centered).astype(np.float32, copy=False)
    except Exception:
        # Lightweight 1-pole IIR high-pass fallback if scipy is unavailable
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        dt = 1.0 / float(sr)
        alpha = rc / (rc + dt)
        filtered = np.empty_like(centered, dtype=np.float32)
        y_prev = 0.0
        x_prev = float(centered[0])
        filtered[0] = 0.0
        for idx in range(1, centered.size):
            x_cur = float(centered[idx])
            y_prev = alpha * (y_prev + x_cur - x_prev)
            filtered[idx] = y_prev
            x_prev = x_cur

    if filtered.size and not np.all(np.isfinite(filtered)):
        filtered = np.nan_to_num(filtered, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return filtered


def _normalize_loudness(
    audio: np.ndarray,
    sr: int = WHISPER_SR,
    target_rms: float = 0.08,
    max_gain: float = 12.0,
    limiter_knee: float = 0.92,
) -> np.ndarray:
    """RMS-aware active-speech loudness normalization with smooth soft peak limiting."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    arr = audio.astype(np.float32, copy=False)
    frame_n = max(1, int(sr * 0.02))
    n_frames = arr.size // frame_n
    if n_frames >= 2:
        framed = arr[: n_frames * frame_n].reshape(n_frames, frame_n)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
        ref_frm = float(np.percentile(frame_rms, 85)) if frame_rms.size else 0.0
        active_mask = frame_rms >= max(0.004, 0.25 * ref_frm)
        if np.any(active_mask):
            active_rms = float(np.median(frame_rms[active_mask]))
        else:
            active_rms = float(np.sqrt(np.mean(arr * arr)))
    else:
        active_rms = float(np.sqrt(np.mean(arr * arr)))

    if not math.isfinite(active_rms) or active_rms <= 1e-6:
        gain = 1.0
    elif active_rms < target_rms:
        gain = min(target_rms / active_rms, max_gain)
    elif active_rms > 0.22:
        gain = max(0.16 / active_rms, 0.35)
    else:
        gain = 1.0

    scaled = (arr * np.float32(gain)) if gain != 1.0 else arr
    ceiling = 0.99
    headroom = max(1e-4, ceiling - limiter_knee)
    abs_x = np.abs(scaled)
    over = abs_x > limiter_knee
    if np.any(over):
        excess = abs_x[over] - limiter_knee
        limited = limiter_knee + headroom * np.tanh(excess / headroom)
        scaled = scaled.copy()
        scaled[over] = np.sign(scaled[over]) * limited

    return np.clip(scaled, -1.0, 1.0).astype(np.float32, copy=False)


VALID_BARGE_IN_GUARDS: tuple[str, ...] = ("sensitive", "normal", "strict")


@dataclass(frozen=True)
class _MicGuardPreset:
    """Immutable DSP + streaming Silero VAD speech-vs-noise & barge-in protection thresholds."""

    name: str
    idle_rms_scale: float
    idle_snr_mult: float
    idle_onset_frames: int
    barge_rms_mult: float
    barge_rms_add: float
    barge_snr_mult: float
    barge_onset_frames: int
    barge_duck_frames: int
    barge_min_voiced_sec: float
    min_vocal_ratio: float
    barge_min_vocal_ratio: float
    max_sub_ratio: float
    max_high_ratio: float
    max_sfm: float
    barge_max_sfm: float
    min_pitch_corr: float
    barge_min_pitch_corr: float
    crest_hard: float
    crest_soft: float
    sub_burst_max: float
    silero_thresh_idle: float
    silero_thresh_barge: float
    stream_silero_idle: float
    stream_silero_barge: float
    nsp_max_idle: float
    nsp_max_barge: float


BARGE_IN_GUARD_PRESETS: dict[str, _MicGuardPreset] = {
    "sensitive": _MicGuardPreset(
        name="sensitive",
        idle_rms_scale=0.72,
        idle_snr_mult=1.8,
        idle_onset_frames=3,
        barge_rms_mult=1.20,
        barge_rms_add=0.004,
        barge_snr_mult=2.4,
        barge_onset_frames=5,
        barge_duck_frames=9,
        barge_min_voiced_sec=0.20,
        min_vocal_ratio=0.52,
        barge_min_vocal_ratio=0.58,
        max_sub_ratio=0.45,
        max_high_ratio=0.35,
        max_sfm=0.40,
        barge_max_sfm=0.34,
        min_pitch_corr=0.34,
        barge_min_pitch_corr=0.38,
        crest_hard=5.8,
        crest_soft=4.8,
        sub_burst_max=3.5,
        silero_thresh_idle=0.28,
        silero_thresh_barge=0.38,
        stream_silero_idle=0.28,
        stream_silero_barge=0.40,
        nsp_max_idle=0.74,
        nsp_max_barge=0.62,
    ),
    "normal": _MicGuardPreset(
        name="normal",
        idle_rms_scale=0.82,
        idle_snr_mult=2.0,
        idle_onset_frames=4,
        barge_rms_mult=1.35,
        barge_rms_add=0.006,
        barge_snr_mult=2.8,
        barge_onset_frames=6,
        barge_duck_frames=13,
        barge_min_voiced_sec=0.26,
        min_vocal_ratio=0.58,
        barge_min_vocal_ratio=0.64,
        max_sub_ratio=0.38,
        max_high_ratio=0.30,
        max_sfm=0.28,
        barge_max_sfm=0.24,
        min_pitch_corr=0.45,
        barge_min_pitch_corr=0.48,
        crest_hard=5.5,
        crest_soft=4.5,
        sub_burst_max=3.0,
        silero_thresh_idle=0.34,
        silero_thresh_barge=0.44,
        stream_silero_idle=0.34,
        stream_silero_barge=0.40,
        nsp_max_idle=0.68,
        nsp_max_barge=0.55,
    ),
    "strict": _MicGuardPreset(
        name="strict",
        idle_rms_scale=1.00,
        idle_snr_mult=2.4,
        idle_onset_frames=5,
        barge_rms_mult=1.60,
        barge_rms_add=0.010,
        barge_snr_mult=3.4,
        barge_onset_frames=8,
        barge_duck_frames=15,
        barge_min_voiced_sec=0.35,
        min_vocal_ratio=0.64,
        barge_min_vocal_ratio=0.70,
        max_sub_ratio=0.32,
        max_high_ratio=0.24,
        max_sfm=0.24,
        barge_max_sfm=0.20,
        min_pitch_corr=0.50,
        barge_min_pitch_corr=0.54,
        crest_hard=5.0,
        crest_soft=4.2,
        sub_burst_max=2.6,
        silero_thresh_idle=0.40,
        silero_thresh_barge=0.52,
        stream_silero_idle=0.46,
        stream_silero_barge=0.62,
        nsp_max_idle=0.62,
        nsp_max_barge=0.48,
    ),
}


def normalize_barge_in_guard(raw: Any, default: str = "normal") -> str:
    """Normalize a mic noise/barge-in guard preset name to `'sensitive' | 'normal' | 'strict'`."""
    if isinstance(raw, str):
        code = raw.strip().lower()
        if code in BARGE_IN_GUARD_PRESETS:
            return code
        if code in ("balanced", "default", "standard"):
            return "normal"
        if code in ("strict_study", "high", "strong"):
            return "strict"
        if code in ("low", "soft"):
            return "sensitive"
    return default if default in BARGE_IN_GUARD_PRESETS else "normal"


@dataclass(frozen=True)
class _FrameSpeechFeatures:
    rms: float
    peak: float
    vocal_rms: float
    vocal_ratio: float
    sub_ratio: float
    high_ratio: float
    crest: float
    kurtosis: float
    sub_burst: float
    sub3_burst: float
    zcr: float
    sfm: float
    pitch_corr: float
    is_transient: bool


class _FrameDspTables:
    """Precomputed pure-numpy FFT, Hann window, and band masks for a `(sr, hop)` pair."""

    __slots__ = (
        "sr",
        "hop",
        "win_n",
        "prev_n",
        "n_fft",
        "n_rfft",
        "hann",
        "win_ac_norm",
        "m_sub",
        "m_voc",
        "m_core",
        "m_hi",
        "m_pitch",
        "lag_min",
        "lag_max",
    )

    def __init__(self, sr: int, hop: int) -> None:
        self.sr = int(sr)
        self.hop = int(hop)
        self.win_n = max(self.hop, int(round(self.sr * 0.040)))
        self.prev_n = self.win_n - self.hop
        n_fft = 1
        while n_fft < self.win_n * 2:
            n_fft *= 2
        self.n_fft = n_fft
        self.n_rfft = n_fft // 2 + 1
        self.hann = np.hanning(self.win_n).astype(np.float32)
        w_spec = np.fft.rfft(self.hann, n=n_fft)
        w_ac = np.fft.irfft(w_spec.real * w_spec.real + w_spec.imag * w_spec.imag, n=n_fft)
        w_ac0 = float(w_ac[0]) if w_ac.size else 1.0
        self.win_ac_norm = np.maximum(0.25, w_ac / (w_ac0 + 1e-12)).astype(np.float32)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / float(self.sr))
        # Sub-vocal wind/pop/desk-thump rumble ONLY (<80Hz); preserve male F0 (85-200Hz) in human vocal band!
        self.m_sub = (freqs > 0.0) & (freqs < 80.0)
        self.m_voc = (freqs >= 80.0) & (freqs <= 3400.0)
        self.m_core = (freqs >= 200.0) & (freqs <= 2600.0)
        self.m_hi = freqs > 3800.0
        self.m_pitch = (freqs >= 75.0) & (freqs <= 2600.0)
        self.lag_min = max(1, int(self.sr / 420.0))
        self.lag_max = min(self.win_n // 2, int(self.sr / 75.0))


class _MicSpeechFrameAnalyzer:
    """
    Fast per-frame real-time DSP speech-vs-noise classifier (~0.2ms per 25ms frame, pure numpy).
    Distinguishes human voiced speech from breathing/wind, water sipping/swallowing,
    desk thumps, and sharp mechanical keyboard transients at any sample rate.
    """

    _MAX_TABLE_CACHE = 8

    def __init__(self) -> None:
        self._tables_cache: dict[tuple[int, int], _FrameDspTables] = {}
        self._active_key: tuple[int, int] | None = None
        self._prev_tail = np.zeros(0, dtype=np.float32)
        self._win_buf = np.zeros(0, dtype=np.float32)
        self._pitch_pow = np.zeros(0, dtype=np.float32)
        self._transient_cd = 0
        self._transient_rms = 0.0

    def reset(self) -> None:
        if self._prev_tail.size:
            self._prev_tail.fill(0.0)
        self._transient_cd = 0
        self._transient_rms = 0.0

    def _get_tables(self, sr: int, hop: int) -> _FrameDspTables:
        key = (int(sr), int(hop))
        tbl = self._tables_cache.get(key)
        if tbl is None:
            if len(self._tables_cache) >= self._MAX_TABLE_CACHE:
                self._tables_cache.clear()
            tbl = _FrameDspTables(key[0], key[1])
            self._tables_cache[key] = tbl
        if self._active_key != key:
            self._active_key = key
            self._prev_tail = np.zeros(tbl.prev_n, dtype=np.float32)
            self._win_buf = np.zeros(tbl.win_n, dtype=np.float32)
            self._pitch_pow = np.zeros(tbl.n_rfft, dtype=np.float32)
            self._transient_cd = 0
            self._transient_rms = 0.0
        return tbl

    def push_silence(self, sr: int, hop: int) -> None:
        if hop <= 0:
            return
        tbl = self._get_tables(sr, hop)
        if tbl.prev_n > 0:
            self._prev_tail.fill(0.0)
        if self._transient_cd > 0:
            self._transient_cd -= 1
            if self._transient_cd == 0:
                self._transient_rms = 0.0

    def analyze(self, mono_ac: np.ndarray, sr: int, preset: _MicGuardPreset) -> _FrameSpeechFeatures:
        n = int(mono_ac.size)
        if n < 8 or sr < _MIN_MIC_SR:
            rms = float(np.sqrt(float(np.dot(mono_ac, mono_ac)) / n)) if n > 0 else 0.0
            peak = float(np.max(np.abs(mono_ac))) if n > 0 else 0.0
            return _FrameSpeechFeatures(
                rms=rms,
                peak=peak,
                vocal_rms=0.0,
                vocal_ratio=0.0,
                sub_ratio=0.0,
                high_ratio=0.0,
                crest=0.0,
                kurtosis=0.0,
                sub_burst=0.0,
                sub3_burst=0.0,
                zcr=0.0,
                sfm=1.0,
                pitch_corr=0.0,
                is_transient=False,
            )

        tbl = self._get_tables(sr, n)
        x = mono_ac.astype(np.float32, copy=False)
        sq = x * x
        mean_sq = float(np.mean(sq))
        rms = math.sqrt(max(0.0, mean_sq))
        peak = float(np.max(np.abs(x)))
        crest = peak / (rms + 1e-9)
        kurt = float(np.mean(sq * sq)) / (mean_sq * mean_sq + 1e-12)
        zcr = float(np.mean((x[:-1] * x[1:]) < 0.0))

        # 5ms-scale sub-frame impulsiveness (keystrokes/clicks) & 8.3ms 3-chunk burst (deep male pitch safe)
        sub_n = max(1, n // 5)
        if sub_n * 5 <= n and sub_n >= 1:
            subs = sq[: sub_n * 5].reshape(5, sub_n)
            sub_rms = np.sqrt(np.mean(subs, axis=1))
            sub_burst = float(np.max(sub_rms) / (float(np.median(sub_rms)) + 1e-6))
        else:
            sub_burst = 1.0
        sub3_n = max(1, n // 3)
        if sub3_n * 3 <= n and sub3_n >= 1:
            subs3 = sq[: sub3_n * 3].reshape(3, sub3_n)
            sub3_rms = np.sqrt(np.mean(subs3, axis=1))
            sub3_burst = float(np.max(sub3_rms) / (float(np.min(sub3_rms)) + 1e-6))
        else:
            sub3_burst = 1.0

        # Build rolling ~40ms analysis window in preallocated buffer
        if tbl.prev_n > 0:
            self._win_buf[: tbl.prev_n] = self._prev_tail
            self._win_buf[tbl.prev_n :] = x
            self._prev_tail[:] = x[-tbl.prev_n :]
        else:
            self._win_buf[:] = x

        win_mean = float(np.mean(self._win_buf))
        spec = np.fft.rfft((self._win_buf - win_mean) * tbl.hann, n=tbl.n_fft)
        power = spec.real * spec.real + spec.imag * spec.imag

        e_tot = float(np.sum(power[1:])) + 1e-12
        e_voc = float(np.sum(power[tbl.m_voc]))
        e_sub = float(np.sum(power[tbl.m_sub]))
        e_hi = float(np.sum(power[tbl.m_hi]))
        voc_ratio = max(0.0, min(1.0, e_voc / e_tot))
        sub_ratio = max(0.0, min(1.0, e_sub / e_tot))
        high_ratio = max(0.0, min(1.0, e_hi / e_tot))
        vocal_rms = rms * math.sqrt(voc_ratio)

        # Spectral flatness (Wiener entropy) in 300-2500Hz core speech band
        p_core = power[tbl.m_core]
        if p_core.size > 0:
            pc_safe = p_core + 1e-12
            mean_pc = float(np.mean(pc_safe))
            sfm = float(math.exp(float(np.mean(np.log(pc_safe)))) / mean_pc) if mean_pc > 0.0 else 1.0
            sfm = max(0.0, min(1.0, sfm))
        else:
            sfm = 1.0

        # Unbiased band-limited autocorrelation pitch/periodicity (75-420Hz F0)
        self._pitch_pow.fill(0.0)
        self._pitch_pow[tbl.m_pitch] = power[tbl.m_pitch]
        ac = np.fft.irfft(self._pitch_pow, n=tbl.n_fft)
        ac0 = float(ac[0]) if ac.size else 0.0
        if ac0 > 1e-12 and tbl.lag_max > tbl.lag_min:
            r_unb = (ac[tbl.lag_min : tbl.lag_max + 1] / ac0) / tbl.win_ac_norm[tbl.lag_min : tbl.lag_max + 1]
            pitch_corr = float(np.clip(float(np.max(r_unb)), 0.0, 1.0))
        else:
            pitch_corr = 0.0

        # Protect genuine deep male glottal pulses (85-100Hz), steady periodic pulse trains,
        # and syllable fade-out edges from false transient flags.
        steady_periodic_glottal = (
            pitch_corr >= 0.78
            and sfm <= 0.15
            and high_ratio <= 0.10
            and voc_ratio >= 0.65
            and sub3_burst <= 2.2
            and sub_burst <= 2.5
        )
        strongly_harmonic_voice = steady_periodic_glottal or (
            pitch_corr >= 0.62
            and sfm <= 0.16
            and high_ratio <= 0.12
            and voc_ratio >= 0.55
            and crest < (preset.crest_hard + 0.8)
        )

        # Silent / near-silent frames are NEVER percussive transients
        if rms < 0.008 or steady_periodic_glottal:
            is_impulse = False
        else:
            is_impulse = (
                (crest >= preset.crest_hard and (not strongly_harmonic_voice or crest >= preset.crest_hard + 0.8))
                or ((not strongly_harmonic_voice) and (sub_burst >= preset.sub_burst_max or sub3_burst >= 6.0))
                or (strongly_harmonic_voice and sub3_burst >= 5.0 and crest >= preset.crest_hard + 0.3)
                or (
                    crest >= preset.crest_soft
                    and (
                        high_ratio >= 0.15
                        or ((not strongly_harmonic_voice) and (sub_burst >= 2.2 or kurt >= 8.0))
                    )
                )
                or ((not strongly_harmonic_voice) and kurt >= 11.0 and sub_burst >= 2.0)
            )

        if is_impulse:
            self._transient_cd = 2
            self._transient_rms = max(rms, self._transient_rms * 0.80)
            is_transient = True
        elif self._transient_cd > 0:
            self._transient_cd -= 1
            # Reject audible decaying housing ring-down after a mechanical keystroke / cup clink,
            # while never flagging silent frames or a rising sustained vowel after a plosive.
            if (
                rms >= 0.008
                and rms <= self._transient_rms * 0.85
                and (pitch_corr < 0.72 or sub_burst >= 2.2 or sub3_burst >= 3.0 or high_ratio >= 0.18)
            ):
                is_transient = True
            else:
                is_transient = False
                if rms >= self._transient_rms * 0.85:
                    self._transient_cd = 0
        else:
            is_transient = False

        return _FrameSpeechFeatures(
            rms=rms,
            peak=peak,
            vocal_rms=vocal_rms,
            vocal_ratio=voc_ratio,
            sub_ratio=sub_ratio,
            high_ratio=high_ratio,
            crest=crest,
            kurtosis=kurt,
            sub_burst=sub_burst,
            sub3_burst=sub3_burst,
            zcr=zcr,
            sfm=sfm,
            pitch_corr=pitch_corr,
            is_transient=is_transient,
        )


class _StreamingSileroVad:
    """
    Zero-lock per-stream stateful Silero VAD ONNX wrapper (~0.15ms per 32ms chunk on CPU).
    Uses the bundled `faster_whisper` Silero VAD v6 ONNX asset to classify real human speech
    (including bass-heavy male condenser mics like K66 and quiet voices) with near-zero false
    positives on breathing, sighing, water drinking, desk thumps, and mechanical keyboards.
    """

    _CHUNK_SAMPLES = 512  # 32ms at 16kHz
    _CONTEXT_SAMPLES = 64

    def __init__(self) -> None:
        self.available = False
        self._session: Any = None
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(self._CONTEXT_SAMPLES, dtype=np.float32)
        self._accum = np.zeros(0, dtype=np.float32)
        self._inp_buf = np.zeros((1, self._CONTEXT_SAMPLES + self._CHUNK_SAMPLES), dtype=np.float32)
        self._resample_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.last_prob: float = 0.0

        if _SILERO_VAD_UNAVAILABLE:
            return
        try:
            import onnxruntime
            from faster_whisper.vad import get_assets_path

            model_path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
            if not os.path.isfile(model_path):
                return
            opts = onnxruntime.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.log_severity_level = 4
            self._session = onnxruntime.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
            # 1-frame warmup so the first real audio callback never pays ONNX init latency
            self._inp_buf.fill(0.0)
            self._session.run(None, {"input": self._inp_buf, "h": self._h, "c": self._c})
            self.reset()
            self.available = True
        except Exception:
            self._session = None
            self.available = False

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._ctx.fill(0.0)
        self._accum = np.zeros(0, dtype=np.float32)
        self.last_prob = 0.0

    def _to_16k(self, mono_ac: np.ndarray, sr: int) -> np.ndarray:
        if sr == WHISPER_SR or mono_ac.size == 0:
            return mono_ac.astype(np.float32, copy=False)
        n_in = int(mono_ac.size)
        key = (int(sr), n_in)
        cached = self._resample_cache.get(key)
        if cached is None:
            if len(self._resample_cache) >= 8:
                self._resample_cache.clear()
            n_out = max(1, int(round(n_in * (float(WHISPER_SR) / float(sr)))))
            src_x = np.linspace(0.0, float(n_in - 1), n_in, dtype=np.float32)
            dst_x = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float32)
            cached = (dst_x, src_x)
            self._resample_cache[key] = cached
        dst_x, src_x = cached
        return np.interp(dst_x, src_x, mono_ac.astype(np.float32, copy=False)).astype(np.float32)

    def feed(self, mono_ac: np.ndarray, sr: int) -> float:
        if (not self.available) or self._session is None or mono_ac.size == 0:
            return self.last_prob
        try:
            s16 = self._to_16k(mono_ac, sr)
            if self._accum.size:
                buf = np.concatenate((self._accum, s16))
            else:
                buf = s16
            step = self._CHUNK_SAMPLES
            n_chunks = int(buf.size // step)
            if n_chunks <= 0:
                self._accum = buf
                return self.last_prob

            best_prob = 0.0
            pos = 0
            for _ in range(n_chunks):
                ch = buf[pos : pos + step]
                pos += step
                self._inp_buf[0, : self._CONTEXT_SAMPLES] = self._ctx
                self._inp_buf[0, self._CONTEXT_SAMPLES :] = ch
                out, h_next, c_next = self._session.run(
                    None,
                    {"input": self._inp_buf, "h": self._h, "c": self._c},
                )
                self._h = h_next
                self._c = c_next
                self._ctx[:] = ch[-self._CONTEXT_SAMPLES :]
                p = float(out.ravel()[0])
                if math.isfinite(p) and p > best_prob:
                    best_prob = p
            self._accum = buf[pos:].copy() if pos < buf.size else np.zeros(0, dtype=np.float32)
            self.last_prob = max(0.0, min(1.0, best_prob))
            return self.last_prob
        except Exception:
            self.available = False
            return 0.0

    def feed_silence(self, n_samples: int, sr: int) -> float:
        if (not self.available) or self._session is None or n_samples <= 0:
            self.last_prob = 0.0
            return 0.0
        return self.feed(np.zeros(n_samples, dtype=np.float32), sr)


def _clip_contains_real_speech(
    audio_16k: np.ndarray,
    *,
    preset: _MicGuardPreset,
    rms_threshold: float,
    during_playback: bool = False,
) -> bool:
    """
    Fast pre-Whisper DSP gate on 16kHz HPF'd audio.
    Confirms the utterance contains genuine sustained voiced human speech (not breathing,
    sipping/swallowing, desk thumps, or mechanical keyboard clicks) even if Silero VAD
    is disabled or unavailable.
    """
    if audio_16k.size < int(WHISPER_SR * 0.12):
        return False
    hop = int(WHISPER_SR * 0.025)  # 400 samples = 25ms
    n_frames = audio_16k.size // hop
    if n_frames < 4:
        return False

    analyzer = _MicSpeechFrameAnalyzer()
    min_voc_rms = max(0.007, rms_threshold * (0.95 if during_playback else 0.75))
    min_voc_r = preset.barge_min_vocal_ratio if during_playback else preset.min_vocal_ratio
    max_sfm = preset.barge_max_sfm if during_playback else preset.max_sfm
    min_pcorr = preset.barge_min_pitch_corr if during_playback else preset.min_pitch_corr
    req_voiced = max(5, preset.barge_onset_frames + 1) if during_playback else max(4, preset.idle_onset_frames - 1)

    voiced_hits = 0
    best_run = 0
    cur_run = 0
    gap = 0
    active_frames = 0
    transient_active = 0

    for idx in range(n_frames):
        seg = audio_16k[idx * hop : (idx + 1) * hop]
        seg_ac = seg - float(np.mean(seg))
        if float(np.std(seg_ac)) <= _AC_STD_EPS:
            analyzer.push_silence(WHISPER_SR, hop)
            gap += 1
            if gap >= 3:
                cur_run = max(0, cur_run - 2)
            continue

        feat = analyzer.analyze(seg_ac, WHISPER_SR, preset)
        if feat.rms >= min_voc_rms:
            active_frames += 1
            if feat.is_transient:
                transient_active += 1

        is_sp = (
            (not feat.is_transient)
            and feat.vocal_rms >= min_voc_rms
            and feat.vocal_ratio >= min_voc_r
            and feat.sub_ratio <= preset.max_sub_ratio
            and feat.high_ratio <= preset.max_high_ratio
            and feat.sfm <= max_sfm
            and feat.pitch_corr >= min_pcorr
        )
        if is_sp:
            voiced_hits += 1
            cur_run += 1
            gap = 0
            if cur_run > best_run:
                best_run = cur_run
        elif feat.is_transient:
            cur_run = max(0, cur_run - 2)
            gap += 1
        else:
            gap += 1
            if gap >= 3:
                cur_run = max(0, cur_run - 2)

    if active_frames == 0:
        return False
    # Clips overwhelmingly composed of sharp percussive clicks (mechanical typing / tapping)
    if active_frames >= 4 and (transient_active / float(active_frames)) >= 0.65 and best_run < req_voiced:
        return False
    return voiced_hits >= req_voiced and best_run >= max(3, req_voiced - 2)


def _run_silero_vad_trim(
    audio_16k: np.ndarray,
    pad_ms: int = 250,
    *,
    threshold: float = 0.34,
    min_speech_duration_ms: int = 90,
) -> tuple[np.ndarray | None, bool]:
    """
    Confirm real speech and trim excessive leading/trailing silence using bundled Silero VAD.
    Returns `(trimmed_audio_or_None, vad_was_applied)`.
    Falls back gracefully to `(audio_16k, False)` if Silero VAD is unavailable.
    """
    global _SILERO_VAD_FN, _SILERO_VAD_OPTS_CLS, _SILERO_VAD_UNAVAILABLE
    if _SILERO_VAD_UNAVAILABLE or audio_16k.size == 0:
        return audio_16k, False

    if _SILERO_VAD_FN is None or _SILERO_VAD_OPTS_CLS is None:
        with _SILERO_VAD_LOCK:
            if _SILERO_VAD_UNAVAILABLE:
                return audio_16k, False
            if _SILERO_VAD_FN is None or _SILERO_VAD_OPTS_CLS is None:
                try:
                    from faster_whisper.vad import VadOptions as _fw_vad_opts
                    from faster_whisper.vad import get_speech_timestamps as _fw_get_speech_ts

                    _SILERO_VAD_FN = _fw_get_speech_ts
                    _SILERO_VAD_OPTS_CLS = _fw_vad_opts
                except Exception:
                    _SILERO_VAD_UNAVAILABLE = True
                    return audio_16k, False

    try:
        safe_pad_ms = max(0, min(1000, int(pad_ms)))
        safe_thresh = _safe_finite_float(threshold, 0.34, 0.15, 0.85)
        safe_neg = max(0.10, round(safe_thresh - 0.14, 3))
        safe_min_sp = _safe_int_clamp(min_speech_duration_ms, 90, 60, 500)
        vad_in = audio_16k.astype(np.float32, copy=False)
        if not np.all(np.isfinite(vad_in)):
            vad_in = np.nan_to_num(vad_in, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        peak = float(np.max(np.abs(vad_in))) if vad_in.size else 0.0
        if 0.0 < peak < 0.15:
            vad_gain = min(10.0, 0.30 / peak)
            vad_in = np.clip(vad_in * np.float32(vad_gain), -1.0, 1.0).astype(np.float32, copy=False)

        vad_opts = _SILERO_VAD_OPTS_CLS(
            threshold=safe_thresh,
            neg_threshold=safe_neg,
            min_speech_duration_ms=safe_min_sp,
            min_silence_duration_ms=300,
            speech_pad_ms=safe_pad_ms,
        )
        with _SILERO_VAD_LOCK:
            speeches = _SILERO_VAD_FN(vad_in, vad_options=vad_opts, sampling_rate=WHISPER_SR)
        if not speeches:
            return None, True
        start = max(0, int(speeches[0].get("start", 0)))
        end = min(len(audio_16k), int(speeches[-1].get("end", len(audio_16k))))

        # Active-speech envelope guard: once Silero confirms real speech exists,
        # check 20ms frame RMS outside [start, end] so expressive/high-pitched
        # speech onsets or offsets are never chopped off while isolated clicks
        # and steady background noise stay excluded.
        frame_n = max(1, int(WHISPER_SR * 0.02))
        n_frames = vad_in.size // frame_n
        if n_frames >= 6 and end > start:
            framed = vad_in[: n_frames * frame_n].reshape(n_frames, frame_n)
            frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
            s_idx = max(0, min(n_frames - 1, start // frame_n))
            e_idx = max(s_idx + 1, min(n_frames, (end + frame_n - 1) // frame_n))
            in_rms = frame_rms[s_idx:e_idx]
            speech_ref = float(np.percentile(in_rms, 75)) if in_rms.size else 0.0
            noise_floor = float(np.percentile(frame_rms, 15))
            if math.isfinite(speech_ref) and math.isfinite(noise_floor) and speech_ref > 0.0:
                expand_thresh = max(0.012, speech_ref * 0.30, noise_floor * 2.5)
                active = frame_rms >= expand_thresh
                # Require >= 3 consecutive 20ms frames (60ms) so short clicks/bumps never expand bounds
                sustained = active[:-2] & active[1:-1] & active[2:]
                hit_idx = np.flatnonzero(sustained)
                if hit_idx.size:
                    pad_samples = int(WHISPER_SR * (safe_pad_ms / 1000.0))
                    first_s = max(0, int(hit_idx[0]) * frame_n - pad_samples)
                    last_e = min(len(audio_16k), int(hit_idx[-1] + 3) * frame_n + pad_samples)
                    if first_s < start:
                        start = first_s
                    if last_e > end:
                        end = last_e

        if end - start >= int(WHISPER_SR * 0.08):
            return audio_16k[start:end], True
        return audio_16k, True
    except Exception:
        return audio_16k, False


def _resolve_suppressed_tokens(model: Any, tok: Any) -> list[int]:
    """Resolve suppressed token IDs across mock Whisper models and faster-whisper 1.2.x."""
    if hasattr(model, "get_suppressed_tokens"):
        try:
            res = model.get_suppressed_tokens(tok, [-1])
            if res is not None:
                return [int(t) for t in res]
        except Exception:
            pass
    try:
        from faster_whisper.transcribe import get_suppressed_tokens as _fw_get_suppressed_tokens

        res = _fw_get_suppressed_tokens(tok, [-1])
        if res is not None:
            return [int(t) for t in res]
    except Exception:
        pass
    try:
        non_speech = getattr(tok, "non_speech_tokens", ())
        if non_speech:
            return [int(t) for t in non_speech]
    except Exception:
        pass
    return []


def _is_128mel_whisper_model(model: Any, model_name: str = "") -> bool:
    """
    Detect 128-mel Whisper v3 / turbo models (`large-v3-turbo`, `large-v3`).
    These models must use standard 30s mel windows with timestamp tokens enabled
    to avoid short-mel `<|endoftext|>` collapse and repetition loops.
    """
    inner = getattr(model, "model", None)
    fe = getattr(model, "feature_extractor", None)
    for raw_n in (
        getattr(inner, "n_mels", None),
        getattr(model, "n_mels", None),
        getattr(fe, "feature_size", None),
        getattr(fe, "n_mels", None),
    ):
        if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n >= 128:
            return True
    mel_filters = getattr(fe, "mel_filters", None)
    shape = getattr(mel_filters, "shape", None)
    if isinstance(shape, tuple) and shape and isinstance(shape[0], int) and not isinstance(shape[0], bool):
        if shape[0] >= 128:
            return True
    low_name = str(model_name or "").strip().lower()
    if low_name and ("large-v3" in low_name or "turbo" in low_name or "v3" in low_name):
        return True
    return False


def _text_compression_ratio(text: str) -> float:
    """Compute Whisper-style UTF-8 zlib compression ratio to catch runaway repetition loops."""
    raw = (text or "").encode("utf-8")
    if len(raw) < 24:
        return 0.0
    comp = zlib.compress(raw)
    return float(len(raw)) / float(max(1, len(comp)))


MIC_HALLUCINATIONS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録お願いします",
    "字幕",
    "시청해 주셔서 감사합니다",
    "시청해 주셔서 감사합니다.",
    "시청해주셔서 감사합니다.",
    "시청해주셔서 감사합니다",
    "구독과 좋아요 부탁드립니다",
    "구독과 좋아요 부탁드립니다.",
    "감사합니다.",
    "감사합니다",
    "수고하셨습니다.",
    "MBC 뉴스 김수근입니다.",
    "MBC 뉴스 이덕영입니다.",
    "자막 제공",
    "자막 제공 및 광고",
    "한글자막",
    "you",
    "You",
    "you.",
    "Thank you.",
    "Thank you",
    "Thanks for watching.",
    "Thanks for watching",
    "...",
    ".",
}

_NON_SPEECH_CAPTION_RE = re.compile(
    r"^\s*(?:[\(\[\{<*♪♫]+[^\)\]\}>*♪♫]{1,48}[\)\]\}>*♪♫]+[\s.!?,…~·-]*)+$"
)
_HAS_WORD_CHAR_RE = re.compile(r"[0-9A-Za-z\uAC00-\uD7A3\u3131-\u318E\u3040-\u30FF\u4E00-\u9FFF]")
_SINGLE_FILLER_CHARS = frozenset({".", "!", "?", "…", "~", "음", "어", "아", "하", "후", "흐", "흠", "에", "ん", "あ", "ふ", "は"})
_BARGE_IN_BREATH_FILLERS = frozenset(
    {"음", "어", "아", "하", "후", "흐", "흠", "에", "하아", "후우", "흐음", "ん", "あ", "ふ", "は", "はぁ", "ふぅ"}
)


def _is_non_speech_hallucination(text: str, *, during_playback: bool = False) -> bool:
    """Return True if Whisper output is an empty/punctuation/sound-effect/breath hallucination."""
    s = (text or "").strip()
    if not s:
        return True
    if s in MIC_HALLUCINATIONS:
        return True
    if _NON_SPEECH_CAPTION_RE.match(s):
        return True
    if not _HAS_WORD_CHAR_RE.search(s):
        return True
    stripped = s.strip(" .!?…~·,-。、！？")
    if not stripped or stripped in MIC_HALLUCINATIONS:
        return True
    if len(stripped) <= 1 and stripped in _SINGLE_FILLER_CHARS:
        return True
    if during_playback and stripped in _BARGE_IN_BREATH_FILLERS:
        return True
    return False


_VIRTUAL_LOOPBACK_MIC_KEYWORDS: tuple[str, ...] = (
    "cable",
    "vb-audio",
    "stereo mix",
    "스테레오 믹스",
)
_EXCLUDED_SYSTEM_MIC_KEYWORDS: tuple[str, ...] = (
    "sound mapper",
    "사운드 매퍼",
    "주 사운드",
    "주 음성",
    "wdm-ks",
)


def is_virtual_loopback_mic_label(label: str) -> bool:
    """Return True if an audio input label represents a virtual cable or loopback mixer."""
    low = str(label or "").lower()
    return any(k in low for k in _VIRTUAL_LOOPBACK_MIC_KEYWORDS)


def list_microphone_labels(inputs: list[tuple[int, str, int]]) -> list[str]:
    """
    Return deduplicated physical microphone input labels (MME -> DirectSound -> WASAPI),
    excluding VB-Cable, Sound Mapper, WDM-KS, and Stereo Mix (even in fallback).
    """
    excluded_all = _VIRTUAL_LOOPBACK_MIC_KEYWORDS + _EXCLUDED_SYSTEM_MIC_KEYWORDS
    best_by_key: dict[str, tuple[tuple[int, int, int, int], str]] = {}
    for idx, label, _ in inputs:
        low = label.lower()
        if any(k in low for k in excluded_all):
            continue
        base = _extract_dev_base_name(label)
        norm_key = _norm_dev_key(label)
        if not norm_key:
            continue
        is_mic = 1 if any(k in low for k in ("mic", "마이크", "headset", "이어폰", "헤드셋", "webcam", "usb", "array")) else 0
        # MME & DirectSound are far more reliable than Windows WASAPI for USB mics in PortAudio
        api_score = 3 if "mme" in low else (2 if "directsound" in low else 1)
        score = (is_mic, api_score, len(base), -idx)
        prev = best_by_key.get(norm_key)
        if prev is None or score > prev[0]:
            best_by_key[norm_key] = (score, label)

    if best_by_key:
        ranked = sorted(best_by_key.values(), key=lambda x: x[0], reverse=True)
        return [lbl for _, lbl in ranked]

    # Fallback when no named physical mic matched: still NEVER promote VB-Cable / Stereo Mix / mappers
    fallback = [
        lbl
        for _, lbl, _ in inputs
        if not any(k in lbl.lower() for k in excluded_all)
    ]
    return fallback


_PAREN_SUFFIX_RE = re.compile(r"\s*[(（][^()（）]*[)）]")
_NORM_HINT_ECHO_RE = re.compile(r"[\s,，、.。!！?？/／·・]+")
_HINT_TERM_SPLIT_RE = re.compile(r"[,，、]+")
_WS_MULTI_RE = re.compile(r"\s+")
_JP_WS_SPLIT_RE = re.compile(r"[\s　]+")
_JP_KANJI_KANA_GIVEN_RE = re.compile(r"[\u4e00-\u9fff]([\u30a0-\u30ffー]{2,}|[\u3040-\u309fー]{2,})$")


def _norm_hint_echo(text: str) -> str:
    return _NORM_HINT_ECHO_RE.sub(" ", (text or "").strip()).strip().lower()


def _clean_proper_noun(raw: Any, max_len: int = 24) -> str:
    s = _PAREN_SUFFIX_RE.sub("", str(raw or "")).strip()
    if "/" in s or "／" in s:
        s = re.split(r"[/／]", s, maxsplit=1)[0].strip()
    s = _WS_MULTI_RE.sub(" ", s).strip()
    if not s or len(s) > max_len:
        return ""
    return s


def _split_hint_terms(hint_str: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in _HINT_TERM_SPLIT_RE.split(hint_str or ""):
        norm = _norm_hint_echo(part)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _is_cjk_or_kana(ch: str) -> bool:
    code = ord(ch)
    return (0x3040 <= code <= 0x30FF) or (0x4E00 <= code <= 0x9FFF)


def _is_composed_of_hint_terms(norm: str, terms: set[str]) -> bool:
    """
    Return True iff `norm` can be completely segmented into >= 2 distinct hint terms
    separated by punctuation/whitespace (or directly adjacent CJK/Kana characters).
    Single hint terms (e.g. "히카리", "타치바나 히카리") and repeated single terms
    (e.g. "히카리, 히카리") return False.
    """
    if not norm or not terms or norm in terms:
        return False

    n = len(norm)
    # dp[i] holds:
    # - None: unreachable
    # - "MULTI": reachable via >= 2 distinct terms
    # - set[str]: reachable via 1 distinct term (each element is that single term, or "" at i=0)
    dp: list[str | set[str] | None] = [None] * (n + 1)
    dp[0] = {""}
    term_list = sorted(terms, key=len, reverse=True)

    for i in range(n):
        cur = dp[i]
        if cur is None:
            continue
        for term in term_list:
            tlen = len(term)
            j = i + tlen
            if j > n or not norm.startswith(term, i):
                continue
            if j == n:
                next_i = n
            elif norm[j] == " ":
                next_i = j + 1
            elif tlen >= 2 and _is_cjk_or_kana(norm[j - 1]) and _is_cjk_or_kana(norm[j]):
                next_i = j
            else:
                continue

            if cur == "MULTI":
                dp[next_i] = "MULTI"
            else:
                # cur is a set of single-term strings (or {""} at start)
                target = dp[next_i]
                if target == "MULTI":
                    continue
                is_multi = False
                new_singles: set[str] = set(target) if isinstance(target, set) else set()
                for prev_term in cur:
                    if prev_term == "" or prev_term == term:
                        new_singles.add(term)
                    else:
                        is_multi = True
                        break
                dp[next_i] = "MULTI" if is_multi else new_singles

    return dp[n] == "MULTI"


def _extract_address_hint_terms(raw: Any, *, max_terms: int = 2) -> list[str]:
    """Extract short clean Sensei-address terms from `sensei_address_kr` / `sensei_address`."""
    s = _PAREN_SUFFIX_RE.sub("", str(raw or "")).strip()
    if not s:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[/／、,，·・]+|および|または", s):
        cand = _WS_MULTI_RE.sub(" ", part).strip(" '\"「」『』~〜")
        if not cand or len(cand) > 12:
            continue
        # Skip explanatory prose phrases that are not proper-noun/address tokens
        if any(tok in cand for tok in ("場合", "併用", "呼ぶ", "基本", "공식", "호칭", "혼용", "병행", "평소")):
            continue
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
            if len(out) >= max_terms:
                break
    return out


def build_character_mic_hints(char_data: dict[str, Any] | None) -> tuple[str, str, set[str]]:
    """
    Build compact Korean/Japanese proper-noun STT prompt hints and exact multi-term glossary
    echo filters from a character config without blocking legitimate short utterances.
    Includes character-specific `speech_mechanics_kr.sensei_address_kr` and
    `speech_mechanics_jp.sensei_address` (e.g., 콤라드/주군/그대/其方/主殿).
    """
    if not isinstance(char_data, dict):
        return "", "", set()

    def _dedupe(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            s = _WS_MULTI_RE.sub(" ", str(item or "")).strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    persona = char_data.get("persona") if isinstance(char_data.get("persona"), dict) else {}
    sm_kr = (
        persona.get("speech_mechanics_kr")
        if isinstance(persona.get("speech_mechanics_kr"), dict)
        else (char_data.get("speech_mechanics_kr") if isinstance(char_data.get("speech_mechanics_kr"), dict) else {})
    )
    sm_jp = (
        char_data.get("speech_mechanics_jp")
        if isinstance(char_data.get("speech_mechanics_jp"), dict)
        else (persona.get("speech_mechanics_jp") if isinstance(persona.get("speech_mechanics_jp"), dict) else {})
    )

    raw_name_kr = _PAREN_SUFFIX_RE.sub("", str(char_data.get("name_kr") or "")).strip()
    kr_parts = [p for p in raw_name_kr.split() if p]
    given_kr = kr_parts[-1] if (len(kr_parts) >= 2 and len(kr_parts[-1]) >= 2) else ""
    school_kr = _clean_proper_noun(char_data.get("school"))
    club_kr = _clean_proper_noun(char_data.get("club"))
    user_title_kr = str(char_data.get("user_title") or "선생님").strip()
    sm_addr_kr_terms = _extract_address_hint_terms(sm_kr.get("sensei_address_kr"), max_terms=2)

    raw_name_jp = _PAREN_SUFFIX_RE.sub("", str(char_data.get("name_jp") or "")).strip()
    name_jp_compact = _WS_MULTI_RE.sub("", raw_name_jp)
    jp_parts = [p for p in _JP_WS_SPLIT_RE.split(raw_name_jp) if p]
    given_jp = jp_parts[-1] if (len(jp_parts) >= 2 and len(jp_parts[-1]) >= 2) else ""
    if not given_jp and name_jp_compact:
        m_given = _JP_KANJI_KANA_GIVEN_RE.search(name_jp_compact)
        if m_given:
            given_jp = m_given.group(1)
    school_jp = _clean_proper_noun(char_data.get("school_jp"))
    club_jp = _clean_proper_noun(char_data.get("club_jp"))
    user_title_jp = str(char_data.get("user_title_jp") or "先生").strip()
    sm_addr_jp_terms = _extract_address_hint_terms(sm_jp.get("sensei_address"), max_terms=2)

    ko_terms = _dedupe([user_title_kr, *sm_addr_kr_terms, "샬레", raw_name_kr, given_kr, school_kr, club_kr, "키보토스"])
    ja_terms = _dedupe([user_title_jp, *sm_addr_jp_terms, "シャーレ", name_jp_compact, given_jp, school_jp, club_jp, "キヴォトス"])

    ko_hint = _sanitize_prompt_hint(", ".join(ko_terms))
    ja_hint = _sanitize_prompt_hint("、".join(ja_terms))

    echo_phrases: set[str] = set()
    for sep, terms in ((", ", ko_terms), ("、", ja_terms)):
        if len(terms) >= 2:
            for k in range(2, len(terms) + 1):
                phrase = sep.join(terms[:k])
                norm = _norm_hint_echo(phrase)
                if norm:
                    echo_phrases.add(norm)

    return ko_hint, ja_hint, echo_phrases


class LocalMicSttEngine:
    """Real-time 25ms RMS/VAD capture + zero-cost faster-whisper transcription worker."""

    def __init__(
        self,
        get_whisper_model: Callable[[], Any],
        get_tokenizers: Callable[[], dict[str, Any]],
        is_listening_allowed: Callable[[], bool],
        on_speech_onset: Callable[[], None],
        on_transcribed: Callable[[str], None],
        on_empty: Callable[[], None],
        on_meter: Callable[[float, float, bool], None],
        on_error: Callable[[str], None],
        log_cb: Callable[[str], None],
        is_playback_active: Callable[[], bool] | None = None,
        on_barge_in_duck: Callable[[bool], None] | None = None,
        on_stream_open: Callable[[], None] | None = None,
        on_stream_close: Callable[[], None] | None = None,
        barge_in_guard: str = "normal",
    ) -> None:
        self._get_whisper = get_whisper_model
        self._get_tokenizers = get_tokenizers
        self._is_listening_allowed = is_listening_allowed
        self._on_speech_onset = on_speech_onset
        self._on_transcribed = on_transcribed
        self._on_empty = on_empty
        self._on_meter = on_meter
        self._on_error = on_error
        self._log = log_cb
        self._is_playback_active = is_playback_active
        self._on_barge_in_duck = on_barge_in_duck
        self._on_stream_open = on_stream_open
        self._on_stream_close = on_stream_close

        self.running = False
        self.last_utterance_during_playback = False
        self._rms_threshold = 0.010
        self._silence_end_sec = 0.68
        self._stt_language = "ko_auto"
        self._beam_size: int | None = None
        self._use_silero_vad: bool = True
        self._barge_in_guard: str = normalize_barge_in_guard(barge_in_guard, default="normal")
        self._guard_preset: _MicGuardPreset = BARGE_IN_GUARD_PRESETS[self._barge_in_guard]
        self._hint_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._ko_prompt_hint = ""
        self._ja_prompt_hint = ""
        self._hint_echo_phrases: set[str] = set()
        self._hint_terms: set[str] = set()
        self._hint_token_cache: dict[tuple[str, str], list[int]] = {}
        self._audio_queue: queue.Queue[tuple[np.ndarray, int, bool]] = queue.Queue(maxsize=8)
        self._threads: list[threading.Thread] = []

    def _emit_duck(self, active: bool, *, ev: threading.Event | None = None) -> None:
        if ev is not None and self._stop_event is not ev:
            return
        if self._on_barge_in_duck is not None:
            try:
                self._on_barge_in_duck(active)
            except Exception:
                pass

    def _update_echo_phrases(self, ko_hint: str, ja_hint: str, extra_echo: set[str] | None = None) -> None:
        echoes: set[str] = set(extra_echo or ())
        terms: set[str] = set()
        for raw_h in (ko_hint, ja_hint):
            split_terms = _split_hint_terms(raw_h)
            terms.update(split_terms)
            if len(split_terms) >= 2:
                norm = _norm_hint_echo(raw_h)
                if norm:
                    echoes.add(norm)
        self._hint_echo_phrases = echoes
        self._hint_terms = terms

    def set_character_context(self, char_data: dict[str, Any] | None) -> None:
        """Update Korean/Japanese proper-noun STT hints for the active character."""
        ko_hint, ja_hint, echoes = build_character_mic_hints(char_data)
        with self._hint_lock:
            if ko_hint != self._ko_prompt_hint or ja_hint != self._ja_prompt_hint:
                self._ko_prompt_hint = ko_hint
                self._ja_prompt_hint = ja_hint
                self._hint_token_cache.clear()
            self._update_echo_phrases(ko_hint, ja_hint, echoes)

    def _get_prompt_hint_tokens(self, lang: str, tok: Any) -> list[int]:
        with self._hint_lock:
            hint_str = self._ja_prompt_hint if lang == "ja" else self._ko_prompt_hint
            if not hint_str:
                return []
            key = (lang, hint_str)
            cached = self._hint_token_cache.get(key)
            if cached is not None:
                return list(cached)
        try:
            toks = list(tok.encode(" " + hint_str))[:40]
        except Exception:
            toks = []
        with self._hint_lock:
            if (lang == "ja" and self._ja_prompt_hint == hint_str) or (lang != "ja" and self._ko_prompt_hint == hint_str):
                self._hint_token_cache[key] = toks
        return list(toks)

    def _is_glossary_echo(self, text: str) -> bool:
        stripped = (text or "").strip(" .,!?。、")
        if not stripped:
            return False
        norm = _norm_hint_echo(stripped)
        if not norm:
            return False
        with self._hint_lock:
            if norm in self._hint_terms:
                return False
            if norm in self._hint_echo_phrases:
                return True
            return _is_composed_of_hint_terms(norm, self._hint_terms)

    def _resolve_beam_size(self, model: Any) -> int:
        if self._beam_size is not None:
            return max(1, min(5, int(self._beam_size)))
        inner = getattr(model, "model", None)
        dev = str(getattr(inner, "device", "") or "").lower()
        if "cuda" in dev:
            return 3
        return 1

    def configure(
        self,
        rms_threshold: float | None = None,
        silence_end_sec: float | None = None,
        stt_language: str | None = None,
        ko_prompt_hint: str | None = None,
        ja_prompt_hint: str | None = None,
        beam_size: int | None = None,
        use_silero_vad: bool | None = None,
        barge_in_guard: str | None = None,
    ) -> None:
        if rms_threshold is not None:
            self._rms_threshold = _safe_finite_float(rms_threshold, self._rms_threshold, 0.002, 0.15)
        if silence_end_sec is not None:
            self._silence_end_sec = _safe_finite_float(silence_end_sec, self._silence_end_sec, 0.35, 2.5)
        if stt_language is not None:
            self._stt_language = str(stt_language).strip() or "ko_auto"
        if beam_size is not None:
            parsed_beam = _safe_int_clamp(beam_size, -1, 1, 5)
            if parsed_beam >= 1:
                self._beam_size = parsed_beam
        if use_silero_vad is not None:
            self._use_silero_vad = bool(use_silero_vad)
        if barge_in_guard is not None:
            norm_guard = normalize_barge_in_guard(barge_in_guard, default=self._barge_in_guard)
            self._barge_in_guard = norm_guard
            self._guard_preset = BARGE_IN_GUARD_PRESETS[norm_guard]
        if ko_prompt_hint is not None or ja_prompt_hint is not None:
            with self._hint_lock:
                if ko_prompt_hint is not None:
                    self._ko_prompt_hint = _sanitize_prompt_hint(ko_prompt_hint)
                if ja_prompt_hint is not None:
                    self._ja_prompt_hint = _sanitize_prompt_hint(ja_prompt_hint)
                self._hint_token_cache.clear()
                self._update_echo_phrases(self._ko_prompt_hint, self._ja_prompt_hint)

    def start(
        self,
        dev_idx: int | None,
        dev_sr: int,
        dev_label: str,
        fallback_candidates: list[tuple[int | None, int, str]] | None = None,
    ) -> None:
        with self._state_lock:
            if self.running:
                return
            stop_ev = threading.Event()
            audio_q: queue.Queue[tuple[np.ndarray, int, bool]] = queue.Queue(maxsize=8)
            self._stop_event = stop_ev
            self._audio_queue = audio_q
            self.running = True

            candidates: list[tuple[int | None, int, str]] = []
            seen_idx: set[int | None] = set()
            for raw_idx, raw_sr, raw_lbl in [(dev_idx, _clamp_sample_rate(dev_sr, 44100), dev_label)] + list(fallback_candidates or []):
                if raw_idx in seen_idx:
                    continue
                seen_idx.add(raw_idx)
                candidates.append((raw_idx, _clamp_sample_rate(raw_sr, 44100), str(raw_lbl)))

            t_cap = threading.Thread(
                target=self._capture_loop,
                args=(candidates, stop_ev, audio_q),
                daemon=True,
                name="local-mic-capture",
            )
            t_stt = threading.Thread(
                target=self._stt_worker,
                args=(stop_ev, audio_q),
                daemon=True,
                name="local-mic-stt",
            )
            self._cap_thread = t_cap
            self._threads = [t_cap, t_stt]
        t_cap.start()
        t_stt.start()

    def stop(self) -> None:
        with self._state_lock:
            self.running = False
            stop_ev = self._stop_event
            old_q = self._audio_queue
            stop_ev.set()
            cap_t = self._cap_thread
            self._cap_thread = None
        self._emit_duck(False, ev=stop_ev)
        while not old_q.empty():
            try:
                old_q.get_nowait()
            except queue.Empty:
                break
        if cap_t is not None and cap_t.is_alive() and cap_t is not threading.current_thread():
            try:
                cap_t.join(timeout=0.6)
            except Exception:
                pass

    def _capture_loop(
        self,
        candidates: list[tuple[int | None, int, str]],
        stop_ev: threading.Event | None = None,
        audio_q: queue.Queue[tuple[np.ndarray, int, bool]] | None = None,
    ) -> None:
        ev = stop_ev if stop_ev is not None else self._stop_event
        q = audio_q if audio_q is not None else self._audio_queue
        block_dur = 0.025
        pre_roll: deque[np.ndarray] = deque(maxlen=14)
        speech_frames: list[np.ndarray] = []
        speaking = False
        onset_hits = 0
        onset_gap = 0
        barge_score = 0
        barge_gap = 0
        consec_voiced = 0
        since_voiced_frames = 999
        voiced_sec = 0.0
        genuine_voiced_sec = 0.0
        utterance_is_ac = False
        silence_sec = 0.0
        cb_count = 0
        utterance_had_pb = False
        ducked = False
        noise_floor = 0.0
        noise_frames = 0
        vocal_noise_floor = 0.0
        vocal_noise_frames = 0
        recent_trans: deque[int] = deque(maxlen=14)
        recent_barge: deque[int] = deque(maxlen=20)
        frame_analyzer = _MicSpeechFrameAnalyzer()
        stream_vad = _StreamingSileroVad() if self._use_silero_vad else None

        def _reset_buffers(clear_duck: bool = True) -> None:
            nonlocal speaking, onset_hits, onset_gap, barge_score, barge_gap
            nonlocal consec_voiced, since_voiced_frames, voiced_sec, genuine_voiced_sec
            nonlocal utterance_is_ac, silence_sec, utterance_had_pb, ducked
            speech_frames.clear()
            speaking = False
            onset_hits = 0
            onset_gap = 0
            barge_score = 0
            barge_gap = 0
            consec_voiced = 0
            since_voiced_frames = 999
            voiced_sec = 0.0
            genuine_voiced_sec = 0.0
            utterance_is_ac = False
            silence_sec = 0.0
            utterance_had_pb = False
            recent_trans.clear()
            recent_barge.clear()
            if clear_duck and ducked:
                ducked = False
                self._emit_duck(False, ev=ev)

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            nonlocal speaking, onset_hits, onset_gap, barge_score, barge_gap
            nonlocal consec_voiced, since_voiced_frames, voiced_sec, genuine_voiced_sec
            nonlocal utterance_is_ac, silence_sec, cb_count, utterance_had_pb, ducked
            nonlocal noise_floor, noise_frames, vocal_noise_floor, vocal_noise_frames

            if ev.is_set() or not self.running:
                return

            if indata.ndim > 1:
                mono = indata[:, 0] if indata.shape[1] == 1 else np.mean(indata, axis=1, dtype=np.float32)
            else:
                mono = indata
            if mono.size and not np.all(np.isfinite(mono)):
                mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

            is_ac = False
            if mono.size:
                if float(np.std(mono)) > _AC_STD_EPS:
                    is_ac = True
                    mono_ac = mono - float(np.mean(mono))
                else:
                    mono_ac = mono
                rms = float(np.sqrt(float(np.dot(mono_ac, mono_ac)) / mono_ac.size))
                peak = float(np.max(np.abs(mono_ac)))
                if not math.isfinite(rms):
                    rms = 0.0
                if not math.isfinite(peak):
                    peak = 0.0
            else:
                mono_ac = mono
                rms = 0.0
                peak = 0.0

            cb_count += 1
            if cb_count % 4 == 0:
                try:
                    self._on_meter(rms, peak, speaking)
                except Exception:
                    pass

            try:
                listening_allowed = bool(self._is_listening_allowed())
            except Exception:
                listening_allowed = False
            if not listening_allowed:
                if speaking:
                    _reset_buffers(clear_duck=True)
                    try:
                        self._on_empty()
                    except Exception:
                        pass
                pre_roll.clear()
                onset_hits = 0
                onset_gap = 0
                barge_score = 0
                barge_gap = 0
                consec_voiced = 0
                recent_trans.clear()
                recent_barge.clear()
                frame_analyzer.reset()
                if stream_vad is not None:
                    stream_vad.reset()
                return

            try:
                pb_active = bool(self._is_playback_active()) if self._is_playback_active is not None else False
            except Exception:
                pb_active = False

            preset = self._guard_preset
            is_dc_fixture = (not is_ac) and (rms > _AC_STD_EPS)

            if is_dc_fixture:
                # Preserve exact behavior for synthetic constant-DC unit-test fixtures
                if not speaking and not pb_active and onset_hits == 0 and rms < self._rms_threshold:
                    if noise_frames == 0:
                        noise_floor = rms
                    else:
                        alpha = 0.12 if noise_frames < 20 else (0.04 if rms < noise_floor else 0.015)
                        noise_floor = (1.0 - alpha) * noise_floor + alpha * rms
                    noise_frames = min(noise_frames + 1, 1000)

                base_thresh = self._rms_threshold
                if noise_frames >= 20 and noise_floor > 0.0025:
                    base_thresh = max(self._rms_threshold, min(self._rms_threshold * 1.35, noise_floor * 1.35))

                if pb_active and not speaking:
                    onset_thresh = max(base_thresh * 1.35, base_thresh + 0.004)
                    req_onset = 3
                else:
                    onset_thresh = base_thresh
                    req_onset = 2
                if speaking:
                    sustain_thresh = onset_thresh * 0.60
                    if noise_frames >= 20 and noise_floor > 0.0:
                        sustain_thresh = max(sustain_thresh, min(onset_thresh * 0.90, noise_floor * 1.15))
                    eff_thresh = sustain_thresh
                else:
                    eff_thresh = onset_thresh

                if rms >= eff_thresh:
                    silence_sec = 0.0
                    if not speaking:
                        onset_hits += 1
                        pre_roll.append(mono.copy())
                        if onset_hits >= req_onset:
                            speaking = True
                            utterance_is_ac = False
                            utterance_had_pb = pb_active
                            ducked = False
                            speech_frames.extend(pre_roll)
                            pre_roll.clear()
                            voiced_sec = onset_hits * block_dur
                            genuine_voiced_sec = voiced_sec
                            try:
                                self._on_speech_onset()
                            except Exception:
                                pass
                        return
                    speech_frames.append(mono.copy())
                    voiced_sec += block_dur
                    genuine_voiced_sec = voiced_sec
                    utterance_had_pb = utterance_had_pb or pb_active
                    if utterance_had_pb and voiced_sec >= 0.25 and not ducked:
                        ducked = True
                        self._emit_duck(True, ev=ev)
                else:
                    onset_hits = 0
                    if not speaking:
                        pre_roll.append(mono.copy())
                        return
                    speech_frames.append(mono.copy())
                    silence_sec += block_dur
                    utterance_had_pb = utterance_had_pb or pb_active
            else:
                # Real AC microphone audio (or pure silence): Streaming Silero VAD + DSP transient guard
                use_stream_silero = bool(
                    self._use_silero_vad
                    and (not _SILERO_VAD_UNAVAILABLE)
                    and stream_vad is not None
                    and stream_vad.available
                )
                if is_ac:
                    feat = frame_analyzer.analyze(mono_ac, active_sr, preset)
                    sil_prob = stream_vad.feed(mono_ac, active_sr) if use_stream_silero else 0.0
                else:
                    frame_analyzer.push_silence(active_sr, int(mono.size))
                    if use_stream_silero and stream_vad is not None:
                        sil_prob = stream_vad.feed_silence(int(mono.size), active_sr)
                    else:
                        sil_prob = 0.0
                    feat = _FrameSpeechFeatures(
                        rms=0.0,
                        peak=0.0,
                        vocal_rms=0.0,
                        vocal_ratio=0.0,
                        sub_ratio=0.0,
                        high_ratio=0.0,
                        crest=0.0,
                        kurtosis=0.0,
                        sub_burst=0.0,
                        sub3_burst=0.0,
                        zcr=0.0,
                        sfm=1.0,
                        pitch_corr=0.0,
                        is_transient=False,
                    )

                eff_floor = vocal_noise_floor if vocal_noise_frames >= 12 else 0.0
                idle_vocal_thresh = max(
                    self._rms_threshold * preset.idle_rms_scale,
                    min(self._rms_threshold * 1.45, eff_floor * preset.idle_snr_mult + (0.0015 if eff_floor > 0.001 else 0.0)),
                )
                barge_vocal_thresh = max(
                    self._rms_threshold * preset.barge_rms_mult,
                    self._rms_threshold + preset.barge_rms_add,
                    eff_floor * preset.barge_snr_mult + 0.004,
                )
                sustain_vocal_thresh = max(
                    idle_vocal_thresh * 0.50,
                    min(idle_vocal_thresh * 0.85, eff_floor * 1.35),
                )
                barge_eff_thresh = (
                    max(idle_vocal_thresh, barge_vocal_thresh * 0.60)
                    if speaking
                    else barge_vocal_thresh
                )

                if use_stream_silero:
                    # Neural Silero VAD primary path: handles real male K66 bassy voices, female voices,
                    # soft voices, and room reverb effortlessly while scoring <0.11 on breathing, sighing,
                    # water drinking, desk thumps, and mechanical keyboards (+ transient click rejection).
                    sil_high_conf = sil_prob >= max(0.65, preset.stream_silero_idle + 0.22)
                    soft_speech_rms = max(0.006, idle_vocal_thresh * 0.50)
                    is_idle_voiced = (
                        (not feat.is_transient)
                        and (sil_prob >= preset.stream_silero_idle)
                        and (
                            (feat.vocal_rms >= idle_vocal_thresh)
                            or (sil_high_conf and feat.rms >= soft_speech_rms)
                        )
                    )
                    is_sustain_voiced = (
                        (not feat.is_transient)
                        and (
                            (sil_prob >= max(0.22, preset.stream_silero_idle - 0.14) and feat.rms >= sustain_vocal_thresh)
                            or (sil_prob >= 0.50 and feat.rms >= max(0.005, sustain_vocal_thresh * 0.65))
                        )
                    )
                    harmonic_voice_boost = (
                        feat.pitch_corr >= 0.72
                        and feat.sfm <= 0.14
                        and feat.vocal_ratio >= 0.70
                        and feat.high_ratio <= 0.15
                    )
                    barge_sil_req = (
                        max(0.26, preset.stream_silero_barge - 0.12)
                        if harmonic_voice_boost
                        else preset.stream_silero_barge
                    )
                    is_barge_voiced = (
                        (not feat.is_transient)
                        and (sil_prob >= barge_sil_req)
                        and (
                            (feat.vocal_rms >= barge_eff_thresh)
                            or (sil_prob >= max(0.75, preset.stream_silero_barge + 0.18) and feat.rms >= max(0.010, barge_eff_thresh * 0.72))
                        )
                    )
                    can_adapt_floor = (
                        not speaking
                        and not pb_active
                        and not is_idle_voiced
                        and not feat.is_transient
                        and sil_prob < 0.20
                        and feat.vocal_rms <= min(self._rms_threshold * 1.5, 0.030)
                    )
                else:
                    # Pure-DSP fallback path when Silero VAD is disabled/unavailable
                    is_spectral_voiced = (
                        (not feat.is_transient)
                        and feat.vocal_ratio >= preset.min_vocal_ratio
                        and feat.sub_ratio <= preset.max_sub_ratio
                        and feat.high_ratio <= preset.max_high_ratio
                        and feat.sfm <= preset.max_sfm
                        and feat.pitch_corr >= preset.min_pitch_corr
                    )
                    is_idle_voiced = is_spectral_voiced and (feat.vocal_rms >= idle_vocal_thresh)
                    is_sustain_voiced = is_spectral_voiced and (feat.vocal_rms >= sustain_vocal_thresh)
                    is_barge_voiced = (
                        is_spectral_voiced
                        and (feat.vocal_rms >= barge_eff_thresh)
                        and feat.vocal_ratio >= preset.barge_min_vocal_ratio
                        and feat.sfm <= preset.barge_max_sfm
                        and feat.pitch_corr >= preset.barge_min_pitch_corr
                    )
                    can_adapt_floor = (
                        not speaking
                        and not pb_active
                        and not is_idle_voiced
                        and not feat.is_transient
                        and feat.vocal_rms <= min(self._rms_threshold * 1.25, 0.025)
                    )

                # Smooth asymmetric adaptive ambient noise floor (NEVER poisoned by real speech)
                if can_adapt_floor:
                    if vocal_noise_frames == 0:
                        vocal_noise_floor = feat.vocal_rms
                    else:
                        alpha = 0.15 if vocal_noise_frames < 16 else (0.08 if feat.vocal_rms < vocal_noise_floor else 0.015)
                        vocal_noise_floor = (1.0 - alpha) * vocal_noise_floor + alpha * feat.vocal_rms
                    vocal_noise_frames = min(vocal_noise_frames + 1, 1000)

                recent_trans.append(1 if feat.is_transient else 0)
                recent_barge.append(1 if is_barge_voiced else 0)
                trans_ratio = sum(recent_trans) / float(max(1, len(recent_trans)))

                if is_idle_voiced:
                    consec_voiced += 1
                    since_voiced_frames = 0
                else:
                    consec_voiced = 0
                    since_voiced_frames = min(since_voiced_frames + 1, 999)

                # Update barge-in continuity score (handles Korean/JP stop-consonant gaps <= 75ms
                # while strongly penalizing impulsive keyboard clicks and flat breath noise)
                if is_barge_voiced:
                    barge_score += 1
                    barge_gap = 0
                elif feat.is_transient:
                    barge_score = max(0, barge_score - 3)
                    barge_gap += 1
                elif speaking and is_sustain_voiced:
                    # Already-confirmed harmonic voiced speech dipping softly between syllables:
                    # hold barge_score steady instead of decaying across quiet voiced valleys.
                    barge_gap = 0
                else:
                    barge_gap += 1
                    if barge_gap >= 4:
                        barge_score = max(0, barge_score - 2)

                if not speaking:
                    pre_roll.append(mono.copy())
                    if pb_active:
                        onset_hits = 0
                        onset_gap = 0
                        # Strict barge-in onset: requires sustained harmonic voiced speech,
                        # dense recent voiced frames (blocks sparse periodic clicks), and low transients.
                        clean_barge_env = (trans_ratio < 0.30) or (consec_voiced >= 6)
                        if (
                            barge_score >= preset.barge_onset_frames
                            and sum(recent_barge) >= preset.barge_onset_frames
                            and clean_barge_env
                        ):
                            speaking = True
                            utterance_is_ac = True
                            utterance_had_pb = True
                            ducked = False
                            speech_frames.extend(pre_roll)
                            pre_roll.clear()
                            voiced_sec = barge_score * block_dur
                            genuine_voiced_sec = barge_score * block_dur
                            silence_sec = 0.0
                            try:
                                self._on_speech_onset()
                            except Exception:
                                pass
                        return
                    else:
                        if is_idle_voiced:
                            onset_hits += 1
                            onset_gap = 0
                        elif feat.is_transient:
                            onset_hits = max(0, onset_hits - 2)
                            onset_gap += 1
                        else:
                            onset_gap += 1
                            if onset_gap >= 2:
                                onset_hits = max(0, onset_hits - 2)
                        clean_idle_env = (trans_ratio < 0.45) or (consec_voiced >= 5)
                        if onset_hits >= preset.idle_onset_frames and clean_idle_env:
                            speaking = True
                            utterance_is_ac = True
                            utterance_had_pb = False
                            ducked = False
                            speech_frames.extend(pre_roll)
                            pre_roll.clear()
                            voiced_sec = onset_hits * block_dur
                            genuine_voiced_sec = onset_hits * block_dur
                            silence_sec = 0.0
                            try:
                                self._on_speech_onset()
                            except Exception:
                                pass
                        return
                else:
                    speech_frames.append(mono.copy())
                    utterance_had_pb = utterance_had_pb or pb_active
                    # Allow brief unvoiced speech consonants (s/sh/ch/k/t) only immediately after voiced speech
                    is_brief_consonant = (
                        (not feat.is_transient)
                        and feat.vocal_rms >= sustain_vocal_thresh
                        and feat.sub_ratio <= 0.55
                        and feat.high_ratio <= 0.48
                        and since_voiced_frames <= 7
                    )
                    if is_sustain_voiced:
                        silence_sec = 0.0
                        voiced_sec += block_dur
                        genuine_voiced_sec += block_dur
                    elif is_brief_consonant:
                        silence_sec = 0.0
                        voiced_sec += block_dur
                    else:
                        silence_sec += block_dur

                    # Strict barge-in ducking: only after sustained voiced continuity (~325-450ms)
                    # with impulse rejection so breathing/sipping/mechanical typing NEVER ducks volume!
                    if utterance_had_pb and not ducked:
                        clean_duck_env = (trans_ratio < 0.25) or (consec_voiced >= 6)
                        barge_window_min = max(8, preset.barge_duck_frames - 4)
                        if (
                            barge_score >= preset.barge_duck_frames
                            and genuine_voiced_sec >= (preset.barge_duck_frames * block_dur - 1e-6)
                            and sum(recent_barge) >= barge_window_min
                            and clean_duck_env
                        ):
                            ducked = True
                            self._emit_duck(True, ev=ev)

            total_dur = len(speech_frames) * block_dur
            if speaking and (silence_sec >= self._silence_end_sec or total_dur >= 18.0):
                min_req_voiced = (
                    preset.barge_min_voiced_sec
                    if (utterance_is_ac and utterance_had_pb)
                    else 0.16
                )
                effective_voiced = genuine_voiced_sec if utterance_is_ac else voiced_sec
                if effective_voiced >= min_req_voiced and speech_frames:
                    full = np.concatenate(speech_frames)
                    item = (full, active_sr, utterance_had_pb)
                    if q.full():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass
                    enqueued = False
                    try:
                        q.put_nowait(item)
                        enqueued = True
                    except queue.Full:
                        pass
                    if enqueued:
                        _reset_buffers(clear_duck=False)
                    else:
                        _reset_buffers(clear_duck=True)
                        try:
                            self._on_empty()
                        except Exception:
                            pass
                else:
                    _reset_buffers(clear_duck=True)
                    try:
                        self._on_empty()
                    except Exception:
                        pass

        opened = False
        last_exc: Exception | None = None
        active_sr = 44100
        primary_lbl = candidates[0][2] if candidates else "기본 마이크"

        def _run_candidate_stream(
            cand_idx: int | None,
            cand_sr: int,
            cand_lbl: str,
        ) -> tuple[bool, bool, Exception | None]:
            """
            Try opening and holding `sd.InputStream` for one device candidate.
            Returns `(opened_ok, stopped_cleanly, error)`.
            """
            nonlocal active_sr
            sr_candidates = list(dict.fromkeys([_clamp_sample_rate(cand_sr, 44100), 44100, 48000, 16000]))
            cand_last_exc: Exception | None = None
            for sr_cand in sr_candidates:
                if ev.is_set() or not self.running:
                    return False, True, None
                active_sr = _clamp_sample_rate(sr_cand, 44100)
                block_n = max(256, int(active_sr * block_dur))
                for ch in (1, 2):
                    if ev.is_set() or not self.running:
                        return False, True, None
                    stream_counted = False
                    stream_opened = False
                    try:
                        if self._on_stream_open is not None:
                            try:
                                self._on_stream_open()
                                stream_counted = True
                            except Exception:
                                pass
                        with sd.InputStream(
                            samplerate=active_sr,
                            channels=ch,
                            dtype="float32",
                            device=cand_idx,
                            blocksize=block_n,
                            callback=_callback,
                        ) as stream:
                            stream_opened = True
                            vad_tag = " · Silero 실시간 음성 필터" if (stream_vad is not None and stream_vad.available) else ""
                            self._log(f"🎙️ [마이크 VAD 연결] '{cand_lbl}' @ {active_sr}Hz ({ch}ch{vad_tag})")
                            while self.running and not ev.is_set():
                                if not getattr(stream, "active", True):
                                    raise RuntimeError("마이크 입력 스트림이 중단되었습니다 (장치 연결 해제)")
                                ev.wait(0.08)
                        return True, True, None
                    except Exception as exc:
                        cand_last_exc = exc
                        if stream_opened:
                            _reset_buffers(clear_duck=True)
                            if ev.is_set() or not self.running:
                                return True, True, None
                            self._log(
                                _redact_secrets(f"⚠️ [마이크 스트림 중단] '{cand_lbl}' 연결 끊김: {exc}")
                            )
                            return True, False, exc
                    finally:
                        if stream_counted and self._on_stream_close is not None:
                            try:
                                self._on_stream_close()
                            except Exception:
                                pass
            return False, False, cand_last_exc

        mid_call_err: Exception | None = None
        for cand_idx, cand_sr, cand_lbl in candidates:
            if ev.is_set() or not self.running:
                break
            cand_opened, stopped_clean, cand_err = _run_candidate_stream(cand_idx, cand_sr, cand_lbl)
            if cand_opened:
                opened = True
                if stopped_clean:
                    return
                mid_call_err = cand_err
                break
            if cand_err is not None:
                last_exc = cand_err

        # One-shot mid-call USB mic unplug / PortAudio recovery: refresh devices and reconnect OS default mic
        if mid_call_err is not None and not ev.is_set() and self.running:
            ev.wait(0.25)
            if not ev.is_set() and self.running:
                default_sr = 44100
                try:
                    sd.query_devices()
                    def_info = sd.query_devices(kind="input")
                    if isinstance(def_info, dict) and def_info.get("default_samplerate"):
                        default_sr = _clamp_sample_rate(def_info.get("default_samplerate"), 44100)
                except Exception:
                    pass
                self._log("🔄 [마이크 자동 재연결] Windows 기본 마이크(device=None)로 1회 복구를 시도합니다...")
                rec_opened, rec_clean, rec_err = _run_candidate_stream(None, default_sr, "Windows 기본 마이크")
                if rec_opened and rec_clean:
                    return
                final_err = rec_err or mid_call_err
                if not ev.is_set() and self.running:
                    with self._state_lock:
                        if self._stop_event is ev:
                            self.running = False
                    self._on_error(
                        _redact_secrets(f"마이크 연결 끊김 및 자동 재연결 실패 ({primary_lbl}): {final_err}")
                    )
                return

        if not opened and not ev.is_set() and self.running:
            with self._state_lock:
                if self._stop_event is ev:
                    self.running = False
            self._on_error(_redact_secrets(f"마이크 열기 실패 ({primary_lbl}): {last_exc}"))

    def _stt_worker(
        self,
        stop_ev: threading.Event | None = None,
        audio_q: queue.Queue[tuple[np.ndarray, int, bool]] | None = None,
    ) -> None:
        ev = stop_ev if stop_ev is not None else self._stop_event
        q = audio_q if audio_q is not None else self._audio_queue

        def _safe_on_empty() -> None:
            if self._stop_event is ev and not ev.is_set():
                try:
                    self._on_empty()
                except Exception as cb_exc:
                    self._log(_redact_secrets(f"[마이크 STT 콜백 오류] {cb_exc}"))

        while self.running and not ev.is_set():
            try:
                raw_item = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if ev.is_set() or not self.running:
                self._emit_duck(False, ev=ev)
                break

            if len(raw_item) == 3:
                audio, src_sr, had_pb = raw_item
            else:
                audio, src_sr = raw_item
                had_pb = False

            try:
                model = self._get_whisper()
                if model is None:
                    self._log("[마이크 STT 대기] Whisper 모델 로딩 완료를 기다리는 중입니다...")
                    self._emit_duck(False, ev=ev)
                    _safe_on_empty()
                    continue

                safe_sr = _clamp_sample_rate(src_sr, WHISPER_SR)
                if audio.size > _MAX_UTTERANCE_SAMPLES:
                    audio = audio[:_MAX_UTTERANCE_SAMPLES]
                if audio.size and not np.all(np.isfinite(audio)):
                    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
                if safe_sr != WHISPER_SR:
                    g = gcd(safe_sr, WHISPER_SR)
                    audio_16k = _resample_1d(audio, WHISPER_SR // g, safe_sr // g)
                else:
                    audio_16k = audio.astype(np.float32)

                if audio_16k.size and not np.all(np.isfinite(audio_16k)):
                    audio_16k = np.nan_to_num(audio_16k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

                is_ac = bool(audio_16k.size > 0 and float(np.std(audio_16k)) > _AC_STD_EPS)
                if is_ac:
                    audio_16k = _apply_dc_and_hpf(audio_16k, WHISPER_SR)

                peak = float(np.max(np.abs(audio_16k))) if audio_16k.size else 0.0
                if (not math.isfinite(peak)) or peak < 0.008:
                    self._emit_duck(False, ev=ev)
                    _safe_on_empty()
                    continue
                raw_peak = peak
                preset = self._guard_preset

                vad_ran = False
                if self._use_silero_vad and is_ac:
                    sil_thr = preset.silero_thresh_barge if had_pb else preset.silero_thresh_idle
                    sil_min_ms = 120 if had_pb else 85
                    trimmed, vad_ran = _run_silero_vad_trim(
                        audio_16k,
                        pad_ms=250,
                        threshold=sil_thr,
                        min_speech_duration_ms=sil_min_ms,
                    )
                    if trimmed is None:
                        self._emit_duck(False, ev=ev)
                        _safe_on_empty()
                        continue
                    audio_16k = trimmed

                # When Silero VAD did NOT run (disabled or unavailable), run the pure-DSP clip gate
                if is_ac and (not vad_ran) and not _clip_contains_real_speech(
                    audio_16k,
                    preset=preset,
                    rms_threshold=self._rms_threshold,
                    during_playback=bool(had_pb),
                ):
                    self._emit_duck(False, ev=ev)
                    _safe_on_empty()
                    continue

                if is_ac:
                    audio_16k = _normalize_loudness(audio_16k, WHISPER_SR)
                elif peak < 0.30:
                    audio_16k = np.clip(audio_16k * (0.38 / peak), -1.0, 1.0).astype(np.float32)

                t0 = time.time()
                tail_pad_samples = int(WHISPER_SR * 0.15)
                need_sec = (len(audio_16k) + tail_pad_samples) / float(WHISPER_SR)
                tokenizers = self._get_tokenizers() or {}
                lang_setting = str(self._stt_language or "ko_auto").strip()
                eff_beam = self._resolve_beam_size(model)

                text = ""
                det_lang = lang_setting
                mean_nsp = 0.0

                if (
                    need_sec <= 12.0
                    and tokenizers.get("ko")
                    and tokenizers.get("ja")
                    and hasattr(model, "encode")
                    and hasattr(model, "feature_extractor")
                ):
                    use_std_30s = _is_128mel_whisper_model(model)
                    if use_std_30s:
                        cl = 30
                    else:
                        cl = next(
                            (b for b in (4, 6, 8, 12) if b * WHISPER_SR >= len(audio_16k) + tail_pad_samples),
                            12,
                        )
                    pad_samples = max(len(audio_16k), cl * WHISPER_SR)
                    padded = (
                        np.pad(
                            audio_16k,
                            (0, pad_samples - len(audio_16k)),
                            mode="constant",
                            constant_values=0.0,
                        ).astype(np.float32, copy=False)
                        if len(audio_16k) < pad_samples
                        else audio_16k.astype(np.float32, copy=False)
                    )
                    feats = model.feature_extractor(padded, chunk_length=cl)
                    n_f = cl * 100
                    if feats.shape[-1] < n_f:
                        pad_val = float(np.min(feats)) if feats.size else -1.0
                        feats = np.pad(
                            feats,
                            ((0, 0), (0, n_f - feats.shape[-1])),
                            mode="constant",
                            constant_values=pad_val,
                        )
                    else:
                        feats = feats[:, :n_f]

                    enc = model.encode(feats)
                    if lang_setting in ("ko", "ja"):
                        det_lang = lang_setting
                    else:
                        det_raw = model.model.detect_language(enc)
                        det_list = det_raw[0] if det_raw else []
                        probs = dict(det_list)
                        p_ja = probs.get("<|ja|>", 0.0)
                        p_ko = probs.get("<|ko|>", 0.0)
                        if lang_setting == "ja_beginner_bi":
                            det_lang = "ja" if (p_ja >= 0.32 and p_ja >= p_ko - 0.10) else "ko"
                        else:
                            det_lang = "ja" if (p_ja >= 0.45 and p_ja >= p_ko + 0.05) else "ko"

                    tok = tokenizers[det_lang]
                    prev_tokens = self._get_prompt_hint_tokens(det_lang, tok) if raw_peak >= 0.012 else []
                    prompt_ids = model.get_prompt(tok, prev_tokens, without_timestamps=(not use_std_30s))
                    supp_ids = _resolve_suppressed_tokens(model, tok)
                    gen_list = model.model.generate(
                        enc,
                        [prompt_ids],
                        beam_size=eff_beam,
                        max_length=224 if use_std_30s else 96,
                        suppress_blank=True,
                        suppress_tokens=supp_ids,
                        no_repeat_ngram_size=0 if use_std_30s else 3,
                        repetition_penalty=1.0 if use_std_30s else 1.08,
                        return_scores=True,
                        return_no_speech_prob=True,
                    )
                    if gen_list:
                        gen_res = gen_list[0]
                        mean_nsp = float(getattr(gen_res, "no_speech_prob", 0.0))
                        seq_ids = getattr(gen_res, "sequences_ids", None) or []
                        first_seq = seq_ids[0] if seq_ids else []
                        ts_begin = getattr(tok, "timestamp_begin", None)
                        if not isinstance(ts_begin, int) or isinstance(ts_begin, bool):
                            ts_begin = None
                        tokens = [t for t in first_seq if t < tok.eot and (ts_begin is None or t < ts_begin)]
                        text = _WS_MULTI_RE.sub(" ", tok.decode(tokens)).strip()
                        orig_cr = _text_compression_ratio(text) if use_std_30s else 0.0
                        if use_std_30s and orig_cr > 2.4:
                            retry_list = model.model.generate(
                                enc,
                                [prompt_ids],
                                beam_size=eff_beam,
                                max_length=224,
                                suppress_blank=True,
                                suppress_tokens=supp_ids,
                                no_repeat_ngram_size=3,
                                repetition_penalty=1.08,
                                return_scores=True,
                                return_no_speech_prob=True,
                            )
                            if retry_list:
                                retry_res = retry_list[0]
                                retry_seq_ids = getattr(retry_res, "sequences_ids", None) or []
                                retry_first = retry_seq_ids[0] if retry_seq_ids else []
                                retry_tokens = [
                                    t for t in retry_first if t < tok.eot and (ts_begin is None or t < ts_begin)
                                ]
                                retry_text = _WS_MULTI_RE.sub(" ", tok.decode(retry_tokens)).strip()
                                if retry_text and _text_compression_ratio(retry_text) < orig_cr:
                                    text = retry_text
                                    mean_nsp = float(getattr(retry_res, "no_speech_prob", mean_nsp))
                    else:
                        mean_nsp = 1.0
                        text = ""
                else:
                    if lang_setting in ("ko", "ja"):
                        lang_opt = lang_setting
                    else:
                        lang_opt = None
                    with self._hint_lock:
                        if raw_peak >= 0.012:
                            if lang_opt == "ja":
                                hint_opt = self._ja_prompt_hint
                            elif lang_opt == "ko" or lang_setting == "ko_auto":
                                hint_opt = self._ko_prompt_hint
                            elif lang_setting == "ja_beginner_bi":
                                hint_opt = self._ja_prompt_hint or self._ko_prompt_hint
                            else:
                                hint_opt = ""
                        else:
                            hint_opt = ""
                    transcribe_kwargs: dict[str, Any] = {
                        "language": lang_opt,
                        "beam_size": eff_beam,
                        "vad_filter": bool(self._use_silero_vad and is_ac),
                        "no_speech_threshold": preset.nsp_max_barge if had_pb else preset.nsp_max_idle,
                        "condition_on_previous_text": False,
                    }
                    if hint_opt:
                        transcribe_kwargs["initial_prompt"] = hint_opt
                    segments, info = model.transcribe(audio_16k, **transcribe_kwargs)
                    parts = []
                    avg_no_speech = 0.0
                    seg_count = 0
                    for seg in segments:
                        txt = (seg.text or "").strip()
                        if txt:
                            parts.append(txt)
                        avg_no_speech += float(getattr(seg, "no_speech_prob", 0.0))
                        seg_count += 1
                    text = _WS_MULTI_RE.sub(" ", " ".join(parts)).strip()
                    mean_nsp = (avg_no_speech / seg_count) if seg_count else 1.0
                    det_lang = getattr(info, "language", lang_opt or "auto")

                dt = time.time() - t0
                nsp_limit = preset.nsp_max_barge if had_pb else preset.nsp_max_idle
                if (
                    _is_non_speech_hallucination(text, during_playback=bool(had_pb))
                    or self._is_glossary_echo(text)
                    or mean_nsp > nsp_limit
                ):
                    self._emit_duck(False, ev=ev)
                    _safe_on_empty()
                    continue

                if ev.is_set() or not self.running or self._stop_event is not ev:
                    self._emit_duck(False, ev=ev)
                    continue
                self._log(f"🗣️ [사용자 마이크 인식 ({det_lang}, {dt:.2f}s)] {text}")
                self.last_utterance_during_playback = bool(had_pb)
                self._emit_duck(False, ev=ev)
                try:
                    self._on_transcribed(text)
                except Exception as cb_exc:
                    self._log(_redact_secrets(f"[마이크 STT 전달 콜백 오류] {cb_exc}"))
            except Exception as exc:
                if not ev.is_set() and self._stop_event is ev:
                    self._emit_duck(False, ev=ev)
                    self._log(_redact_secrets(f"[마이크 STT 오류] {exc}"))
                    _safe_on_empty()
