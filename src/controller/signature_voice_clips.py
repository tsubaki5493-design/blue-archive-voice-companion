"""
Original In-Game Signature Voice Clip Hybrid Engine (Full-Roster Multi-Take v2)
-------------------------------------------------------------------------------
Preserves iconic Blue Archive character signature catchphrases, laughs, and
vocal sound effects across the roster (Toki "피-스, 피-스", Aris "빠밤빠밤!",
Hoshino "으헤~", Koyuki "니하하하!", Mutsuki "쿠후후~", Kanoe "이히힛",
Nozomi "파햐햐!", Izuna "닌닌!", Makoto "키키킷!", Kasumi "와~핫핫핫!",
Sakurako "와피~!"/"뾰로롱~!", Koharu "야한 건 안 돼! 사형!", etc.) by lazily
extracting and caching exact studio-isolated vocal spans directly from the
user's local Steam `.molru` voice packs into
`%LOCALAPPDATA%\\VoiceCompanionData\\models\\<ID>\\<LANG>\\signature_clips\\`.

At runtime:
  1. `split_clause_with_signature_clips(...)` splits any spoken clause into ordered
     `("tts", text)` and `("sig", clip_key, matched_text)` segments using strict
     word-boundary, standalone-punctuation, and meta-mention guards.
  2. When local studio clips are available, standalone signature clauses play at
     0ms latency / 0 TTS credits, and inline composite clauses seamlessly stitch
     loudness-matched original studio audio between surrounding TTS segments.
     Recurring catchphrases/laughs with multiple curated studio takes rotate
     round-robin so repeated laughs never sound mechanical.
  3. When Steam assets are unavailable (e.g. Steam-free public release users),
     `enhance_signature_tts_fallback(...)` upgrades TTS-only prosody without
     mutating displayed subtitles.
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import soundfile as sf

from src.controller.colab_s2pro_backend import soft_limit_pcm_f32
from src.controller.signature_voice_catalog import (
    CHARACTER_SIGNATURE_SPECS,
    SignatureClipSource,
    SignatureClipSpec,
)
from src.extractor.ba_molru_extractor import (
    extract_ogg_streams_from_molru,
    find_character_molru_files,
    is_safe_entity_id,
    load_or_build_catalog,
    resolve_ba_game_dir,
)
from src.utils.app_paths import get_cache_dir, get_user_models_dir

__all__ = [
    "CHARACTER_SIGNATURE_SPECS",
    "DEFAULT_INTER_SEGMENT_GAP_SEC",
    "DEFAULT_TTS_ACTIVE_RMS",
    "SIGNATURE_CLIP_VERSION",
    "TARGET_SR",
    "ClauseSegment",
    "SignatureClipSource",
    "SignatureClipSpec",
    "SignatureVoiceClipManager",
    "enhance_signature_tts_fallback",
    "get_signature_specs",
    "has_signature_specs",
    "list_supported_characters",
    "match_signature_clip_loudness",
    "measure_active_speech_rms",
    "normalize_signature_lang",
    "split_clause_with_signature_clips",
]

SIGNATURE_CLIP_VERSION = 2
TARGET_SR = 44100
DEFAULT_TTS_ACTIVE_RMS = 0.22  # ~ -13.1 dBFS (Fish Audio S2/S2.1 median speech RMS)
DEFAULT_INTER_SEGMENT_GAP_SEC = 0.14


@dataclass(frozen=True)
class ClauseSegment:
    kind: str  # "tts" or "sig"
    text: str
    clip_key: str = ""
    label: str = ""


# Boundary & anti-false-positive helpers
_KO_WORD_CHAR_RE = re.compile(r"[가-힣A-Za-z0-9]")
_JP_WORD_CHAR_RE = re.compile(r"[ぁ-んァ-ヶ一-龥A-Za-z0-9ー]")

# If a Korean catchphrase is immediately followed (after whitespace) by meta-reference
# grammar (e.g. "피스 피스 하는 게", "피스 피스라고", "브이 포즈"), keep it in normal TTS.
_KO_META_FOLLOW_RE = re.compile(
    r"^\s+(?:하[는고면며자지]|해[야서요]?|했[어었습]|할\b|라고|이라|같은|처럼|소리|포즈|대사|말투|흉내|동작|집행|선고|결정)"
)
_JP_META_FOLLOW_RE = re.compile(
    r"^\s*(?:って|と(?:いう|言|いっ)|の(?:真似|ポーズ|台詞|言い方)|を(?:する|して|や|言))"
)

# Standalone punctuation guards for short single-word catchphrases ("브이", "뿅", "으헤~", "아앙?!")
_LEFT_PUNCT_BOUNDARY_RE = re.compile(r"(?:^|[.,!?…，。！？、~〜～—\-\"'「『（(\n])\s*$")
_RIGHT_PUNCT_BOUNDARY_RE = re.compile(r"^\s*(?:$|[.,!?…，。！？、~〜～—\-\"'」』）)\n])")
_ENDS_WITH_PUNCT_RE = re.compile(r"[.,!?…，。！？、~〜～—\-\"'」』）)\n]$")
_HARD_STOP_END_RE = re.compile(r"[.。!?！？…]$")

_TRAILING_SIG_PUNCT_RE = re.compile(r"^[\-~—〜～~…。\.!?！？]+")
_TRAILING_COMMA_KO_RE = re.compile(r"[,，、]\s*$")
_HAS_SPEAKABLE_TEXT_RE = re.compile(r"[가-힣ぁ-んァ-ヶ一-龥A-Za-z0-9]")


def normalize_signature_lang(lang: str) -> str:
    raw = str(lang or "").strip().upper()
    if raw in ("KO", "KR"):
        return "KR"
    return "JP"


def get_signature_specs(char_id: str, lang: str) -> tuple[SignatureClipSpec, ...]:
    cid = str(char_id or "").strip()
    nlang = normalize_signature_lang(lang)
    return CHARACTER_SIGNATURE_SPECS.get((cid, nlang), ())


def has_signature_specs(char_id: str, lang: str) -> bool:
    return bool(get_signature_specs(char_id, lang))


def list_supported_characters(lang: str | None = None) -> list[str]:
    if lang is None:
        return sorted({cid for cid, _ in CHARACTER_SIGNATURE_SPECS})
    nlang = normalize_signature_lang(lang)
    return sorted({cid for cid, lg in CHARACTER_SIGNATURE_SPECS if lg == nlang})


def _take_wav_path(cdir: Path, clip_key: str, take_idx: int) -> Path:
    if take_idx <= 0:
        return cdir / f"{clip_key}.wav"
    return cdir / f"{clip_key}__v{take_idx + 1}.wav"


def measure_active_speech_rms(audio_f32: np.ndarray, *, gate_dbfs: float = -35.0) -> float:
    """Measure active-speech RMS on frames above `gate_dbfs` (robust to leading/trailing silence)."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    gate = float(10.0 ** (gate_dbfs / 20.0))
    mask = np.abs(arr) >= gate
    if np.any(mask):
        return float(np.sqrt(np.mean(arr[mask] ** 2)))
    return float(np.sqrt(np.mean(arr**2)))


def match_signature_clip_loudness(
    clip_f32: np.ndarray,
    target_active_rms: float = DEFAULT_TTS_ACTIVE_RMS,
    *,
    min_gain: float = 0.45,
    max_gain: float = 1.85,
) -> np.ndarray:
    """Loudness-match a studio signature clip to surrounding TTS speech RMS with transparent soft limiting."""
    arr = np.asarray(clip_f32, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    src_rms = measure_active_speech_rms(arr)
    tgt_rms = float(target_active_rms)
    if (not np.isfinite(tgt_rms)) or tgt_rms <= 0.01:
        tgt_rms = DEFAULT_TTS_ACTIVE_RMS
    tgt_rms = max(0.06, min(0.36, tgt_rms))
    if src_rms <= 1e-5:
        return arr.copy()
    gain = max(float(min_gain), min(float(max_gain), tgt_rms / src_rms))
    return soft_limit_pcm_f32(arr * np.float32(gain), knee=0.82, ceiling=0.95)


def _isolate_speech_in_window(
    y: np.ndarray,
    sr: int,
    window_sec: tuple[float, float],
    *,
    threshold_dbfs: float = -45.0,
    lead_pad_ms: float = 35.0,
    tail_pad_ms: float = 55.0,
    fade_ms: float = 8.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Slice exact active speech inside `window_sec`, apply 65Hz HPF and smooth raised-cosine fades."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if sr <= 0 or arr.size == 0:
        return np.zeros(0, dtype=np.float32), (0.0, 0.0)

    w0 = max(0, int(round(max(0.0, float(window_sec[0])) * sr)))
    w1 = min(arr.size, int(round(max(float(window_sec[0]), float(window_sec[1])) * sr)))
    if w1 <= w0:
        return np.zeros(0, dtype=np.float32), (0.0, 0.0)

    win = arr[w0:w1]
    frame_len = max(1, int(round(sr * 0.010)))
    n_frames = win.size // frame_len
    thresh = float(10.0 ** (threshold_dbfs / 20.0))

    start_rel = -1
    end_rel = -1
    if n_frames >= 1:
        frames = win[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        active = np.where(frame_rms > thresh)[0]
        if active.size > 0:
            start_rel = int(active[0]) * frame_len
            end_rel = min(win.size, (int(active[-1]) + 1) * frame_len)
            rem = win[n_frames * frame_len :]
            if rem.size > 0 and float(np.sqrt(np.mean(rem**2))) > thresh:
                end_rel = win.size

    if start_rel < 0 or end_rel <= start_rel:
        return np.zeros(0, dtype=np.float32), (0.0, 0.0)

    abs_start = w0 + start_rel
    abs_end = w0 + end_rel
    lead_n = max(0, int(round(sr * (lead_pad_ms / 1000.0))))
    tail_n = max(0, int(round(sr * (tail_pad_ms / 1000.0))))
    s0 = max(w0, abs_start - lead_n)
    s1 = min(w1, abs_end + tail_n)

    clip = arr[s0:s1].astype(np.float32, copy=True)
    clip -= float(np.mean(clip))

    # Zero-phase 65Hz Butterworth HPF to strip DC / low rumble without altering vocal timbre
    if clip.size >= 64 and sr > 200:
        try:
            from scipy.signal import butter, sosfiltfilt

            sos = butter(2, 65.0 / (sr * 0.5), btype="highpass", output="sos")
            clip = sosfiltfilt(sos, clip).astype(np.float32)
        except Exception:
            pass

    fade_n = min(max(4, int(round(sr * (fade_ms / 1000.0)))), clip.size // 6)
    if fade_n > 1:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))).astype(np.float32)
        clip[:fade_n] *= ramp
        clip[-fade_n:] *= ramp[::-1]

    clip = np.nan_to_num(clip, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return clip, (round(abs_start / float(sr), 3), round(abs_end / float(sr), 3))


def _atomic_write_wav(target: Path, data: np.ndarray, sr: int) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink WAV: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sig_", suffix=".wav", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(tmp_path, data, int(sr), subtype="PCM_16")
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink manifest: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sig_", suffix=".json", dir=str(target.parent))
    fd_closed = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd_closed = True
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_tts_fragment(raw_frag: str, *, before_sig: bool, lang: str) -> str:
    """Clean leftover punctuation on TTS segments adjacent to extracted signature clips."""
    s = str(raw_frag or "").strip()
    if not s:
        return ""
    # Strip orphan leading punctuation left behind after a preceding signature clip
    s = re.sub(r"^[\s,，、\.。;；]+", "", s).strip()
    if not s or not _HAS_SPEAKABLE_TEXT_RE.search(s):
        return ""
    if before_sig:
        # Turn trailing comma into calm downward period so TTS finishes naturally before the signature beat
        if _TRAILING_COMMA_KO_RE.search(s):
            end_mark = "." if normalize_signature_lang(lang) == "KR" else "。"
            s = _TRAILING_COMMA_KO_RE.sub(end_mark, s).strip()
    return s


def split_clause_with_signature_clips(
    char_id: str,
    lang: str,
    text: str,
    available_clip_keys: Iterable[str] | None = None,
) -> list[ClauseSegment]:
    """
    Split a spoken clause into ordered `ClauseSegment("tts", ...)` and `ClauseSegment("sig", ...)` parts.

    Only specs whose `clip_key` is in `available_clip_keys` (or all specs if `available_clip_keys is None`)
    participate. Returns `[ClauseSegment("tts", text)]` unchanged when no valid signature matches.
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    nlang = normalize_signature_lang(lang)
    specs = get_signature_specs(char_id, nlang)
    if not specs:
        return [ClauseSegment(kind="tts", text=raw)]

    avail_set = set(available_clip_keys) if available_clip_keys is not None else None
    active_specs = [sp for sp in specs if (avail_set is None or sp.clip_key in avail_set)]
    if not active_specs:
        return [ClauseSegment(kind="tts", text=raw)]

    word_re = _KO_WORD_CHAR_RE if nlang == "KR" else _JP_WORD_CHAR_RE
    meta_follow_re = _KO_META_FOLLOW_RE if nlang == "KR" else _JP_META_FOLLOW_RE

    # Collect non-overlapping matches in spec priority order (longest/compound first)
    occupied: list[tuple[int, int]] = []
    accepted: list[tuple[int, int, SignatureClipSpec, str]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied)

    for sp in active_specs:
        for m in sp.pattern.finditer(raw):
            ms, me = m.start(), m.end()
            if _overlaps(ms, me):
                continue

            # 1) Strict left/right word-character boundary (blocks "오피스", "원피스", "피스피스를", "브이로그", "뿅망치", "却下決定")
            #    When the pattern itself consumed trailing/leading punctuation (e.g. JP "パンパカパーン！アリス"),
            #    that punctuation already forms a clean boundary before the next word character.
            if ms > 0 and word_re.match(raw[ms]) and word_re.match(raw[ms - 1]):
                continue
            if me < len(raw) and word_re.match(raw[me - 1]) and word_re.match(raw[me]):
                continue

            left_ctx = raw[:ms]
            right_ctx = raw[me:]

            # 2) Consume trailing punctuation attached directly to the signature (e.g. "피스 피스." / "피스, 피스-")
            tail_m = _TRAILING_SIG_PUNCT_RE.match(right_ctx)
            ext_end = me + (tail_m.end() if tail_m else 0)
            post_ctx = raw[ext_end:]
            matched_span = raw[ms:ext_end]

            # 3) Standalone punctuation guard for short single-word catchphrases ("브이", "뿅", "으헤~", "아앙?!")
            if sp.require_standalone_punct:
                if not _LEFT_PUNCT_BOUNDARY_RE.search(left_ctx):
                    continue
                if not (_ENDS_WITH_PUNCT_RE.search(matched_span) or _RIGHT_PUNCT_BOUNDARY_RE.match(right_ctx)):
                    continue

            # 4) Anti-meta-mention guard (only when there was no hard sentence stop right after the catchphrase)
            has_hard_stop = bool(_HARD_STOP_END_RE.search(matched_span))
            if (not has_hard_stop) and meta_follow_re.match(post_ctx):
                continue

            occupied.append((ms, ext_end))
            accepted.append((ms, ext_end, sp, matched_span.strip()))

    if not accepted:
        return [ClauseSegment(kind="tts", text=raw)]

    accepted.sort(key=lambda item: item[0])
    segments: list[ClauseSegment] = []
    cursor = 0
    for ms, ext_end, sp, matched_txt in accepted:
        if ms > cursor:
            frag = _clean_tts_fragment(raw[cursor:ms], before_sig=True, lang=nlang)
            if frag:
                segments.append(ClauseSegment(kind="tts", text=frag))
        segments.append(ClauseSegment(kind="sig", text=matched_txt, clip_key=sp.clip_key, label=sp.label))
        cursor = ext_end

    if cursor < len(raw):
        tail_frag = _clean_tts_fragment(raw[cursor:], before_sig=False, lang=nlang)
        if tail_frag:
            segments.append(ClauseSegment(kind="tts", text=tail_frag))

    return segments or [ClauseSegment(kind="tts", text=raw)]


# Steam-free & signature-model-aligned Korean prosody normalization rules
# Avoid mid-word `~` and `……` (which cause Fish Audio S2.1 breathy distortion);
# use canonical hyphen/comma phrasing or single Japanese Chōonpu `ー` (U+30FC) verified on S2.1
# while keeping temperature uncapped so emotional variations (shy/happy/whisper) remain alive.
# tuple: (compiled_pattern, replacement_text, speed_override, temp_cap, require_standalone_punct)
_KR_FALLBACK_RULES: dict[str, tuple[tuple[re.Pattern[str], str, float | None, float | None, bool], ...]] = {
    "Toki": (
        (
            re.compile(
                r"피[이\-—~〜]*스[\-—~〜]*(?:[\s,，、\.。…]+피[이\-—~〜]*스|피[이\-—~〜]*스)[\-—~〜]*"
            ),
            "피-스, 피-스",
            0.92,
            None,
            False,
        ),
        (
            re.compile(
                r"브[으\-—~〜]*이[\-—~〜]*(?:[\s,，、\.。…]+브[으\-—~〜]*이|브[으\-—~〜]*이)[\-—~〜]*"
            ),
            "브-이, 브-이",
            0.92,
            None,
            False,
        ),
    ),
    "Aris": (
        (
            re.compile(r"(?:빠밤|뽜밤|빰빠|빠바|팡파)[\s,\-~—]*(?:빠밤|뽜밤|카밤|카판|밤|바밤)[!\-~—~〜]*"),
            "빠밤 빠바ー암!",
            None,
            None,
            False,
        ),
    ),
    "Mika": (
        (
            re.compile(r"(?:야|얏)호[~!\-]*"),
            "야후ー!",
            None,
            None,
            True,
        ),
    ),
    "Ritsu": (
        (
            re.compile(r"얏호[~!\-]*"),
            "야호ー!",
            None,
            None,
            True,
        ),
    ),
    "Ichika": (
        (
            re.compile(r"얏호[~!\-]*"),
            "야호ー!",
            None,
            None,
            True,
        ),
    ),
    "Rabu": (
        (
            re.compile(r"얏호[~!\-]*"),
            "야호ー!",
            None,
            None,
            True,
        ),
    ),
    "Hoshino": (
        (
            re.compile(r"(?:우|으)헤[\-~—~〜!…]+"),
            "으헤ー",
            0.92,
            None,
            True,
        ),
    ),
    "Koyuki": (
        (
            re.compile(r"니하+하+[핫하]*[\-~—~〜!]*"),
            "니하하하!",
            None,
            None,
            False,
        ),
    ),
    "Mutsuki": (
        (
            re.compile(r"쿠후+후+[훗후]*[~!\-…]*"),
            "쿠후후ー",
            None,
            None,
            True,
        ),
    ),
    "Izuna": (
        (
            re.compile(r"닌[\s,]*닌[~!\-]*"),
            "닌! 닌!",
            None,
            None,
            False,
        ),
    ),
    "Sakurako": (
        (
            re.compile(r"(?:와피+|왓피+)[~!\-]*"),
            "와ー피!",
            0.94,
            None,
            True,
        ),
    ),
    "Kasumi": (
        (
            re.compile(r"(?:와[~]*핫+핫*|와하+하*핫*)[!~]*"),
            "와ー 핫핫핫!",
            None,
            None,
            True,
        ),
    ),
    "Makoto": (
        (
            re.compile(r"(?:키키킷|키키킥)[~!\-]*"),
            "키키, 킷!",
            None,
            None,
            True,
        ),
    ),
    "Nozomi": (
        (
            re.compile(r"파햐+[햐햣하]*[~!\-]*"),
            "パヒャヒャッ！",
            None,
            None,
            True,
        ),
    ),
    "Kanoe": (
        (
            re.compile(r"이히+힛?[~!\-…]*"),
            "이히힛",
            None,
            None,
            True,
        ),
    ),
}


def enhance_signature_tts_fallback(
    char_id: str,
    lang: str,
    tts_text: str,
) -> tuple[str, float | None, float | None]:
    """
    Pure-TTS fallback when Steam studio signature clips are unavailable.
    Improves Korean elongation/pauses for flagship signature catchphrases inside `tts_text` ONLY
    (leaving subtitles untouched) and optionally recommends `(speed_override, temp_cap)`.
    """
    raw = str(tts_text or "").strip()
    cid = str(char_id or "").strip()
    if not raw or normalize_signature_lang(lang) != "KR":
        return raw, None, None
    rules = _KR_FALLBACK_RULES.get(cid)
    if not rules:
        return raw, None, None

    changed = False
    out = raw
    best_spd: float | None = None
    best_temp: float | None = None

    def _replace_non_meta(
        pattern: re.Pattern[str],
        repl_str: str,
        src: str,
        require_standalone: bool,
    ) -> tuple[str, bool]:
        hit = False
        parts: list[str] = []
        last = 0
        for m in pattern.finditer(src):
            ms, me = m.start(), m.end()
            if ms > 0 and _KO_WORD_CHAR_RE.match(src[ms]) and _KO_WORD_CHAR_RE.match(src[ms - 1]):
                continue
            if me < len(src) and _KO_WORD_CHAR_RE.match(src[me - 1]) and _KO_WORD_CHAR_RE.match(src[me]):
                continue
            left_ctx = src[:ms]
            right_ctx = src[me:]
            tail_m = _TRAILING_SIG_PUNCT_RE.match(right_ctx)
            ext_end = me + (tail_m.end() if tail_m else 0)
            post_ctx = src[ext_end:]
            matched_span = src[ms:ext_end]
            if require_standalone:
                if not _LEFT_PUNCT_BOUNDARY_RE.search(left_ctx):
                    continue
                if not (_ENDS_WITH_PUNCT_RE.search(matched_span) or _RIGHT_PUNCT_BOUNDARY_RE.match(right_ctx)):
                    continue
            if (not _HARD_STOP_END_RE.search(matched_span)) and _KO_META_FOLLOW_RE.match(post_ctx):
                continue
            parts.append(src[last:ms])
            parts.append(repl_str)
            last = me
            hit = True
        if not hit:
            return src, False
        parts.append(src[last:])
        return "".join(parts), True

    for pat, repl_str, spd_ovr, temp_cap, req_standalone in rules:
        out, hit = _replace_non_meta(pat, repl_str, out, req_standalone)
        if hit:
            changed = True
            if spd_ovr is not None:
                best_spd = spd_ovr if best_spd is None else min(best_spd, spd_ovr)
            if temp_cap is not None:
                best_temp = temp_cap if best_temp is None else min(best_temp, temp_cap)

    if not changed:
        return raw, None, None
    return out, best_spd, best_temp


class SignatureVoiceClipManager:
    """
    Thread-safe lazy extractor, multi-take round-robin rotator, and in-memory PCM
    cache for local Steam studio signature clips.
    Zero overhead and zero errors when Steam is not installed.
    """

    def __init__(
        self,
        *,
        steam_dir_getter: Callable[[], str | Path | None] | None = None,
        models_dir_getter: Callable[[], Path] | None = None,
        catalog_cache_path: Path | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self._steam_dir_getter = steam_dir_getter
        self._models_dir_getter = models_dir_getter or get_user_models_dir
        self._catalog_cache_path = catalog_cache_path
        self._log_cb = log_cb
        self._lock = threading.RLock()
        self._pcm_cache: dict[tuple[str, str, str], list[tuple[np.ndarray, int]]] = {}
        self._take_cursor: dict[tuple[str, str, str], int] = {}
        self._ensured_pairs: set[tuple[str, str]] = set()
        self._unavailable_pairs: set[tuple[str, str]] = set()

    def _log(self, msg: str) -> None:
        if callable(self._log_cb):
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _clips_dir(self, char_id: str, lang: str) -> Path:
        if not is_safe_entity_id(char_id):
            raise ValueError(f"Invalid character id: {char_id!r}")
        nlang = normalize_signature_lang(lang)
        return Path(self._models_dir_getter()) / char_id / nlang / "signature_clips"

    def _resolve_steam_dir(self, steam_dir_override: str | Path | None = None) -> Path | None:
        hint = steam_dir_override
        if not hint and callable(self._steam_dir_getter):
            try:
                hint = self._steam_dir_getter()
            except Exception:
                hint = None
        try:
            return resolve_ba_game_dir(Path(hint) if hint else None)
        except Exception:
            return None

    def _resolve_catalog_cache_path(self) -> Path:
        if self._catalog_cache_path is not None:
            return Path(self._catalog_cache_path)
        return get_cache_dir() / "signature_media_catalog.json"

    def _load_existing_clips(self, char_id: str, lang: str) -> dict[str, list[tuple[np.ndarray, int]]]:
        nlang = normalize_signature_lang(lang)
        specs = get_signature_specs(char_id, nlang)
        if not specs:
            return {}
        cdir = self._clips_dir(char_id, nlang)
        manifest_path = cdir / "signature_manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return {}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if int(manifest.get("version", 0) or 0) != SIGNATURE_CLIP_VERSION:
            return {}

        loaded: dict[str, list[tuple[np.ndarray, int]]] = {}
        for sp in specs:
            takes: list[tuple[np.ndarray, int]] = []
            max_takes = max(1, len(sp.sources))
            for take_idx in range(max_takes):
                wav_path = _take_wav_path(cdir, sp.clip_key, take_idx)
                if not wav_path.is_file() or wav_path.is_symlink():
                    continue
                try:
                    y, sr = sf.read(wav_path, dtype="float32")
                    if y.ndim == 2:
                        y = np.mean(y, axis=1, dtype=np.float32)
                    if y.size > 0 and sr > 0:
                        takes.append((y.astype(np.float32, copy=False), int(sr)))
                except Exception:
                    continue
            if takes:
                loaded[sp.clip_key] = takes
        return loaded

    def ensure_clips_extracted(
        self,
        char_id: str,
        lang: str,
        *,
        steam_dir_override: str | Path | None = None,
        force: bool = False,
        catalog_override: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """
        Ensure signature studio WAVs exist on disk for `(char_id, lang)` by extracting
        any missing clips/takes directly from local Steam `.molru` voice packs.
        Returns `{clip_key: primary_wav_path}` for all available clips.
        """
        cid = str(char_id or "").strip()
        nlang = normalize_signature_lang(lang)
        specs = get_signature_specs(cid, nlang)
        if not specs or not is_safe_entity_id(cid):
            return {}

        pair = (cid, nlang)
        with self._lock:
            cdir = self._clips_dir(cid, nlang)
            if not force:
                existing = self._load_existing_clips(cid, nlang)
                all_complete = len(existing) == len(specs) and all(
                    len(existing.get(sp.clip_key, ())) >= len(sp.sources) for sp in specs
                )
                if all_complete:
                    for k, val in existing.items():
                        self._pcm_cache[(cid, nlang, k)] = val
                    self._ensured_pairs.add(pair)
                    return {k: _take_wav_path(cdir, k, 0) for k in existing}
                if pair in self._unavailable_pairs and not steam_dir_override:
                    for k, val in existing.items():
                        self._pcm_cache[(cid, nlang, k)] = val
                    return {k: _take_wav_path(cdir, k, 0) for k in existing}

            game_dir = self._resolve_steam_dir(steam_dir_override=steam_dir_override)
            if game_dir is None:
                self._unavailable_pairs.add(pair)
                existing = self._load_existing_clips(cid, nlang)
                for k, val in existing.items():
                    self._pcm_cache[(cid, nlang, k)] = val
                return {k: _take_wav_path(cdir, k, 0) for k in existing}

            if catalog_override is not None:
                catalog = catalog_override
            else:
                try:
                    catalog = load_or_build_catalog(game_dir, self._resolve_catalog_cache_path())
                except Exception as exc:
                    self._log(f"[시그니처 보이스] Steam 카탈로그 로드 건너뜀: {exc}")
                    self._unavailable_pairs.add(pair)
                    return {}

            packs_needed = sorted({src.molru_pack for sp in specs for src in sp.sources})
            molru_files = find_character_molru_files(
                game_dir,
                cid,
                nlang,
                explicit_packs=packs_needed,
            )
            pack_to_file = {mf.stem.upper(): mf for mf in molru_files}

            extracted_paths: dict[str, Path] = {}
            manifest_clips: dict[str, dict[str, Any]] = {}
            pack_streams_cache: dict[str, tuple[list[dict[str, Any]], list[tuple[int, int, bytes]]]] = {}

            for sp in specs:
                spec_takes_pcm: list[tuple[np.ndarray, int]] = []
                spec_takes_meta: list[dict[str, Any]] = []
                primary_wav: Path | None = None

                for src in sp.sources:
                    pack_key = src.molru_pack.upper()
                    mf = pack_to_file.get(pack_key)
                    if mf is None:
                        continue
                    if pack_key not in pack_streams_cache:
                        want_bare = f"/{pack_key.lower()}"
                        want_ext = f"/{pack_key.lower()}.molru"

                        def _key_matches(cat_key: str) -> bool:
                            norm = cat_key.replace("\\", "/").lower()
                            return norm.endswith(want_bare) or norm.endswith(want_ext)

                        matching_keys = [
                            k for k in catalog.keys() if _key_matches(k) and "gamedata" in k.lower()
                        ]
                        if not matching_keys:
                            matching_keys = [k for k in catalog.keys() if _key_matches(k)]
                        entries = catalog[matching_keys[0]] if matching_keys else []
                        try:
                            streams = extract_ogg_streams_from_molru(mf.read_bytes())
                        except Exception:
                            streams = []
                        pack_streams_cache[pack_key] = (entries, streams)

                    entries, streams = pack_streams_cache[pack_key]
                    target_ogg: bytes | None = None
                    want_low = src.external_file.lower()
                    for idx, st in enumerate(streams):
                        if idx < len(entries):
                            ef = str(entries[idx].get("external_file") or "").lower()
                            if ef == want_low:
                                target_ogg = st[2]
                                break
                    if target_ogg is None:
                        continue

                    try:
                        y, sr = sf.read(io.BytesIO(target_ogg), dtype="float32")
                    except Exception:
                        continue

                    clip_f32, span_sec = _isolate_speech_in_window(y, int(sr), src.window_sec)
                    if clip_f32.size == 0:
                        continue

                    take_idx = len(spec_takes_pcm)
                    wav_path = _take_wav_path(cdir, sp.clip_key, take_idx)
                    try:
                        _atomic_write_wav(wav_path, clip_f32, int(sr))
                    except Exception:
                        continue

                    if primary_wav is None:
                        primary_wav = wav_path
                    spec_takes_pcm.append((clip_f32, int(sr)))
                    spec_takes_meta.append(
                        {
                            "file": wav_path.name,
                            "molru_pack": src.molru_pack,
                            "external_file": src.external_file,
                            "span_sec": list(span_sec),
                            "duration_sec": round(clip_f32.size / float(sr), 3),
                            "sample_rate": int(sr),
                            "active_rms": round(measure_active_speech_rms(clip_f32), 5),
                        }
                    )

                if spec_takes_pcm and primary_wav is not None:
                    self._pcm_cache[(cid, nlang, sp.clip_key)] = spec_takes_pcm
                    extracted_paths[sp.clip_key] = primary_wav
                    manifest_clips[sp.clip_key] = {
                        "label": sp.label,
                        "take_count": len(spec_takes_pcm),
                        "molru_pack": spec_takes_meta[0]["molru_pack"],
                        "external_file": spec_takes_meta[0]["external_file"],
                        "span_sec": spec_takes_meta[0]["span_sec"],
                        "duration_sec": spec_takes_meta[0]["duration_sec"],
                        "sample_rate": spec_takes_meta[0]["sample_rate"],
                        "active_rms": spec_takes_meta[0]["active_rms"],
                        "takes": spec_takes_meta,
                    }

            if manifest_clips:
                total_takes = sum(int(v.get("take_count", 1)) for v in manifest_clips.values())
                manifest_payload = {
                    "version": SIGNATURE_CLIP_VERSION,
                    "char_id": cid,
                    "lang": nlang,
                    "updated_at": round(time.time(), 3),
                    "clips": manifest_clips,
                }
                try:
                    _atomic_write_json(cdir / "signature_manifest.json", manifest_payload)
                except Exception:
                    pass
                self._ensured_pairs.add(pair)
                self._unavailable_pairs.discard(pair)
                self._log(
                    f"🎵 [원본 시그니처 보이스 준비 완료] {cid}/{nlang} {len(manifest_clips)}종 {total_takes}테이크 "
                    f"({', '.join(v['label'] for v in manifest_clips.values())})"
                )
            else:
                self._unavailable_pairs.add(pair)

            return extracted_paths

    def preextract_all_signature_clips(
        self,
        *,
        steam_dir_override: str | Path | None = None,
        force: bool = False,
        langs: Iterable[str] | None = None,
    ) -> dict[tuple[str, str], dict[str, Path]]:
        """
        Batch-extract studio signature clips for every cataloged `(char_id, lang)` pair,
        loading the Steam MediaCatalog only once.
        """
        lang_filter = {normalize_signature_lang(x) for x in langs} if langs is not None else None
        game_dir = self._resolve_steam_dir(steam_dir_override=steam_dir_override)
        if game_dir is None:
            return {}
        catalog = load_or_build_catalog(game_dir, self._resolve_catalog_cache_path())
        results: dict[tuple[str, str], dict[str, Path]] = {}
        for cid, nlang in sorted(CHARACTER_SIGNATURE_SPECS.keys()):
            if lang_filter is not None and nlang not in lang_filter:
                continue
            res = self.ensure_clips_extracted(
                cid,
                nlang,
                steam_dir_override=game_dir,
                force=force,
                catalog_override=catalog,
            )
            results[(cid, nlang)] = res
        return results

    def get_available_clip_keys(
        self,
        char_id: str,
        lang: str,
        *,
        steam_dir_override: str | Path | None = None,
    ) -> set[str]:
        cid = str(char_id or "").strip()
        nlang = normalize_signature_lang(lang)
        specs = get_signature_specs(cid, nlang)
        if not specs:
            return set()
        pair = (cid, nlang)
        with self._lock:
            if pair not in self._ensured_pairs and (pair not in self._unavailable_pairs or steam_dir_override):
                self.ensure_clips_extracted(cid, nlang, steam_dir_override=steam_dir_override)
            return {sp.clip_key for sp in specs if self._pcm_cache.get((cid, nlang, sp.clip_key))}

    def get_clip_take_count(self, char_id: str, lang: str, clip_key: str) -> int:
        cid = str(char_id or "").strip()
        nlang = normalize_signature_lang(lang)
        key = (cid, nlang, str(clip_key or "").strip())
        with self._lock:
            return len(self._pcm_cache.get(key, ()))

    def get_clip_pcm(
        self,
        char_id: str,
        lang: str,
        clip_key: str,
        *,
        target_active_rms: float = DEFAULT_TTS_ACTIVE_RMS,
        steam_dir_override: str | Path | None = None,
    ) -> tuple[np.ndarray, int] | None:
        """
        Return loudness-matched `(mono_float32, sample_rate)` for `(char_id, lang, clip_key)` or `None`.
        Automatically rotates round-robin across multiple studio takes when available.
        """
        cid = str(char_id or "").strip()
        nlang = normalize_signature_lang(lang)
        key = (cid, nlang, str(clip_key or "").strip())
        with self._lock:
            pair = (cid, nlang)
            if key not in self._pcm_cache and pair not in self._ensured_pairs:
                self.ensure_clips_extracted(cid, nlang, steam_dir_override=steam_dir_override)
            takes = self._pcm_cache.get(key)
            if not takes:
                return None
            idx = self._take_cursor.get(key, 0) % len(takes)
            self._take_cursor[key] = (idx + 1) % len(takes)
            raw_f32, sr = takes[idx]
        matched = match_signature_clip_loudness(raw_f32, target_active_rms=target_active_rms)
        return matched, int(sr)
