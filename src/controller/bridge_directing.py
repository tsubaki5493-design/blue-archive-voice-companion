"""
Bridge Shared Constants, Audio Resampler, Persona Directing & Character Loaders
-------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Pure Public Core bottom
layer imported by all bridge mixins and re-exported 100% by `aru_fish_bridge.py`.
Zero circular imports and zero Local Pro imports.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from math import ceil, gcd
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
import sounddevice as sd

from src.controller import persona_enhancer as _persona_enhancer_mod
from src.controller.gemini_connector import extract_voice_tag_prefix
from src.controller.persona_enhancer import (
    build_character_dna_block,
    build_fanon_enhancement_block,
    build_korean_native_voice_prompt,
    build_per_turn_persona_anchor,
    compress_shared_voice_boilerplate,
    compute_variant_tts_prosody,
    has_character_dna_header,
)
from src.controller.persona_trait_weights import (
    apply_layer3_guard_yield,
    build_trait_weights_prompt_block,
    compute_trait_weights_tts_bias,
    is_trait_profile_active,
)
from src.controller.settings_dialog import PERSONA_VARIANT_LABELS
from src.controller.signature_voice_clips import enhance_signature_tts_fallback
from src.utils.app_paths import (
    get_cache_dir,
    get_user_data_dir,
    is_public_release_mode,
    load_user_config,
    save_user_config,
)
from src.utils.common import (
    redact_secrets_safe as _redact_secrets,
    validate_fish_api_url as _validate_fish_api_url,
)
from src.utils.settings_recovery import (
    ConfigLoadReport,
    load_user_config_with_report,
)
from src.utils.ui_scroll import clamp_window_position

ROOT_DIR = Path(__file__).resolve().parents[2]
CHARACTERS_DIR = ROOT_DIR / "config" / "characters"
MOMOTALK_PROFILES_PATH = ROOT_DIR / "config" / "momotalk_profiles.json"
_RESAMPLE_POLY_FN: Any = None


class _NoColabError(Exception):
    """Sentinel exception type used when optional Local Pro Colab modules are absent."""


_ARU_BRIDGE_FILE = (Path(__file__).resolve().parent / "aru_fish_bridge.py").resolve()


def _resolve_aru_bridge_module() -> Any:
    """Resolve `aru_fish_bridge` whether imported normally or executed as `__main__`."""
    mod = sys.modules.get("src.controller.aru_fish_bridge")
    if mod is not None:
        return mod
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        main_file = getattr(main_mod, "__file__", None)
        if main_file:
            try:
                if Path(main_file).resolve() == _ARU_BRIDGE_FILE:
                    return main_mod
            except OSError:
                pass
    return None


def _br_attr(name: str, fallback: Any = None) -> Any:
    """Resolve test-patched or optional Local Pro attributes from `aru_fish_bridge`."""
    mod = _resolve_aru_bridge_module()
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return fallback


def _resample_pcm_1d(audio: np.ndarray, up: int, down: int) -> np.ndarray:
    """Lazy-import `scipy.signal.resample_poly` on first audio resampling call (with numpy fallback if scipy is absent)."""
    global _RESAMPLE_POLY_FN
    if _RESAMPLE_POLY_FN is None:
        try:
            from scipy.signal import resample_poly as _sp_resample_poly

            _RESAMPLE_POLY_FN = _sp_resample_poly
        except ImportError:
            def _np_linear_resample(x: np.ndarray, u: int, d: int) -> np.ndarray:
                arr = np.asarray(x, dtype=np.float32).reshape(-1)
                if arr.size <= 1 or u <= 0 or d <= 0 or u == d:
                    return arr
                n_out = max(1, int(round(arr.size * (float(u) / float(d)))))
                xp = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
                xnew = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
                return np.interp(xnew, xp, arr).astype(np.float32)

            _RESAMPLE_POLY_FN = _np_linear_resample
    return _RESAMPLE_POLY_FN(audio, up, down).astype(np.float32)


class StreamingPolyphaseResampler:
    """
    Phase-continuous overlap-save polyphase FIR streaming resampler (e.g. 44.1kHz -> 48kHz WASAPI).
    Eliminates 43Hz metallic/buzzing chunk-boundary ringing caused by stateless per-chunk resample_poly
    while keeping lookahead latency at only ~3.3ms (147 samples at 44.1kHz).
    """

    def __init__(self, sr_from: int, sr_to: int) -> None:
        self.sr_from = int(sr_from)
        self.sr_to = int(sr_to)
        if self.sr_from == self.sr_to or self.sr_from <= 0 or self.sr_to <= 0:
            self.up = 1
            self.down = 1
            self.margin_in = 0
        else:
            g = gcd(self.sr_from, self.sr_to)
            self.up = self.sr_to // g
            self.down = self.sr_from // g
            min_ctx = max(32, int(ceil(20.0 * max(1.0, self.down / self.up))))
            self.margin_in = int(ceil(min_ctx / self.down)) * self.down
        self._prev_tail = np.empty(0, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.size == 0:
            return np.empty(0, dtype=np.float32)
        c32 = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(c32)):
            c32 = np.nan_to_num(c32, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        if self.up == self.down:
            return c32
        self._pending = np.concatenate([self._pending, c32]) if self._pending.size else c32
        avail = self._pending.size - self.margin_in
        n_emit_in = (avail // self.down) * self.down
        if n_emit_in <= 0:
            return np.empty(0, dtype=np.float32)
        left_len = self._prev_tail.size
        right_slice = self._pending[: n_emit_in + self.margin_in]
        win = np.concatenate([self._prev_tail, right_slice]) if left_len else right_slice
        y = _resample_pcm_1d(win, self.up, self.down)
        left_out = (left_len // self.down) * self.up
        emit_out = (n_emit_in // self.down) * self.up
        out = y[left_out : left_out + emit_out]
        emit_end_in = left_len + n_emit_in
        self._prev_tail = win[max(0, emit_end_in - self.margin_in) : emit_end_in].copy()
        self._pending = self._pending[n_emit_in:].copy()
        return out

    def flush(self) -> np.ndarray:
        if self.up == self.down or self._pending.size == 0:
            self._pending = np.empty(0, dtype=np.float32)
            return np.empty(0, dtype=np.float32)
        left_len = self._prev_tail.size
        win = np.concatenate([self._prev_tail, self._pending]) if left_len else self._pending
        y = _resample_pcm_1d(win, self.up, self.down)
        left_out = (left_len // self.down) * self.up
        self._prev_tail = np.empty(0, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        return y[left_out:]


def _apply_micro_fade_1d(audio: np.ndarray, sr: int, fade_in: bool = False, fade_out: bool = False, fade_ms: float = 4.0) -> np.ndarray:
    """Apply smooth cosine micro-fade at clause start/end to prevent click/pop artifacts."""
    if audio.size <= 4 or (not fade_in and not fade_out):
        return audio
    n_fade = min(max(2, int(sr * (fade_ms / 1000.0))), audio.size // 2)
    out = audio.copy()
    ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))).astype(np.float32)
    if fade_in:
        out[:n_fade] *= ramp
    if fade_out:
        out[-n_fade:] *= ramp[::-1]
    return out


FISH_TTS_URL = "https://api.fish.audio/v1/tts"
FISH_MODEL_URL = "https://api.fish.audio/model"
FISH_PCM_SR = 44100
WHISPER_SR = 16000
FISH_MCP_FALLBACK_HTTP_STATUSES = frozenset({402, 404, 410, 429})

# Runtime security & DoS guardrails
MAX_TTS_STREAM_BYTES = 32 * 1024 * 1024           # 32 MB (~6 min 44.1kHz PCM) per TTS stream
MAX_HTTP_ERROR_BYTES = 4096                       # 4 KB max read for HTTP error diagnostics
MAX_FISH_SEARCH_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MB max JSON body for Fish model search
MAX_ZEROSHOT_WAV_BYTES = 25 * 1024 * 1024         # 25 MB max local reference WAV read
MAX_CHAR_CONFIG_BYTES = 5 * 1024 * 1024           # 5 MB max character JSON file size
_ALLOWED_WHISPER_MODELS = frozenset({"tiny", "base", "small", "medium", "large-v3-turbo", "turbo"})
_OUTPUT_VOLUME_MIN = 0.10
_OUTPUT_VOLUME_MAX = 2.00


from src.controller.local_mic_stt import _resolve_suppressed_tokens as _resolve_whisper_suppressed_tokens
_SAFE_ENTITY_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_\-]{0,79}\Z")
_WIN_RESERVED_IDS = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_FISH_HEX_STRICT_RE = re.compile(r"\A[0-9a-fA-F]{32}\Z")
_FISH_MODEL_PATH_RE = re.compile(r"\A/(?:[a-zA-Z_-]{2,10}/)?m/([0-9a-fA-F]{32})/?\Z")
_ALLOWED_FISH_HOSTS = frozenset({"fish.audio", "www.fish.audio", "api.fish.audio"})


def is_safe_entity_id(value: str) -> bool:
    """Return True iff `value` is a strictly safe flat character/entry ID (zero path traversal or reserved names)."""
    s = str(value or "").strip()
    if not s or not _SAFE_ENTITY_ID_RE.match(s):
        return False
    return s.upper() not in _WIN_RESERVED_IDS


def is_valid_fish_model_id(raw: str) -> bool:
    """Return True iff `raw` is a strictly valid 32-char hexadecimal Fish Audio model ID."""
    return bool(_FISH_HEX_STRICT_RE.match(str(raw or "").strip()))


def _is_screen_vision_available(project_root: Path | None = None) -> bool:
    """Return True iff the `src.screen_vision` package exists inside `ROOT_DIR` and imports cleanly."""
    try:
        root = (project_root if project_root is not None else ROOT_DIR).resolve()
        init_py = root / "src" / "screen_vision" / "__init__.py"
        if not init_py.is_file() or init_py.is_symlink():
            return False
        if not init_py.resolve().is_relative_to(root):
            return False
        mod = importlib.import_module("src.screen_vision")
        avail_fn = getattr(mod, "is_screen_vision_available", None)
        if callable(avail_fn) and not bool(avail_fn()):
            return False
        if not bool(getattr(mod, "SCREEN_VISION_AVAILABLE", True)):
            return False
        for req_sym in (
            "load_screen_vision_config",
            "save_screen_vision_config",
            "ScreenWatcher",
            "GlobalHotkeyManager",
            "build_screen_turn_addon",
            "EconomicsStudyBoard",
            "MiniSubtitleOverlay",
        ):
            if not hasattr(mod, req_sym):
                return False
        return True
    except Exception:
        return False


is_screen_vision_available = _is_screen_vision_available


def _is_voice_reader_available(project_root: Path | None = None) -> bool:
    """Return True iff `voice_reader_studio.py` exists inside `ROOT_DIR` (works in public release with s3-pro-free)."""
    try:
        root = (project_root if project_root is not None else ROOT_DIR).resolve()
        vrs_py = root / "src" / "controller" / "voice_reader_studio.py"
        return bool(vrs_py.is_file() and (not vrs_py.is_symlink()) and vrs_py.resolve().is_relative_to(root))
    except Exception:
        return False


def _safe_cfg_float(
    val: Any,
    default: float,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    """Parse a finite float from user config safely without raising on None/bool/NaN/Inf/bad strings."""
    try:
        if isinstance(val, bool) or val is None:
            return default
        f = float(val)
        if not math.isfinite(f):
            return default
        if lo is not None:
            f = max(lo, f)
        if hi is not None:
            f = min(hi, f)
        return f
    except Exception:
        return default


def _safe_cfg_int(
    val: Any,
    default: int,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    """Parse a finite bounded int from user config safely without raising on corrupt values."""
    try:
        if isinstance(val, bool) or val is None:
            return default
        f = float(val)
        if not math.isfinite(f):
            return default
        n = int(round(f))
        if lo is not None:
            n = max(lo, n)
        if hi is not None:
            n = min(hi, n)
        return n
    except Exception:
        return default


def _safe_cfg_model_header(val: Any, default: str = "s3-pro-free") -> str:
    if is_public_release_mode():
        return "s3-pro-free"
    s = str(val or "").strip() if isinstance(val, str) else ""
    if s.lower() == "s2.1-pro-free":
        return "s3-pro-free"
    return s or default


def build_fish_model_url(model_id: str) -> str:
    """Validate `model_id` strictly before interpolating into `https://api.fish.audio/model/{id}`."""
    clean_id = extract_model_id(model_id)
    if not is_valid_fish_model_id(clean_id):
        raise ValueError(f"Invalid Fish Audio model ID: {model_id!r}")
    return _validate_fish_api_url(f"{FISH_MODEL_URL}/{clean_id}")


def _safe_explorer_exe() -> Path:
    """Return absolute path to Windows Explorer in %SystemRoot% to prevent CWD/PATH binary hijacking."""
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return sys_root / "explorer.exe"


def _reveal_file_in_explorer(target_file: Path, allowed_roots: tuple[Path, ...]) -> bool:
    """Reveal a verified regular file inside `allowed_roots` in Windows Explorer without PATH hijack."""
    if os.name != "nt":
        return False
    try:
        if target_file.is_symlink() or not target_file.is_file():
            return False
        res = target_file.resolve()
        if not any(res.is_relative_to(r.resolve()) for r in allowed_roots):
            return False
        s_path = str(res)
        if '"' in s_path or any(ord(ch) < 32 for ch in s_path):
            return False
        explorer = _safe_explorer_exe()
        if not explorer.is_file():
            return False
        subprocess.Popen([str(explorer), f'/select,"{s_path}"'])
        return True
    except Exception:
        return False


def _open_directory_in_explorer(target_dir: Path, allowed_roots: tuple[Path, ...]) -> bool:
    """Open a verified directory inside `allowed_roots` in Windows Explorer (avoids shell-verb `os.startfile`)."""
    if os.name != "nt":
        return False
    try:
        if target_dir.is_symlink() or not target_dir.is_dir():
            return False
        res = target_dir.resolve()
        if not any(res == r.resolve() or res.is_relative_to(r.resolve()) for r in allowed_roots):
            return False
        explorer = _safe_explorer_exe()
        if not explorer.is_file():
            return False
        subprocess.Popen([str(explorer), str(res)])
        return True
    except Exception:
        return False


def _read_bounded_httpx_error(resp: Any, max_bytes: int = MAX_HTTP_ERROR_BYTES) -> str:
    """Read at most `max_bytes` from a streaming httpx error response to prevent OOM on hostile bodies."""
    buf = bytearray()
    try:
        for chunk in resp.iter_bytes(chunk_size=1024):
            if not chunk:
                continue
            need = max_bytes - len(buf)
            if need <= 0:
                break
            buf.extend(chunk[:need])
            if len(buf) >= max_bytes:
                break
    except Exception:
        pass
    return buf.decode("utf-8", errors="replace")

# Common Whisper silence/chime hallucinations to ignore (JP, KO, EN)
HALLUCINATION_PHRASES = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "字幕",
    "お疲れ様でした",
    "ありがとうございました。",
    "시청해 주셔서 감사합니다",
    "시청해 주셔서 감사합니다.",
    "시청해주셔서 감사합니다.",
    "구독과 좋아요 부탁드립니다",
    "구독과 좋아요 부탁드립니다.",
    "감사합니다.",
    "자막 제공",
    "you",
    "You",
    "you.",
    "You.",
    "Thank you.",
    "Thank you",
}

PATCH15_FILTER_LABEL = "⭐ 정밀패치 학생 (추천)"


def is_patch15_character(c: dict) -> bool:
    """Return True when the character includes the 15-person persona & spike/whisper directing patch."""
    if not isinstance(c, dict):
        return False
    raw_persona = c.get("persona")
    persona = raw_persona if isinstance(raw_persona, dict) else {}
    raw_vap = persona.get("voice_acting_profile")
    vap = raw_vap if isinstance(raw_vap, dict) else {}
    return bool(persona.get("patch_kit_v15") or vap.get("spike_directing") or vap.get("whisper_directing"))


def _mono_to_stereo(mono: np.ndarray) -> np.ndarray:
    """Duplicate 1-D float32 mono samples into contiguous 2-ch stereo without column_stack overhead."""
    out = np.empty((mono.shape[0], 2), dtype=np.float32)
    out[:, 0] = mono
    out[:, 1] = mono
    return out


def _call_build_per_turn_persona_anchor(
    char_data: dict[str, Any],
    variant_code: str,
    *,
    reply_lang: str = "ja",
    use_custom: bool = False,
    recent_spoken_lines: list[str] | None = None,
    recent_turn_openers: list[str] | None = None,
    bilingual_inline: bool = False,
    custom_prompt: str = "",
) -> str:
    return _br_attr("build_per_turn_persona_anchor", build_per_turn_persona_anchor)(
        char_data,
        variant_code,
        reply_lang=reply_lang,
        use_custom=use_custom,
        recent_spoken_lines=recent_spoken_lines,
        recent_turn_openers=recent_turn_openers,
        bilingual_inline=bilingual_inline,
        custom_prompt=custom_prompt,
    )


def _call_build_long_turn_persona_refresh_block(
    char_data: dict[str, Any],
    mode_code: str = "1",
    reply_lang: str = "ja",
    *,
    bilingual_inline: bool = False,
    use_custom_persona: bool = False,
    custom_prompt: str = "",
    costume_label_kr: str = "",
    log_fn: Callable[[str], None] | None = None,
) -> str:
    fn = getattr(_br_attr("_persona_enhancer_mod", _persona_enhancer_mod), "build_long_turn_persona_refresh_block", None)
    if not callable(fn):
        return ""
    try:
        return str(
            fn(
                char_data,
                mode_code,
                reply_lang,
                bilingual_inline=bilingual_inline,
                use_custom_persona=use_custom_persona,
                custom_prompt=custom_prompt,
                costume_label_kr=costume_label_kr,
            )
            or ""
        )
    except Exception as exc:
        # Never fail the turn, but never hide a broken long-turn refresh either (T-15).
        cid = str((char_data or {}).get("id") or "?") if isinstance(char_data, dict) else "?"
        msg = f"⚠️ [장기 대화 페르소나 재고정 블록 생성 실패] {cid}/{mode_code}/{reply_lang}: {type(exc).__name__}: {exc}"
        _BRIDGE_LOGGER.warning(msg, exc_info=True)
        if log_fn is not None:
            try:
                log_fn(_redact_secrets(msg))
            except Exception:
                pass
        return ""


_BRIDGE_LOGGER = logging.getLogger("voice_change.aru_fish_bridge")
_KWARGS_SUPPORT_CACHE: dict[Any, frozenset[str] | None] = {}


def _supported_kwarg_names(fn: Any) -> frozenset[str] | None:
    """Return accepted keyword names for `fn`, or None when it accepts **kwargs / cannot be inspected."""
    key: Any = getattr(fn, "__func__", fn)
    try:
        if key in _KWARGS_SUPPORT_CACHE:
            return _KWARGS_SUPPORT_CACHE[key]
    except TypeError:
        key = None
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        res: frozenset[str] | None = None
    else:
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
            res = None
        else:
            res = frozenset(
                p.name
                for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            )
    if key is not None:
        try:
            _KWARGS_SUPPORT_CACHE[key] = res
        except TypeError:
            pass
    return res


def _fn_accepts_kwarg(fn: Any, name: str) -> bool:
    names = _supported_kwarg_names(fn)
    return True if names is None else (name in names)


def _call_build_idle_ping_archetype_cue(char_data: dict[str, Any] | None, reply_lang: str = "ja") -> str:
    """Lazy-call `build_idle_ping_archetype_cue` (one line, <=120 chars); "" when unavailable."""
    if not isinstance(char_data, dict) or not char_data:
        return ""
    try:
        from src.controller import proactive_lead_engine as _ple

        fn = getattr(_ple, "build_idle_ping_archetype_cue", None)
        if not callable(fn):
            return ""
        return str(fn(char_data, reply_lang) or "").strip()
    except Exception:
        return ""


def _call_build_memory_context_block(
    memory_mgr: Any,
    *,
    base_cid: str,
    track: str,
    char_data: dict[str, Any] | None,
    current_variant: str,
    reply_lang: str = "ja",
    max_recent_turns: int | None = None,
    exclude_session_id: str = "",
) -> tuple[str, bool]:
    kwargs: dict[str, Any] = {
        "base_cid": base_cid,
        "track": track,
        "char_data": char_data,
        "current_variant": current_variant,
        "reply_lang": reply_lang,
    }
    if max_recent_turns is not None:
        kwargs["max_recent_turns"] = max_recent_turns
    if exclude_session_id:
        kwargs["exclude_session_id"] = exclude_session_id
    fn = memory_mgr.build_memory_context_block
    names = _supported_kwarg_names(fn)
    if names is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in names}
    return fn(**kwargs)


def resolve_voice_persona_prompt(
    char_data: dict,
    variant_code: str,
    *,
    include_enhancement: bool = True,
    include_dna: bool = True,
    reply_lang: str = "ja",
    trait_profile: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return (voice_prompt, human_label) with unified 3-layer DNA + variant + trait-weight resolution (Official strictly 0% fanon)."""
    raw_persona = char_data.get("persona") if isinstance(char_data, dict) else None
    persona = raw_persona if isinstance(raw_persona, dict) else {}
    raw_fanon = persona.get("fanon_dc_ba_gallery")
    fanon = raw_fanon if isinstance(raw_fanon, dict) else {}
    norm_vcode = str(variant_code or "official").strip().lower()
    if norm_vcode not in PERSONA_VARIANT_LABELS:
        norm_vcode = "official"
    lbl = PERSONA_VARIANT_LABELS[norm_vcode]
    eff_lang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    has_traits = is_trait_profile_active(trait_profile)

    if eff_lang == "ko":
        prompt_ko = build_korean_native_voice_prompt(
            char_data,
            variant_code=norm_vcode,
            include_voice_rules=True,
            include_dna=include_dna,
            include_enhancement=include_enhancement,
            include_samples=True,
        )
        if has_traits:
            prompt_ko = apply_layer3_guard_yield(prompt_ko, trait_profile, reply_lang="ko")
            l3_ko = build_trait_weights_prompt_block(char_data, trait_profile, reply_lang="ko")
            if l3_ko:
                prompt_ko = f"{prompt_ko}\n\n{l3_ko}" if prompt_ko else l3_ko
        return prompt_ko, lbl

    if norm_vcode == "fanon_mainstream":
        raw_p = fanon.get("voice_prompt_mainstream_jp") or persona.get("gemini_live_voice_prompt", "")
    elif norm_vcode == "fanon_pure_love":
        raw_p = fanon.get("voice_prompt_pure_love_jp") or persona.get("gemini_live_voice_prompt", "")
    elif norm_vcode == "fanon_spicy_meme":
        raw_p = fanon.get("voice_prompt_spicy_meme_jp") or persona.get("gemini_live_voice_prompt", "")
    elif norm_vcode == "fanon_optimal_blend":
        raw_p = (
            fanon.get("voice_prompt_optimal_blend_jp")
            or fanon.get("voice_prompt_mainstream_jp")
            or persona.get("gemini_live_voice_prompt", "")
        )
    else:
        raw_p = persona.get("gemini_live_voice_prompt", "")

    compact_p = compress_shared_voice_boilerplate(raw_p, norm_vcode, reply_lang="ja")
    if include_dna:
        dna = build_character_dna_block(char_data, variant_code=norm_vcode, reply_lang="ja")
        if dna and dna not in compact_p and not has_character_dna_header(compact_p):
            compact_p = f"{compact_p}\n\n{dna}" if compact_p else dna
    if include_enhancement and norm_vcode != "official":
        enh = build_fanon_enhancement_block(char_data, norm_vcode, reply_lang="ja")
        if enh:
            compact_p = f"{compact_p}\n\n{enh}" if compact_p else enh
    if has_traits:
        compact_p = apply_layer3_guard_yield(compact_p, trait_profile, reply_lang="ja")
        l3_ja = build_trait_weights_prompt_block(char_data, trait_profile, reply_lang="ja")
        if l3_ja:
            compact_p = f"{compact_p}\n\n{l3_ja}" if compact_p else l3_ja
    return compact_p, lbl

_STAGE_DIR_RE = re.compile(r"\*[^*]{1,40}\*")
_OPEN_SIGH_RE = re.compile(r"^(はあ|はぁ|ふぅ|ふーむ|まったく|ったく|やれやれ)(?![…、。！？!?\s])")
_OPEN_HESIT_RE = re.compile(r"^(えっと|あの|その|うーん|うぅ|えーっと)(?![…、。！？!?\s])")
_OPEN_NN_RE = re.compile(r"^ん(?=[私先生お前あなただいじょうぶそう良いいえ違今今日])")
_OPEN_GASP_RE = re.compile(r"^(なっ|ちょっ|ひゃっ|ひぃっ|うわっ|えぇっ|ええっ)(?![…、。！？!?とてたちゃちでだ])")
_END_PUNCT_RE = re.compile(r"[。！？!?…♪〜~、]$")
_QUESTION_END_RE = re.compile(
    r"(ですか|ますか|でしょうか|かしら|かな|だよね|でしょ|なの|ですかね|ますかね|かい|のか|ないか|じゃない|だっけ)$"
)
_EXCLAIM_END_RE = re.compile(
    r"(なさい|わよ|だぞ|のだ|ですの|もん|死刑|くださいっ|ませんっ|からね|ますよ|だよっ|だもん|いくよ|ますっ|ですっ)$"
)
_EXCLAIM_EMPHATIC_END_RE = re.compile(r"(くださいっ|ませんっ|だよっ|ますっ|ですっ)$")
_TRAIL_END_RE = re.compile(r"(けど|からね|かなあ|だなあ|だねえ)$")

_CUE_FLUSTER_RE = re.compile(
    r"(！？|\?!|なっ……|ちょ、|べ、別に|い、いえ|ち、違|あ、あわわ|だ、誰が|わ、わわ|ひゃっ|ひぃっ|えぇっ|ええっ|うえぇ|うわあ|うそっ|待って！？|そんなんじゃ|死刑|エッチ|ふざけないで|かわ…いい|ずるいです|顔が赤)"
)
_CUE_SIGH_RE = re.compile(r"(^はあ|^はぁ|^ふぅ|……はあ|……はぁ|まったく|やれやれ|めんどくさ|眠い|ふわぁ|疲れた)")
_CUE_WRITTEN_SIGH_START_RE = re.compile(r"^(はあ|はぁ|ふぅ|ふわぁ)")
_CUE_LAUGH_RE = re.compile(r"(ふふっ|フフッ|あはは|アハハ|くすっ|うふふ|えへへ|にひひ|あはっ|きひひ|わっぴー|ざぁこ)")
_CUE_WRITTEN_LAUGH_START_RE = re.compile(r"^(ふふ|フフ|あはは|アハハ|くす|うふふ|えへへ|にひひ|あはっ|きひひ)")
_CUE_SCOLD_RE = re.compile(r"(ダメです|いけません|許しません|反省して|いい加減に|怒ります|帰れるとは|減給|没収|遅刻|サボり)")
_CUE_SHY_SOFT_RE = re.compile(
    r"(ありがと……|ありがと…|内緒|ここだけ|そばにいて|嫌いじゃありません|嫌いではありません|悪い気はしない|ほ、本当ですか|あ、あの|可愛い以外も|バカ[、…\.]|馬鹿[、…\.]|特別に……|膝の上|耳かき)"
)
_CUE_POUT_TEASE_RE = re.compile(
    r"(ぶー|むーっ|むー[、…]|ほっぺ|つまんな|くすん|ひどい|ぷんぷん|パヒャヒャ|ぱひゃひゃ|めっ！|メーッ|ダメですよ〜)"
)
_CUE_SERIOUS_GUARD_RE = re.compile(r"(手出し|指一本|許さない|退いて|退きな|後輩に|本気出す|守るから)")
_CUE_FANFARE_RE = re.compile(r"(パンパカパーン|ぱんぱかぱーん|レベルアップ|勇者|光よ)")
_CUE_HUMID_LOVE_RE = re.compile(
    r"(二人きり|帰さない|帰しません|他の生徒|他の子|私だけ|あたしだけ|独占|離さない|離しません|ずっとそば|ぎゅっ|撫でて|なでなで|正妻|泊まって|心臓の音|ドキドキ|好き……|大好き……|そばにいて|会いたかった|隣にいて)"
)
_CUE_MEME_PROTEST_RE = re.compile(
    r"(風評|心外|誤解|濡れ衣|反則|ずるいです|却下|サボり|自爆|言い訳|挑発|そんなわけ|ありえません|どういうこと|反省文|没収)"
)
_TEMPO_BASELINE_RE = re.compile(r"(?:^\s*(\d+(?:\.\d+)?)\s*x?\b|(\d+\.\d+)\s*x)", re.IGNORECASE)
_OPEN_REACT_TRIM_RE = re.compile(r"^[…\.\s「『（(]+|[、。！？!?…\.〜~・\s」』）)]+$")
_OPEN_REACT_LAUGH_RE = re.compile(
    r"(ふふ|フフ|くふふ|クフフ|うふふ|ウフフ|えへ|エヘ|うへ|ウヘ|あは|アハ|うは|ウハ|きゃは|キャハ|きひ|キヒ|くす|にひ|ふっふ|パヒャ|ぱひゃ|わっは)"
)
_OPEN_REACT_SIGH_RE = re.compile(r"(はあ|はぁ|ハァ|ふぅ|ふう|ふわ|ふぁ|むにゃ)")
_OPEN_REACT_FLUSTER_RE = re.compile(
    r"(！？|\?!|あぅ|はぅ|ひゃぁ|うわあ|こ、こほん|は、はあ|だ、誰|わ、わわ|ちょ、)"
)


def _parse_tempo_baseline(vap: dict[str, Any]) -> float:
    """Parse `voice_acting_profile.tempo_baseline` (e.g. '0.90x (...)') safely clamped to [0.90, 1.06]."""
    if not isinstance(vap, dict):
        return 1.00
    raw = vap.get("tempo_baseline")
    if raw is None or isinstance(raw, bool):
        return 1.00
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        m = _TEMPO_BASELINE_RE.search(str(raw).strip())
        if not m:
            return 1.00
        tok = m.group(1) or m.group(2)
        try:
            val = float(tok)
        except (TypeError, ValueError):
            return 1.00
    if not math.isfinite(val):
        return 1.00
    return round(max(0.90, min(1.06, val)), 2)


def _match_character_opening_reaction(vap: dict[str, Any], text_out: str) -> str:
    """
    Detect if `text_out` begins with one of the character's own `opening_reactions_jp`
    sigh/laugh/fluster interjections so Fish s2 directing responds cleanly without double-synthesis.
    Returns `"fluster"`, `"laugh"`, `"sigh"`, or `""`.
    """
    if not text_out or not isinstance(vap, dict):
        return ""
    ops = vap.get("opening_reactions_jp")
    if not isinstance(ops, (list, tuple)):
        return ""
    probe = text_out.lstrip("…・\u3000 ")
    if not probe:
        return ""
    for raw_op in ops:
        op_full = str(raw_op or "").strip()
        if not op_full:
            continue
        stem = _OPEN_REACT_TRIM_RE.sub("", op_full)
        if len(stem) < 2:
            continue
        if text_out.startswith(op_full) or probe.startswith(stem):
            if _OPEN_REACT_FLUSTER_RE.search(op_full):
                return "fluster"
            if _OPEN_REACT_LAUGH_RE.search(stem):
                return "laugh"
            if _OPEN_REACT_SIGH_RE.search(stem):
                return "sigh"
    return ""


def _match_character_lv3_trigger(
    char_data: dict[str, Any],
    text_out: str,
    persona_variant: str,
) -> str:
    """
    Inspect `char_data.persona.fanon_dc_ba_gallery.fanon_tiers["Lv.3"].triggers` for fanon variants
    and return the matching trigger's `s2_directing_mode` (`"whisper_directing"` or `"spike_directing"`).
    Always returns `""` for `"official"` so Canon stays 100% free of fanon triggers.
    """
    if not text_out or str(persona_variant or "official").strip().lower() == "official":
        return ""
    persona = char_data.get("persona") if isinstance(char_data, dict) else None
    fanon = persona.get("fanon_dc_ba_gallery") if isinstance(persona, dict) else None
    tiers = fanon.get("fanon_tiers") if isinstance(fanon, dict) else None
    lv3 = tiers.get("Lv.3") if isinstance(tiers, dict) else None
    triggers = lv3.get("triggers") if isinstance(lv3, dict) else None
    if not isinstance(triggers, list):
        return ""

    preferred_mode = (
        "whisper_directing"
        if persona_variant == "fanon_pure_love"
        else ("spike_directing" if persona_variant == "fanon_spicy_meme" else "")
    )
    best_mode = ""
    best_score: tuple[int, int] = (0, 0)
    for trig in triggers:
        if not isinstance(trig, dict):
            continue
        mode = str(trig.get("s2_directing_mode") or "").strip()
        if mode not in ("whisper_directing", "spike_directing"):
            continue
        kws = trig.get("trigger_keywords_jp")
        if not isinstance(kws, (list, tuple)):
            continue
        hits = 0
        for kw in kws:
            kw_s = str(kw or "").strip()
            if kw_s and kw_s in text_out:
                hits += 1
        if hits <= 0:
            continue
        pref = 1 if (preferred_mode and mode == preferred_mode) else 0
        score = (pref, hits)
        if score > best_score:
            best_score = score
            best_mode = mode
    return best_mode
_CUE_EXCITED_RE = re.compile(r"(！.*！|最高|すごい|やった|大好き|行きましょう！|任せてください！|完璧|大勝利)")
_CUE_FIRM_EXCLAIM_RE = re.compile(
    r"(心外|風評|誤解|却下|やめて|やめろ|違う|ちがう|無理|困り|禁止|気をつけ|注意|危な|勝手|冗談じゃ|いい加減|許さ)"
)
_CUE_WARM_HAPPY_RE = re.compile(
    r"(嬉しい|うれし|ありがとう|ありがと(?![…\.])|よかった|良かった|楽しい|たのし|素敵|すてき|気に入っ|安心し|助かり|心強い|光栄|楽しみ|ほっと|温かい|暖か|微笑ま|悪くないね|悪くありません)"
)
_CUE_LOVER_COACH_WARM_RE = re.compile(
    r"(ゆっくりでいい|大丈夫だよ|大丈夫よ|無理しなくて|気にしなくていい|ちゃんと伝わ|わかったよ|分かったよ|えらい|偉い|よしよし|そばにいる)"
)
_SPIKE_EXCITED_RE = re.compile(r"(元気|輝|パンパカ|ハイテンション)")
_SPIKE_SERIOUS_RE = re.compile(r"(真剣|鋭く|窘め|メーッ|厳しく)")
_TSUN_DEFLECT_RE = re.compile(r"(別に|嫌い|検討|勘違い|何なんですか)")
_PLAYFUL_TAG_RE = re.compile(r"(弾ん|悪戯|明る|嬉し)")
_FISH_URL_RE = re.compile(r"fish\.audio/(?:[a-zA-Z_-]+/)?m/([a-zA-Z0-9_-]+)")
_FISH_HEX_RE = re.compile(r"\b([0-9a-fA-F]{32})\b")
_JP_PAREN_SPLIT_RE = re.compile(r"[（(]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_KANJI_RE = re.compile(r"[\u4e00-\u9fff]")
_CUSTOM_MD_STRIP_RE = re.compile(r"[*#_~>`]+")
_ECHO_NORM_RE = re.compile(r"[\s。、．，.!！?？「」『』()（）\[\]…・~〜ー\-]+")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_KO_FLUSTER_RE = re.compile(
    r"(！？|\?!|으아악|어억|자,\s*잠깐|잠깐만|무,\s*무슨|아,\s*아니|에엣|허억|헉|말도 안|어머|어라|설마|깜짝|놀랐|놀란|반칙|당황|이을 말|곤란하|부끄럽|부끄러워|부끄러운데)"
)
_KO_LAUGH_RE = re.compile(r"(후훗|후후|우후후|우하하|아하하|으하하|하하|히히|히힛|헤헤|에헤헤|크크|키키킥|키키킷|키키키|호호|풋,|피식)")
_ALT_MONARCH_BLOCK_RE = re.compile(r"(妾|其方|のじゃ|じゃぞ|じゃろう|거라|꾸나|노라|문주|門主|아니한가|하거라)")
_ALT_POLITE_CUE_RE = re.compile(r"(です|ます|ください|ですよ|ますよ|예요|에요|어요|아요|해요|세요|까요|죠|선생님|先生|！|!)")


def resolve_sentence_voice_persona(char_data: dict[str, Any], raw_sentence: str) -> tuple[str, str]:
    """
    Resolve sentence-level dual-voice switching (e.g. Kisaki <-> Kiki via `[VOICE:kiki]` or smart fallback).
    Always returns `(alt_voice_key_or_empty, clean_text_without_voice_tags)`.
    """
    explicit_key, clean_text = extract_voice_tag_prefix(raw_sentence or "")
    alts = char_data.get("alt_voice_personas") if isinstance(char_data, dict) else None
    if not isinstance(alts, dict) or not alts:
        return "", clean_text

    if explicit_key in ("base", "default", "main", "normal"):
        return "", clean_text
    if explicit_key:
        for k in alts.keys():
            if k.lower() == explicit_key.lower():
                return k, clean_text

    # Smart fallback: if Gemini (or Mode 2 Whisper STT) speaks as Kiki without emitting `[VOICE:kiki]`,
    # detect Kiki's cheerful self-reference + polite speech while blocking solemn monarch lines.
    if clean_text and not _ALT_MONARCH_BLOCK_RE.search(clean_text):
        for alt_key, spec in alts.items():
            if not isinstance(spec, dict):
                continue
            keywords = [str(w) for w in (spec.get("auto_detect_keywords") or []) if str(w)]
            if not keywords:
                continue
            probe = clean_text
            for exc_pat in (spec.get("auto_detect_exclude_patterns") or []):
                if exc_pat:
                    probe = probe.replace(str(exc_pat), "")
            if any(kw in probe for kw in keywords) and _ALT_POLITE_CUE_RE.search(probe):
                return alt_key, clean_text

    return "", clean_text


def build_alt_voice_prompt_block(char_data: dict[str, Any], reply_lang: str = "ja") -> str:
    """Build Gemini prompt instructions for any declared `alt_voice_personas` (e.g. Kisaki -> `[VOICE:kiki]`)."""
    alts = char_data.get("alt_voice_personas") if isinstance(char_data, dict) else None
    if not isinstance(alts, dict) or not alts:
        return ""
    is_ko = str(reply_lang or "ja").strip().lower() == "ko"
    blocks: list[str] = []
    for spec in alts.values():
        if not isinstance(spec, dict):
            continue
        rule = str(spec.get("prompt_rule_kr") if is_ko else spec.get("prompt_rule_jp") or "").strip()
        if rule:
            if is_ko:
                rule = re.sub(r"(?m)^[ \t]*・\s*", "- ", rule).replace("・", "·")
            blocks.append(rule)
    return "\n\n".join(blocks)
_KO_SIGH_RE = re.compile(r"(^하아|^후우|^휴우|^에휴|……하아|…하아|피곤|졸려|귀찮)")
_KO_SHY_SOFT_RE = re.compile(
    r"(미안|죄송|비밀|여기만|옆에 있어|좋아해|좋아해요|조금만|슬펐|서운|설레|두근|보고 싶|소중|가까워진|……|…|\.\.\.)"
)
_KO_SCOLD_RE = re.compile(r"(안 돼|안돼|안 됩니다|용서 못|반성|지각|땡땡이|몰수|혼날)")
_KO_WARM_HAPPY_RE = re.compile(
    r"(즐겁|즐거운|기쁘|기뻐|다행|재밌|재미있|반가|환영|좋네요|좋아요|끌리네요|기대되|기대돼|신선한|귀엽|귀여워|장난|흥미롭|간지럽|부끄러우신가요|뿌듯|따뜻|훈훈)"
)
_KO_GRATITUDE_RE = re.compile(r"(고마워|고맙|감사해요|감사합니다|감사드려요|감사해)")
_KO_EXCITED_RE = re.compile(r"(!.*!|최고|대단|해냈|맡겨|완벽|대승리|가자!|가요!|신나|멋지|근사)")
_KO_FIRM_EXCLAIM_RE = re.compile(r"(오해|아니|그만|위험|조심|무슨 소리|곤란|기각|거절|금지|안 될|절대)")

_BRACKET_TAG_RE = re.compile(r"\[[^\]]+\]")
_CS_WHISPER_HINT_RE = re.compile(r"(静か|囁|ささや|照れ|甘く|優しく|控えめ|小さく|おどおど|戸惑)")
_CS_SIGH_HINT_RE = re.compile(r"(ため息|溜息|気だる|眠|落ち着|ゆったり)")
_CS_LAUGH_HINT_RE = re.compile(r"(笑|くす|ふふ|悪戯)")
_CS_WARM_HINT_RE = re.compile(r"(微笑|ほっと|嬉し)")
_CS_ANGRY_HINT_RE = re.compile(r"(怒|厳し|真剣|鋭く|叱|窘|拗ね|強がり)")
_CS_EXCITED_HINT_RE = re.compile(r"(元気|輝|弾ん|明る|パニック|慌て|びっくり|得意|熱心|焦って|咳払い)")
_CREDIT_SAVER_MAX_ASCII_TAG_BYTES = 14


def compress_s2_tag_for_credit_saver(
    tag: str,
    *,
    cue: str = "",
    archetype: str = "",
    forbidden: set[str] | frozenset[str] | None = None,
) -> str:
    """
    Convert heavy 30-45 byte Japanese S2 acting tags into short ASCII Fish Audio emotion tags
    (or omit neutral baseline tags) to conserve UTF-8 byte credits on MCP / paid models.
    """
    forb = forbidden or frozenset()
    clean_tag = str(tag or "").strip()
    cue_key = str(cue or "").strip().lower()
    arch = str(archetype or "").strip().lower()

    def _pick(cands: list[str]) -> str:
        for cand in cands:
            if cand and cand not in forb:
                return cand
        return ""

    # Omit baseline / neutral / question tags entirely in Credit-Saver mode (saves 36-45 B per clause!)
    if cue_key in ("baseline", "ko_baseline", "question", "ko_question", "custom_persona"):
        return ""

    # Already a compact ASCII tag (e.g. [happy], [whisper], [sigh], [excited], [laughs], [angry])
    if (
        clean_tag.startswith("[")
        and clean_tag.endswith("]")
        and clean_tag.isascii()
        and len(clean_tag.encode("utf-8")) <= _CREDIT_SAVER_MAX_ASCII_TAG_BYTES
    ):
        return "" if clean_tag in forb else clean_tag

    if cue_key in (
        "humid_pure_love",
        "humid_soft_baseline",
        "pure_love_warm_baseline",
        "lover_coach_warm",
        "shy_soft",
        "ko_shy_soft",
        "char_lv3_whisper",
    ):
        return _pick(["[whisper]"])
    if cue_key in ("sigh_tired", "ko_sigh"):
        return _pick(["[sigh]"])
    if cue_key in ("laugh_tease", "ko_laugh"):
        return _pick(["[laughs]", "[happy]"])
    if cue_key in ("warm_happy", "ko_warm_happy"):
        return _pick(["[happy]"])
    if cue_key in ("meme_spicy_baseline",):
        return _pick(["[happy]", "[laughs]"])
    if cue_key in ("scold_angry", "serious_spike", "ko_scold"):
        return _pick(["[angry]"])
    if cue_key in ("fanfare_spike", "excited_passion", "ko_excited"):
        if arch in ("cool_downer", "kuudere_deadpan"):
            return _pick(["[happy]"])
        return _pick(["[excited]", "[happy]"])
    if cue_key in ("fluster_panic", "ko_fluster", "char_lv3_spike"):
        if cue_key == "char_lv3_spike" and clean_tag and _CS_ANGRY_HINT_RE.search(clean_tag):
            return _pick(["[angry]"])
        if arch in ("cool_downer", "kuudere_deadpan", "teasing_ojou_ara"):
            return _pick(["[whisper]"])
        return _pick(["[excited]"])

    if not clean_tag:
        return ""
    if _CS_WARM_HINT_RE.search(clean_tag):
        return _pick(["[happy]"])
    if _CS_WHISPER_HINT_RE.search(clean_tag):
        return _pick(["[whisper]"])
    if _CS_SIGH_HINT_RE.search(clean_tag):
        return _pick(["[sigh]"])
    if _CS_LAUGH_HINT_RE.search(clean_tag):
        return _pick(["[laughs]", "[happy]"])
    if _CS_ANGRY_HINT_RE.search(clean_tag):
        return _pick(["[angry]"])
    if _CS_EXCITED_HINT_RE.search(clean_tag):
        if arch in ("cool_downer", "kuudere_deadpan"):
            return _pick(["[happy]"])
        return _pick(["[excited]", "[happy]"])
    return ""


def apply_credit_saver_to_tts_text(
    tts_text: str,
    *,
    cue: str = "",
    archetype: str = "",
    forbidden: set[str] | frozenset[str] | None = None,
) -> str:
    """
    Shorten or strip heavy multi-byte `[...]` acting tags inside `tts_text` while keeping
    the spoken dialogue intact and avoiding redundant duplicate tags.
    """
    raw = str(tts_text or "").strip()
    if not raw or "[" not in raw:
        return raw

    seen_tag = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal seen_tag
        tok = match.group(0)
        # Keep short ASCII tags like [happy], [whisper], [pause] (unless baseline-neutral)
        if tok.isascii() and len(tok.encode("utf-8")) <= _CREDIT_SAVER_MAX_ASCII_TAG_BYTES:
            if not seen_tag and str(cue or "").strip().lower() in ("baseline", "ko_baseline", "custom_persona"):
                seen_tag = True
                return ""
            seen_tag = True
            return tok
        short = compress_s2_tag_for_credit_saver(
            tok,
            cue="" if seen_tag else cue,
            archetype=archetype,
            forbidden=forbidden,
        )
        seen_tag = True
        return short

    out = _BRACKET_TAG_RE.sub(_repl, raw)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def _direct_korean_character_prosody(
    char_data: dict,
    text_out: str,
    clause_rms: float,
    auto_direct: bool,
    boost_offset: float,
    model_hdr: str,
    persona_variant: str,
    credit_saver: bool = False,
    trait_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Korean-safe prosody directing: preserves character temperature dynamics using universal ASCII Fish s2 tags only."""
    raw_persona = char_data.get("persona") if isinstance(char_data, dict) else None
    persona = raw_persona if isinstance(raw_persona, dict) else {}
    raw_vap = persona.get("voice_acting_profile")
    vap = raw_vap if isinstance(raw_vap, dict) else {}
    arch = str(vap.get("archetype") or "gentle_earnest_passion")
    base_temp = _safe_cfg_float(vap.get("base_temperature", 0.72), 0.72, 0.3, 1.2)
    spike_temp = _safe_cfg_float(vap.get("spike_temperature", 0.84), 0.84, 0.3, 1.2)
    top_p = _safe_cfg_float(vap.get("top_p", 0.80), 0.80, 0.1, 1.0)
    rep_pen = _safe_cfg_float(vap.get("repetition_penalty", 1.13), 1.13, 0.8, 2.0)
    raw_forb = vap.get("forbidden_s2_tags")
    forbidden = set(raw_forb) if isinstance(raw_forb, (list, tuple, set, frozenset)) else set()

    def _pick_ascii(cands: list[str]) -> str:
        for tag in cands:
            if tag and tag not in forbidden:
                return tag
        return ""

    cue = "ko_baseline"
    target_temp = base_temp
    chosen_tag = ""

    if _KO_FLUSTER_RE.search(text_out):
        cue = "ko_fluster"
        target_temp = spike_temp + (0.02 if persona_variant in ("fanon_spicy_meme", "fanon_optimal_blend") else 0.0)
        if arch in ("cool_downer", "kuudere_deadpan"):
            chosen_tag = _pick_ascii(["[whisper]"])
        else:
            chosen_tag = _pick_ascii(["[excited]", "[happy]"])
    elif _KO_SIGH_RE.search(text_out):
        cue = "ko_sigh"
        target_temp = base_temp
        chosen_tag = _pick_ascii(["[sigh]"])
    elif _KO_LAUGH_RE.search(text_out):
        cue = "ko_laugh"
        if arch in ("cool_downer", "kuudere_deadpan"):
            target_temp = 0.50 * base_temp + 0.50 * spike_temp
        else:
            target_temp = 0.45 * base_temp + 0.55 * spike_temp
        chosen_tag = _pick_ascii(["[laughs]", "[happy]"])
    elif _KO_SCOLD_RE.search(text_out):
        cue = "ko_scold"
        target_temp = 0.35 * base_temp + 0.65 * spike_temp
        chosen_tag = _pick_ascii(["[angry]"])
    elif _KO_EXCITED_RE.search(text_out) or ("!" in text_out or "！" in text_out):
        cue = "ko_excited"
        strong_exclaim = bool(_KO_EXCITED_RE.search(text_out) or clause_rms >= 0.16 or text_out.count("!") + text_out.count("！") >= 2)
        is_firm_exclaim = bool(not _KO_EXCITED_RE.search(text_out) and _KO_FIRM_EXCLAIM_RE.search(text_out))
        if arch == "kuudere_deadpan":
            target_temp = min(spike_temp, max(base_temp + (0.06 if strong_exclaim else 0.05), 0.50 * base_temp + 0.50 * spike_temp))
            chosen_tag = _pick_ascii(["[angry]"]) if is_firm_exclaim else _pick_ascii(["[happy]"])
        elif arch == "cool_downer":
            target_temp = min(spike_temp, max(base_temp + (0.07 if strong_exclaim else 0.06), 0.45 * base_temp + 0.55 * spike_temp))
            chosen_tag = _pick_ascii(["[angry]"]) if is_firm_exclaim else _pick_ascii(["[happy]"])
        else:
            target_temp = (0.3 * base_temp + 0.7 * spike_temp) if strong_exclaim else (0.45 * base_temp + 0.55 * spike_temp)
            chosen_tag = _pick_ascii(["[excited]", "[happy]"] if strong_exclaim else ["[happy]", "[excited]"])
    elif _KO_WARM_HAPPY_RE.search(text_out):
        cue = "ko_warm_happy"
        if arch == "kuudere_deadpan":
            target_temp = min(spike_temp, max(base_temp + 0.05, 0.50 * base_temp + 0.50 * spike_temp))
            chosen_tag = _pick_ascii(["[happy]"])
        elif arch == "cool_downer":
            target_temp = min(spike_temp, max(base_temp + 0.06, 0.45 * base_temp + 0.55 * spike_temp))
            chosen_tag = _pick_ascii(["[happy]"])
        else:
            target_temp = 0.5 * base_temp + 0.5 * spike_temp
            chosen_tag = _pick_ascii(["[happy]"])
    elif _KO_SHY_SOFT_RE.search(text_out):
        cue = "ko_shy_soft"
        target_temp = 0.55 * base_temp + 0.45 * spike_temp
        chosen_tag = _pick_ascii(["[whisper]"])
    elif _KO_GRATITUDE_RE.search(text_out):
        cue = "ko_warm_happy"
        if arch == "kuudere_deadpan":
            target_temp = min(spike_temp, max(base_temp + 0.05, 0.50 * base_temp + 0.50 * spike_temp))
        elif arch == "cool_downer":
            target_temp = min(spike_temp, max(base_temp + 0.06, 0.45 * base_temp + 0.55 * spike_temp))
        else:
            target_temp = 0.5 * base_temp + 0.5 * spike_temp
        chosen_tag = _pick_ascii(["[happy]"])
    elif "?" in text_out or "？" in text_out:
        cue = "ko_question"
        q_delta = 0.03 if arch == "kuudere_deadpan" else (0.04 if arch in ("cool_downer", "lazy_my_pace") else 0.05)
        target_temp = min(spike_temp, base_temp + q_delta)
    elif clause_rms >= 0.16:
        rms_delta = 0.02 if arch == "kuudere_deadpan" else (0.03 if arch == "cool_downer" else 0.04)
        target_temp = min(spike_temp, base_temp + rms_delta)

    base_tempo = _parse_tempo_baseline(vap)
    speed = 1.00
    cool_headroom = 0.0
    if auto_direct:
        variant_speed, target_temp, chosen_tag, cue, cool_headroom = compute_variant_tts_prosody(
            persona_variant,
            cue=cue,
            archetype=arch,
            base_temp=base_temp,
            spike_temp=spike_temp,
            current_temp=target_temp,
            current_tag=chosen_tag,
            whisper_tag="[whisper]",
            spike_tag="[excited]",
            default_tag="",
            pick_tag_fn=lambda cands: _pick_ascii([t for t in cands if t.isascii()]),
            text_out=text_out,
        )
        speed = round(max(0.85, min(1.18, base_tempo * variant_speed)), 2)
        min_temp = 0.56 if boost_offset < 0.0 else 0.62
        final_temp = round(max(min_temp, min(0.92, target_temp + boost_offset)), 2)
        if arch in ("cool_downer", "kuudere_deadpan") and boost_offset <= 0.02:
            final_temp = round(min(final_temp, max(min_temp, spike_temp + cool_headroom + max(0.0, boost_offset))), 2)
        if is_trait_profile_active(trait_profile):
            tb = compute_trait_weights_tts_bias(
                text_out,
                trait_profile,
                reply_lang="ko",
                current_temp=final_temp,
                current_speed=speed,
                current_tag=chosen_tag,
                cue=cue,
                archetype=arch,
                forbidden=sorted(forbidden),
            )
            final_temp = float(tb["temp"])
            speed = float(tb["speed"])
            chosen_tag = str(tb["tag"])
            cue = str(tb["cue"])
    else:
        final_temp = round(base_temp, 2)
        chosen_tag = ""

    if auto_direct and credit_saver:
        chosen_tag = compress_s2_tag_for_credit_saver(
            chosen_tag,
            cue=cue,
            archetype=arch,
            forbidden=forbidden,
        )

    tts_body = text_out
    char_id_ko = str(char_data.get("id") or "").strip() if isinstance(char_data, dict) else ""
    fb_text, fb_spd, fb_temp = enhance_signature_tts_fallback(char_id_ko, "KR", tts_body)
    if fb_text != tts_body:
        tts_body = fb_text
        if fb_spd is not None:
            speed = round(min(speed, float(fb_spd)), 2)
        if fb_temp is not None:
            final_temp = round(min(final_temp, float(fb_temp)), 2)

    use_s2_tags = auto_direct and bool(chosen_tag) and str(model_hdr or "").strip().lower().startswith(("s2", "s3"))
    tts_text = f"{chosen_tag} {tts_body}".strip() if use_s2_tags else tts_body
    return {
        "clean_text": text_out,
        "tts_text": tts_text,
        "s2_tag": chosen_tag if use_s2_tags else "",
        "cue": cue,
        "archetype": arch,
        "forbidden_s2_tags": sorted(forbidden),
        "persona_variant": persona_variant,
        "speed": speed,
        "temperature": final_temp,
        "top_p": round(min(top_p, 0.80), 2),
        "repetition_penalty": round(rep_pen, 2),
    }


def direct_character_emotion_and_prosody(
    char_data: dict,
    raw_text: str,
    clause_rms: float = 0.0,
    auto_direct: bool = True,
    boost_offset: float = 0.0,
    model_hdr: str = "s3-pro-free",
    persona_variant: str = "official",
    jp_beginner_coach: bool = False,
    credit_saver: bool = False,
    trait_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Restore spoken Japanese punctuation dropped by STT and compute character-safe
    Fish Audio s2 acting tag + temperature/top_p/repetition_penalty strictly within
    each character's `persona.voice_acting_profile` (zero OOC high-tension flattening!).
    Supports `spike_directing` / `whisper_directing` from the 15-character patch
    and nuanced prosody tuning across Official vs 2차창작 variants.
    """
    text_clean_probe = _STAGE_DIR_RE.sub("", raw_text).strip()
    if text_clean_probe and _HANGUL_RE.search(text_clean_probe) and not _KANA_RE.search(text_clean_probe):
        return _direct_korean_character_prosody(
            char_data,
            text_clean_probe,
            clause_rms=clause_rms,
            auto_direct=auto_direct,
            boost_offset=boost_offset,
            model_hdr=model_hdr,
            persona_variant=persona_variant,
            credit_saver=credit_saver,
            trait_profile=trait_profile,
        )
    raw_persona = char_data.get("persona") if isinstance(char_data, dict) else None
    persona = raw_persona if isinstance(raw_persona, dict) else {}
    raw_vap = persona.get("voice_acting_profile")
    vap = raw_vap if isinstance(raw_vap, dict) else {}
    arch = str(vap.get("archetype") or "gentle_earnest_passion")
    base_temp = _safe_cfg_float(vap.get("base_temperature", 0.72), 0.72, 0.3, 1.2)
    spike_temp = _safe_cfg_float(vap.get("spike_temperature", 0.84), 0.84, 0.3, 1.2)
    top_p = _safe_cfg_float(vap.get("top_p", 0.85), 0.85, 0.1, 1.0)
    rep_pen = _safe_cfg_float(vap.get("repetition_penalty", 1.13), 1.13, 0.8, 2.0)
    default_tag = str(vap.get("default_s2_tag") or "")
    spike_tag = str(vap.get("spike_directing") or vap.get("spike_s2_tag") or "")
    whisper_tag = str(vap.get("whisper_directing") or vap.get("whisper_s2_tag") or "")
    raw_allowed = vap.get("allowed_s2_tags")
    allowed = list(raw_allowed) if isinstance(raw_allowed, (list, tuple, set, frozenset)) else []
    raw_forb = vap.get("forbidden_s2_tags")
    forbidden = set(raw_forb) if isinstance(raw_forb, (list, tuple, set, frozenset)) else set()

    spike_is_excited = bool(spike_tag and _SPIKE_EXCITED_RE.search(spike_tag))
    spike_is_serious_or_scold = bool(spike_tag and _SPIKE_SERIOUS_RE.search(spike_tag))
    spike_is_fluster = bool(spike_tag and not spike_is_excited and not spike_is_serious_or_scold)
    bespoke_tags = {t for t in (default_tag, spike_tag, whisper_tag) if t}

    text_out = _STAGE_DIR_RE.sub("", raw_text).strip()
    if text_out:
        text_out = _OPEN_SIGH_RE.sub(r"\1……", text_out)
        text_out = _OPEN_HESIT_RE.sub(r"\1……", text_out)
        text_out = _OPEN_NN_RE.sub("ん、", text_out)
        text_out = _OPEN_GASP_RE.sub(r"\1……！？", text_out)
        if not _END_PUNCT_RE.search(text_out):
            if _QUESTION_END_RE.search(text_out):
                text_out += "？"
            elif arch not in ("cool_downer", "kuudere_deadpan", "lazy_my_pace") and _EXCLAIM_END_RE.search(text_out):
                text_out += "！"
            elif arch in ("cool_downer", "kuudere_deadpan", "lazy_my_pace") and _EXCLAIM_EMPHATIC_END_RE.search(text_out):
                text_out += "！"
            elif (arch in ("cool_downer", "lazy_my_pace") or persona_variant == "fanon_pure_love") and _TRAIL_END_RE.search(text_out):
                text_out += "……"

    def _pick_tag(candidates: list[str]) -> str:
        for cand in candidates:
            if cand and cand not in forbidden and (cand in bespoke_tags or not allowed or cand in allowed):
                return cand
        if default_tag and default_tag not in forbidden:
            return default_tag
        return ""

    cue = "baseline"
    target_temp = base_temp
    chosen_tag = _pick_tag([default_tag])
    open_react_kind = _match_character_opening_reaction(vap, text_out)

    if (
        (persona_variant in ("fanon_pure_love", "fanon_mainstream", "fanon_optimal_blend") or jp_beginner_coach)
        and _CUE_HUMID_LOVE_RE.search(text_out)
        and "！？" not in text_out
    ):
        cue = "humid_pure_love"
        target_temp = 0.55 * base_temp + 0.45 * spike_temp
        chosen_tag = _pick_tag(
            [
                whisper_tag,
                "[少し照れながら静かに]",
                "[甘く余裕のある声で]",
                "[不意を突かれて照れながら]",
                "[ほっとして嬉しそうに]",
                "[恥ずかしそうに慌てながら]",
                "[whisper]",
                default_tag,
            ]
        )
    elif spike_is_excited and _CUE_FANFARE_RE.search(text_out):
        cue = "fanfare_spike"
        target_temp = spike_temp
        chosen_tag = _pick_tag([spike_tag, "[excited]", default_tag])
    elif spike_is_serious_or_scold and _CUE_SERIOUS_GUARD_RE.search(text_out):
        cue = "serious_spike"
        target_temp = spike_temp
        chosen_tag = _pick_tag([spike_tag, default_tag])
    elif _CUE_FLUSTER_RE.search(text_out) or open_react_kind == "fluster":
        cue = "fluster_panic"
        target_temp = spike_temp + (
            0.03 if persona_variant == "fanon_spicy_meme" else (0.02 if persona_variant == "fanon_optimal_blend" else 0.0)
        )
        first_fluster = [spike_tag] if spike_is_fluster else []
        if arch == "cool_downer":
            chosen_tag = _pick_tag(first_fluster + ["[少し照れながら静かに]", whisper_tag, "[whisper]", default_tag])
        elif arch == "kuudere_deadpan":
            chosen_tag = _pick_tag(first_fluster + ["[少し戸惑いながら静かに]", whisper_tag, "[whisper]", default_tag])
        elif arch == "lazy_my_pace":
            chosen_tag = _pick_tag(first_fluster + ["[不意を突かれて少し慌てながら]", whisper_tag, default_tag])
        elif arch == "sharp_tsundere":
            if _TSUN_DEFLECT_RE.search(text_out):
                chosen_tag = _pick_tag(first_fluster + ["[照れ隠しで強がりながら]", "[焦って慌てながら]", default_tag])
            else:
                chosen_tag = _pick_tag(first_fluster + ["[焦って慌てながら]", "[照れ隠しで強がりながら]", default_tag])
        elif arch == "bluff_gap_comic":
            chosen_tag = _pick_tag(first_fluster + ["[大慌てでパニックになりながら]", "[咳払いして必死に取り繕いながら]", "[excited]", default_tag])
        elif arch == "teasing_ojou_ara":
            chosen_tag = _pick_tag(["[不意を突かれて照れながら]", whisper_tag, "[whisper]", default_tag])
        elif arch == "timid_fragile":
            chosen_tag = _pick_tag(first_fluster + ["[大慌てでパニックになりながら]", "[びっくりして慌てながら]", "[おどおどと控えめな声で]", default_tag])
        elif arch == "genki_high_tension":
            chosen_tag = _pick_tag(first_fluster + ["[びっくりして声を上げて]", "[可愛く拗ねながら]", "[excited]", default_tag])
        else:
            chosen_tag = _pick_tag(first_fluster + ["[恥ずかしそうに慌てながら]", default_tag])
    elif persona_variant in ("fanon_spicy_meme", "fanon_optimal_blend") and _CUE_MEME_PROTEST_RE.search(text_out):
        cue = "meme_spicy_spike"
        target_temp = 0.25 * base_temp + 0.75 * spike_temp
        chosen_tag = _pick_tag(
            [
                spike_tag,
                "[呆れたため息まじりに]",
                "[少し厳しくハキハキと]",
                "[悪戯っぽく笑って]",
                "[少し照れながら静かに]",
                default_tag,
            ]
        )
    elif spike_tag and _CUE_POUT_TEASE_RE.search(text_out):
        cue = "character_spike"
        target_temp = 0.3 * base_temp + 0.7 * spike_temp
        chosen_tag = _pick_tag([spike_tag, default_tag])
    elif _CUE_SIGH_RE.search(text_out) or open_react_kind == "sigh":
        cue = "sigh_tired"
        target_temp = base_temp
        if _CUE_WRITTEN_SIGH_START_RE.search(text_out) or open_react_kind == "sigh":
            chosen_tag = _pick_tag(["[呆れたため息まじりに]", "[気だるそうにゆったりと]", "[気だるそうに]", "[落ち着いた低い声で]", default_tag])
        else:
            chosen_tag = _pick_tag(["[sigh]", "[呆れたため息まじりに]", "[気だるそうに]", default_tag])
    elif _CUE_LAUGH_RE.search(text_out) or open_react_kind == "laugh":
        cue = "laugh_tease"
        target_temp = 0.5 * (base_temp + spike_temp) + (
            0.02 if persona_variant == "fanon_spicy_meme" else (0.01 if persona_variant == "fanon_optimal_blend" else 0.0)
        )
        if _CUE_WRITTEN_LAUGH_START_RE.search(text_out) or open_react_kind == "laugh":
            chosen_tag = _pick_tag(
                [
                    "[悪戯っぽく笑って]",
                    "[悪戯っぽく緩い声で]",
                    "[微笑みながら静かに]",
                    "[甘く余裕のある声で]",
                    "[明るく弾む声で]",
                    "[自信満々に得意げな声で]",
                    "[laughs]",
                    "[happy]",
                    default_tag,
                ]
            )
        else:
            chosen_tag = _pick_tag(["[laughs]", "[微笑みながら静かに]", "[悪戯っぽく笑って]", "[happy]", default_tag])
    elif _CUE_SCOLD_RE.search(text_out):
        cue = "scold_angry"
        target_temp = 0.35 * base_temp + 0.65 * spike_temp + (
            0.03 if persona_variant == "fanon_spicy_meme" else (0.02 if persona_variant == "fanon_optimal_blend" else 0.0)
        )
        scold_first = [spike_tag] if spike_is_serious_or_scold else []
        chosen_tag = _pick_tag(
            scold_first
            + [
                "[真剣に鋭く静かな圧を込めて]",
                "[少し厳しくハキハキと]",
                "[落ち着いた低い声で]",
                "[angry]",
                "[可愛く拗ねながら]",
                default_tag,
            ]
        )
    elif _CUE_SHY_SOFT_RE.search(text_out):
        cue = "shy_soft"
        target_temp = 0.6 * base_temp + 0.4 * spike_temp
        chosen_tag = _pick_tag([whisper_tag, "[少し照れながら静かに]", "[ほっとして嬉しそうに]", "[恥ずかしそうに慌てながら]", "[whisper]", default_tag])
    elif _CUE_EXCITED_RE.search(text_out) or ("！" in text_out or "!" in text_out):
        cue = "excited_passion"
        strong_exclaim = bool(
            _CUE_EXCITED_RE.search(text_out)
            or clause_rms >= 0.16
            or (text_out.count("！") + text_out.count("!")) >= 2
        )
        is_firm_exclaim = bool(not _CUE_EXCITED_RE.search(text_out) and _CUE_FIRM_EXCLAIM_RE.search(text_out))
        if arch == "kuudere_deadpan":
            target_temp = min(
                spike_temp,
                max(base_temp + (0.06 if strong_exclaim else 0.04), 0.55 * base_temp + 0.45 * spike_temp),
            )
            if is_firm_exclaim:
                chosen_tag = _pick_tag(
                    ["[真剣に鋭く静かな圧を込めて]", "[少し厳しくハキハキと]", "[落ち着いた低い声で]", default_tag]
                )
            else:
                chosen_tag = _pick_tag(["[ほっとして嬉しそうに]", "[微笑みながら静かに]", "[happy]", whisper_tag, default_tag])
        elif arch == "cool_downer":
            target_temp = min(
                spike_temp,
                max(base_temp + (0.07 if strong_exclaim else 0.05), 0.50 * base_temp + 0.50 * spike_temp),
            )
            if is_firm_exclaim:
                firm_first = [spike_tag] if spike_is_serious_or_scold else []
                chosen_tag = _pick_tag(
                    firm_first + ["[真剣に鋭く静かな圧を込めて]", "[少し厳しくハキハキと]", "[落ち着いた低い声で]", default_tag]
                )
            else:
                chosen_tag = _pick_tag(["[ほっとして嬉しそうに]", "[悪戯っぽく緩い声で]", "[微笑みながら静かに]", "[happy]", default_tag])
        elif arch == "lazy_my_pace":
            target_temp = (0.45 * base_temp + 0.55 * spike_temp) if strong_exclaim else (0.55 * base_temp + 0.45 * spike_temp)
            playful_allowed = [t for t in allowed if _PLAYFUL_TAG_RE.search(t)]
            chosen_tag = _pick_tag(
                ["[無邪気に少し弾んだ明るい声で]", "[悪戯っぽく緩い声で]"] + playful_allowed + ["[happy]", default_tag]
            )
        else:
            target_temp = (0.25 * base_temp + 0.75 * spike_temp) if strong_exclaim else (0.45 * base_temp + 0.55 * spike_temp)
            exc_first = [spike_tag] if spike_is_excited else []
            if strong_exclaim:
                chosen_tag = _pick_tag(
                    exc_first + ["[excited]", "[目を輝かせて熱心に]", "[明るく弾む声で]", "[happy]", "[自信満々に得意げな声で]", default_tag]
                )
            else:
                chosen_tag = _pick_tag(
                    exc_first + ["[happy]", "[明るく弾む声で]", "[目を輝かせて熱心に]", "[excited]", "[自信満々に得意げな声で]", default_tag]
                )
    elif (lv3_mode := _match_character_lv3_trigger(char_data, text_out, persona_variant)):
        if lv3_mode == "whisper_directing":
            cue = "char_lv3_whisper"
            target_temp = 0.55 * base_temp + 0.45 * spike_temp
            chosen_tag = _pick_tag(
                [
                    whisper_tag,
                    "[少し照れながら静かに]",
                    "[甘く余裕のある声で]",
                    "[不意を突かれて照れながら]",
                    "[ほっとして嬉しそうに]",
                    "[whisper]",
                    default_tag,
                ]
            )
        else:
            cue = "char_lv3_spike"
            target_temp = 0.25 * base_temp + 0.75 * spike_temp
            chosen_tag = _pick_tag(
                [
                    spike_tag,
                    "[呆れたため息まじりに]",
                    "[少し厳しくハキハキと]",
                    "[悪戯っぽく笑って]",
                    "[恥ずかしそうに慌てながら]",
                    default_tag,
                ]
            )
    else:
        if (
            (persona_variant in ("fanon_pure_love", "fanon_optimal_blend") and "……" in text_out)
            or (whisper_tag and text_out.startswith("……"))
            or (jp_beginner_coach and _CUE_LOVER_COACH_WARM_RE.search(text_out) and "！？" not in text_out)
        ):
            cue = (
                "lover_coach_warm"
                if (jp_beginner_coach and _CUE_LOVER_COACH_WARM_RE.search(text_out))
                else "humid_soft_baseline"
            )
            if cue == "lover_coach_warm":
                target_temp = 0.65 * base_temp + 0.35 * spike_temp
            chosen_tag = _pick_tag([whisper_tag, "[少し照れながら静かに]", "[甘く余裕のある声で]", "[ほっとして嬉しそうに]", "[whisper]", default_tag])
        elif _CUE_WARM_HAPPY_RE.search(text_out):
            cue = "warm_happy"
            if arch == "kuudere_deadpan":
                target_temp = min(spike_temp, max(base_temp + 0.05, 0.55 * base_temp + 0.45 * spike_temp))
                chosen_tag = _pick_tag(["[微笑みながら静かに]", "[ほっとして嬉しそうに]", "[happy]", whisper_tag, default_tag])
            elif arch == "cool_downer":
                target_temp = min(spike_temp, max(base_temp + 0.06, 0.50 * base_temp + 0.50 * spike_temp))
                chosen_tag = _pick_tag(["[ほっとして嬉しそうに]", "[微笑みながら静かに]", "[甘く余裕のある声で]", "[happy]", default_tag])
            elif arch == "lazy_my_pace":
                target_temp = 0.50 * base_temp + 0.50 * spike_temp
                chosen_tag = _pick_tag(["[ほっとして嬉しそうに]", "[悪戯っぽく緩い声で]", "[甘く余裕のある声で]", "[happy]", default_tag])
            else:
                target_temp = 0.45 * base_temp + 0.55 * spike_temp
                chosen_tag = _pick_tag(["[ほっとして嬉しそうに]", "[明るく弾む声で]", "[甘く余裕のある声で]", "[happy]", default_tag])
        elif "？" in text_out or "?" in text_out:
            cue = "question"
            q_delta = 0.03 if arch == "kuudere_deadpan" else (0.04 if arch in ("cool_downer", "lazy_my_pace") else 0.05)
            target_temp = min(spike_temp, base_temp + q_delta)
        elif clause_rms >= 0.16:
            rms_delta = 0.02 if arch == "kuudere_deadpan" else (0.03 if arch == "cool_downer" else 0.04)
            target_temp = min(spike_temp, base_temp + rms_delta)

    base_tempo = _parse_tempo_baseline(vap)
    speed = 1.00
    cool_headroom = 0.0
    if auto_direct:
        variant_speed, target_temp, chosen_tag, cue, cool_headroom = compute_variant_tts_prosody(
            persona_variant,
            cue=cue,
            archetype=arch,
            base_temp=base_temp,
            spike_temp=spike_temp,
            current_temp=target_temp,
            current_tag=chosen_tag,
            whisper_tag=whisper_tag,
            spike_tag=spike_tag,
            default_tag=default_tag,
            pick_tag_fn=_pick_tag,
            text_out=text_out,
        )
        speed = round(max(0.85, min(1.18, base_tempo * variant_speed)), 2)
        min_temp = 0.56 if boost_offset < 0.0 else 0.62
        final_temp = round(max(min_temp, min(0.94, target_temp + boost_offset)), 2)
        if arch in ("cool_downer", "kuudere_deadpan") and boost_offset <= 0.02:
            final_temp = round(min(final_temp, max(min_temp, spike_temp + cool_headroom + max(0.0, boost_offset))), 2)
        if is_trait_profile_active(trait_profile):
            tb_ja = compute_trait_weights_tts_bias(
                text_out,
                trait_profile,
                reply_lang="ja",
                current_temp=final_temp,
                current_speed=speed,
                current_tag=chosen_tag,
                cue=cue,
                archetype=arch,
                forbidden=sorted(forbidden),
            )
            final_temp = float(tb_ja["temp"])
            speed = float(tb_ja["speed"])
            chosen_tag = str(tb_ja["tag"])
            cue = str(tb_ja["cue"])
        if credit_saver:
            chosen_tag = compress_s2_tag_for_credit_saver(
                chosen_tag,
                cue=cue,
                archetype=arch,
                forbidden=forbidden,
            )
    else:
        final_temp = round(base_temp, 2)
        chosen_tag = ""

    use_s2_tags = auto_direct and bool(chosen_tag) and str(model_hdr or "").strip().lower().startswith(("s2", "s3"))
    tts_text = f"{chosen_tag} {text_out}".strip() if use_s2_tags else text_out
    if credit_saver and "[" in tts_text:
        tts_text = apply_credit_saver_to_tts_text(
            tts_text,
            cue=cue,
            archetype=arch,
            forbidden=forbidden,
        )
    return {
        "clean_text": text_out,
        "tts_text": tts_text,
        "s2_tag": chosen_tag if use_s2_tags else "",
        "cue": cue,
        "archetype": arch,
        "forbidden_s2_tags": sorted(forbidden),
        "persona_variant": persona_variant,
        "speed": speed,
        "temperature": final_temp,
        "top_p": round(min(top_p, 0.80), 2),
        "repetition_penalty": round(rep_pen, 2),
    }


def repair_cross_language_voice_collisions(
    cfg: dict[str, Any],
    *,
    manifest_entries: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """
    Detect and repair cases where a character's Korean Fish Audio voice slot (`saved_voices_kr[cid]`)
    was accidentally overwritten with the same character's Japanese voice ID (`saved_voices[cid]`).

    If `fish_batch_manifest.json` (or `manifest_entries`) holds a verified distinct KR `model_id`
    for `f"{cid}::KR"`, restores `saved_voices_kr[cid]` (and active `fish_reference_id` when
    currently selected in `ko` mode) automatically. Returns a list of repair/collision reports.
    """
    if not isinstance(cfg, dict):
        return []
    saved_jp = cfg.get("saved_voices")
    saved_kr = cfg.get("saved_voices_kr")
    if not isinstance(saved_jp, dict) or not isinstance(saved_kr, dict):
        return []

    collisions: list[tuple[str, str]] = []
    for cid, kr_raw in list(saved_kr.items()):
        kr_id = extract_model_id(str(kr_raw or ""))
        jp_id = extract_model_id(str(saved_jp.get(cid) or ""))
        if kr_id and jp_id and kr_id == jp_id:
            collisions.append((str(cid), kr_id))

    if not collisions:
        return []

    entries: dict[str, Any] = {}
    if isinstance(manifest_entries, dict):
        entries = manifest_entries
    else:
        try:
            man_path = get_user_data_dir() / "fish_batch_manifest.json"
            if man_path.is_file() and not man_path.is_symlink():
                raw_man = json.loads(man_path.read_text(encoding="utf-8"))
                if isinstance(raw_man, dict):
                    raw_ent = raw_man.get("entries")
                    entries = raw_ent if isinstance(raw_ent, dict) else raw_man
        except Exception:
            entries = {}

    cur_cid = str(cfg.get("selected_character_id") or "").strip()
    cur_is_ko = str(cfg.get("reply_language") or "ja").strip().lower() == "ko"
    cur_ref = extract_model_id(str(cfg.get("fish_reference_id") or ""))

    reports: list[dict[str, str]] = []
    for cid, dup_id in collisions:
        ent = entries.get(f"{cid}::KR")
        man_kr_id = (
            extract_model_id(str(ent.get("model_id") or ""))
            if isinstance(ent, dict)
            else ""
        )
        if man_kr_id and man_kr_id != dup_id:
            saved_kr[cid] = man_kr_id
            if cur_is_ko and cur_cid == cid and (not cur_ref or cur_ref == dup_id):
                cfg["fish_reference_id"] = man_kr_id
            reports.append(
                {
                    "char_id": cid,
                    "action": "restored_from_manifest",
                    "old_id": dup_id,
                    "new_id": man_kr_id,
                }
            )
        else:
            reports.append(
                {
                    "char_id": cid,
                    "action": "collision_unresolved",
                    "old_id": dup_id,
                    "new_id": "",
                }
            )
    return reports


def load_bridge_config_with_report() -> ConfigLoadReport:
    return _br_attr("load_user_config_with_report", load_user_config_with_report)(app_root=ROOT_DIR)


def load_bridge_config() -> dict:
    return _br_attr("load_user_config", load_user_config)(app_root=ROOT_DIR)


def save_bridge_config(cfg: dict) -> None:
    _br_attr("save_user_config", save_user_config)(cfg)


def load_all_character_configs() -> dict[str, dict]:
    """Load all config/characters/*.json sorted by Korean name using a signature-validated cache."""
    if not _br_attr("CHARACTERS_DIR", CHARACTERS_DIR).is_dir():
        try:
            _br_attr("CHARACTERS_DIR", CHARACTERS_DIR).mkdir(parents=True, exist_ok=True)
        except OSError:
            return {}
    chars_dir_res = _br_attr("CHARACTERS_DIR", CHARACTERS_DIR).resolve()
    dir_entries: list[tuple[str, int, int]] = []
    total_size = 0
    max_mtime_ns = 0
    with os.scandir(_br_attr("CHARACTERS_DIR", CHARACTERS_DIR)) as it:
        for de in it:
            if de.is_file(follow_symlinks=False) and de.name.endswith(".json"):
                st = de.stat(follow_symlinks=False)
                if st.st_size > MAX_CHAR_CONFIG_BYTES:
                    continue
                dir_entries.append((de.name, int(st.st_mtime_ns), int(st.st_size)))
                total_size += int(st.st_size)
                if st.st_mtime_ns > max_mtime_ns:
                    max_mtime_ns = int(st.st_mtime_ns)
    sig = [str(chars_dir_res), len(dir_entries), max_mtime_ns, total_size]
    cache_path = get_cache_dir() / "characters_bundle_v1.json"
    if cache_path.is_file() and not cache_path.is_symlink():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("sig") == sig and isinstance(cached.get("chars"), dict):
                cached_chars = cached["chars"]
                if all(
                    is_safe_entity_id(k) and isinstance(v, dict) and is_safe_entity_id(str(v.get("id") or ""))
                    for k, v in cached_chars.items()
                ):
                    return cached_chars
        except Exception:
            pass

    chars: dict[str, dict] = {}
    items = []
    for fname, _, _ in dir_entries:
        try:
            fpath = (_br_attr("CHARACTERS_DIR", CHARACTERS_DIR) / fname).resolve()
            if not fpath.is_relative_to(chars_dir_res):
                continue
            d = json.loads(fpath.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                continue
            cid = str(d.get("id") or "").strip()
            if not is_safe_entity_id(cid):
                continue
            d["id"] = cid
            alts = d.get("alt_voice_personas")
            if isinstance(alts, dict):
                safe_alts = {}
                for ak, spec in alts.items():
                    if not isinstance(spec, dict) or not is_safe_entity_id(str(ak)):
                        continue
                    vsid = str(spec.get("voice_slot_id") or f"{cid}_{str(ak).capitalize()}").strip()
                    if is_safe_entity_id(vsid):
                        safe_alts[ak] = spec
                d["alt_voice_personas"] = safe_alts
            items.append(d)
        except Exception:
            continue
    items.sort(key=lambda x: (0 if x.get("category", "playable") == "playable" else 1, x.get("school", ""), x.get("name_kr", x["id"])))
    for d in items:
        chars[d["id"]] = d
    try:
        if not cache_path.is_symlink():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".chars_", suffix=".tmp", dir=str(cache_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"sig": sig, "chars": chars}, ensure_ascii=False))
                os.replace(tmp_name, cache_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    except Exception:
        pass
    return chars


APP_DISPLAY_NAME = "MomoTalk Live"
_VOICED_CORE_NPC_IDS: frozenset[str] = frozenset({"GSC_President"})


def is_momotalk_released_character(ch: dict[str, Any] | None) -> bool:
    """
    Return True iff a character should appear in the MomoTalk Live roster:
    - All playable students (`category != "npc"`), OR
    - Official voiced core NPCs (non-zero `character_id`, non-empty `local_voice_packs`,
      or explicitly allowlisted voiced story NPCs such as `GSC_President`).
    Excludes unvoiced/unreleased story NPCs (e.g. Prof_Niyaniya, Hiromi, Kuzunoha)
    while keeping their persona JSON files intact under `config/characters/`.
    """
    if not isinstance(ch, dict):
        return False
    cat = str(ch.get("category") or "playable").strip().lower()
    if cat != "npc":
        return True
    cid = str(ch.get("id") or "").strip()
    if cid in _VOICED_CORE_NPC_IDS:
        return True
    try:
        if int(ch.get("character_id") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    lvp = ch.get("local_voice_packs")
    if isinstance(lvp, dict):
        for lang_key in ("jp", "kr"):
            packs = lvp.get(lang_key)
            if isinstance(packs, list) and any(str(p or "").strip() for p in packs):
                return True
    return False


def load_momotalk_profiles(characters: dict[str, dict]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load official MomoTalk name/costume/status-message entries mapped onto base character personas."""
    entries: list[dict[str, Any]] = []
    entry_map: dict[str, dict[str, Any]] = {}
    covered_bases: set[str] = set()

    if _br_attr("MOMOTALK_PROFILES_PATH", MOMOTALK_PROFILES_PATH).is_file() and not _br_attr("MOMOTALK_PROFILES_PATH", MOMOTALK_PROFILES_PATH).is_symlink():
        try:
            raw = json.loads(_br_attr("MOMOTALK_PROFILES_PATH", MOMOTALK_PROFILES_PATH).read_text(encoding="utf-8"))
            for item in raw.get("entries") or []:
                if not isinstance(item, dict):
                    continue
                eid = str(item.get("entry_id") or "").strip()
                bcid = str(item.get("base_cid") or eid).strip()
                if (
                    not is_safe_entity_id(eid)
                    or not is_safe_entity_id(bcid)
                    or bcid not in characters
                    or not is_momotalk_released_character(characters.get(bcid))
                ):
                    continue
                ent = dict(item)
                ent["entry_id"] = eid
                ent["base_cid"] = bcid
                raw_ptoks = ent.get("portrait_tokens")
                if isinstance(raw_ptoks, list):
                    ent["portrait_tokens"] = [
                        str(tok).strip()
                        for tok in raw_ptoks
                        if str(tok or "").strip()
                        and "/" not in str(tok)
                        and "\\" not in str(tok)
                        and ".." not in str(tok)
                        and "\x00" not in str(tok)
                    ]
                ent["name_kr"] = str(ent.get("name_kr") or characters[bcid].get("name_kr") or eid).strip()
                ent["status_message_kr"] = str(ent.get("status_message_kr") or "").strip()
                entries.append(ent)
                entry_map[eid] = ent
                covered_bases.add(bcid)
        except Exception:
            entries.clear()
            entry_map.clear()
            covered_bases.clear()

    # Auto-include any custom/drop-in character JSONs not present in momotalk_profiles.json
    for cid, ch in characters.items():
        if cid in covered_bases or not is_safe_entity_id(cid) or not is_momotalk_released_character(ch):
            continue
        full_nm = str(ch.get("name_kr") or cid).strip()
        short_nm = full_nm.split()[-1] if (" " in full_nm and ch.get("category", "playable") == "playable") else full_nm
        ent = {
            "entry_id": cid,
            "base_cid": cid,
            "ba_character_id": ch.get("character_id"),
            "is_costume_variant": False,
            "costume_label_kr": "",
            "name_kr": short_nm,
            "full_name_kr": full_nm,
            "status_message_kr": "",
            "status_message_jp": "",
            "portrait_tokens": [cid],
            "default_order": 9000,
        }
        entries.append(ent)
        entry_map[cid] = ent

    return entries, entry_map


def extract_model_id(raw: str) -> str:
    """
    Strictly extract a 32-char hexadecimal Fish Audio model ID from either a raw ID or
    an official `https://fish.audio/.../m/<32-hex>` URL. Rejects path traversal / SSRF inputs with `""`.
    """
    s = str(raw or "").strip()
    if not s:
        return ""
    if _FISH_HEX_STRICT_RE.match(s):
        return s.lower()
    candidate = s
    if "://" not in candidate and candidate.lower().startswith(("fish.audio/", "www.fish.audio/", "api.fish.audio/")):
        candidate = "https://" + candidate
    if "://" in candidate:
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower()
        if (
            parsed.scheme == "https"
            and host in _ALLOWED_FISH_HOSTS
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
        ):
            m = _FISH_MODEL_PATH_RE.match(parsed.path)
            if m:
                return m.group(1).lower()
    return ""


def list_audio_devices() -> tuple[list[tuple[int, str, int]], list[tuple[int, str, int]]]:
    """Return (inputs, outputs) as (device_index, label, default_samplerate) preferring DirectSound/WASAPI."""
    try:
        devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        inputs = []
        outputs = []
        for idx, d in enumerate(devs):
            h_idx = d.get("hostapi")
            api_name = (
                hostapis[h_idx]["name"]
                if isinstance(h_idx, int) and 0 <= h_idx < len(hostapis)
                else "Unknown"
            )
            if "WDM-KS" in api_name:
                continue
            sr = int(round(d.get("default_samplerate") or 44100))
            label = f"[{idx}] {d['name']} ({api_name})"
            if d["max_input_channels"] > 0:
                inputs.append((idx, label, sr))
            if d["max_output_channels"] > 0:
                outputs.append((idx, label, sr))
        return inputs, outputs
    except Exception:
        return [], []


def pick_default_real_output(outputs: list[tuple[int, str, int]]) -> int | None:
    """
    Pick real physical playback device for character voice (Realtek/wired earphones first),
    explicitly ignoring VB-Cable, Windows Sound Mapper, and speakerless `25G64`.
    """
    def _collect(skip_25g64: bool) -> list[tuple[int, int, int, int]]:
        scored = []
        for idx, label, _ in outputs:
            low = label.lower()
            if any(k in low for k in ("cable", "vb-audio", "sound mapper", "주 사운드")):
                continue
            if skip_25g64 and "25g64" in low:
                continue
            if any(k in low for k in ("realtek", "headphone", "headset", "이어폰", "헤드폰", "헤드셋")):
                dev_tier = 3
            elif not any(k in low for k in ("anmite", "nvidia", "hdmi", "display")):
                dev_tier = 2
            elif "anmite" not in low:
                dev_tier = 1
            else:
                dev_tier = 0
            # Prefer WASAPI (background-safe, native 48kHz) -> MME -> DirectSound
            api_bonus = 3 if "wasapi" in low else (2 if "mme" in low else 1)
            scored.append((dev_tier, api_bonus, -idx, idx))
        return scored

    scored = _collect(True)
    if not scored:
        scored = _collect(False)
    scored.sort(reverse=True)
    return scored[0][3] if scored else (outputs[0][0] if outputs else None)


class _CombinedCancelEvent:
    """Thread-safe cancellation view combining session shutdown and per-turn barge-in."""

    def __init__(self, *events: threading.Event) -> None:
        self._events = events

    def is_set(self) -> bool:
        return any(ev.is_set() for ev in self._events)


def _attach_hover_tooltip(widget: tk.Misc, text: str | Callable[[], str]) -> None:
    """Attach a lightweight, screen-clamped, non-blocking hover tooltip to any Tkinter widget."""
    tip_state: dict[str, Any] = {"win": None, "after_id": None}

    def _hide(_event: Any = None) -> None:
        aid = tip_state.get("after_id")
        if aid is not None:
            tip_state["after_id"] = None
            try:
                widget.after_cancel(aid)
            except Exception:
                pass
        win = tip_state.get("win")
        if win is not None:
            tip_state["win"] = None
            try:
                win.destroy()
            except Exception:
                pass

    def _show_now() -> None:
        tip_state["after_id"] = None
        msg = text() if callable(text) else str(text or "")
        if not msg.strip():
            return
        try:
            if not widget.winfo_exists():
                return
            win = tk.Toplevel(widget)
            win.withdraw()
            win.wm_overrideredirect(True)
            try:
                win.attributes("-topmost", True)
            except Exception:
                pass
            box = tk.Frame(
                win,
                bg="#1E293B",
                highlightbackground="#475569",
                highlightthickness=1,
            )
            box.pack()
            tk.Label(
                box,
                text=msg,
                bg="#1E293B",
                fg="#F8FAFC",
                font=("Malgun Gothic", 8),
                padx=8,
                pady=4,
                wraplength=340,
                justify="left",
            ).pack()
            win.update_idletasks()
            tw = max(40, int(win.winfo_reqwidth() or 160))
            th = max(20, int(win.winfo_reqheight() or 28))
            wx = int(widget.winfo_rootx())
            wy = int(widget.winfo_rooty())
            wh = max(1, int(widget.winfo_height() or widget.winfo_reqheight() or 24))
            x = wx + 8
            y = wy + wh + 6
            cx, cy = clamp_window_position(win, x, y, width=tw, height=th, margin=8)
            # If clamped upward over the widget itself, flip cleanly above the widget.
            if cy < wy + wh and wy - th - 6 >= 8:
                cx, cy = clamp_window_position(win, x, wy - th - 6, width=tw, height=th, margin=8)
            win.wm_geometry(f"+{cx}+{cy}")
            win.deiconify()
            tip_state["win"] = win
        except Exception:
            pass

    def _on_enter(_event: Any = None) -> None:
        _hide()
        try:
            tip_state["after_id"] = widget.after(360, _show_now)
        except Exception:
            pass

    widget.bind("<Enter>", _on_enter, add="+")
    widget.bind("<Leave>", _hide, add="+")
    widget.bind("<ButtonPress>", _hide, add="+")
    widget.bind("<Destroy>", _hide, add="+")
