"""
MomoTalk Voice Reader Studio (Document-to-Character Voice Recorder)
-------------------------------------------------------------------
Allows users to load a document (`.txt`, `.md`, `.log`, `.srt`, `.vtt`,
`.docx`, `.html`, `.htm`, `.pdf`) or paste text directly, choose any Blue
Archive character, and export a studio-normalized WAV or MP3 audiobook/voice
recording synthesized via `app.synthesize_text_chunk_pcm(...)`.

Architecture highlights:
  - Multi-format text extraction using Python stdlib (`zipfile`, `xml.etree`,
    `html.parser`) with zip-bomb and file-size guards + optional PDF support.
  - Quote-aware, paragraph-preserving Japanese/Korean/English reading chunker
    tuned to S2-Pro / Fish Audio's high-fidelity sweet spot.
  - Streaming int16 WAV assembly with active-speech RMS normalization, soft
    limiting, dead-silence trimming, 6ms raised-cosine fades, SR resampling,
    transient per-chunk retry, immediate cancellation cleanup, and optional
    FFmpeg MP3 transcoding with graceful WAV fallback.
  - Strictly thread-safe MomoTalk Tkinter UI (`queue.SimpleQueue` + single
    main-thread `after()` pump cancelled cleanly in `destroy()`).
"""

from __future__ import annotations

import hashlib
import html
import inspect
import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Iterable, Sequence

import numpy as np

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except Exception:  # pragma: no cover - optional fallback
    _scipy_resample_poly = None

try:
    from src.controller.colab_s2pro_backend import (
        ColabS2ProAuthError as _ColabS2ProAuthError,
        ColabS2ProError as _ColabS2ProError,
        ColabS2ProUnavailableError as _ColabS2ProUnavailableError,
        estimate_s2pro_clause_audio_sec as _estimate_s2pro_clause_audio_sec,
    )
except Exception:  # pragma: no cover - standalone fallback
    _ColabS2ProAuthError = None  # type: ignore[assignment]
    _ColabS2ProError = None  # type: ignore[assignment]
    _ColabS2ProUnavailableError = None  # type: ignore[assignment]
    _estimate_s2pro_clause_audio_sec = None

try:
    from src.controller.colab_drama3_backend import (
        ColabDrama3AuthError as _ColabDrama3AuthError,
        ColabDrama3Error as _ColabDrama3Error,
        ColabDrama3UnavailableError as _ColabDrama3UnavailableError,
    )
except Exception:  # pragma: no cover - absent in public release
    _ColabDrama3AuthError = None  # type: ignore[assignment]
    _ColabDrama3Error = None  # type: ignore[assignment]
    _ColabDrama3UnavailableError = None  # type: ignore[assignment]

try:
    from src.controller.colab_s2pro_backend import soft_limit_pcm_f32 as _imported_soft_limit
except Exception:  # pragma: no cover - standalone fallback
    _imported_soft_limit = None

try:
    from src.controller import script_persona_adapter as _script_persona_adapter
except Exception:  # pragma: no cover - optional standalone fallback
    _script_persona_adapter = None

_imported_measure_rms: Callable[..., float] | None = None
for _rms_mod in ("src.controller.colab_s2pro_backend", "src.controller.signature_voice_clips"):
    if _imported_measure_rms is not None:
        break
    try:
        _mod = __import__(_rms_mod, fromlist=["measure_active_speech_rms"])
        _fn = getattr(_mod, "measure_active_speech_rms", None)
        if callable(_fn):
            _imported_measure_rms = _fn
    except Exception:
        continue

try:
    from src.utils.app_paths import (
        get_cache_dir as _imported_get_cache_dir,
        is_public_release_mode as _imported_is_public_release_mode,
        redact_secrets as _imported_redact_secrets,
    )
except Exception:  # pragma: no cover - standalone fallback
    _imported_get_cache_dir = None
    _imported_is_public_release_mode = None
    _imported_redact_secrets = None

try:
    from src.utils.ui_scroll import (
        ScrollableFrame,
        bind_responsive_wrap,
        fit_window_to_screen,
        get_work_area,
        make_pinned_footer,
    )
except Exception:  # pragma: no cover - standalone fallback
    ScrollableFrame = None  # type: ignore[assignment]
    bind_responsive_wrap = None  # type: ignore[assignment]
    fit_window_to_screen = None  # type: ignore[assignment]
    get_work_area = None  # type: ignore[assignment]
    make_pinned_footer = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

MAX_DOCUMENT_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024  # 20 MB uncompressed XML zip-bomb guard

import sys as _sys


def _vrs_attr(name: str, fallback: Any) -> Any:
    """Honor monkeypatches applied on the `voice_reader_studio` facade module."""
    mod = _sys.modules.get("src.controller.voice_reader_studio")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return fallback


DEFAULT_SAMPLE_RATE = 44100
DEFAULT_TARGET_RMS = 0.145
DEFAULT_FADE_MS = 6.0
DEFAULT_MAX_EDGE_SILENCE_MS = 120.0
DEFAULT_MAX_CHARS = 110
DEFAULT_MIN_CHARS = 16
DRAMA3_MAX_CHARS = 260
DRAMA3_MIN_CHARS = 40
DRAMA3_NATIVE_MAX_SCENE_CHARS = 260
DRAMA3_NATIVE_MAX_TURNS_PER_SCENE = 2
DEFAULT_SENTENCE_PAUSE_SEC = 0.32
DEFAULT_PARAGRAPH_PAUSE_SEC = 0.72
DEFAULT_DIALOGUE_SAME_SPEAKER_PAUSE_SEC = 0.12
DEFAULT_DIALOGUE_TURN_SWITCH_PAUSE_SEC = 0.24
DEFAULT_DIALOGUE_TURN_PAUSE_SEC = 0.26
DEFAULT_DIALOGUE_PARAGRAPH_PAUSE_SEC = 0.68
DEFAULT_RETRY_COUNT = 2
DEFAULT_RETRY_BACKOFF_SEC = 1.5

CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_MANIFEST_FILENAME = "manifest.json"
MAX_CHECKPOINT_MANIFEST_BYTES = 4 * 1024 * 1024  # 4 MB JSON read guard
CHECKPOINT_STALE_MAX_AGE_SEC = 7 * 24 * 3600  # 7 days stale checkpoint GC
DEFAULT_MAX_RECONNECT_ATTEMPTS = 3  # Bounded reconnect attempts per disconnect episode
DEFAULT_RECONNECT_BACKOFF_SEC = 2.0  # Initial backoff between reconnect attempts
DEFAULT_MAX_SEGMENT_RECONNECT_CYCLES = 2  # Max reconnect->retry cycles on the same segment
DEFAULT_MAX_TOTAL_RECONNECTS = 12  # Hard ceiling on reconnect recoveries in one run
DEFAULT_RECONNECT_TIMEOUT_SEC = 25.0  # Aligns with app.reconnect_colab_s2pro contract

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".txt",
    ".md",
    ".log",
    ".srt",
    ".vtt",
    ".docx",
    ".html",
    ".htm",
    ".pdf",
)

TEXT_ENCODING_CANDIDATES: tuple[str, ...] = (
    "utf-8",
    "cp949",
    "euc-kr",
    "shift_jis",
    "latin-1",
)

PUBLIC_ENGINE_PREFERENCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("fish_api", "Fish Audio (s3-pro-free)"),
)

ENGINE_PREFERENCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "자동 (현재 설정)"),
    ("colab_s2pro", "Colab S2-Pro 우선"),
    ("fish", "Fish Audio 사용"),
)

DRAMA3_ENGINE_CHOICE: tuple[str, str] = (
    "colab_drama3",
    "Colab Drama 3 (대본 낭독 전용 · 최고 연기)",
)

DRAMA3_GPU_CHOICES: tuple[tuple[str, str], ...] = (
    ("G4", "G4 96GB (추천)"),
    ("A100", "A100 80GB"),
    ("H100", "H100 80GB"),
)


def normalize_drama3_gpu_choice(raw: Any, *, default: str = "G4") -> str:
    """Normalize a Drama 3 GPU choice strictly to `G4` / `A100` / `H100` (default `G4`)."""
    from src.utils.common import normalize_drama3_gpu_choice as _shared_norm_gpu

    return _shared_norm_gpu(raw, default=default, choices=DRAMA3_GPU_CHOICES)

SCRIPT_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("single", "👤 1인 낭독"),
    ("multi", "🎭 다중 캐릭터 (2~4명 오디오 드라마)"),
)

BATCH_AUTO_MODE_CHOICES: tuple[tuple[str, str], ...] = (
    ("adapt_verify", "각색+검증"),
    ("adapt_verify_synth", "각색+검증+녹음"),
)
DEFAULT_BATCH_AUTO_MODE: str = "adapt_verify_synth"


def normalize_batch_auto_mode(raw: Any, *, default: str = DEFAULT_BATCH_AUTO_MODE) -> str:
    """Normalize a batch auto mode choice strictly to `adapt_verify` or `adapt_verify_synth`."""
    val = str(raw or "").strip().lower()
    if val in ("adapt_verify", "adapt+verify", "각색+검증"):
        return "adapt_verify"
    if val in ("adapt_verify_synth", "adapt+verify+synth", "full", "all", "각색+검증+녹음"):
        return "adapt_verify_synth"
    return default if default in ("adapt_verify", "adapt_verify_synth") else DEFAULT_BATCH_AUTO_MODE


def _is_public_release() -> bool:
    if callable(_imported_is_public_release_mode):
        try:
            return bool(_imported_is_public_release_mode())
        except Exception:
            pass
    return (_ColabS2ProError is None) and (_ColabDrama3Error is None)


def get_engine_preference_choices(
    *,
    has_drama3: bool = False,
    has_colab_s2pro: bool | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return combobox engine choices (public release exposes Fish Audio s3-pro-free only)."""
    s2_avail = (not _is_public_release()) if has_colab_s2pro is None else bool(has_colab_s2pro)
    if (not s2_avail) and (not has_drama3):
        return PUBLIC_ENGINE_PREFERENCE_CHOICES
    if not has_drama3:
        return ENGINE_PREFERENCE_CHOICES
    return (
        ENGINE_PREFERENCE_CHOICES[0],
        ENGINE_PREFERENCE_CHOICES[1],
        DRAMA3_ENGINE_CHOICE,
        ENGINE_PREFERENCE_CHOICES[2],
    )


def get_chunking_limits_for_engine(engine_pref: str = "auto") -> tuple[int, int]:
    """Return `(max_chars, min_chars)` tuned to the selected TTS engine."""
    pref = str(engine_pref or "auto").strip().lower()
    if pref == "colab_drama3":
        return DRAMA3_MAX_CHARS, DRAMA3_MIN_CHARS
    return DEFAULT_MAX_CHARS, DEFAULT_MIN_CHARS

LANGUAGE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "자동 감지"),
    ("ja", "일본어 (JP)"),
    ("ko", "한국어 (KR)"),
)

READING_STYLE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "자연 감정 낭독 (추천)"),
    ("calm", "차분한 오디오북"),
    ("bright", "밝고 활기차게"),
    ("gentle", "다정하고 부드럽게"),
)

DEFAULT_GEMINI_MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("neon_4", "⚡ 4 Neon (심층 분석 · Pro/Ultra)"),
    ("gemini-4-neon", "⚡ gemini-4-neon (유료 API · 심층 추론)"),
    ("gemini-2.5-pro", "Gemini 2.5 Pro (고정밀)"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash (빠름·추천)"),
    ("gemini-3-flash-preview", "Gemini 3 Flash"),
    ("gemini-3-pro-preview", "Gemini 3 Pro"),
)

THINKING_LEVEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("low", "Low (빠름)"),
    ("medium", "Medium (균형)"),
    ("high", "High (정밀)"),
    ("xhigh", "XHigh (최상)"),
)

PERSONA_VARIANT_CHOICES: tuple[tuple[str, str], ...] = tuple(
    getattr(
        _script_persona_adapter,
        "PERSONA_VARIANT_CHOICES",
        (
            ("official", "공식 인게임"),
            ("fanon_optimal_blend", "2차창작 최적배합"),
            ("fanon_pure_love", "순애·다정 모드"),
            ("fanon_spicy_meme", "개그·밈 강조"),
        ),
    )
)

ADAPTATION_INTENSITY_CHOICES: tuple[tuple[str, str], ...] = tuple(
    getattr(
        _script_persona_adapter,
        "ADAPTATION_INTENSITY_CHOICES",
        (
            ("preserve_info", "정보 100% 보존 (강의·공부형)"),
            ("conversational", "자연스러운 대화형"),
            ("immersive", "캐릭터 과몰입형"),
        ),
    )
)

INFO_RETENTION_CHOICES: tuple[tuple[str, str], ...] = tuple(
    getattr(
        _script_persona_adapter,
        "INFO_RETENTION_CHOICES",
        (
            ("preserve_all", "정보 100% 보존 (누락 금지)"),
            ("keep_core", "핵심 유지 (유연한 대화)"),
        ),
    )
)

DIALOGUE_STYLE_CHOICES: tuple[tuple[str, str], ...] = tuple(
    getattr(
        _script_persona_adapter,
        "DIALOGUE_STYLE_CHOICES",
        (
            ("tutor_1on1", "1:1 과외 (캐릭터 맞춤)"),
            ("lecture", "강의·낭독형"),
            ("conversational", "자연스러운 대화형"),
            ("immersive", "과몰입 드라마형"),
        ),
    )
)

EXPLANATION_DEPTH_CHOICES: tuple[tuple[str, str], ...] = tuple(
    getattr(
        _script_persona_adapter,
        "EXPLANATION_DEPTH_CHOICES",
        (
            ("active", "적극적 (비유·부가 풀이)"),
            ("moderate", "보통 (핵심 용어 풀이)"),
            ("minimal", "최소 (원문 위주 간결)"),
        ),
    )
)

VALID_EXPLANATION_DEPTHS: frozenset[str] = frozenset(
    getattr(
        _script_persona_adapter,
        "VALID_EXPLANATION_DEPTHS",
        frozenset(code for code, _ in EXPLANATION_DEPTH_CHOICES),
    )
)

DEFAULT_INFO_RETENTION: str = str(
    getattr(_script_persona_adapter, "DEFAULT_INFO_RETENTION", "keep_core")
)
DEFAULT_DIALOGUE_STYLE: str = str(
    getattr(_script_persona_adapter, "DEFAULT_DIALOGUE_STYLE", "tutor_1on1")
)
DEFAULT_EXPLANATION_DEPTH: str = str(
    getattr(_script_persona_adapter, "DEFAULT_EXPLANATION_DEPTH", "active")
)


def normalize_explanation_depth(explanation_depth: str | None) -> str:
    """Normalize an explanation-depth code or alias into `active` / `moderate` / `minimal`."""
    mod = _get_persona_adapter_module()
    fn = getattr(mod, "normalize_explanation_depth", None) if mod is not None else None
    if callable(fn):
        return str(fn(explanation_depth))
    raw = str(explanation_depth or DEFAULT_EXPLANATION_DEPTH).strip()
    if not raw:
        return DEFAULT_EXPLANATION_DEPTH
    code = raw.lower()
    compact = re.sub(r"\s+", "", code)
    if code in ("active", "high", "detailed", "rich", "full") or compact.startswith("적극"):
        return "active"
    if code in ("moderate", "normal", "medium", "mid", "balanced", "standard") or compact.startswith("보통"):
        return "moderate"
    if code in ("minimal", "min", "low", "concise", "brief", "none", "off", "short") or compact.startswith("최소"):
        return "minimal"
    return DEFAULT_EXPLANATION_DEPTH
CUSTOM_INSTRUCTION_OX_NATURAL_PRESET: str = (
    "원문의 OX 문제마다 질문, O/X 정답, 해설 근거를 빠뜨리지 말고 자연스러운 대화 속에 또렷하게 녹여줘"
)
CUSTOM_INSTRUCTION_PRESETS: tuple[tuple[str, str], ...] = (
    ("직접 입력 (비우기)", ""),
    ("OX 문제·정답·해설 누락 방지 (자연 대화)", CUSTOM_INSTRUCTION_OX_NATURAL_PRESET),
)
CUSTOM_INSTRUCTION_PLACEHOLDER: str = "직접 입력 또는 ▼에서 프리셋 선택"

ACTING_TAG_HELPER_NOTE = (
    "※ [웃으며], [단호하게], [평소 톤으로] 같은 괄호 연기 태그는 직접 수정·삭제할 수 있으며, "
    "소리 내어 읽히지 않고 감정 연기로만 반영됩니다 (강한 지시는 태그 전환 지점에서 자동 분리 합성)."
)
DRAMA3_ACTING_TAG_HELPER_NOTE = (
    "※ Drama 3 모드에서는 [살짝 당황하며], [평소 톤으로] 같은 자연어 지문과 "
    "<forceful>짧은 강조</forceful>, <whisper>속삭임</whisper>, <emphasis>핵심어</emphasis> 구간 태그가 그대로 반영됩니다."
)
MULTICHAR_ACTING_TAG_HELPER_NOTE = (
    "※ 다중 캐릭터 대본 형식: '캐릭터명: [연기 지문] 대사' (예: 유우카: [한숨] 선생님, 서류 확인해 주세요). "
    "아래 화자 매핑 패널에서 각 화자의 캐릭터를 직접 지정·수정할 수 있습니다."
)
MULTICHAR_DRAMA3_ACTING_TAG_HELPER_NOTE = (
    "※ Drama 3 다중 캐릭터 모드: '캐릭터명: [자연어 연기 지문] <whisper>속삭임</whisper> 대사' 형식으로 "
    "각 캐릭터의 음색과 감정 연기를 자연스럽게 생성합니다."
)

from src.controller.acting_tags import (
    CITATION_LIKE_BRACKET_RE as _CITATION_LIKE_BRACKET_RE,
    DRAMA3_PAIRED_WORD_TAG_RE as _DRAMA3_PAIRED_WORD_TAG_RE,
    DRAMA3_SPEAKER_MARKER_RE as _DRAMA3_SPEAKER_MARKER_RE,
    DRAMA3_WORD_TAGS as _DRAMA3_WORD_TAG_NAMES,
    DRAMA3_WORD_TAG_RE as _DRAMA3_WORD_TAG_RE,
    INLINE_ACTING_TAG_RE as _INLINE_ACTING_TAG_RE,
    find_drama3_word_tag_spans,
    find_drama3_word_tag_wrapper_spans,
    is_non_citation_bracket_tag as _is_non_citation_bracket_tag,
)
_DRAMA3_SECRET_TOKEN_RE = re.compile(r"\bba_drama3_[A-Za-z0-9_-]{6,}\b")
_HTML_ERROR_RE = re.compile(r"(?is)<!doctype\s+html|<html\b|<head\b|<body\b")

_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    }
)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class SynthesisCancelledError(RuntimeError):
    """Raised when document audio synthesis is cancelled by the user."""


class ColabConnectionAbortedError(RuntimeError):
    """Raised when Colab connection/auth cannot recover (preserving any saved checkpoint)."""

    def __init__(
        self,
        message: str,
        *,
        chunk_index: int = 0,
        total_chunks: int = 0,
        completed_chunks: int = 0,
        reason: str = "",
        original_error: BaseException | None = None,
        checkpoint_id: str = "",
        checkpoint_dir: str = "",
        resumable: bool = False,
        reconnect_attempts: int = 0,
        error_kind: str = "",
    ) -> None:
        super().__init__(message)
        self.chunk_index = int(chunk_index)
        self.total_chunks = int(total_chunks)
        self.completed_chunks = max(0, int(completed_chunks))
        self.reason = str(reason or message)
        self.original_error = original_error
        self.checkpoint_id = str(checkpoint_id or "")
        self.checkpoint_dir = str(checkpoint_dir or "")
        self.resumable = bool(resumable)
        self.reconnect_attempts = max(0, int(reconnect_attempts))
        self.error_kind = str(error_kind or "")


# ---------------------------------------------------------------------------
# Safe Utility, Inline Acting Tag & Connection Helpers
# ---------------------------------------------------------------------------

def _redact_text(msg: Any) -> str:
    raw = str(msg or "")
    if callable(_imported_redact_secrets):
        try:
            raw = str(_imported_redact_secrets(raw))
        except Exception:
            pass
    # Defense-in-depth redaction for private Drama 3 bearer tokens
    if "ba_drama3_" in raw:
        raw = _DRAMA3_SECRET_TOKEN_RE.sub("ba_drama3_***REDACTED***", raw)
    # Never dump raw Cloudflare/HTML error pages to beginner UI
    if _HTML_ERROR_RE.search(raw):
        low_raw = raw.lower()
        if "524" in raw or "504" in raw or "a timeout occurred" in low_raw or "gateway time-out" in low_raw:
            return "Colab 서버 응답 시간이 초과되었습니다 (Cloudflare HTTP 524 대기 제한)."
        if "530" in raw or "1033" in raw or "cloudflare" in low_raw:
            return "Colab 서버가 꺼져 있거나 Cloudflare 터널이 만료되었습니다 (HTTP 530)."
        return "서버에서 HTML 오류 페이지를 반환했습니다. Colab 서버 상태를 확인해 주세요."
    return raw


def _get_persona_adapter_module() -> Any:
    global _script_persona_adapter
    if _script_persona_adapter is None:
        try:
            from src.controller import script_persona_adapter as _mod

            _script_persona_adapter = _mod
        except Exception:
            return None
    return _script_persona_adapter


def strip_inline_acting_tags(text: str) -> str:
    """
    Remove `[...]` inline acting directives and Drama 3 word-tag wrappers (`<whisper>`,
    `</whisper>`, `<emphasis>`, etc.) while preserving spoken words inside paired tags.
    """
    raw = str(text or "")
    if "[" not in raw and "<" not in raw:
        return raw.strip()
    cleaned = raw
    if "[" in cleaned:
        mod = _get_persona_adapter_module()
        fn = getattr(mod, "strip_acting_tags_for_display_stats", None) if mod is not None else None
        if callable(fn):
            try:
                cleaned = str(fn(cleaned))
            except Exception:
                cleaned = _INLINE_ACTING_TAG_RE.sub(
                    lambda m: "" if _is_non_citation_bracket_tag(m.group(0)) else m.group(0),
                    cleaned,
                )
        else:
            cleaned = _INLINE_ACTING_TAG_RE.sub(
                lambda m: "" if _is_non_citation_bracket_tag(m.group(0)) else m.group(0),
                cleaned,
            )
        # Ensure any remaining non-citation free-form bracket stage direction (KR/JP/EN) is also stripped
        if "[" in cleaned:
            cleaned = _INLINE_ACTING_TAG_RE.sub(
                lambda m: "" if _is_non_citation_bracket_tag(m.group(0)) else m.group(0),
                cleaned,
            )
    if "<" in cleaned:
        cleaned = _DRAMA3_SPEAKER_MARKER_RE.sub("", cleaned)
        cleaned = _DRAMA3_WORD_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    return cleaned.strip()


def find_inline_acting_tag_spans(text: str) -> list[tuple[int, int, str]]:
    """
    Return `[(start, end, tag_text), ...]` spans strictly for `[...]` bracket acting directives
    in `text` (never leaking `<whisper>`/`</whisper>` tokens, excluding numeric citations like `[1]`,
    and capturing all KR/JP/EN free-form Drama 3 stage directions).
    """
    raw = str(text or "")
    if "[" not in raw:
        return []
    n = len(raw)
    collected: dict[tuple[int, int], str] = {}

    mod = _get_persona_adapter_module()
    fn = getattr(mod, "extract_acting_tag_spans", None) if mod is not None else None
    if callable(fn):
        try:
            spans = fn(raw)
            if isinstance(spans, list):
                for s, e, t in spans:
                    si, ei, ts = int(s), int(e), str(t)
                    if 0 <= si < ei <= n and _is_non_citation_bracket_tag(ts) and raw[si:ei] == ts:
                        collected[(si, ei)] = ts
        except Exception:
            pass

    for m in _INLINE_ACTING_TAG_RE.finditer(raw):
        tok = m.group(0)
        if _is_non_citation_bracket_tag(tok):
            collected[(m.start(), m.end())] = tok

    ordered = sorted(collected.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    result: list[tuple[int, int, str]] = []
    last_end = -1
    for (s, e), tok in ordered:
        if s >= last_end:
            result.append((s, e, tok))
            last_end = e
    return result


def _spoken_length(text: str) -> int:
    return len(strip_inline_acting_tags(text))


def is_colab_timeout_error(exc: BaseException | None) -> bool:
    """
    Return True when `exc` represents a Colab/Cloudflare response timeout
    (`error_kind == "timeout"`, HTTP 524/504, `ReadTimeout`/`WriteTimeout`/`PoolTimeout`,
    or Cloudflare timeout wording) where the server may still be alive/busy rather than
    having an expired tunnel (HTTP 530).
    """
    if exc is None or isinstance(exc, SynthesisCancelledError):
        return False
    timeout_type_names = frozenset({"ReadTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException"})
    hard_non_timeout_markers = (
        "http 530",
        "status 530",
        "error 530",
        "1033",
        "http 401",
        "http 403",
        "unauthorized",
        "forbidden",
    )
    timeout_markers = (
        "http 524",
        "status 524",
        "error 524",
        "524 a timeout",
        "524:",
        "http 504",
        "status 504",
        "error 504",
        "504 gateway",
        "시간이 초과",
        "시간 초과",
        "대기 시간 초과",
        "cloudflare 대기",
        "readtimeout",
        "writetimeout",
        "pooltimeout",
    )
    visited: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        err_kind = str(getattr(cur, "error_kind", "") or "").strip().lower()
        if err_kind == "timeout":
            return True
        if err_kind in ("auth", "unconfigured", "config", "tunnel_down"):
            return False
        sc = getattr(cur, "status_code", None)
        if sc in (504, 524):
            return True
        if sc in (401, 403, 530):
            return False
        cls_name = type(cur).__name__
        if cls_name in timeout_type_names and cls_name != "ConnectTimeout":
            return True
        msg_l = str(cur).lower()
        if any(m in msg_l for m in hard_non_timeout_markers):
            return False
        if any(m in msg_l for m in timeout_markers):
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def is_fatal_colab_connection_error(exc: BaseException | None) -> bool:
    """
    Return True for hard offline / DNS / Cloudflare 530 / auth errors that should fail fast
    instead of wasting retries (while keeping transient blips and response timeouts retryable).
    """
    if exc is None:
        return False
    if is_colab_timeout_error(exc):
        return False
    if _ColabS2ProUnavailableError is not None and isinstance(exc, _ColabS2ProUnavailableError):
        return True
    if _ColabS2ProAuthError is not None and isinstance(exc, _ColabS2ProAuthError):
        return True
    if _ColabDrama3UnavailableError is not None and isinstance(exc, _ColabDrama3UnavailableError):
        return True
    if _ColabDrama3AuthError is not None and isinstance(exc, _ColabDrama3AuthError):
        return True

    # Walk exception chain (__cause__ / __context__) and check class names & messages
    visited: set[int] = set()
    cur: BaseException | None = exc
    fatal_type_names = frozenset(
        {
            "ColabS2ProUnavailableError",
            "ColabS2ProAuthError",
            "ColabDrama3UnavailableError",
            "ColabDrama3AuthError",
            "ColabConnectionAbortedError",
            "ConnectError",
            "gaierror",
        }
    )
    fatal_markers = (
        "getaddrinfo failed",
        "name or service not known",
        "nodename nor servname",
        "failed to resolve",
        "http 530",
        "status 530",
        "error 530",
        "530 origin",
        "1033",
        "cloudflare tunnel",
        "argo tunnel error",
        "터널이 만료",
        "터널 만료",
        "서버가 꺼져",
        "연결할 수 없",
        "연결 끊김",
        "http 401",
        "http 403",
        "unauthorized",
        "forbidden",
        "인증 실패",
        "인증 토큰",
        "winerror 10061",
        "connection refused",
        "actively refused",
        "colab 미설정",
        "drama 3 미설정",
        "drama3 미설정",
        "초기화되지 않았",
    )
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        cls_name = type(cur).__name__
        if cls_name in fatal_type_names:
            return True
        err_kind = str(getattr(cur, "error_kind", "") or "").strip().lower()
        if err_kind in ("auth", "tunnel_down", "unconfigured"):
            return True
        msg_l = str(cur).lower()
        if any(marker in msg_l for marker in fatal_markers):
            return True
        nxt = cur.__cause__ if cur.__cause__ is not None else cur.__context__
        cur = nxt
    return False


_NON_AUTH_STATUS_ERROR_KINDS: frozenset[str] = frozenset(
    {
        "ssh_proxy_403",
        "ssh_proxy_rejected",
        "tunnel",
        "tunnel_down",
        "connection",
        "connect_error",
        "timeout",
        "offline",
        "error",
        "boot_error",
        "cancelled",
        "runtime",
        "wrong_model_family",
        "server_error",
        "unconfigured",
    }
)

_SSH_PROXY_STATUS_MSG_MARKERS: tuple[str, ...] = (
    "/colab/ssh",
    "런타임 프록시",
    "runtime-proxy",
    "runtime proxy",
    "colab-runtime-proxy",
    "ssh proxy",
    "ssh-proxy",
    "oauth 정상",
    "suppress_origin",
    "kex_exchange_identification",
    "banner exchange",
)

_NON_AUTH_STATUS_MSG_MARKERS: tuple[str, ...] = _SSH_PROXY_STATUS_MSG_MARKERS + (
    "cloudflare",
    "cloudflared",
    "trycloudflare",
    "터널 자동 전환",
    "터널 전환",
    "터널 만료",
    "터널이 만료",
)

_EXPLICIT_HARD_AUTH_MSG_MARKERS: tuple[str, ...] = (
    "401",
    "unauthorized",
    "invalid_grant",
    "token expired",
    "colab auth login",
    "oauth 토큰 만료",
    "인증 토큰",
    "토큰 불일치",
    "invalid token",
    "invalid api key",
    "api key mismatch",
    "api 키",
)

_STRICT_AUTH_STATUS_MSG_MARKERS: tuple[str, ...] = (
    "401",
    "unauthorized",
    "인증 실패",
    "인증 오류",
    "토큰 만료",
    "토큰 확인",
    "토큰 불일치",
    "api 키",
    "api key",
    "invalid token",
    "invalid api key",
    "forbidden",
)


def _is_non_auth_proxy_or_tunnel_text(low: str) -> bool:
    """Return True when lowercase error text describes an SSH runtime-proxy or tunnel issue, not API-key/OAuth auth."""
    if not low:
        return False
    if any(m in low for m in _EXPLICIT_HARD_AUTH_MSG_MARKERS):
        return False
    return any(m in low for m in _NON_AUTH_STATUS_MSG_MARKERS)


def _is_ssh_proxy_rejection_text(low: str) -> bool:
    """Return True when lowercase error text specifically describes a `/colab/ssh` runtime-proxy rejection."""
    if not low:
        return False
    if any(m in low for m in _EXPLICIT_HARD_AUTH_MSG_MARKERS):
        return False
    return any(m in low for m in _SSH_PROXY_STATUS_MSG_MARKERS)


def is_reconnectable_colab_error(exc: BaseException | None) -> bool:
    """
    Return True when `exc` represents a Colab tunnel/network disconnect that can
    legitimately be recovered by silent endpoint refresh / reconnect (and False for
    response timeouts like HTTP 524/504, auth errors, unconfigured endpoints,
    cancellations, or non-connection logic errors).
    """
    if exc is None or isinstance(exc, SynthesisCancelledError):
        return False
    if is_colab_timeout_error(exc):
        return False

    # Walk exception chain once to collect nodes
    chain: list[BaseException] = []
    visited: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__

    non_reconnectable_markers = (
        "http 401",
        "http 403",
        "unauthorized",
        "forbidden",
        "인증 실패",
        "인증 토큰",
        "colab 미설정",
        "drama 3 미설정",
        "drama3 미설정",
        "설정되어 있지 않",
        "초기화되지 않았",
    )
    non_reconnectable_hard_config_markers = (
        "colab 미설정",
        "drama 3 미설정",
        "drama3 미설정",
        "설정되어 있지 않",
        "초기화되지 않았",
    )
    # Pass 1: Hard disqualifiers (auth/config/timeout errors must never trigger dead-tunnel reconnect storms)
    for node in chain:
        if _ColabS2ProAuthError is not None and isinstance(node, _ColabS2ProAuthError):
            return False
        if _ColabDrama3AuthError is not None and isinstance(node, _ColabDrama3AuthError):
            return False
        if type(node).__name__ in ("ColabS2ProAuthError", "ColabDrama3AuthError"):
            return False
        err_kind = str(getattr(node, "error_kind", "") or "").strip().lower()
        if err_kind in ("auth", "unconfigured", "config", "timeout"):
            return False
        if getattr(node, "reconnectable", None) is False:
            return False
        if getattr(node, "status_code", None) in (504, 524):
            return False
        msg_l = str(node).lower()
        if any(m in msg_l for m in non_reconnectable_hard_config_markers):
            return False
        if err_kind in ("ssh_proxy_403", "ssh_proxy_rejected"):
            continue
        if _is_non_auth_proxy_or_tunnel_text(msg_l):
            continue
        if any(m in msg_l for m in non_reconnectable_markers):
            return False

    # Pass 2: Explicit positive metadata or known network/tunnel error types
    reconnectable_type_names = frozenset(
        {
            "ColabS2ProUnavailableError",
            "ColabDrama3UnavailableError",
            "ColabConnectionAbortedError",
            "ConnectError",
            "ConnectTimeout",
            "RemoteProtocolError",
            "ReadError",
            "WriteError",
            "NetworkError",
            "HTTPError",
            "gaierror",
        }
    )
    reconnectable_markers = (
        "timed out",
        "timeout",
        "http 530",
        "status 530",
        "error 530",
        "530 origin",
        "http 502",
        "http 503",
        "http 520",
        "http 521",
        "http 522",
        "http 523",
        "http 525",
        "http 526",
        "1033",
        "cloudflare",
        "터널",
        "서버가 꺼져",
        "연결 끊",
        "연결 오류",
        "연결할 수 없",
        "connection reset",
        "connection refused",
        "broken pipe",
        "remoteprotocol",
        "disconnect",
        "unreachable",
        "getaddrinfo failed",
    )
    for node in chain:
        if getattr(node, "reconnectable", None) is True:
            return True
        err_kind = str(getattr(node, "error_kind", "") or "").strip().lower()
        if err_kind in ("ssh_proxy_403", "ssh_proxy_rejected", "tunnel", "tunnel_down"):
            return True
        if _ColabS2ProUnavailableError is not None and isinstance(node, _ColabS2ProUnavailableError):
            return True
        if _ColabDrama3UnavailableError is not None and isinstance(node, _ColabDrama3UnavailableError):
            return True
        if isinstance(node, (TimeoutError, ConnectionError)):
            return True
        if type(node).__name__ in reconnectable_type_names:
            return True
        msg_l = str(node).lower()
        if _is_non_auth_proxy_or_tunnel_text(msg_l):
            return True
        if any(m in msg_l for m in reconnectable_markers):
            return True

    return is_fatal_colab_connection_error(exc)


def format_colab_error_reason_korean(exc: BaseException | str) -> str:
    """Convert raw Colab/network/530/524 timeout errors into concise beginner-friendly Korean guidance."""
    is_timeout_exc = isinstance(exc, BaseException) and is_colab_timeout_error(exc)
    exc_err_kind = (
        str(getattr(exc, "error_kind", "") or "").strip().lower()
        if isinstance(exc, BaseException)
        else ""
    )
    raw = _redact_text(exc).strip()
    low = raw.lower()
    is_drama3 = ("drama 3" in low) or ("drama3" in low) or (
        isinstance(exc, BaseException)
        and (
            (_ColabDrama3Error is not None and isinstance(exc, _ColabDrama3Error))
            or "drama3" in type(exc).__name__.lower()
        )
    )
    # 0) Never misclassify `/colab/ssh` runtime-proxy HTTP 403 as an API-key mismatch!
    if exc_err_kind in ("ssh_proxy_403", "ssh_proxy_rejected") or _is_ssh_proxy_rejection_text(low):
        srv = "Colab Drama 3" if is_drama3 else "Colab"
        return (
            f"{srv} SSH 런타임 프록시 연결이 거부되었습니다 "
            "(OAuth 정상 · Cloudflare 터널 자동 전환 또는 재연결 대상)."
        )
    # 1) Check Cloudflare 524/504 & server response timeouts FIRST (never blame dead tunnel/server off!)
    timeout_text_markers = (
        "http 524",
        "status 524",
        "error 524",
        "524 a timeout",
        "524:",
        "http 504",
        "status 504",
        "error 504",
        "504 gateway",
        "시간이 초과",
        "시간 초과",
        "대기 시간 초과",
        "timed out",
        "timeout",
        "readtimeout",
        "connecttimeout",
        "writetimeout",
        "pooltimeout",
    )
    if (is_timeout_exc or any(k in low for k in timeout_text_markers)) and not any(
        k in low for k in ("530", "1033", "401", "403")
    ):
        if is_drama3 or any(k in low for k in ("524", "504", "cloudflare", "터널")):
            srv = "Colab Drama 3" if is_drama3 else "Colab"
            return (
                f"{srv} 서버 응답 시간이 초과되었습니다 (Cloudflare 터널 대기 제한). "
                "잠시 후 이어서 다시 시도해 주세요."
            )
        return "Colab 서버 응답 시간이 초과되었습니다. 연결 상태를 확인한 뒤 이어서 생성할 수 있습니다."
    if (
        not _is_non_auth_proxy_or_tunnel_text(low)
        and any(k in low for k in ("401", "403", "unauthorized", "forbidden", "인증", "토큰"))
    ):
        return "Colab 서버 인증 토큰(Key)이 일치하지 않습니다. 연결 설정을 확인해 주세요."
    if any(k in low for k in ("530", "1033", "getaddrinfo", "name or service", "nodename", "터널", "cloudflare")):
        return "Colab 서버가 꺼져 있거나 Cloudflare 터널 주소가 만료되었습니다."
    if any(k in low for k in ("connection refused", "10061", "actively refused")):
        return "Colab 서버 포트가 닫혀 있어 연결을 거부했습니다."
    if raw:
        return raw if len(raw) <= 180 else (raw[:177] + "...")
    return "Colab 서버에 연결할 수 없습니다. 서버가 켜져 있는지 확인해 주세요."


def _shorten_gpu_label(gpu: str) -> str:
    g = str(gpu or "").strip()
    if not g:
        return ""
    up = g.upper()
    if "B200" in up:
        return "B200"
    if "PRO 6000" in up or "BLACKWELL" in up or re.search(r"\bG4\b", up):
        return "G4"
    for token in ("H100", "A100", "L40S", "L40", "L4", "V100", "T4", "P100", "RTX 4090", "RTX 3090"):
        if token.lower() in g.lower():
            return token
    g = re.sub(r"(?i)^(NVIDIA|Tesla)\s+", "", g).strip()
    return g[:18]


def _normalize_quant_label(quant: str) -> str:
    from src.utils.common import normalize_quant_label as _shared_norm_quant

    return _shared_norm_quant(quant, max_len=10)


def _shorten_lora_label(lora: str) -> str:
    name = str(lora or "").strip()
    if not name or name.lower() in ("none", "off", "null", "false", "0", "-"):
        return ""
    stem = Path(name).stem if ("." in name or "/" in name or "\\" in name) else name
    if len(stem) > 22:
        stem = stem[:19] + "..."
    return stem


def normalize_colab_status_dict(raw: Any) -> dict[str, Any]:
    """Normalize any Colab status payload into a consistent dict for UI rendering."""
    if not isinstance(raw, dict):
        return {
            "state": "unconfigured",
            "gpu": "",
            "quantization": "",
            "lora": "",
            "lora_scale": 0.0,
            "rtt_ms": 0.0,
            "message": "",
            "error_kind": "",
            "url": "",
            "auth_error": False,
            "session_preserved": False,
            "preserved_session_id": "",
            "preserved_endpoint": "",
            "preserved_gpu_type": "",
            "preserved_vram_gb": 0.0,
            "preserved_reason": "",
            "has_live_gpu": False,
        }
    state = str(raw.get("state") or "").strip().lower()
    raw_preserved = bool(raw.get("session_preserved", False))
    if state not in ("connected", "checking", "offline", "unconfigured"):
        if raw.get("ok") is True:
            state = "connected"
        elif raw.get("ok") is False or raw_preserved:
            state = "offline"
        else:
            state = "unconfigured"
    if raw_preserved and state == "unconfigured":
        state = "offline"
    session_preserved = False if state == "connected" else raw_preserved
    try:
        lora_scale = float(raw.get("lora_scale") or 0.0)
    except Exception:
        lora_scale = 0.0
    try:
        rtt_ms = float(raw.get("rtt_ms") or 0.0)
    except Exception:
        rtt_ms = 0.0
    try:
        preserved_vram_gb = float(raw.get("preserved_vram_gb") or 0.0)
    except Exception:
        preserved_vram_gb = 0.0
    auth_error = bool(raw.get("auth_error", False))
    error_kind = str(raw.get("error_kind") or "").strip()
    if auth_error and not error_kind:
        error_kind = "auth"
    has_live_gpu = bool(raw.get("has_live_gpu", False)) or (state == "connected") or session_preserved
    return {
        "state": state,
        "gpu": str(raw.get("gpu") or "").strip(),
        "quantization": str(raw.get("quantization") or "").strip(),
        "lora": str(raw.get("lora") or "").strip(),
        "lora_scale": lora_scale,
        "rtt_ms": rtt_ms,
        "message": _redact_text(raw.get("message") or raw.get("error") or ""),
        "error_kind": error_kind,
        "url": str(raw.get("url") or "").strip(),
        "auth_error": auth_error,
        "session_preserved": session_preserved,
        "preserved_session_id": str(raw.get("preserved_session_id") or "").strip(),
        "preserved_endpoint": str(raw.get("preserved_endpoint") or "").strip(),
        "preserved_gpu_type": str(raw.get("preserved_gpu_type") or "").strip(),
        "preserved_vram_gb": preserved_vram_gb,
        "preserved_reason": _redact_text(raw.get("preserved_reason") or "").strip(),
        "has_live_gpu": has_live_gpu,
    }


def _is_status_auth_error(info: dict[str, Any]) -> bool:
    """
    Return True ONLY for genuine OAuth/API-key auth errors, never misclassifying
    `/colab/ssh` runtime-proxy HTTP 403 or Cloudflare tunnel failures as `인증 오류`.
    """
    if bool(info.get("auth_error", False)):
        return True
    err_kind = str(info.get("error_kind") or "").strip().lower()
    if err_kind == "auth":
        return True
    if err_kind in _NON_AUTH_STATUS_ERROR_KINDS:
        return False
    msg_l = str(info.get("message") or "").strip().lower()
    if not msg_l:
        return False
    if _is_non_auth_proxy_or_tunnel_text(msg_l):
        return False
    if err_kind:
        return False
    return any(m in msg_l for m in _STRICT_AUTH_STATUS_MSG_MARKERS)


def format_colab_status_pill_visuals(
    status_info: dict[str, Any],
    *,
    engine_pref: str = "auto",
    drama3_status: dict[str, Any] | None = None,
) -> tuple[str, str, str, str, str, str]:
    """
    Build visual text & colors for the studio header/status bar.

    Returns `(main_text, main_bg, main_fg, compact_colab_text, compact_colab_bg, tooltip_text)`.
    """
    info = normalize_colab_status_dict(status_info)
    state = info["state"]
    session_preserved = bool(info.get("session_preserved", False))
    gpu_short = _shorten_gpu_label(info["gpu"])
    preserved_gpu_short = _shorten_gpu_label(info["preserved_gpu_type"] or info["gpu"])
    quant_short = _normalize_quant_label(info["quantization"])
    lora_short = _shorten_lora_label(info["lora"])
    rtt_ms = info["rtt_ms"]
    msg = info["message"]

    details: list[str] = []
    if gpu_short:
        details.append(gpu_short)
    if quant_short:
        details.append(quant_short)
    if lora_short:
        details.append(f"LoRA: {lora_short}")
    detail_str = " · ".join(details)

    if state == "connected":
        colab_text = f"🟢 Colab 연결됨 ({detail_str})" if detail_str else "🟢 Colab 연결됨"
        colab_bg = "#0F766E"
        compact_text = f"Colab: 🟢 {gpu_short or '연결됨'}"
        compact_bg = "#0F766E"
    elif state == "checking":
        colab_text = "🟡 연결 확인 중..."
        colab_bg = "#D97706"
        compact_text = "Colab: 🟡 확인 중"
        compact_bg = "#D97706"
    elif session_preserved:
        colab_text = (
            f"🟠 Colab GPU 유지 중 ({preserved_gpu_short} · 재연결 가능)"
            if preserved_gpu_short
            else "🟠 Colab GPU 유지 중 (재연결 가능)"
        )
        colab_bg = "#B45309"
        compact_text = f"Colab: 🟠 {preserved_gpu_short} 유지 중" if preserved_gpu_short else "Colab: 🟠 GPU 유지 중"
        compact_bg = "#B45309"
    elif state == "offline":
        if _is_status_auth_error(info):
            colab_text = "🔴 Colab 인증 오류 (토큰 확인 필요)"
        else:
            colab_text = "🔴 Colab 연결 끊김 (터널 만료 / 서버 꺼짐)"
        colab_bg = "#DC2626"
        compact_text = "Colab: 🔴 끊김"
        compact_bg = "#DC2626"
    else:
        colab_text = "⚪ Colab 미설정"
        colab_bg = "#64748B"
        compact_text = "Colab: ⚪ 미설정"
        compact_bg = "#64748B"

    # Build rich tooltip
    tip_lines: list[str] = [f"상태: {colab_text}"]
    if session_preserved:
        if preserved_gpu_short or info["gpu"]:
            vram_s = f" ({info['preserved_vram_gb']:.0f}GB)" if info["preserved_vram_gb"] >= 1.0 else ""
            tip_lines.append(f"보존 중인 GPU: {info['preserved_gpu_type'] or info['gpu']}{vram_s}")
        if info["preserved_session_id"]:
            tip_lines.append(f"세션 ID: {info['preserved_session_id']}")
        if info["preserved_reason"]:
            tip_lines.append(f"원인: {info['preserved_reason']}")
        elif msg:
            tip_lines.append(f"메시지: {msg}")
        tip_lines.append("💡 할당된 GPU 세션이 아직 살아 있습니다. 재연결하면 같은 GPU를 그대로 이어서 사용합니다.")
    else:
        if info["gpu"]:
            tip_lines.append(f"GPU: {info['gpu']}")
        if quant_short:
            tip_lines.append(f"정밀도: {quant_short}")
        if info["lora"] and lora_short:
            scale_s = f" (scale {info['lora_scale']:.2f})" if info["lora_scale"] > 0 else ""
            tip_lines.append(f"LoRA: {info['lora']}{scale_s}")
        if rtt_ms > 0:
            tip_lines.append(f"응답 속도: {rtt_ms:.0f} ms")
        if msg:
            tip_lines.append(f"메시지: {msg}")
    tooltip = "\n".join(tip_lines)

    pref = str(engine_pref or "auto").strip().lower()
    if pref == "fish_api":
        pub_tip = (
            "현재 음성(TTS) 엔진: 🐟 Fish Audio (s3-pro-free)\n"
            "• Fish Audio Cloud API (s3-pro-free) 모델로 대본을 고음질 WAV/MP3로 합성합니다.\n"
            "• ⚙️ 설정 → 1단계에서 Fish Audio API 키 또는 웹 크레딧(MCP)을 연결해 사용할 수 있습니다."
        )
        return "🐟 Fish Audio (s3-pro-free)", "#0F766E", "#FFFFFF", "", "", pub_tip
    if pref == "fish":
        fish_tip = f"현재 선택: 🐟 Fish Audio (지정)\n---\n{tooltip}"
        return "🐟 Fish Audio (지정)", "#2563EB", "#FFFFFF", compact_text, compact_bg, fish_tip
    if pref == "colab_drama3":
        if drama3_status is not None:
            d3 = normalize_drama3_status_dict(drama3_status)
            d3_state = d3["state"]
            d3_gpu = _shorten_gpu_label(d3["gpu"])
            d3_p_gpu = _shorten_gpu_label(d3["preserved_gpu_type"] or d3["gpu"])
            _d3_text, _d3_bg, _d3_fg, d3_pill_tip = format_drama3_status_pill_visuals(d3)
            if d3_state == "connected":
                d3_compact_text = f"Drama 3: 🟢 {d3_gpu or '연결됨'}"
                d3_compact_bg = "#047857"
            elif d3_state == "checking":
                d3_compact_text = "Drama 3: 🟡 확인 중"
                d3_compact_bg = "#D97706"
            elif d3["session_preserved"]:
                d3_compact_text = f"Drama 3: 🟠 {d3_p_gpu} 유지 중" if d3_p_gpu else "Drama 3: 🟠 GPU 유지 중"
                d3_compact_bg = "#B45309"
            elif d3_state == "offline":
                if _is_status_auth_error(d3):
                    d3_compact_text = "Drama 3: 🔴 인증 오류"
                else:
                    d3_compact_text = "Drama 3: 🔴 끊김"
                d3_compact_bg = "#DC2626"
            else:
                d3_compact_text = "Drama 3: ⚪ 미설정"
                d3_compact_bg = "#64748B"
            d3_tip = f"현재 선택: 🎬 Colab Drama 3 (대본 낭독 전용)\n---\n{d3_pill_tip}"
            return "🎬 Colab Drama 3 (대본 낭독 전용)", "#6D28D9", "#FFFFFF", d3_compact_text, d3_compact_bg, d3_tip
        d3_tip = "현재 선택: 🎬 Colab Drama 3 (대본 낭독 전용)"
        return "🎬 Colab Drama 3 (대본 낭독 전용)", "#6D28D9", "#FFFFFF", "", "", d3_tip

    if pref == "auto" and drama3_status is not None:
        d3_auto = normalize_drama3_status_dict(drama3_status)
        if d3_auto["state"] == "connected":
            d3_gpu_auto = _shorten_gpu_label(d3_auto["gpu"])
            auto_compact_text = f"Drama 3: 🟢 {d3_gpu_auto or '연결됨'} (엔진 미선택)"
            auto_compact_bg = "#6D28D9"
            auto_tip = (
                f"{tooltip}\n---\n"
                "💡 Colab Drama 3 서버가 연결되어 있지만 현재 엔진이 '자동'으로 되어 있습니다.\n"
                "Drama 3로 녹음하려면 엔진에서 'Colab Drama 3'를 선택해 주세요."
            )
            return colab_text, colab_bg, "#FFFFFF", auto_compact_text, auto_compact_bg, auto_tip
        if d3_auto["session_preserved"]:
            d3_p_gpu_auto = _shorten_gpu_label(d3_auto["preserved_gpu_type"] or d3_auto["gpu"])
            auto_compact_text = f"Drama 3: 🟠 {d3_p_gpu_auto} 유지 중" if d3_p_gpu_auto else "Drama 3: 🟠 GPU 유지 중"
            auto_compact_bg = "#B45309"
            _d3_t, _d3_bg, _d3_fg, d3_auto_tip = format_drama3_status_pill_visuals(d3_auto)
            auto_tip = f"{tooltip}\n---\n{d3_auto_tip}"
            return colab_text, colab_bg, "#FFFFFF", auto_compact_text, auto_compact_bg, auto_tip

    return colab_text, colab_bg, "#FFFFFF", "", "", tooltip


def normalize_drama3_status_dict(raw: Any) -> dict[str, Any]:
    """Normalize a Drama 3 telemetry dict into a consistent UI payload (isolated from S2-Pro)."""
    if not isinstance(raw, dict):
        return {
            "state": "unconfigured",
            "configured": False,
            "online": False,
            "gpu": "",
            "vram_gb": 0.0,
            "model": "",
            "quantization": "",
            "custom_model": "",
            "multi_speaker": True,
            "native_multi_speaker": False,
            "rtt_ms": 0.0,
            "url": "",
            "message": "",
            "auth_error": False,
            "error_kind": "",
            "session_preserved": False,
            "preserved_session_id": "",
            "preserved_endpoint": "",
            "preserved_gpu_type": "",
            "preserved_vram_gb": 0.0,
            "preserved_reason": "",
            "has_live_gpu": False,
        }
    state = str(raw.get("state") or "").strip().lower()
    configured = raw.get("configured")
    online = raw.get("online")
    raw_preserved = bool(raw.get("session_preserved", False))
    if state not in ("connected", "checking", "offline", "unconfigured"):
        if online is True or raw.get("ok") is True:
            state = "connected"
        elif raw_preserved:
            state = "offline"
        elif configured is False:
            state = "unconfigured"
        elif online is False or raw.get("ok") is False:
            state = "offline"
        elif str(raw.get("url") or "").strip():
            state = "offline"
        else:
            state = "unconfigured"
    if raw_preserved and state == "unconfigured":
        state = "offline"
    if configured is None:
        configured = (state != "unconfigured") or raw_preserved
    elif raw_preserved:
        configured = True
    if online is None:
        online = state == "connected"
    session_preserved = False if (state == "connected" or bool(online)) else raw_preserved
    try:
        vram_gb = float(raw.get("vram_gb") or 0.0)
    except Exception:
        vram_gb = 0.0
    try:
        preserved_vram_gb = float(raw.get("preserved_vram_gb") or 0.0)
    except Exception:
        preserved_vram_gb = 0.0
    try:
        rtt_ms = float(raw.get("rtt_ms") or 0.0)
    except Exception:
        rtt_ms = 0.0
    auth_error = bool(raw.get("auth_error", False))
    error_kind = str(raw.get("error_kind") or "").strip()
    if auth_error and not error_kind:
        error_kind = "auth"
    native_ms = bool(raw.get("native_multi_speaker", False))
    has_live_gpu = bool(raw.get("has_live_gpu", False)) or bool(online) or session_preserved
    return {
        "state": state,
        "configured": bool(configured),
        "online": bool(online),
        "gpu": str(raw.get("gpu") or "").strip(),
        "vram_gb": vram_gb,
        "model": str(raw.get("model") or "").strip(),
        "quantization": str(raw.get("quantization") or "").strip(),
        "custom_model": str(raw.get("custom_model") or "").strip(),
        "multi_speaker": bool(raw.get("multi_speaker", True)),
        "native_multi_speaker": native_ms,
        "rtt_ms": rtt_ms,
        "url": str(raw.get("url") or "").strip(),
        "message": _redact_text(raw.get("message") or raw.get("error") or ""),
        "auth_error": auth_error,
        "error_kind": error_kind,
        "session_preserved": session_preserved,
        "preserved_session_id": str(raw.get("preserved_session_id") or "").strip(),
        "preserved_endpoint": str(raw.get("preserved_endpoint") or "").strip(),
        "preserved_gpu_type": str(raw.get("preserved_gpu_type") or "").strip(),
        "preserved_vram_gb": preserved_vram_gb,
        "preserved_reason": _redact_text(raw.get("preserved_reason") or "").strip(),
        "has_live_gpu": has_live_gpu,
    }


def format_drama3_status_pill_visuals(status_info: dict[str, Any]) -> tuple[str, str, str, str]:
    """
    Build visual text, colors, and tooltip for the dedicated Drama 3 status pill.
    Returns `(pill_text, bg, fg, tooltip_text)`.
    """
    info = normalize_drama3_status_dict(status_info)
    state = info["state"]
    session_preserved = bool(info.get("session_preserved", False))
    gpu_short = _shorten_gpu_label(info["gpu"])
    preserved_gpu_short = _shorten_gpu_label(info["preserved_gpu_type"] or info["gpu"])
    vram_gb = info["vram_gb"]
    preserved_vram_gb = info["preserved_vram_gb"] or vram_gb
    quant_short = _normalize_quant_label(info["quantization"]) or ("FP8" if state == "connected" else "")
    custom_short = _shorten_lora_label(info["custom_model"])
    msg = info["message"]

    gpu_part = ""
    if gpu_short:
        if vram_gb >= 1.0 and "gb" not in gpu_short.lower():
            gpu_part = f"{gpu_short} {int(round(vram_gb))}GB"
        else:
            gpu_part = gpu_short
    elif vram_gb >= 1.0:
        gpu_part = f"{int(round(vram_gb))}GB"

    details: list[str] = []
    if gpu_part:
        details.append(gpu_part)
    if quant_short:
        details.append(quant_short)
    if custom_short:
        details.append(f"Custom: {custom_short}")
    detail_str = " · ".join(details)

    if state == "connected":
        text = f"🟢 Drama 3 연결됨 ({detail_str})" if detail_str else "🟢 Drama 3 연결됨"
        bg = "#047857"
    elif state == "checking":
        text = "🟡 Drama 3 확인 중..."
        bg = "#D97706"
    elif session_preserved:
        text = (
            f"🟠 Drama 3 GPU 유지 중 ({preserved_gpu_short} · 재연결 가능)"
            if preserved_gpu_short
            else "🟠 Drama 3 GPU 유지 중 (재연결 가능)"
        )
        bg = "#B45309"
    elif state == "offline":
        if _is_status_auth_error(info):
            text = "🔴 Drama 3 인증 오류"
        else:
            text = "🔴 Drama 3 끊김"
        bg = "#DC2626"
    else:
        text = "⚪ Drama 3 미설정"
        bg = "#64748B"

    tip_lines: list[str] = [f"Drama 3 상태: {text}"]
    if session_preserved:
        raw_p_gpu = info["preserved_gpu_type"] or info["gpu"]
        if raw_p_gpu:
            vram_s = (
                f" ({preserved_vram_gb:.0f}GB)"
                if preserved_vram_gb >= 1.0 and "gb" not in raw_p_gpu.lower()
                else ""
            )
            tip_lines.append(f"보존 중인 GPU: {raw_p_gpu}{vram_s}")
        if info["preserved_session_id"]:
            tip_lines.append(f"세션 ID: {info['preserved_session_id']}")
        if info["preserved_reason"]:
            tip_lines.append(f"원인: {info['preserved_reason']}")
        elif msg:
            tip_lines.append(f"메시지: {msg}")
        tip_lines.append("💡 할당된 GPU 세션이 아직 살아 있습니다 (재할당 없이 바로 이어서 사용 가능).")
        tip_lines.append("• [⚡ 자동 연결]: 같은 GPU에 터널만 다시 연결합니다.")
        tip_lines.append("• [🛑 GPU 반납]: 사용하지 않을 경우 GPU를 즉시 반납합니다.")
        return text, bg, "#FFFFFF", "\n".join(tip_lines)

    if info["gpu"]:
        vram_s = f" ({vram_gb:.0f}GB)" if vram_gb >= 1.0 and "gb" not in info["gpu"].lower() else ""
        tip_lines.append(f"GPU: {info['gpu']}{vram_s}")
    if info["model"]:
        tip_lines.append(f"모델: {info['model']}")
    if quant_short:
        tip_lines.append(f"정밀도: {quant_short}")
    if info["custom_model"]:
        tip_lines.append(f"커스텀 모델: {info['custom_model']}")
    if state == "connected":
        if info["native_multi_speaker"]:
            tip_lines.append("다중 캐릭터: 네이티브 멀티스피커 지원")
        else:
            tip_lines.append("다중 캐릭터: 턴별 개별 고음질 합성")
    if info["rtt_ms"] > 0:
        tip_lines.append(f"응답 속도: {info['rtt_ms']:.0f} ms")
    if msg:
        tip_lines.append(f"메시지: {msg}")
    return text, bg, "#FFFFFF", "\n".join(tip_lines)


def _detect_reply_lang_for_script(text: str, selected_lang: str) -> str:
    code = str(selected_lang or "auto").strip().lower()
    if code in ("ko", "ja"):
        return code
    sample = strip_inline_acting_tags(text)[:600]
    kr_cnt = sum(1 for ch in sample if 0xAC00 <= ord(ch) <= 0xD7A3)
    jp_cnt = sum(1 for ch in sample if 0x3040 <= ord(ch) <= 0x30FF)
    if jp_cnt > kr_cnt and jp_cnt >= 3:
        return "ja"
    return "ko"


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call `fn(*args, **filtered_kwargs)`, dropping kwargs not accepted by `fn`'s signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    allowed = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return fn(*args, **filtered)


def _fallback_measure_active_speech_rms(audio_f32: np.ndarray, *, gate_dbfs: float = -35.0) -> float:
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


def measure_active_speech_rms(audio_f32: np.ndarray, *, gate_dbfs: float = -35.0) -> float:
    """Measure active-speech RMS on frames above `gate_dbfs`."""
    if callable(_imported_measure_rms):
        return float(_imported_measure_rms(audio_f32, gate_dbfs=gate_dbfs))
    return _fallback_measure_active_speech_rms(audio_f32, gate_dbfs=gate_dbfs)


def _fallback_soft_limit_pcm_f32(
    audio_f32: np.ndarray,
    *,
    knee: float = 0.82,
    ceiling: float = 0.95,
) -> np.ndarray:
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.size == 0:
        return arr
    k = float(max(0.5, min(0.92, knee)))
    c = float(max(k + 0.02, min(0.985, ceiling)))
    abs_x = np.abs(arr)
    if float(np.max(abs_x)) <= k:
        return arr
    out = arr.copy()
    mask = abs_x > k
    headroom = c - k
    over = (abs_x[mask] - k) / headroom
    out[mask] = np.sign(arr[mask]) * (k + headroom * np.tanh(over))
    return out


def soft_limit_pcm_f32(
    audio_f32: np.ndarray,
    *,
    knee: float = 0.82,
    ceiling: float = 0.95,
) -> np.ndarray:
    """Transparent soft-knee peak limiter preventing hard clipping."""
    if callable(_imported_soft_limit):
        return np.asarray(_imported_soft_limit(audio_f32, knee=knee, ceiling=ceiling), dtype=np.float32)
    return _fallback_soft_limit_pcm_f32(audio_f32, knee=knee, ceiling=ceiling)


def _sanitize_filename_part(raw: str, fallback: str = "voice", max_len: int = 40) -> str:
    """Sanitize a filename component for safe cross-platform / Windows saving."""
    text = str(raw or "").strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._ ")
    if not text:
        text = fallback
    if len(text) > max_len:
        text = text[:max_len].rstrip("._ ") or fallback
    if text.upper() in _WINDOWS_RESERVED_STEMS:
        text = f"_{text}"
    return text


_SCRIPT_EXPORT_SUFFIX_RE = re.compile(r"(?:_(?:검증대본|각색대본))+(?:_\d+)?$")
_PLAIN_SCRIPT_SUFFIX_RE = re.compile(r"(?:_대본)+(?:_\d+)?$")
_EXPORTED_CHAPTER_PREFIX_RE = re.compile(r"_(?=(?:Ch|CH|ch)\.?\d+[_.-]|제?\d+장_)")


def _extract_clean_source_stem(
    source_filename: str,
    char_parts: Sequence[str] = (),
    *,
    fallback: str = "낭독",
    max_len: int = 80,
) -> str:
    r"""
    Extract a clean source stem (e.g. `Ch09_IS-LM모형`) from `source_filename`.

    Strips previously wrapped Voice Reader Studio script-export artifacts such as:
      - trailing `_검증대본` / `_각색대본` (and `_대본` when paired with an export prefix)
      - repeated leading `(?:\d{1,3}_)?<CharacterName>_` batch/script prefixes
      - trailing duplicate `_<CharacterName>`
      - stale character prefixes preceding an explicit chapter token (`ChNN_`, `N장_`, `제N장_`)
        when the loaded file was an exported `_검증대본` / `_각색대본` script
    """
    raw_name = str(source_filename or "").strip()
    stem_raw = Path(raw_name).stem if raw_name else ""
    if not stem_raw:
        return _sanitize_filename_part("", fallback=fallback, max_len=max_len) if fallback else ""

    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]+', "_", stem_raw)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if not cleaned:
        return _sanitize_filename_part("", fallback=fallback, max_len=max_len) if fallback else ""

    strip_tokens = sorted(
        {str(tok).strip("._ ") for tok in (char_parts or ()) if str(tok or "").strip("._ ")},
        key=len,
        reverse=True,
    )
    prefix_res = [
        (tok, re.compile(rf"^(?:\d{{1,3}}_)?{re.escape(tok)}(?:_|$)"))
        for tok in strip_tokens
    ]

    had_export_suffix = False
    had_char_prefix = False
    for _ in range(12):
        prev = cleaned
        m_exp = _SCRIPT_EXPORT_SUFFIX_RE.search(cleaned)
        if m_exp:
            rem = cleaned[: m_exp.start()].strip("._ ")
            if rem:
                cleaned = rem
                had_export_suffix = True

        for _tok, pref_re in prefix_res:
            m_pref = pref_re.match(cleaned)
            if m_pref:
                rem = cleaned[m_pref.end() :].strip("._ ")
                if rem:
                    cleaned = rem
                    had_char_prefix = True
                    break
                if had_export_suffix:
                    cleaned = ""
                    had_char_prefix = True
                    break

        if cleaned:
            for tok in strip_tokens:
                suffix_tok = f"_{tok}"
                if cleaned.endswith(suffix_tok) and len(cleaned) > len(suffix_tok):
                    cleaned = cleaned[: -len(suffix_tok)].strip("._ ")
                    break

        if cleaned and (had_export_suffix or had_char_prefix):
            m_plain = _PLAIN_SCRIPT_SUFFIX_RE.search(cleaned)
            if m_plain:
                rem = cleaned[: m_plain.start()].strip("._ ")
                if rem:
                    cleaned = rem
                    had_export_suffix = True

        if cleaned and had_export_suffix:
            m_ch = _EXPORTED_CHAPTER_PREFIX_RE.search(cleaned)
            if m_ch:
                rem = cleaned[m_ch.end() :].strip("._ ")
                if rem:
                    cleaned = rem

        if cleaned == prev or not cleaned:
            break

    if not cleaned:
        return _sanitize_filename_part("", fallback=fallback, max_len=max_len) if fallback else ""
    return _sanitize_filename_part(cleaned, fallback=fallback, max_len=max_len)


def build_default_output_filename(
    char_data: dict[str, Any] | None,
    source_filename: str = "",
    output_format: str = "wav",
) -> str:
    """Build a friendly default export filename: `<SourceStem>_<CharacterName>.<ext>`."""
    ext = "mp3" if str(output_format or "wav").strip().lower().lstrip(".") == "mp3" else "wav"
    char_label = ""
    if isinstance(char_data, dict):
        char_label = str(
            char_data.get("name_kr")
            or char_data.get("name_jp")
            or char_data.get("id")
            or ""
        ).strip()
    char_part = _sanitize_filename_part(char_label, fallback="캐릭터", max_len=36)
    stem_part = _extract_clean_source_stem(
        source_filename,
        (char_part,),
        fallback="낭독",
        max_len=80,
    )
    return f"{stem_part}_{char_part}.{ext}"


def build_multicharacter_default_output_filename(
    cast_chars: Sequence[dict[str, Any]],
    source_filename: str = "",
    output_format: str = "wav",
) -> str:
    """Build a friendly default export filename for multi-character audio dramas: `<SourceStem>_<CastNames>.<ext>`."""
    ext = "mp3" if str(output_format or "wav").strip().lower().lstrip(".") == "mp3" else "wav"
    names: list[str] = []
    for c in list(cast_chars)[:4]:
        if isinstance(c, dict):
            raw_n = str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "").strip()
            if raw_n:
                short_n = raw_n.split()[-1] if " " in raw_n else raw_n
                if short_n not in names:
                    names.append(short_n)
    cast_label = "_".join(names) if names else "오디오드라마"
    cast_part = _sanitize_filename_part(cast_label, fallback="오디오드라마", max_len=36)
    stem_part = _extract_clean_source_stem(
        source_filename,
        (cast_part,),
        fallback="대화극",
        max_len=80,
    )
    return f"{stem_part}_{cast_part}.{ext}"


def build_default_script_filename(
    char_data: dict[str, Any] | None,
    source_filename: str = "",
    *,
    is_adapted: bool = False,
    is_verified: bool = False,
    multi_cast: Sequence[dict[str, Any]] | None = None,
    ext: str = "txt",
) -> str:
    """Build a friendly default script filename: `<Character>_<SourceStem>_<각색대본|검증대본|대본>.txt`."""
    clean_ext = "md" if str(ext or "txt").strip().lower().lstrip(".") == "md" else "txt"
    if multi_cast:
        names: list[str] = []
        for c in list(multi_cast)[:4]:
            if isinstance(c, dict):
                raw_n = str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "").strip()
                if raw_n:
                    short_n = raw_n.split()[-1] if " " in raw_n else raw_n
                    if short_n not in names:
                        names.append(short_n)
        who_part = _sanitize_filename_part("_".join(names) if names else "오디오드라마", fallback="오디오드라마", max_len=36)
    else:
        char_label = ""
        if isinstance(char_data, dict):
            char_label = str(
                char_data.get("name_kr")
                or char_data.get("name_jp")
                or char_data.get("id")
                or ""
            ).strip()
        who_part = _sanitize_filename_part(char_label, fallback="캐릭터", max_len=36)

    stem_part = _extract_clean_source_stem(
        source_filename,
        (who_part,),
        fallback="",
        max_len=80,
    )
    suffix = "검증대본" if is_verified else ("각색대본" if is_adapted else "대본")
    if stem_part:
        if stem_part.endswith(suffix):
            return f"{who_part}_{stem_part}.{clean_ext}"
        return f"{who_part}_{stem_part}_{suffix}.{clean_ext}"
    return f"{who_part}_{suffix}.{clean_ext}"


def save_script_text_file(path: str | Path, text: str) -> Path:
    """Atomically write an adapted/edited voice-reading script to UTF-8 text file `path`."""
    clean_text = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not clean_text:
        raise ValueError("저장할 대본 텍스트가 비어 있습니다.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp_path.write_text(clean_text + "\n", encoding="utf-8")
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def format_duration_korean(seconds: float) -> str:
    """Format duration in seconds into a concise beginner-friendly Korean string."""
    sec = max(0, int(round(float(seconds or 0.0))))
    if sec < 60:
        return f"{sec}초"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}분 {rem}초" if rem else f"{mins}분"
    hrs, mins = divmod(mins, 60)
    parts = [f"{hrs}시간"]
    if mins:
        parts.append(f"{mins}분")
    if rem:
        parts.append(f"{rem}초")
    return " ".join(parts)


def format_filesize(size_bytes: int) -> str:
    n = max(0, int(size_bytes or 0))
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024.0:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.1f} MB"


# ---------------------------------------------------------------------------
# 1. Multi-Format Document Text Extractor
# ---------------------------------------------------------------------------

_MD_FENCED_CODE_RE = re.compile(
    r"(?ms)^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*$"
)
_MD_HTML_COMMENT_RE = re.compile(r"(?s)<!--.*?-->")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_MD_REF_DEF_RE = re.compile(r"(?m)^[ \t]*\[[^\]]+\]:[ \t]*\S+.*$")
_MD_HR_RE = re.compile(r"(?m)^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_MD_TABLE_SEP_RE = re.compile(r"(?m)^[ \t]*\|?[ \t:|-]+\|[ \t:|-]*$")
_MD_HEADING_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_MD_HEADING_TRAIL_RE = re.compile(r"(?m)[ \t]+#+[ \t]*$")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^[ \t]*>[ \t]?")
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*+][ \t]+")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^\n*]+?)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"__([^\n_]+?)__")
_MD_STRIKE_RE = re.compile(r"~~([^\n~]+?)~~")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^\s*\n][^*\n]*?[^\s*\n]|[^\s*\n])\*(?!\*)")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^\s_\n][^_\n]*?[^\s_\n]|[^\s_\n])_(?!\w)")

_SUB_TIMESTAMP_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}.*$"
)
_SUB_INDEX_RE = re.compile(r"^\s*\d+\s*$")
_SUB_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_SUB_ASS_TAG_RE = re.compile(r"\{\\[^}]+\}")

_XML_FORBIDDEN_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _build_common_kr_syllables() -> frozenset[str]:
    """Build the 2,350 KS X 1001 common modern Korean syllables (EUC-KR Hangul set)."""
    chars: list[str] = []
    for lead in range(0xB0, 0xC9):
        for trail in range(0xA1, 0xFF):
            try:
                ch = bytes((lead, trail)).decode("euc-kr")
                if "\uac00" <= ch <= "\ud7a3":
                    chars.append(ch)
            except UnicodeDecodeError:
                pass
    return frozenset(chars)


_COMMON_KR_SYLLABLES: frozenset[str] = _build_common_kr_syllables()
_JP_PUNCT_AND_PROLONG = frozenset("。、「」『』・ー！？")


def _score_legacy_decoded_text(text: str, enc: str) -> float:
    """Heuristic naturalness score to disambiguate CP949/EUC-KR vs Shift_JIS."""
    score = 0.0
    sample = text[:8192]
    for ch in sample:
        code = ord(ch)
        if ch == "\ufffd" or (code < 32 and ch not in "\n\r\t"):
            score -= 10.0
        elif 0x20 <= code <= 0x7E or ch in "\n\r\t":
            score += 0.25
        elif 0xAC00 <= code <= 0xD7A3:
            if ch in _COMMON_KR_SYLLABLES:
                score += 3.0
            else:
                # Non-KS-X-1001 extended UHC Hangul rarely occurs in natural Korean prose
                # and is the primary signature of Shift_JIS bytes misdecoded as CP949.
                score -= 4.0
        elif 0x3041 <= code <= 0x3096 or 0x30A1 <= code <= 0x30FA or ch in _JP_PUNCT_AND_PROLONG:
            score += 4.0 if enc == "shift_jis" else 2.5
        elif 0x4E00 <= code <= 0x9FFF:
            score += 1.5 if enc == "shift_jis" else 0.5
        elif 0xFF61 <= code <= 0xFF9F:
            # Halfwidth katakana frequently appears when CP949 bytes are misdecoded as Shift_JIS
            score -= 2.5
        elif 0x3131 <= code <= 0x318E:
            score += 0.5
        else:
            score -= 0.5

    if enc == "cp949":
        score += 0.15
    return score


def _decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode bytes with automatic BOM + UTF-8 -> scored CP949/EUC-KR/Shift_JIS -> Latin-1."""
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError:
            pass
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    candidates: list[tuple[float, str, str]] = []
    for enc in ("cp949", "euc-kr", "shift_jis"):
        try:
            decoded = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        candidates.append((_score_legacy_decoded_text(decoded, enc), enc, decoded))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_enc, best_text = candidates[0]
        return best_text, best_enc

    return raw.decode("latin-1", errors="replace"), "latin-1"


def _normalize_document_whitespace(text: str) -> str:
    """Normalize line breaks and trailing spaces while preserving paragraph boundaries."""
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00a0", " ").replace("\ufeff", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    out_lines: list[str] = []
    blank_run = 0
    for ln in lines:
        if not ln:
            blank_run += 1
            if blank_run == 1 and out_lines:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(ln)
    while out_lines and not out_lines[-1]:
        out_lines.pop()
    return "\n".join(out_lines).strip()


def _clean_markdown_text(raw_text: str) -> str:
    """Gently strip Markdown syntax noise while preserving readable prose and paragraphs."""
    s = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    s = _MD_FENCED_CODE_RE.sub("\n", s)
    s = _MD_HTML_COMMENT_RE.sub("", s)
    s = _MD_IMAGE_RE.sub(lambda m: m.group(1).strip(), s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _MD_REF_LINK_RE.sub(r"\1", s)
    s = _MD_REF_DEF_RE.sub("", s)
    s = _MD_HR_RE.sub("\n", s)
    s = _MD_TABLE_SEP_RE.sub("", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_HEADING_TRAIL_RE.sub("", s)
    s = _MD_BLOCKQUOTE_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_INLINE_CODE_RE.sub(r"\1", s)
    s = _MD_BOLD_STAR_RE.sub(r"\1", s)
    s = _MD_BOLD_UNDER_RE.sub(r"\1", s)
    s = _MD_STRIKE_RE.sub(r"\1", s)
    s = _MD_ITALIC_STAR_RE.sub(r"\1", s)
    s = _MD_ITALIC_UNDER_RE.sub(r"\1", s)
    # Strip leftover table pipes gently
    cleaned_lines: list[str] = []
    for ln in s.split("\n"):
        if "|" in ln and ln.count("|") >= 2:
            cells = [c.strip() for c in ln.strip().strip("|").split("|") if c.strip()]
            ln = ", ".join(cells)
        cleaned_lines.append(ln)
    return _normalize_document_whitespace("\n".join(cleaned_lines))


def _clean_subtitle_text(raw_text: str, *, is_vtt: bool = False) -> str:
    """Extract clean spoken lines from SRT or WebVTT subtitle files."""
    s = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n+", s)
    spoken_lines: list[str] = []

    for b_idx, block in enumerate(blocks):
        raw_lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not raw_lines:
            continue
        first = raw_lines[0]
        if is_vtt:
            upper_first = first.upper()
            if b_idx == 0 and upper_first.startswith("WEBVTT"):
                # Drop WEBVTT header and any metadata lines in first block
                continue
            if upper_first.startswith(("NOTE", "STYLE", "REGION")):
                continue
            if first.startswith(("Kind:", "Language:")):
                continue

        cue_text_lines: list[str] = []
        has_ts = any(_SUB_TIMESTAMP_RE.match(ln) for ln in raw_lines)
        for i, ln in enumerate(raw_lines):
            if _SUB_TIMESTAMP_RE.match(ln):
                continue
            # Drop numeric cue index (e.g. "1", "2") or VTT cue identifier immediately before timestamp
            if has_ts and i == 0 and (
                _SUB_INDEX_RE.match(ln)
                or (len(raw_lines) > 1 and _SUB_TIMESTAMP_RE.match(raw_lines[1]))
            ):
                continue
            cleaned = _SUB_ASS_TAG_RE.sub("", ln)
            cleaned = _SUB_HTML_TAG_RE.sub("", cleaned)
            cleaned = html.unescape(cleaned).strip()
            if cleaned:
                cue_text_lines.append(cleaned)

        if cue_text_lines:
            spoken_lines.append(" ".join(cue_text_lines))

    return _normalize_document_whitespace("\n".join(spoken_lines))


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _extract_docx_text(path: Path) -> str:
    """Safely extract paragraph text from a `.docx` archive using Python stdlib only."""
    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("손상되었거나 올바른 Word(.docx) 형식이 아닌 파일입니다.") from exc

    with zf:
        try:
            doc_info = zf.getinfo("word/document.xml")
        except KeyError as exc:
            raise ValueError("Word(.docx) 파일 내부에 본문(word/document.xml)이 없습니다.") from exc

        _max_docx = int(_vrs_attr("MAX_DOCX_XML_BYTES", MAX_DOCX_XML_BYTES))
        if doc_info.file_size > _max_docx:
            raise ValueError(
                f"DOCX 문서 XML 크기가 허용 한도({_max_docx // (1024 * 1024)}MB)를 초과했습니다."
            )

        with zf.open(doc_info, "r") as stream:
            xml_bytes = stream.read(_max_docx + 1)

    if len(xml_bytes) > _max_docx:
        raise ValueError(
            f"DOCX 문서 XML 크기가 허용 한도({_max_docx // (1024 * 1024)}MB)를 초과했습니다."
        )
    if _XML_FORBIDDEN_DECL_RE.search(xml_bytes[:8192]):
        raise ValueError("보안상 허용되지 않는 XML 선언이 포함된 DOCX 파일입니다.")

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError("DOCX 본문 XML을 해석하지 못했습니다.") from exc

    paragraphs: list[str] = []

    def _collect_paragraph_text(p_elem: ET.Element) -> str:
        parts: list[str] = []

        def _walk(node: ET.Element) -> None:
            lname = _local_xml_tag(node.tag)
            if lname in ("del", "delText", "instrText", "fldSimple", "pPr", "rPr"):
                return
            if node is not p_elem and lname == "p":
                return
            if lname == "t":
                if node.text:
                    parts.append(node.text)
                return
            if lname == "tab":
                parts.append(" ")
                return
            if lname in ("br", "cr"):
                parts.append("\n")
                return
            for child in node:
                _walk(child)

        _walk(p_elem)
        return "".join(parts)

    for elem in root.iter():
        if _local_xml_tag(elem.tag) == "p":
            txt = _collect_paragraph_text(elem).strip()
            if txt:
                paragraphs.append(txt)

    return _normalize_document_whitespace("\n\n".join(paragraphs))


class _HTMLTextExtractor(HTMLParser):
    """Stdlib HTML parser that skips script/style/head and extracts clean paragraphs."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "section",
            "article",
            "blockquote",
            "pre",
            "tr",
            "header",
            "footer",
            "main",
            "aside",
            "dt",
            "dd",
            "figcaption",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_stack.append(t)
            return
        if self._skip_stack:
            return
        if t == "br":
            self._parts.append("\n")
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n\n")
        elif t in ("td", "th"):
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            if t == self._skip_stack[-1]:
                self._skip_stack.pop()
            elif t in self._skip_stack:
                idx = len(self._skip_stack) - 1 - self._skip_stack[::-1].index(t)
                del self._skip_stack[idx:]
            return
        if t in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack or not data:
            return
        self._parts.append(data)

    def get_text(self) -> str:
        return _normalize_document_whitespace("".join(self._parts))


def _extract_html_text(raw_html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(str(raw_html or ""))
    parser.close()
    return parser.get_text()


def _extract_pdf_text(path: Path) -> str:
    """Extract PDF text using optional `pypdf`, `PyPDF2`, or `fitz` (PyMuPDF)."""
    pdf_reader_cls: Any = None
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name, fromlist=["PdfReader"])
            pdf_reader_cls = getattr(mod, "PdfReader", None)
            if pdf_reader_cls is not None:
                break
        except Exception:
            continue

    if pdf_reader_cls is not None:
        try:
            reader = pdf_reader_cls(str(path))
            pages: list[str] = []
            for page in getattr(reader, "pages", []):
                txt = str(page.extract_text() or "").strip()
                if txt:
                    pages.append(txt)
            return _normalize_document_whitespace("\n\n".join(pages))
        except Exception as exc:
            raise ValueError(f"PDF 파일을 읽는 중 오류가 발생했습니다: {_redact_text(exc)}") from exc

    try:
        import fitz  # type: ignore[import-not-found]
    except Exception:
        fitz = None

    if fitz is not None:
        try:
            pages = []
            with fitz.open(str(path)) as doc:
                for page in doc:
                    txt = str(page.get_text("text") or "").strip()
                    if txt:
                        pages.append(txt)
            return _normalize_document_whitespace("\n\n".join(pages))
        except Exception as exc:
            raise ValueError(f"PDF 파일을 읽는 중 오류가 발생했습니다: {_redact_text(exc)}") from exc

    raise ValueError(
        "PDF 파일을 읽으려면 pypdf 패키지가 필요합니다. 텍스트(.txt) 또는 Word(.docx) 파일로 저장해 불러와 주세요."
    )


def extract_text_from_file(path: str | Path) -> tuple[str, dict[str, Any]]:
    """
    Extract clean readable text and metadata from a supported document file.

    Returns `(clean_text, metadata)` where `metadata` includes:
      `format`, `encoding`, `char_count`, `filename`, `size_bytes`.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {p.name}")

    _max_doc = int(_vrs_attr("MAX_DOCUMENT_BYTES", MAX_DOCUMENT_BYTES))
    file_size = p.stat().st_size
    if file_size > _max_doc:
        raise ValueError(
            f"파일 크기가 너무 큽니다 ({format_filesize(file_size)}). "
            f"최대 {_max_doc // (1024 * 1024)}MB까지 지원합니다."
        )

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"지원하지 않는 파일 형식입니다 ({ext or '확장자 없음'}). "
            f"지원 형식: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    fmt = ext.lstrip(".")
    encoding = "utf-8"

    if ext in (".txt", ".log"):
        raw_bytes = p.read_bytes()
        decoded, encoding = _decode_text_bytes(raw_bytes)
        clean_text = _normalize_document_whitespace(decoded)
    elif ext == ".md":
        raw_bytes = p.read_bytes()
        decoded, encoding = _decode_text_bytes(raw_bytes)
        clean_text = _clean_markdown_text(decoded)
    elif ext in (".srt", ".vtt"):
        raw_bytes = p.read_bytes()
        decoded, encoding = _decode_text_bytes(raw_bytes)
        clean_text = _clean_subtitle_text(decoded, is_vtt=(ext == ".vtt"))
    elif ext == ".docx":
        encoding = "xml-utf-8"
        clean_text = _extract_docx_text(p)
    elif ext in (".html", ".htm"):
        fmt = "html"
        raw_bytes = p.read_bytes()
        decoded, encoding = _decode_text_bytes(raw_bytes)
        clean_text = _extract_html_text(decoded)
    elif ext == ".pdf":
        encoding = "pdf"
        clean_text = _extract_pdf_text(p)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"지원하지 않는 파일 형식입니다: {ext}")

    if not clean_text.strip():
        raise ValueError("파일에서 읽을 수 있는 텍스트를 찾지 못했습니다.")

    metadata: dict[str, Any] = {
        "format": fmt,
        "encoding": encoding,
        "char_count": len(clean_text),
        "filename": p.name,
        "size_bytes": file_size,
    }
    return clean_text, metadata


# ---------------------------------------------------------------------------
# 2. Studio-Quality Reading Chunker
# ---------------------------------------------------------------------------

_OPEN_TO_CLOSE_QUOTE: dict[str, str] = {
    "「": "」",
    "『": "』",
    "（": "）",
    "(": ")",
    "【": "】",
    "《": "》",
    "“": "”",
    "‘": "’",
}
_CLOSE_QUOTES = frozenset(_OPEN_TO_CLOSE_QUOTE.values())
_SENTENCE_END_CHARS = frozenset("。！？!?…")
_TRAILING_CLOSERS = frozenset("」』）)】》”’\"'")
_CLAUSE_BREAK_CHARS = frozenset("、,；;：:—─·")
_NO_START_CHARS = frozenset("ぁぃぅぇぉっゃゅょァィゥェォッャュョー、。！？!?….,;」』）)】》”’\"'")
_ABBREV_END_RE = re.compile(
    r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|No|Fig|Vol)\.$",
    re.IGNORECASE,
)


def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF
        or 0x4E00 <= code <= 0x9FFF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def _join_segments(left: str, right: str) -> str:
    l_s = left.rstrip()
    r_s = right.lstrip()
    if not l_s:
        return r_s
    if not r_s:
        return l_s
    if _is_cjk_char(l_s[-1]) and _is_cjk_char(r_s[0]):
        return l_s + r_s
    if l_s[-1] in "。！？…、」』）)】》":
        if _is_cjk_char(r_s[0]) or r_s[0] in "「『（(【《":
            return l_s + r_s
    return f"{l_s} {r_s}"


def _split_sentences_quote_aware(paragraph: str) -> list[str]:
    """Split a paragraph into sentences without breaking inside quotes, acting tags, or numeric decimals."""
    text = paragraph.strip()
    if not text:
        return []

    n = len(text)
    sentences: list[str] = []
    quote_stack: list[str] = []
    in_ascii_double_quote = False
    start = 0
    i = 0

    while i < n:
        ch = text[i]

        # Keep inline acting tags `[웃으며]`, `[살짝 당황하며, 목소리를 낮춰]`, `[softly chuckling...]` atomic
        if ch == "[":
            close_pos = text.find("]", i + 1, min(n, i + 162))
            if close_pos != -1 and "\n" not in text[i:close_pos] and "[" not in text[i + 1 : close_pos]:
                i = close_pos + 1
                continue

        # Keep paired Drama 3 word tags (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`, etc.) atomic
        if ch == "<":
            m_pair = _DRAMA3_PAIRED_WORD_TAG_RE.match(text, i)
            if m_pair is not None and "\n" not in m_pair.group(0):
                i = m_pair.end()
                continue
            m_single = _DRAMA3_WORD_TAG_RE.match(text, i) or _DRAMA3_SPEAKER_MARKER_RE.match(text, i)
            if m_single is not None:
                i = m_single.end()
                continue

        # Track paired brackets / CJK & curly quotes
        if ch in _OPEN_TO_CLOSE_QUOTE:
            quote_stack.append(_OPEN_TO_CLOSE_QUOTE[ch])
            i += 1
            continue
        if quote_stack and ch == quote_stack[-1]:
            quote_stack.pop()
            i += 1
            continue
        if ch == '"':
            in_ascii_double_quote = not in_ascii_double_quote
            i += 1
            continue

        in_quote = bool(quote_stack) or in_ascii_double_quote

        # Single newline outside quotes acts as a sentence/line boundary
        if ch == "\n" and not in_quote:
            seg = text[start:i].strip()
            if seg:
                sentences.append(seg)
            i += 1
            while i < n and text[i] in " \t\n":
                i += 1
            start = i
            continue

        if in_quote:
            i += 1
            continue

        is_boundary = False
        end_idx = i + 1

        if ch in _SENTENCE_END_CHARS:
            is_boundary = True
            while end_idx < n and text[end_idx] in _SENTENCE_END_CHARS:
                end_idx += 1
        elif ch == ".":
            # Ellipsis `...`
            if i + 2 < n and text[i : i + 3] == "...":
                is_boundary = True
                while end_idx < n and text[end_idx] == ".":
                    end_idx += 1
            else:
                prev_ch = text[i - 1] if i > 0 else ""
                next_ch = text[i + 1] if i + 1 < n else ""
                is_decimal = prev_ch.isdigit() and next_ch.isdigit()
                prefix_slice = text[start : i + 1]
                is_abbrev = bool(_ABBREV_END_RE.search(prefix_slice))
                followed_by_break = (
                    end_idx >= n
                    or next_ch.isspace()
                    or next_ch in _TRAILING_CLOSERS
                    or _is_cjk_char(next_ch)
                )
                if not is_decimal and not is_abbrev and followed_by_break:
                    is_boundary = True

        if is_boundary:
            # Consume immediately attached closing punctuation (e.g. `。」`, `."`)
            while end_idx < n and text[end_idx] in _TRAILING_CLOSERS:
                end_idx += 1
            seg = text[start:end_idx].strip()
            if seg:
                sentences.append(seg)
            i = end_idx
            while i < n and text[i] in " \t":
                i += 1
            start = i
            continue

        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)

    return sentences


def _merge_sorted_spans(raw_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not raw_spans:
        return []
    ordered = sorted(raw_spans, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _tag_spans_compact(text: str) -> list[tuple[int, int]]:
    if "[" not in text:
        return []
    return [(s, e) for s, e, _ in find_inline_acting_tag_spans(text)]


def _non_spoken_spans(text: str) -> list[tuple[int, int]]:
    """Spans that contribute 0 to spoken length: `[...]` directives, `<whisper>`/`</whisper>` wrappers, speaker markers."""
    raw: list[tuple[int, int]] = []
    if "[" in text:
        raw.extend((s, e) for s, e, _ in find_inline_acting_tag_spans(text))
    if "<" in text:
        raw.extend((m.start(), m.end()) for m in _DRAMA3_WORD_TAG_RE.finditer(text))
        raw.extend((m.start(), m.end()) for m in _DRAMA3_SPEAKER_MARKER_RE.finditer(text))
    return _merge_sorted_spans(raw)


def _atomic_chunk_spans(text: str) -> list[tuple[int, int]]:
    """Spans that the chunker must NEVER split inside: `[...]` tags and paired `<whisper>...</whisper>` tags."""
    raw: list[tuple[int, int]] = []
    if "[" in text:
        raw.extend((s, e) for s, e, _ in find_inline_acting_tag_spans(text))
    if "<" in text:
        raw.extend((m.start(), m.end()) for m in _DRAMA3_PAIRED_WORD_TAG_RE.finditer(text))
        raw.extend((m.start(), m.end()) for m in _DRAMA3_WORD_TAG_RE.finditer(text))
        raw.extend((m.start(), m.end()) for m in _DRAMA3_SPEAKER_MARKER_RE.finditer(text))
    return _merge_sorted_spans(raw)


def _idx_inside_tag(idx: int, spans: list[tuple[int, int]]) -> bool:
    for s, e in spans:
        if s < idx < e:
            return True
        if s >= idx:
            break
    return False


def _containing_span(idx: int, spans: list[tuple[int, int]]) -> tuple[int, int] | None:
    for s, e in spans:
        if s < idx < e:
            return (s, e)
        if s >= idx:
            break
    return None


def _raw_index_for_spoken_limit(text: str, spoken_limit: int, spans: list[tuple[int, int]]) -> int:
    """Map a spoken-character budget to the corresponding raw index in `text`, skipping non-spoken tag spans."""
    if not spans:
        return min(len(text), max(1, spoken_limit))
    n = len(text)
    span_idx = 0
    n_spans = len(spans)
    spoken = 0
    prev_was_space = True
    i = 0
    while i < n:
        while span_idx < n_spans and spans[span_idx][1] <= i:
            span_idx += 1
        if span_idx < n_spans and spans[span_idx][0] <= i < spans[span_idx][1]:
            i = spans[span_idx][1]
            span_idx += 1
            continue
        ch = text[i]
        if ch.isspace():
            if not prev_was_space:
                spoken += 1
                prev_was_space = True
        else:
            spoken += 1
            prev_was_space = False
        i += 1
        if spoken >= spoken_limit:
            return i
    return n


def _pull_back_trailing_tags(text: str, cut: int, spans: list[tuple[int, int]]) -> int:
    """Keep trailing `[tag]` right before a split attached to the start of the NEXT chunk."""
    if not spans or cut <= 0:
        return cut
    pos = cut
    while pos > 0:
        trimmed = pos
        while trimmed > 0 and text[trimmed - 1].isspace():
            trimmed -= 1
        pulled = False
        for s, e in spans:
            if e == trimmed and s > 0:
                if _spoken_length(text[:s]) > 0:
                    pos = s
                    pulled = True
                break
        if not pulled:
            break
    return pos


def _snap_cut_outside_atomic(text: str, cut: int, atomic_spans: list[tuple[int, int]]) -> int:
    """If `cut` falls inside an atomic span (e.g. `<whisper>...</whisper>`), snap safely outside it."""
    if not atomic_spans:
        return cut
    hit = _containing_span(cut, atomic_spans)
    if hit is None:
        return cut
    s, e = hit
    if s > 0 and _spoken_length(text[:s]) > 0:
        return s
    return e


def _find_best_split_index(text: str, max_chars: int, min_chars: int) -> int:
    """
    Find the cleanest split offset <= `max_chars` spoken chars without ever splitting inside
    `[...]` stage directions or paired Drama 3 word tags (`<whisper>...</whisper>`, etc.).
    """
    bracket_spans = _tag_spans_compact(text)
    non_spoken = _non_spoken_spans(text)
    atomic_spans = _atomic_chunk_spans(text)
    if _spoken_length(text) <= max_chars:
        return len(text)

    raw_cap = _raw_index_for_spoken_limit(text, max_chars, non_spoken)
    if raw_cap >= len(text):
        return len(text)

    # Never let raw_cap land inside `[...]` or paired `<whisper>...</whisper>`
    if atomic_spans:
        hit = _containing_span(raw_cap, atomic_spans)
        if hit is not None:
            as_, ae = hit
            if as_ > 0 and _spoken_length(text[:as_]) > 0:
                raw_cap = as_
            else:
                # Single indivisible paired tag starts at offset 0 and exceeds max_chars -> keep intact
                return ae

    window = text[:raw_cap]
    min_spoken = max(min(min_chars, max_chars // 2), max_chars // 3)
    min_pos = _raw_index_for_spoken_limit(text, min_spoken, non_spoken) if non_spoken else min_spoken
    min_pos = min(min_pos, max(0, len(window) - 1))

    def _safe_finalize(cut_pos: int) -> int:
        cand = _pull_back_trailing_tags(text, cut_pos, bracket_spans)
        if atomic_spans and _idx_inside_tag(cand, atomic_spans):
            cand = _snap_cut_outside_atomic(text, cand, atomic_spans)
        return cand

    # 1. Sentence punctuation inside a very long quote or run-on
    for idx in range(len(window) - 1, min_pos - 1, -1):
        if atomic_spans and (_idx_inside_tag(idx, atomic_spans) or _idx_inside_tag(idx + 1, atomic_spans)):
            continue
        ch = window[idx]
        if ch in _SENTENCE_END_CHARS:
            cut = idx + 1
            while cut < len(text) and text[cut] in _TRAILING_CLOSERS and cut <= raw_cap:
                cut += 1
            if atomic_spans and _idx_inside_tag(cut, atomic_spans):
                continue
            return _safe_finalize(cut)
        if ch == "." and (idx + 1 >= len(text) or text[idx + 1].isspace()):
            prev_ch = window[idx - 1] if idx > 0 else ""
            next_ch = text[idx + 1] if idx + 1 < len(text) else ""
            if not (prev_ch.isdigit() and next_ch.isdigit()):
                return _safe_finalize(idx + 1)

    # 2. Clause / comma / delimiter separators
    for idx in range(len(window) - 1, min_pos - 1, -1):
        if atomic_spans and (_idx_inside_tag(idx, atomic_spans) or _idx_inside_tag(idx + 1, atomic_spans)):
            continue
        if window[idx] in _CLAUSE_BREAK_CHARS:
            return _safe_finalize(idx + 1)

    # 3. Whitespace boundary (never split mid-word for Korean/English)
    for idx in range(len(window) - 1, min_pos - 1, -1):
        if atomic_spans and _idx_inside_tag(idx, atomic_spans):
            continue
        if window[idx].isspace():
            cand = _safe_finalize(idx)
            if _spoken_length(text[:cand]) > 0:
                return cand

    # Also check earlier spaces if the word right at max_chars was very long
    for idx in range(min_pos - 1, 0, -1):
        if atomic_spans and _idx_inside_tag(idx, atomic_spans):
            continue
        if window[idx].isspace():
            cand = _safe_finalize(idx)
            if _spoken_length(text[:cand]) > 0:
                return cand

    # 4. Pure CJK / no-space text fallback: avoid starting next chunk with small kana / closing punct
    for cut in range(raw_cap, max(1, min_pos - 1), -1):
        if atomic_spans and _idx_inside_tag(cut, atomic_spans):
            continue
        if cut < len(text) and text[cut] not in _NO_START_CHARS:
            cand = _safe_finalize(cut)
            if _spoken_length(text[:cand]) > 0:
                return cand

    return _safe_finalize(raw_cap) or raw_cap


def _split_long_sentence(sentence: str, max_chars: int, min_chars: int) -> list[str]:
    """Break a single sentence exceeding `max_chars` spoken chars at natural clause/space boundaries."""
    rem = sentence.strip()
    if not rem:
        return []
    if _spoken_length(rem) <= max_chars:
        return [rem]

    pieces: list[str] = []
    while _spoken_length(rem) > max_chars:
        cut = _find_best_split_index(rem, max_chars=max_chars, min_chars=min_chars)
        if cut >= len(rem):
            # Indivisible atomic span (e.g. a single paired <whisper>...</whisper>) covers the remainder
            break
        if cut <= 0:
            non_spoken = _non_spoken_spans(rem)
            atomic = _atomic_chunk_spans(rem)
            cut = _snap_cut_outside_atomic(rem, _raw_index_for_spoken_limit(rem, max_chars, non_spoken), atomic)
            if cut <= 0 or cut >= len(rem):
                break
        head = rem[:cut].strip()
        tail = rem[cut:].strip()
        if not head or len(tail) >= len(rem):
            non_spoken = _non_spoken_spans(rem)
            atomic = _atomic_chunk_spans(rem)
            fallback_cut = _snap_cut_outside_atomic(
                rem, _raw_index_for_spoken_limit(rem, max_chars, non_spoken), atomic
            )
            if fallback_cut <= 0 or fallback_cut >= len(rem):
                break
            head = rem[:fallback_cut].strip()
            tail = rem[fallback_cut:].strip()
        if head:
            pieces.append(head)
        rem = tail

    if rem:
        pieces.append(rem)
    return pieces


_MICRO_NONVERBAL_TAGS: frozenset[str] = frozenset({"[pause]", "[breath]"})


def _split_sentence_at_inline_acting_tag_transitions(sentence: str) -> list[str]:
    """
    For chunk-level engines (S2-Pro / Fish Audio), split a sentence right before mid-sentence
    inline `[...]` acting-tag transitions (e.g. `[단호하게] 아니에요! [평소 톤으로] 왜냐하면...`)
    so each acting cue applies ONLY to its intended segment without bleeding over the whole chunk.
    Consecutive leading tags (`[잔소리하듯] [자신만만하게] ...`) and trailing tags stay attached.
    """
    if "[" not in sentence:
        return [sentence]
    bracket_spans = find_inline_acting_tag_spans(sentence)
    if not bracket_spans:
        return [sentence]
    paired_angle_spans = (
        [(m.start(), m.end()) for m in _DRAMA3_PAIRED_WORD_TAG_RE.finditer(sentence)]
        if "<" in sentence
        else []
    )

    parts: list[str] = []
    cut = 0
    for s, _e, tok in bracket_spans:
        if tok.strip().lower() in _MICRO_NONVERBAL_TAGS:
            continue
        if paired_angle_spans and _idx_inside_tag(s, paired_angle_spans):
            continue
        if s <= cut:
            continue
        before = sentence[cut:s]
        after = sentence[s:]
        if _spoken_length(before) > 0 and _spoken_length(after) > 0:
            head = before.strip()
            if head:
                parts.append(head)
            cut = s
    tail = sentence[cut:].strip()
    if tail:
        parts.append(tail)
    return parts if parts else [sentence]


def _chunk_acting_tag_signature(chunk: str) -> tuple[bool, str, bool]:
    """
    Inspect acting tags in `chunk` and return `(has_leading_tag, primary_cue, has_transient_strong_tag)`.
    """
    if "[" not in chunk:
        return False, "", False
    spans = find_inline_acting_tag_spans(chunk)
    if not spans:
        return False, "", False

    mod = _get_persona_adapter_module()
    canon_fn = getattr(mod, "canonicalize_acting_tag", None) if mod is not None else None
    strong_fn = getattr(mod, "is_transient_strong_acting_tag", None) if mod is not None else None

    first_s = spans[0][0]
    has_leading = _spoken_length(chunk[:first_s]) == 0
    primary_cue = ""
    has_strong = False
    for _s, _e, tok in spans:
        if tok.strip().lower() in _MICRO_NONVERBAL_TAGS:
            continue
        if not primary_cue:
            c = str(canon_fn(tok) or "") if callable(canon_fn) else ""
            primary_cue = c or tok[1:-1].strip().lower()
        if callable(strong_fn):
            if strong_fn(tok):
                has_strong = True
        else:
            inner = tok[1:-1].strip()
            if any(k in inner for k in ("단호", "엄격", "놀라", "당황", "잔소리", "신나", "속삭")):
                has_strong = True
    return has_leading, primary_cue, has_strong


def _can_merge_chunks_respecting_acting_tags(prev: str, nxt: str) -> bool:
    """
    Guard S2-Pro / Fish fragment merging so a transient strong acting cue (`[단호하게]`, etc.)
    or an explicit tone-switching tag (`[평소 톤으로]`, `[차분하게]`, etc.) NEVER gets collapsed
    into a neighboring chunk with a different tone.
    """
    prev_lead, prev_cue, prev_strong = _chunk_acting_tag_signature(prev)
    nxt_lead, nxt_cue, _nxt_strong = _chunk_acting_tag_signature(nxt)

    # Never merge a chunk that explicitly opens with a new acting/tone directive unless same cue
    if nxt_lead and nxt_cue:
        if not (prev_lead and prev_cue == nxt_cue):
            return False
    # Never let a transient strong tag on `prev` bleed into an untagged or differently-toned `nxt`
    if prev_strong:
        if not (nxt_lead and nxt_cue == prev_cue):
            return False
    return True


def split_text_for_voice_reading(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    pack_long_breath: bool | None = None,
) -> list[tuple[str, bool]]:
    """
    Split text into studio-quality reading chunks `(chunk_text, is_paragraph_end)`.

    - Splits on paragraph boundaries (`\\n\\n+` -> marks last chunk of each paragraph `True`).
    - Splits along JP/KR/EN sentence boundaries while preserving quotes (`「...」`, `"..."`),
      inline Korean/English acting tags (`[웃으며]`, `[살짝 당황하며]`), and paired Drama 3
      word tags (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`).
    - Inline acting tags `[...]` and Drama 3 word-tag wrappers do NOT inflate spoken char
      budgets, and leading acting tags stay attached without creating empty tag-only chunks.
    - Falls back to clause/comma/space boundaries only when a single sentence exceeds `max_chars`.
    - For Drama 3 long-breath mode (`pack_long_breath=True` or `max_chars >= DRAMA3_MAX_CHARS`),
      packs consecutive sentences within the same paragraph up to `max_chars` for continuous prosody.
    - For S2-Pro / Fish mode (`use_long_breath_pack=False`), isolates inline acting-tag transitions
      and prevents merging across strong/conflicting acting tags so transient cues (`[단호하게]`,
      etc.) never bleed across surrounding neutral speech.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []

    cap = max(24, int(max_chars))
    floor = max(1, min(cap // 2, int(min_chars)))
    use_long_breath_pack = (cap >= DRAMA3_MAX_CHARS) if pack_long_breath is None else bool(pack_long_breath)

    paragraphs = [p.strip() for p in re.split(r"\n[ \t]*\n+", raw) if p.strip()]
    result: list[tuple[str, bool]] = []
    carry_leading_tags: list[str] = []

    for para in paragraphs:
        # Collapse spaces inside lines while preserving single newlines for line-broken prose/subtitles
        norm_para = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in para.split("\n") if ln.strip())
        sentences = _split_sentences_quote_aware(norm_para)

        # Attach standalone tag-only lines (e.g. "[웃으며]\n선생님...") to the following sentence
        attached_sentences: list[str] = []
        pending_tags: list[str] = list(carry_leading_tags)
        carry_leading_tags.clear()
        for sent in sentences:
            s_clean = sent.strip()
            if not s_clean:
                continue
            if _spoken_length(s_clean) == 0:
                if find_inline_acting_tag_spans(s_clean):
                    pending_tags.append(s_clean)
                continue
            if pending_tags:
                s_clean = f"{' '.join(pending_tags)} {s_clean}"
                pending_tags.clear()
            attached_sentences.append(s_clean)

        if not attached_sentences:
            # Tag-only paragraph: carry leading tags to the next paragraph (never emit empty tag-only chunk)
            if pending_tags:
                carry_leading_tags.extend(pending_tags)
            continue

        units: list[str] = []
        for sent in attached_sentences:
            sub_sents = (
                [sent]
                if use_long_breath_pack
                else _split_sentence_at_inline_acting_tag_transitions(sent)
            )
            for sub_s in sub_sents:
                units.extend(_split_long_sentence(sub_s, max_chars=cap, min_chars=floor))

        # Drop any accidentally empty/tag-only fragments
        units = [u.strip() for u in units if u.strip() and _spoken_length(u) > 0]
        if not units:
            continue

        # Merge fragments: long-breath mode packs same-paragraph sentences up to `cap`;
        # standard mode merges only tiny fragments (< min_chars spoken) when acting tags are compatible
        merged: list[str] = []
        for unit in units:
            u = unit.strip()
            if not u or _spoken_length(u) == 0:
                continue
            if not merged:
                merged.append(u)
                continue
            prev = merged[-1]
            if use_long_breath_pack or (
                (_spoken_length(prev) < floor or _spoken_length(u) < floor)
                and _can_merge_chunks_respecting_acting_tags(prev, u)
            ):
                combined = _join_segments(prev, u)
                if _spoken_length(combined) <= cap:
                    merged[-1] = combined
                    continue
            merged.append(u)

        # Final backward pass in case the very last chunk is tiny and fits onto previous
        if (
            len(merged) >= 2
            and _spoken_length(merged[-1]) < floor
            and (use_long_breath_pack or _can_merge_chunks_respecting_acting_tags(merged[-2], merged[-1]))
        ):
            combined_tail = _join_segments(merged[-2], merged[-1])
            if _spoken_length(combined_tail) <= cap:
                merged[-2] = combined_tail
                merged.pop()

        for idx, chunk_text in enumerate(merged):
            result.append((chunk_text, idx == len(merged) - 1))

    return result


def estimate_reading_duration_sec(
    chunks: Sequence[tuple[str, bool]] | Sequence[str],
    *,
    speed: float = 1.0,
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
) -> float:
    """Estimate total spoken duration in seconds for chunked reading text (ignoring `[...]` acting tags)."""
    if not chunks:
        return 0.0
    spd = max(0.75, min(1.35, float(speed or 1.0)))
    s_pause = max(0.0, float(sentence_pause_sec or 0.0))
    p_pause = max(0.0, float(paragraph_pause_sec or 0.0))

    spoken_items: list[tuple[str, bool]] = []
    for item in chunks:
        if isinstance(item, tuple):
            txt, is_para = str(item[0] or ""), bool(item[1])
        else:
            txt, is_para = str(item or ""), False
        spoken_txt = strip_inline_acting_tags(txt)
        if spoken_txt:
            spoken_items.append((spoken_txt, is_para))

    if not spoken_items:
        return 0.0

    total = 0.0
    n_chunks = len(spoken_items)
    for idx, (spoken_txt, is_para) in enumerate(spoken_items):
        if callable(_estimate_s2pro_clause_audio_sec):
            try:
                total += float(_estimate_s2pro_clause_audio_sec(spoken_txt, speed=spd))
            except Exception:
                total += max(0.5, len(spoken_txt) * 0.14 / spd)
        else:
            # Clean fallback rate (~7.0 chars/sec JP/KR mixed at 1.0x)
            total += max(0.5, len(spoken_txt) * 0.14 / spd)

        if idx < n_chunks - 1:
            total += p_pause if is_para else s_pause

    return round(total, 2)


# ---------------------------------------------------------------------------
# 3. Audio Assembly, Loudness Normalization & Export
# ---------------------------------------------------------------------------

def _to_mono_f32(pcm: Any) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(-1).astype(np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def normalize_chunk_pcm(
    pcm_f32: np.ndarray,
    sr: int,
    *,
    target_rms: float = DEFAULT_TARGET_RMS,
    fade_ms: float = DEFAULT_FADE_MS,
    max_edge_silence_ms: float = DEFAULT_MAX_EDGE_SILENCE_MS,
) -> np.ndarray:
    """
    Studio-normalize a synthesized speech chunk:
      1. Convert to 1D float32 mono and sanitize NaN/Inf.
      2. Trim excessive leading/trailing dead silence (> `max_edge_silence_ms`).
      3. Apply bounded active-speech RMS gain (`0.35x .. 2.8x`) + transparent soft limiter.
      4. Apply raised-cosine fade-in/fade-out (`fade_ms`) to prevent click/pop artifacts.
    """
    arr = _to_mono_f32(pcm_f32)
    sample_rate = int(sr or 0)
    if arr.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32)

    # Trim excessive leading/trailing dead silence (> max_edge_silence_ms)
    silence_thresh = float(10.0 ** (-46.0 / 20.0))  # ~0.005
    max_edge_samples = max(1, int(round(sample_rate * max(10.0, float(max_edge_silence_ms)) / 1000.0)))
    keep_lead_samples = min(max_edge_samples, int(round(sample_rate * 0.05)))
    keep_tail_samples = min(max_edge_samples, int(round(sample_rate * 0.06)))

    active_idx = np.flatnonzero(np.abs(arr) >= silence_thresh)
    if active_idx.size > 0:
        first_active = int(active_idx[0])
        last_active = int(active_idx[-1])
        start = (first_active - keep_lead_samples) if first_active > max_edge_samples else 0
        tail_silence = (arr.size - 1) - last_active
        end = (last_active + 1 + keep_tail_samples) if tail_silence > max_edge_samples else arr.size
        start = max(0, start)
        end = min(arr.size, max(start + 1, end))
        work = arr[start:end].copy()
    else:
        work = arr.copy()

    # Active-speech RMS matching with bounded gain + soft limiting
    src_rms = measure_active_speech_rms(work)
    tgt_rms = float(target_rms)
    if (not math.isfinite(tgt_rms)) or tgt_rms <= 0.01:
        tgt_rms = DEFAULT_TARGET_RMS
    tgt_rms = max(0.05, min(0.35, tgt_rms))

    if src_rms > 1e-5:
        gain = max(0.35, min(2.8, tgt_rms / src_rms))
        work = soft_limit_pcm_f32(work * np.float32(gain), knee=0.82, ceiling=0.95)
    else:
        work = soft_limit_pcm_f32(work, knee=0.82, ceiling=0.95)

    # Raised-cosine fade-in and fade-out (eliminates click/pop boundaries)
    fade_samples = int(round(sample_rate * max(0.0, float(fade_ms)) / 1000.0))
    fade_samples = min(fade_samples, work.size // 2)
    if fade_samples > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_samples, dtype=np.float32)))
        work[:fade_samples] *= ramp
        work[-fade_samples:] *= ramp[::-1]

    return np.clip(work, -0.999, 0.999).astype(np.float32, copy=False)


def resample_if_needed(pcm_f32: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D float32 PCM cleanly when `src_sr != dst_sr`."""
    arr = _to_mono_f32(pcm_f32)
    s_sr = int(src_sr or 0)
    d_sr = int(dst_sr or 0)
    if arr.size == 0 or s_sr <= 0 or d_sr <= 0 or s_sr == d_sr:
        return arr

    if _scipy_resample_poly is not None:
        g = math.gcd(s_sr, d_sr)
        up = d_sr // g
        down = s_sr // g
        out = _scipy_resample_poly(arr, up, down).astype(np.float32, copy=False)
        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)

    new_len = max(1, int(round(arr.size * (float(d_sr) / float(s_sr)))))
    if arr.size == 1:
        return np.full(new_len, float(arr[0]), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=True, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=True, dtype=np.float64)
    out = np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def find_ffmpeg_executable() -> str | None:
    """Locate an FFmpeg binary on PATH or via optional `imageio_ffmpeg`."""
    which_ff = shutil.which("ffmpeg")
    if which_ff and Path(which_ff).is_file():
        return which_ff
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return str(bundled)
    except Exception:
        pass
    return None


def _float32_to_pcm16_bytes(pcm_f32: np.ndarray) -> bytes:
    arr = _to_mono_f32(pcm_f32)
    if arr.size == 0:
        return b""
    i16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    return i16.tobytes()


def _atomic_move_file(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with `src`, retrying brief Windows locks and falling back across volumes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_perm_err: PermissionError | None = None
    for attempt in range(6):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError as exc:
            last_perm_err = exc
            time.sleep(0.03 * (attempt + 1))
        except OSError:
            shutil.move(str(src), str(dst))
            return
    if last_perm_err is not None:
        shutil.move(str(src), str(dst))


def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.exists() or path.is_symlink():
            path.unlink()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 3b. Atomic Segment Checkpoint & Resume Store
# ---------------------------------------------------------------------------

_SAFE_JOB_ID_RE = re.compile(r"^[0-9a-f]{24}$")
_SAFE_SEGMENT_NAME_RE = re.compile(r"^seg_(\d{6})\.wav$")


def get_voice_reader_checkpoint_dir() -> Path:
    """Return the per-user directory for resumable Voice Reader Studio checkpoints."""
    if callable(_imported_get_cache_dir):
        try:
            base = Path(_imported_get_cache_dir()) / "voice_reader_checkpoints"
            base.mkdir(parents=True, exist_ok=True)
            return base
        except Exception:
            pass
    base = Path(tempfile.gettempdir()) / "voice_reader_checkpoints"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _normalize_chunks_input(chunks: Sequence[tuple[str, bool]] | Sequence[str]) -> list[tuple[str, bool]]:
    norm_chunks: list[tuple[str, bool]] = []
    for item in chunks:
        if isinstance(item, tuple):
            txt = str(item[0] or "").strip()
            is_para = bool(item[1]) if len(item) > 1 else False
        else:
            txt = str(item or "").strip()
            is_para = False
        if txt:
            norm_chunks.append((txt, is_para))
    return norm_chunks


def _normalize_output_format(output_format: str) -> str:
    fmt = str(output_format or "wav").strip().lower().lstrip(".")
    return "mp3" if fmt == "mp3" else "wav"


def _normalize_output_target(out_path: str | Path) -> str:
    p = Path(out_path)
    try:
        resolved = str(p.resolve())
    except Exception:
        resolved = os.path.abspath(str(p))
    return os.path.normcase(resolved)


def _normalize_json_value(val: Any) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return round(val, 4) if math.isfinite(val) else 0.0
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k).strip(): _normalize_json_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_normalize_json_value(v) for v in val]
    return str(val).strip()


def _normalize_job_metadata(job_metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(job_metadata, dict):
        return {}
    return _normalize_json_value(job_metadata)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def compute_reading_job_fingerprint(
    chunks: Sequence[tuple[str, bool]] | Sequence[str],
    out_path: str | Path,
    *,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
    output_format: str = "wav",
    job_metadata: dict[str, Any] | None = None,
    chunk_pauses_sec: Sequence[float] | None = None,
) -> str:
    """
    Compute a deterministic SHA-256 fingerprint covering script segments, voice/speaker
    & synthesis settings, audio format/pauses, and normalized output target path.
    Any change to script, voice, engine, or synthesis settings yields a distinct fingerprint.
    """
    norm_chunks = _normalize_chunks_input(chunks)
    sr_out = max(8000, int(target_sr or DEFAULT_SAMPLE_RATE))
    s_pause = round(max(0.0, min(5.0, float(sentence_pause_sec or 0.0))), 4)
    p_pause = round(max(0.0, min(5.0, float(paragraph_pause_sec or 0.0))), 4)
    norm_fmt = _normalize_output_format(output_format)

    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "chunks": [[txt, bool(is_para)] for txt, is_para in norm_chunks],
        "target_sr": sr_out,
        "sentence_pause_sec": s_pause,
        "paragraph_pause_sec": p_pause,
        "output_format": norm_fmt,
        "output_target": _normalize_output_target(out_path),
        "voice_settings": _normalize_job_metadata(job_metadata),
    }
    if chunk_pauses_sec is not None and len(chunk_pauses_sec) == len(norm_chunks):
        payload["chunk_pauses_sec"] = [
            round(max(0.0, min(5.0, float(p or 0.0))), 4) for p in chunk_pauses_sec
        ]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON manifest via temp file + fsync + replace (rejects symlinks)."""
    from src.utils.common import atomic_write_json as _shared_atomic_write_json

    _shared_atomic_write_json(target, payload, prefix=".ckpt_", suffix=".tmp", sort_keys=True)


def _atomic_write_segment_wav(target: Path, pcm16_bytes: bytes, sample_rate: int) -> tuple[int, int, str]:
    """
    Atomically write a normalized mono 16-bit PCM segment WAV to `target`.
    Returns `(frame_count, file_size_bytes, sha256_hex)`.
    """
    if target.is_symlink():
        raise ValueError(f"심볼릭 링크 구간 파일에 쓸 수 없습니다: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    sr = max(8000, int(sample_rate or DEFAULT_SAMPLE_RATE))
    even_len = len(pcm16_bytes) & ~1
    payload = pcm16_bytes[:even_len]
    frame_count = even_len // 2

    fd, raw_tmp = tempfile.mkstemp(prefix=".seg_", suffix=".tmp.wav", dir=str(target.parent))
    tmp_path = Path(raw_tmp)
    fd_closed = False
    try:
        with os.fdopen(fd, "wb") as raw_fh:
            fd_closed = True
            with wave.open(raw_fh, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                if payload:
                    wf.writeframes(payload)
            raw_fh.flush()
            try:
                os.fsync(raw_fh.fileno())
            except OSError:
                pass
        _atomic_move_file(tmp_path, target)
        size_bytes = target.stat().st_size
        digest = _sha256_file(target)
        return frame_count, size_bytes, digest
    except Exception:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        _safe_unlink(tmp_path)
        raise
    finally:
        _safe_unlink(tmp_path)


def _validate_segment_wav(
    seg_path: Path,
    *,
    expected_sr: int,
    expected_frames: int | None = None,
    expected_size: int | None = None,
    expected_sha256: str = "",
) -> tuple[bool, int]:
    """
    Strictly validate a checkpoint segment WAV file on disk.
    Detects missing, symlinked, zero-byte, truncated, header-corrupt, wrong-SR, or
    hash-mismatched files so only corrupt segments are re-synthesized.
    """
    try:
        if seg_path.is_symlink() or not seg_path.is_file():
            return False, 0
        size_bytes = seg_path.stat().st_size
        # Any valid PCM WAV header is >= 44 bytes; 0-byte or tiny files are always corrupt
        if size_bytes < 44:
            return False, 0
        if expected_size is not None and size_bytes != int(expected_size):
            return False, 0
        if expected_frames is not None and int(expected_frames) > 0 and size_bytes <= 44:
            return False, 0
        if expected_sha256:
            if _sha256_file(seg_path) != str(expected_sha256).strip().lower():
                return False, 0

        with wave.open(str(seg_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return False, 0
            if wf.getframerate() != int(expected_sr):
                return False, 0
            nframes = int(wf.getnframes())
            if expected_frames is not None:
                if nframes != int(expected_frames):
                    return False, 0
            elif nframes <= 0:
                return False, 0
            # Verify full payload readability (catches truncated data chunks)
            read_bytes = 0
            while True:
                blk = wf.readframes(65536)
                if not blk:
                    break
                read_bytes += len(blk)
            if read_bytes != nframes * 2:
                return False, 0
            return True, nframes
    except Exception:
        return False, 0


def _read_bounded_manifest(manifest_path: Path) -> dict[str, Any] | None:
    try:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return None
        size = manifest_path.stat().st_size
        if size <= 0 or size > MAX_CHECKPOINT_MANIFEST_BYTES:
            return None
        with open(manifest_path, "rb") as fh:
            raw = fh.read(MAX_CHECKPOINT_MANIFEST_BYTES + 1)
        if len(raw) > MAX_CHECKPOINT_MANIFEST_BYTES:
            return None
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _safe_rmtree_checkpoint(job_dir: Path, base_dir: Path) -> bool:
    """Safely delete `job_dir` only after verifying it is a non-symlink child inside `base_dir`."""
    try:
        if not job_dir.exists() or job_dir.is_symlink():
            return False
        base_res = base_dir.resolve()
        job_res = job_dir.resolve()
        if job_res == base_res or job_res.parent != base_res:
            return False
        if not _SAFE_JOB_ID_RE.match(job_res.name):
            return False
        shutil.rmtree(job_res, ignore_errors=False)
        return True
    except Exception:
        try:
            if job_dir.exists() and not job_dir.is_symlink():
                shutil.rmtree(job_dir, ignore_errors=True)
                return not job_dir.exists()
        except Exception:
            pass
        return False


class VoiceReaderCheckpointStore:
    """
    Crash/disconnect-safe disk checkpoint store for Voice Reader Studio jobs.

    - Stores each completed normalized segment as an atomically written WAV (`seg_000000.wav`).
    - Updates `manifest.json` atomically after every single completed segment.
    - Fingerprints script segments + voice/speaker + synthesis settings + output target.
    - Validates every cached segment before resuming; corrupt/zero-byte segment files are
      safely purged and re-synthesized individually without losing other valid segments.
    """

    def __init__(
        self,
        norm_chunks: Sequence[tuple[str, bool]],
        out_path: str | Path,
        *,
        target_sr: int = DEFAULT_SAMPLE_RATE,
        sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
        paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
        output_format: str = "wav",
        job_metadata: dict[str, Any] | None = None,
        checkpoint_dir: str | Path | None = None,
        chunk_pauses_sec: Sequence[float] | None = None,
    ) -> None:
        self.norm_chunks: list[tuple[str, bool]] = [(str(t), bool(p)) for t, p in norm_chunks]
        self.total_chunks: int = len(self.norm_chunks)
        self.target_sr: int = max(8000, int(target_sr or DEFAULT_SAMPLE_RATE))
        self.sentence_pause_sec: float = round(max(0.0, min(5.0, float(sentence_pause_sec or 0.0))), 4)
        self.paragraph_pause_sec: float = round(max(0.0, min(5.0, float(paragraph_pause_sec or 0.0))), 4)
        self.output_format: str = _normalize_output_format(output_format)
        self.output_target: str = _normalize_output_target(out_path)
        self.voice_settings: dict[str, Any] = _normalize_job_metadata(job_metadata)
        if chunk_pauses_sec is not None and len(chunk_pauses_sec) == self.total_chunks:
            self.chunk_pauses_sec: list[float] | None = [
                round(max(0.0, min(5.0, float(p or 0.0))), 4) for p in chunk_pauses_sec
            ]
        else:
            self.chunk_pauses_sec = None

        self.fingerprint: str = compute_reading_job_fingerprint(
            self.norm_chunks,
            out_path,
            target_sr=self.target_sr,
            sentence_pause_sec=self.sentence_pause_sec,
            paragraph_pause_sec=self.paragraph_pause_sec,
            output_format=self.output_format,
            job_metadata=self.voice_settings,
            chunk_pauses_sec=self.chunk_pauses_sec,
        )
        self.job_id: str = self.fingerprint[:24]
        self.base_dir: Path = Path(checkpoint_dir) if checkpoint_dir is not None else get_voice_reader_checkpoint_dir()
        self.job_dir: Path = self.base_dir / self.job_id
        self.manifest_path: Path = self.job_dir / CHECKPOINT_MANIFEST_FILENAME

        self.valid_segments: dict[int, dict[str, Any]] = {}
        self.repaired_corrupt_indices: list[int] = []
        self.manifest: dict[str, Any] = self._build_fresh_manifest()

    def _build_fresh_manifest(self) -> dict[str, Any]:
        now = time.time()
        script_mode = str(self.voice_settings.get("script_mode") or "single").strip().lower()
        if script_mode not in ("single", "multi"):
            script_mode = "single"
        engine_pref = str(
            self.voice_settings.get("engine_pref") or self.voice_settings.get("engine") or ""
        ).strip()
        cast_signature = str(self.voice_settings.get("cast_signature") or "").strip()
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "job_id": self.job_id,
            "output_target": self.output_target,
            "output_format": self.output_format,
            "target_sr": self.target_sr,
            "sentence_pause_sec": self.sentence_pause_sec,
            "paragraph_pause_sec": self.paragraph_pause_sec,
            "total_chunks": self.total_chunks,
            "engine_used": "",
            "script_mode": script_mode,
            "engine_pref": engine_pref,
            "cast_signature": cast_signature,
            "voice_settings": dict(self.voice_settings),
            "chunks": [
                {"index": i, "text_sha256": _sha256_text(txt), "is_paragraph_end": bool(is_para)}
                for i, (txt, is_para) in enumerate(self.norm_chunks)
            ],
            "completed_indices": [],
            "segments": {},
            "created_at": now,
            "updated_at": now,
        }

    def segment_path(self, idx: int) -> Path:
        return self.job_dir / f"seg_{int(idx):06d}.wav"

    def _prune_stale_sibling_jobs(self) -> None:
        """Remove stale checkpoints targeting the same output file with a different fingerprint, or expired jobs."""
        try:
            if not self.base_dir.is_dir() or self.base_dir.is_symlink():
                return
            now = time.time()
            for child in list(self.base_dir.iterdir()):
                if child.is_symlink() or not child.is_dir():
                    continue
                if not _SAFE_JOB_ID_RE.match(child.name) or child.name == self.job_id:
                    continue
                m = _read_bounded_manifest(child / CHECKPOINT_MANIFEST_FILENAME)
                if m is None:
                    # Clean up expired corrupt orphan dirs
                    try:
                        age = now - child.stat().st_mtime
                        if age > CHECKPOINT_STALE_MAX_AGE_SEC:
                            _safe_rmtree_checkpoint(child, self.base_dir)
                    except Exception:
                        pass
                    continue
                same_target = str(m.get("output_target") or "") == self.output_target
                updated_at = float(m.get("updated_at") or m.get("created_at") or 0.0)
                expired = updated_at > 0.0 and (now - updated_at) > CHECKPOINT_STALE_MAX_AGE_SEC
                if same_target or expired:
                    _safe_rmtree_checkpoint(child, self.base_dir)
        except Exception:
            pass

    def _manifest_matches_job(self, data: dict[str, Any]) -> bool:
        if int(data.get("schema_version") or 0) != CHECKPOINT_SCHEMA_VERSION:
            return False
        if str(data.get("fingerprint") or "") != self.fingerprint:
            return False
        if int(data.get("total_chunks") or -1) != self.total_chunks:
            return False
        if int(data.get("target_sr") or 0) != self.target_sr:
            return False
        raw_chunks = data.get("chunks")
        if not isinstance(raw_chunks, list) or len(raw_chunks) != self.total_chunks:
            return False
        for i, (txt, is_para) in enumerate(self.norm_chunks):
            entry = raw_chunks[i]
            if not isinstance(entry, dict):
                return False
            if int(entry.get("index", -1)) != i:
                return False
            if str(entry.get("text_sha256") or "") != _sha256_text(txt):
                return False
            if bool(entry.get("is_paragraph_end")) != bool(is_para):
                return False
        return True

    def _validate_existing_segments(
        self,
        manifest_data: dict[str, Any],
        *,
        repair_on_disk: bool = True,
    ) -> tuple[dict[int, dict[str, Any]], list[int]]:
        valid: dict[int, dict[str, Any]] = {}
        corrupt: list[int] = []

        raw_segs = manifest_data.get("segments")
        segs_map = raw_segs if isinstance(raw_segs, dict) else {}
        raw_indices = manifest_data.get("completed_indices")
        candidate_indices: set[int] = set()
        if isinstance(raw_indices, list):
            for x in raw_indices:
                try:
                    ix = int(x)
                    if 0 <= ix < self.total_chunks:
                        candidate_indices.add(ix)
                except Exception:
                    pass
        for k in segs_map.keys():
            try:
                ix = int(k)
                if 0 <= ix < self.total_chunks:
                    candidate_indices.add(ix)
            except Exception:
                pass

        try:
            job_dir_res = self.job_dir.resolve()
        except Exception:
            job_dir_res = self.job_dir

        for idx in sorted(candidate_indices):
            meta = segs_map.get(str(idx))
            expected_name = f"seg_{idx:06d}.wav"
            seg_file = self.job_dir / expected_name
            if isinstance(meta, dict):
                rec_name = str(meta.get("file") or expected_name)
                if not _SAFE_SEGMENT_NAME_RE.match(rec_name) or rec_name != expected_name:
                    corrupt.append(idx)
                    if repair_on_disk:
                        _safe_unlink(seg_file)
                    continue
                exp_frames = meta.get("frames")
                exp_size = meta.get("size_bytes")
                exp_sha = str(meta.get("sha256") or "").strip().lower()
                eng = str(meta.get("engine") or manifest_data.get("engine_used") or "")
            else:
                exp_frames = None
                exp_size = None
                exp_sha = ""
                eng = str(manifest_data.get("engine_used") or "")

            try:
                if seg_file.is_symlink() or seg_file.resolve().parent != job_dir_res:
                    corrupt.append(idx)
                    continue
            except Exception:
                corrupt.append(idx)
                continue

            ok, nframes = _validate_segment_wav(
                seg_file,
                expected_sr=self.target_sr,
                expected_frames=(int(exp_frames) if exp_frames is not None else None),
                expected_size=(int(exp_size) if exp_size is not None else None),
                expected_sha256=exp_sha,
            )
            if ok:
                size_now = seg_file.stat().st_size
                sha_now = exp_sha or _sha256_file(seg_file)
                valid[idx] = {
                    "file": expected_name,
                    "frames": nframes,
                    "size_bytes": size_now,
                    "sha256": sha_now,
                    "sample_rate": self.target_sr,
                    "engine": eng,
                }
            else:
                corrupt.append(idx)
                if repair_on_disk:
                    _safe_unlink(seg_file)

        return valid, corrupt

    def load_or_initialize(self, *, reset: bool = False) -> dict[int, dict[str, Any]]:
        """Load & validate existing checkpoint segments (or initialize fresh state cleanly)."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._prune_stale_sibling_jobs()
        self.valid_segments = {}
        self.repaired_corrupt_indices = []

        if reset:
            _safe_rmtree_checkpoint(self.job_dir, self.base_dir)
            self.manifest = self._build_fresh_manifest()
            return {}

        if self.job_dir.exists() and not self.job_dir.is_symlink():
            # Clean any orphan temp files from interrupted atomic writes
            try:
                for p in list(self.job_dir.iterdir()):
                    if p.name.startswith((".ckpt_", ".seg_")) and (p.name.endswith(".tmp") or p.name.endswith(".tmp.wav")):
                        _safe_unlink(p)
            except Exception:
                pass

            existing = _read_bounded_manifest(self.manifest_path)
            if existing is not None and self._manifest_matches_job(existing):
                valid, corrupt = self._validate_existing_segments(existing, repair_on_disk=True)
                self.valid_segments = valid
                self.repaired_corrupt_indices = corrupt
                self.manifest = self._build_fresh_manifest()
                self.manifest["created_at"] = float(existing.get("created_at") or self.manifest["created_at"])
                self.manifest["engine_used"] = str(existing.get("engine_used") or "")
                self.manifest["completed_indices"] = sorted(valid.keys())
                self.manifest["segments"] = {str(k): v for k, v in sorted(valid.items())}
                self.manifest["updated_at"] = time.time()
                if corrupt:
                    try:
                        _atomic_write_json(self.manifest_path, self.manifest)
                    except Exception:
                        pass
                return dict(self.valid_segments)

            # Corrupt or mismatched manifest in this job dir -> reset cleanly
            _safe_rmtree_checkpoint(self.job_dir, self.base_dir)

        self.manifest = self._build_fresh_manifest()
        return {}

    def inspect_readonly(self) -> dict[str, Any] | None:
        """Inspect existing disk checkpoint without modifying files. Returns summary dict or None."""
        if not self.job_dir.is_dir() or self.job_dir.is_symlink():
            return None
        existing = _read_bounded_manifest(self.manifest_path)
        if existing is None or not self._manifest_matches_job(existing):
            return None
        valid, corrupt = self._validate_existing_segments(existing, repair_on_disk=False)
        if not valid:
            return None
        completed_sorted = sorted(valid.keys())
        next_missing = next((i for i in range(self.total_chunks) if i not in valid), self.total_chunks)
        vs = existing.get("voice_settings") if isinstance(existing.get("voice_settings"), dict) else {}
        return {
            "fingerprint": self.fingerprint,
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "completed_chunks": len(completed_sorted),
            "total_chunks": self.total_chunks,
            "next_chunk": min(self.total_chunks, next_missing + 1),
            "completed_indices": completed_sorted,
            "corrupt_indices": corrupt,
            "engine_used": str(existing.get("engine_used") or ""),
            "script_mode": str(existing.get("script_mode") or vs.get("script_mode") or "single"),
            "engine_pref": str(existing.get("engine_pref") or vs.get("engine_pref") or vs.get("engine") or ""),
            "cast_signature": str(existing.get("cast_signature") or vs.get("cast_signature") or ""),
            "output_target": self.output_target,
        }

    def save_segment(self, idx: int, pcm16_bytes: bytes, *, engine: str = "") -> dict[str, Any]:
        """Atomically persist segment `idx` WAV and updated `manifest.json` immediately."""
        self.job_dir.mkdir(parents=True, exist_ok=True)
        seg_path = self.segment_path(idx)
        frames, size_bytes, sha256_hex = _atomic_write_segment_wav(seg_path, pcm16_bytes, self.target_sr)
        entry = {
            "file": seg_path.name,
            "frames": frames,
            "size_bytes": size_bytes,
            "sha256": sha256_hex,
            "sample_rate": self.target_sr,
            "engine": str(engine or ""),
        }
        self.valid_segments[idx] = entry
        if engine:
            self.manifest["engine_used"] = str(engine)
        self.manifest["completed_indices"] = sorted(self.valid_segments.keys())
        self.manifest["segments"][str(idx)] = entry
        self.manifest["updated_at"] = time.time()
        _atomic_write_json(self.manifest_path, self.manifest)
        return entry

    def stitch_to_wav(
        self,
        tmp_wav: Path,
        *,
        sent_gap_bytes: bytes,
        para_gap_bytes: bytes,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """Stream all verified segment WAVs in order into `tmp_wav` with sentence/paragraph pauses."""
        sent_gap_samples = len(sent_gap_bytes) // 2
        para_gap_samples = len(para_gap_bytes) // 2
        total_frames = 0

        with wave.open(str(tmp_wav), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(self.target_sr)

            for idx, (_txt, is_para_end) in enumerate(self.norm_chunks):
                if cancel_event is not None and cancel_event.is_set():
                    raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                seg_path = self.segment_path(idx)
                meta = self.valid_segments.get(idx)
                if meta is None or not seg_path.is_file() or seg_path.is_symlink():
                    raise RuntimeError(f"{idx + 1}/{self.total_chunks}번째 임시 저장 구간 파일을 찾을 수 없습니다.")
                with wave.open(str(seg_path), "rb") as seg_wf:
                    if seg_wf.getnchannels() != 1 or seg_wf.getsampwidth() != 2 or seg_wf.getframerate() != self.target_sr:
                        raise RuntimeError(f"{idx + 1}/{self.total_chunks}번째 임시 저장 구간 오디오 형식이 손상되었습니다.")
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                        frames_raw = seg_wf.readframes(65536)
                        if not frames_raw:
                            break
                        out_wf.writeframes(frames_raw)
                        total_frames += len(frames_raw) // 2

                if idx < self.total_chunks - 1:
                    if self.chunk_pauses_sec is not None:
                        gap_samples = int(round(self.target_sr * self.chunk_pauses_sec[idx]))
                        if gap_samples > 0:
                            out_wf.writeframes(b"\x00\x00" * gap_samples)
                            total_frames += gap_samples
                    elif is_para_end and para_gap_samples > 0:
                        out_wf.writeframes(para_gap_bytes)
                        total_frames += para_gap_samples
                    elif (not is_para_end) and sent_gap_samples > 0:
                        out_wf.writeframes(sent_gap_bytes)
                        total_frames += sent_gap_samples

        return total_frames

    def cleanup(self) -> bool:
        """Remove this job's temporary checkpoint directory cleanly."""
        self.valid_segments.clear()
        return _safe_rmtree_checkpoint(self.job_dir, self.base_dir)


def inspect_reading_checkpoint(
    chunks: Sequence[tuple[str, bool]] | Sequence[str],
    out_path: str | Path,
    *,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
    output_format: str = "wav",
    job_metadata: dict[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    chunk_pauses_sec: Sequence[float] | None = None,
) -> dict[str, Any] | None:
    """Inspect whether a valid resumable checkpoint exists on disk for the given job."""
    norm_chunks = _normalize_chunks_input(chunks)
    if not norm_chunks:
        return None
    store = VoiceReaderCheckpointStore(
        norm_chunks,
        out_path,
        target_sr=target_sr,
        sentence_pause_sec=sentence_pause_sec,
        paragraph_pause_sec=paragraph_pause_sec,
        output_format=output_format,
        job_metadata=job_metadata,
        checkpoint_dir=checkpoint_dir,
        chunk_pauses_sec=chunk_pauses_sec,
    )
    return store.inspect_readonly()


def clear_reading_checkpoint(
    chunks: Sequence[tuple[str, bool]] | Sequence[str],
    out_path: str | Path,
    *,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
    output_format: str = "wav",
    job_metadata: dict[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    chunk_pauses_sec: Sequence[float] | None = None,
) -> bool:
    """Explicitly delete any saved checkpoint on disk for the given job."""
    norm_chunks = _normalize_chunks_input(chunks)
    if not norm_chunks:
        return False
    store = VoiceReaderCheckpointStore(
        norm_chunks,
        out_path,
        target_sr=target_sr,
        sentence_pause_sec=sentence_pause_sec,
        paragraph_pause_sec=paragraph_pause_sec,
        output_format=output_format,
        job_metadata=job_metadata,
        checkpoint_dir=checkpoint_dir,
        chunk_pauses_sec=chunk_pauses_sec,
    )
    return store.cleanup()


def _parse_reconnect_result(res: Any) -> tuple[bool, str]:
    if isinstance(res, bool):
        return res, ""
    if isinstance(res, tuple) and len(res) >= 1:
        ok = bool(res[0])
        msg = _redact_text(res[1]).strip() if len(res) >= 2 and res[1] else ""
        return ok, msg
    if isinstance(res, dict):
        if "ok" in res:
            ok = bool(res.get("ok"))
        elif "online" in res:
            ok = bool(res.get("online"))
        elif "connected" in res:
            ok = bool(res.get("connected"))
        else:
            ok = str(res.get("state") or "").strip().lower() == "connected"
        msg = _redact_text(res.get("message") or res.get("error") or "").strip()
        return ok, msg
    return bool(res), ""


def _coerce_synth_result_to_f32(
    res: Any,
    *,
    default_sr: int = DEFAULT_SAMPLE_RATE,
    default_engine: str = "TTS",
) -> tuple[np.ndarray, int, str]:
    """Normalize `(pcm_f32_or_pcm16_bytes, sr[, engine])` results into `(float32_mono, sr, engine)`."""
    if not isinstance(res, tuple) or len(res) < 2:
        raise ValueError("음성 합성 결과가 올바른 (오디오, 샘플레이트) 형식이 아닙니다.")
    raw_audio = res[0]
    sr = int(res[1] or default_sr)
    eng = str(res[2] or default_engine) if len(res) >= 3 and res[2] else default_engine

    if isinstance(raw_audio, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw_audio)
        even_len = len(raw_bytes) & ~1
        if even_len <= 0:
            return np.zeros(0, dtype=np.float32), sr, eng
        arr = np.frombuffer(raw_bytes[:even_len], dtype="<i2").astype(np.float32) / 32768.0
        return arr, sr, eng

    arr_np = np.asarray(raw_audio)
    if arr_np.size == 0:
        return np.zeros(0, dtype=np.float32), sr, eng
    if np.issubdtype(arr_np.dtype, np.integer):
        if arr_np.dtype == np.int16:
            arr_f = arr_np.astype(np.float32) / 32768.0
        elif arr_np.dtype == np.int32:
            arr_f = arr_np.astype(np.float32) / 2147483648.0
        else:
            arr_f = arr_np.astype(np.float32)
        return _to_mono_f32(arr_f), sr, eng
    return _to_mono_f32(arr_np), sr, eng


def _finalize_wav_temp_to_output(
    tmp_wav: Path,
    out_path: Path,
    *,
    output_format: str = "wav",
    cancel_event: threading.Event | None = None,
) -> tuple[Path, str, bool, str]:
    """
    Finalize a finished temporary WAV file into WAV or 192kbps MP3.
    Returns `(final_path, actual_format, fallback_to_wav, notice)`.
    """
    fmt = str(output_format or "wav").strip().lower().lstrip(".")
    if fmt not in ("wav", "mp3"):
        fmt = "wav"

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if cancel_event is not None and cancel_event.is_set():
        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")

    if fmt == "mp3":
        ffmpeg_exe = _vrs_attr("find_ffmpeg_executable", find_ffmpeg_executable)()
        if ffmpeg_exe:
            fd_mp3, raw_tmp_mp3 = tempfile.mkstemp(
                prefix=".vrs_tmp_",
                suffix=".mp3",
                dir=str(dest.parent),
            )
            os.close(fd_mp3)
            tmp_mp3 = Path(raw_tmp_mp3)
            try:
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_wav),
                    "-vn",
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(tmp_mp3),
                ]
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    shell=False,
                    creationflags=_CREATE_NO_WINDOW,
                    timeout=600,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                if proc.returncode != 0 or not tmp_mp3.is_file() or tmp_mp3.stat().st_size == 0:
                    err_detail = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"FFmpeg MP3 변환 실패: {_redact_text(err_detail or proc.returncode)}")
                final_mp3 = dest if dest.suffix.lower() == ".mp3" else dest.with_suffix(".mp3")
                _atomic_move_file(tmp_mp3, final_mp3)
                _safe_unlink(tmp_wav)
                return final_mp3, "mp3", False, ""
            except SynthesisCancelledError:
                _safe_unlink(tmp_mp3)
                raise
            except Exception:
                _safe_unlink(tmp_mp3)
                # Graceful WAV fallback if ffmpeg codec fails unexpectedly
                fallback_wav = dest.with_suffix(".wav")
                _atomic_move_file(tmp_wav, fallback_wav)
                return (
                    fallback_wav,
                    "wav",
                    True,
                    "MP3 인코딩을 완료하지 못해 무손실 WAV 파일로 자동 저장되었습니다.",
                )

        # FFmpeg missing: graceful WAV fallback
        fallback_wav = dest.with_suffix(".wav") if dest.suffix.lower() != ".wav" else dest
        _atomic_move_file(tmp_wav, fallback_wav)
        return (
            fallback_wav,
            "wav",
            True,
            "FFmpeg가 설치되어 있지 않아 무손실 WAV 파일로 자동 저장되었습니다.",
        )

    final_wav = dest if dest.suffix.lower() == ".wav" else dest.with_suffix(".wav")
    _atomic_move_file(tmp_wav, final_wav)
    return final_wav, "wav", False, ""


def write_audio_file(
    pcm_f32: np.ndarray,
    sr: int,
    out_path: str | Path,
    *,
    output_format: str = "wav",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Write a 1D float32 mono PCM array cleanly to WAV or MP3 (with WAV fallback)."""
    arr = _to_mono_f32(pcm_f32)
    sample_rate = max(8000, int(sr or DEFAULT_SAMPLE_RATE))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, raw_tmp = tempfile.mkstemp(prefix=".vrs_tmp_", suffix=".wav", dir=str(dest.parent))
    os.close(fd)
    tmp_wav = Path(raw_tmp)

    try:
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(_float32_to_pcm16_bytes(arr))

        final_path, actual_fmt, fallback_wav, notice = _finalize_wav_temp_to_output(
            tmp_wav,
            dest,
            output_format=output_format,
            cancel_event=cancel_event,
        )
        size_bytes = final_path.stat().st_size if final_path.exists() else 0
        duration_sec = round(arr.size / float(sample_rate), 3)
        return {
            "output_path": str(final_path),
            "format": actual_fmt,
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "size_bytes": size_bytes,
            "fallback_to_wav": fallback_wav,
            "notice": notice,
        }
    finally:
        _safe_unlink(tmp_wav)


def _sleep_cancelable(seconds: float, cancel_event: threading.Event | None) -> None:
    wait_s = max(0.0, float(seconds or 0.0))
    if wait_s <= 0.0:
        return
    if cancel_event is not None:
        cancel_event.wait(wait_s)
    else:
        time.sleep(wait_s)


def synthesize_document_to_audio(
    chunks: Sequence[tuple[str, bool]] | Sequence[str],
    synthesize_fn: Callable[[str], tuple[np.ndarray, int, str]],
    out_path: str | Path,
    *,
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC,
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    output_format: str = "wav",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    retry_count: int = DEFAULT_RETRY_COUNT,
    retry_backoff_sec: float | None = None,
    fail_fast_predicate: Callable[[BaseException], bool] | None = is_fatal_colab_connection_error,
    checkpoint_dir: str | Path | None = None,
    checkpoint_enabled: bool = True,
    job_metadata: dict[str, Any] | None = None,
    reset_checkpoint: bool = False,
    preserve_checkpoint_on_cancel: bool = False,
    reconnect_fn: Callable[..., Any] | None = None,
    max_reconnect_attempts: int | None = None,
    reconnect_backoff_sec: float | None = None,
    reconnect_timeout_sec: float | None = None,
    max_segment_reconnect_cycles: int | None = None,
    max_total_reconnects: int | None = None,
    synthesize_indexed_fn: Callable[[int, str], tuple[Any, int, str] | tuple[Any, int]] | None = None,
    chunk_pauses_sec: Sequence[float] | None = None,
    timeout_wait_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """
    Synthesize all reading chunks sequentially with crash/disconnect-safe per-segment
    disk checkpointing, bounded silent auto-reconnect, and lossless WAV/MP3 stitching.

    Features:
      - Immediate atomic per-segment WAV + manifest persistence (completed chunks are NEVER
        lost on Colab disconnect/timeout).
      - Automatic valid checkpoint detection & resume from the exact failed/missing segment;
        corrupt or zero-byte segment files are safely repaired by re-synthesizing only those segments.
      - Bounded silent auto-reconnect / endpoint refresh (`reconnect_fn`) with exponential
        cancelable backoff and strict per-segment + total cycle caps (zero infinite loops).
      - Dedicated bounded server-idle wait & retry path (`timeout_wait_fn`) for Cloudflare
        524/504 and response timeouts (never triggering fake dead-tunnel reconnect storms).
      - Fail-fast on non-reconnectable auth/config errors or when no reconnect hook recovers.
      - Low-RAM streaming WAV stitching & atomic finalization to WAV or 192kbps MP3, cleaning
        up checkpoint artifacts only after the final audio file is safely written.
    """
    norm_chunks = _normalize_chunks_input(chunks)
    if not norm_chunks:
        raise ValueError("음성으로 변환할 문장이 비어 있습니다.")

    sr_out = max(8000, int(target_sr or DEFAULT_SAMPLE_RATE))
    s_pause = max(0.0, min(5.0, float(sentence_pause_sec or 0.0)))
    p_pause = max(0.0, min(5.0, float(paragraph_pause_sec or 0.0)))
    norm_fmt = _normalize_output_format(output_format)
    retries = max(0, int(retry_count))
    backoff = max(0.0, float(_vrs_attr("DEFAULT_RETRY_BACKOFF_SEC", DEFAULT_RETRY_BACKOFF_SEC) if retry_backoff_sec is None else retry_backoff_sec))
    max_rc_attempts = max(
        0,
        int(DEFAULT_MAX_RECONNECT_ATTEMPTS if max_reconnect_attempts is None else max_reconnect_attempts),
    )
    rc_backoff = max(
        0.0,
        float(_vrs_attr("DEFAULT_RECONNECT_BACKOFF_SEC", DEFAULT_RECONNECT_BACKOFF_SEC) if reconnect_backoff_sec is None else reconnect_backoff_sec),
    )
    rc_timeout = max(
        1.0,
        float(DEFAULT_RECONNECT_TIMEOUT_SEC if reconnect_timeout_sec is None else reconnect_timeout_sec),
    )
    max_seg_rc_cycles = max(
        0,
        int(DEFAULT_MAX_SEGMENT_RECONNECT_CYCLES if max_segment_reconnect_cycles is None else max_segment_reconnect_cycles),
    )
    max_total_rc = max(
        0,
        int(DEFAULT_MAX_TOTAL_RECONNECTS if max_total_reconnects is None else max_total_reconnects),
    )

    sent_gap_samples = int(round(sr_out * s_pause))
    para_gap_samples = int(round(sr_out * p_pause))
    sent_gap_bytes = b"\x00\x00" * sent_gap_samples
    para_gap_bytes = b"\x00\x00" * para_gap_samples

    norm_chunk_pauses: list[float] | None = None
    if chunk_pauses_sec is not None and len(chunk_pauses_sec) == len(norm_chunks):
        norm_chunk_pauses = [round(max(0.0, min(5.0, float(p or 0.0))), 4) for p in chunk_pauses_sec]

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav: Path | None = None

    total_chunks = len(norm_chunks)
    total_frames = 0
    engine_used = ""
    resumed_count = 0
    synthesized_this_run = 0
    completed_count = 0
    reconnect_recoveries = 0
    total_reconnects_used = 0
    finalized_ok = False
    checkpoint_cleaned = False

    store: VoiceReaderCheckpointStore | None = None
    if checkpoint_enabled:
        store = VoiceReaderCheckpointStore(
            norm_chunks,
            dest,
            target_sr=sr_out,
            sentence_pause_sec=s_pause,
            paragraph_pause_sec=p_pause,
            output_format=norm_fmt,
            job_metadata=job_metadata,
            checkpoint_dir=checkpoint_dir,
            chunk_pauses_sec=norm_chunk_pauses,
        )
        valid_segments = store.load_or_initialize(reset=bool(reset_checkpoint))
        resumed_count = len(valid_segments)
        completed_count = resumed_count
        if store.manifest.get("engine_used"):
            engine_used = str(store.manifest.get("engine_used") or "")
        elif valid_segments:
            for meta in valid_segments.values():
                if meta.get("engine"):
                    engine_used = str(meta["engine"])
                    break

    t_start = time.monotonic()

    def _emit_progress(
        *,
        stage: str,
        completed: int,
        active_chunk: int,
        eta_sec: float | None,
        chunk_preview: str = "",
        detail: str = "",
    ) -> None:
        if not callable(progress_cb):
            return
        pct = 100.0 if stage == "done" else round((completed / float(total_chunks)) * 100.0, 1)
        try:
            progress_cb(
                {
                    "stage": stage,
                    "completed": completed,
                    "current": active_chunk,
                    "total": total_chunks,
                    "percent": pct,
                    "eta_sec": eta_sec,
                    "engine": engine_used,
                    "chunk_text": chunk_preview,
                    "detail": detail,
                    "resumed_chunks": resumed_count,
                }
            )
        except Exception:
            pass

    def _compute_eta(remaining_chunks: int) -> float | None:
        if synthesized_this_run <= 0 or remaining_chunks <= 0:
            return None
        elapsed = time.monotonic() - t_start
        return (elapsed / float(synthesized_this_run)) * float(remaining_chunks)

    direct_wf: wave.Wave_write | None = None
    try:
        if store is None:
            fd, raw_tmp = tempfile.mkstemp(prefix=".vrs_tmp_", suffix=".wav", dir=str(dest.parent))
            os.close(fd)
            tmp_wav = Path(raw_tmp)
            direct_wf = wave.open(str(tmp_wav), "wb")
            direct_wf.setnchannels(1)
            direct_wf.setsampwidth(2)
            direct_wf.setframerate(sr_out)
        elif resumed_count > 0:
            first_missing = next((i for i in range(total_chunks) if i not in store.valid_segments), total_chunks)
            resume_target_chunk = min(total_chunks, first_missing + 1)
            _emit_progress(
                stage="resumed",
                completed=completed_count,
                active_chunk=resume_target_chunk,
                eta_sec=None,
                detail=(
                    f"이전 임시 저장 복원 ({resumed_count}/{total_chunks} 구간 완료) · "
                    f"{resume_target_chunk}번째 구간부터 이어서 생성합니다."
                ),
            )

        for idx, (chunk_text, is_para_end) in enumerate(norm_chunks):
            if cancel_event is not None and cancel_event.is_set():
                raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")

            if store is not None and idx in store.valid_segments:
                continue

            eta_before = _compute_eta(total_chunks - completed_count)
            _emit_progress(
                stage="synthesizing",
                completed=completed_count,
                active_chunk=idx + 1,
                eta_sec=eta_before,
                chunk_preview=chunk_text[:60],
            )

            last_exc: Exception | None = None
            fatal_exc: Exception | None = None
            synth_res: tuple[np.ndarray, int, str] | None = None
            segment_reconnect_cycles = 0
            reconnect_attempts_on_chunk = 0

            while True:
                last_exc = None
                fatal_exc = None
                for attempt in range(retries + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    try:
                        if callable(synthesize_indexed_fn):
                            raw_res = synthesize_indexed_fn(idx, chunk_text)
                        else:
                            raw_res = synthesize_fn(chunk_text)
                        synth_res = _coerce_synth_result_to_f32(raw_res, default_sr=sr_out)
                        last_exc = None
                        break
                    except SynthesisCancelledError:
                        raise
                    except Exception as exc:
                        last_exc = exc
                        if cancel_event is not None and cancel_event.is_set():
                            raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.") from exc
                        if is_colab_timeout_error(exc):
                            if attempt < retries:
                                meta_eng = str(
                                    (job_metadata or {}).get("engine_pref")
                                    or (job_metadata or {}).get("engine")
                                    or ""
                                ).strip().lower()
                                is_d3_to = (
                                    meta_eng == "colab_drama3"
                                    or (_ColabDrama3Error is not None and isinstance(exc, _ColabDrama3Error))
                                    or "drama3" in type(exc).__name__.lower()
                                    or "drama 3" in str(exc).lower()
                                    or "drama3" in str(exc).lower()
                                )
                                wait_detail = (
                                    f"⏱️ Drama 3 응답 지연 — 서버 상태 확인 후 재시도 중... ({attempt + 1}/{retries})"
                                    if is_d3_to
                                    else f"⏱️ 서버 응답 지연 — 서버 상태 확인 후 재시도 중... ({attempt + 1}/{retries})"
                                )
                                _emit_progress(
                                    stage="timeout_waiting",
                                    completed=completed_count,
                                    active_chunk=idx + 1,
                                    eta_sec=eta_before,
                                    chunk_preview=chunk_text[:60],
                                    detail=wait_detail,
                                )
                                if callable(timeout_wait_fn):
                                    try:
                                        _call_with_supported_kwargs(
                                            timeout_wait_fn,
                                            max_wait_sec=25.0,
                                            cancel_event=cancel_event,
                                            attempt=attempt + 1,
                                            max_attempts=retries,
                                        )
                                    except SynthesisCancelledError:
                                        raise
                                    except Exception:
                                        _sleep_cancelable(backoff, cancel_event)
                                else:
                                    _sleep_cancelable(backoff, cancel_event)
                                if cancel_event is not None and cancel_event.is_set():
                                    raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                            continue
                        if callable(fail_fast_predicate) and fail_fast_predicate(exc):
                            fatal_exc = exc
                            break
                        if attempt < retries:
                            _emit_progress(
                                stage="retrying",
                                completed=completed_count,
                                active_chunk=idx + 1,
                                eta_sec=eta_before,
                                chunk_preview=chunk_text[:60],
                                detail=f"일시 오류 재시도 중 ({attempt + 1}/{retries})...",
                            )
                            _sleep_cancelable(backoff, cancel_event)

                if synth_res is not None:
                    break

                err = fatal_exc or last_exc
                can_reconnect = (
                    callable(reconnect_fn)
                    and is_reconnectable_colab_error(err)
                    and max_rc_attempts > 0
                    and segment_reconnect_cycles < max_seg_rc_cycles
                    and total_reconnects_used < max_total_rc
                )
                if not can_reconnect:
                    break

                segment_reconnect_cycles += 1
                total_reconnects_used += 1
                reconnected = False
                for r_try in range(1, max_rc_attempts + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")
                    reconnect_attempts_on_chunk += 1
                    saved_note = (
                        f" · {completed_count}/{total_chunks} 구간 임시 저장됨"
                        if (store is not None and completed_count > 0)
                        else ""
                    )
                    _emit_progress(
                        stage="reconnecting",
                        completed=completed_count,
                        active_chunk=idx + 1,
                        eta_sec=eta_before,
                        chunk_preview=chunk_text[:60],
                        detail=f"Colab 연결 끊김 · 자동 재연결 시도 ({r_try}/{max_rc_attempts}){saved_note}",
                    )
                    try:
                        rc_raw = _call_with_supported_kwargs(
                            reconnect_fn,
                            timeout_sec=rc_timeout,
                            cancel_event=cancel_event,
                            allow_interactive_launcher=False,
                            attempt=r_try,
                            max_attempts=max_rc_attempts,
                            chunk_index=idx + 1,
                            completed_chunks=completed_count,
                            total_chunks=total_chunks,
                        )
                        rc_ok, _rc_msg = _parse_reconnect_result(rc_raw)
                    except SynthesisCancelledError:
                        raise
                    except Exception:
                        rc_ok = False

                    if cancel_event is not None and cancel_event.is_set():
                        raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")

                    if rc_ok:
                        reconnected = True
                        reconnect_recoveries += 1
                        _emit_progress(
                            stage="reconnected",
                            completed=completed_count,
                            active_chunk=idx + 1,
                            eta_sec=eta_before,
                            chunk_preview=chunk_text[:60],
                            detail=f"Colab 자동 재연결 성공! {idx + 1}/{total_chunks}번째 구간부터 이어서 생성합니다.",
                        )
                        break

                    if r_try < max_rc_attempts:
                        wait_s = min(15.0, rc_backoff * (2 ** (r_try - 1)))
                        _sleep_cancelable(wait_s, cancel_event)

                if reconnected:
                    continue
                break

            if synth_res is None:
                err = fatal_exc or last_exc
                has_saved_ckpt = bool(store is not None and completed_count > 0)
                is_timeout_err = is_colab_timeout_error(err)
                if fatal_exc is not None or is_timeout_err or (callable(reconnect_fn) and is_reconnectable_colab_error(err)):
                    friendly = format_colab_error_reason_korean(err or "Colab 연결 오류")
                    if is_timeout_err:
                        if has_saved_ckpt:
                            abort_msg = (
                                f"{completed_count}/{total_chunks} 구간까지 임시 저장됨 — "
                                f"{idx + 1}/{total_chunks}번째 구간 생성 중 서버 응답 시간이 초과되었습니다: {friendly}"
                            )
                        else:
                            abort_msg = f"{idx + 1}/{total_chunks}번째 구간 생성 중 서버 응답 시간이 초과되었습니다: {friendly}"
                    elif has_saved_ckpt:
                        abort_msg = (
                            f"{completed_count}/{total_chunks} 구간까지 임시 저장됨 — "
                            f"{idx + 1}/{total_chunks}번째 문장 생성 중 연결이 끊어졌습니다: {friendly}"
                        )
                    else:
                        abort_msg = f"{idx + 1}/{total_chunks}번째 문장 음성 생성 중 연결이 끊어졌습니다: {friendly}"
                    raise ColabConnectionAbortedError(
                        abort_msg,
                        chunk_index=idx + 1,
                        total_chunks=total_chunks,
                        completed_chunks=completed_count,
                        reason=friendly,
                        original_error=err,
                        checkpoint_id=(store.job_id if store is not None else ""),
                        checkpoint_dir=(str(store.job_dir) if has_saved_ckpt and store is not None else ""),
                        resumable=has_saved_ckpt,
                        reconnect_attempts=reconnect_attempts_on_chunk,
                        error_kind=("timeout" if is_timeout_err else str(getattr(err, "error_kind", "") or "")),
                    ) from err
                err_msg = _redact_text(last_exc or "알 수 없는 오류")
                raise RuntimeError(
                    f"{idx + 1}/{total_chunks}번째 문장 음성 생성에 실패했습니다: {err_msg}"
                ) from last_exc

            if cancel_event is not None and cancel_event.is_set():
                raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")

            pcm_raw, chunk_sr, chunk_eng = synth_res
            if chunk_eng:
                engine_used = str(chunk_eng)

            pcm_rs = resample_if_needed(pcm_raw, int(chunk_sr or sr_out), sr_out)
            pcm_norm = normalize_chunk_pcm(pcm_rs, sr_out)
            pcm16_bytes = _float32_to_pcm16_bytes(pcm_norm)

            if store is not None:
                store.save_segment(idx, pcm16_bytes, engine=engine_used)
                completed_count = len(store.valid_segments)
            else:
                assert direct_wf is not None
                if pcm16_bytes:
                    direct_wf.writeframes(pcm16_bytes)
                    total_frames += len(pcm16_bytes) // 2
                if idx < total_chunks - 1:
                    if norm_chunk_pauses is not None:
                        gap_samples = int(round(sr_out * norm_chunk_pauses[idx]))
                        if gap_samples > 0:
                            direct_wf.writeframes(b"\x00\x00" * gap_samples)
                            total_frames += gap_samples
                    elif is_para_end and para_gap_samples > 0:
                        direct_wf.writeframes(para_gap_bytes)
                        total_frames += para_gap_samples
                    elif (not is_para_end) and sent_gap_samples > 0:
                        direct_wf.writeframes(sent_gap_bytes)
                        total_frames += sent_gap_samples
                completed_count = idx + 1

            synthesized_this_run += 1
            eta_after = _compute_eta(total_chunks - completed_count)
            _emit_progress(
                stage="synthesizing",
                completed=completed_count,
                active_chunk=idx + 1,
                eta_sec=eta_after,
                chunk_preview=chunk_text[:60],
            )

        if direct_wf is not None:
            direct_wf.close()
            direct_wf = None

        if cancel_event is not None and cancel_event.is_set():
            raise SynthesisCancelledError("사용자가 음성 생성을 중지했습니다.")

        _emit_progress(
            stage="finalizing",
            completed=total_chunks,
            active_chunk=total_chunks,
            eta_sec=0.0,
            detail="구간 병합 및 파일 저장 마무리 중...",
        )

        if store is not None:
            fd, raw_tmp = tempfile.mkstemp(prefix=".vrs_tmp_", suffix=".wav", dir=str(dest.parent))
            os.close(fd)
            tmp_wav = Path(raw_tmp)
            total_frames = store.stitch_to_wav(
                tmp_wav,
                sent_gap_bytes=sent_gap_bytes,
                para_gap_bytes=para_gap_bytes,
                cancel_event=cancel_event,
            )

        assert tmp_wav is not None
        final_path, actual_fmt, fallback_wav, notice = _finalize_wav_temp_to_output(
            tmp_wav,
            dest,
            output_format=norm_fmt,
            cancel_event=cancel_event,
        )
        size_bytes = final_path.stat().st_size if final_path.exists() else 0
        if size_bytes <= 0:
            raise RuntimeError("최종 오디오 파일 저장 결과가 비어 있습니다.")
        duration_sec = round(total_frames / float(sr_out), 3)
        finalized_ok = True

        if store is not None:
            checkpoint_cleaned = store.cleanup()

        _emit_progress(
            stage="done",
            completed=total_chunks,
            active_chunk=total_chunks,
            eta_sec=0.0,
        )

        return {
            "output_path": str(final_path),
            "format": actual_fmt,
            "duration_sec": duration_sec,
            "chunk_count": total_chunks,
            "engine_used": engine_used or "TTS",
            "size_bytes": size_bytes,
            "sample_rate": sr_out,
            "fallback_to_wav": fallback_wav,
            "notice": notice,
            "resumed_chunks": resumed_count,
            "synthesized_chunks": synthesized_this_run,
            "reconnect_recoveries": reconnect_recoveries,
            "checkpoint_cleaned": checkpoint_cleaned,
        }
    except SynthesisCancelledError:
        if store is not None and ((not preserve_checkpoint_on_cancel) or completed_count == 0):
            store.cleanup()
        raise
    finally:
        if direct_wf is not None:
            try:
                direct_wf.close()
            except Exception:
                pass
        _safe_unlink(tmp_wav)
        if store is not None and not finalized_ok and completed_count == 0:
            store.cleanup()


# ---------------------------------------------------------------------------
# 3c. Multi-Character Script Bridge & Turn/Scene Builders
# ---------------------------------------------------------------------------

_FALLBACK_SPEAKER_COLON_RE = re.compile(r"^([^\[\]\r\n:：]{1,36}?)[ \t]*[:：][ \t]*(.*)$")
_FALLBACK_SPEAKER_BRACKET_RE = re.compile(r"^[【「]([^【】「」\[\]\r\n]{1,36})[】」][ \t]*(.*)$")


class _FallbackDialogueTurn:
    def __init__(
        self,
        speaker_label: str,
        text: str,
        char_id: str | None = None,
        line_number: int = 1,
        paragraph_break_before: bool = False,
    ) -> None:
        self.speaker_label = speaker_label
        self.text = text
        self.char_id = char_id
        self.line_number = line_number
        self.paragraph_break_before = paragraph_break_before


class _FallbackParsedMultiCharScript:
    def __init__(
        self,
        turns: list[Any],
        speakers: list[str],
        speaker_to_char_id: dict[str, str | None],
        unmatched_speakers: list[str],
    ) -> None:
        self.turns = turns
        self.speakers = speakers
        self.speaker_to_char_id = speaker_to_char_id
        self.unmatched_speakers = unmatched_speakers


class _FallbackMultiSpeakerScene:
    def __init__(
        self,
        scene_index: int,
        speaker_char_ids: list[str],
        speaker_labels: list[str],
        drama3_text: str,
        turns: list[Any],
        paragraph_break_before: bool = False,
    ) -> None:
        self.scene_index = scene_index
        self.speaker_char_ids = speaker_char_ids
        self.speaker_labels = speaker_labels
        self.drama3_text = drama3_text
        self.turns = turns
        self.paragraph_break_before = paragraph_break_before


def _fallback_match_speaker_to_char_id(
    label: str,
    characters: Sequence[dict[str, Any]],
    explicit_mapping: dict[str, str] | None = None,
) -> str | None:
    clean = str(label or "").strip()
    if not clean:
        return None
    if isinstance(explicit_mapping, dict):
        if clean in explicit_mapping:
            v = str(explicit_mapping[clean] or "").strip()
            return v or None
        low_clean = clean.lower()
        for k, v in explicit_mapping.items():
            if str(k).strip().lower() == low_clean:
                vv = str(v or "").strip()
                return vv or None
    norm = re.sub(r"[\s·._-]+", "", clean).lower()
    if not norm:
        return None
    # Pass 1: exact id / name_kr / name_jp
    for c in characters:
        cid = str(c.get("id") or "").strip()
        for cand in (cid, c.get("name_kr"), c.get("name_jp"), c.get("ruby_jp")):
            s = re.sub(r"[\s·._-]+", "", str(cand or "")).lower()
            if s and s == norm:
                return cid or None
    # Pass 2: given-name token or suffix (e.g. "하야세 유우카" -> "유우카")
    for c in characters:
        cid = str(c.get("id") or "").strip()
        for cand in (c.get("name_kr"), c.get("name_jp")):
            raw_c = str(cand or "").strip()
            if not raw_c:
                continue
            tokens = [t.lower() for t in re.split(r"[\s·._-]+", raw_c) if t]
            if norm in tokens or (len(norm) >= 2 and raw_c.replace(" ", "").lower().endswith(norm)):
                return cid or None
    return None


def _fallback_parse_multicharacter_script(
    raw_text: str,
    *,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    explicit_mapping: dict[str, str] | None = None,
) -> _FallbackParsedMultiCharScript:
    char_list = _normalize_character_list(characters)
    lines = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    turns: list[_FallbackDialogueTurn] = []
    speakers: list[str] = []
    pending_break = False

    for line_no, raw_ln in enumerate(lines, start=1):
        ln = raw_ln.strip()
        if not ln:
            if turns:
                pending_break = True
            continue
        spk_label = ""
        body = ""
        # Never misclassify inline acting tags like `[웃으며] 안녕!` as a speaker
        if not ln.startswith("["):
            m_br = _FALLBACK_SPEAKER_BRACKET_RE.match(ln)
            if m_br is not None:
                spk_label = m_br.group(1).strip()
                body = m_br.group(2).strip()
            else:
                m_col = _FALLBACK_SPEAKER_COLON_RE.match(ln)
                if m_col is not None:
                    cand = m_col.group(1).strip()
                    if cand and not cand.startswith(("http", "https", "<")) and len(cand) <= 32:
                        spk_label = cand
                        body = m_col.group(2).strip()

        if spk_label:
            if spk_label not in speakers:
                speakers.append(spk_label)
            turns.append(
                _FallbackDialogueTurn(
                    speaker_label=spk_label,
                    text=body,
                    char_id=None,
                    line_number=line_no,
                    paragraph_break_before=pending_break,
                )
            )
            pending_break = False
        elif turns:
            sep = "\n" if pending_break else " "
            prev = turns[-1]
            prev.text = f"{prev.text}{sep}{ln}".strip() if prev.text else ln
            pending_break = False
        else:
            default_spk = "화자"
            if default_spk not in speakers:
                speakers.append(default_spk)
            turns.append(
                _FallbackDialogueTurn(
                    speaker_label=default_spk,
                    text=ln,
                    char_id=None,
                    line_number=line_no,
                    paragraph_break_before=False,
                )
            )

    # Filter out turns with no spoken content
    turns = [t for t in turns if t.text.strip() and _spoken_length(t.text) > 0]
    active_speakers: list[str] = []
    for t in turns:
        if t.speaker_label not in active_speakers:
            active_speakers.append(t.speaker_label)

    spk_map: dict[str, str | None] = {}
    unmatched: list[str] = []
    for spk in active_speakers:
        cid = _fallback_match_speaker_to_char_id(spk, char_list, explicit_mapping=explicit_mapping)
        spk_map[spk] = cid
        if not cid:
            unmatched.append(spk)
    for t in turns:
        t.char_id = spk_map.get(t.speaker_label)

    return _FallbackParsedMultiCharScript(
        turns=turns,
        speakers=active_speakers,
        speaker_to_char_id=spk_map,
        unmatched_speakers=unmatched,
    )


def parse_multicharacter_script_safe(
    raw_text: str,
    *,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    explicit_mapping: dict[str, str] | None = None,
) -> Any:
    """Parse multi-character script via `script_persona_adapter.parse_multicharacter_script` with safe fallback."""
    mod = _get_persona_adapter_module()
    fn = getattr(mod, "parse_multicharacter_script", None) if mod is not None else None
    if callable(fn):
        try:
            return fn(raw_text, characters=characters, explicit_mapping=explicit_mapping)
        except Exception:
            pass
    return _fallback_parse_multicharacter_script(
        raw_text,
        characters=characters,
        explicit_mapping=explicit_mapping,
    )


def _fallback_split_multicharacter_scenes(
    turns: Sequence[Any],
    speaker_to_char_id: dict[str, str],
    *,
    max_scene_chars: int = 480,
    max_turns_per_scene: int = 8,
    max_speakers_per_scene: int = 8,
) -> list[_FallbackMultiSpeakerScene]:
    expanded: list[Any] = []
    for t in turns:
        spk = str(getattr(t, "speaker_label", "") or "")
        txt = str(getattr(t, "text", "") or "").strip()
        if not txt or _spoken_length(txt) == 0:
            continue
        cid = speaker_to_char_id.get(spk) or getattr(t, "char_id", None)
        if not cid:
            continue
        p_break = bool(getattr(t, "paragraph_break_before", False))
        if _spoken_length(txt) > max_scene_chars:
            sub = split_text_for_voice_reading(txt, max_chars=max_scene_chars, min_chars=min(40, max_scene_chars // 3))
            for si, (stxt, _is_p) in enumerate(sub):
                expanded.append(
                    _FallbackDialogueTurn(
                        speaker_label=spk,
                        text=stxt,
                        char_id=str(cid),
                        line_number=int(getattr(t, "line_number", 1)),
                        paragraph_break_before=(p_break if si == 0 else False),
                    )
                )
        else:
            expanded.append(
                _FallbackDialogueTurn(
                    speaker_label=spk,
                    text=txt,
                    char_id=str(cid),
                    line_number=int(getattr(t, "line_number", 1)),
                    paragraph_break_before=p_break,
                )
            )

    scenes: list[_FallbackMultiSpeakerScene] = []
    cur_turns: list[Any] = []
    cur_char_ids: list[str] = []
    cur_labels: list[str] = []
    cur_chars_len = 0
    cur_para_before = False

    def _flush() -> None:
        nonlocal cur_turns, cur_char_ids, cur_labels, cur_chars_len, cur_para_before
        if not cur_turns:
            return
        slot_by_cid = {cid: idx for idx, cid in enumerate(cur_char_ids)}
        lines_out = [
            f"<|speaker:{slot_by_cid[str(t.char_id)]}|>{str(t.text).strip()}"
            for t in cur_turns
        ]
        scenes.append(
            _FallbackMultiSpeakerScene(
                scene_index=len(scenes),
                speaker_char_ids=list(cur_char_ids),
                speaker_labels=list(cur_labels),
                drama3_text="\n".join(lines_out),
                turns=list(cur_turns),
                paragraph_break_before=cur_para_before,
            )
        )
        cur_turns = []
        cur_char_ids = []
        cur_labels = []
        cur_chars_len = 0
        cur_para_before = False

    for t in expanded:
        cid = str(t.char_id)
        t_len = _spoken_length(t.text)
        would_add_spk = cid not in cur_char_ids
        if cur_turns and (
            len(cur_turns) >= max_turns_per_scene
            or (cur_chars_len + t_len > max_scene_chars)
            or (would_add_spk and len(cur_char_ids) >= max_speakers_per_scene)
        ):
            _flush()
        if not cur_turns:
            cur_para_before = bool(t.paragraph_break_before)
        if cid not in cur_char_ids:
            cur_char_ids.append(cid)
            cur_labels.append(str(t.speaker_label))
        cur_turns.append(t)
        cur_chars_len += t_len

    _flush()
    return scenes


def split_multicharacter_scenes_safe(
    turns: Sequence[Any],
    speaker_to_char_id: dict[str, str],
    *,
    max_scene_chars: int = 480,
    max_turns_per_scene: int = 8,
    max_speakers_per_scene: int = 8,
) -> list[Any]:
    """Split mapped multi-character turns into Drama 3 `<|speaker:N|>` scenes via adapter with safe fallback."""
    mod = _get_persona_adapter_module()
    fn = getattr(mod, "split_multicharacter_scenes", None) if mod is not None else None
    if callable(fn):
        try:
            return list(
                fn(
                    turns,
                    speaker_to_char_id,
                    max_scene_chars=max_scene_chars,
                    max_turns_per_scene=max_turns_per_scene,
                    max_speakers_per_scene=max_speakers_per_scene,
                )
            )
        except Exception:
            pass
    return _fallback_split_multicharacter_scenes(
        turns,
        speaker_to_char_id,
        max_scene_chars=max_scene_chars,
        max_turns_per_scene=max_turns_per_scene,
        max_speakers_per_scene=max_speakers_per_scene,
    )


def build_multicharacter_turn_chunks(
    turns: Sequence[Any],
    speaker_to_char_id: dict[str, str],
    char_by_id: dict[str, dict[str, Any]],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[dict[str, Any]]:
    """Expand mapped multi-character turns into per-speaker chunks for S2-Pro / Fish Audio stitching."""
    valid_turns: list[tuple[Any, str, dict[str, Any]]] = []
    for t in turns:
        spk = str(getattr(t, "speaker_label", "") or "")
        txt = str(getattr(t, "text", "") or "").strip()
        if not txt or _spoken_length(txt) == 0:
            continue
        cid = str(speaker_to_char_id.get(spk) or getattr(t, "char_id", "") or "").strip()
        if not cid or cid not in char_by_id:
            continue
        valid_turns.append((t, cid, char_by_id[cid]))

    out: list[dict[str, Any]] = []
    n_turns = len(valid_turns)
    for k, (turn, cid, cdata) in enumerate(valid_turns):
        spk = str(getattr(turn, "speaker_label", "") or "")
        txt = str(getattr(turn, "text", "") or "").strip()
        next_has_para = (k + 1 < n_turns) and bool(getattr(valid_turns[k + 1][0], "paragraph_break_before", False))
        sub_chunks = split_text_for_voice_reading(txt, max_chars=max_chars, min_chars=min_chars)
        if not sub_chunks:
            continue
        for j, (sub_txt, sub_is_para) in enumerate(sub_chunks):
            is_last_sub = j == len(sub_chunks) - 1
            if is_last_sub:
                is_para_end = (k == n_turns - 1) or next_has_para
            else:
                is_para_end = bool(sub_is_para)
            out.append(
                {
                    "text": sub_txt,
                    "is_paragraph_end": is_para_end,
                    "char_id": cid,
                    "char_data": dict(cdata),
                    "speaker_label": spk,
                    "same_speaker_next": False,
                }
            )
    for i in range(len(out) - 1):
        out[i]["same_speaker_next"] = (
            (not bool(out[i]["is_paragraph_end"]))
            and (out[i]["char_id"] == out[i + 1]["char_id"])
        )
    return out


def compute_cast_signature(speaker_to_char_id: dict[str, str | None]) -> str:
    """Compute a deterministic cast/speaker-mapping signature for checkpoint fingerprinting."""
    if not isinstance(speaker_to_char_id, dict):
        return ""
    pairs = [
        f"{str(k).strip()}={str(v or '').strip()}"
        for k, v in sorted(speaker_to_char_id.items(), key=lambda kv: str(kv[0]).strip())
        if str(k).strip()
    ]
    return "|".join(pairs)


def find_speaker_prefix_spans(text: str) -> list[tuple[int, int]]:
    """Find character offset spans `(start, end)` of speaker prefixes (`유우카:`, `【유우카】`) at line starts."""
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in str(text or "").splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        lead = len(line) - len(stripped)
        if stripped and not stripped.startswith("["):
            m_br = _FALLBACK_SPEAKER_BRACKET_RE.match(stripped)
            if m_br is not None:
                end_col = m_br.end(1) + 1  # include closing 】 or 」
                spans.append((offset + lead, offset + lead + end_col))
            else:
                m_col = _FALLBACK_SPEAKER_COLON_RE.match(stripped)
                if m_col is not None:
                    cand = m_col.group(1).strip()
                    if cand and not cand.startswith(("http", "https", "<")) and len(cand) <= 32:
                        colon_pos = stripped.find(":")
                        fw_pos = stripped.find("：")
                        if colon_pos == -1 or (fw_pos != -1 and fw_pos < colon_pos):
                            colon_pos = fw_pos
                        if colon_pos > 0:
                            spans.append((offset + lead, offset + lead + colon_pos + 1))
        offset += len(line)
    return spans


# ---------------------------------------------------------------------------
# Safe Local Folder Reveal & Audio Preview Loader
# ---------------------------------------------------------------------------

def _safe_explorer_exe() -> Path:
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return sys_root / "explorer.exe"


def _reveal_output_file(target_file: Path) -> bool:
    """Safely reveal `target_file` in Windows Explorer (or open parent directory)."""
    try:
        if not target_file.exists() or target_file.is_symlink():
            return False
        resolved = target_file.resolve()
        s_path = str(resolved)
        if '"' in s_path or any(ord(ch) < 32 for ch in s_path):
            return False

        if os.name == "nt":
            explorer = _safe_explorer_exe()
            if explorer.is_file() and resolved.is_file():
                subprocess.Popen([str(explorer), f'/select,"{s_path}"'], shell=False)
                return True
            target_dir = resolved if resolved.is_dir() else resolved.parent
            if target_dir.is_dir():
                if hasattr(os, "startfile"):
                    os.startfile(str(target_dir), "explore")  # type: ignore[attr-defined]
                    return True
                if explorer.is_file():
                    subprocess.Popen([str(explorer), str(target_dir)], shell=False)
                    return True
            return False

        # Non-Windows fallback
        opener = shutil.which("xdg-open") or shutil.which("open")
        if opener:
            target_dir = resolved if resolved.is_dir() else resolved.parent
            subprocess.Popen([opener, str(target_dir)], shell=False)
            return True
        return False
    except Exception:
        return False


def _load_audio_for_preview(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV (via stdlib `wave`) or MP3/WAV (via `soundfile`) as 1D float32 mono."""
    ext = path.suffix.lower()
    if ext == ".wav":
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"지원하지 않는 WAV 샘플 폭입니다: {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1, dtype=np.float32)
        return arr, int(sr)

    import soundfile as sf  # Lazy import so module stays lightweight

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return _to_mono_f32(data), int(sr)


# ---------------------------------------------------------------------------
# 3b. Multi-Script Batch Queue Model & Pure Formatting/Path Helpers
# ---------------------------------------------------------------------------

BATCH_STATUS_LABELS: dict[str, str] = {
    "pending": "⏳ 대기",
    "adapting": "✨ 각색 중",
    "adapted": "📝 각색 완료",
    "verifying": "🔍 검증 중",
    "verified": "🔍 검증 완료",
    "synthesizing": "🎙️ 녹음 중",
    "done": "✅ 완료",
    "error": "❌ 실패",
    "cancelled": "⏹️ 중지됨",
}

_PERSONA_SHORT_LABELS: dict[str, str] = {
    "official": "공식",
    "fanon_optimal_blend": "2차최적",
    "fanon_pure_love": "순애",
    "fanon_spicy_meme": "개그밈",
}

_INFO_RETENTION_SHORT_LABELS: dict[str, str] = {
    "preserve_all": "정보보존",
    "keep_core": "핵심유지",
}

_DIALOGUE_STYLE_SHORT_LABELS: dict[str, str] = {
    "tutor_1on1": "1:1과외",
    "lecture": "강의형",
    "conversational": "대화형",
    "immersive": "과몰입",
}

_EXPLANATION_DEPTH_SHORT_LABELS: dict[str, str] = {
    "active": "풀이적극",
    "moderate": "풀이보통",
    "minimal": "풀이최소",
}


@dataclass
class BatchScriptItem:
    """Self-contained per-script configuration and state for multi-file batch reading."""

    item_id: str
    title: str
    source_path: str = ""
    source_filename: str = ""
    text: str = ""
    original_text_backup: str | None = None

    # Per-script adaptation settings
    adapt_enabled: bool = True
    is_adapted: bool = False
    is_verified: bool = False
    pre_verify_text_backup: str | None = None
    last_verify_summary: str = ""
    gemini_model_code: str = ""
    thinking_level_code: str = "xhigh"
    persona_variant_code: str = "fanon_pure_love"
    info_retention_code: str = DEFAULT_INFO_RETENTION
    dialogue_style_code: str = DEFAULT_DIALOGUE_STYLE
    explanation_depth_code: str = DEFAULT_EXPLANATION_DEPTH
    custom_instruction: str = ""
    apply_trait_weights: bool = True
    revision: int = 0

    # Per-script character / mode settings
    script_mode: str = "single"
    char_id: str = ""
    cast_ids: list[str] = field(default_factory=list)
    speaker_mapping_overrides: dict[str, str] = field(default_factory=dict)
    speaker_explicit_unmapped: set[str] = field(default_factory=set)

    # Per-script reading settings
    language_code: str = "ko"
    reading_style_code: str = "auto"
    speed: float = 1.00
    sentence_pause_sec: float = DEFAULT_SENTENCE_PAUSE_SEC
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC

    # Runtime execution status & outputs
    status: str = "pending"
    status_detail: str = ""
    output_path: str = ""
    paused_checkpoint_save_path: str = ""

    def clone(self) -> BatchScriptItem:
        """Return a deep snapshot safe to pass to background worker threads."""
        return BatchScriptItem(
            item_id=str(self.item_id),
            title=str(self.title),
            source_path=str(self.source_path),
            source_filename=str(self.source_filename),
            text=str(self.text),
            original_text_backup=(
                None if self.original_text_backup is None else str(self.original_text_backup)
            ),
            adapt_enabled=bool(self.adapt_enabled),
            is_adapted=bool(self.is_adapted),
            is_verified=bool(self.is_verified),
            pre_verify_text_backup=(
                None if self.pre_verify_text_backup is None else str(self.pre_verify_text_backup)
            ),
            last_verify_summary=str(self.last_verify_summary),
            gemini_model_code=str(self.gemini_model_code),
            thinking_level_code=str(self.thinking_level_code),
            persona_variant_code=str(self.persona_variant_code),
            info_retention_code=str(self.info_retention_code),
            dialogue_style_code=str(self.dialogue_style_code),
            explanation_depth_code=str(self.explanation_depth_code),
            custom_instruction=str(self.custom_instruction),
            apply_trait_weights=bool(self.apply_trait_weights),
            revision=int(self.revision),
            script_mode=("multi" if str(self.script_mode).strip().lower() == "multi" else "single"),
            char_id=str(self.char_id),
            cast_ids=[str(c) for c in self.cast_ids],
            speaker_mapping_overrides={str(k): str(v) for k, v in self.speaker_mapping_overrides.items()},
            speaker_explicit_unmapped={str(s) for s in self.speaker_explicit_unmapped},
            language_code=str(self.language_code),
            reading_style_code=str(self.reading_style_code),
            speed=float(self.speed),
            sentence_pause_sec=float(self.sentence_pause_sec),
            paragraph_pause_sec=float(self.paragraph_pause_sec),
            status=str(self.status),
            status_detail=str(self.status_detail),
            output_path=str(self.output_path),
            paused_checkpoint_save_path=str(self.paused_checkpoint_save_path),
        )


def _short_char_display_name(char_data: dict[str, Any] | None, fallback: str = "") -> str:
    if isinstance(char_data, dict):
        raw = str(char_data.get("name_kr") or char_data.get("name_jp") or char_data.get("id") or "").strip()
        if raw:
            return raw
    return str(fallback or "미지정")


def format_batch_item_character_summary(
    item: BatchScriptItem,
    char_id_to_char: dict[str, dict[str, Any]],
) -> str:
    """Format a compact character/cast badge for a batch queue table row."""
    if item.script_mode == "multi":
        names: list[str] = []
        for cid in item.cast_ids:
            if cid in char_id_to_char:
                nm = _short_char_display_name(char_id_to_char[cid], cid)
                short_nm = nm.split()[-1] if " " in nm else nm
                if short_nm not in names:
                    names.append(short_nm)
        if not names:
            for cid in item.speaker_mapping_overrides.values():
                if cid in char_id_to_char:
                    nm = _short_char_display_name(char_id_to_char[cid], cid)
                    short_nm = nm.split()[-1] if " " in nm else nm
                    if short_nm not in names:
                        names.append(short_nm)
        if not names:
            return "🎭 다중 (출연진 미선택)"
        if len(names) <= 2:
            return f"🎭 {', '.join(names)}"
        return f"🎭 {names[0]}, {names[1]} 외 {len(names) - 2}명"
    cdata = char_id_to_char.get(item.char_id)
    if cdata is not None:
        return f"👤 {_short_char_display_name(cdata, item.char_id)}"
    return "👤 (캐릭터 미선택)"


def format_batch_item_adapt_summary(item: BatchScriptItem) -> str:
    """Format a compact per-script adaptation badge for a batch queue table row."""
    if not item.adapt_enabled:
        return "원문 그대로" if not item.is_adapted else ("각색·검증됨 (재각색 끔)" if item.is_verified else "각색됨 (재각색 끔)")
    p_lbl = _PERSONA_SHORT_LABELS.get(item.persona_variant_code, item.persona_variant_code or "순애")
    r_lbl = _INFO_RETENTION_SHORT_LABELS.get(item.info_retention_code, item.info_retention_code or "핵심유지")
    s_lbl = _DIALOGUE_STYLE_SHORT_LABELS.get(item.dialogue_style_code, item.dialogue_style_code or "1:1과외")
    d_lbl = _EXPLANATION_DEPTH_SHORT_LABELS.get(
        item.explanation_depth_code,
        item.explanation_depth_code or _EXPLANATION_DEPTH_SHORT_LABELS[DEFAULT_EXPLANATION_DEPTH],
    )
    note = " +지시" if str(item.custom_instruction or "").strip() else ""
    if item.is_adapted and item.is_verified:
        prefix = "✓🔍"
    elif item.is_adapted:
        prefix = "✓"
    else:
        prefix = "✨"
    return f"{prefix} {p_lbl}·{r_lbl}·{s_lbl}·{d_lbl}{note}"


def format_batch_item_status_label(item: BatchScriptItem) -> str:
    """Format the queue row status column text."""
    return BATCH_STATUS_LABELS.get(str(item.status or "pending"), "⏳ 대기")


def resolve_batch_output_path(
    output_dir: str | Path,
    item: BatchScriptItem,
    *,
    char_id_to_char: dict[str, dict[str, Any]],
    output_format: str = "wav",
    used_chars: Sequence[dict[str, Any]] | None = None,
    reserved_paths: set[str] | None = None,
) -> Path:
    """
    Build a collision-safe output audio path inside `output_dir` for a batch item.

    If `item.paused_checkpoint_save_path` points to a non-existent unfinished file
    inside the same `output_dir` (and is not already reserved by another item in this run),
    reuse that exact path so disk checkpoint resume matches its job fingerprint seamlessly.
    """
    out_dir = Path(output_dir)
    fmt = _normalize_output_format(output_format)
    reserved = reserved_paths if reserved_paths is not None else set()

    if item.paused_checkpoint_save_path:
        try:
            prev = Path(item.paused_checkpoint_save_path)
            if (
                prev.parent.resolve() == out_dir.resolve()
                and prev.suffix.lower().lstrip(".") == fmt
                and not prev.exists()
            ):
                key = str(prev.resolve()).lower()
                if key not in reserved:
                    reserved.add(key)
                    return prev
        except Exception:
            pass

    source_hint = item.source_filename or item.title
    if item.script_mode == "multi":
        chars_for_name: list[dict[str, Any]] = []
        if used_chars:
            chars_for_name = [dict(c) for c in used_chars if isinstance(c, dict)]
        else:
            for cid in item.cast_ids:
                if cid in char_id_to_char:
                    chars_for_name.append(char_id_to_char[cid])
            if not chars_for_name:
                for cid in item.speaker_mapping_overrides.values():
                    if cid in char_id_to_char:
                        chars_for_name.append(char_id_to_char[cid])
        base_name = build_multicharacter_default_output_filename(chars_for_name, source_hint, fmt)
    else:
        cdata = char_id_to_char.get(item.char_id)
        base_name = build_default_output_filename(cdata, source_hint, fmt)

    candidate = out_dir / base_name
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 2
    while True:
        try:
            key = str(candidate.resolve()).lower()
        except Exception:
            key = str(candidate).lower()
        if (not candidate.exists()) and (key not in reserved):
            reserved.add(key)
            return candidate
        candidate = out_dir / f"{stem}_{counter}{suffix}"
        counter += 1


# ---------------------------------------------------------------------------
# 4. Beginner-Friendly, Thread-Safe MomoTalk Tkinter Dialog
# ---------------------------------------------------------------------------

def _normalize_character_list(raw_characters: Any) -> list[dict[str, Any]]:
    """Accept either `dict[cid, dict]` (real AruFishBridgeApp) or `list[dict]` cleanly."""
    items: list[dict[str, Any]] = []
    if isinstance(raw_characters, dict):
        for cid, data in raw_characters.items():
            if not isinstance(data, dict):
                continue
            entry = dict(data)
            if not entry.get("id"):
                entry["id"] = str(cid)
            items.append(entry)
    elif isinstance(raw_characters, (list, tuple)):
        for idx, data in enumerate(raw_characters):
            if not isinstance(data, dict):
                continue
            entry = dict(data)
            if not entry.get("id"):
                entry["id"] = f"char_{idx}"
            items.append(entry)

    items.sort(
        key=lambda c: (
            str(c.get("name_kr") or c.get("name_jp") or c.get("id") or "").lower(),
            str(c.get("id") or "").lower(),
        )
    )
    return items


def _format_character_label(char_data: dict[str, Any]) -> str:
    cid = str(char_data.get("id") or "").strip()
    name_kr = str(char_data.get("name_kr") or "").strip()
    name_jp = str(char_data.get("name_jp") or "").strip()
    school = str(char_data.get("school") or "").strip()

    primary = name_kr or name_jp or cid or "캐릭터"
    if name_kr and name_jp and name_jp != name_kr:
        base = f"{name_kr} ({name_jp})"
    else:
        base = primary
    if school:
        return f"{base} · {school}"
    if cid and cid not in base:
        return f"{base} [{cid}]"
    return base


