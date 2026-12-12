"""
Blue Archive All-Characters (196 Personas) — Real-Time Gemini × Fish Audio Bridge
--------------------------------------------------------------------------------
Architecture (PC Direct Execution):
  - Mode 1 (PC Direct): PC Microphone (Continuous VAD + faster-whisper STT)
    -> Gemini / Claude / ChatGPT (Browser or Official API)
    -> Fish Audio Streaming TTS ('s3-pro' / 's3-pro-free' / Colab S2-Pro, 44.1kHz 16-bit PCM)
    -> Real PC Headphones / Speakers + Real-time JP/KR Subtitles
Supports all 196 Blue Archive characters (151 Playable + 45 Named NPCs) with 100% Japanese Persona Prompts,
per-character Fish Audio voice memory, and 1-click Steam .molru studio reference WAV extraction!
"""

from __future__ import annotations

import atexit
import base64
import ctypes
import datetime
import gc
import importlib
import inspect
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from math import ceil, gcd
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import unquote, urlparse
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.common import (
    normalize_quant_label as _shared_normalize_quant_label,
    redact_secrets_safe as _redact_secrets,
    validate_fish_api_url as _validate_fish_api_url,
)


def _ensure_project_venv_or_relaunch() -> None:
    """If double-clicked directly in Explorer (invoking global Python without .venv packages),
    transparently re-spawn using the project's .venv\\Scripts\\pythonw.exe and exit."""
    if os.environ.get("BA_VENV_BOOTSTRAPPED") == "1":
        return
    venv_dir = ROOT_DIR / ".venv"
    venv_pythonw = venv_dir / "Scripts" / "pythonw.exe"
    venv_python = venv_dir / "Scripts" / "python.exe"
    if not venv_dir.exists() or venv_dir.is_symlink():
        return
    try:
        venv_res = venv_dir.resolve()
        in_venv = Path(sys.prefix).resolve() == venv_res
    except Exception:
        return
    if not in_venv:
        target_exe = venv_pythonw if venv_pythonw.exists() else venv_python
        try:
            script_res = Path(__file__).resolve()
            exe_res = target_exe.resolve()
            if (
                not target_exe.is_file()
                or target_exe.is_symlink()
                or not exe_res.is_relative_to(venv_res)
                or not script_res.is_relative_to(ROOT_DIR.resolve())
            ):
                return
        except OSError:
            return
        env = os.environ.copy()
        for bad_var in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"):
            env.pop(bad_var, None)
        env["PYTHONNOUSERSITE"] = "1"
        env["BA_VENV_BOOTSTRAPPED"] = "1"
        si = None
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 1  # SW_SHOWNORMAL
        try:
            subprocess.Popen(
                [str(exe_res), str(script_res), *sys.argv[1:]],
                cwd=str(ROOT_DIR),
                env=env,
                startupinfo=si,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        except OSError:
            return
        raise SystemExit(0)


def _report_fatal_startup_error(title: str, err_text: str) -> None:
    safe_title = _redact_secrets(title)
    safe_err = _redact_secrets(err_text)
    try:
        from src.utils.app_paths import get_logs_dir

        crash_log = get_logs_dir() / "bridge_crash.log"
        crash_log.parent.mkdir(parents=True, exist_ok=True)
        if not crash_log.is_symlink():
            with open(crash_log, "a", encoding="utf-8") as f:
                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {safe_title}\n{safe_err}\n")
    except Exception:
        pass
    try:
        ctypes.windll.user32.MessageBoxW(0, safe_err[:1800], safe_title, 0x10)
    except Exception:
        pass


_ensure_project_venv_or_relaunch()

_NVIDIA_SITE = ROOT_DIR / ".venv" / "Lib" / "site-packages" / "nvidia"
_CUDA_DLL_LOCK = threading.Lock()
_CUDA_DLL_READY = False


def _ensure_cuda_dll_paths() -> None:
    """Inject verified project-venv CUDA (cuBLAS / cuDNN) DLL directories lazily right before loading faster_whisper."""
    global _CUDA_DLL_READY
    if _CUDA_DLL_READY:
        return
    with _CUDA_DLL_LOCK:
        if _CUDA_DLL_READY:
            return
        try:
            venv_res = (ROOT_DIR / ".venv").resolve()
            nv_res = _NVIDIA_SITE.resolve()
            if _NVIDIA_SITE.is_dir() and not _NVIDIA_SITE.is_symlink() and nv_res.is_relative_to(venv_res):
                for _bin_dir in _NVIDIA_SITE.glob("*/bin"):
                    if not _bin_dir.is_dir() or _bin_dir.is_symlink():
                        continue
                    _bin_res = _bin_dir.resolve()
                    if not _bin_res.is_relative_to(nv_res):
                        continue
                    _p = str(_bin_res)
                    os.environ["PATH"] = _p + ";" + os.environ.get("PATH", "")
                    if hasattr(os, "add_dll_directory"):
                        try:
                            os.add_dll_directory(_p)
                        except Exception:
                            pass
        except OSError:
            pass
        _CUDA_DLL_READY = True


def _can_load_windows_dll(dll_name: str) -> bool:
    """Safely check whether a required Windows DLL can be loaded without CWD DLL planting."""
    if os.name != "nt":
        return True
    try:
        ctypes.WinDLL(dll_name)
        return True
    except OSError:
        pass
    try:
        cwd_resolved = Path.cwd().resolve()
    except OSError:
        cwd_resolved = None
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        raw = entry.strip().strip('"')
        if not raw or raw in (".", ".."):
            continue
        try:
            dir_res = Path(raw).resolve()
            if cwd_resolved is not None and dir_res == cwd_resolved:
                continue
            cand = dir_res / dll_name
            if cand.is_file() and not cand.is_symlink():
                ctypes.WinDLL(str(cand))
                return True
        except OSError:
            continue
    return False


def _has_usable_cuda_runtime() -> tuple[bool, str]:
    """
    Verify CUDA 12 runtime DLLs required by CTranslate2 (`cublas64_12.dll` + cuDNN 9)
    before attempting CUDA Whisper initialization.
    Prevents a CTranslate2 4.x native deadlock when `get_cuda_device_count() > 0`
    via display driver alone (`nvcuda.dll`) while CUDA runtime packages are absent.
    """
    if os.name != "nt":
        return True, ""
    if not _can_load_windows_dll("cublas64_12.dll"):
        return False, "cublas64_12.dll"
    if not (_can_load_windows_dll("cudnn_ops64_9.dll") or _can_load_windows_dll("cudnn64_9.dll")):
        return False, "cudnn_ops64_9.dll"
    return True, ""


def _is_fatal_cuda_runtime_error(exc: Exception) -> bool:
    """Return True if a CUDA Whisper load/warmup error indicates missing DLLs or broken CUDA runtime."""
    msg = str(exc or "").lower()
    if "out of memory" in msg or "oom" in msg:
        return False
    return any(
        tok in msg
        for tok in (
            "cublas",
            "cudnn",
            "cudart",
            "nvrtc",
            "is not found or cannot be loaded",
            "cannot open shared object",
            "driver version is insufficient",
            "no kernel image",
            "cuda error",
        )
    )


try:
    import httpx
    import msgpack
    import numpy as np
    import pyperclip
    import requests
    import sounddevice as sd

    from src.controller.companion_state_machine import (
        CompanionState,
        CompanionStateMachine,
    )
    from src.controller.fish_mcp_backend import (
        FishMcpAuthError,
        FishMcpBackend,
        FishMcpError,
        FishMcpQuotaError,
    )
    from src.utils.common import soft_limit_pcm_f32
    try:
        from src.controller import colab_s2pro_backend
        from src.controller.colab_s2pro_backend import (
            ColabS2ProAuthError,
            ColabS2ProBackend,
            ColabS2ProError,
            ColabS2ProUnavailableError,
            resolve_s2pro_streaming_params,
            sanitize_s2pro_open_weights_directing,
            split_s2pro_opening_clause,
            validate_colab_notebook_url,
            validate_colab_server_url,
        )
    except ImportError:
        colab_s2pro_backend = None  # type: ignore[assignment]
        ColabS2ProBackend = None  # type: ignore[assignment,misc]

        class ColabS2ProError(RuntimeError):  # type: ignore[no-redef]
            def __init__(
                self,
                message: str = "",
                *,
                error_kind: str = "error",
                status_code: int | None = None,
                reconnectable: bool = False,
                retryable: bool = False,
            ) -> None:
                super().__init__(message)
                self.error_kind = str(error_kind or "error")
                self.status_code = status_code
                self.reconnectable = bool(reconnectable)
                self.retryable = bool(retryable)

        class ColabS2ProAuthError(ColabS2ProError):  # type: ignore[no-redef]
            pass

        class ColabS2ProUnavailableError(ColabS2ProError):  # type: ignore[no-redef]
            pass

        def resolve_s2pro_streaming_params(speed_code: str, text_len: int = 0) -> tuple[int, int]:  # type: ignore[misc]
            return (160, 768)

        def sanitize_s2pro_open_weights_directing(text: str, *args: Any, **kwargs: Any) -> tuple[str, str, float, float, float]:  # type: ignore[misc]
            return (str(text or ""), "", 0.8, 0.8, 1.1)

        def split_s2pro_opening_clause(text: str) -> tuple[str, str]:  # type: ignore[misc]
            return (str(text or ""), "")

        def validate_colab_notebook_url(raw_url: str) -> str:  # type: ignore[misc]
            raise ValueError("Colab S2-Pro 로컬 확장 모듈이 설치되어 있지 않습니다.")

        def validate_colab_server_url(raw_url: str, *, resolve_dns: bool = True, fail_on_dns_error: bool = False) -> str:  # type: ignore[misc]
            raise ValueError("Colab S2-Pro 로컬 확장 모듈이 설치되어 있지 않습니다.")

    try:
        from src.controller import colab_drama3_backend  # type: ignore[import-not-found]
    except Exception:
        colab_drama3_backend = None  # type: ignore[assignment]
    from src.controller.tts_cache import TtsDiskCache, decode_audio_bytes_to_pcm
    from src.controller.signature_voice_clips import (
        ClauseSegment,
        DEFAULT_INTER_SEGMENT_GAP_SEC,
        DEFAULT_TTS_ACTIVE_RMS,
        SignatureVoiceClipManager,
        enhance_signature_tts_fallback,
        has_signature_specs,
        measure_active_speech_rms,
        normalize_signature_lang,
        split_clause_with_signature_clips,
    )
    from src.controller.gemini_connector import (
        AI_PROVIDER_LABELS,
        AI_PROVIDER_SHORT_NAMES,
        GEMINI_API_MODEL_LABELS,
        GEMINI_API_MODELS,
        GEMINI_BROWSER_MODEL_LABELS,
        GEMINI_BROWSER_MODELS,
        GEMINI_THINKING_LEVEL_LABELS,
        GEMINI_THINKING_LEVELS,
        IDLE_PING_TOKEN,
        JAPANESE_VOICE_OUTPUT_LOCK,
        KOREAN_VOICE_OUTPUT_LOCK,
        GeminiSessionManager,
        coerce_safe_api_model_id,
        extract_safe_api_model_id,
        extract_voice_tag_prefix,
        get_provider_api_models,
        get_provider_browser_models,
        get_provider_default_api_model,
        get_provider_default_browser_model,
        has_korean_script,
        normalize_ai_provider,
        pick_best_gemini_free_model,
        sanitize_japanese_tts_text,
        sanitize_korean_tts_text,
        split_legacy_browser_model,
        strip_voice_persona_tags,
    )
    from src.controller.jp_conversation_coach import build_jp_beginner_lover_coach_prompt
    from src.controller.ko_speech_profiles import (
        build_korean_voice_acting_guide,
        extract_ko_speech_profile,
    )
    try:
        from src.controller import script_persona_adapter as _script_persona_adapter_mod
        from src.controller.script_persona_adapter import (
            SAFE_COLAB_S2PRO_TAGS,
            adapt_script_for_character,
            apply_safe_tag_to_spoken_text,
            normalize_persona_variant as normalize_studio_persona_variant,
            parse_inline_acting_tags,
            resolve_acting_prosody_for_engine,
        )
    except ImportError:
        _script_persona_adapter_mod = None  # type: ignore[assignment]
        SAFE_COLAB_S2PRO_TAGS = ()  # type: ignore[assignment]

        def adapt_script_for_character(*args: Any, **kwargs: Any) -> str:  # type: ignore[misc]
            raise RuntimeError("대본 낭독 스튜디오(로컬 Pro 확장)가 설치되어 있지 않습니다.")

        def apply_safe_tag_to_spoken_text(spoken_text: str, *args: Any, **kwargs: Any) -> str:  # type: ignore[misc]
            return str(spoken_text or "")

        def normalize_studio_persona_variant(raw: Any) -> str:  # type: ignore[misc]
            return str(raw or "official").strip() or "official"

        def parse_inline_acting_tags(raw_text: str) -> tuple[str, list[str]]:  # type: ignore[misc]
            return str(raw_text or ""), []

        def resolve_acting_prosody_for_engine(*args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[misc]
            return {}
    from src.controller.local_mic_stt import (
        LocalMicSttEngine,
        list_microphone_labels,
    )
    from src.controller.memory_dialog import MemoryNoteDialog
    from src.controller.memory_manager import (
        MEMORY_TRACK_LABELS,
        MemoryManager,
        format_timestamp_safe,
        parse_memory_extraction_json,
        persona_variant_to_memory_track,
    )
    from src.controller import persona_enhancer as _persona_enhancer_mod
    from src.controller.persona_enhancer import (
        CHARACTER_DNA_HEADER_PREFIX,
        CHARACTER_DNA_HEADER_PREFIX_KO,
        build_character_dna_block,
        build_fanon_enhancement_block,
        build_korean_native_voice_prompt,
        build_per_turn_persona_anchor,
        compress_shared_voice_boilerplate,
        compute_variant_tts_prosody,
        get_llm_temperature_for_variant,
        get_variant_badge_info,
        has_character_dna_header,
    )
    from src.controller.proactive_lead_engine import (
        ProactiveWatchdog,
        _norm_dev_key,
        build_proactive_lead_prompt,
        contains_trigger_echo,
        ensure_trigger_wavs_cached,
        list_primary_output_labels,
        list_trigger_output_labels,
        match_device_label_by_name,
        pick_default_trigger_output,
    )
    from src.controller.settings_dialog import (
        BOOST_LABEL_TO_VAL,
        BOOST_PRESET_LABELS,
        ENABLE_ON_DEMAND_VOICE_UI,
        PERSONA_LABEL_TO_CODE,
        PERSONA_VARIANT_LABELS,
        PROACTIVE_TIMEOUT_LABELS,
        PROACTIVE_TIMEOUT_VALS,
        PROACTIVE_VOL_LABELS,
        PROACTIVE_VOL_VALS,
        SPEED_LABEL_TO_CODE,
        SPEED_MODE_LABELS,
        STT_LABEL_TO_CODE,
        STT_LANG_LABELS,
        WHISPER_LABEL_TO_CODE,
        WHISPER_MODEL_LABELS,
        SettingsDialog,
    )
    from src.extractor.ba_molru_extractor import (
        is_valid_ba_game_dir,
        resolve_ba_game_dir,
    )
    from src.extractor.ba_momotalk_assets import (
        MomoTalkAssetManager,
        MomoTalkCallAudioFX,
        RingbackStreamState,
    )
    from src.controller.subtitle_translator import (
        SUBTITLE_ENGINE_LABELS,
        SUBTITLE_ENGINES,
        SUBTITLE_MODES,
        SUBTITLE_MODE_LABELS,
        RealtimeSubtitleTranslator,
        SubtitleEntry,
        build_character_ko_style_guide,
        contains_japanese,
        get_subtitle_engine_choices,
        resolve_subtitle_engine_label,
    )
    from src.extractor.build_fish_reference import (
        DEFAULT_QUALITY_PROFILE,
        build_alt_voice_char_data,
        build_character_fish_reference,
        clear_steam_voice_availability_cache,
        select_upload_samples_with_transcript_lock,
    )
    from src.utils.app_paths import (
        get_browser_profile_dir,
        get_cache_dir,
        get_config_path,
        get_logs_dir,
        get_trigger_cache_dir,
        get_user_models_dir,
        load_user_config,
        migrate_legacy_workspace_data,
        save_user_config,
    )
    from src.utils.settings_recovery import (
        ConfigLoadReport,
        SettingsResetResult,
        extract_google_drive_id,
        is_virtual_loopback_mic_label,
        load_user_config_with_report,
        reset_browser_profile,
        reset_settings_to_defaults,
    )
    from src.utils.ui_scroll import (
        ScrollableFrame,
        attach_scrollable_mousewheel,
        bind_responsive_wrap,
        clamp_window_position,
        fit_window_to_screen,
        make_pinned_footer,
    )
    from src.controller.bridge_directing import (
        _RESAMPLE_POLY_FN,
        _resample_pcm_1d,
        StreamingPolyphaseResampler,
        _apply_micro_fade_1d,
        FISH_TTS_URL,
        FISH_MODEL_URL,
        FISH_PCM_SR,
        WHISPER_SR,
        FISH_MCP_FALLBACK_HTTP_STATUSES,
        MAX_TTS_STREAM_BYTES,
        MAX_HTTP_ERROR_BYTES,
        MAX_FISH_SEARCH_RESPONSE_BYTES,
        MAX_ZEROSHOT_WAV_BYTES,
        MAX_CHAR_CONFIG_BYTES,
        _ALLOWED_WHISPER_MODELS,
        _OUTPUT_VOLUME_MIN,
        _OUTPUT_VOLUME_MAX,
        _resolve_whisper_suppressed_tokens,
        _SAFE_ENTITY_ID_RE,
        _WIN_RESERVED_IDS,
        _FISH_HEX_STRICT_RE,
        _FISH_MODEL_PATH_RE,
        _ALLOWED_FISH_HOSTS,
        is_safe_entity_id,
        is_valid_fish_model_id,
        _is_screen_vision_available,
        is_screen_vision_available,
        _is_voice_reader_available,
        is_public_release_mode,
        _safe_cfg_float,
        _safe_cfg_int,
        _safe_cfg_model_header,
        build_fish_model_url,
        _safe_explorer_exe,
        _reveal_file_in_explorer,
        _open_directory_in_explorer,
        _read_bounded_httpx_error,
        HALLUCINATION_PHRASES,
        PATCH15_FILTER_LABEL,
        is_patch15_character,
        _mono_to_stereo,
        _call_build_per_turn_persona_anchor,
        _call_build_long_turn_persona_refresh_block,
        _BRIDGE_LOGGER,
        _KWARGS_SUPPORT_CACHE,
        _supported_kwarg_names,
        _fn_accepts_kwarg,
        _call_build_idle_ping_archetype_cue,
        _call_build_memory_context_block,
        resolve_voice_persona_prompt,
        _STAGE_DIR_RE,
        _OPEN_SIGH_RE,
        _OPEN_HESIT_RE,
        _OPEN_NN_RE,
        _OPEN_GASP_RE,
        _END_PUNCT_RE,
        _QUESTION_END_RE,
        _EXCLAIM_END_RE,
        _EXCLAIM_EMPHATIC_END_RE,
        _TRAIL_END_RE,
        _CUE_FLUSTER_RE,
        _CUE_SIGH_RE,
        _CUE_WRITTEN_SIGH_START_RE,
        _CUE_LAUGH_RE,
        _CUE_WRITTEN_LAUGH_START_RE,
        _CUE_SCOLD_RE,
        _CUE_SHY_SOFT_RE,
        _CUE_POUT_TEASE_RE,
        _CUE_SERIOUS_GUARD_RE,
        _CUE_FANFARE_RE,
        _CUE_HUMID_LOVE_RE,
        _CUE_MEME_PROTEST_RE,
        _TEMPO_BASELINE_RE,
        _OPEN_REACT_TRIM_RE,
        _OPEN_REACT_LAUGH_RE,
        _OPEN_REACT_SIGH_RE,
        _OPEN_REACT_FLUSTER_RE,
        _parse_tempo_baseline,
        _match_character_opening_reaction,
        _match_character_lv3_trigger,
        _CUE_EXCITED_RE,
        _CUE_FIRM_EXCLAIM_RE,
        _CUE_WARM_HAPPY_RE,
        _CUE_LOVER_COACH_WARM_RE,
        _SPIKE_EXCITED_RE,
        _SPIKE_SERIOUS_RE,
        _TSUN_DEFLECT_RE,
        _PLAYFUL_TAG_RE,
        _FISH_URL_RE,
        _FISH_HEX_RE,
        _JP_PAREN_SPLIT_RE,
        _KANA_RE,
        _CJK_KANJI_RE,
        _CUSTOM_MD_STRIP_RE,
        _ECHO_NORM_RE,
        _HANGUL_RE,
        _KO_FLUSTER_RE,
        _KO_LAUGH_RE,
        _ALT_MONARCH_BLOCK_RE,
        _ALT_POLITE_CUE_RE,
        resolve_sentence_voice_persona,
        build_alt_voice_prompt_block,
        _KO_SIGH_RE,
        _KO_SHY_SOFT_RE,
        _KO_SCOLD_RE,
        _KO_WARM_HAPPY_RE,
        _KO_GRATITUDE_RE,
        _KO_EXCITED_RE,
        _KO_FIRM_EXCLAIM_RE,
        _BRACKET_TAG_RE,
        _CS_WHISPER_HINT_RE,
        _CS_SIGH_HINT_RE,
        _CS_LAUGH_HINT_RE,
        _CS_WARM_HINT_RE,
        _CS_ANGRY_HINT_RE,
        _CS_EXCITED_HINT_RE,
        _CREDIT_SAVER_MAX_ASCII_TAG_BYTES,
        compress_s2_tag_for_credit_saver,
        apply_credit_saver_to_tts_text,
        _direct_korean_character_prosody,
        direct_character_emotion_and_prosody,
        repair_cross_language_voice_collisions,
        load_bridge_config_with_report,
        load_bridge_config,
        save_bridge_config,
        load_all_character_configs,
        APP_DISPLAY_NAME,
        _VOICED_CORE_NPC_IDS,
        is_momotalk_released_character,
        load_momotalk_profiles,
        extract_model_id,
        list_audio_devices,
        pick_default_real_output,
        _CombinedCancelEvent,
        _attach_hover_tooltip,
    )
    from src.controller.bridge_colab_mixin import BridgeColabMixin
    from src.controller.bridge_ui_mixin import BridgeUiMixin
    from src.controller.bridge_session_mixin import BridgeSessionMixin
    from src.controller.bridge_tts_mixin import BridgeTtsMixin
    from src.controller.bridge_companion_mixin import BridgeCompanionMixin
except Exception:
    _report_fatal_startup_error("보이스 브릿지 모듈 로드 오류", traceback.format_exc())
    raise

# When launched directly as `__main__` (e.g. `1_실행하기.bat` / `2_코랩_실행하기.bat`
# executing `pythonw.exe src\controller\aru_fish_bridge.py`), alias this module under
# its canonical package name so `_br_attr(...)` in all bridge mixins resolves optional
# Local Pro backends (`colab_drama3_backend`, `colab_s2pro_backend`, `script_persona_adapter`)
# and module-level helpers identically to `import src.controller.aru_fish_bridge`.
if __name__ == "__main__":
    _bridge_self_mod = sys.modules.get(__name__)
    if _bridge_self_mod is not None:
        sys.modules.setdefault("src.controller.aru_fish_bridge", _bridge_self_mod)
        _ctrl_pkg = sys.modules.get("src.controller")
        if _ctrl_pkg is not None and not hasattr(_ctrl_pkg, "aru_fish_bridge"):
            setattr(_ctrl_pkg, "aru_fish_bridge", _bridge_self_mod)

try:
    migrate_legacy_workspace_data(ROOT_DIR)
    CONFIG_PATH = get_config_path()
    CHARACTERS_DIR = ROOT_DIR / "config" / "characters"
    MOMOTALK_PROFILES_PATH = ROOT_DIR / "config" / "momotalk_profiles.json"
    RUNTIME_LOG_PATH = get_logs_dir() / "bridge_runtime.log"
    TRIGGER_CACHE_DIR = get_trigger_cache_dir()
    _INITIAL_RUNTIME_LOG_PATH = RUNTIME_LOG_PATH
    _INITIAL_TRIGGER_CACHE_DIR = TRIGGER_CACHE_DIR
except Exception:
    _report_fatal_startup_error("보이스 브릿지 초기화 오류", traceback.format_exc())
    raise


def _get_runtime_log_path() -> Path:
    """Resolve `bridge_runtime.log` dynamically so post-import `VOICE_COMPANION_DATA_DIR` overrides apply cleanly."""
    if RUNTIME_LOG_PATH != _INITIAL_RUNTIME_LOG_PATH:
        return RUNTIME_LOG_PATH
    return get_logs_dir() / "bridge_runtime.log"


def _get_trigger_cache_dir() -> Path:
    """Resolve the trigger WAV cache directory dynamically at call time."""
    if TRIGGER_CACHE_DIR != _INITIAL_TRIGGER_CACHE_DIR:
        return TRIGGER_CACHE_DIR
    return get_trigger_cache_dir()


def _is_study_library_available(project_root: Path | None = None) -> bool:
    """Return True iff `src.study_library` exists inside `ROOT_DIR` and imports its core API cleanly."""
    try:
        root = (project_root if project_root is not None else ROOT_DIR).resolve()
        init_py = root / "src" / "study_library" / "__init__.py"
        if not init_py.is_file() or init_py.is_symlink():
            return False
        if not init_py.resolve().is_relative_to(root):
            return False
        mod = importlib.import_module("src.study_library")
        for req_sym in (
            "StudyLibraryConfig",
            "load_study_library_config",
            "save_study_library_config",
            "BookmarkStore",
            "StudyLibraryIndex",
            "BookReaderController",
            "build_library_toc_summary",
            "retrieve_turn_context",
            "is_pymupdf_available",
        ):
            if not hasattr(mod, req_sym):
                return False
        return True
    except Exception:
        return False


is_study_library_available = _is_study_library_available



class AruFishBridgeApp(
    BridgeColabMixin,
    BridgeUiMixin,
    BridgeSessionMixin,
    BridgeTtsMixin,
    BridgeCompanionMixin,
):
    def __init__(self, root: tk.Tk, *, enable_colab_on_startup: bool | None = None) -> None:
        self.root = root
        self.root.title(APP_DISPLAY_NAME)
        self._app_icon_img: Any = None
        ico_file = ROOT_DIR / "config" / "aru_bridge_icon.ico"
        png_icon_file = ROOT_DIR / "config" / "aru_bridge_icon_256.png"
        if ico_file.exists():
            try:
                self.root.iconbitmap(default=str(ico_file))
            except Exception:
                pass
        if png_icon_file.exists():
            try:
                self._app_icon_img = tk.PhotoImage(file=str(png_icon_file))
                self.root.iconphoto(True, self._app_icon_img)
            except Exception:
                pass
        fit_window_to_screen(
            self.root,
            preferred_w=1160,
            preferred_h=780,
            min_w=820,
            min_h=520,
            max_screen_ratio=0.92,
        )
        self.root.configure(bg="#F3F5F8")
        self.root.bind_class("Entry", "<Control-KeyPress>", self._fix_korean_ime_shortcuts)
        self.root.bind_all("<Control-KeyPress>", self._handle_main_window_shortcut, add="+")
        self.root.bind("<Control-r>", self._on_voice_reader_shortcut)
        self.root.bind("<Control-R>", self._on_voice_reader_shortcut)
        self.root.bind("<Control-Shift-D>", self._on_story_dub_shortcut)
        self.root.bind("<Control-Shift-d>", self._on_story_dub_shortcut)

        self._config_load_report: ConfigLoadReport = load_bridge_config_with_report()
        self.cfg = self._config_load_report.config
        self._startup_voice_collision_reports: list[dict[str, str]] = []
        try:
            _v_reports = repair_cross_language_voice_collisions(self.cfg)
            if _v_reports:
                self._startup_voice_collision_reports = _v_reports
                if any(r.get("action") == "restored_from_manifest" for r in _v_reports):
                    save_user_config(self.cfg)
                for _vr in _v_reports:
                    if _vr.get("action") == "restored_from_manifest":
                        _BRIDGE_LOGGER.warning(
                            "Auto-restored KR voice ID for %s from manifest (%s -> %s)",
                            _vr.get("char_id"),
                            str(_vr.get("old_id") or "")[:8],
                            str(_vr.get("new_id") or "")[:8],
                        )
                    else:
                        _BRIDGE_LOGGER.warning(
                            "Detected KR/JP duplicate Fish voice ID for %s (%s)",
                            _vr.get("char_id"),
                            str(_vr.get("old_id") or "")[:8],
                        )
        except Exception:
            pass
        if is_public_release_mode() or not self.is_colab_s2pro_available():
            self.cfg["colab_s2pro_enabled"] = False
            if is_public_release_mode():
                self.cfg["fish_model_header"] = "s3-pro-free"
        elif enable_colab_on_startup is False and bool(self.cfg.get("colab_s2pro_enabled", False)):
            self.cfg["colab_s2pro_enabled"] = False
            cur_hdr = str(self.cfg.get("fish_model_header") or "").strip()
            if not cur_hdr or cur_hdr.lower() == "s2.1-pro-free":
                self.cfg["fish_model_header"] = "s3-pro-free"
            try:
                save_user_config(self.cfg)
            except Exception:
                pass
        self.characters: dict[str, dict] = load_all_character_configs()
        self.momotalk_entries, self.momotalk_entry_map = load_momotalk_profiles(self.characters)
        init_eid = str(self.cfg.get("selected_momotalk_entry_id") or "").strip()
        if init_eid in self.momotalk_entry_map:
            init_ent = self.momotalk_entry_map[init_eid]
            init_cid = str(init_ent["base_cid"])
            # T-14: Preserve saved costume variants (e.g. Seia__10123) on startup instead of resetting to base.
        else:
            init_cid = str(self.cfg.get("selected_character_id", "Aru") or "Aru")
            if init_cid not in self.characters or init_cid not in self.momotalk_entry_map:
                if "Aru" in self.momotalk_entry_map:
                    init_cid = "Aru"
                elif self.momotalk_entries:
                    init_cid = str(self.momotalk_entries[0]["base_cid"])
                elif "Aru" in self.characters:
                    init_cid = "Aru"
                else:
                    init_cid = next(iter(self.characters), "Aru")
            init_eid = init_cid if init_cid in self.momotalk_entry_map else (self.momotalk_entries[0]["entry_id"] if self.momotalk_entries else init_cid)
        self.current_char_id = init_cid
        self.current_momotalk_entry_id = init_eid
        self.memory_mgr = MemoryManager()
        self._recent_called_entry_ids: list[str] = self.memory_mgr.get_recent_entry_ids()
        self._active_memory_session_lock = threading.Lock()
        self._active_memory_session: dict[str, Any] | None = None
        self._active_call_memory_context: str = ""
        self._memory_summary_queue: queue.Queue[tuple[str, str, str, bool]] = queue.Queue(maxsize=48)
        self._memory_summary_inflight: set[tuple[str, str, str]] = set()
        self._memory_summary_pending_rescan: set[tuple[str, str, str]] = set()
        self._memory_summary_inflight_lock = threading.Lock()
        self._memory_summary_worker_started = False
        self._memory_recovery_scheduled = False
        self._tts_error_notice_shown: bool = False
        self._last_mcp_tts_error_msg: str = ""
        self._last_tk_cb_err_mono: float = 0.0
        self._idle_force_profile_card = False
        self._history_img_refs: list[tk.PhotoImage] = []
        self.temporary_call_var = tk.BooleanVar(value=bool(self.cfg.get("temporary_call_mode", False)))

        self.running = False
        self.companion_running = False
        self._tools_menu: tk.Menu | None = None
        self._voice_reader_studio_dlg: Any = None
        self._story_dub_ctrl: Any = None
        self._skip_colab_shutdown_on_exit: bool = False
        self.stop_playback_flag = threading.Event()
        self.playback_gen_id = 0
        self._playback_lock = threading.Lock()
        self._zero_shot_cache_lock = threading.Lock()
        self._oneshot_tts_lock = threading.Lock()
        self.whisper_model: Any = None
        self.whisper_loading = False
        self._whisper_lock = threading.Lock()
        self._whisper_reload_lock = threading.Lock()
        self._whisper_load_gen = 0
        self._whisper_is_cuda = False
        self._whisper_loaded_model = ""
        self._whisper_compute_type = ""
        self.tokenizers: dict[str, Any] = {}
        self.hint_token_cache: dict[str, list[int]] = {}

        # Lazy-initialized Keep-Alive HTTP pool (avoids synchronous Windows SSL cert store load before first paint)
        self._http_client: httpx.Client | None = None
        self._http_client_lock = threading.Lock()
        self.last_http_activity = 0.0

        self.utterance_queue: queue.Queue[tuple[np.ndarray, int, float, float, bool]] = queue.Queue()
        self.tts_queue: queue.Queue[tuple[int, str, float, float, bool]] = queue.Queue()
        self.ordered_clause_queue: queue.Queue[tuple[int, int, queue.Queue[Any]]] = queue.Queue()
        self.pcm_play_queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=500)
        self.tts_executor: ThreadPoolExecutor | None = None

        self.trigger_play_queue: queue.Queue[str] = queue.Queue(maxsize=8)
        self.trigger_wav_cache: dict[str, tuple[np.ndarray, int]] = {}
        self._trigger_cache_loaded_dir: Path | None = None
        self.trigger_cache_lock = threading.Lock()

        self._sticky_ja_hits = 0
        self._active_capture_speaking = False
        self._active_stt_busy = False
        self._active_tts_inflight = 0
        self._active_tts_lock = threading.Lock()
        self._active_play_sr: int = FISH_PCM_SR
        self._active_need_resample: bool = False
        self._output_stream_ready = threading.Event()
        self._output_stream_ready.set()
        self._active_audio_playing_until = 0.0
        self._post_playback_guard_until = 0.0
        self._pa_lock = threading.Lock()
        self._active_pa_streams = 0
        self.cmb_in: Any = None
        self.cmb_mic: Any = None
        self.cmb_out: Any = None
        self.cmb_out_m1: Any = None
        self.cmb_trig: Any = None
        self.primary_outputs: list[str] = []
        self.trigger_outputs: list[str] = []
        self.mic_inputs: list[str] = []

        # Mode 1: Distributable PC Mic Companion + Mode C Gemini Session + 5-State Machine
        self.companion_sm = CompanionStateMachine(
            proactive_enabled=bool(self.cfg.get("companion_proactive_enable", True)),
            min_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0),
            max_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_max_sec", 75.0), 75.0, 5.0, 3600.0),
            max_consecutive_pings=_safe_cfg_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 20),
        )
        self.gemini_mgr = GeminiSessionManager(
            app_root=ROOT_DIR,
            http_client=None,
            log_cb=self.log,
        )
        _mic_guard_mode = str(self.cfg.get("mic_barge_in_guard", "normal") or "normal").strip().lower()
        if _mic_guard_mode not in ("sensitive", "normal", "strict"):
            _mic_guard_mode = "normal"
        _mic_stt_kwargs: dict[str, Any] = {
            "get_whisper_model": lambda: self.whisper_model,
            "get_tokenizers": lambda: self.tokenizers,
            "is_listening_allowed": self._is_companion_mic_allowed,
            "on_speech_onset": self._on_companion_mic_onset,
            "on_transcribed": self._on_companion_mic_transcribed,
            "on_empty": self._on_companion_mic_empty,
            "on_meter": self._on_companion_mic_meter,
            "on_error": self._on_companion_mic_error,
            "log_cb": self.log,
            "is_playback_active": lambda: time.monotonic() < (self._active_audio_playing_until + 0.20),
            "on_barge_in_duck": self._set_barge_in_duck,
            "on_stream_open": self._inc_pa_stream,
            "on_stream_close": self._dec_pa_stream,
        }
        if _fn_accepts_kwarg(LocalMicSttEngine.__init__, "barge_in_guard"):
            _mic_stt_kwargs["barge_in_guard"] = _mic_guard_mode
        self.mic_stt = LocalMicSttEngine(**_mic_stt_kwargs)
        self._companion_turn_queue: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=8)
        self._companion_turn_wakeup = threading.Event()
        self._companion_clause_seq = 0
        self._companion_cancel_event = threading.Event()
        self._companion_session_lock = threading.Lock()
        self._companion_session_id: int = 0
        self._audio_session_id: int = 0
        self._login_confirm_lock = threading.Lock()
        self._login_confirm_inflight: bool = False
        self._provider_switch_lock = threading.Lock()
        self._provider_switch_seq: int = 0
        self._web_model_discover_lock = threading.Lock()
        self._web_model_discover_inflight: bool = False
        self._turn_interrupt_lock = threading.Lock()
        self._active_turn_interrupt = threading.Event()
        self._barge_in_ducking = False
        self._recent_tts_jp_lines: deque[str] = deque(maxlen=20)
        self._recent_tts_turn_openers: deque[str] = deque(maxlen=6)
        self._companion_ui_lock = threading.Lock()
        self._companion_session_ready = False
        self._companion_mic_error = ""

        self.watchdog = ProactiveWatchdog(
            enabled=bool(self.cfg.get("proactive_enable", True)),
            silence_timeout_sec=_safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0),
            max_nudges=2,
            reply_wait_timeout_sec=14.0,
        )

        self.inputs: list[tuple[int, str, int]] = []
        self.outputs: list[tuple[int, str, int]] = []
        self.in_map: dict[str, tuple[int, int]] = {}
        self.out_map: dict[str, tuple[int, int]] = {}

        self.school_filter_var = tk.StringVar(value="전체 학원")
        self.search_var = tk.StringVar(value="")
        self.char_display_var = tk.StringVar(value="")
        self.display_to_cid: dict[str, str] = {}
        saved_pvar = str(self.cfg.get("persona_prompt_variant") or "official")
        self.persona_variant_var = tk.StringVar(
            value=PERSONA_VARIANT_LABELS.get(saved_pvar, PERSONA_VARIANT_LABELS["official"])
        )

        init_rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
        self.reply_language_var = tk.StringVar(value=init_rlang)
        self._kr_fallback_warned: set[str] = set()
        self.api_key_var = tk.StringVar(value=str(self.cfg.get("fish_api_key", "") or ""))
        raw_voice_map = self.cfg.get("saved_voices_kr") if init_rlang == "ko" else self.cfg.get("saved_voices")
        init_voice_map = raw_voice_map if isinstance(raw_voice_map, dict) else {}
        saved_char_voice = str(
            init_voice_map.get(init_cid, "" if init_rlang == "ko" else (self.cfg.get("fish_reference_id", "") or "")) or ""
        )
        self.ref_id_var = tk.StringVar(value=saved_char_voice)
        self.model_hdr_var = tk.StringVar(value=_safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free")))
        saved_lang = str(self.cfg.get("stt_language", "auto") or "auto")
        self.stt_lang_var = tk.StringVar(value=STT_LANG_LABELS.get(saved_lang, STT_LANG_LABELS["auto"]))
        saved_speed = str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive")
        self.speed_mode_var = tk.StringVar(value=SPEED_MODE_LABELS.get(saved_speed, SPEED_MODE_LABELS["expressive"]))
        self.auto_emotion_var = tk.BooleanVar(value=bool(self.cfg.get("auto_emotion_directing", True)))
        saved_boost = _safe_cfg_float(self.cfg.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
        closest_boost = min(BOOST_PRESET_LABELS.keys(), key=lambda k: abs(k - saved_boost))
        self.boost_preset_var = tk.StringVar(value=BOOST_PRESET_LABELS[closest_boost])
        self.pause_sec_var = tk.DoubleVar(value=_safe_cfg_float(self.cfg.get("pause_threshold_sec", 0.33), 0.33, 0.1, 3.0))
        self.vol_var = tk.DoubleVar(
            value=_safe_cfg_float(self.cfg.get("output_volume", 1.0), 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX)
        )

        self.proactive_prompt_var = tk.BooleanVar(value=bool(self.cfg.get("proactive_prompt_append", True)))
        self.jp_beginner_coach_var = tk.BooleanVar(value=bool(self.cfg.get("jp_beginner_lover_mode", False)))
        self.proactive_enable_var = tk.BooleanVar(value=bool(self.cfg.get("proactive_enable", True)))
        saved_ptime = _safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0)
        closest_ptime = min(PROACTIVE_TIMEOUT_LABELS.keys(), key=lambda k: abs(k - saved_ptime))
        self.proactive_timeout_var = tk.StringVar(value=PROACTIVE_TIMEOUT_LABELS[closest_ptime])
        saved_pvol = _safe_cfg_float(self.cfg.get("proactive_trigger_volume", 1.0), 1.0, 0.1, 2.0)
        closest_pvol = min(PROACTIVE_VOL_LABELS.keys(), key=lambda k: abs(k - saved_pvol))
        self.proactive_vol_var = tk.StringVar(value=PROACTIVE_VOL_LABELS[closest_pvol])

        self.in_choice_var = tk.StringVar()
        self.mic_choice_var = tk.StringVar()
        self.out_choice_var = tk.StringVar()
        self.trigger_out_choice_var = tk.StringVar()

        # Thread-safe snapshots of Tk variables read by background audio/TTS/STT threads
        self._live_out_choice: str = ""
        self._live_in_choice: str = ""
        self._live_mic_choice: str = ""
        self._live_trigger_out_choice: str = ""
        self._live_vol: float = _safe_cfg_float(
            self.cfg.get("output_volume", 1.0), 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX
        )
        self._live_proactive_vol_lbl: str = self.proactive_vol_var.get()
        self._live_speed_mode_lbl: str = self.speed_mode_var.get()
        self._live_auto_emotion: bool = bool(self.auto_emotion_var.get())
        self._live_boost_preset_lbl: str = self.boost_preset_var.get()
        self._live_persona_variant_lbl: str = self.persona_variant_var.get()
        self._live_stt_lang_lbl: str = self.stt_lang_var.get()
        self._bind_live_var_mirrors()

        self.companion_proactive_var = tk.BooleanVar(value=bool(self.cfg.get("companion_proactive_enable", True)))
        self.companion_state_var = tk.StringVar(value="⚪ 대기 중 (시작 버튼을 눌러주세요)")
        self.companion_meter_var = tk.StringVar(value="🎤 마이크 대기 중")
        self.companion_backend_badge_var = tk.StringVar()
        self.companion_range_var = tk.StringVar()
        self._mic_meter_last_audio_mono: float = 0.0
        self._mic_meter_last_ui_mono: float = 0.0
        self._mic_meter_last_visual_state: str = ""
        self._mic_meter_last_bar_px: int = -1
        self._mic_meter_active_device_label: str = ""
        self._tts_engine_badge_tooltip: str = ""
        init_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
        self.cfg["ai_provider"] = init_provider
        self.ai_provider_var = tk.StringVar(value=init_provider)
        self._browser_toggle_var = tk.StringVar(value=f"🌐 {AI_PROVIDER_SHORT_NAMES[init_provider]} 화면 보기")

        self._log_history: deque[str] = deque(maxlen=800)
        self._log_lock = threading.Lock()
        self._status_log_win: tk.Toplevel | None = None
        self._status_log_box: scrolledtext.ScrolledText | None = None
        self._status_log_auto_scroll_var: tk.BooleanVar | None = None
        self._status_log_filter_var: tk.StringVar | None = None
        self._status_log_count_var: tk.StringVar | None = None
        self._roster_voice_only: bool = False
        self._last_roster_filter_key: tuple[Any, ...] | None = None
        self._subtitle_font_size: int = _safe_cfg_int(self.cfg.get("subtitle_font_size", 11), 11, 9, 18)
        self._subtitle_user_scrolled_up: bool = False
        self._footer_whisper_lbl: tk.Label | None = None

        saved_sub_mode = str(self.cfg.get("subtitle_mode", "jp_kr") or "jp_kr")
        if saved_sub_mode not in SUBTITLE_MODES:
            saved_sub_mode = "jp_kr"
        self.subtitle_mode_var = tk.StringVar(value=saved_sub_mode)

        b_model, b_think = split_legacy_browser_model(
            str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen"),
            str(self.cfg.get("gemini_thinking_level", "low") or "low"),
        )
        self.cfg["gemini_browser_model"] = b_model
        self.cfg["gemini_thinking_level"] = b_think

        raw_sub_engine = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        raw_sub_think = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
        if raw_sub_think not in GEMINI_THINKING_LEVEL_LABELS:
            raw_sub_think = "low"
        if raw_sub_engine == "auto_llm":
            raw_sub_engine = "auto_inline"
        elif raw_sub_engine == "browser_hydrogen_low":
            raw_sub_engine = "web:hydrogen"
            raw_sub_think = "low"
        elif raw_sub_engine == "browser_hydrogen_high":
            raw_sub_engine = "web:hydrogen"
            raw_sub_think = "high"
        elif raw_sub_engine == "browser_flash_lite":
            raw_sub_engine = "web:auto"
        elif raw_sub_engine == "web:flash_lite":
            raw_sub_engine = "web:auto"
        elif raw_sub_engine in ("web:pro_31", "web:argon_4"):
            raw_sub_engine = "web:neon_4"

        for _prov in ("gemini", "claude", "chatgpt"):
            self._get_active_api_model(_prov)
        for _prov, _lkey in (
            ("gemini", "api_models"),
            ("claude", "claude_api_models"),
            ("chatgpt", "openai_api_models"),
        ):
            if isinstance(self.cfg.get(_lkey), list):
                self.cfg[_lkey] = self._sanitize_api_model_list(self.cfg.get(_lkey), _prov)

        self._extra_api_models: list[str] = self._sanitize_api_model_list(self.cfg.get("api_models", []), "gemini")
        self._extra_web_models: list[tuple[str, str]] = []
        raw_cfg_web = self.cfg.get("web_models") or []
        self._account_web_models: list[tuple[str, str]] = [
            (str(it[0]).strip(), str(it[1]).strip())
            for it in raw_cfg_web
            if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
        ]
        self._web_account_tier: str = str(self.cfg.get("web_account_tier", "") or "").strip()
        self._setup_panels_collapsed = False
        self.btn_toggle_setup: Any = None
        self.f0: Any = None
        self.f1: Any = None
        self.f2: Any = None
        self.f3: Any = None
        self._sub_api_no_key_warned: bool = False

        if raw_sub_engine != "fast_nmt" and not (
            raw_sub_engine == "auto_inline"
            or raw_sub_engine.startswith(("web:", "api:", "claude_web:", "claude_api:", "chatgpt_web:", "openai_api:"))
        ):
            raw_sub_engine = "auto_inline"
        for _sub_pref, _sub_prov in (("api:", "gemini"), ("claude_api:", "claude"), ("openai_api:", "chatgpt")):
            if raw_sub_engine.startswith(_sub_pref):
                _sub_mid = extract_safe_api_model_id(raw_sub_engine[len(_sub_pref) :], provider=_sub_prov)
                if _sub_mid and self._is_matching_provider_api_model(_sub_mid, _sub_prov):
                    raw_sub_engine = f"{_sub_pref}{_sub_mid}"
                else:
                    raw_sub_engine = "auto_inline"
                break
        self.cfg["subtitle_engine"] = raw_sub_engine
        self.cfg["subtitle_thinking_level"] = raw_sub_think

        sub_choices = self._subtitle_choices()
        self.subtitle_engine_var = tk.StringVar(value=resolve_subtitle_engine_label(raw_sub_engine, sub_choices))
        self.subtitle_thinking_var = tk.StringVar(value=GEMINI_THINKING_LEVEL_LABELS[raw_sub_think])
        self.companion_model_var = tk.StringVar(value="")
        self.companion_thinking_var = tk.StringVar(value=GEMINI_THINKING_LEVEL_LABELS[b_think])
        self._subtitle_lock = threading.Lock()
        self._subtitle_entries: list[SubtitleEntry] = []
        self._subtitle_seq = 0
        self._subtitle_mode_btns: dict[str, tk.Radiobutton] = {}
        self.gemini_mgr.set_provider(init_provider, browser_model=self._get_active_browser_model(init_provider))
        self.gemini_mgr.browser.selected_thinking_level = b_think
        self.subtitle_translator = RealtimeSubtitleTranslator(
            characters=self.characters,
            llm_translator=self._translate_subtitle_with_llm,
        )

        self._init_device_choices()
        self._ui_boot_complete = False
        self._last_active_persona_key: tuple[str, bool] | None = None

        self._closing: bool = False
        self._ui_queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._ui_poll_after_id: str | None = None

        # MomoTalk UI & Phone-Call Simulation State
        _steam_hint = str(self.cfg.get("steam_game_dir") or "").strip() or None
        self.momotalk_assets = MomoTalkAssetManager(ba_root_hint=_steam_hint)
        self._voice_gen_lock = threading.Lock()
        self._voice_gen_inflight: dict[tuple[str, str], tuple[str, str]] = {}  # (char_id, lang) -> (stage, msg)
        self._momotalk_photo_cache: dict[tuple[Any, ...], tk.PhotoImage] = {}
        self._momotalk_fallback_photo_cache: dict[tuple[Any, ...], tk.PhotoImage] = {}
        self._placeholder_photos: dict[tuple[int, str], tk.PhotoImage] = {}
        self._bg_asset_deque: deque[tuple[str, str, int, str]] = deque()
        self._bg_asset_pending: set[tuple[str, str, int, str]] = set()
        self._bg_asset_inflight: tuple[str, str, int, str] | None = None
        self._bg_asset_cond = threading.Condition()
        self._bg_asset_thread: threading.Thread | None = None
        self._bg_asset_reindex_requested: bool = False
        self._bg_asset_refresh_scheduled: bool = False
        self._rendering_roster: bool = False
        self._last_scrollregion: tuple[int, int] = (0, 0)
        self._last_yview_top: float = -1.0
        self._roster_active_rows: dict[int, dict[str, Any]] = {}
        self._roster_free_pool: list[dict[str, Any]] = []
        self._roster_empty_text_id: int | None = None
        self._roster_last_w: int = 0
        self._roster_last_sel_eid: str = ""
        self._roster_last_sel_active: bool = False
        self._subtitle_img_refs: list[tk.PhotoImage] = []
        self._momotalk_char_activated: bool = False
        self._momotalk_nav_tab: str = "all"
        self._momotalk_sort_mode: str = "default"
        self._momotalk_filtered_cids: list[str] = []
        self._call_ui_state: str = "idle"
        self._call_started_mono: float = 0.0
        self._call_connected_mono: float = 0.0
        self._ringback_state = RingbackStreamState()
        self._call_anim_phase: float = 0.0
        self._call_anim_after_id: str | None = None
        self._call_timer_after_id: str | None = None
        self._last_call_timer_txt: str = ""
        self._calling_canvas_items: dict[str, Any] = {}
        self._calling_login_required: bool = False
        self._calling_auth_kind: str = ""
        self._calling_stage_text: str = ""
        self._calling_error_text: str = ""
        self._calling_prime_started_mono: float = 0.0
        self._calling_delay_hint_shown: bool = False
        self._call_state_lock = threading.Lock()
        self._startup_after_ids: list[str] = []
        self._pending_ui_after_ids: set[str] = set()
        self._startup_bg_threads: list[threading.Thread] = []
        self._startup_bg_threads_lock = threading.Lock()
        self._stop_keepalive_event = threading.Event()
        self._log_dir_ready: bool = False
        self._log_dir_ready_path: Path | None = None
        self._zero_shot_wav_cache: dict[str, tuple[int, bytes]] = {}
        self._search_index_sig: Any = None
        self._char_search_cache: list[tuple[str, str, bool, str, str]] = []
        self._momotalk_search_default: list[tuple[dict[str, Any], str, str]] = []
        self._momotalk_search_name: list[tuple[dict[str, Any], str, str]] = []
        self._last_companion_meter: str = ""
        self._subtitle_has_placeholder: bool = False
        self._cfg_persist_lock = threading.RLock()
        self._fish_auto_sync_lock = threading.Lock()
        self._fish_auto_sync_inflight: bool = False
        self._fish_mcp_fallback_logged: bool = False
        self._fish_mcp_auth_warned: bool = False
        self._fish_mcp_quota_warned: bool = False
        self.tts_cache = TtsDiskCache(enabled=bool(self.cfg.get("fish_tts_cache_enabled", True)))
        self.signature_clip_manager = SignatureVoiceClipManager(
            steam_dir_getter=lambda: str(self.cfg.get("steam_game_dir", "") or "").strip(),
            log_cb=self.log,
        )
        self._last_tts_active_rms_lock = threading.Lock()
        self._last_tts_active_rms_by_voice: dict[str, float] = {}
        self.fish_mcp_backend = FishMcpBackend(
            load_tokens_cb=self._load_fish_mcp_tokens,
            save_tokens_cb=self._save_fish_mcp_tokens,
            log_cb=self.log,
        )
        self._colab_s2pro_offline_warned: bool = False
        self._colab_last_drive_refresh_mono: float = 0.0
        self._colab_last_cli_refresh_mono: float = 0.0
        self._colab_last_heartbeat_mono: float = 0.0
        self._colab_last_cli_touch_mono: float = time.monotonic()
        self._colab_keepalive_busy_fail_streak: int = 0
        self._colab_connector_lock = threading.Lock()
        self._colab_connector_inflight: bool = False
        self._colab_reconnect_lock = threading.Lock()
        self._colab_exit_release_lock = threading.Lock()
        self._colab_exit_release_done: bool = False
        self._colab_exit_release_invoked_by_close: bool = False
        self._colab_session_started_in_app: bool = bool(self.cfg.get("colab_s2pro_enabled", False))
        self._colab_launcher_proc: subprocess.Popen[Any] | None = None
        self._win_console_ctrl_handler: Any = None
        self._signal_exit_lock = threading.Lock()
        self._signal_exit_in_progress: bool = False
        self._signal_exit_owner_tid: int = 0
        self.colab_s2pro_backend: Any = (
            ColabS2ProBackend(
                url_getter=lambda: str(self.cfg.get("colab_s2pro_url", "") or "").strip(),
                api_key_getter=lambda: str(self.cfg.get("colab_s2pro_api_key", "") or "").strip(),
                steam_dir_getter=lambda: str(self.cfg.get("steam_game_dir", "") or "").strip(),
                log_cb=self.log,
            )
            if ColabS2ProBackend is not None
            else None
        )

        # Private local-only Colab Drama 3 backend (Voice Reader Studio ONLY — NEVER used in live calls)
        self._colab_drama3_reconnect_lock = threading.Lock()
        self._colab_drama3_auto_connect_lock = threading.Lock()
        self._colab_drama3_auto_connect_cancel_ev = threading.Event()
        self._colab_drama3_auto_connect_inflight: bool = False
        self._drama3_bg_lock = threading.Lock()
        self._drama3_bg_listeners: list[Any] = []
        self._drama3_bg_cancel_event = threading.Event()
        self._drama3_bg_thread: threading.Thread | None = None
        self._drama3_bg_state: dict[str, Any] = {
            "running": False,
            "gpu_type": "",
            "message": "",
            "percent": 0.0,
            "phase": "",
            "gpu_allocated": False,
            "last_result": None,
        }
        self._colab_drama3_status_lock = threading.Lock()
        self._colab_drama3_status_cache: dict[str, Any] | None = None
        self._colab_drama3_offline_warned: bool = False
        self._colab_drama3_session_active: bool = bool(self.cfg.get("colab_drama3_session_active", False))
        self._colab_drama3_last_heartbeat_mono: float = 0.0
        self._colab_drama3_last_cli_touch_mono: float = 0.0
        self._drama3_ref_bundle_cache_lock = threading.Lock()
        self._drama3_ref_bundle_cache: dict[tuple[str, str, int, str], tuple[str, list[tuple[bytes, str]]]] = {}
        self._drama3_ref_meta_by_id: dict[str, dict[str, Any]] = {}
        self.colab_drama3_backend: Any = None
        if colab_drama3_backend is not None:
            _d3_cls = getattr(colab_drama3_backend, "ColabDrama3Backend", None)
            if callable(_d3_cls):
                try:
                    _d3_kw = self._filter_supported_kwargs(
                        _d3_cls,
                        {
                            "url_getter": lambda: str(self.cfg.get("colab_drama3_url", "") or "").strip(),
                            "api_key_getter": lambda: str(self.cfg.get("colab_drama3_api_key", "") or "").strip(),
                            "steam_dir_getter": lambda: str(self.cfg.get("steam_game_dir", "") or "").strip(),
                            "log_cb": self.log,
                        },
                    )
                    self.colab_drama3_backend = _d3_cls(**_d3_kw)
                except Exception as _d3_exc:
                    self.colab_drama3_backend = None
                    self.log(f"⚠️ [Colab Drama 3] 백엔드 초기화 건너뜀: {_redact_secrets(str(_d3_exc))}")

        # Optional local-only Screen Vision & Economics Study Board (absent in public release)
        self._sv_available: bool = _is_screen_vision_available(ROOT_DIR)
        self._sv_cfg: dict[str, Any] = {}
        self._screen_watcher: Any = None
        self._study_board: Any = None
        self._mini_overlay: Any = None
        self._global_hotkeys: Any = None
        self._sv_targets: list[tuple[str, dict[str, Any]]] = []
        self._sv_target_var: tk.StringVar | None = None
        self._sv_status_var: tk.StringVar | None = None
        self._sv_instant_look_busy: bool = False
        self._sv_cleaned_up: bool = False
        self._sv_last_frame_lock = threading.Lock()
        self._sv_last_image_bytes: bytes | None = None
        self._sv_last_image_mime: str = "image/jpeg"
        self._sv_last_active_title: str = ""
        self._sv_force_next_attach: bool = False
        if self._sv_available:
            self._init_screen_vision()

        # Optional local Study Library & Live Book Reading engine (graceful fallback if absent or fitz missing)
        self._sl_available: bool = _is_study_library_available(ROOT_DIR)
        self._sl_lock = threading.RLock()
        self._sl_cfg: Any = None
        self._sl_index: Any = None
        self._sl_bookmarks: Any = None
        self._sl_reader: Any = None
        self._sl_dialog: Any = None
        self._sl_indexing: bool = False
        self._sl_index_progress: str = ""
        self._sl_index_done: int = 0
        self._sl_index_total: int = 0
        self._sl_index_version: int = 0
        self._sl_cached_counts: tuple[int, int] = (0, 0)
        self._sl_reindex_pending: tuple[str, bool] | None = None
        self._sl_reindex_callbacks: list[tuple[Any, Any]] = []
        self._sl_cleaned_up: bool = False
        self._sl_toc_cache_key: tuple[Any, ...] | None = None
        self._sl_toc_cache_val: str = ""
        self._sl_barge_in_context: tuple[str, int, float] | None = None
        if self._sl_available:
            self._init_study_library()

        self._build_ui()
        self._refresh_companion_badges()
        self._refresh_character_filter_list(keep_current=True)
        self._last_active_persona_key = self._resolve_active_persona_for_gemini()
        self._ui_boot_complete = True
        self.mic_stt.set_character_context(self.current_char)
        self._sync_mic_stt_config()
        self._ui_poll_after_id = self.root.after(45, self._poll_ui_queue)
        self._start_momotalk_assets_index_async()
        self._bring_to_front()

        # Stagger heavy background warmups so window first paint & initial scroll stay uncontended
        def _defer_startup(delay_ms: int, fn: Any) -> None:
            try:
                aid = self.root.after(delay_ms, lambda f=fn: (not getattr(self, "_closing", False)) and f())
                self._startup_after_ids.append(aid)
            except Exception:
                pass

        _defer_startup(250, self._preload_whisper_async)
        _defer_startup(450, self._start_http_keepalive_daemon)
        _defer_startup(600, self._preload_trigger_wavs_async)
        _defer_startup(750, self._auto_sync_cached_web_models_async)
        _defer_startup(850, self.subtitle_translator.warmup_async)
        _defer_startup(950, self._auto_sync_fish_account_models_async)
        _defer_startup(1100, self._startup_study_library_sync_async)
        _defer_startup(1600, self._audit_startup_colab_sessions_async)

        self.root.protocol("WM_DELETE_WINDOW", self._on_app_closing)
        self.root.bind("<Destroy>", self._on_root_destroyed, add="+")
        try:
            self.root.report_callback_exception = self._on_tk_callback_exception
        except Exception:
            pass
        atexit.register(self._cleanup_on_exit)
        self._onboarding_active: bool = False
        self._onboarding_wizard_dlg: Any = None
        if self._config_load_report.had_issues:
            _defer_startup(350, self._announce_startup_config_recovery)
        if is_public_release_mode(ROOT_DIR):
            from src.controller.onboarding_wizard import resolve_public_onboarding_step

            _ob_step = resolve_public_onboarding_step(
                self.cfg,
                is_public_release=True,
                browser_profile_dir=get_browser_profile_dir(),
            )
            if _ob_step > 0:
                self._onboarding_active = True
                _defer_startup(250, lambda s=_ob_step: self.open_public_onboarding_wizard(start_step=s))
            elif not bool(self.cfg.get("onboarding_completed", False)):
                with self._cfg_persist_lock:
                    self.cfg["onboarding_completed"] = True
                    self.cfg["onboarding_ai_verified"] = True
                    save_user_config(self.cfg)
        elif not self._has_fish_tts_credentials():
            _defer_startup(300, lambda: self.open_settings_dialog(first_run=True, initial_tab=1))

    def _on_tk_callback_exception(self, exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
        tb_raw = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        safe_tb = _redact_secrets(tb_raw, extra_secrets=self._active_secret_values())
        short_err = _redact_secrets(f"{getattr(exc_type, '__name__', 'Error')}: {exc_value}", extra_secrets=self._active_secret_values())
        try:
            self.log(f"⚠️ [UI 콜백 오류] {short_err}")
        except Exception:
            pass
        try:
            crash_log = get_logs_dir() / "bridge_crash.log"
            crash_log.parent.mkdir(parents=True, exist_ok=True)
            if not crash_log.is_symlink():
                with crash_log.open("a", encoding="utf-8") as fh:
                    fh.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] UI Callback Error\n{safe_tb}\n")
        except Exception:
            pass
        now_m = time.monotonic()
        if (
            not getattr(self, "_closing", False)
            and (now_m - getattr(self, "_last_tk_cb_err_mono", 0.0)) >= 10.0
        ):
            self._last_tk_cb_err_mono = now_m
            try:
                if self.root.winfo_exists() and self.root.winfo_viewable():
                    messagebox.showerror(
                        "UI 동작 오류",
                        f"화면 동작 중 예기치 못한 오류가 발생했습니다.\n\n{short_err[:240]}\n\n"
                        "문제가 계속되면 [🧰 도구 → 🔄 설정 기본값 복원]을 실행해 주세요.",
                        parent=self.root,
                    )
            except Exception:
                pass

    def _announce_startup_config_recovery(self) -> None:
        report = self._config_load_report
        if report is None or not report.had_issues:
            return
        if report.repaired_fields:
            preview = ", ".join(report.repaired_fields[:8])
            if len(report.repaired_fields) > 8:
                preview += f" 외 {len(report.repaired_fields) - 8}건"
            self.log(f"🛠️ [설정 자동 보정] 잘못된 설정 {len(report.repaired_fields)}개 항목을 안전한 기본값으로 보정했습니다: {preview}")
        if report.fish_api_key_dpapi_failed:
            self.log("🔑 [Fish API 키 안내] 저장된 키를 복호화하지 못했습니다(다른 PC/Windows 계정). ⚙️ 설정에서 다시 입력해 주세요.")
            if not getattr(self, "_closing", False):
                try:
                    messagebox.showwarning(
                        "Fish Audio API 키 재입력 안내",
                        "이전에 저장된 Fish Audio API 키를 현재 Windows 계정에서 복호화하지 못했습니다.\n"
                        "(다른 PC나 다른 Windows 계정에서 복사된 설정 파일일 수 있습니다.)\n\n"
                        "⚙️ 설정 → 1단계에서 Fish Audio API 키를 다시 입력해 주세요.",
                        parent=self.root,
                    )
                except Exception:
                    pass
        if report.status == "corrupt_json":
            fish_txt = "유지됨" if report.fish_api_key_preserved else "복구할 키 없음"
            bak_txt = f"\n• 백업 위치: {report.backup_dir}" if report.backup_dir is not None else ""
            self.log(
                f"🔄 [손상 설정 자동 복구] config.json 오류({report.status})로 기본값을 복원했습니다 "
                f"(Fish API 키: {fish_txt} | AI 브라우저 로그인 세션: 유지됨)."
            )
            if not getattr(self, "_closing", False):
                try:
                    messagebox.showwarning(
                        "설정 파일 자동 복구 안내",
                        "손상된 설정 파일(config.json)을 감지해 안전한 기본값으로 자동 복구했습니다.\n\n"
                        f"• Fish Audio API 키: {fish_txt}\n"
                        "• AI 전용 브라우저 로그인 세션(Gemini·Claude·ChatGPT · BrowserProfile): 유지됨"
                        f"{bak_txt}",
                        parent=self.root,
                    )
                except Exception:
                    pass
        elif report.status == "unreadable":
            self.log(
                "⚠️ [설정 파일 읽기 오류] config.json을 일시적으로 읽을 수 없어 안전한 기본값으로 시작했습니다 "
                "(기존 설정 파일은 덮어쓰지 않고 보존했습니다)."
            )
            if not getattr(self, "_closing", False):
                try:
                    messagebox.showwarning(
                        "설정 파일 읽기 안내",
                        "설정 파일(config.json)을 일시적으로 읽을 수 없어 기본값으로 실행했습니다.\n"
                        "기존 설정 파일은 덮어쓰지 않고 그대로 보존되어 있습니다.\n"
                        "보안 프로그램 잠금이나 권한을 확인한 뒤 다시 실행해 주세요.",
                        parent=self.root,
                    )
                except Exception:
                    pass

    def _bind_live_var_mirrors(self) -> None:
        """Keep plain-Python mirrors of Tk variables so background audio/TTS/STT threads never call Tcl."""

        def _watch(var: tk.Variable, attr: str, transform: Any = str) -> None:
            def _cb(*_args: object) -> None:
                try:
                    setattr(self, attr, transform(var.get()))
                except Exception:
                    pass

            try:
                var.trace_add("write", _cb)
            except Exception:
                pass

        _watch(self.out_choice_var, "_live_out_choice", lambda v: str(v or ""))
        _watch(self.in_choice_var, "_live_in_choice", lambda v: str(v or ""))
        _watch(self.mic_choice_var, "_live_mic_choice", lambda v: str(v or ""))
        _watch(self.trigger_out_choice_var, "_live_trigger_out_choice", lambda v: str(v or ""))
        _watch(self.vol_var, "_live_vol", lambda v: _safe_cfg_float(v, 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX))
        _watch(self.proactive_vol_var, "_live_proactive_vol_lbl", lambda v: str(v or ""))
        _watch(self.speed_mode_var, "_live_speed_mode_lbl", lambda v: str(v or ""))
        _watch(self.auto_emotion_var, "_live_auto_emotion", bool)
        _watch(self.boost_preset_var, "_live_boost_preset_lbl", lambda v: str(v or ""))
        _watch(self.persona_variant_var, "_live_persona_variant_lbl", lambda v: str(v or ""))
        _watch(self.stt_lang_var, "_live_stt_lang_lbl", lambda v: str(v or ""))

    def _track_startup_bg_thread(self, th: threading.Thread) -> None:
        lock = getattr(self, "_startup_bg_threads_lock", None)
        if lock is None:
            return
        with lock:
            self._startup_bg_threads = [
                t for t in self._startup_bg_threads if callable(getattr(t, "is_alive", None)) and t.is_alive()
            ]
            self._startup_bg_threads.append(th)

    def _stop_momotalk_asset_worker(self, *, join_timeout: float = 2.0) -> None:
        assets = getattr(self, "momotalk_assets", None)
        close_fn = getattr(assets, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        worker: threading.Thread | None = None
        try:
            with self._bg_asset_cond:
                self._bg_asset_reindex_requested = False
                self._bg_asset_deque.clear()
                self._bg_asset_pending.clear()
                self._bg_asset_cond.notify_all()
                worker = self._bg_asset_thread
        except Exception:
            worker = getattr(self, "_bg_asset_thread", None)
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            try:
                worker.join(timeout=max(0.0, float(join_timeout)))
            except Exception:
                pass

    def _on_root_destroyed(self, event: Any = None) -> None:
        if event is not None and getattr(event, "widget", None) is not self.root:
            return
        self._closing = True
        self._cleanup_story_dub()
        self._cleanup_study_library()
        self._cleanup_screen_vision()
        self._cancel_pending_after_timers()
        self._stop_momotalk_asset_worker(join_timeout=0.5)

    def _cancel_pending_after_timers(self) -> None:
        for aid in list(getattr(self, "_startup_after_ids", [])):
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
        if hasattr(self, "_startup_after_ids"):
            self._startup_after_ids.clear()
        for aid in list(getattr(self, "_pending_ui_after_ids", ())):
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass
        if hasattr(self, "_pending_ui_after_ids"):
            self._pending_ui_after_ids.clear()
        for attr in ("_ui_poll_after_id", "_call_anim_after_id", "_call_timer_after_id"):
            aid = getattr(self, attr, None)
            if aid is not None:
                setattr(self, attr, None)
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass

    def _persist_cfg_locked(self) -> None:
        with self._cfg_persist_lock:
            save_bridge_config(self.cfg)

    def _load_fish_mcp_tokens(self) -> str | dict[str, Any] | None:
        raw = self.cfg.get("fish_mcp_oauth_data")
        return raw if raw else None

    def _save_fish_mcp_tokens(self, tokens: dict[str, Any]) -> None:
        with self._cfg_persist_lock:
            if isinstance(tokens, dict) and tokens:
                self.cfg["fish_mcp_oauth_data"] = json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))
            else:
                self.cfg["fish_mcp_oauth_data"] = ""
            save_bridge_config(self.cfg)

    def _is_fish_mcp_authenticated(self) -> bool:
        backend = getattr(self, "fish_mcp_backend", None)
        if backend is None:
            return False
        try:
            return bool(backend.is_authenticated())
        except Exception:
            return False

    @staticmethod
    def _format_short_gpu_label(raw_gpu: str) -> str:
        """Normalize a verbose GPU string (e.g. 'NVIDIA L4', 'NVIDIA A100-SXM4-40GB') to a crisp badge tag."""
        raw = str(raw_gpu or "").strip()
        if not raw:
            return ""
        helper = getattr(colab_s2pro_backend, "format_short_gpu_label", None)
        if callable(helper):
            try:
                out = str(helper(raw) or "").strip()
                if out:
                    return out
            except Exception:
                pass
        up = raw.upper()
        for tok in ("H100", "A100", "L40S", "L40", "L4", "G4", "T4", "V100"):
            if re.search(rf"(?<![A-Z0-9]){re.escape(tok)}(?![A-Z0-9])", up):
                return tok
        cleaned = re.sub(r"^(?:NVIDIA|TESLA|GEFORCE)\s+", "", raw, flags=re.IGNORECASE).strip()
        cleaned = "".join(ch for ch in cleaned if ord(ch) >= 32 and ord(ch) != 127).strip()
        return cleaned[:20]

    @staticmethod
    def _friendly_fish_model_label(model_hdr: str) -> str:
        hdr = str(model_hdr or "s3-pro-free").strip()
        hdr_low = hdr.lower()
        if hdr_low == "s3-pro-free":
            return "S3 Free"
        if hdr_low == "s3-pro":
            return "S3 Pro"
        if hdr_low == "s2.1-pro-free":
            return "2.1 Free"
        if hdr_low == "s2-pro":
            return "s2-pro"
        return hdr

    def _sync_detected_colab_gpu_name_from_backend(self, backend: Any | None = None) -> str:
        """Capture any detected GPU name from `colab_s2pro_backend` into in-memory config (sanitized)."""
        b = backend if backend is not None else getattr(self, "colab_s2pro_backend", None)
        raw = str(getattr(b, "last_gpu_name", "") or "").strip()
        if not raw and b is not None:
            info = getattr(b, "last_health_info", None)
            if isinstance(info, dict):
                raw = str(info.get("gpu") or "").strip()
        if not raw:
            alt = getattr(self, "colab_s2pro", None)
            if alt is not None and alt is not b:
                raw = str(getattr(alt, "last_gpu_name", "") or "").strip()
        clean = "".join(ch for ch in raw.replace("\x00", "") if ord(ch) >= 32 and ord(ch) != 127).strip()[:64]
        if clean and isinstance(getattr(self, "cfg", None), dict):
            self.cfg["colab_s2pro_gpu_name"] = clean
        return clean

    def _resolve_active_colab_gpu_name(self) -> str:
        """Resolve the most authoritative GPU name across live backend state and persisted config."""
        alt = getattr(self, "colab_s2pro", None)
        if alt is not None:
            cand = str(getattr(alt, "last_gpu_name", "") or "").strip()
            if cand:
                return cand
            info = getattr(alt, "last_health_info", None)
            if isinstance(info, dict) and str(info.get("gpu") or "").strip():
                return str(info.get("gpu") or "").strip()
        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is not None:
            cand = str(getattr(backend, "last_gpu_name", "") or "").strip()
            if cand:
                return cand
            info = getattr(backend, "last_health_info", None)
            if isinstance(info, dict) and str(info.get("gpu") or "").strip():
                return str(info.get("gpu") or "").strip()
        return str(self.cfg.get("colab_s2pro_gpu_name", "") or "").strip()

    def _compute_tts_engine_badge_state(self) -> tuple[str, str, str, str]:
        """
        Compute high-contrast TTS engine pill badge state:
        returns `(short_text, bg_hex, fg_hex, tooltip)`.
        """
        cur_fish_hdr = _safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free"))
        friendly_fish = self._friendly_fish_model_label(cur_fish_hdr)
        raw_url = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
        host = ""
        if raw_url:
            try:
                host = str(urlparse(raw_url).hostname or "").strip()
            except Exception:
                host = ""

        if self._is_colab_s2pro_enabled():
            if bool(getattr(self, "_colab_s2pro_offline_warned", False)):
                short_text = f"⚠️ Fish {friendly_fish} (Colab 폴백)"
                host_line = f"\n• Colab 서버: {host} (응답 없음 · 자동 폴백)" if host else "\n• Colab 서버: 응답 없음 · 자동 폴백"
                tooltip = (
                    f"현재 음성(TTS) 엔진: {short_text}{host_line}\n"
                    f"• 대체 Fish 모델: {cur_fish_hdr}\n"
                    "• 클릭하면 설정 → 1단계(음성·인증)에서 Colab 서버를 복구하거나 변경할 수 있습니다."
                )
                return short_text, "#D97706", "#FFFFFF", tooltip

            raw_gpu = self._resolve_active_colab_gpu_name()
            gpu_short = self._format_short_gpu_label(raw_gpu)
            health_info = self._get_colab_health_info_snapshot()
            quant_lbl = self._normalize_colab_quant_label(health_info.get("quantization"))
            lora_name = self._normalize_colab_lora_label(health_info.get("lora"))
            lora_short = Path(lora_name).stem if lora_name else ""
            try:
                lora_scale = float(health_info.get("lora_scale", 0.0) or 0.0)
            except (TypeError, ValueError):
                lora_scale = 0.0

            pill_parts: list[str] = []
            if gpu_short:
                pill_parts.append(gpu_short)
            if quant_lbl:
                pill_parts.append(quant_lbl)
            if lora_short:
                pill_parts.append(f"LoRA:{lora_short[:18]}")
            short_text = f"☁️ Colab S2-Pro ({' · '.join(pill_parts)})" if pill_parts else "☁️ Colab S2-Pro"

            gpu_line = f"\n• GPU: {raw_gpu}" if raw_gpu else "\n• GPU: 연결됨 (모델 자동 감지 중)"
            quant_line = f"\n• 정밀도(양자화): {quant_lbl}" if quant_lbl else ""
            lora_line = (
                f"\n• 활성 LoRA: {lora_name} (scale {lora_scale:.2f})"
                if (lora_name and lora_scale > 0.0)
                else (f"\n• 활성 LoRA: {lora_name}" if lora_name else "")
            )
            host_line = f"\n• 서버 호스트: {host}" if host else ""
            tooltip = (
                "현재 음성(TTS) 엔진: ☁️ Google Colab S2-Pro 전용 서버"
                f"{gpu_line}{quant_line}{lora_line}{host_line}\n"
                "• 상태: 정상 연결 (무료·무제한 44.1kHz 스트리밍)\n"
                "• 클릭하면 설정 → 1단계(음성·인증)가 열립니다."
            )
            return short_text, "#0F766E", "#FFFFFF", tooltip

        if self._should_prefer_fish_mcp():
            short_text = "🐟 Fish MCP"
            tooltip = (
                "현재 음성(TTS) 엔진: 🐟 Fish Audio MCP (공식 OAuth 웹 크레딧)\n"
                "• Fish MCP 경로를 우선 사용 중입니다.\n"
                "• 클릭하면 설정 → 1단계(음성·인증)가 열립니다."
            )
            return short_text, "#4F46E5", "#FFFFFF", tooltip

        cur_fish_low = cur_fish_hdr.lower()
        if cur_fish_low == "s3-pro-free":
            short_text = "🐟 Fish S3 Free"
        elif cur_fish_low == "s3-pro":
            short_text = "🐟 Fish S3 Pro"
        elif cur_fish_low == "s2.1-pro-free":
            short_text = "🐟 Fish 2.1 Free"
        elif cur_fish_low == "s2-pro":
            short_text = "🐟 Fish s2-pro"
        else:
            short_text = f"🐟 Fish ({cur_fish_hdr})"
        if self.is_colab_s2pro_available():
            tooltip = (
                f"현재 음성(TTS) 엔진: {short_text}\n"
                f"• Fish Direct Cloud API 헤더: {cur_fish_hdr} (api.fish.audio)\n"
                "• Colab S2-Pro 전용 서버는 현재 꺼져 있습니다.\n"
                "• 클릭하면 설정 → 1단계(음성·인증)에서 Colab 또는 Fish 모델을 바꿀 수 있습니다."
            )
        else:
            tooltip = (
                f"현재 음성(TTS) 엔진: {short_text}\n"
                f"• Fish Audio Cloud API 모델: {cur_fish_hdr} (api.fish.audio)\n"
                "• 클릭하면 설정 → 1단계(음성·인증)에서 Fish Audio API 키나 웹 크레딧을 설정할 수 있습니다."
            )
        return short_text, "#2563EB", "#FFFFFF", tooltip

    def _get_tts_engine_badge_tooltip(self) -> str:
        tip = str(getattr(self, "_tts_engine_badge_tooltip", "") or "")
        if tip:
            return tip
        return self._compute_tts_engine_badge_state()[3]

    def _update_tts_engine_pills(self) -> None:
        """Synchronize the top-header and live-call-bar color-coded TTS engine pill badges."""
        short_text, bg_hex, fg_hex, tooltip = self._compute_tts_engine_badge_state()
        self._tts_engine_badge_tooltip = tooltip
        for attr in ("lbl_hdr_tts_engine_badge", "lbl_live_tts_badge"):
            lbl = getattr(self, attr, None)
            if lbl is None:
                continue
            try:
                if lbl.winfo_exists():
                    lbl.configure(text=short_text, bg=bg_hex, fg=fg_hex)
            except Exception:
                pass
        self._refresh_colab_gpu_release_button()

    @staticmethod
    def _format_short_mic_name(mic_lbl: str) -> str:
        """Compact a verbose PortAudio mic label (e.g. '[1] 마이크(K66) [MME]') for the live call strip."""
        s = str(mic_lbl or "").strip()
        if not s or s.startswith("("):
            return ""
        s = re.sub(r"\s*\[(?:MME|Windows DirectSound|DirectSound|Windows WASAPI|WASAPI|WDM-KS)\]\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*\(\d+\s*Hz\)\s*$", "", s, flags=re.IGNORECASE).strip()
        return s[:30] + ("…" if len(s) > 30 else "")

    def _get_bridge_mode_chip_tooltip(self) -> str:
        mic = str(self.mic_choice_var.get() or self.cfg.get("mic_input_device", "") or "자동 선택").strip()
        return (
            "현재 통화 입력 모드: 🎙️ PC 마이크 (모드 1)\n"
            f"• 선택된 마이크: {mic}\n"
            "• 클릭하면 설정 → 3단계(통화·오디오)가 열립니다."
        )

    def _get_live_mic_meter_tooltip(self) -> str:
        mic = str(
            getattr(self, "_mic_meter_active_device_label", "")
            or self.mic_choice_var.get()
            or self.cfg.get("mic_input_device", "")
            or "자동 선택"
        ).strip()
        thr = _safe_cfg_float(self.cfg.get("mic_vad_rms_threshold", 0.010), 0.010, 0.001, 0.25)
        return (
            f"활성 PC 마이크: {mic}\n"
            f"• 음성 감지 감도(VAD RMS): {thr:.3f}\n"
            "• 초록색: 말하기 인식 중 / 하늘색: 마이크 입력 감지됨 / 노란색: 8초 이상 무음"
        )

    def _set_live_mic_bar_visual(
        self,
        bar_px: int,
        fill_hex: str,
        *,
        text_fg: str | None = None,
        text: str | None = None,
    ) -> None:
        """Update the live call mic meter canvas bar and label color on the Tk main thread."""
        if getattr(self, "_closing", False):
            return
        if text is not None:
            try:
                self.companion_meter_var.set(text)
            except Exception:
                pass
        lbl = getattr(self, "lbl_live_mic_meter", None)
        if lbl is not None and text_fg is not None:
            try:
                if lbl.winfo_exists():
                    lbl.configure(fg=text_fg)
            except Exception:
                pass
        cvs = getattr(self, "_live_mic_bar_canvas", None)
        rect_id = getattr(self, "_live_mic_bar_rect_id", None)
        if cvs is not None and rect_id is not None:
            try:
                if cvs.winfo_exists():
                    clamped = max(0, min(94, int(bar_px)))
                    cvs.coords(rect_id, 1, 1, 1 + clamped, 11)
                    cvs.itemconfigure(rect_id, fill=fill_hex)
                    thresh_id = getattr(self, "_live_mic_bar_thresh_id", None)
                    if thresh_id is not None:
                        vad_thr = _safe_cfg_float(self.cfg.get("mic_vad_rms_threshold", 0.010), 0.010, 0.001, 0.25)
                        tx = 1 + max(4, min(90, int(round(min(1.0, math.sqrt(vad_thr / 0.08)) * 94))))
                        cvs.coords(thresh_id, tx, 1, tx, 11)
            except Exception:
                pass

    def start_companion_session(self) -> bool:
        """Start Mode 1 (PC Mic) session cleanly if not already running."""
        if self.companion_running:
            return True
        if getattr(self, "_momotalk_char_activated", False) and getattr(self, "_call_ui_state", "idle") == "idle":
            self.start_momotalk_call()
        else:
            self.toggle_companion_mode()
        return bool(self.companion_running)

    def _has_preserved_s2pro_gpu_session(self) -> bool:
        """Return True if a preserved or local Colab S2-Pro CLI GPU session (`ba-s2pro`) is active."""
        if not self.is_colab_s2pro_available():
            return False
        raw_pres = getattr(self, "_s2pro_preserved_session", None)
        if not isinstance(raw_pres, dict):
            cfg_d = getattr(self, "cfg", None)
            cand = cfg_d.get("colab_s2pro_preserved_session") if isinstance(cfg_d, dict) else None
            raw_pres = cand if isinstance(cand, dict) else None
        if isinstance(raw_pres, dict) and (raw_pres.get("session_id") or raw_pres.get("endpoint") or raw_pres.get("gpu_type")):
            return True
        has_local_fn = getattr(colab_s2pro_backend, "_has_local_colab_cli_session", None)
        if callable(has_local_fn):
            try:
                return bool(has_local_fn())
            except Exception:
                return False
        return False

    def _refresh_colab_gpu_release_button(self) -> None:
        """Show the top-bar `🛑 GPU 반납` shortcut while Colab S2-Pro is active OR a local S2-Pro GPU is preserved."""
        btn = getattr(self, "btn_hdr_colab_gpu_release", None)
        if btn is None:
            return
        try:
            active = self._is_colab_s2pro_enabled() or self._has_preserved_s2pro_gpu_session()
            is_mapped = bool(btn.winfo_manager())
            if active and not is_mapped:
                anchor = getattr(self, "btn_hdr_tools", None)
                if anchor is not None:
                    btn.pack(side="right", padx=(0, 6), before=anchor)
                else:
                    btn.pack(side="right", padx=(0, 6))
            elif (not active) and is_mapped:
                btn.pack_forget()
        except Exception:
            pass

    def request_colab_gpu_release_ui(self) -> None:
        """Interactive confirmation + non-blocking remote Colab GPU release triggered from header or Tools menu."""
        s2_enabled = self._is_colab_s2pro_enabled()
        has_preserved = self._has_preserved_s2pro_gpu_session()
        if (not s2_enabled) and (not has_preserved):
            messagebox.showinfo(
                "Colab GPU 반납",
                "현재 Colab S2-Pro 전용 서버가 활성화되어 있지 않습니다.",
                parent=self.root,
            )
            return
        has_local_cli = False
        has_local_fn = getattr(colab_s2pro_backend, "_has_local_colab_cli_session", None)
        if callable(has_local_fn):
            try:
                has_local_cli = bool(has_local_fn())
            except Exception:
                has_local_cli = False
        if (not str(self.cfg.get("colab_s2pro_api_key", "") or "").strip()) and (not has_local_cli) and (not has_preserved):
            messagebox.showwarning(
                "Colab GPU 반납",
                "인증 토큰(Key)이 설정되어 있지 않아 원격 GPU 반납을 실행할 수 없습니다.\n"
                "설정에서 인증 토큰을 확인하거나 Colab [2단계 셀(GPU 반납)]을 직접 실행해 주세요.",
                parent=self.root,
            )
            return
        confirm_body = (
            "보존된 Colab S2-Pro GPU 세션을 종료하고 GPU를 반납할까요?\n\n"
            "(다음에 다시 쓰려면 [코랩 연결] 또는 2_코랩_실행하기.bat 을 실행하면 됩니다.)"
            if (has_preserved and not s2_enabled)
            else "현재 실행 중인 Colab S2-Pro GPU 서버를 원격으로 종료하고 GPU를 반납할까요?\n\n"
            "(다음에 다시 쓰려면 2_코랩_실행하기.bat 또는 Colab 1단계 셀을 실행하면 됩니다.)"
        )
        if not messagebox.askyesno(
            "Colab GPU 원격 반납",
            confirm_body,
            parent=self.root,
        ):
            return

        btn = getattr(self, "btn_hdr_colab_gpu_release", None)
        if btn is not None:
            try:
                btn.configure(state="disabled", text="🛑 반납 중...")
            except Exception:
                pass

        def _worker() -> None:
            ok, msg = self.colab_s2pro_shutdown_gpu(unassign=True, timeout=10.0)

            def _apply() -> None:
                if btn is not None:
                    try:
                        btn.configure(state="normal", text="🛑 GPU 반납")
                    except Exception:
                        pass
                if getattr(self, "_closing", False):
                    return
                try:
                    if ok:
                        messagebox.showinfo("Colab GPU 반납 완료", msg, parent=self.root)
                    else:
                        messagebox.showwarning("Colab GPU 반납 안내", msg, parent=self.root)
                except Exception:
                    pass

            try:
                self._schedule_ui(_apply)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="colab-gpu-release-ui").start()

    def _prewarm_colab_s2pro_current_char(
        self,
        *,
        char_override: dict[str, Any] | None = None,
        override_url: str | None = None,
        override_key: str | None = None,
    ) -> None:
        """Asynchronously upload/cache the active character's S2-Pro reference before first speech."""
        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is None:
            return
        if override_url is None and not self._is_colab_s2pro_enabled():
            return
        c = char_override if isinstance(char_override, dict) else getattr(self, "current_char", None)
        cid = str((c.get("id") if isinstance(c, dict) else None) or getattr(self, "current_char_id", "") or "").strip()
        if not cid:
            return
        try:
            rlang = self._get_reply_language()
            backend.prewarm_character_reference_async(
                cid,
                rlang,
                char_data=c if isinstance(c, dict) else None,
                override_url=override_url,
                override_key=override_key,
            )
            swap_fn = getattr(backend, "ensure_character_lora_async", None)
            if callable(swap_fn):
                cfg = getattr(self, "cfg", None)
                l_mode = str((cfg.get("colab_s2pro_lora_mode", "auto") if isinstance(cfg, dict) else "auto") or "auto").strip()
                try:
                    l_scale = float((cfg.get("colab_s2pro_lora_scale", 1.0) if isinstance(cfg, dict) else 1.0) or 1.0)
                except (TypeError, ValueError):
                    l_scale = 1.0

                def _on_swap_done(_res: dict[str, Any]) -> None:
                    try:
                        if hasattr(self, "_schedule_ui") and hasattr(self, "_refresh_companion_badges"):
                            self._schedule_ui(self._refresh_companion_badges)
                    except Exception:
                        pass

                swap_fn(
                    cid,
                    rlang,
                    lora_mode=l_mode,
                    lora_scale=l_scale,
                    override_url=override_url,
                    override_key=override_key,
                    on_complete=_on_swap_done,
                )
        except Exception:
            pass

    def _has_fish_tts_credentials(self, overrides: dict[str, Any] | None = None) -> bool:
        api_key = (
            str(overrides.get("fish_api_key", "") or "").strip()
            if (isinstance(overrides, dict) and "fish_api_key" in overrides)
            else str(self.cfg.get("fish_api_key", "") or "").strip()
        )
        return bool(
            self._is_colab_s2pro_enabled(overrides=overrides)
            or api_key
            or self._is_fish_mcp_authenticated()
        )

    def _is_tts_cache_enabled(self, overrides: dict[str, Any] | None = None) -> bool:
        if isinstance(overrides, dict) and "fish_tts_cache_enabled" in overrides:
            enabled = bool(overrides.get("fish_tts_cache_enabled"))
            cache = getattr(self, "tts_cache", None)
            return enabled and (cache is not None)
        enabled = bool(self.cfg.get("fish_tts_cache_enabled", True))
        cache = getattr(self, "tts_cache", None)
        if cache is not None:
            cache.enabled = enabled
        return enabled and (cache is not None)

    def _should_prefer_fish_mcp(self, overrides: dict[str, Any] | None = None) -> bool:
        if not self._is_fish_mcp_authenticated():
            return False
        if isinstance(overrides, dict) and "fish_api_key" in overrides:
            has_api_key = bool(str(overrides.get("fish_api_key", "") or "").strip())
        else:
            has_api_key = bool(str(self.cfg.get("fish_api_key", "") or "").strip())
        if isinstance(overrides, dict) and "fish_mcp_primary_mode" in overrides:
            mcp_primary = bool(overrides.get("fish_mcp_primary_mode"))
        else:
            mcp_primary = bool(self.cfg.get("fish_mcp_primary_mode", False))
        return mcp_primary or (not has_api_key)

    def _can_fallback_to_fish_mcp(self, overrides: dict[str, Any] | None = None) -> bool:
        if isinstance(overrides, dict) and "fish_mcp_fallback_enabled" in overrides:
            fb_on = bool(overrides.get("fish_mcp_fallback_enabled"))
        else:
            fb_on = bool(self.cfg.get("fish_mcp_fallback_enabled", True))
        return fb_on and self._is_fish_mcp_authenticated()

    def _make_ephemeral_colab_backend(self, overrides: dict[str, Any] | None) -> Any:
        """Create an isolated temporary `ColabS2ProBackend` when ephemeral Voice Test overrides Colab URL/Key."""
        if ColabS2ProBackend is None or not isinstance(overrides, dict) or "colab_s2pro_url" not in overrides:
            return None
        eff_url = str(overrides.get("colab_s2pro_url", "") or "").strip()
        eff_key = str(overrides.get("colab_s2pro_api_key", self.cfg.get("colab_s2pro_api_key", "")) or "").strip()
        eff_steam = str(overrides.get("steam_game_dir", self.cfg.get("steam_game_dir", "")) or "").strip()
        cfg_url = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
        cfg_key = str(self.cfg.get("colab_s2pro_api_key", "") or "").strip()
        cfg_steam = str(self.cfg.get("steam_game_dir", "") or "").strip()
        if eff_url == cfg_url and eff_key == cfg_key and eff_steam == cfg_steam:
            return None
        return ColabS2ProBackend(
            url_getter=lambda u=eff_url: u,
            api_key_getter=lambda k=eff_key: k,
            steam_dir_getter=lambda s=eff_steam: s,
            log_cb=self.log,
        )

    def fish_mcp_has_cached_balance(self) -> bool:
        backend = getattr(self, "fish_mcp_backend", None)
        if backend is None:
            return False
        try:
            bal = backend.get_cached_balance()
            return isinstance(bal, dict) and bal.get("remaining_credits") is not None
        except Exception:
            return False

    def fish_mcp_is_login_in_progress(self) -> bool:
        backend = getattr(self, "fish_mcp_backend", None)
        if backend is None or not hasattr(backend, "is_login_in_progress"):
            return False
        try:
            return bool(backend.is_login_in_progress())
        except Exception:
            return False

    def fish_mcp_cancel_login(self) -> None:
        backend = getattr(self, "fish_mcp_backend", None)
        if backend is None or not hasattr(backend, "cancel_login"):
            return
        try:
            backend.cancel_login()
        except Exception:
            pass

    def get_fish_mcp_ui_status(self) -> tuple[bool, str]:
        if not self._is_fish_mcp_authenticated():
            return False, "미연결"
        bal = None
        try:
            bal = self.fish_mcp_backend.get_cached_balance()
        except Exception:
            bal = None
        if isinstance(bal, dict) and bal.get("remaining_credits") is not None:
            rem = int(bal["remaining_credits"])
            plan = str(bal.get("plan") or "").strip()
            plan_txt = f" ({plan})" if plan and plan.lower() != "unknown" else ""
            return True, f"연결됨{plan_txt} · 남은 웹 크레딧: {rem:,} B"
        return True, "연결됨 · 잔액 미조회 (새로고침 클릭)"

    def fish_mcp_login_blocking(
        self,
        *,
        status_cb: Any = None,
        cancel_check: Any = None,
        force_new_client: bool = False,
    ) -> tuple[bool, str]:
        def _emit_status(text: str) -> None:
            if callable(status_cb):
                try:
                    status_cb(text)
                except Exception:
                    pass

        def _is_cancelled() -> bool:
            if callable(cancel_check):
                try:
                    return bool(cancel_check())
                except Exception:
                    return False
            return False

        try:
            if _is_cancelled():
                return False, "OAuth 로그인이 취소되었습니다."
            self.fish_mcp_backend.login_interactive(
                timeout_sec=180.0,
                status_cb=status_cb,
                cancel_check=cancel_check,
                force_new_client=force_new_client,
            )
            self._fish_mcp_fallback_logged = False
            self._fish_mcp_auth_warned = False
            self._fish_mcp_quota_warned = False
            bal_note = ""
            if not _is_cancelled():
                _emit_status("크레딧 잔액 동기화 중...")
                try:
                    bal = self.fish_mcp_backend.get_credit_balance(force_refresh=True)
                    rem = bal.get("remaining_credits")
                    plan = str(bal.get("plan") or "").strip()
                    if rem is not None:
                        plan_txt = f" ({plan})" if plan and plan.lower() != "unknown" else ""
                        bal_note = f"\n남은 웹 크레딧{plan_txt}: {int(rem):,} B"
                        self.log(f"💳 [Fish Audio MCP] 연결됨{plan_txt} · 남은 웹 크레딧: {int(rem):,} B")
                    else:
                        raw_obj = bal.get("raw")
                        raw_keys = sorted(raw_obj.keys()) if isinstance(raw_obj, dict) else []
                        self.log(f"[Fish MCP 잔액 초기 조회 경고] 잔액 수치를 찾지 못했습니다 (keys={raw_keys})")
                        bal_note = "\n(참고: 계정은 연결되었으나 서버 응답에서 크레딧 수치를 찾지 못했습니다. [잔액 새로고침]을 눌러 다시 확인해 주세요.)"
                except Exception as bal_exc:
                    safe_bal_err = _redact_secrets(str(bal_exc), extra_secrets=self._active_secret_values())
                    self.log(f"[Fish MCP 잔액 초기 조회 오류] {safe_bal_err}")
                    bal_note = f"\n(초기 잔액 조회 실패: {safe_bal_err}\n[잔액 새로고침] 버튼을 눌러 다시 시도해 주세요.)"
            self.log("🔐 [Fish Audio MCP] 공식 OAuth 웹 크레딧 계정 연결이 완료되었습니다.")
            return True, f"Fish Audio 공식 MCP 웹 크레딧 계정 연결이 완료되었습니다!{bal_note}"
        except Exception as exc:
            err_msg = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self.log(f"[Fish Audio MCP 로그인 오류] {err_msg}")
            return False, err_msg

    def fish_mcp_refresh_balance_blocking(self) -> tuple[bool, str]:
        if not self._is_fish_mcp_authenticated():
            return False, "먼저 Fish Audio 공식 MCP 웹 크레딧에 로그인해 주세요."
        try:
            bal = self.fish_mcp_backend.get_credit_balance(force_refresh=True)
            rem = bal.get("remaining_credits")
            plan = str(bal.get("plan") or "").strip()
            if rem is not None:
                plan_txt = f" ({plan})" if plan and plan.lower() != "unknown" else ""
                msg = f"연결됨{plan_txt} · 남은 웹 크레딧: {int(rem):,} B"
                self.log(f"💳 [Fish Audio MCP] {msg}")
                return True, msg
            raw_obj = bal.get("raw")
            raw_keys = sorted(raw_obj.keys()) if isinstance(raw_obj, dict) else []
            err_msg = (
                "크레딧 잔액을 동기화하지 못했습니다 (서버 응답에 잔액 수치 미포함). "
                "잠시 후 [잔액 새로고침]을 다시 시도해 주세요."
            )
            self.log(f"[Fish Audio MCP 잔액 파싱 실패] keys={raw_keys}")
            return False, err_msg
        except Exception as exc:
            err_msg = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self.log(f"[Fish Audio MCP 잔액 조회 오류] {err_msg}")
            return False, err_msg

    def fish_mcp_logout(self) -> None:
        self.fish_mcp_backend.logout()
        self._fish_mcp_fallback_logged = False
        self._fish_mcp_auth_warned = False
        self._fish_mcp_quota_warned = False
        self.log("🔌 [Fish Audio MCP] OAuth 연결을 해제하고 저장된 토큰을 삭제했습니다.")

    def get_tts_cache_stats(self) -> dict[str, Any]:
        cache = getattr(self, "tts_cache", None)
        if cache is None:
            return {"file_count": 0, "total_bytes": 0, "total_mb": 0.0, "enabled": False}
        return cache.stats()

    def clear_tts_cache(self) -> int:
        cache = getattr(self, "tts_cache", None)
        if cache is None:
            return 0
        removed = int(cache.clear())
        self.log(f"🗑️ [로컬 TTS 캐시] 캐시 파일 {removed}개를 삭제했습니다.")
        return removed

    @property
    def http_client(self) -> httpx.Client:
        """Lazily create persistent Keep-Alive Fish Audio HTTP pool on first network use."""
        if self._http_client is not None:
            return self._http_client
        with self._http_client_lock:
            if self._http_client is None:
                self._http_client = httpx.Client(
                    verify=True,
                    follow_redirects=False,
                    timeout=httpx.Timeout(25.0, connect=8.0),
                    limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120.0),
                )
            return self._http_client

    def _bring_to_front(self) -> None:
        """Guarantee the window appears immediately on top of Explorer / IDE on Windows 11."""
        try:
            self.root.update_idletasks()
            self.root.state("normal")
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            self.root.lift()
            self.root.focus_force()
            if os.name == "nt":
                frame_hex = self.root.wm_frame()
                hwnd = int(frame_hex, 16) if frame_hex and frame_hex != "0x0" else self.root.winfo_id()
                ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                ctypes.windll.user32.ShowWindow(hwnd, 5)  # SW_SHOW
                ctypes.windll.user32.SetForegroundWindow(hwnd)
            aid = self.root.after(
                600,
                lambda: (not getattr(self, "_closing", False)) and self.root.attributes("-topmost", False),
            )
            self._startup_after_ids.append(aid)
        except Exception:
            pass

    @property
    def current_char(self) -> dict:
        return self.characters.get(self.current_char_id) or {
            "id": "Aru",
            "name_kr": "리쿠하치마 아루",
            "name_jp": "陸八魔アル",
            "school": "게헨나 학원",
            "club": "흥신소 68 (사장)",
            "user_title_jp": "先生",
            "persona": {},
        }

    def _read_tk_var_safe(self, var_attr: str, fallback: Any) -> Any:
        if threading.current_thread() is threading.main_thread() and hasattr(self, var_attr):
            try:
                return getattr(self, var_attr).get()
            except Exception:
                pass
        return fallback

    def _get_reply_language(self) -> str:
        raw = self._read_tk_var_safe("reply_language_var", self.cfg.get("reply_language", "ja"))
        val = str(raw or "ja").strip().lower()
        return "ko" if val == "ko" else "ja"

    def _voice_lang_code(self) -> str:
        return "KR" if self._get_reply_language() == "ko" else "JP"

    def _get_saved_voice_id(
        self,
        char_id: str | None = None,
        reply_lang: str | None = None,
        allow_jp_fallback: bool = False,
    ) -> str:
        cid = char_id or self.current_char_id
        rlang = reply_lang or self._get_reply_language()
        if rlang == "ko":
            kr_id = extract_model_id(str((self.cfg.get("saved_voices_kr") or {}).get(cid) or ""))
            if kr_id:
                return kr_id
            if allow_jp_fallback:
                return extract_model_id(str((self.cfg.get("saved_voices") or {}).get(cid) or ""))
            return ""
        return extract_model_id(str((self.cfg.get("saved_voices") or {}).get(cid) or ""))

    def _set_saved_voice_id(
        self,
        char_id: str,
        model_id: str,
        reply_lang: str | None = None,
        *,
        allow_cross_lang_duplicate: bool = False,
    ) -> bool:
        clean_id = extract_model_id(model_id)
        if not char_id or not clean_id:
            return False
        rlang = reply_lang or self._get_reply_language()
        is_ko = rlang == "ko"
        bucket = "saved_voices_kr" if is_ko else "saved_voices"
        other_bucket = "saved_voices" if is_ko else "saved_voices_kr"
        if not allow_cross_lang_duplicate:
            other_id = extract_model_id(str((self.cfg.get(other_bucket) or {}).get(char_id) or ""))
            if other_id and clean_id == other_id:
                target_lbl = "한국어(KR)" if is_ko else "일본어(JP)"
                other_lbl = "일본어(JP)" if is_ko else "한국어(KR)"
                msg = (
                    f"⚠️ [음성 ID 언어 보호] '{char_id}'의 {target_lbl} 슬롯에 "
                    f"{other_lbl} 보이스 ID({clean_id[:8]}…)가 덮어씌워지는 것을 차단했습니다."
                )
                _BRIDGE_LOGGER.warning(msg)
                try:
                    if hasattr(self, "log") and callable(self.log):
                        self.log(msg)
                except Exception:
                    pass
                return False
        self.cfg.setdefault(bucket, {})[char_id] = clean_id
        return True

    def _get_student_voice_link_flags(self, entry_or_cid: str) -> tuple[bool, bool]:
        """Return `(has_jp_voice, has_kr_voice)` Fish Audio link flags for a student's base character ID."""
        ent = self.momotalk_entry_map.get(entry_or_cid)
        bcid = str((ent or {}).get("base_cid") or entry_or_cid or "").strip()
        if not bcid:
            return False, False
        jp_id = self._get_saved_voice_id(bcid, reply_lang="ja", allow_jp_fallback=False)
        kr_id = self._get_saved_voice_id(bcid, reply_lang="ko", allow_jp_fallback=False)
        return bool(jp_id), bool(kr_id)

    def _get_resolved_ba_game_dir(self) -> Path:
        return resolve_ba_game_dir(cfg=self.cfg)

    def _apply_steam_game_dir(self, new_dir: str | Path) -> bool:
        """Persist a validated Steam Blue Archive directory and refresh MomoTalk assets/caches."""
        cand = str(new_dir or "").strip()
        if cand and not is_valid_ba_game_dir(cand):
            return False
        norm_val = str(Path(cand).parent if cand and Path(cand).name.lower() == "bluearchive_data" else cand)
        self.cfg["steam_game_dir"] = norm_val
        self._persist_cfg_locked()
        clear_steam_voice_availability_cache()
        if hasattr(self, "momotalk_assets") and self.momotalk_assets is not None:
            self.momotalk_assets.set_ba_root_hint(norm_val or None)
            self._start_momotalk_assets_index_async()
        self._refresh_momotalk_header_and_cards()
        return True

    def _has_active_language_voice_link(self, entry_or_cid: str) -> bool:
        """Return True when the student has a Fish Audio voice link for the CURRENT active language (JP or KR)."""
        has_jp, has_kr = self._get_student_voice_link_flags(entry_or_cid)
        return has_kr if self._get_reply_language() == "ko" else has_jp

    def _get_active_voice_gen_state(self, char_id: str, lang_up: str) -> tuple[str, str] | None:
        with self._voice_gen_lock:
            hit = self._voice_gen_inflight.get((char_id, lang_up))
            if hit is not None:
                return hit
            other = "JP" if lang_up == "KR" else "KR"
            return self._voice_gen_inflight.get((char_id, other))

    def _has_student_voice_link(self, entry_or_cid: str) -> bool:
        """Return True when either a Japanese or Korean Fish Audio voice link is configured for the student."""
        has_jp, has_kr = self._get_student_voice_link_flags(entry_or_cid)
        return has_jp or has_kr

    def _format_voice_link_tooltip(self, entry_or_cid: str) -> str:
        has_jp, has_kr = self._get_student_voice_link_flags(entry_or_cid)
        langs: list[str] = []
        if has_jp:
            langs.append("🇯🇵 일본어")
        if has_kr:
            langs.append("🇰🇷 한국어")
        if not langs:
            return ""
        extra_alt = ""
        ent = self.momotalk_entry_map.get(entry_or_cid)
        bcid = str((ent or {}).get("base_cid") or entry_or_cid or "").strip()
        ch = self.characters.get(bcid) or {}
        alts = ch.get("alt_voice_personas") if isinstance(ch, dict) else None
        if isinstance(alts, dict):
            alt_notes: list[str] = []
            for ak, spec in alts.items():
                if not isinstance(spec, dict):
                    continue
                slot_id = str(spec.get("voice_slot_id") or f"{bcid}_{ak.capitalize()}").strip()
                ajp = bool(self._get_saved_voice_id(slot_id, reply_lang="ja", allow_jp_fallback=False))
                akr = bool(self._get_saved_voice_id(slot_id, reply_lang="ko", allow_jp_fallback=False))
                if ajp or akr:
                    alangs = "/".join(x for x, ok in (("JP", ajp), ("KR", akr)) if ok)
                    alt_notes.append(f"🎭 {ak.upper()}({alangs})")
            if alt_notes:
                extra_alt = f" · {' '.join(alt_notes)}"
        return f"💗 Fish Audio 목소리 연결됨 ({' · '.join(langs)}{extra_alt})"

    def _get_momotalk_heart_photo(self, size: int = 22, enqueue: bool = True) -> tuple[tk.PhotoImage | None, bool]:
        """Resolve Blue Archive MomoTalk right-edge pink heart icon (Steam asset or crisp procedural fallback)."""
        return self._resolve_momotalk_photo("ui", "heart", size=size, bg_hex="#FFFFFF", ring_hex="#FB7390", enqueue=enqueue)

    def _char_ref_paths(self, char_id: str | None = None, lang: str | None = None) -> tuple[Path, Path]:
        cid = str(char_id or self.current_char_id or "").strip()
        if not is_safe_entity_id(cid):
            raise ValueError(f"Invalid or unsafe character_id: {cid!r}")
        lang_up = str(lang or self._voice_lang_code()).strip().upper()
        if lang_up not in ("JP", "KR"):
            raise ValueError(f"Invalid voice language code: {lang_up!r}")
        user_models_root = get_user_models_dir().resolve()
        user_dir = (user_models_root / cid / lang_up).resolve()
        if not user_dir.is_relative_to(user_models_root):
            raise ValueError(f"Path traversal blocked for character_id={cid!r}")
        user_wav = user_dir / f"{cid}_{lang_up}_FishAudio_Reference.wav"
        legacy_models_root = (ROOT_DIR / "models").resolve()
        legacy_dir = (legacy_models_root / cid / lang_up).resolve()
        if legacy_dir.is_relative_to(legacy_models_root):
            legacy_wav = legacy_dir / f"{cid}_{lang_up}_FishAudio_Reference.wav"
            if legacy_wav.exists() and not legacy_wav.is_symlink() and not user_wav.exists():
                return legacy_wav, legacy_dir / "fish_samples"
        return user_wav, user_dir / "fish_samples"

    def _is_audio_pipeline_active(self) -> bool:
        return bool(self.running or self.companion_running)

    @staticmethod
    def _fix_korean_ime_shortcuts(event: tk.Event):
        if event.keysym.lower() in ("v", "c", "x", "a"):
            return None
        w = event.widget
        if event.keycode == 86:
            w.event_generate("<<Paste>>")
            return "break"
        if event.keycode == 67:
            w.event_generate("<<Copy>>")
            return "break"
        if event.keycode == 88:
            w.event_generate("<<Cut>>")
            return "break"
        if event.keycode == 65:
            w.selection_range(0, tk.END)
            return "break"
        return None

    def _inc_pa_stream(self) -> None:
        with self._pa_lock:
            self._active_pa_streams += 1

    def _dec_pa_stream(self) -> None:
        with self._pa_lock:
            self._active_pa_streams = max(0, self._active_pa_streams - 1)

    def _close_pa_stream(self, stream: sd.OutputStream | sd.InputStream | None) -> None:
        if stream is None:
            return
        try:
            try:
                stream.stop()
            finally:
                stream.close()
        except Exception:
            pass
        finally:
            self._dec_pa_stream()

    def _refresh_audio_devices_data_only(self, reinit_portaudio: bool = False) -> None:
        """Thread-safe PortAudio device re-enumeration without touching any Tkinter widget or StringVar."""
        if reinit_portaudio and not self._is_audio_pipeline_active():
            for _ in range(18):
                with self._pa_lock:
                    if self._active_pa_streams == 0:
                        break
                time.sleep(0.025)
            with self._pa_lock:
                if not self._is_audio_pipeline_active() and self._active_pa_streams == 0:
                    try:
                        sd._terminate()
                        sd._initialize()
                    except Exception:
                        pass

        inputs, outputs = list_audio_devices()
        in_map = {lbl: (idx, sr) for idx, lbl, sr in inputs}
        out_map = {lbl: (idx, sr) for idx, lbl, sr in outputs}
        primary_outputs = list_primary_output_labels(outputs)
        trigger_outputs = list_trigger_output_labels(outputs)
        mic_inputs = [m for m in list_microphone_labels(inputs) if not is_virtual_loopback_mic_label(m)]
        self.inputs = inputs
        self.outputs = outputs
        self.in_map = in_map
        self.out_map = out_map
        self.primary_outputs = primary_outputs
        self.trigger_outputs = trigger_outputs
        self.mic_inputs = mic_inputs

    def refresh_audio_devices(self, reinit_portaudio: bool = True, log_info: bool = False) -> None:
        """Re-enumerate audio endpoints safely (recovering from USB/HDMI hotplug index shifts)."""
        self._refresh_audio_devices_data_only(reinit_portaudio=reinit_portaudio)
        if threading.current_thread() is not threading.main_thread():
            self._schedule_ui(lambda li=log_info: self.refresh_audio_devices(reinit_portaudio=False, log_info=li))
            return

        in_labels = list(self.in_map.keys())
        if self.cmb_in is not None:
            self.cmb_in["values"] = in_labels
        if self.cmb_mic is not None:
            self.cmb_mic["values"] = self.mic_inputs
        if self.cmb_out is not None:
            self.cmb_out["values"] = self.primary_outputs
        if self.cmb_out_m1 is not None:
            self.cmb_out_m1["values"] = self.primary_outputs
        if self.cmb_trig is not None:
            self.cmb_trig["values"] = self.trigger_outputs

        # Resolve microphone input (Mode 1) — never bind virtual cables/loopback as PC mic
        prev_mic = self.mic_choice_var.get().strip() or str(self.cfg.get("mic_input_device") or "").strip()
        if prev_mic.startswith("(") or is_virtual_loopback_mic_label(prev_mic):
            prev_mic = ""
        valid_mics = [m for m in self.mic_inputs if not is_virtual_loopback_mic_label(m)]
        matched_mic = match_device_label_by_name(prev_mic, valid_mics, require_same_api=False)
        if matched_mic:
            self.mic_choice_var.set(matched_mic)
        elif valid_mics:
            self.mic_choice_var.set(valid_mics[0])
        else:
            self.mic_choice_var.set("(연결된 물리 마이크 없음)")

        # Resolve primary output (never Sound Mapper or 25G64; fallback to Realtek/headphones)
        prev_out = self.out_choice_var.get().strip() or str(self.cfg.get("primary_output_device") or "").strip()
        matched_out = match_device_label_by_name(prev_out, self.primary_outputs, require_same_api=False)
        if matched_out:
            self.out_choice_var.set(matched_out)
        else:
            def_out = pick_default_real_output(self.outputs)
            chosen_out = next((lbl for idx, lbl, _ in self.outputs if idx == def_out and lbl in self.primary_outputs), "")
            if not chosen_out and self.primary_outputs:
                chosen_out = self.primary_outputs[0]
            if chosen_out:
                self.out_choice_var.set(chosen_out)

        primary_idx = self.out_map.get(self.out_choice_var.get(), (None, 44100))[0]

        # Resolve secondary trigger output (ANMITE WASAPI first)
        prev_trig = self.trigger_out_choice_var.get().strip() or str(self.cfg.get("proactive_trigger_device") or "").strip()
        matched_trig = match_device_label_by_name(prev_trig, self.trigger_outputs, require_same_api=False)
        if matched_trig:
            self.trigger_out_choice_var.set(matched_trig)
        else:
            def_trig = pick_default_trigger_output(self.outputs, primary_out_idx=primary_idx)
            chosen_trig = next(
                (lbl for idx, lbl, _ in self.outputs if idx == def_trig and lbl in self.trigger_outputs),
                "",
            )
            if not chosen_trig and self.trigger_outputs:
                chosen_trig = self.trigger_outputs[0]
            if chosen_trig:
                self.trigger_out_choice_var.set(chosen_trig)

        if log_info:
            self.log(
                f"🔄 [오디오 장치 새로고침] 출력='{self.out_choice_var.get()}' | 트리거='{self.trigger_out_choice_var.get()}'"
            )

    def _on_click_refresh_devices(self) -> None:
        prev_mic = self.mic_choice_var.get().strip()
        had_mic_err = bool(self._companion_mic_error)
        self.refresh_audio_devices(reinit_portaudio=not self._is_audio_pipeline_active(), log_info=True)
        self.save_settings_ui(silent=True)
        new_mic = self.mic_choice_var.get().strip()
        if (
            self.companion_running
            and new_mic
            and not new_mic.startswith("(")
            and not is_virtual_loopback_mic_label(new_mic)
            and new_mic in self.in_map
            and (new_mic != prev_mic or had_mic_err or not self.mic_stt.running)
        ):
            self._restart_companion_mic_nonblocking(new_mic)

    def refresh_devices(self) -> None:
        self._on_click_refresh_devices()

    def _init_device_choices(self) -> None:
        self.refresh_audio_devices(reinit_portaudio=False, log_info=False)

    def _start_momotalk_assets_index_async(self) -> None:
        if getattr(self, "_closing", False):
            return
        with self._bg_asset_cond:
            self._bg_asset_reindex_requested = True
            cur_t = self._bg_asset_thread
            if cur_t is not None and cur_t.is_alive():
                self._bg_asset_cond.notify_all()
                return
            t = threading.Thread(
                target=self._momotalk_asset_worker_loop,
                daemon=True,
                name="momotalk-asset-worker",
            )
            self._bg_asset_thread = t
        t.start()

    def _resolve_portrait_char_data(self, key: str) -> dict[str, Any]:
        ent = self.momotalk_entry_map.get(key)
        if ent is not None:
            base = dict(self.characters.get(ent["base_cid"]) or {})
            base["id"] = ent["base_cid"]
            base["entry_id"] = ent["entry_id"]
            base["name_kr"] = ent.get("name_kr") or base.get("name_kr") or key
            base["portrait_tokens"] = list(ent.get("portrait_tokens") or [])
            return base
        return dict(self.characters.get(key) or {"id": key, "entry_id": key, "name_kr": key, "school": ""})

    def _momotalk_asset_worker_loop(self) -> None:
        last_refresh = 0.0
        dirty = False
        while not getattr(self, "_closing", False):
            do_reindex = False
            item: tuple[str, str, int, str] | None = None
            with self._bg_asset_cond:
                while (
                    (not self._bg_asset_reindex_requested)
                    and (not self._bg_asset_deque)
                    and (not getattr(self, "_closing", False))
                ):
                    if dirty and (time.monotonic() - last_refresh) >= 0.08:
                        dirty = False
                        last_refresh = time.monotonic()
                        self._trigger_bg_assets_refresh()
                    self._bg_asset_cond.wait(timeout=0.14)
                if getattr(self, "_closing", False):
                    break
                if self._bg_asset_reindex_requested:
                    self._bg_asset_reindex_requested = False
                    do_reindex = True
                elif self._bg_asset_deque:
                    item = self._bg_asset_deque.popleft()
                    self._bg_asset_inflight = item
            if do_reindex:
                try:
                    self.momotalk_assets.ensure_index()
                except Exception:
                    pass
                if getattr(self, "_closing", False):
                    break
                self._schedule_ui(self._on_momotalk_assets_indexed)
                continue
            if item is None:
                continue

            kind, key, size, ring_hex = item
            try:
                if kind == "portrait":
                    ch = self._resolve_portrait_char_data(key)
                    self.momotalk_assets.get_portrait_png(
                        ch,
                        size=size,
                        bg_rgb=None,
                        ring_rgb=self._hex_to_rgb(ring_hex),
                        use_steam_if_unindexed=True,
                        cached_only=False,
                    )
                elif kind == "school":
                    self.momotalk_assets.get_school_icon_png(
                        key,
                        size=size,
                        use_steam_if_unindexed=True,
                        cached_only=False,
                    )
                elif kind == "ui":
                    self.momotalk_assets.get_ui_icon_png(
                        key,
                        size=size,
                        use_steam_if_unindexed=True,
                        cached_only=False,
                    )
                dirty = True
            except Exception:
                pass
            finally:
                with self._bg_asset_cond:
                    self._bg_asset_pending.discard(item)
                    if self._bg_asset_inflight == item:
                        self._bg_asset_inflight = None

            # Yield briefly so Tkinter UI thread never starves on Python's GIL while scrolling
            time.sleep(0.001)
            now = time.monotonic()
            if dirty and (now - last_refresh) >= 0.09:
                dirty = False
                last_refresh = now
                self._trigger_bg_assets_refresh()

    def _trigger_bg_assets_refresh(self) -> None:
        if getattr(self, "_closing", False) or getattr(self, "_bg_asset_refresh_scheduled", False):
            return
        self._bg_asset_refresh_scheduled = True
        self._schedule_ui(self._on_bg_assets_batch_ready)

    def _on_bg_assets_batch_ready(self) -> None:
        self._bg_asset_refresh_scheduled = False
        if getattr(self, "_closing", False):
            return
        self._refresh_visible_roster_portraits()
        if self._momotalk_char_activated:
            self._refresh_momotalk_header_and_cards()
        if self._call_ui_state == "calling":
            self._redraw_calling_canvas()
        if self._subtitle_entries:
            self._rerender_subtitles()

    def _schedule_ui(self, fn: Any) -> None:
        if getattr(self, "_closing", False):
            return
        if threading.current_thread() is threading.main_thread():
            try:
                if not self.root.winfo_exists():
                    return
                holder: list[str] = []

                def _run_tracked() -> None:
                    if holder:
                        self._pending_ui_after_ids.discard(holder[0])
                    if getattr(self, "_closing", False):
                        return
                    try:
                        if self.root.winfo_exists():
                            fn()
                    except Exception:
                        pass

                aid = self.root.after(0, _run_tracked)
                holder.append(aid)
                self._pending_ui_after_ids.add(aid)
            except Exception:
                pass
        else:
            self._ui_queue.put(fn)

    def _copy_to_clipboard(self, text: str) -> bool:
        """Copy text to the Windows clipboard via pyperclip with Tk fallback (survives transient clipboard locks)."""
        s = str(text or "")
        try:
            pyperclip.copy(s)
            return True
        except Exception:
            pass
        try:
            if hasattr(self, "root") and self.root is not None and self.root.winfo_exists():
                self.root.clipboard_clear()
                self.root.clipboard_append(s)
                self.root.update_idletasks()
                return True
        except Exception:
            pass
        return False

    def _paste_from_clipboard(self) -> str:
        """Read text from the Windows clipboard via pyperclip with Tk fallback."""
        try:
            raw = pyperclip.paste()
            if raw is not None:
                return str(raw)
        except Exception:
            pass
        try:
            if hasattr(self, "root") and self.root is not None and self.root.winfo_exists():
                return str(self.root.clipboard_get() or "")
        except Exception:
            pass
        return ""

    def _poll_ui_queue(self) -> None:
        self._ui_poll_after_id = None
        if getattr(self, "_closing", False):
            return
        try:
            while True:
                fn = self._ui_queue.get_nowait()
                try:
                    fn()
                except Exception:
                    pass
        except queue.Empty:
            pass
        if not getattr(self, "_closing", False):
            try:
                self._ui_poll_after_id = self.root.after(45, self._poll_ui_queue)
            except Exception:
                self._ui_poll_after_id = None

    def open_status_log_window(self) -> None:
        win = self._status_log_win
        if win is not None:
            try:
                if win.winfo_exists():
                    win.deiconify()
                    win.lift()
                    win.focus_force()
                    return
            except Exception:
                pass

        win = tk.Toplevel(self.root)
        win.title(f"상태 및 진단 로그 — {APP_DISPLAY_NAME}")
        win.configure(bg="#0f172a")
        fit_window_to_screen(win, 820, 500, min_w=540, min_h=340, center_on=self.root)
        self._status_log_win = win

        filter_var = tk.StringVar(value="")
        auto_scroll_var = tk.BooleanVar(value=True)
        count_var = tk.StringVar(value="")
        self._status_log_filter_var = filter_var
        self._status_log_auto_scroll_var = auto_scroll_var
        self._status_log_count_var = count_var

        def _on_close(_event: Any = None) -> None:
            self._status_log_win = None
            self._status_log_box = None
            self._status_log_auto_scroll_var = None
            self._status_log_filter_var = None
            self._status_log_count_var = None
            try:
                win.destroy()
            except Exception:
                pass

        def _copy_all() -> None:
            with self._log_lock:
                txt = "\n".join(self._log_history)
            if self._copy_to_clipboard(txt):
                messagebox.showinfo("복사 완료", "상태 로그 전체를 클립보드에 복사했습니다.", parent=win)
            else:
                messagebox.showwarning("복사 실패", "클립보드가 다른 프로그램에서 사용 중입니다. 잠시 후 다시 시도해 주세요.", parent=win)

        def _open_log_dir() -> None:
            if os.name == "nt":
                log_dir = _get_runtime_log_path().parent
                _open_directory_in_explorer(log_dir, (get_logs_dir(),))

        def _clear_view() -> None:
            box.configure(state="normal")
            box.delete("1.0", tk.END)
            box.configure(state="disabled")
            count_var.set("화면 비움 (파일 로그는 유지됨)")

        # Pinned footer packed FIRST so buttons are NEVER cut off even on compact screens
        ftr = make_pinned_footer(win, bg="#1e293b", border_color="#334155", padx=12, pady=(8, 10))
        tk.Button(
            ftr,
            text="닫기 (Esc)",
            command=_on_close,
            bg="#475569",
            fg="#ffffff",
            activebackground="#64748b",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            ftr,
            text="전체 복사",
            command=_copy_all,
            bg="#1e40af",
            fg="#ffffff",
            activebackground="#1d4ed8",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            ftr,
            text="로그 폴더",
            command=_open_log_dir,
            bg="#334155",
            fg="#e2e8f0",
            activebackground="#475569",
            font=("Malgun Gothic", 9),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            ftr,
            text="화면 비우기",
            command=_clear_view,
            bg="#334155",
            fg="#e2e8f0",
            activebackground="#475569",
            font=("Malgun Gothic", 9),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Label(
            ftr,
            textvariable=count_var,
            bg="#1e293b",
            fg="#94a3b8",
            font=("Malgun Gothic", 8),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        top = tk.Frame(win, bg="#1e293b", padx=12, pady=8)
        top.pack(fill="x")
        lbl_log_path = tk.Label(
            top,
            text=f"파일 로그: {_get_runtime_log_path()}",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Consolas", 8),
            anchor="w",
            justify="left",
        )
        lbl_log_path.pack(fill="x", pady=(0, 6))
        bind_responsive_wrap(lbl_log_path, pad=28, min_wrap=260, container=top)

        filter_row = tk.Frame(top, bg="#1e293b")
        filter_row.pack(fill="x")
        tk.Checkbutton(
            filter_row,
            text="자동 스크롤",
            variable=auto_scroll_var,
            bg="#1e293b",
            fg="#e2e8f0",
            selectcolor="#0f172a",
            activebackground="#1e293b",
            activeforeground="#ffffff",
            font=("Malgun Gothic", 8),
            cursor="hand2",
        ).pack(side="right", padx=(8, 0))
        tk.Label(filter_row, text="🔍", bg="#1e293b", fg="#94a3b8", font=("Segoe UI Emoji", 9)).pack(side="left", padx=(0, 4))
        ent_filter = tk.Entry(
            filter_row,
            textvariable=filter_var,
            bg="#0f172a",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            relief="flat",
            highlightbackground="#334155",
            highlightthickness=1,
            font=("Malgun Gothic", 9),
        )
        ent_filter.pack(side="left", fill="x", expand=True)
        btn_f_clear = tk.Button(
            filter_row,
            text="✕",
            command=lambda: filter_var.set(""),
            bg="#334155",
            fg="#cbd5e1",
            activebackground="#475569",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=6,
            pady=1,
            cursor="hand2",
        )
        btn_f_clear.pack(side="left", padx=(4, 0))
        _attach_hover_tooltip(btn_f_clear, "로그 필터 지우기")

        box_host = tk.Frame(win, bg="#0f172a")
        box_host.pack(fill="both", expand=True, padx=8, pady=8)
        box = scrolledtext.ScrolledText(box_host, font=("Consolas", 9), bg="#0f172a", fg="#e2e8f0", wrap="word")
        box.pack(fill="both", expand=True)
        attach_scrollable_mousewheel(box, container=box_host, yview_widget=box, units=3, enable_keyboard=False)

        def _render_filtered_logs(*_args: object) -> None:
            if not box.winfo_exists():
                return
            fq = filter_var.get().strip().lower()
            with self._log_lock:
                snapshot = list(self._log_history)
            matched = [ln for ln in snapshot if (not fq or fq in ln.lower())]
            box.configure(state="normal")
            box.delete("1.0", tk.END)
            if matched:
                box.insert("1.0", "\n".join(matched) + "\n")
                if auto_scroll_var.get():
                    box.see(tk.END)
            box.configure(state="disabled")
            if fq:
                count_var.set(f"필터 일치: {len(matched)} / 전체 {len(snapshot)}줄")
            else:
                count_var.set(f"전체 {len(snapshot)}줄 (Ctrl+F 검색)")

        filter_var.trace_add("write", _render_filtered_logs)
        _render_filtered_logs()

        def _focus_log_filter(_event: Any = None) -> str:
            try:
                ent_filter.focus_set()
                ent_filter.selection_range(0, tk.END)
            except Exception:
                pass
            return "break"

        win.bind("<Escape>", _on_close)
        win.bind("<Control-f>", _focus_log_filter)
        win.bind("<Control-F>", _focus_log_filter)
        self._status_log_box = box
        win.protocol("WM_DELETE_WINDOW", _on_close)

    def _active_secret_values(self) -> tuple[str, ...]:
        secrets_out: list[str] = []
        try:
            cfg = getattr(self, "cfg", None)
            if isinstance(cfg, dict):
                for k in ("fish_api_key", "gemini_api_key", "claude_api_key", "openai_api_key", "colab_s2pro_api_key", "colab_drama3_api_key"):
                    v = str(cfg.get(k) or "").strip()
                    if len(v) >= 8:
                        secrets_out.append(v)
                raw_oauth = cfg.get("fish_mcp_oauth_data")
                if raw_oauth:
                    oauth_obj: Any = None
                    if isinstance(raw_oauth, dict):
                        oauth_obj = raw_oauth
                    elif isinstance(raw_oauth, str) and raw_oauth.strip():
                        if len(raw_oauth.strip()) >= 8:
                            secrets_out.append(raw_oauth.strip())
                        try:
                            oauth_obj = json.loads(raw_oauth)
                        except Exception:
                            oauth_obj = None
                    if isinstance(oauth_obj, dict):
                        stack: list[Any] = [oauth_obj]
                        while stack:
                            cur = stack.pop()
                            if isinstance(cur, dict):
                                for ok, ov in cur.items():
                                    if isinstance(ov, (dict, list)):
                                        stack.append(ov)
                                    elif str(ok).lower() in (
                                        "access_token",
                                        "refresh_token",
                                        "client_secret",
                                        "id_token",
                                    ):
                                        sv = str(ov or "").strip()
                                        if len(sv) >= 8 and sv not in secrets_out:
                                            secrets_out.append(sv)
                            elif isinstance(cur, list):
                                stack.extend(cur)
        except Exception:
            pass
        try:
            v2 = str(self._read_tk_var_safe("api_key_var", "") or "").strip()
            if len(v2) >= 8 and v2 not in secrets_out:
                secrets_out.append(v2)
        except Exception:
            pass
        return tuple(secrets_out)

    def log(self, msg: str) -> None:
        safe_msg = _redact_secrets(str(msg or ""), extra_secrets=self._active_secret_values())
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {safe_msg}"
        with self._log_lock:
            self._log_history.append(line)
            try:
                log_path = _get_runtime_log_path()
                if self._log_dir_ready_path != log_path.parent:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    self._log_dir_ready_path = log_path.parent
                    self._log_dir_ready = True
                if not log_path.is_symlink():
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
            except Exception:
                pass

        if self._status_log_win is None or self._status_log_box is None or getattr(self, "_closing", False):
            return

        def _append_to_viewer() -> None:
            box = self._status_log_box
            win = self._status_log_win
            if box is None or win is None:
                return
            try:
                if win.winfo_exists():
                    f_var = getattr(self, "_status_log_filter_var", None)
                    fq = str(f_var.get() or "").strip().lower() if f_var is not None else ""
                    if fq and fq not in line.lower():
                        return
                    a_var = getattr(self, "_status_log_auto_scroll_var", None)
                    want_auto = bool(a_var.get()) if a_var is not None else True
                    try:
                        at_bot = box.yview()[1] >= 0.96
                    except Exception:
                        at_bot = True
                    box.configure(state="normal")
                    box.insert(tk.END, line + "\n")
                    if want_auto and at_bot:
                        box.see(tk.END)
                    box.configure(state="disabled")
                    c_var = getattr(self, "_status_log_count_var", None)
                    if c_var is not None and not fq:
                        c_var.set(f"전체 {len(self._log_history)}줄 (Ctrl+F 검색)")
            except Exception:
                pass

        self._schedule_ui(_append_to_viewer)

    def _maybe_send_colab_drama3_heartbeat(self) -> None:
        """
        Keep the local Drama 3 SSH port-forward healthy and send a lightweight CLI keepalive
        only after 30 minutes (`1800s`) of real inactivity while a Drama 3 session is open.
        Strictly isolated from S2-Pro state.
        """
        if getattr(self, "_closing", False):
            return
        stop_ev = getattr(self, "_stop_keepalive_event", None)
        if stop_ev is not None and stop_ev.is_set():
            return
        if not self.is_drama3_available():
            return
        # M2 fix: Never race `auto_connect_colab_drama3` by spawning duplicate SSH tunnels mid-connect!
        ac_lock = getattr(self, "_colab_drama3_auto_connect_lock", None)
        if bool(getattr(self, "_colab_drama3_auto_connect_inflight", False)) or (
            ac_lock is not None and ac_lock.locked()
        ):
            return
        if not bool(getattr(self, "_colab_drama3_session_active", False)):
            return
        if bool(getattr(self, "_colab_drama3_offline_warned", False)):
            return
        backend = self._get_colab_drama3_backend()
        if backend is None or not bool(getattr(backend, "is_configured", lambda: False)()):
            return
        hb_fn = getattr(backend, "send_heartbeat", None)
        if not callable(hb_fn):
            return
        try:
            self._ensure_colab_drama3_ssh_tunnel_if_needed(timeout_sec=14.0, cancel_event=stop_ev)
        except Exception:
            pass
        now_mono = time.monotonic()
        last_hb = float(getattr(self, "_colab_drama3_last_heartbeat_mono", 0.0) or 0.0)
        if last_hb <= 0.0 or (now_mono - last_hb) >= 30.0:
            self._colab_drama3_last_heartbeat_mono = now_mono
            try:
                hb_fn(timeout=6.0)
            except Exception:
                pass

        # Touch headless `ba-drama3` Colab CLI VM only after 30 minutes (`1800s`) of real idleness
        idle_touch_interval = float(
            getattr(colab_s2pro_backend, "COLAB_CLI_IDLE_TOUCH_INTERVAL_SEC", 1800.0) or 1800.0
        )
        d3_busy = False
        try:
            d3_busy = bool(getattr(backend, "is_tts_busy", lambda: False)())
        except Exception:
            d3_busy = False
        d3_last_tts = 0.0
        if callable(getattr(backend, "get_last_tts_activity_mono", None)):
            try:
                d3_last_tts = float(backend.get_last_tts_activity_mono() or 0.0)
            except Exception:
                d3_last_tts = 0.0

        if d3_busy:
            self._colab_drama3_last_cli_touch_mono = now_mono
            return

        last_d3_touch = float(getattr(self, "_colab_drama3_last_cli_touch_mono", 0.0) or 0.0)
        if last_d3_touch <= 0.0:
            self._colab_drama3_last_cli_touch_mono = now_mono
        else:
            last_d3_idle_ref = max(last_d3_touch, d3_last_tts)
            if (now_mono - last_d3_idle_ref) >= idle_touch_interval:
                self._colab_drama3_last_cli_touch_mono = now_mono
                has_d3_cli = getattr(colab_drama3_backend, "has_local_drama3_cli_session", None)
                touch_d3_cli = getattr(colab_drama3_backend, "touch_colab_cli_drama3_session", None)
                res_d3_cli = getattr(colab_drama3_backend, "resolve_drama3_colab_cli_bin", None)
                if callable(has_d3_cli) and callable(touch_d3_cli) and callable(res_d3_cli):
                    try:
                        if bool(has_d3_cli()):
                            cbin = res_d3_cli()
                            if cbin:
                                touch_d3_cli(colab_bin=cbin, timeout_sec=12.0)
                    except Exception:
                        pass

    def _start_http_keepalive_daemon(self) -> None:
        """Keep TCP+TLS socket, Colab app-alive heartbeat lease, and headless CLI session warm for the entire app lifetime."""
        def _worker() -> None:
            while not self._closing and not self._stop_keepalive_event.is_set():
                self._maybe_send_colab_drama3_heartbeat()
                if self._is_colab_s2pro_enabled():
                    backend = self._get_colab_s2pro_backend()
                    try:
                        self._ensure_colab_s2pro_ssh_tunnel_if_needed(
                            timeout_sec=14.0,
                            cancel_event=self._stop_keepalive_event,
                        )
                    except Exception:
                        pass
                    now_ts = time.time()
                    now_mono = time.monotonic()
                    last_hb_mono = float(getattr(self, "_colab_last_heartbeat_mono", 0.0) or 0.0)
                    need_idle_probe = (now_ts - self.last_http_activity) >= 20.0
                    is_busy = False
                    try:
                        is_busy = bool(getattr(backend, "is_tts_busy", lambda: False)()) if backend is not None else False
                    except Exception:
                        is_busy = False
                    if last_hb_mono <= 0.0 and not need_idle_probe:
                        if is_busy:
                            need_active_lease_hb = True
                        else:
                            self._colab_last_heartbeat_mono = now_mono
                            last_hb_mono = now_mono
                            need_active_lease_hb = False
                    else:
                        need_active_lease_hb = (last_hb_mono > 0.0) and ((now_mono - last_hb_mono) >= 30.0)

                    if need_idle_probe or need_active_lease_hb:
                        ok = False
                        prev_info = self._get_colab_health_info_snapshot(backend)
                        prev_meta = (
                            str(self.cfg.get("colab_s2pro_gpu_name", "") or "").strip(),
                            str(prev_info.get("quantization") or "").strip(),
                            str(prev_info.get("lora") or "").strip(),
                        )

                        try:
                            if backend is not None:
                                if is_busy and callable(getattr(backend, "send_heartbeat", None)):
                                    ok, _rtt = backend.send_heartbeat(timeout=6.0)
                                else:
                                    ok, _rtt = self._call_colab_ping_health(backend, keepalive=True, timeout=8.0)
                        except Exception:
                            ok = False

                        self.last_http_activity = time.time()
                        if ok:
                            self._colab_last_heartbeat_mono = time.monotonic()
                            self._colab_keepalive_busy_fail_streak = 0
                            new_gpu = self._sync_detected_colab_gpu_name_from_backend(backend)
                            new_info = self._get_colab_health_info_snapshot(backend)
                            new_meta = (
                                new_gpu or prev_meta[0],
                                str(new_info.get("quantization") or "").strip(),
                                str(new_info.get("lora") or "").strip(),
                            )
                            recovered = bool(getattr(self, "_colab_s2pro_offline_warned", False))
                            if recovered:
                                self._colab_s2pro_offline_warned = False
                            if recovered or new_meta != prev_meta:
                                try:
                                    self._schedule_ui(self._refresh_companion_badges)
                                except Exception:
                                    pass
                                self._notify_studio_colab_status_changed()
                        else:
                            if float(getattr(self, "_colab_last_heartbeat_mono", 0.0) or 0.0) <= 0.0:
                                self._colab_last_heartbeat_mono = time.monotonic()
                            fail_info = self._get_colab_health_info_snapshot(backend)
                            err_kind = str(fail_info.get("error_kind") or "").strip().lower()
                            busy_streak = int(getattr(self, "_colab_keepalive_busy_fail_streak", 0) or 0)
                            # While TTS synthesis is actively in flight, tolerate 1 transient non-auth probe timeout
                            # so heavy GPU inference does not flash false offline alerts.
                            if is_busy and err_kind not in ("auth",) and busy_streak < 1:
                                self._colab_keepalive_busy_fail_streak = busy_streak + 1
                            else:
                                self._colab_keepalive_busy_fail_streak = 0
                                self._colab_s2pro_offline_warned = True
                                refreshed = False
                                try:
                                    refreshed, _ref_msg = self._try_refresh_colab_endpoint_from_drive(
                                        force=False,
                                        timeout_sec=8.0,
                                    )
                                except Exception:
                                    refreshed = False
                                if not refreshed and not self._closing and not self._stop_keepalive_event.is_set():
                                    try:
                                        refreshed, _cfg_msg = self._try_reload_colab_endpoint_from_config(
                                            timeout_sec=5.0,
                                            require_change=True,
                                        )
                                    except Exception:
                                        refreshed = False
                                if not refreshed:
                                    try:
                                        self._schedule_ui(self._refresh_companion_badges)
                                    except Exception:
                                        pass
                                    self._notify_studio_colab_status_changed()
                                    if not self._closing and not self._stop_keepalive_event.is_set():
                                        try:
                                            self._try_refresh_colab_endpoint_from_cli(
                                                force=False,
                                                timeout_sec=10.0,
                                                cancel_event=self._stop_keepalive_event,
                                            )
                                        except Exception:
                                            pass

                    # Touch headless Google Colab CLI VM only after 30 minutes (`1800s`) of real idleness
                    # (never spamming every 3 minutes and skipping while TTS is actively running).
                    if not self._closing and not self._stop_keepalive_event.is_set():
                        touch_now = time.monotonic()
                        idle_touch_interval = float(
                            getattr(colab_s2pro_backend, "COLAB_CLI_IDLE_TOUCH_INTERVAL_SEC", 1800.0) or 1800.0
                        )
                        last_tts_mono = 0.0
                        if backend is not None and callable(getattr(backend, "get_last_tts_activity_mono", None)):
                            try:
                                last_tts_mono = float(backend.get_last_tts_activity_mono() or 0.0)
                            except Exception:
                                last_tts_mono = 0.0
                        if is_busy:
                            self._colab_last_cli_touch_mono = touch_now
                        else:
                            last_touch_mono = float(getattr(self, "_colab_last_cli_touch_mono", 0.0) or 0.0)
                            if last_touch_mono <= 0.0:
                                self._colab_last_cli_touch_mono = touch_now
                            else:
                                last_idle_ref = max(last_touch_mono, last_tts_mono)
                                if (touch_now - last_idle_ref) >= idle_touch_interval:
                                    self._colab_last_cli_touch_mono = touch_now
                                    has_local_fn = getattr(colab_s2pro_backend, "_has_local_colab_cli_session", None)
                                    touch_fn = getattr(colab_s2pro_backend, "touch_colab_cli_session", None)
                                    resolve_cli_fn = getattr(colab_s2pro_backend, "resolve_colab_cli_bin", None)
                                    if callable(has_local_fn) and callable(touch_fn) and callable(resolve_cli_fn):
                                        try:
                                            if bool(has_local_fn()):
                                                cbin = resolve_cli_fn()
                                                if cbin:
                                                    touch_fn(colab_bin=cbin, timeout_sec=12.0)
                                        except Exception:
                                            pass
                    self._stop_keepalive_event.wait(5.0)
                    continue
                api_key = str(self.cfg.get("fish_api_key", "") or "").strip()
                if (
                    api_key
                    and (not bool(self.cfg.get("fish_mcp_primary_mode", False)))
                    and (time.time() - self.last_http_activity >= 18.0)
                ):
                    try:
                        keepalive_url = _validate_fish_api_url(f"{FISH_MODEL_URL}?page_size=1")
                        with self.http_client.stream(
                            "GET",
                            keepalive_url,
                            headers={"Authorization": f"Bearer {api_key}"},
                        ) as _resp:
                            pass
                        self.last_http_activity = time.time()
                    except Exception:
                        pass
                self._stop_keepalive_event.wait(5.0)

        th = threading.Thread(target=_worker, daemon=True, name="fish-http-keepalive")
        self._track_startup_bg_thread(th)
        th.start()

    def _preload_whisper_async(self) -> None:
        if getattr(self, "_closing", False):
            return
        with self._whisper_lock:
            self._whisper_load_gen += 1
            my_gen = self._whisper_load_gen
            self.whisper_loading = True

        def _worker() -> None:
            t0 = time.time()
            try:
                _ensure_cuda_dll_paths()
                try:
                    from faster_whisper import WhisperModel
                    from faster_whisper.tokenizer import Tokenizer
                except Exception as imp_exc:
                    self.log(f"[오류] faster-whisper 모듈 로드 실패: {imp_exc}")
                    return

                cuda_count = 0
                try:
                    import ctranslate2

                    cuda_count = int(ctranslate2.get_cuda_device_count() or 0)
                except Exception:
                    cuda_count = 0

                if cuda_count > 0:
                    cuda_rt_ok, cuda_rt_missing = _has_usable_cuda_runtime()
                    if not cuda_rt_ok:
                        self.log(
                            f"[Whisper CPU 전환] CUDA 런타임({cuda_rt_missing}) 미설치로 CPU INT8 모드로 바로 로드합니다."
                        )
                        cuda_count = 0

                raw_cfg_model = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
                if raw_cfg_model == "auto":
                    whisper_model_name = "large-v3-turbo" if cuda_count > 0 else "small"
                else:
                    whisper_model_name = raw_cfg_model

                if (
                    whisper_model_name not in _ALLOWED_WHISPER_MODELS
                    or "/" in whisper_model_name
                    or "\\" in whisper_model_name
                ):
                    self.log(f"[오류] 허용되지 않은 Whisper 모델 이름: {whisper_model_name!r}")
                    return

                with self._whisper_reload_lock:
                    with self._whisper_lock:
                        if my_gen != self._whisper_load_gen:
                            return
                        if (
                            self.whisper_model is not None
                            and self._whisper_loaded_model == whisper_model_name
                            and (self._whisper_is_cuda or cuda_count == 0)
                        ):
                            return

                    self._schedule_ui(
                        lambda m=whisper_model_name: self._set_gpu_status_ui(
                            f"⏳ Whisper ({m}) 로딩 중...", "#fbbf24"
                        )
                    )

                    # Release previous model before loading a new one to stay safely within 4GB VRAM
                    prev_model = None
                    with self._whisper_lock:
                        if my_gen != self._whisper_load_gen:
                            return
                        if self.whisper_model is not None:
                            prev_model = self.whisper_model
                            self.whisper_model = None
                            self.tokenizers = {}
                            self.hint_token_cache.clear()
                    if prev_model is not None:
                        del prev_model
                        gc.collect()

                    attempts: list[tuple[str, str, str]] = []
                    if cuda_count > 0:
                        attempts.append((whisper_model_name, "cuda", "int8_float16"))
                        attempts.append((whisper_model_name, "cuda", "int8_float32"))
                        if whisper_model_name in ("large-v3-turbo", "turbo", "medium"):
                            attempts.append(("small", "cuda", "int8_float16"))
                            attempts.append(("small", "cuda", "int8_float32"))
                    cpu_primary = "small" if whisper_model_name in ("large-v3-turbo", "turbo") else whisper_model_name
                    attempts.append((cpu_primary, "cpu", "int8"))
                    if cpu_primary != "small":
                        attempts.append(("small", "cpu", "int8"))

                    loaded_model: Any = None
                    loaded_tokenizers: dict[str, Any] = {}
                    loaded_name = ""
                    loaded_dev = ""
                    loaded_ct = ""
                    last_exc: Exception | None = None
                    skip_remaining_cuda = False

                    for cand_name, cand_dev, cand_ct in attempts:
                        if cand_dev == "cuda" and skip_remaining_cuda:
                            continue
                        with self._whisper_lock:
                            if my_gen != self._whisper_load_gen or getattr(self, "_closing", False):
                                return
                        try:
                            # faster-whisper loads CTranslate2 binary model.bin + JSON vocab only (zero remote code execution)
                            cand_model = WhisperModel(cand_name, device=cand_dev, compute_type=cand_ct)
                            cand_toks = {
                                "ja": Tokenizer(cand_model.hf_tokenizer, True, task="transcribe", language="ja"),
                                "ko": Tokenizer(cand_model.hf_tokenizer, True, task="transcribe", language="ko"),
                            }
                            if cand_dev == "cuda":
                                from src.controller.local_mic_stt import _is_128mel_whisper_model

                                use_std_30s_w = _is_128mel_whisper_model(cand_model, cand_name)
                                warmup_buckets = (30,) if use_std_30s_w else (4, 6, 8, 12)
                                prompt_w = cand_model.get_prompt(
                                    cand_toks["ja"],
                                    [],
                                    without_timestamps=(not use_std_30s_w),
                                )
                                for bucket_sec in warmup_buckets:
                                    dummy_wave = np.zeros(WHISPER_SR * bucket_sec, dtype=np.float32)
                                    dummy_feats = cand_model.feature_extractor(
                                        dummy_wave,
                                        chunk_length=bucket_sec,
                                    )
                                    n_f = bucket_sec * 100
                                    if dummy_feats.shape[-1] < n_f:
                                        pad_val = float(np.min(dummy_feats)) if dummy_feats.size else -1.0
                                        dummy_feats = np.pad(
                                            dummy_feats,
                                            ((0, 0), (0, n_f - dummy_feats.shape[-1])),
                                            mode="constant",
                                            constant_values=pad_val,
                                        )
                                    else:
                                        dummy_feats = dummy_feats[:, :n_f]
                                    enc_w = cand_model.encode(dummy_feats)
                                    if use_std_30s_w or bucket_sec == 8:
                                        cand_model.model.generate(enc_w, [prompt_w], beam_size=3, max_length=64)
                            loaded_model = cand_model
                            loaded_tokenizers = cand_toks
                            loaded_name = cand_name
                            loaded_dev = cand_dev
                            loaded_ct = cand_ct
                            break
                        except Exception as exc:
                            last_exc = exc
                            self.log(f"[Whisper 폴백] {cand_name} ({cand_dev}/{cand_ct}) 로드 실패: {exc}")
                            if cand_dev == "cuda" and _is_fatal_cuda_runtime_error(exc):
                                skip_remaining_cuda = True
                            gc.collect()

                    if loaded_model is None:
                        self.log(f"[오류] Whisper 초기화 실패: {last_exc}")
                        self._schedule_ui(
                            lambda: self._set_gpu_status_ui("❌ Whisper 모델 로드 실패", "#ef4444")
                        )
                        return

                    with self._whisper_lock:
                        if my_gen != self._whisper_load_gen:
                            del loaded_model
                            gc.collect()
                            return
                        self.whisper_model = loaded_model
                        self.tokenizers = loaded_tokenizers
                        self.hint_token_cache.clear()
                        self._whisper_is_cuda = (loaded_dev == "cuda")
                        self._whisper_loaded_model = loaded_name
                        self._whisper_compute_type = loaded_ct

                    eff_beam = 3 if loaded_dev == "cuda" else 1
                    try:
                        self.mic_stt.configure(beam_size=eff_beam)
                    except TypeError:
                        pass
                    self._schedule_ui(self._sync_mic_stt_config)

                    dt = time.time() - t0
                    if loaded_dev == "cuda":
                        self._schedule_ui(
                            lambda d=dt, m=loaded_name: self._set_gpu_status_ui(
                                f"⚡ Whisper CUDA ({m}) 준비 완료 ({d:.1f}s)", "#4ade80"
                            )
                        )
                        self.log(
                            f"[GPU 준비 완료] Whisper CUDA '{loaded_name}' ({loaded_ct}, beam={eff_beam}) 워밍업 완료 ({dt:.1f}초)."
                        )
                    else:
                        self._schedule_ui(
                            lambda d=dt, m=loaded_name: self._set_gpu_status_ui(
                                f"⚪ Whisper CPU ({m}) 준비 완료 ({d:.1f}s)", "#fbbf24"
                            )
                        )
                        self.log(
                            f"[CPU 준비 완료] Whisper CPU '{loaded_name}' ({loaded_ct}, beam={eff_beam}) 로드 완료 ({dt:.1f}초)."
                        )
            finally:
                with self._whisper_lock:
                    if my_gen == self._whisper_load_gen:
                        self.whisper_loading = False

        th = threading.Thread(target=_worker, daemon=True, name="whisper-preload")
        self._track_startup_bg_thread(th)
        th.start()

    # =========================================================================
    # Local Study Library & Live Book Reading Controller
    # =========================================================================

    def _init_study_library(self) -> None:
        try:
            from src.study_library import (
                BookReaderController,
                BookmarkStore,
                StudyLibraryIndex,
                load_study_library_config,
            )

            cfg = load_study_library_config()
            bm_store = BookmarkStore(autoload=True)
            index = StudyLibraryIndex()
            reader = BookReaderController(
                index=index,
                bookmark_store=bm_store,
                config=cfg,
                on_state_change=self._on_study_library_reader_state_changed,
            )
            with self._sl_lock:
                self._sl_cfg = cfg
                self._sl_bookmarks = bm_store
                self._sl_index = index
                self._sl_reader = reader
                self._sl_toc_cache_key = None
                self._sl_toc_cache_val = ""
        except Exception as exc:
            self._sl_available = False
            with self._sl_lock:
                self._sl_cfg = None
                self._sl_bookmarks = None
                self._sl_index = None
                self._sl_reader = None
            try:
                self.log(f"⚠️ [공부 서재 초기화 생략] {exc}")
            except Exception:
                pass

    def _cleanup_study_library(self) -> None:
        if getattr(self, "_sl_cleaned_up", False):
            return
        self._sl_cleaned_up = True
        reader = getattr(self, "_sl_reader", None)
        if reader is not None:
            try:
                reader.stop(persist_bookmark=True)
            except Exception:
                pass
        if threading.current_thread() is threading.main_thread():
            dlg = getattr(self, "_sl_dialog", None)
            self._sl_dialog = None
            if dlg is not None:
                try:
                    if dlg.winfo_exists():
                        dlg.destroy()
                except Exception:
                    pass
        else:
            self._sl_dialog = None
        cleanup_ui = getattr(self, "_cleanup_study_library_ui", None)
        if callable(cleanup_ui):
            try:
                cleanup_ui()
            except Exception:
                pass
        idx = getattr(self, "_sl_index", None)
        if idx is not None:
            try:
                idx.close()
            except Exception:
                pass

    def _startup_study_library_sync_async(self) -> None:
        if getattr(self, "_closing", False) or (not getattr(self, "_sl_available", False)):
            return
        with self._sl_lock:
            cfg = self._sl_cfg
        if cfg is None or (not bool(getattr(cfg, "enabled", False))):
            return
        root_dir = str(getattr(cfg, "root_dir", "") or "").strip()
        if not root_dir or (not Path(root_dir).is_dir()):
            return
        self.study_library_reindex_async(root_dir, force=False)

    def _invalidate_study_library_toc_cache(self) -> None:
        lock = getattr(self, "_sl_lock", None)
        if lock is not None:
            with lock:
                self._sl_toc_cache_key = None
                self._sl_toc_cache_val = ""
        else:
            self._sl_toc_cache_key = None
            self._sl_toc_cache_val = ""

    def _is_study_library_enabled(self) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        cfg = getattr(self, "_sl_cfg", None)
        return bool(cfg is not None and getattr(cfg, "enabled", False))

    def get_active_study_notebook_name(self) -> str:
        """Return the configured Gemini NotebookLM notebook name when active in Gemini browser mode."""
        if not self._is_study_library_enabled():
            return ""
        provider = str(self._get_ai_provider() if hasattr(self, "_get_ai_provider") else "gemini").strip().lower()
        backend = str(self.cfg.get("gemini_backend", "browser") or "browser").strip().lower()
        if provider != "gemini" or backend == "api":
            return ""
        lock = getattr(self, "_sl_lock", None)
        if lock is not None:
            with lock:
                cfg = self._sl_cfg
                return str(getattr(cfg, "notebook_name", "") or "").strip() if cfg is not None else ""
        cfg = getattr(self, "_sl_cfg", None)
        return str(getattr(cfg, "notebook_name", "") or "").strip() if cfg is not None else ""

    def list_gemini_notebooks_async(
        self,
        *,
        on_done: Callable[[list[dict[str, str]], str], None] | None = None,
    ) -> bool:
        """Fetch available Gemini NotebookLM notebooks on a background thread without blocking Tk."""
        if getattr(self, "_sl_nb_fetch_inflight", False):
            return False
        provider = str(self._get_ai_provider() if hasattr(self, "_get_ai_provider") else "gemini").strip().lower()
        backend = str(self.cfg.get("gemini_backend", "browser") or "browser").strip().lower()
        if provider != "gemini" or backend == "api":
            if callable(on_done):
                try:
                    on_done([], "Gemini 전용 브라우저 모드에서만 노트북 목록을 불러올 수 있습니다.")
                except Exception:
                    pass
            return True

        self._sl_nb_fetch_inflight = True

        def _worker() -> None:
            notebooks: list[dict[str, str]] = []
            err_msg = ""
            try:
                list_fn = getattr(self.gemini_mgr, "list_available_notebooks", None)
                if not callable(list_fn):
                    err_msg = "현재 Gemini 커넥터가 노트북 조회를 지원하지 않습니다."
                else:
                    notebooks = list(list_fn(allow_connect=True) or [])
                    if not notebooks:
                        err_msg = (
                            "표시된 노트북이 없거나 Gemini 브라우저 로그인이 필요합니다. "
                            "전용 브라우저에서 Gemini 로그인 후 다시 시도해 주세요."
                        )
            except Exception as exc:
                err_msg = f"노트북 목록 조회 실패: {exc}"
            finally:
                self._sl_nb_fetch_inflight = False
            if callable(on_done):
                try:
                    on_done(notebooks, err_msg)
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True, name="list-gemini-notebooks").start()
        return True

    def set_study_library_notebook(self, notebook_name: str) -> bool:
        """Update and persist only the configured Gemini NotebookLM notebook name."""
        if not getattr(self, "_sl_available", False):
            return False
        clean_nb = str(notebook_name or "").strip()
        with self._sl_lock:
            cfg = self._sl_cfg
            if cfg is None:
                return False
            cfg.notebook_name = clean_nb
            self._sl_toc_cache_key = None
            self._sl_toc_cache_val = ""
        try:
            from src.study_library import save_study_library_config

            save_study_library_config(cfg)
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 노트북 저장 오류] {exc}")
        if clean_nb:
            self.log(f"📓 [Gemini 노트북 설정] '{clean_nb}' — 다음 턴/새 대화에 자동 첨부됩니다.")
        else:
            self.log("📓 [Gemini 노트북 설정] 노트북 자동 첨부를 해제했습니다.")
        self._notify_study_library_ui_changed()
        return True

    def _is_study_library_reading_active(self) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        reader = getattr(self, "_sl_reader", None)
        if reader is None:
            return False
        try:
            return bool(reader.is_reading())
        except Exception:
            return False

    def _get_study_library_toc_summary(self, reply_lang: str = "ko") -> str:
        if not self._is_study_library_enabled():
            return ""
        lock = getattr(self, "_sl_lock", None)
        if lock is None:
            return ""
        with lock:
            cfg = self._sl_cfg
            index = self._sl_index
            if cfg is None or index is None:
                return ""
            rlang = "ko" if str(reply_lang or "ko").strip().lower() == "ko" else "ja"
            cache_key = (
                rlang,
                str(getattr(cfg, "root_dir", "") or ""),
                tuple(getattr(cfg, "enabled_shelves", ()) or ()),
                tuple(getattr(cfg, "disabled_shelves", ()) or ()),
                tuple(getattr(cfg, "disabled_book_ids", ()) or ()),
                str(getattr(cfg, "active_book_id", "") or ""),
                int(getattr(cfg, "max_toc_summary_chars", 2400) or 2400),
                int(getattr(self, "_sl_index_version", 0)),
            )
            if self._sl_toc_cache_key == cache_key:
                return str(self._sl_toc_cache_val or "")
        try:
            from src.study_library import build_library_toc_summary

            summary = str(
                build_library_toc_summary(
                    index,
                    cfg,
                    reply_lang=rlang,
                    max_chars=int(getattr(cfg, "max_toc_summary_chars", 2400) or 2400),
                )
                or ""
            ).strip()
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 목차 요약 생성 오류] {exc}")
            return ""
        with lock:
            self._sl_toc_cache_key = cache_key
            self._sl_toc_cache_val = summary
        return summary

    def _on_study_library_reader_state_changed(self, _snapshot: Any = None) -> None:
        self._notify_study_library_ui_changed()

    def _notify_study_library_ui_changed(self, state_override: dict[str, Any] | None = None) -> None:
        if getattr(self, "_closing", False):
            return
        refresh_fn = getattr(self, "_refresh_study_library_bar", None)
        if not callable(refresh_fn):
            return
        snap = dict(state_override) if isinstance(state_override, dict) else self.get_study_library_ui_state()

        def _apply(st: dict[str, Any] = snap) -> None:
            if getattr(self, "_closing", False):
                return
            try:
                refresh_fn(state_override=st)
            except TypeError:
                try:
                    refresh_fn()
                except Exception:
                    pass
            except Exception:
                pass

        self._schedule_ui(_apply)

    def get_study_library_runtime(self) -> dict[str, Any]:
        lock = getattr(self, "_sl_lock", None)
        if lock is not None:
            with lock:
                return {
                    "available": bool(getattr(self, "_sl_available", False)),
                    "cfg": getattr(self, "_sl_cfg", None),
                    "index": getattr(self, "_sl_index", None),
                    "bookmarks": getattr(self, "_sl_bookmarks", None),
                    "reader": getattr(self, "_sl_reader", None),
                }
        return {
            "available": bool(getattr(self, "_sl_available", False)),
            "cfg": getattr(self, "_sl_cfg", None),
            "index": getattr(self, "_sl_index", None),
            "bookmarks": getattr(self, "_sl_bookmarks", None),
            "reader": getattr(self, "_sl_reader", None),
        }

    def _is_live_call_connected_for_study(self) -> bool:
        return bool(
            getattr(self, "companion_running", False)
            and getattr(self, "_companion_session_ready", False)
            and str(getattr(self, "_call_ui_state", "idle") or "idle") == "connected"
        )

    def get_study_library_ui_state(self, *, skip_db: bool = False) -> dict[str, Any]:
        avail = bool(getattr(self, "_sl_available", False))
        fitz_ok = False
        if avail:
            try:
                from src.study_library import is_pymupdf_available

                fitz_ok = bool(is_pymupdf_available())
            except Exception:
                fitz_ok = False

        call_connected = self._is_live_call_connected_for_study()
        is_gemini = bool(self._get_ai_provider() == "gemini") if hasattr(self, "_get_ai_provider") else True
        backend_mode = str(self.cfg.get("gemini_backend", "browser") or "browser").strip().lower()
        is_gemini_browser = bool(is_gemini and backend_mode != "api")
        reply_lang = str(self._get_reply_language()) if hasattr(self, "_get_reply_language") else "ko"
        thread_nb = ""
        try:
            browser_obj = getattr(getattr(self, "gemini_mgr", None), "browser", None)
            thread_nb = str(getattr(browser_obj, "_thread_notebook_name", "") or "").strip()
        except Exception:
            thread_nb = ""

        state: dict[str, Any] = {
            "available": avail,
            "enabled": False,
            "fitz_available": fitz_ok,
            "root_dir": "",
            "notebook_name": "",
            "notebook_attached": False,
            "is_gemini_browser": is_gemini_browser,
            "auto_study_board": True,
            "indexing": bool(getattr(self, "_sl_indexing", False)),
            "index_progress": str(getattr(self, "_sl_index_progress", "") or ""),
            "index_done": int(getattr(self, "_sl_index_done", 0) or 0),
            "index_total": int(getattr(self, "_sl_index_total", 0) or 0),
            "shelf_name": "",
            "book_id": "",
            "book_title": "",
            "pdf_page": 0,
            "printed_page": None,
            "total_pages": 0,
            "reader_state": "idle",
            "reader_mode": "",
            "has_bookmark": False,
            "book_count": 0,
            "active_book_count": 0,
            "call_connected": call_connected,
            "is_gemini": is_gemini,
            "reply_lang": reply_lang,
        }
        if not avail:
            return state

        lock = getattr(self, "_sl_lock", None)
        if lock is not None:
            with lock:
                cfg = self._sl_cfg
                index = self._sl_index
                bookmarks = self._sl_bookmarks
                reader = self._sl_reader
                state["indexing"] = bool(self._sl_indexing)
                state["index_progress"] = str(self._sl_index_progress or "")
                state["index_done"] = int(self._sl_index_done)
                state["index_total"] = int(self._sl_index_total)
                cached_total, cached_active = getattr(self, "_sl_cached_counts", (0, 0))
        else:
            cfg = getattr(self, "_sl_cfg", None)
            index = getattr(self, "_sl_index", None)
            bookmarks = getattr(self, "_sl_bookmarks", None)
            reader = getattr(self, "_sl_reader", None)
            cached_total, cached_active = getattr(self, "_sl_cached_counts", (0, 0))

        if cfg is not None:
            state["enabled"] = bool(getattr(cfg, "enabled", False))
            state["root_dir"] = str(getattr(cfg, "root_dir", "") or "")
            nb_name = str(getattr(cfg, "notebook_name", "") or "").strip()
            state["notebook_name"] = nb_name
            state["notebook_attached"] = bool(
                state["enabled"] and is_gemini_browser and nb_name and (thread_nb == nb_name)
            )
            state["auto_study_board"] = bool(getattr(cfg, "auto_study_board", True))
            state["reader_mode"] = str(getattr(cfg, "reading_mode", "read_explain") or "read_explain")

        allow_db = (not skip_db) and (not state["indexing"]) and (index is not None)
        all_books: list[Any] = []
        active_books: list[Any] = []
        books_by_id: dict[str, Any] = {}
        if allow_db:
            try:
                all_books = list(index.list_books() or [])
                books_by_id = {str(getattr(b, "book_id", "") or ""): b for b in all_books}
                if cfg is not None and callable(getattr(cfg, "is_book_enabled", None)):
                    active_books = [
                        b
                        for b in all_books
                        if cfg.is_book_enabled(
                            str(getattr(b, "book_id", "") or ""),
                            str(getattr(b, "shelf", "") or ""),
                        )
                    ]
                else:
                    active_books = list(all_books)
                if lock is not None:
                    with lock:
                        self._sl_cached_counts = (len(all_books), len(active_books))
                else:
                    self._sl_cached_counts = (len(all_books), len(active_books))
                state["book_count"] = len(all_books)
                state["active_book_count"] = len(active_books)
            except Exception:
                state["book_count"] = int(cached_total)
                state["active_book_count"] = int(cached_active)
        else:
            state["book_count"] = int(cached_total)
            state["active_book_count"] = int(cached_active)

        snap = None
        if reader is not None:
            try:
                snap = reader.get_snapshot()
            except Exception:
                snap = None

        last_bm = None
        if bookmarks is not None:
            try:
                last_bm = bookmarks.get_last()
            except Exception:
                last_bm = None

        if snap is not None:
            raw_rstate = str(getattr(snap, "state", "idle") or "idle").strip().lower()
            if raw_rstate in ("idle", "reading_faithful", "reading_explain", "paused"):
                state["reader_state"] = raw_rstate
            if getattr(snap, "mode", ""):
                state["reader_mode"] = str(snap.mode)
            state["has_bookmark"] = bool(getattr(snap, "has_bookmark", False) or (last_bm is not None))
        else:
            state["has_bookmark"] = bool(last_bm is not None)

        chosen_book_id = ""
        chosen_pdf_page = 0
        chosen_printed_page: int | None = None
        chosen_book_title = ""
        chosen_shelf = ""
        chosen_total_pages = 0

        if snap is not None and str(getattr(snap, "book_id", "") or "").strip():
            chosen_book_id = str(snap.book_id).strip()
            chosen_pdf_page = int(getattr(snap, "pdf_page", 0) or 0)
            chosen_printed_page = getattr(snap, "printed_page", None)
            chosen_book_title = str(getattr(snap, "book_title", "") or "")
            chosen_shelf = str(getattr(snap, "shelf", "") or "")
            chosen_total_pages = int(getattr(snap, "page_count", 0) or 0)
        else:
            cfg_bid = str(getattr(cfg, "active_book_id", "") or "").strip() if cfg is not None else ""
            if cfg_bid:
                chosen_book_id = cfg_bid
            elif last_bm is not None and str(getattr(last_bm, "book_id", "") or "").strip():
                chosen_book_id = str(last_bm.book_id).strip()

            if chosen_book_id and bookmarks is not None:
                try:
                    bm = bookmarks.get(chosen_book_id)
                except Exception:
                    bm = None
                if bm is not None:
                    chosen_pdf_page = int(getattr(bm, "pdf_page", 0) or 0)
                    chosen_printed_page = getattr(bm, "printed_page", None)
                    chosen_book_title = str(getattr(bm, "book_title", "") or "")
                    chosen_shelf = str(getattr(bm, "shelf", "") or "")
                    state["has_bookmark"] = True

        if chosen_book_id and allow_db:
            book_rec = books_by_id.get(chosen_book_id)
            if book_rec is not None:
                chosen_book_title = str(getattr(book_rec, "title", "") or getattr(book_rec, "filename", "") or chosen_book_title)
                chosen_shelf = str(getattr(book_rec, "shelf", "") or chosen_shelf)
                chosen_total_pages = int(getattr(book_rec, "page_count", 0) or chosen_total_pages)
                if chosen_printed_page is None and chosen_pdf_page > 0:
                    try:
                        chosen_printed_page = index.pdf_to_printed_page(book_rec, chosen_pdf_page)
                    except Exception:
                        pass

        if (not chosen_shelf) and active_books:
            shelves = sorted({str(getattr(b, "shelf", "") or "") for b in active_books if getattr(b, "shelf", "")})
            if len(shelves) == 1:
                chosen_shelf = shelves[0]

        state["book_id"] = chosen_book_id
        state["book_title"] = chosen_book_title
        state["shelf_name"] = chosen_shelf
        state["pdf_page"] = chosen_pdf_page
        state["printed_page"] = chosen_printed_page
        state["total_pages"] = chosen_total_pages
        return state

    def toggle_study_library(self, enabled: bool | None = None) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        with self._sl_lock:
            cfg = self._sl_cfg
            if cfg is None:
                return False
            want = (not bool(getattr(cfg, "enabled", False))) if enabled is None else bool(enabled)
            cfg.enabled = want
            root_dir = str(getattr(cfg, "root_dir", "") or "").strip()
            nb_name = str(getattr(cfg, "notebook_name", "") or "").strip()
            self._sl_toc_cache_key = None
            self._sl_toc_cache_val = ""
        try:
            from src.study_library import save_study_library_config

            save_study_library_config(cfg)
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 설정 저장 오류] {exc}")

        if not want:
            if self._is_study_library_reading_active():
                self.study_library_stop_reading(save_bookmark=True)
            self.log("📚 [공부 서재 OFF] 로컬 교재 검색·라이브 낭독·노트북 자동 첨부를 껐습니다.")
        else:
            if nb_name:
                self.log(
                    f"📚 [공부 서재 ON] Gemini 노트북 '{nb_name}' 자동 첨부 + 로컬 교재 검색·라이브 낭독을 켰습니다."
                )
            else:
                self.log("📚 [공부 서재 ON] 로컬 교재 목차 인식·페이지 검색·라이브 낭독을 켰습니다.")
            if (not root_dir) and (not nb_name):
                self.log(
                    "💡 [공부 서재] 교재 폴더와 Gemini 노트북이 모두 비어 있습니다. "
                    "[⚙️ 서재] 버튼에서 폴더 또는 노트북을 선택해 주세요."
                )
            elif root_dir and self._sl_index is not None:
                try:
                    existing_books = self._sl_index.list_books()
                except Exception:
                    existing_books = []
                if (not existing_books) and Path(root_dir).is_dir():
                    self.study_library_reindex_async(root_dir, force=False)

        self._notify_study_library_ui_changed()
        return want

    def open_study_library_dialog(self, parent: Any = None) -> Any:
        if not getattr(self, "_sl_available", False):
            self.log("⚠️ [공부 서재] study_library 모듈을 사용할 수 없습니다.")
            return None
        existing = getattr(self, "_sl_dialog", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.deiconify()
                    existing.lift()
                    existing.focus_force()
                    return existing
            except Exception:
                pass
        owner = parent if parent is not None else getattr(self, "root", None)
        try:
            from src.study_library import ui_dialog as _sl_ui

            open_fn = getattr(_sl_ui, "open_study_library_dialog", None)
            if callable(open_fn):
                dlg = open_fn(owner, app=self)
            else:
                dlg_cls = getattr(_sl_ui, "StudyLibraryDialog")
                dlg = dlg_cls(owner, app=self)
            self._sl_dialog = dlg
            return dlg
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 설정 창 열기 실패] {exc}")
            return None

    def apply_study_library_config(self, new_cfg: Any, *, reindex_if_root_changed: bool = True) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        try:
            from src.study_library import StudyLibraryConfig, save_study_library_config

            if isinstance(new_cfg, StudyLibraryConfig):
                clean_cfg = StudyLibraryConfig.from_dict(new_cfg.to_dict())
            elif isinstance(new_cfg, dict):
                clean_cfg = StudyLibraryConfig.from_dict(new_cfg)
            else:
                return False
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 설정 검증 오류] {exc}")
            return False

        with self._sl_lock:
            prev_root = str(getattr(self._sl_cfg, "root_dir", "") or "").strip() if self._sl_cfg is not None else ""
            prev_nb = str(getattr(self._sl_cfg, "notebook_name", "") or "").strip() if self._sl_cfg is not None else ""
            self._sl_cfg = clean_cfg
            if self._sl_reader is not None:
                try:
                    upd_fn = getattr(self._sl_reader, "update_config", None)
                    if callable(upd_fn):
                        upd_fn(clean_cfg)
                    else:
                        self._sl_reader._config = clean_cfg
                except Exception:
                    pass
            self._sl_toc_cache_key = None
            self._sl_toc_cache_val = ""
            index = self._sl_index

        try:
            save_study_library_config(clean_cfg)
        except Exception as exc:
            self.log(f"⚠️ [공부 서재 설정 저장 오류] {exc}")

        if (not bool(clean_cfg.enabled)) and self._is_study_library_reading_active():
            self.study_library_stop_reading(save_bookmark=True)

        new_root = str(clean_cfg.root_dir or "").strip()
        should_reindex = False
        if reindex_if_root_changed and new_root and Path(new_root).is_dir():
            if new_root != prev_root:
                should_reindex = True
            elif index is not None:
                try:
                    if not index.list_books():
                        should_reindex = True
                except Exception:
                    pass
        if should_reindex:
            self.study_library_reindex_async(new_root, force=False)

        self._notify_study_library_ui_changed()
        new_nb = str(getattr(clean_cfg, "notebook_name", "") or "").strip()
        if new_nb != prev_nb:
            if new_nb:
                self.log(f"📓 [Gemini 노트북 연동] '{new_nb}' — 다음 턴/새 대화에 자동 첨부됩니다.")
            else:
                self.log("📓 [Gemini 노트북 연동] 노트북 자동 첨부가 해제되었습니다.")
        self.log("📚 [공부 서재 설정 적용] study_library_config.json 저장 및 실시간 반영 완료.")
        return True

    def study_library_select_book(self, book_id: str, *, pdf_page: int | None = None) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        bid = str(book_id or "").strip()
        if not bid:
            return False
        with self._sl_lock:
            cfg = self._sl_cfg
            index = self._sl_index
            bookmarks = self._sl_bookmarks
            reader = self._sl_reader
        if index is None:
            return False
        try:
            book = index.get_book(bid)
        except Exception:
            book = None
        if book is None:
            return False

        target_page = 1
        if pdf_page is not None and int(pdf_page) >= 1:
            target_page = int(pdf_page)
        elif bookmarks is not None:
            try:
                bm = bookmarks.get(bid)
                if bm is not None and int(getattr(bm, "pdf_page", 0) or 0) >= 1:
                    target_page = int(bm.pdf_page)
            except Exception:
                pass
        if int(getattr(book, "page_count", 0) or 0) > 0:
            target_page = max(1, min(int(book.page_count), target_page))

        if cfg is not None:
            with self._sl_lock:
                cfg.active_book_id = bid
                self._sl_toc_cache_key = None
                self._sl_toc_cache_val = ""
            try:
                from src.study_library import save_study_library_config

                save_study_library_config(cfg)
            except Exception:
                pass

        if reader is not None:
            try:
                reader.jump_to_page(pdf_page=target_page, book_id=bid, persist=True)
            except Exception:
                pass

        self._notify_study_library_ui_changed()
        self.log(f"📖 [공부 서재 책 선택] {getattr(book, 'title', bid)} (p.{target_page})")
        return True

    def study_library_clear_bookmark(self, book_id: str | None = None) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        with self._sl_lock:
            bookmarks = self._sl_bookmarks
            reader = self._sl_reader
        if bookmarks is None:
            return False
        clean_bid = str(book_id).strip() if book_id is not None else None
        if clean_bid == "":
            clean_bid = None
        try:
            bookmarks.clear(book_id=clean_bid, persist=True)
        except Exception as exc:
            self.log(f"⚠️ [책갈피 초기화 오류] {exc}")
            return False
        if reader is not None:
            try:
                snap = reader.get_snapshot()
                if clean_bid is None or str(getattr(snap, "book_id", "") or "") == clean_bid:
                    if not reader.is_reading():
                        reader.stop(persist_bookmark=False)
            except Exception:
                pass
        self._notify_study_library_ui_changed()
        self.log("🔖 [책갈피 초기화] 저장된 읽기 위치를 초기화했습니다.")
        return True

    def study_library_reindex_async(
        self,
        root_dir: str | None = None,
        *,
        force: bool = False,
        on_progress: Callable[..., Any] | None = None,
        on_done: Callable[..., Any] | None = None,
    ) -> bool:
        if not getattr(self, "_sl_available", False):
            if callable(on_done):
                try:
                    on_done(None, "공부 서재 모듈이 비활성화되어 있습니다.")
                except Exception:
                    pass
            return False
        with self._sl_lock:
            cfg = self._sl_cfg
            index = self._sl_index
            target_root = str(
                root_dir if root_dir is not None else (getattr(cfg, "root_dir", "") if cfg is not None else "")
            ).strip()
            if (not target_root) or index is None:
                if callable(on_done):
                    try:
                        on_done(None, "교재 폴더가 설정되어 있지 않습니다.")
                    except Exception:
                        pass
                return False
            if self._sl_indexing:
                self._sl_reindex_pending = (target_root, bool(force))
                if on_progress is not None or on_done is not None:
                    self._sl_reindex_callbacks.append((on_progress, on_done))
                return True
            self._sl_indexing = True
            self._sl_index_progress = "교재 폴더 스캔 중..."
            self._sl_index_done = 0
            self._sl_index_total = 0
            self._sl_reindex_pending = None
            self._sl_reindex_callbacks = [(on_progress, on_done)] if (on_progress is not None or on_done is not None) else []

        self._notify_study_library_ui_changed()

        def _worker() -> None:
            cur_root = target_root
            cur_force = bool(force)
            while True:
                last_ui_mono = 0.0
                stats = None
                err_msg = ""
                with self._sl_lock:
                    batch_cbs = list(self._sl_reindex_callbacks)
                    self._sl_reindex_callbacks = []

                def _on_prog(prog: Any) -> None:
                    nonlocal last_ui_mono
                    done_n = int(getattr(prog, "processed_files", 0) or 0)
                    tot_n = int(getattr(prog, "total_files", 0) or 0)
                    cur_f = str(getattr(prog, "current_file", "") or "").strip()
                    phase = str(getattr(prog, "phase", "indexing") or "indexing")
                    if phase == "scanning":
                        txt = "교재 폴더 스캔 중..."
                    elif tot_n > 0:
                        txt = f"색인 중 ({done_n}/{tot_n}) {cur_f}".strip()
                    else:
                        txt = cur_f or "색인 중..."
                    with self._sl_lock:
                        self._sl_index_done = done_n
                        self._sl_index_total = tot_n
                        self._sl_index_progress = txt
                    for p_cb, _d_cb in batch_cbs:
                        if callable(p_cb):
                            try:
                                p_cb(prog)
                            except Exception:
                                pass
                    now_m = time.monotonic()
                    if (now_m - last_ui_mono) >= 0.12 or phase in ("done", "error"):
                        last_ui_mono = now_m
                        self._notify_study_library_ui_changed(
                            state_override=self.get_study_library_ui_state(skip_db=True)
                        )

                try:
                    stats = index.scan_and_index(cur_root, progress_cb=_on_prog, force=cur_force)
                    with self._sl_lock:
                        self._sl_index_version += 1
                        self._sl_toc_cache_key = None
                        self._sl_toc_cache_val = ""
                        self._sl_index_progress = f"색인 완료 ({int(getattr(stats, 'total_books', 0) or 0)}권)"
                    fitz_miss = int(getattr(stats, "fitz_missing_books", 0) or 0)
                    miss_note = f" · PDF 미지원(PyMuPDF 미설치) {fitz_miss}권" if fitz_miss > 0 else ""
                    self.log(
                        f"📚 [공부 서재 색인 완료] 전체 {getattr(stats, 'total_books', 0)}권 "
                        f"(신규/갱신 {getattr(stats, 'indexed_books', 0)} · 유지 {getattr(stats, 'unchanged_books', 0)} · "
                        f"{float(getattr(stats, 'elapsed_sec', 0.0) or 0.0):.2f}s){miss_note}"
                    )
                except Exception as exc:
                    err_msg = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                    self.log(f"⚠️ [공부 서재 색인 오류] {err_msg}")

                next_job: tuple[str, bool] | None = None
                with self._sl_lock:
                    if self._sl_reindex_pending is not None and not getattr(self, "_closing", False):
                        next_job = self._sl_reindex_pending
                        self._sl_reindex_pending = None
                    else:
                        self._sl_indexing = False
                        if err_msg:
                            self._sl_index_progress = "색인 오류"

                err_arg = err_msg or None
                for _p_cb, d_cb in batch_cbs:
                    if callable(d_cb):
                        try:
                            d_cb(stats, err_arg)
                        except TypeError:
                            try:
                                d_cb(stats)
                            except Exception:
                                pass
                        except Exception:
                            pass

                if next_job is not None:
                    cur_root, cur_force = next_job
                    continue
                break

            self._notify_study_library_ui_changed()

        th = threading.Thread(target=_worker, daemon=True, name="study-library-reindex")
        self._track_startup_bg_thread(th)
        th.start()
        return True

    def _resolve_default_study_book_and_page(
        self,
        book_id: str | None = None,
        pdf_page: int | None = None,
    ) -> tuple[str, int, int]:
        """Resolve `(book_id, pdf_page_1based, start_sentence_idx)` from explicit args, reader, config, bookmark, or first active book."""
        with self._sl_lock:
            cfg = self._sl_cfg
            index = self._sl_index
            bookmarks = self._sl_bookmarks
            reader = self._sl_reader
        if index is None:
            return "", 0, 0

        target_bid = str(book_id or "").strip()
        if not target_bid and reader is not None:
            try:
                snap = reader.get_snapshot()
                if str(getattr(snap, "book_id", "") or "").strip():
                    target_bid = str(snap.book_id).strip()
            except Exception:
                pass
        if not target_bid and cfg is not None:
            cfg_bid = str(getattr(cfg, "active_book_id", "") or "").strip()
            if cfg_bid and index.get_book(cfg_bid) is not None:
                target_bid = cfg_bid
        if not target_bid and bookmarks is not None:
            try:
                last_bm = bookmarks.get_last()
                if last_bm is not None and index.get_book(last_bm.book_id) is not None:
                    target_bid = str(last_bm.book_id)
            except Exception:
                pass
        if not target_bid:
            try:
                active_books = index.list_books(cfg=cfg, active_only=True) if cfg is not None else index.list_books()
                if active_books:
                    target_bid = str(active_books[0].book_id)
            except Exception:
                pass
        if not target_bid:
            return "", 0, 0

        book = index.get_book(target_bid)
        if book is None:
            return "", 0, 0

        if pdf_page is not None and int(pdf_page) >= 1:
            t_page = int(pdf_page)
            s_idx = 0
        else:
            t_page = 1
            s_idx = 0
            if bookmarks is not None:
                try:
                    bm = bookmarks.get(target_bid)
                    if bm is not None and int(getattr(bm, "pdf_page", 0) or 0) >= 1:
                        t_page = int(bm.pdf_page)
                        s_idx = max(0, int(getattr(bm, "sentence_idx", 0) or 0))
                except Exception:
                    pass
        if int(getattr(book, "page_count", 0) or 0) > 0:
            t_page = max(1, min(int(book.page_count), t_page))
        return target_bid, t_page, s_idx

    def _interrupt_active_turn_for_study_reading(self) -> None:
        """Stop active playback/generation cleanly without altering Study Library reader state."""
        with self._turn_interrupt_lock:
            self._active_turn_interrupt.set()
            self.abort_current_playback()
            self._active_audio_playing_until = 0.0
            self._barge_in_ducking = False
            self._drain_companion_turn_queue()
        self._abort_active_browser_prompt()

    def _enqueue_study_read_page_turn(self, *, generation: int = 0, interrupt_existing: bool = True) -> bool:
        if not self._is_live_call_connected_for_study():
            return False
        if interrupt_existing:
            self._interrupt_active_turn_for_study_reading()
        now = time.monotonic()
        with self._turn_interrupt_lock:
            confirmed = self.companion_sm.on_user_speech_confirmed(now)
            if not confirmed:
                return False
            turn_seq = self.companion_sm.current_turn_seq
            return self._enqueue_companion_turn(
                "study_read_page",
                {"generation": int(generation)},
                revert_turn_seq=turn_seq,
            )

    def study_library_start_reading(
        self,
        mode: str | None = None,
        *,
        book_id: str | None = None,
        pdf_page: int | None = None,
    ) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        with self._sl_lock:
            cfg = self._sl_cfg
            reader = self._sl_reader
        if cfg is None or reader is None:
            return False

        eff_mode = str(mode or getattr(cfg, "reading_mode", "read_explain") or "read_explain").strip().lower()
        if eff_mode not in ("read_faithful", "read_explain"):
            eff_mode = "read_explain"

        target_bid, target_page, start_sidx = self._resolve_default_study_book_and_page(
            book_id=book_id,
            pdf_page=pdf_page,
        )
        if not target_bid:
            self.log("📚 [라이브 낭독] 읽을 교재가 없습니다. 먼저 [⚙️ 서재]에서 교재 폴더를 선택해 주세요.")
            self._notify_study_library_ui_changed()
            return False

        with self._sl_lock:
            cfg.enabled = True
            cfg.active_book_id = target_bid
            cfg.reading_mode = eff_mode
            self._sl_toc_cache_key = None
            self._sl_toc_cache_val = ""
        try:
            from src.study_library import save_study_library_config

            save_study_library_config(cfg)
        except Exception:
            pass

        snap = reader.start_reading(
            target_bid,
            pdf_page=target_page,
            sentence_idx=start_sidx,
            mode=eff_mode,
        )
        if not self._is_live_call_connected_for_study():
            try:
                reader.pause(persist=True)
            except Exception:
                pass
            self.log("📚 [라이브 낭독 안내] 통화가 연결된 상태에서 낭독을 시작할 수 있습니다. 먼저 통화를 시작해 주세요.")
            self._notify_study_library_ui_changed()
            return False

        enqueued = self._enqueue_study_read_page_turn(
            generation=int(getattr(snap, "generation", 0) or 0),
            interrupt_existing=True,
        )
        if not enqueued:
            try:
                reader.pause(persist=True)
            except Exception:
                pass
            self._notify_study_library_ui_changed()
            return False

        mode_kr = "원문 낭독" if eff_mode == "read_faithful" else "해설형 낭독"
        self.log(f"📖 [라이브 낭독 시작] {getattr(snap, 'book_title', target_bid)} p.{target_page} ({mode_kr})")
        self._notify_study_library_ui_changed()
        return True

    def study_library_toggle_pause(self) -> str:
        if not getattr(self, "_sl_available", False):
            return "idle"
        with self._sl_lock:
            cfg = self._sl_cfg
            reader = self._sl_reader
        if reader is None:
            return "idle"

        if reader.is_reading():
            snap = reader.pause(persist=True)
            self._interrupt_active_turn_for_study_reading()
            self.log(
                f"⏸️ [라이브 낭독 일시정지] {getattr(snap, 'book_title', '')} "
                f"p.{getattr(snap, 'pdf_page', 0)}에 책갈피를 저장했습니다."
            )
            self._notify_study_library_ui_changed()
            return str(getattr(snap, "state", "paused") or "paused").lower()

        if reader.is_paused():
            if not self._is_live_call_connected_for_study():
                self.log("📚 [이어읽기 안내] 먼저 통화를 연결한 뒤 이어읽기를 눌러 주세요.")
                self._notify_study_library_ui_changed()
                return "paused"
            if cfg is not None and not bool(getattr(cfg, "enabled", False)):
                with self._sl_lock:
                    cfg.enabled = True
                    self._sl_toc_cache_key = None
                    self._sl_toc_cache_val = ""
                try:
                    from src.study_library import save_study_library_config

                    save_study_library_config(cfg)
                except Exception:
                    pass
            snap = reader.resume()
            if reader.is_reading():
                ok = self._enqueue_study_read_page_turn(
                    generation=int(getattr(snap, "generation", 0) or 0),
                    interrupt_existing=True,
                )
                if not ok:
                    snap = reader.pause(persist=True)
                else:
                    self.log(
                        f"▶️ [라이브 낭독 이어읽기] {getattr(snap, 'book_title', '')} "
                        f"p.{getattr(snap, 'pdf_page', 0)}부터 이어서 읽습니다."
                    )
            self._notify_study_library_ui_changed()
            return str(getattr(snap, "state", "idle") or "idle").lower()

        self.study_library_start_reading()
        snap = reader.get_snapshot()
        return str(getattr(snap, "state", "idle") or "idle").lower()

    def study_library_step_page(self, delta: int) -> bool:
        if not getattr(self, "_sl_available", False):
            return False
        with self._sl_lock:
            reader = self._sl_reader
            index = self._sl_index
        if reader is None or index is None:
            return False

        step = int(delta)
        snap = reader.get_snapshot()
        was_reading = bool(reader.is_reading())
        if not str(getattr(snap, "book_id", "") or "").strip():
            bid, cur_page, _ = self._resolve_default_study_book_and_page()
            if not bid:
                return False
            book = index.get_book(bid)
            max_p = int(getattr(book, "page_count", 0) or 0) if book is not None else 0
            new_p = max(1, cur_page + step)
            if max_p > 0:
                new_p = min(max_p, new_p)
            new_snap = reader.jump_to_page(pdf_page=new_p, book_id=bid, persist=True)
        else:
            new_snap = reader.step_page(step, persist=True)
        if new_snap is None:
            return False

        if was_reading and self._is_live_call_connected_for_study():
            self._enqueue_study_read_page_turn(
                generation=int(getattr(new_snap, "generation", 0) or 0),
                interrupt_existing=True,
            )
        self._notify_study_library_ui_changed()
        self.log(
            f"📄 [페이지 이동] {getattr(new_snap, 'book_title', '')} p.{getattr(new_snap, 'pdf_page', 0)}"
        )
        return True

    def study_library_stop_reading(self, *, save_bookmark: bool = True) -> None:
        if not getattr(self, "_sl_available", False):
            return
        reader = getattr(self, "_sl_reader", None)
        if reader is None:
            return
        try:
            if reader.is_reading():
                reader.pause(persist=bool(save_bookmark))
            elif save_bookmark and reader.is_paused():
                reader.pause(persist=True)
        except Exception:
            pass
        self._notify_study_library_ui_changed()

    def _pause_study_library_for_barge_in(self) -> Any:
        if not getattr(self, "_sl_available", False):
            return None
        reader = getattr(self, "_sl_reader", None)
        if reader is None:
            return None
        try:
            if not reader.is_reading():
                return None
            snap = reader.on_barge_in()
            if snap is not None and str(getattr(snap, "book_id", "") or "").strip() and int(getattr(snap, "pdf_page", 0) or 0) > 0:
                with self._sl_lock:
                    self._sl_barge_in_context = (
                        str(snap.book_id).strip(),
                        int(snap.pdf_page),
                        time.monotonic(),
                    )
            self._notify_study_library_ui_changed()
            return snap
        except Exception as exc:
            self.log(f"⚠️ [낭독 끼어들기 책갈피 저장 오류] {exc}")
            return None

    def _consume_study_barge_in_context(self, *, max_age_sec: float = 20.0) -> tuple[str, int] | None:
        lock = getattr(self, "_sl_lock", None)
        if lock is None:
            return None
        with lock:
            ctx = getattr(self, "_sl_barge_in_context", None)
            self._sl_barge_in_context = None
        if not ctx:
            return None
        bid, page, ts = ctx
        if (time.monotonic() - float(ts)) > max_age_sec:
            return None
        return (bid, int(page))

    def _sync_mic_stt_config(self) -> None:
        super()._sync_mic_stt_config()
        guard_mode = str(self.cfg.get("mic_barge_in_guard", "normal") or "normal").strip().lower()
        if guard_mode not in ("sensitive", "normal", "strict"):
            guard_mode = "normal"
        mic_stt = getattr(self, "mic_stt", None)
        cfg_fn = getattr(mic_stt, "configure", None)
        if callable(cfg_fn):
            try:
                cfg_fn(barge_in_guard=guard_mode)
            except TypeError:
                pass

    def _clear_sv_frame_cache(self) -> None:
        lock = getattr(self, "_sv_last_frame_lock", None)
        if lock is not None:
            with lock:
                self._sv_last_image_bytes = None
                self._sv_last_image_mime = "image/jpeg"
                self._sv_last_active_title = ""
                self._sv_force_next_attach = False
        else:
            self._sv_last_image_bytes = None
            self._sv_last_image_mime = "image/jpeg"
            self._sv_last_active_title = ""
            self._sv_force_next_attach = False

    def _set_sv_force_next_attach(self, flag: bool) -> None:
        lock = getattr(self, "_sv_last_frame_lock", None)
        if lock is not None:
            with lock:
                self._sv_force_next_attach = bool(flag)
        else:
            self._sv_force_next_attach = bool(flag)

    def _get_sv_force_next_attach(self) -> bool:
        lock = getattr(self, "_sv_last_frame_lock", None)
        if lock is not None:
            with lock:
                return bool(getattr(self, "_sv_force_next_attach", False))
        return bool(getattr(self, "_sv_force_next_attach", False))

    def _cache_sv_turn_frame(
        self,
        frame_bytes: bytes | None,
        *,
        active_title: str = "",
        image_mime: str = "image/jpeg",
        deduplicated: bool = False,
        blocked_by_privacy: bool = False,
    ) -> tuple[bytes | None, str, str]:
        """
        Maintain the latest non-empty Screen Vision JPEG & window title per active session
        so deduplicated follow-up turns still attach the exact unchanged page to Study Board.
        Never returns cached bytes when `blocked_by_privacy=True`.
        """
        norm_title = str(active_title or "").strip()
        norm_mime = str(image_mime or "image/jpeg").strip().lower() or "image/jpeg"
        if blocked_by_privacy:
            return None, "image/jpeg", ""

        lock = getattr(self, "_sv_last_frame_lock", None)
        if frame_bytes:
            raw_copy = bytes(frame_bytes)
            if lock is not None:
                with lock:
                    self._sv_last_image_bytes = raw_copy
                    self._sv_last_image_mime = norm_mime
                    if norm_title:
                        self._sv_last_active_title = norm_title
            else:
                self._sv_last_image_bytes = raw_copy
                self._sv_last_image_mime = norm_mime
                if norm_title:
                    self._sv_last_active_title = norm_title
            return raw_copy, norm_mime, norm_title

        if deduplicated:
            if lock is not None:
                with lock:
                    cached_bytes = self._sv_last_image_bytes
                    cached_mime = self._sv_last_image_mime
                    cached_title = self._sv_last_active_title
            else:
                cached_bytes = getattr(self, "_sv_last_image_bytes", None)
                cached_mime = getattr(self, "_sv_last_image_mime", "image/jpeg")
                cached_title = getattr(self, "_sv_last_active_title", "")
            if cached_bytes and ((not norm_title) or (not cached_title) or (norm_title == cached_title)):
                return cached_bytes, cached_mime, norm_title or cached_title

        if norm_title:
            if lock is not None:
                with lock:
                    self._sv_last_active_title = norm_title
            else:
                self._sv_last_active_title = norm_title
        return None, norm_mime, norm_title

    def _get_active_screen_vision_title_hint(self) -> str:
        """Read the best-known active Screen Vision window title without triggering a screen capture."""
        watcher = getattr(self, "_screen_watcher", None)
        if watcher is None or (not getattr(watcher, "enabled", False)) or getattr(watcher, "paused", False):
            return ""
        # 1. Freshest background poll title from ScreenWatcher (updates every ~1.5s)
        poll_title = str(getattr(watcher, "_last_poll_title", "") or "").strip()
        if poll_title:
            return poll_title
        # 2. Cached active title from our last user-turn capture
        lock = getattr(self, "_sv_last_frame_lock", None)
        if lock is not None:
            with lock:
                cached_title = str(getattr(self, "_sv_last_active_title", "") or "").strip()
        else:
            cached_title = str(getattr(self, "_sv_last_active_title", "") or "").strip()
        if cached_title:
            return cached_title
        # 3. Last sent title or explicit target window title on watcher
        sent_title = str(getattr(watcher, "_last_sent_title", "") or "").strip()
        if sent_title:
            return sent_title
        w_cfg = getattr(watcher, "_cfg", None)
        if isinstance(w_cfg, dict) and w_cfg.get("target_kind") == "window":
            t_title = str(w_cfg.get("target_window_title") or "").strip()
            if t_title:
                return t_title
        return ""

    def _build_screen_vision_source_meta(self, active_title: str = "") -> dict[str, Any]:
        """Build Study Board `source_meta` for Screen Vision turns (enriching with matched Study Library book if any)."""
        clean_title = str(active_title or "").strip()
        meta: dict[str, Any] = {
            "source_kind": "screen_vision",
            "book_title": "",
            "shelf_name": "",
            "printed_page": None,
            "pdf_page": None,
            "total_pages": None,
            "active_title": clean_title,
            "section_title": "",
        }
        if clean_title and getattr(self, "_sl_available", False) and getattr(self, "_sl_index", None) is not None:
            try:
                from src.study_library.retriever import match_book_from_window_title

                sl_cfg = getattr(self, "_sl_cfg", None)
                active_books = (
                    self._sl_index.list_books(cfg=sl_cfg, active_only=True)
                    if sl_cfg is not None
                    else self._sl_index.list_books()
                )
                matched = match_book_from_window_title(clean_title, active_books)
                if matched is not None:
                    meta["book_title"] = str(matched.title or "")
                    meta["shelf_name"] = str(matched.shelf or "")
                    meta["total_pages"] = int(matched.page_count) if int(matched.page_count or 0) > 0 else None
            except Exception:
                pass
        return meta

    def _on_study_visual_from_call(
        self,
        spec: dict[str, Any],
        *,
        turn_char: dict[str, Any] | None = None,
        auto_open_override: bool | None = None,
        source_image_bytes: bytes | None = None,
        source_image_mime: str = "image/jpeg",
        source_meta: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(spec, dict):
            return
        sv_cfg = getattr(self, "_sv_cfg", None)
        sv_auto = bool(sv_cfg.get("study_board_auto_open", True)) if isinstance(sv_cfg, dict) else True
        want_auto = sv_auto if auto_open_override is None else bool(auto_open_override)
        if getattr(self, "_study_board", None) is None and getattr(self, "_sv_available", False):
            try:
                from src.screen_vision import EconomicsStudyBoard

                self._study_board = EconomicsStudyBoard(on_log=self.log)
            except Exception:
                pass

        recv_fn = getattr(self, "_on_study_visual_received", None)
        can_delegate_recv = callable(recv_fn) and (
            want_auto == sv_auto or _fn_accepts_kwarg(recv_fn, "auto_open_override")
        )
        if can_delegate_recv:
            recv_kw: dict[str, Any] = {"turn_char": turn_char}
            if _fn_accepts_kwarg(recv_fn, "auto_open_override"):
                recv_kw["auto_open_override"] = auto_open_override
            if _fn_accepts_kwarg(recv_fn, "source_image_bytes"):
                recv_kw["source_image_bytes"] = source_image_bytes
            if _fn_accepts_kwarg(recv_fn, "source_image_mime"):
                recv_kw["source_image_mime"] = source_image_mime
            if _fn_accepts_kwarg(recv_fn, "source_meta"):
                recv_kw["source_meta"] = source_meta
            recv_fn(spec, **recv_kw)
            return

        board = getattr(self, "_study_board", None)
        if board is None:
            if callable(recv_fn):
                recv_kw_fb: dict[str, Any] = {"turn_char": turn_char}
                if _fn_accepts_kwarg(recv_fn, "source_image_bytes"):
                    recv_kw_fb["source_image_bytes"] = source_image_bytes
                if _fn_accepts_kwarg(recv_fn, "source_image_mime"):
                    recv_kw_fb["source_image_mime"] = source_image_mime
                if _fn_accepts_kwarg(recv_fn, "source_meta"):
                    recv_kw_fb["source_meta"] = source_meta
                recv_fn(spec, **recv_kw_fb)
            return
        try:
            ch = turn_char if isinstance(turn_char, dict) else (self.current_char if isinstance(self.current_char, dict) else {})
            char_name = str(ch.get("name_kr") or self.current_char_id or "").strip()
            push_fn = board.push_visual
            push_kw: dict[str, Any] = {
                "character_name": char_name,
                "auto_open": want_auto,
            }
            if _fn_accepts_kwarg(push_fn, "source_image_bytes"):
                push_kw["source_image_bytes"] = source_image_bytes
            if _fn_accepts_kwarg(push_fn, "source_image_mime"):
                push_kw["source_image_mime"] = source_image_mime
            if _fn_accepts_kwarg(push_fn, "source_meta"):
                push_kw["source_meta"] = source_meta
            push_fn(spec, **push_kw)
            self.log("📊 [학습 보드] 새 그래프/수식 카드 업데이트")
        except Exception as exc:
            self.log(f"⚠️ [학습 보드] 카드 업데이트 오류: {exc}")



_SINGLE_INSTANCE_MUTEX: Any = None


def _focus_existing_bridge_window() -> bool:
    if os.name != "nt":
        return False
    found_ref = [False]
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        user32.EnumWindows.argtypes = [WNDENUMPROC, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_int
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.ShowWindow.restype = ctypes.c_int
        user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        user32.SetForegroundWindow.restype = ctypes.c_int

        def _enum_cb(hwnd: int, _lparam: int) -> int:
            if user32.IsWindowVisible(hwnd):
                buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, buf, 256)
                if buf.value in (APP_DISPLAY_NAME, "MomoTalk") or APP_DISPLAY_NAME in buf.value or "실시간 보이스 브릿지" in buf.value:
                    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                    user32.SetForegroundWindow(hwnd)
                    found_ref[0] = True
                    return 0
            return 1

        user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
    except Exception:
        pass
    return found_ref[0]


def _get_bridge_pid_file() -> Path:
    return get_cache_dir() / "bridge.pid"


def _norm_exe_path(path_str: str) -> str:
    raw = str(path_str or "").strip()
    if not raw:
        return ""
    try:
        return os.path.normcase(str(Path(raw).resolve()))
    except OSError:
        return os.path.normcase(str(Path(raw)))


def _get_win32_process_image_path(proc_handle: Any) -> str:
    """Return the resolved Win32 executable image path via QueryFullProcessImageNameW, or '' on failure."""
    if os.name != "nt" or not proc_handle:
        return ""
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        k32.QueryFullProcessImageNameW.restype = ctypes.c_int
        buf = ctypes.create_unicode_buffer(4096)
        size = ctypes.c_uint32(len(buf))
        if k32.QueryFullProcessImageNameW(proc_handle, 0, buf, ctypes.byref(size)) and buf.value:
            try:
                return str(Path(buf.value).resolve())
            except OSError:
                return str(Path(buf.value))
    except Exception:
        pass
    return ""


def _get_current_process_image_path() -> str:
    """Return the actual OS image path of this process (matching QueryFullProcessImageNameW in Windows .venv)."""
    if os.name == "nt":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            img = _get_win32_process_image_path(k32.GetCurrentProcess())
            if img:
                return img
        except Exception:
            pass
    if sys.executable:
        try:
            return str(Path(sys.executable).resolve())
        except OSError:
            return str(Path(sys.executable))
    return ""


def _get_win32_process_creation_time_100ns(proc_handle: Any) -> int | None:
    """Return a Windows process creation timestamp (64-bit FILETIME in 100ns ticks), or None on failure."""
    if os.name != "nt" or not proc_handle:
        return None
    try:
        class _FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        k32.GetProcessTimes.restype = ctypes.c_int
        ct, et, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        if k32.GetProcessTimes(proc_handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
            return (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
    except Exception:
        pass
    return None


def _get_current_process_creation_time_100ns() -> int | None:
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        return _get_win32_process_creation_time_100ns(k32.GetCurrentProcess())
    except Exception:
        return None


def _parse_bridge_pid_record(raw: str) -> tuple[int | None, int | None, str]:
    """Parse `bridge.pid` supporting both JSON `{pid, create_time_100ns, exe}` and legacy plain-PID files."""
    s = str(raw or "").strip()
    if not s:
        return None, None, ""
    if s.isdigit():
        return int(s), None, ""
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                pid_val = obj.get("pid")
                ct_val = obj.get("create_time_100ns")
                exe_val = str(obj.get("exe") or "").strip()
                pid_int = int(pid_val) if isinstance(pid_val, int) and not isinstance(pid_val, bool) else None
                ct_int = int(ct_val) if isinstance(ct_val, int) and not isinstance(ct_val, bool) and ct_val > 0 else None
                return pid_int, ct_int, exe_val
        except Exception:
            return None, None, ""
    return None, None, ""


def _remove_bridge_pid_file() -> None:
    try:
        pid_file = _get_bridge_pid_file()
        if pid_file.exists() and not pid_file.is_symlink():
            rec_pid, _rec_ct, _rec_exe = _parse_bridge_pid_record(pid_file.read_text(encoding="utf-8"))
            if rec_pid == os.getpid():
                pid_file.unlink(missing_ok=True)
    except Exception:
        pass


def _write_bridge_pid_file() -> None:
    try:
        pid_file = _get_bridge_pid_file()
        if pid_file.is_symlink():
            return
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": int(os.getpid()),
            "create_time_100ns": _get_current_process_creation_time_100ns(),
            "exe": _get_current_process_image_path(),
        }
        pid_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        atexit.register(_remove_bridge_pid_file)
    except Exception:
        pass


def _terminate_stale_windowless_bridges() -> None:
    """Terminate a stale windowless previous bridge process recorded in bridge.pid using native Win32 API.

    Verifies process image name AND creation timestamp (preventing accidental termination of an
    unrelated Python process if Windows recycled a stale PID).
    """
    if os.name != "nt":
        return
    try:
        pid_file = _get_bridge_pid_file()
        if not pid_file.is_file() or pid_file.is_symlink():
            return
        stale_pid, recorded_ctime, recorded_exe = _parse_bridge_pid_record(pid_file.read_text(encoding="utf-8"))
        if stale_pid is None or stale_pid <= 0 or stale_pid == os.getpid():
            return
        PROCESS_TERMINATE = 0x0001
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        k32.QueryFullProcessImageNameW.restype = ctypes.c_int
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.TerminateProcess.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        handle = k32.OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, False, stale_pid)
        if not handle:
            return
        try:
            buf = ctypes.create_unicode_buffer(4096)
            size = ctypes.c_uint32(len(buf))
            if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return
            img_path = Path(buf.value)
            if img_path.name.lower() not in ("python.exe", "pythonw.exe"):
                return
            if recorded_ctime is not None:
                actual_ctime = _get_win32_process_creation_time_100ns(handle)
                if actual_ctime is None or actual_ctime != recorded_ctime:
                    return
                if recorded_exe and _norm_exe_path(str(img_path)) != _norm_exe_path(recorded_exe):
                    return
            else:
                # Legacy plain-PID file without creation timestamp: only terminate if running from this project's .venv
                try:
                    if not img_path.resolve().is_relative_to((ROOT_DIR / ".venv").resolve()):
                        return
                except OSError:
                    return
            k32.TerminateProcess(handle, 1)
        finally:
            k32.CloseHandle(handle)
    except Exception:
        pass


def _offer_startup_settings_reset_recovery(err_text: str) -> bool:
    """Ask the user whether to restore default settings (keeping Fish key & Gemini login) after a fatal startup error."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.MessageBoxW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        user32.MessageBoxW.restype = ctypes.c_int
        lines = [ln.strip() for ln in _redact_secrets(str(err_text or "")).splitlines() if ln.strip()]
        short_err = lines[-1][:220] if lines else ""
        body = (
            "앱 시작 중 오류가 발생했습니다. 손상되거나 잘못된 사용자 설정이 원인일 수 있습니다.\n\n"
            "【유지】 Fish Audio API 키 · AI 브라우저 로그인 세션(BrowserProfile) · 대화 기억\n"
            "【초기화】 나머지 앱 설정 · 사용자 selectors.json (자동 백업 후 초기화)\n\n"
            "설정을 기본값으로 복원하고 다시 시작하시겠습니까?"
        )
        if short_err:
            body += f"\n\n(오류 요약: {short_err})"
        res = int(user32.MessageBoxW(0, body, "보이스 브릿지 시작 오류 — 기본값 복원", 0x04 | 0x30))
        return res == 6  # IDYES
    except Exception:
        return False


def main(argv: list[str] | None = None) -> None:
    global _SINGLE_INSTANCE_MUTEX
    cli_args = list(sys.argv[1:] if argv is None else argv)
    try:
        if "--reset-browser-only" in cli_args or "--reset-browser" in cli_args:
            reset_browser_profile()
            if "--reset-browser-only" in cli_args and "--reset-settings" not in cli_args:
                return

        if "--reset-settings-only" in cli_args or "--reset-settings" in cli_args:
            reset_settings_to_defaults(
                app_root=ROOT_DIR,
                reason="cli_reset",
                preserve_fish_api_key=True,
                reset_rvc_config=True,
                reset_user_selectors=True,
            )
            if "--reset-settings-only" in cli_args:
                return

        # Optional `--wait-pid=<PID>` used by Colab-preserving handoff reload
        wait_pid: int | None = None
        for idx_a, arg_v in enumerate(cli_args):
            if arg_v.startswith("--wait-pid="):
                try:
                    wait_pid = int(arg_v.split("=", 1)[1].strip())
                except ValueError:
                    wait_pid = None
            elif arg_v == "--wait-pid" and idx_a + 1 < len(cli_args):
                try:
                    wait_pid = int(cli_args[idx_a + 1].strip())
                except ValueError:
                    wait_pid = None
        if wait_pid and wait_pid > 0 and wait_pid != os.getpid() and os.name == "nt":
            try:
                k32_w = ctypes.WinDLL("kernel32", use_last_error=True)
                k32_w.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
                k32_w.OpenProcess.restype = ctypes.c_void_p
                k32_w.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                k32_w.WaitForSingleObject.restype = ctypes.c_uint32
                k32_w.CloseHandle.argtypes = [ctypes.c_void_p]
                k32_w.CloseHandle.restype = ctypes.c_int
                h_prev = k32_w.OpenProcess(0x00100000, 0, wait_pid)  # SYNCHRONIZE
                if h_prev:
                    try:
                        k32_w.WaitForSingleObject(h_prev, 8000)
                    finally:
                        k32_w.CloseHandle(h_prev)
                time.sleep(0.20)
            except Exception:
                pass

        if os.name == "nt":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
                k32.CreateMutexW.restype = ctypes.c_void_p
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_int
                _SINGLE_INSTANCE_MUTEX = k32.CreateMutexW(
                    None, False, "Local\\BlueArchive_AruFishBridge_v4_SingleInstance"
                )
                if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                    if _focus_existing_bridge_window():
                        if _SINGLE_INSTANCE_MUTEX:
                            k32.CloseHandle(_SINGLE_INSTANCE_MUTEX)
                            _SINGLE_INSTANCE_MUTEX = None
                        return
                    if _SINGLE_INSTANCE_MUTEX:
                        k32.CloseHandle(_SINGLE_INSTANCE_MUTEX)
                        _SINGLE_INSTANCE_MUTEX = None
                    _terminate_stale_windowless_bridges()
                    time.sleep(0.25)
                    _SINGLE_INSTANCE_MUTEX = k32.CreateMutexW(
                        None, False, "Local\\BlueArchive_AruFishBridge_v4_SingleInstance"
                    )
                _write_bridge_pid_file()
            except Exception:
                pass
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BlueArchive.AruVoiceBridge.v4")
            except Exception:
                pass
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass

        colab_requested = "--colab-s2pro" in cli_args
        open_studio_requested = "--open-studio" in cli_args
        root: tk.Tk | None = None
        app: AruFishBridgeApp | None = None
        try:
            root = tk.Tk()
            app = AruFishBridgeApp(root, enable_colab_on_startup=colab_requested)
        except Exception:
            first_tb = traceback.format_exc()
            try:
                if root is not None:
                    root.destroy()
            except Exception:
                pass
            if _offer_startup_settings_reset_recovery(first_tb):
                try:
                    reset_settings_to_defaults(
                        app_root=ROOT_DIR,
                        reason="startup_error_recovery",
                        preserve_fish_api_key=True,
                        reset_rvc_config=True,
                        reset_user_selectors=True,
                    )
                except Exception as reset_exc:
                    _report_fatal_startup_error(
                        "보이스 브릿지 설정 복원 오류",
                        f"설정 기본값 복원 중 오류가 발생했습니다: {reset_exc}\n\n[최초 시작 오류]\n{first_tb}",
                    )
                    raise
                root = tk.Tk()
                app = AruFishBridgeApp(root, enable_colab_on_startup=colab_requested)
            else:
                raise
        if app is not None:
            app._install_process_exit_handlers()
            if open_studio_requested:
                try:
                    app.root.after(220, lambda: app.open_voice_reader_studio(auto_probe_drama3=True))
                except Exception:
                    pass
        root.mainloop()
    except Exception:
        _report_fatal_startup_error("보이스 브릿지 실행 오류", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
