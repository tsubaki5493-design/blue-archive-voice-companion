"""
First-Run & Preferences Settings Dialog (%LOCALAPPDATA%\\VoiceCompanionData\\config.json)
----------------------------------------------------------------------------------------
MomoTalk-styled tabbed configuration window isolating all personal credentials in
%LOCALAPPDATA% while housing:
  - Tab 0: 프롬프트 해석 버전 (공식 원작 vs 2차창작 4종) & 커스텀 페르소나 지시문
  - Tab 1: 1단계 — 스팀 음성(.molru) 추출 & Fish Audio / Gemini 연동 인증
  - Tab 2: 2단계 — 캐릭터별 Voice Reference ID, 합성 엔진, 자동 감정 디렉팅
  - Tab 3: 3단계 — 통화 모드(Mode 1 / Mode 2), 오디오 장치, 모델 · 자막 · 선톡 타이머
"""

from __future__ import annotations

import importlib
import math
import os
import queue
import re
import subprocess
import threading
import tkinter as tk
import urllib.parse
import webbrowser
from copy import deepcopy
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Callable

import pyperclip

from src.controller.gemini_connector import (
    AI_PROVIDER_LABELS,
    AI_PROVIDER_SHORT_NAMES,
    CHATGPT_API_MODELS,
    CLAUDE_API_MODELS,
    GEMINI_API_MODELS,
    GEMINI_BROWSER_MODELS,
    GEMINI_THINKING_LEVEL_LABELS,
    GEMINI_THINKING_LEVELS,
    OfficialClaudeApiBackend,
    OfficialGeminiApiBackend,
    OfficialOpenAIApiBackend,
    coerce_safe_api_model_id,
    extract_safe_api_model_id,
    get_provider_api_models,
    get_provider_browser_models,
    get_provider_default_api_model,
    get_provider_default_browser_model,
    normalize_ai_provider,
    pick_best_gemini_free_model,
    split_legacy_browser_model,
)
try:
    from src.controller import colab_s2pro_backend
    from src.controller.colab_s2pro_backend import (
        COLAB_S2PRO_NOTEBOOK_URL,
        ColabS2ProBackend,
        build_colab_notebook_url,
        discover_endpoint_from_drive,
        parse_colab_connection_bundle,
        validate_colab_notebook_url,
        validate_colab_server_url,
    )
except ImportError:
    colab_s2pro_backend = None  # type: ignore[assignment]
    COLAB_S2PRO_NOTEBOOK_URL = "https://colab.research.google.com/"
    ColabS2ProBackend = None  # type: ignore[assignment,misc]

    def build_colab_notebook_url(notebook_id: str | None = None) -> str:  # type: ignore[misc]
        return COLAB_S2PRO_NOTEBOOK_URL

    def discover_endpoint_from_drive(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        return None

    def parse_colab_connection_bundle(raw_text: str) -> tuple[str, str]:  # type: ignore[misc]
        raise ValueError("Colab S2-Pro 로컬 확장 모듈이 설치되어 있지 않습니다.")

    def validate_colab_notebook_url(raw_url: str) -> str:  # type: ignore[misc]
        raise ValueError("Colab S2-Pro 로컬 확장 모듈이 설치되어 있지 않습니다.")

    def validate_colab_server_url(raw_url: str, *, resolve_dns: bool = True, fail_on_dns_error: bool = False) -> str:  # type: ignore[misc]
        raise ValueError("Colab S2-Pro 로컬 확장 모듈이 설치되어 있지 않습니다.")
from src.controller.local_mic_stt import normalize_barge_in_guard
from src.controller.subtitle_translator import (
    get_subtitle_engine_choices,
    resolve_subtitle_engine_label,
)
from src.extractor.ba_molru_extractor import (
    discover_steam_blue_archive_dir,
    is_valid_ba_game_dir,
)
from src.utils.app_paths import (
    ensure_user_selectors_copy,
    get_user_data_dir,
    is_public_release_mode,
    redact_secrets,
    save_user_config,
)
from src.utils.settings_recovery import (
    SettingsResetResult,
    extract_google_drive_id,
    is_virtual_loopback_mic_label,
    reset_browser_profile,
    reset_settings_to_defaults,
    sanitize_user_config,
)
from src.utils.ui_scroll import (
    ScrollableFrame,
    bind_responsive_wrap,
    detach_tk_var_traces,
    fit_window_to_screen,
    make_pinned_footer,
)


from src.controller.settings_tabs_mixin import (
    ALLOWED_EXTERNAL_HOSTS,
    ALLOWED_EXTERNAL_URLS,
    AUTO_VOICE_PROF_LABEL_TO_CODE,
    AUTO_VOICE_PROFILE_LABELS,
    AUTO_VOICE_VIS_LABEL_TO_CODE,
    AUTO_VOICE_VISIBILITY_LABELS,
    BOOST_LABEL_TO_VAL,
    BOOST_PRESET_LABELS,
    ENABLE_ON_DEMAND_VOICE_UI,
    FISH_MODEL_HEADERS,
    MIC_BARGE_IN_GUARD_LABEL_TO_CODE,
    MIC_BARGE_IN_GUARD_LABELS,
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
    VAD_PRESETS,
    WHISPER_LABEL_TO_CODE,
    WHISPER_MODEL_LABELS,
    SettingsTabsMixin,
    _FISH_HEX_RE,
    _FISH_URL_RE,
    _MAX_KEY_PASTE_LEN,
    _SAFE_API_MODEL_RE,
    _SAFE_REF_ID_RE,
    _build_api_warning_text,
    _clean_ref_id,
    _sanitize_single_line_secret,
    _validate_api_model_name,
    _validate_user_selectors_path,
    open_safe_external_url,
    validate_external_https_url,
)
from src.controller.settings_actions_mixin import SettingsActionsMixin

ROOT_DIR = Path(__file__).resolve().parents[2]


def _is_screen_vision_available(project_root: Path | None = None) -> bool:
    """Return True iff the local-only `src.screen_vision` package is present and importable."""
    try:
        root = (project_root if project_root is not None else ROOT_DIR).resolve()
        init_py = root / "src" / "screen_vision" / "__init__.py"
        if not init_py.is_file() or init_py.is_symlink():
            return False
        if not init_py.resolve().is_relative_to(root):
            return False
        mod = importlib.import_module("src.screen_vision")
        importlib.import_module("src.screen_vision.config")
        avail_fn = getattr(mod, "is_screen_vision_available", None)
        if callable(avail_fn):
            return bool(avail_fn())
        return bool(getattr(mod, "SCREEN_VISION_AVAILABLE", True))
    except Exception:
        return False


class SettingsDialog(SettingsTabsMixin, SettingsActionsMixin, tk.Toplevel):
    """Modal MomoTalk-themed settings window housing prompt version and Steps 1-3."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: dict[str, Any],
        on_saved: Callable[[dict[str, Any]], None],
        first_run: bool = False,
        on_open_logs: Callable[[], None] | None = None,
        extra_api_models: list[str] | None = None,
        extra_web_models: list[tuple[str, str]] | None = None,
        web_models: list[tuple[str, str]] | None = None,
        on_sync_web_models: Callable[[Callable[[list[tuple[str, str]], str, str], None]], None] | None = None,
        app: Any = None,
        initial_tab: int = 0,
        on_reset_defaults: Callable[[SettingsResetResult], None] | None = None,
        on_reset_browser_profile: Callable[[], tuple[bool, str]] | None = None,
        on_screen_vision_saved: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(parent)
        sanitized_cfg, _ = sanitize_user_config(cfg if isinstance(cfg, dict) else {})
        self.cfg = deepcopy(sanitized_cfg)
        self.on_saved = on_saved
        self.on_reset_defaults = on_reset_defaults
        self.on_reset_browser_profile = on_reset_browser_profile
        self.on_screen_vision_saved = on_screen_vision_saved
        self.first_run = first_run
        self.on_open_logs = on_open_logs
        self._on_sync_web_models = on_sync_web_models
        self.app = app
        self._sv_available: bool = _is_screen_vision_available()
        self._sv_cfg: dict[str, Any] | None = None
        self._sv_denylist: list[str] = []
        max_tab_idx = 4 if self._sv_available else 3
        self._initial_tab = 1 if (first_run and int(initial_tab) == 0) else max(0, min(max_tab_idx, int(initial_tab)))
        self._ref_trace_token: str | None = None
        self._ref_kr_trace_token: str | None = None
        self._ref_jp_trace_token: str | None = None
        self._ref_active_trace_token: str | None = None
        self._reply_lang_trace_token: str | None = None
        self._syncing_voice_lang: bool = False
        self._syncing_ref_vars: bool = False
        self._syncing_alt_vars: bool = False
        self._alt_voice_trace_tokens: list[tuple[tk.StringVar, str]] = []
        self._deleted_voice_slots: set[tuple[str, str]] = set()
        self._destroyed: bool = False
        self._pending_after_ids: set[str] = set()
        self._ui_dispatch_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_dispatch_after_id: str | None = None
        self._colab_key_shown: bool = False
        self._colab_open_nb_in_progress: bool = False
        self._start_ui_dispatch_pump()

        self._initial_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
        self._active_provider_ui = self._initial_provider

        def _parse_web_pairs(raw_list: Any) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            for item in raw_list or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    c, l = str(item[0]).strip(), str(item[1]).strip()
                    if c and l:
                        out.append((c, l))
            if len(out) == 1 and out[0][0].lower() == "default":
                return []
            return out

        def _clean_extra_api_list(raw_list: Any, provider: str) -> list[str]:
            out: list[str] = []
            seen: set[str] = set()
            for item in raw_list or []:
                cid = extract_safe_api_model_id(item, provider=provider)
                if cid and cid not in seen:
                    seen.add(cid)
                    out.append(cid)
            return out

        gem_extra_raw = extra_api_models if extra_api_models is not None else (self.cfg.get("api_models", []) or [])
        self._provider_extra_api_models: dict[str, list[str]] = {
            "gemini": _clean_extra_api_list(gem_extra_raw, "gemini"),
            "claude": _clean_extra_api_list(self.cfg.get("claude_api_models", []) or [], "claude"),
            "chatgpt": _clean_extra_api_list(self.cfg.get("openai_api_models", []) or [], "chatgpt"),
        }
        self._extra_api_models = list(self._provider_extra_api_models[self._active_provider_ui])
        self._extra_web_models = list(extra_web_models or [])
        gem_web = list(web_models) if web_models else _parse_web_pairs(self.cfg.get("web_models"))
        self._provider_account_web_models: dict[str, list[tuple[str, str]]] = {
            "gemini": gem_web,
            "claude": _parse_web_pairs(self.cfg.get("claude_web_models")),
            "chatgpt": _parse_web_pairs(self.cfg.get("chatgpt_web_models")),
        }
        self._account_web_models: list[tuple[str, str]] = list(
            self._provider_account_web_models[self._active_provider_ui]
        )
        cur_gem_bmodel, cur_tlevel = split_legacy_browser_model(
            str(self.cfg.get("gemini_browser_model", "hydrogen")),
            str(self.cfg.get("gemini_thinking_level", "low")),
        )
        self._provider_browser_model_codes: dict[str, str] = {
            "gemini": cur_gem_bmodel,
            "claude": str(self.cfg.get("claude_browser_model", "default") or "default").strip(),
            "chatgpt": str(self.cfg.get("chatgpt_browser_model", "default") or "default").strip(),
        }
        self._provider_api_model_selected: dict[str, str] = {
            "gemini": coerce_safe_api_model_id(
                self.cfg.get("gemini_api_model"),
                provider="gemini",
                default="gemini-3.5-flash-lite",
            ),
            "claude": coerce_safe_api_model_id(
                self.cfg.get("claude_api_model"),
                provider="claude",
                default="claude-sonnet-5-5",
            ),
            "chatgpt": coerce_safe_api_model_id(
                self.cfg.get("openai_api_model"),
                provider="chatgpt",
                default="gpt-5.4-mini",
            ),
        }
        self._refresh_provider_model_catalogs(self._active_provider_ui)

        title_prefix = "초기 설정 안내" if first_run else "MomoTalk Live 환경 설정"
        self.title(f"⚙️ {title_prefix} — 프롬프트 해석 · 1단계~3단계 · 개인정보 격리")
        self._dlg_w = 900
        self._dlg_h = 700
        self._tab_scrollers: list[ScrollableFrame] = []
        self._tab_scroller_by_widget: dict[str, ScrollableFrame] = {}
        self._current_build_tab_idx: int = 0
        self._searchable_sections: list[dict[str, Any]] = []
        self._search_matches: list[dict[str, Any]] = []
        self._search_match_idx: int = -1
        self._search_debounce_id: str | None = None
        self._search_trace_token: str | None = None
        self._suppress_tab_scroll_top: bool = False
        self._wrap_refreshers: list[Callable[[], None]] = []
        self.search_var = tk.StringVar(value="")
        self.configure(bg="#F3F5F8")
        self.transient(parent)
        try:
            self.grab_set()
        except tk.TclError:
            pass

        self._show_fish_key = False
        self._show_gem_key = False
        self._show_claude_key = False
        self._show_openai_key = False

        # Persona / Prompt version vars
        saved_pvar = str(self.cfg.get("persona_prompt_variant", "official") or "official")
        self.persona_variant_var = tk.StringVar(
            value=PERSONA_VARIANT_LABELS.get(saved_pvar, PERSONA_VARIANT_LABELS["official"])
        )
        self.proactive_prompt_var = tk.BooleanVar(value=bool(self.cfg.get("proactive_prompt_append", True)))
        saved_rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
        self._voice_editor_lang: str = saved_rlang
        self.reply_language_var = tk.StringVar(value=saved_rlang)
        self.jp_beginner_coach_var = tk.BooleanVar(value=bool(self.cfg.get("jp_beginner_lover_mode", False)))
        self.use_custom_persona_var = tk.BooleanVar(value=bool(self.cfg.get("use_custom_persona", False)))

        # Step 1: API keys, Fish MCP OAuth / Credit-Saver / Cache, Steam path & auth vars
        self.fish_key_var = tk.StringVar(value=str(self.cfg.get("fish_api_key", "")))
        self.fish_mcp_fallback_var = tk.BooleanVar(value=bool(self.cfg.get("fish_mcp_fallback_enabled", True)))
        self.fish_mcp_primary_var = tk.BooleanVar(value=bool(self.cfg.get("fish_mcp_primary_mode", False)))
        self.fish_credit_saver_var = tk.BooleanVar(value=bool(self.cfg.get("fish_credit_saver_mode", True)))
        self.fish_tts_cache_var = tk.BooleanVar(value=bool(self.cfg.get("fish_tts_cache_enabled", True)))
        self.colab_s2pro_enabled_var = tk.BooleanVar(value=bool(self.cfg.get("colab_s2pro_enabled", False)))
        self.colab_s2pro_url_var = tk.StringVar(value=str(self.cfg.get("colab_s2pro_url", "") or ""))
        self.colab_s2pro_key_var = tk.StringVar(value=str(self.cfg.get("colab_s2pro_api_key", "") or ""))
        self.colab_s2pro_drive_folder_var = tk.StringVar(
            value=str(self.cfg.get("colab_s2pro_drive_folder_id", "") or "")
        )
        self.colab_s2pro_notebook_id_var = tk.StringVar(
            value=str(self.cfg.get("colab_s2pro_notebook_id", "") or "")
        )
        self.colab_s2pro_endpoint_file_var = tk.StringVar(
            value=str(self.cfg.get("colab_s2pro_endpoint_file", "") or "")
        )
        self.colab_s2pro_status_var = tk.StringVar(
            value="☁️ 연결 대기 중 (Colab 서버 실행 후 '연결 정보 붙여넣기' 또는 'Drive 자동 가져오기' 클릭)"
            if not str(self.cfg.get("colab_s2pro_url", "") or "").strip()
            else f"☁️ 설정됨 ({str(self.cfg.get('colab_s2pro_url', '')).strip()[:42]})"
        )
        self._fish_mcp_busy: bool = False
        self._fish_mcp_login_in_progress: bool = False
        self._fish_mcp_refresh_in_progress: bool = False
        self._fish_mcp_login_seq: int = 0
        self._fish_mcp_cancelled_seq: int = 0
        self._fish_mcp_live_status: str = ""
        self._fish_mcp_attempt_cancel_event: Any = None
        self._fish_mcp_prompt_open: bool = False
        self.steam_game_dir_var = tk.StringVar(value=str(self.cfg.get("steam_game_dir", "") or ""))
        self.ai_provider_var = tk.StringVar(value=self._active_provider_ui)
        saved_backend = str(self.cfg.get("gemini_backend", "browser") or "browser").strip().lower()
        if saved_backend not in ("browser", "api"):
            saved_backend = "browser"
        self.gemini_backend_var = tk.StringVar(value=saved_backend)
        self._last_backend_ui: str = saved_backend
        self.gemini_key_var = tk.StringVar(value=str(self.cfg.get("gemini_api_key", "")))
        self.claude_key_var = tk.StringVar(value=str(self.cfg.get("claude_api_key", "")))
        self.openai_key_var = tk.StringVar(value=str(self.cfg.get("openai_api_key", "")))

        # Step 2: Per-character Voice & Directing vars
        saved_auto_vis = str(self.cfg.get("auto_voice_visibility", "private") or "private").strip().lower()
        self.auto_voice_vis_var = tk.StringVar(
            value=AUTO_VOICE_VISIBILITY_LABELS.get(saved_auto_vis, AUTO_VOICE_VISIBILITY_LABELS["private"])
        )
        saved_auto_prof = str(self.cfg.get("auto_voice_quality_profile", "plus200") or "plus200").strip().lower()
        self.auto_voice_prof_var = tk.StringVar(
            value=AUTO_VOICE_PROFILE_LABELS.get(saved_auto_prof, AUTO_VOICE_PROFILE_LABELS["plus200"])
        )
        cid = self._current_character_id()
        raw_saved_jp = self.cfg.get("saved_voices")
        raw_saved_kr = self.cfg.get("saved_voices_kr")
        saved_jp = raw_saved_jp if isinstance(raw_saved_jp, dict) else {}
        saved_kr = raw_saved_kr if isinstance(raw_saved_kr, dict) else {}
        init_ref_kr = str(saved_kr.get(cid) or "")
        init_ref_jp = str(saved_jp.get(cid) or ("" if saved_rlang == "ko" else self.cfg.get("fish_reference_id", "")) or "")
        self.ref_id_kr_var = tk.StringVar(value=init_ref_kr)
        self.ref_id_jp_var = tk.StringVar(value=init_ref_jp)
        self.ref_id_var = tk.StringVar(value=(init_ref_kr if saved_rlang == "ko" else init_ref_jp))
        # Dual-voice alt persona slots (e.g. Kisaki -> Kisaki_Kiki), populated in _rebuild_alt_voice_controls()
        self._alt_voice_specs: list[tuple[str, str, str]] = []  # (alt_key, slot_id, label_kr)
        self._alt_voice_vars: dict[str, tk.StringVar] = {}
        self._alt_voice_kr_vars: dict[str, tk.StringVar] = {}
        self._alt_voice_jp_vars: dict[str, tk.StringVar] = {}
        self._alt_voice_status_labels: dict[tuple[str, str], tk.Label] = {}
        init_hdr = str(self.cfg.get("fish_model_header", "s3-pro-free") or "s3-pro-free")
        if is_public_release_mode() or init_hdr not in FISH_MODEL_HEADERS:
            init_hdr = "s3-pro-free"
        self.fish_model_hdr_var = tk.StringVar(value=init_hdr)
        saved_speed = str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive")
        self.speed_mode_var = tk.StringVar(
            value=SPEED_MODE_LABELS.get(saved_speed, SPEED_MODE_LABELS["expressive"])
        )
        self.auto_emotion_var = tk.BooleanVar(value=bool(self.cfg.get("auto_emotion_directing", True)))
        saved_boost = self._safe_float(self.cfg.get("expression_boost_offset", 0.0), 0.0, -0.25, 0.25)
        closest_boost = min(BOOST_PRESET_LABELS.keys(), key=lambda k: abs(k - saved_boost))
        self.boost_preset_var = tk.StringVar(value=BOOST_PRESET_LABELS[closest_boost])
        self.vol_var = tk.DoubleVar(value=self._safe_float(self.cfg.get("output_volume", 1.0), 1.0, 0.10, 2.00))

        # Step 3: Audio devices, Models, Subtitles, Proactive timers (Mode 1 PC Mic)
        self.call_bridge_mode_var = tk.StringVar(value="mode1")

        app_out_raw = app.out_choice_var.get().strip() if app is not None and hasattr(app, "out_choice_var") else ""
        if app_out_raw.startswith("("):
            app_out_raw = ""
        self.primary_out_var = tk.StringVar(
            value=(app_out_raw or str(self.cfg.get("primary_output_device", "") or ""))
        )
        app_mic_raw = app.mic_choice_var.get().strip() if app is not None and hasattr(app, "mic_choice_var") else ""
        if app_mic_raw.startswith("(") or is_virtual_loopback_mic_label(app_mic_raw):
            app_mic_raw = ""
        cfg_mic_raw = str(self.cfg.get("mic_input_device", "") or "").strip()
        if cfg_mic_raw.startswith("(") or is_virtual_loopback_mic_label(cfg_mic_raw):
            cfg_mic_raw = ""
        self.mic_input_var = tk.StringVar(value=(app_mic_raw or cfg_mic_raw))
        app_trig_raw = (
            app.trigger_out_choice_var.get().strip()
            if app is not None and hasattr(app, "trigger_out_choice_var")
            else ""
        )
        if app_trig_raw.startswith("("):
            app_trig_raw = ""
        self.proactive_trig_dev_var = tk.StringVar(
            value=(app_trig_raw or str(self.cfg.get("proactive_trigger_device", "") or ""))
        )

        saved_lang = str(self.cfg.get("stt_language", "auto") or "auto")
        self.stt_lang_var = tk.StringVar(value=STT_LANG_LABELS.get(saved_lang, STT_LANG_LABELS["auto"]))

        saved_wm = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
        if saved_wm == "turbo":
            saved_wm = "large-v3-turbo"
        self.whisper_model_var = tk.StringVar(
            value=WHISPER_MODEL_LABELS.get(saved_wm, WHISPER_MODEL_LABELS["auto"])
        )

        cur_vad = self._safe_float(self.cfg.get("mic_vad_rms_threshold", 0.010), 0.010, 0.001, 0.25)
        closest_vad_lbl = min(VAD_PRESETS.keys(), key=lambda k: abs(VAD_PRESETS[k] - cur_vad))
        self.vad_preset_var = tk.StringVar(value=closest_vad_lbl)
        saved_guard = normalize_barge_in_guard(self.cfg.get("mic_barge_in_guard", "normal"), default="normal")
        self.mic_barge_in_guard_var = tk.StringVar(
            value=MIC_BARGE_IN_GUARD_LABELS.get(saved_guard, MIC_BARGE_IN_GUARD_LABELS["normal"])
        )

        self.gemini_model_var = tk.StringVar(value=self._provider_api_model_selected[self._active_provider_ui])
        cur_bmodel = self._provider_browser_model_codes[self._active_provider_ui]
        default_bcode = get_provider_default_browser_model(self._active_provider_ui)
        self.gemini_browser_model_var = tk.StringVar(
            value=self._browser_lbl_by_code.get(
                cur_bmodel,
                self._browser_lbl_by_code.get(default_bcode, self._all_browser_models[0][1] if self._all_browser_models else ""),
            )
        )
        self.gemini_thinking_var = tk.StringVar(
            value=GEMINI_THINKING_LEVEL_LABELS.get(cur_tlevel, GEMINI_THINKING_LEVEL_LABELS["low"])
        )
        cur_sub_eng = str(self.cfg.get("subtitle_engine", "auto_inline"))
        self.subtitle_engine_var = tk.StringVar(
            value=resolve_subtitle_engine_label(cur_sub_eng, self._all_sub_choices)
        )
        cur_sub_tlevel = str(self.cfg.get("subtitle_thinking_level", "low"))
        if cur_sub_tlevel not in GEMINI_THINKING_LEVEL_LABELS:
            cur_sub_tlevel = "low"
        self.subtitle_thinking_var = tk.StringVar(
            value=GEMINI_THINKING_LEVEL_LABELS[cur_sub_tlevel]
        )

        self.companion_proactive_var = tk.BooleanVar(value=bool(self.cfg.get("companion_proactive_enable", True)))
        min_idle_val = self._safe_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0)
        max_idle_val = self._safe_float(self.cfg.get("idle_ping_max_sec", 75.0), max(min_idle_val, 75.0), min_idle_val, 7200.0)
        afk_val = self._safe_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 99)
        self.min_idle_var = tk.StringVar(value=str(int(round(min_idle_val))))
        self.max_idle_var = tk.StringVar(value=str(int(round(max_idle_val))))
        self.afk_count_var = tk.StringVar(value=str(afk_val))

        self.proactive_enable_var = tk.BooleanVar(value=bool(self.cfg.get("proactive_enable", True)))
        saved_ptime = self._safe_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 3.0, 300.0)
        closest_ptime = min(PROACTIVE_TIMEOUT_LABELS.keys(), key=lambda k: abs(k - saved_ptime))
        self.proactive_timeout_var = tk.StringVar(value=PROACTIVE_TIMEOUT_LABELS[closest_ptime])
        saved_pvol = self._safe_float(self.cfg.get("proactive_trigger_volume", 1.0), 1.0, 0.1, 2.0)
        closest_pvol = min(PROACTIVE_VOL_LABELS.keys(), key=lambda k: abs(k - saved_pvol))
        self.proactive_vol_var = tk.StringVar(value=PROACTIVE_VOL_LABELS[closest_pvol])

        try:
            self._reply_lang_trace_token = self.reply_language_var.trace_add(
                "write", self._on_reply_language_var_written
            )
        except Exception:
            self._reply_lang_trace_token = None
        try:
            self._ref_kr_trace_token = self.ref_id_kr_var.trace_add("write", self._on_ref_id_kr_written)
        except Exception:
            self._ref_kr_trace_token = None
        try:
            self._ref_jp_trace_token = self.ref_id_jp_var.trace_add("write", self._on_ref_id_jp_written)
        except Exception:
            self._ref_jp_trace_token = None
        try:
            self._ref_active_trace_token = self.ref_id_var.trace_add("write", self._on_ref_id_active_written)
        except Exception:
            self._ref_active_trace_token = None

        if self._sv_available:
            self._init_screen_vision_vars()

        self._build_ui()
        self._bind_app_live_sync()
        self._bind_dialog_shortcuts()
        self.update_idletasks()
        try:
            w, h, _px, _py = fit_window_to_screen(
                self,
                preferred_w=900,
                preferred_h=700,
                min_w=720,
                min_h=480,
                max_screen_ratio=0.88,
                center_on=parent,
            )
            self._dlg_w, self._dlg_h = w, h
        except Exception:
            pass
        if 0 <= self._initial_tab <= (4 if self._sv_available else 3):
            try:
                self.notebook.select(self._initial_tab)
            except Exception:
                pass
        self._refresh_all_tab_scrollers(defer=True)
        self.focus_force()
        if self.first_run and hasattr(self, "ent_fish_key"):
            try:
                self.ent_fish_key.focus_set()
            except Exception:
                pass

    @staticmethod
    def _safe_float(raw: Any, default: float, min_val: float, max_val: float) -> float:
        if raw is None or isinstance(raw, bool):
            return default
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(v):
            return default
        return max(min_val, min(max_val, v))

    @staticmethod
    def _safe_int(raw: Any, default: int, min_val: int, max_val: int) -> int:
        if raw is None or isinstance(raw, bool):
            return default
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(v):
            return default
        return max(min_val, min(max_val, int(round(v))))

    def _start_ui_dispatch_pump(self) -> None:
        """Start the single Tk main-thread pump that drains worker-thread UI callbacks safely."""
        if self._destroyed or self._ui_dispatch_after_id is not None:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            self._ui_dispatch_after_id = self.after(30, self._drain_ui_dispatch_queue)
        except Exception:
            self._ui_dispatch_after_id = None

    def _drain_ui_dispatch_queue(self) -> None:
        old_aid = self._ui_dispatch_after_id
        self._ui_dispatch_after_id = None
        if old_aid is not None:
            try:
                self.after_cancel(old_aid)
            except Exception:
                pass
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                self._destroyed = True
                return
        except Exception:
            self._destroyed = True
            return

        while True:
            if self._destroyed:
                return
            try:
                if not self.winfo_exists():
                    self._destroyed = True
                    return
            except Exception:
                self._destroyed = True
                return
            try:
                cb = self._ui_dispatch_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass

        if not self._destroyed:
            try:
                if self.winfo_exists():
                    self._ui_dispatch_after_id = self.after(30, self._drain_ui_dispatch_queue)
            except Exception:
                self._ui_dispatch_after_id = None

    def _enqueue_ui(self, callback: Callable[[], None]) -> None:
        """Thread-safe worker-to-Tk dispatch: never calls `self.after()` off the Tk main thread."""
        if self._destroyed:
            return
        if threading.current_thread() is threading.main_thread():
            self._schedule_after(0, callback)
            return
        try:
            self._ui_dispatch_queue.put(callback)
        except Exception:
            pass

    def _schedule_after(self, delay_ms: int, callback: Callable[[], None]) -> str | None:
        """Schedule a Tk `after()` callback tracked for guaranteed cancellation on `destroy()`.

        Strictly mutates `self._pending_after_ids` and calls `self.after()` on the Tk main thread only;
        off-thread calls are routed through the thread-safe `_ui_dispatch_queue`.
        """
        if self._destroyed:
            return None
        if threading.current_thread() is not threading.main_thread():
            if delay_ms <= 0:
                self._enqueue_ui(callback)
            else:
                self._enqueue_ui(lambda d=delay_ms, c=callback: self._schedule_after(d, c))
            return None

        token_box: list[str | None] = [None]

        def _wrapped() -> None:
            tok = token_box[0]
            if tok is not None:
                self._pending_after_ids.discard(tok)
            if self._destroyed:
                return
            try:
                if not self.winfo_exists():
                    return
            except Exception:
                return
            callback()

        try:
            aid = self.after(delay_ms, _wrapped)
            if isinstance(aid, str) and aid:
                token_box[0] = aid
                self._pending_after_ids.add(aid)
            return aid if isinstance(aid, str) else None
        except Exception:
            return None

    @staticmethod
    def _voice_ref_badge_style(raw_val: str) -> tuple[str, str, str]:
        """Return `(label_text, bg_hex, fg_hex)` for a Voice Reference ID status pill."""
        raw = str(raw_val or "").strip()
        if not raw:
            return ("⬜ 미등록", "#E2E8F0", "#475569")
        if _clean_ref_id(raw):
            return ("✅ 등록됨", "#DCFCE7", "#166534")
        return ("⚠️ 형식오류", "#FEF3C7", "#B45309")

    def _clear_alt_voice_traces(self) -> None:
        for var, tok in list(self._alt_voice_trace_tokens):
            try:
                var.trace_remove("write", tok)
            except Exception:
                pass
        self._alt_voice_trace_tokens.clear()

    def _refresh_voice_ref_status_ui(self) -> None:
        """Refresh KR/JP registration badges, active reply-language row highlight, and hint text on Tab 2."""
        rlang = self._get_reply_lang()
        for var_name, lbl_name in (
            ("ref_id_kr_var", "lbl_ref_kr_status"),
            ("ref_id_jp_var", "lbl_ref_jp_status"),
        ):
            lbl = getattr(self, lbl_name, None)
            var = getattr(self, var_name, None)
            if lbl is not None and var is not None:
                try:
                    txt, bg, fg = self._voice_ref_badge_style(var.get())
                    lbl.configure(text=txt, bg=bg, fg=fg)
                except Exception:
                    pass

        row_kr = getattr(self, "_row_ref_kr", None)
        lbl_kr = getattr(self, "_lbl_ref_kr_title", None)
        row_jp = getattr(self, "_row_ref_jp", None)
        lbl_jp = getattr(self, "_lbl_ref_jp_title", None)
        if row_kr is not None and row_jp is not None:
            try:
                if rlang == "ko":
                    kr_bg, kr_bd, kr_fg = "#F0FDF4", "#4ADE80", "#0F766E"
                    jp_bg, jp_bd, jp_fg = "#F8FAFC", "#E2E8F0", "#334155"
                else:
                    kr_bg, kr_bd, kr_fg = "#F8FAFC", "#E2E8F0", "#334155"
                    jp_bg, jp_bd, jp_fg = "#FFF5F7", "#FB7390", "#BE123C"
                row_kr.configure(bg=kr_bg, highlightbackground=kr_bd)
                if lbl_kr is not None:
                    lbl_kr.configure(bg=kr_bg, fg=kr_fg)
                row_jp.configure(bg=jp_bg, highlightbackground=jp_bd)
                if lbl_jp is not None:
                    lbl_jp.configure(bg=jp_bg, fg=jp_fg)
            except Exception:
                pass

        lbl_hint = getattr(self, "lbl_voice_ref_hint", None)
        if lbl_hint is not None:
            try:
                active_lang_txt = "🇰🇷 한국어(KR)" if rlang == "ko" else "🇯🇵 일본어(JP)"
                hint_txt = (
                    f"• 위(KR) / 아래(JP) 칸에서 한국어·일본어 보이스 등록 여부를 한눈에 확인하고 각각 수정·저장할 수 있습니다. "
                    f"(현재 답변 언어: {active_lang_txt})"
                )
                lbl_hint.configure(text=hint_txt)
            except Exception:
                pass

        for (slot_id, lang_key), badge in list(self._alt_voice_status_labels.items()):
            src_map = self._alt_voice_kr_vars if lang_key == "kr" else self._alt_voice_jp_vars
            alt_v = src_map.get(slot_id)
            if alt_v is None:
                continue
            try:
                txt, bg, fg = self._voice_ref_badge_style(alt_v.get())
                badge.configure(text=txt, bg=bg, fg=fg)
            except Exception:
                pass

    def _on_ref_id_kr_written(self, *_args: object) -> None:
        self._refresh_voice_ref_status_ui()
        if self._syncing_ref_vars:
            return
        if self._voice_editor_lang == "ko":
            self._syncing_ref_vars = True
            try:
                self.ref_id_var.set(self.ref_id_kr_var.get())
            finally:
                self._syncing_ref_vars = False

    def _on_ref_id_jp_written(self, *_args: object) -> None:
        self._refresh_voice_ref_status_ui()
        if self._syncing_ref_vars:
            return
        if self._voice_editor_lang != "ko":
            self._syncing_ref_vars = True
            try:
                self.ref_id_var.set(self.ref_id_jp_var.get())
            finally:
                self._syncing_ref_vars = False

    def _on_ref_id_active_written(self, *_args: object) -> None:
        if self._syncing_ref_vars:
            return
        self._syncing_ref_vars = True
        try:
            val = self.ref_id_var.get()
            if self._voice_editor_lang == "ko":
                self.ref_id_kr_var.set(val)
            else:
                self.ref_id_jp_var.set(val)
        finally:
            self._syncing_ref_vars = False
        self._refresh_voice_ref_status_ui()

    def _sync_active_voice_mirrors(self, lang: str) -> None:
        """Keep backwards-compatible single active-language mirror vars aligned with the dual KR/JP vars."""
        self._syncing_ref_vars = True
        try:
            self.ref_id_var.set(self.ref_id_kr_var.get() if lang == "ko" else self.ref_id_jp_var.get())
        finally:
            self._syncing_ref_vars = False

        self._syncing_alt_vars = True
        try:
            src_map = self._alt_voice_kr_vars if lang == "ko" else self._alt_voice_jp_vars
            for _ak, slot_id, _lbl in self._alt_voice_specs:
                act_var = self._alt_voice_vars.get(slot_id)
                src_var = src_map.get(slot_id)
                if act_var is not None and src_var is not None:
                    act_var.set(src_var.get())
        finally:
            self._syncing_alt_vars = False

    def _stash_voice_vars_for_lang(self, lang: str) -> None:
        """Persist current Tab 2 voice vars into `self.cfg` under `lang`'s bucket (ja/ko) without losing edits."""
        bucket = "saved_voices_kr" if lang == "ko" else "saved_voices"
        cid = self._current_character_id()
        if not isinstance(self.cfg.get(bucket), dict):
            self.cfg[bucket] = {}
        src_ref_var = self.ref_id_kr_var if lang == "ko" else self.ref_id_jp_var
        raw_ref = src_ref_var.get().strip()
        clean_ref = _clean_ref_id(raw_ref)
        if clean_ref:
            self.cfg[bucket][cid] = clean_ref
            self._deleted_voice_slots.discard((bucket, cid))
        elif not raw_ref and cid:
            self.cfg[bucket].pop(cid, None)
            self._deleted_voice_slots.add((bucket, cid))
        alt_src = self._alt_voice_kr_vars if lang == "ko" else self._alt_voice_jp_vars
        for _ak, slot_id, _lbl in self._alt_voice_specs:
            alt_var = alt_src.get(slot_id)
            if alt_var is None:
                continue
            raw_alt = alt_var.get().strip()
            clean_alt = _clean_ref_id(raw_alt)
            if clean_alt:
                self.cfg[bucket][slot_id] = clean_alt
                self._deleted_voice_slots.discard((bucket, slot_id))
            elif not raw_alt:
                self.cfg[bucket].pop(slot_id, None)
                self._deleted_voice_slots.add((bucket, slot_id))

    def _load_voice_vars_for_lang(self, lang: str) -> None:
        """Load BOTH KR and JP Tab 2 voice vars from `self.cfg` and align active-language mirrors to `lang`."""
        raw_kr = self.cfg.get("saved_voices_kr")
        raw_jp = self.cfg.get("saved_voices")
        saved_kr = raw_kr if isinstance(raw_kr, dict) else {}
        saved_jp = raw_jp if isinstance(raw_jp, dict) else {}
        cid = self._current_character_id()
        loaded_kr = str(saved_kr.get(cid) or "")
        loaded_jp = str(saved_jp.get(cid) or "")
        self._syncing_ref_vars = True
        try:
            self.ref_id_kr_var.set(loaded_kr)
            self.ref_id_jp_var.set(loaded_jp)
            self.ref_id_var.set(loaded_kr if lang == "ko" else loaded_jp)
        finally:
            self._syncing_ref_vars = False

        self._syncing_alt_vars = True
        try:
            for _ak, slot_id, _lbl in self._alt_voice_specs:
                v_kr = str(saved_kr.get(slot_id) or "")
                v_jp = str(saved_jp.get(slot_id) or "")
                if slot_id in self._alt_voice_kr_vars:
                    self._alt_voice_kr_vars[slot_id].set(v_kr)
                if slot_id in self._alt_voice_jp_vars:
                    self._alt_voice_jp_vars[slot_id].set(v_jp)
                if slot_id in self._alt_voice_vars:
                    self._alt_voice_vars[slot_id].set(v_kr if lang == "ko" else v_jp)
        finally:
            self._syncing_alt_vars = False
        self._refresh_voice_ref_status_ui()

    def _on_reply_language_var_written(self, *_args: object) -> None:
        """Keep Tab 2 active-language highlight & legacy mirror vars synchronized with reply language (ja vs ko)."""
        if self._syncing_voice_lang:
            return
        new_lang = "ko" if self.reply_language_var.get() == "ko" else "ja"
        old_lang = self._voice_editor_lang
        self._syncing_voice_lang = True
        try:
            if new_lang == "ko" and self.jp_beginner_coach_var.get():
                self.jp_beginner_coach_var.set(False)
            if old_lang != new_lang:
                self._voice_editor_lang = new_lang
                self._sync_active_voice_mirrors(new_lang)
            self._refresh_voice_ref_status_ui()
        finally:
            self._syncing_voice_lang = False

    def _refresh_provider_model_catalogs(self, provider: str) -> None:
        p = normalize_ai_provider(provider)
        acct_web = list(self._provider_account_web_models.get(p) or [])
        self._account_web_models = acct_web
        base_web = acct_web if acct_web else get_provider_browser_models(p)
        base_web_codes = {c for c, _ in base_web}
        extra_web = self._extra_web_models if p == "gemini" else []
        self._all_browser_models = base_web + [(c, l) for c, l in extra_web if c not in base_web_codes]
        self._browser_lbl_by_code = dict(self._all_browser_models)
        self._extra_api_models = list(self._provider_extra_api_models.get(p) or [])
        self._all_sub_choices = get_subtitle_engine_choices(
            self._extra_api_models,
            extra_web,
            web_models=acct_web or None,
            provider=p,
        )

    def _build_api_model_dropdown_values(self, provider: str) -> list[str]:
        """Build clean, deduplicated API model dropdown IDs (prioritizing fetched/free-compatible models)."""
        p = normalize_ai_provider(provider)
        presets = [code for code, _ in get_provider_api_models(p)]
        extras = list(self._provider_extra_api_models.get(p) or [])
        if not extras:
            return presets
        extra_set = set(extras)
        ordered = [m for m in presets if m in extra_set]
        ordered.extend(m for m in extras if m not in ordered)
        ordered.extend(m for m in presets if m not in ordered)
        return ordered

    def _current_character_id(self) -> str:
        if self.app is not None and getattr(self.app, "current_char_id", None):
            return str(self.app.current_char_id)
        return str(self.cfg.get("selected_character_id") or "Aru")

    def _current_character_title(self) -> str:
        if self.app is not None and hasattr(self.app, "characters"):
            cid = self._current_character_id()
            ch = (self.app.characters or {}).get(cid) or {}
            if ch:
                base = f"{ch.get('name_kr', cid)} ({ch.get('name_jp', cid)}) · {ch.get('school', '')}"
                eid = getattr(self.app, "current_momotalk_entry_id", "")
                emap = getattr(self.app, "momotalk_entry_map", {}) or {}
                ent = emap.get(eid)
                if ent and ent.get("is_costume_variant"):
                    return f"{ent.get('name_kr', eid)} · {base}"
                return base
        return self._current_character_id()

    def _bind_app_live_sync(self) -> None:
        if self.app is None or not hasattr(self.app, "ref_id_var"):
            return

        def _on_app_ref_change(*_args: object) -> None:
            try:
                if not self.winfo_exists():
                    return
                new_val = self.app.ref_id_var.get().strip()
                if not new_val:
                    return
                app_rlang = self._voice_editor_lang
                if hasattr(self.app, "_get_reply_language"):
                    app_rlang = "ko" if self.app._get_reply_language() == "ko" else "ja"
                elif hasattr(self.app, "reply_language_var"):
                    app_rlang = "ko" if self.app.reply_language_var.get() == "ko" else "ja"
                target_var = self.ref_id_kr_var if app_rlang == "ko" else self.ref_id_jp_var
                other_var = self.ref_id_jp_var if app_rlang == "ko" else self.ref_id_kr_var
                clean_new = _clean_ref_id(new_val)
                clean_other = _clean_ref_id(other_var.get())
                # Guard against stale cross-language mirror writes (e.g. JP ID leaking into KR slot during toggle)
                if clean_new and clean_other and clean_new == clean_other:
                    return
                if new_val != target_var.get().strip():
                    target_var.set(new_val)
            except Exception:
                pass

        try:
            self._ref_trace_token = self.app.ref_id_var.trace_add("write", _on_app_ref_change)
        except Exception:
            self._ref_trace_token = None

    def destroy(self) -> None:
        self._destroyed = True
        if getattr(self, "_ui_dispatch_after_id", None) is not None:
            try:
                self.after_cancel(self._ui_dispatch_after_id)  # type: ignore[arg-type]
            except Exception:
                pass
            self._ui_dispatch_after_id = None
        dq = getattr(self, "_ui_dispatch_queue", None)
        if dq is not None:
            while True:
                try:
                    dq.get_nowait()
                except queue.Empty:
                    break
        if getattr(self, "_search_debounce_id", None) is not None:
            try:
                self.after_cancel(self._search_debounce_id)  # type: ignore[arg-type]
            except Exception:
                pass
            self._search_debounce_id = None
        if getattr(self, "_search_trace_token", None):
            try:
                self.search_var.trace_remove("write", self._search_trace_token)  # type: ignore[arg-type]
            except Exception:
                pass
            self._search_trace_token = None
        for aid in list(self._pending_after_ids):
            try:
                self.after_cancel(aid)
            except Exception:
                pass
        self._pending_after_ids.clear()
        attempt_ev = getattr(self, "_fish_mcp_attempt_cancel_event", None)
        if attempt_ev is not None:
            try:
                attempt_ev.set()
            except Exception:
                pass
            self._fish_mcp_attempt_cancel_event = None
        if getattr(self, "_fish_mcp_login_in_progress", False):
            self._fish_mcp_login_in_progress = False
            self._fish_mcp_busy = False
            self._fish_mcp_login_seq += 1
            if self.app is not None and hasattr(self.app, "fish_mcp_cancel_login"):
                try:
                    self.app.fish_mcp_cancel_login()
                except Exception:
                    pass
        if self._reply_lang_trace_token:
            try:
                self.reply_language_var.trace_remove("write", self._reply_lang_trace_token)
            except Exception:
                pass
            self._reply_lang_trace_token = None
        for var_attr, tok_attr in (
            ("ref_id_kr_var", "_ref_kr_trace_token"),
            ("ref_id_jp_var", "_ref_jp_trace_token"),
            ("ref_id_var", "_ref_active_trace_token"),
        ):
            tok = getattr(self, tok_attr, None)
            var = getattr(self, var_attr, None)
            if tok and var is not None:
                try:
                    var.trace_remove("write", tok)
                except Exception:
                    pass
                setattr(self, tok_attr, None)
        self._clear_alt_voice_traces()
        if self.app is not None and self._ref_trace_token and hasattr(self.app, "ref_id_var"):
            try:
                self.app.ref_id_var.trace_remove("write", self._ref_trace_token)
            except Exception:
                pass
            self._ref_trace_token = None
        self._show_fish_key = False
        self._show_gem_key = False
        self._show_claude_key = False
        self._show_openai_key = False
        self._colab_key_shown = False
        detach_tk_var_traces(self)
        super().destroy()
        detach_tk_var_traces(self, collect_on_main_thread=True)

    def _bind_dialog_shortcuts(self) -> None:
        """Bind convenient, non-conflicting keyboard shortcuts (Ctrl+S, Ctrl+F, Esc)."""
        for seq in ("<Control-s>", "<Control-S>"):
            self.bind(seq, self._on_shortcut_save, add="+")
        for seq in ("<Control-f>", "<Control-F>"):
            self.bind(seq, self._on_shortcut_search, add="+")
        self.bind("<Escape>", self._on_shortcut_escape, add="+")

    def _on_shortcut_save(self, _event: Any = None) -> str:
        self._save_and_close()
        return "break"

    def _on_shortcut_search(self, _event: Any = None) -> str:
        ent = getattr(self, "ent_settings_search", None)
        if ent is not None:
            try:
                ent.focus_set()
                ent.select_range(0, tk.END)
            except Exception:
                pass
        return "break"

    def _on_shortcut_escape(self, _event: Any = None) -> str | None:
        try:
            focused = self.focus_get()
        except Exception:
            focused = None
        # Do not hijack Esc while a Combobox dropdown popdown is open
        if focused is not None:
            try:
                if ".popdown" in str(focused).lower():
                    return None
                if str(focused.winfo_class()) == "TCombobox":
                    pop = focused.tk.call("ttk::combobox::PopdownWindow", str(focused))
                    if pop and int(focused.tk.call("winfo", "ismapped", pop)):
                        return None
            except Exception:
                pass
        ent = getattr(self, "ent_settings_search", None)
        if ent is not None and focused is ent and self.search_var.get().strip():
            self._clear_settings_search()
            return "break"
        self.destroy()
        return "break"

    def _wrap(self, widget: tk.Misc, *, pad: int = 32, min_wrap: int = 220, container: tk.Misc | None = None) -> None:
        """Attach responsive Korean text wrapping to `widget` and track its refresher."""
        refresher = bind_responsive_wrap(widget, pad=pad, min_wrap=min_wrap, container=container)
        self._wrap_refreshers.append(refresher)

    def _refresh_tab_scroll(self, tab_idx: int | None = None, *, defer: bool = False) -> None:
        """Refresh scrollregion on the specified (or currently active) tab's ScrollableFrame."""
        if not self._tab_scrollers:
            return
        idx = tab_idx
        if idx is None:
            try:
                sel = self.notebook.select()
                sf = self._tab_scroller_by_widget.get(str(sel))
                if sf is not None:
                    sf.refresh_scrollregion(defer=defer)
                return
            except Exception:
                return
        if 0 <= idx < len(self._tab_scrollers):
            self._tab_scrollers[idx].refresh_scrollregion(defer=defer)

    def _refresh_all_tab_scrollers(self, *, defer: bool = False) -> None:
        for sf in self._tab_scrollers:
            try:
                sf.refresh_scrollregion(defer=defer)
            except Exception:
                pass

    def _on_notebook_tab_changed(self, _event: Any = None) -> None:
        try:
            sel = str(self.notebook.select())
        except Exception:
            return
        sf = self._tab_scroller_by_widget.get(sel)
        if sf is None:
            return
        sf.refresh_scrollregion(defer=False)
        sf.refresh_scrollregion(defer=True)
        if not self._suppress_tab_scroll_top:
            sf.scroll_to_top()

    def _collect_card_search_text(self, card: tk.Misc, title: str, keywords: str) -> str:
        parts = [title, keywords]
        stack: list[Any] = [card]
        while stack:
            cur = stack.pop()
            try:
                for ch in cur.winfo_children():
                    try:
                        t = str(ch.cget("text") or "").strip()
                        if t:
                            parts.append(t)
                    except Exception:
                        pass
                    stack.append(ch)
            except Exception:
                pass
        return " ".join(parts).casefold()

    def _on_search_query_changed(self, *_args: object) -> None:
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        if self._search_debounce_id is not None:
            try:
                self.after_cancel(self._search_debounce_id)
            except Exception:
                pass
            self._search_debounce_id = None
        try:
            self._search_debounce_id = self.after(90, self._run_settings_search)
        except Exception:
            self._search_debounce_id = None

    def _clear_search_highlights(self) -> None:
        for sec in self._searchable_sections:
            card = sec.get("card")
            if card is not None:
                try:
                    card.configure(highlightbackground="#E2E8F0", highlightthickness=1)
                except Exception:
                    pass

    def _clear_settings_search(self) -> None:
        self.search_var.set("")
        self._search_matches = []
        self._search_match_idx = -1
        self._clear_search_highlights()
        lbl = getattr(self, "lbl_search_status", None)
        if lbl is not None:
            try:
                lbl.configure(text="Ctrl+F 검색 · Ctrl+S 저장 · Esc 닫기", bg="#F8FAFC", fg="#64748B")
            except Exception:
                pass

    def _run_settings_search(self, *, jump: bool = True) -> None:
        old_deb = self._search_debounce_id
        self._search_debounce_id = None
        if old_deb is not None:
            try:
                self.after_cancel(old_deb)
            except Exception:
                pass
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        q = self.search_var.get().strip().casefold()
        self._clear_search_highlights()
        lbl = getattr(self, "lbl_search_status", None)
        if not q:
            self._search_matches = []
            self._search_match_idx = -1
            if lbl is not None:
                lbl.configure(text="Ctrl+F 검색 · Ctrl+S 저장 · Esc 닫기", bg="#F8FAFC", fg="#64748B")
            return

        tokens = [tok for tok in q.split() if tok]
        matches: list[dict[str, Any]] = []
        for sec in self._searchable_sections:
            hay = sec.get("haystack")
            if not hay:
                hay = self._collect_card_search_text(sec["card"], sec["title"], sec["keywords"])
                sec["haystack"] = hay
            if all(tok in hay for tok in tokens):
                matches.append(sec)

        self._search_matches = matches
        if not matches:
            self._search_match_idx = -1
            if lbl is not None:
                lbl.configure(text="일치하는 설정 항목이 없습니다", bg="#FEF2F2", fg="#B91C1C")
            return

        for m in matches:
            try:
                m["card"].configure(highlightbackground="#F9A8B8", highlightthickness=2)
            except Exception:
                pass
        self._search_match_idx = 0
        if jump:
            self._focus_search_match(0)

    def _focus_search_match(self, idx: int) -> None:
        if not self._search_matches:
            return
        idx = idx % len(self._search_matches)
        self._search_match_idx = idx
        sec = self._search_matches[idx]
        for i, m in enumerate(self._search_matches):
            try:
                m["card"].configure(
                    highlightbackground="#FB7390" if i == idx else "#F9A8B8",
                    highlightthickness=2,
                )
            except Exception:
                pass
        tab_idx = int(sec["tab_idx"])
        self._suppress_tab_scroll_top = True
        try:
            self.notebook.select(tab_idx)
        except Exception:
            pass
        finally:
            self._suppress_tab_scroll_top = False

        if 0 <= tab_idx < len(self._tab_scrollers):
            sf = self._tab_scrollers[tab_idx]
            sf.refresh_scrollregion(defer=False)
            sf.scroll_to_widget(sec["card"], pad=12)

        lbl = getattr(self, "lbl_search_status", None)
        if lbl is not None:
            short_title = sec["title"]
            if len(short_title) > 26:
                short_title = short_title[:25] + "…"
            lbl.configure(
                text=f"✓ {idx + 1}/{len(self._search_matches)} · {short_title}",
                bg="#FFF1F4",
                fg="#BE123C",
            )

    def _next_search_match(self, _event: Any = None) -> str:
        if not self._search_matches:
            self._run_settings_search(jump=True)
        else:
            self._focus_search_match(self._search_match_idx + 1)
        return "break"


    def _reload_from_cfg(self, new_cfg: dict[str, Any]) -> None:
        """Refresh all SettingsDialog internal state, Tk variables, and widgets in-place from `new_cfg`."""
        sanitized, _ = sanitize_user_config(new_cfg if isinstance(new_cfg, dict) else {})
        self.cfg = deepcopy(sanitized)
        self._deleted_voice_slots.clear()

        def _parse_web_pairs(raw_list: Any) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            for item in raw_list or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    c, l = str(item[0]).strip(), str(item[1]).strip()
                    if c and l:
                        out.append((c, l))
            if len(out) == 1 and out[0][0].lower() == "default":
                return []
            return out

        def _clean_extra_api_list(raw_list: Any, provider: str) -> list[str]:
            out: list[str] = []
            seen: set[str] = set()
            for item in raw_list or []:
                cid = extract_safe_api_model_id(item, provider=provider)
                if cid and cid not in seen:
                    seen.add(cid)
                    out.append(cid)
            return out

        new_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
        self._active_provider_ui = new_provider
        self._extra_web_models = []
        self._provider_extra_api_models = {
            "gemini": _clean_extra_api_list(self.cfg.get("api_models", []), "gemini"),
            "claude": _clean_extra_api_list(self.cfg.get("claude_api_models", []), "claude"),
            "chatgpt": _clean_extra_api_list(self.cfg.get("openai_api_models", []), "chatgpt"),
        }
        self._provider_account_web_models = {
            "gemini": _parse_web_pairs(self.cfg.get("web_models")),
            "claude": _parse_web_pairs(self.cfg.get("claude_web_models")),
            "chatgpt": _parse_web_pairs(self.cfg.get("chatgpt_web_models")),
        }
        cur_gem_bmodel, cur_tlevel = split_legacy_browser_model(
            str(self.cfg.get("gemini_browser_model", "hydrogen")),
            str(self.cfg.get("gemini_thinking_level", "low")),
        )
        self._provider_browser_model_codes = {
            "gemini": cur_gem_bmodel,
            "claude": str(self.cfg.get("claude_browser_model", "default") or "default").strip(),
            "chatgpt": str(self.cfg.get("chatgpt_browser_model", "default") or "default").strip(),
        }
        self._provider_api_model_selected = {
            "gemini": coerce_safe_api_model_id(
                self.cfg.get("gemini_api_model"), provider="gemini", default="gemini-3.5-flash-lite"
            ),
            "claude": coerce_safe_api_model_id(
                self.cfg.get("claude_api_model"), provider="claude", default="claude-sonnet-5-5"
            ),
            "chatgpt": coerce_safe_api_model_id(
                self.cfg.get("openai_api_model"), provider="chatgpt", default="gpt-5.4-mini"
            ),
        }
        self._refresh_provider_model_catalogs(new_provider)

        # Tab 0: Prompt interpretation & custom persona
        pvar = str(self.cfg.get("persona_prompt_variant", "official") or "official")
        self.persona_variant_var.set(PERSONA_VARIANT_LABELS.get(pvar, PERSONA_VARIANT_LABELS["official"]))
        self.proactive_prompt_var.set(bool(self.cfg.get("proactive_prompt_append", True)))
        rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
        self._syncing_voice_lang = True
        try:
            self._voice_editor_lang = rlang
            self.reply_language_var.set(rlang)
            self.jp_beginner_coach_var.set(False if rlang == "ko" else bool(self.cfg.get("jp_beginner_lover_mode", False)))
        finally:
            self._syncing_voice_lang = False
        self.use_custom_persona_var.set(bool(self.cfg.get("use_custom_persona", False)))
        if hasattr(self, "txt_persona") and self.txt_persona is not None:
            self.txt_persona.delete("1.0", tk.END)
            self.txt_persona.insert("1.0", str(self.cfg.get("custom_persona_prompt", "")))

        # Tab 1: Credentials, Fish MCP, Colab S2-Pro, AI engine
        self._show_fish_key = False
        self._show_gem_key = False
        self._show_claude_key = False
        self._show_openai_key = False
        self._colab_key_shown = False
        if hasattr(self, "ent_fish_key"):
            self.ent_fish_key.config(show="*")
        if hasattr(self, "ent_gem_key"):
            self.ent_gem_key.config(show="*")
        if hasattr(self, "ent_claude_key"):
            self.ent_claude_key.config(show="*")
        if hasattr(self, "ent_openai_key"):
            self.ent_openai_key.config(show="*")
        if hasattr(self, "ent_colab_s2pro_key"):
            self.ent_colab_s2pro_key.configure(show="•")

        self.fish_key_var.set(str(self.cfg.get("fish_api_key", "") or ""))
        self.fish_mcp_fallback_var.set(bool(self.cfg.get("fish_mcp_fallback_enabled", True)))
        self.fish_mcp_primary_var.set(bool(self.cfg.get("fish_mcp_primary_mode", False)))
        self.fish_credit_saver_var.set(bool(self.cfg.get("fish_credit_saver_mode", True)))
        self.fish_tts_cache_var.set(bool(self.cfg.get("fish_tts_cache_enabled", True)))
        self.colab_s2pro_enabled_var.set(bool(self.cfg.get("colab_s2pro_enabled", False)))
        colab_url = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
        self.colab_s2pro_url_var.set(colab_url)
        self.colab_s2pro_key_var.set(str(self.cfg.get("colab_s2pro_api_key", "") or ""))
        self.colab_s2pro_drive_folder_var.set(str(self.cfg.get("colab_s2pro_drive_folder_id", "") or ""))
        self.colab_s2pro_notebook_id_var.set(str(self.cfg.get("colab_s2pro_notebook_id", "") or ""))
        self.colab_s2pro_endpoint_file_var.set(str(self.cfg.get("colab_s2pro_endpoint_file", "") or ""))
        self.colab_s2pro_status_var.set(
            "☁️ 연결 대기 중 (Colab 서버 실행 후 '연결 정보 붙여넣기' 또는 'Drive 자동 가져오기' 클릭)"
            if not colab_url
            else f"☁️ 설정됨 ({colab_url[:42]})"
        )
        self.steam_game_dir_var.set(str(self.cfg.get("steam_game_dir", "") or ""))
        self._refresh_steam_dir_status_label()

        self.ai_provider_var.set(new_provider)
        new_backend = str(self.cfg.get("gemini_backend", "browser") or "browser").strip().lower()
        if new_backend not in ("browser", "api"):
            new_backend = "browser"
        self.gemini_backend_var.set(new_backend)
        self._last_backend_ui = new_backend
        self.gemini_key_var.set(str(self.cfg.get("gemini_api_key", "") or ""))
        self.claude_key_var.set(str(self.cfg.get("claude_api_key", "") or ""))
        self.openai_key_var.set(str(self.cfg.get("openai_api_key", "") or ""))
        self._apply_provider_step1_ui(new_provider)
        self._refresh_fish_mcp_ui_state()
        self._refresh_tts_cache_button_label()

        # Tab 2: Voice IDs & Directing (sync active character title & dual-voice slots first!)
        if hasattr(self, "lbl_tab0_char_title") and self.lbl_tab0_char_title is not None:
            try:
                self.lbl_tab0_char_title.configure(text=f"  {self._current_character_title()}")
            except Exception:
                pass
        if hasattr(self, "_card_voice_step2") and self._card_voice_step2 is not None:
            try:
                self._card_voice_step2.configure(
                    text=f" 2-A. 캐릭터별 Voice Reference ID 설정 — [{self._current_character_title()}] "
                )
            except Exception:
                pass
        self._rebuild_alt_voice_controls()
        auto_vis = str(self.cfg.get("auto_voice_visibility", "private") or "private").strip().lower()
        self.auto_voice_vis_var.set(AUTO_VOICE_VISIBILITY_LABELS.get(auto_vis, AUTO_VOICE_VISIBILITY_LABELS["private"]))
        auto_prof = str(self.cfg.get("auto_voice_quality_profile", "plus200") or "plus200").strip().lower()
        self.auto_voice_prof_var.set(AUTO_VOICE_PROFILE_LABELS.get(auto_prof, AUTO_VOICE_PROFILE_LABELS["plus200"]))
        self._load_voice_vars_for_lang(rlang)
        hdr = str(self.cfg.get("fish_model_header", "s3-pro-free") or "s3-pro-free")
        if is_public_release_mode() or hdr not in FISH_MODEL_HEADERS:
            hdr = "s3-pro-free"
        self.fish_model_hdr_var.set(hdr)
        smode = str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive")
        self.speed_mode_var.set(SPEED_MODE_LABELS.get(smode, SPEED_MODE_LABELS["expressive"]))
        self.auto_emotion_var.set(bool(self.cfg.get("auto_emotion_directing", True)))
        sboost = self._safe_float(self.cfg.get("expression_boost_offset", 0.0), 0.0, -0.25, 0.25)
        self.boost_preset_var.set(BOOST_PRESET_LABELS[min(BOOST_PRESET_LABELS.keys(), key=lambda k: abs(k - sboost))])
        vol = self._safe_float(self.cfg.get("output_volume", 1.0), 1.0, 0.10, 2.00)
        self.vol_var.set(vol)
        if hasattr(self, "lbl_vol_pct") and self.lbl_vol_pct is not None:
            self.lbl_vol_pct.configure(text=f"{int(round(vol * 100))}%")

        # Tab 3: Audio devices, Models, Subtitles, Proactive timers (Mode 1 PC Mic only)
        self.call_bridge_mode_var.set("mode1")
        self.primary_out_var.set(str(self.cfg.get("primary_output_device", "") or ""))
        reloaded_mic = str(self.cfg.get("mic_input_device", "") or "").strip()
        if reloaded_mic.startswith("(") or is_virtual_loopback_mic_label(reloaded_mic):
            reloaded_mic = ""
        self.mic_input_var.set(reloaded_mic)
        self.proactive_trig_dev_var.set(str(self.cfg.get("proactive_trigger_device", "") or ""))

        slang = str(self.cfg.get("stt_language", "auto") or "auto")
        self.stt_lang_var.set(STT_LANG_LABELS.get(slang, STT_LANG_LABELS["auto"]))
        wm_code = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
        if wm_code == "turbo":
            wm_code = "large-v3-turbo"
        self.whisper_model_var.set(WHISPER_MODEL_LABELS.get(wm_code, WHISPER_MODEL_LABELS["auto"]))
        cur_vad = self._safe_float(self.cfg.get("mic_vad_rms_threshold", 0.010), 0.010, 0.001, 0.25)
        self.vad_preset_var.set(min(VAD_PRESETS.keys(), key=lambda k: abs(VAD_PRESETS[k] - cur_vad)))
        guard_code = normalize_barge_in_guard(self.cfg.get("mic_barge_in_guard", "normal"), default="normal")
        self.mic_barge_in_guard_var.set(
            MIC_BARGE_IN_GUARD_LABELS.get(guard_code, MIC_BARGE_IN_GUARD_LABELS["normal"])
        )

        if hasattr(self, "lbl_step3_provider"):
            self.lbl_step3_provider.configure(
                text=f"현재 선택된 AI 엔진: {AI_PROVIDER_LABELS[new_provider]}  (1단계 탭 또는 메인 상단에서 즉시 변경 가능)"
            )
        cur_bmodel = self._provider_browser_model_codes[new_provider]
        def_b = get_provider_default_browser_model(new_provider)
        if hasattr(self, "cmb_browser_model"):
            self.cmb_browser_model.configure(values=[lbl for _, lbl in self._all_browser_models])
        self.gemini_browser_model_var.set(
            self._browser_lbl_by_code.get(
                cur_bmodel,
                self._browser_lbl_by_code.get(def_b, self._all_browser_models[0][1] if self._all_browser_models else ""),
            )
        )
        self.gemini_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS.get(cur_tlevel, GEMINI_THINKING_LEVEL_LABELS["low"]))
        if hasattr(self, "cmb_api_model"):
            self.cmb_api_model.configure(values=self._build_api_model_dropdown_values(new_provider))
        self.gemini_model_var.set(self._provider_api_model_selected[new_provider])

        cur_sub_eng = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        if hasattr(self, "cmb_sub_engine"):
            self.cmb_sub_engine.configure(values=[lbl for _, lbl in self._all_sub_choices])
        self.subtitle_engine_var.set(resolve_subtitle_engine_label(cur_sub_eng, self._all_sub_choices))
        cur_sub_tlevel = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
        if cur_sub_tlevel not in GEMINI_THINKING_LEVEL_LABELS:
            cur_sub_tlevel = "low"
        self.subtitle_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS[cur_sub_tlevel])
        self._sync_sub_thinking_state()

        self.companion_proactive_var.set(bool(self.cfg.get("companion_proactive_enable", True)))
        lo = self._safe_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0)
        hi = self._safe_float(self.cfg.get("idle_ping_max_sec", 75.0), max(lo, 75.0), lo, 7200.0)
        afk_n = self._safe_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 99)
        self.min_idle_var.set(str(int(round(lo))))
        self.max_idle_var.set(str(int(round(hi))))
        self.afk_count_var.set(str(afk_n))

        self.proactive_enable_var.set(bool(self.cfg.get("proactive_enable", True)))
        ptime = self._safe_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 3.0, 300.0)
        self.proactive_timeout_var.set(PROACTIVE_TIMEOUT_LABELS[min(PROACTIVE_TIMEOUT_LABELS.keys(), key=lambda k: abs(k - ptime))])
        pvol = self._safe_float(self.cfg.get("proactive_trigger_volume", 1.0), 1.0, 0.1, 2.0)
        self.proactive_vol_var.set(PROACTIVE_VOL_LABELS[min(PROACTIVE_VOL_LABELS.keys(), key=lambda k: abs(k - pvol))])
        self._refresh_all_tab_scrollers(defer=True)

    def _reset_browser_profile_clicked(self) -> None:
        """Confirm and clear ONLY `%LOCALAPPDATA%\\VoiceCompanionData\\BrowserProfile`."""
        confirm_msg = (
            "AI 전용 브라우저의 로그인 쿠키·캐시(BrowserProfile)만 깨끗하게 초기화합니다.\n"
            "Cloudflare 무한 확인, 로그인 만료/계정 꼬임, 브라우저 프로필 잠금 오류 해결에 유용합니다.\n\n"
            "【유지되는 항목】\n"
            "• ✅ Fish Audio API 키 및 모든 앱 설정 (config.json)\n"
            "• ✅ 대화 기억 노트 및 선생님 프로필 (memory)\n\n"
            "【초기화되는 항목】\n"
            "• 🌐 AI 전용 브라우저 로그인 세션·쿠키·캐시 (Gemini · Claude · ChatGPT)\n\n"
            "초기화 후 다음 통화를 시작할 때 새 브라우저 창에서 다시 로그인하면 됩니다.\n"
            "정말 브라우저 프로필을 초기화하시겠습니까?"
        )
        if not messagebox.askyesno("🌐 브라우저 프로필 초기화", confirm_msg, parent=self):
            return
        if not self.winfo_exists():
            return

        try:
            if self.on_reset_browser_profile is not None:
                ok, msg = self.on_reset_browser_profile()
            else:
                ok, msg = reset_browser_profile()
        except Exception as exc:
            ok, msg = False, str(exc)

        safe_msg = redact_secrets(str(msg or ""), self._current_secrets())
        if ok:
            messagebox.showinfo("🌐 브라우저 초기화 완료", safe_msg, parent=self)
        else:
            messagebox.showwarning("🌐 브라우저 초기화 실패", safe_msg, parent=self)

    def _reset_to_defaults_clicked(self) -> None:
        """Confirm and restore all settings to safe defaults while preserving Fish Audio API key & AI browser logins."""
        other_keys_line = (
            "• 🔁 기타 API 키 (Gemini/Claude/OpenAI API 키, Fish MCP OAuth)\n"
            if (is_public_release_mode() or colab_s2pro_backend is None)
            else "• 🔁 기타 API 키 (Gemini/Claude/OpenAI API 키, Fish MCP OAuth, Colab S2-Pro 토큰)\n"
        )
        confirm_msg = (
            "사용자 설정 오류나 버그가 발생한 경우 모든 앱 설정을 초기 기본값으로 복원합니다.\n\n"
            "【유지되는 항목】\n"
            "• ✅ Fish Audio API 키\n"
            "• ✅ AI 전용 브라우저 로그인 세션 (Gemini·Claude·ChatGPT)\n"
            "• ✅ 대화 기억 노트 및 선생님 프로필 (memory)\n\n"
            "【기본값으로 초기화되는 항목】\n"
            "• 🔁 AI 엔진(제미니 웹 기본)·모델·추론·자막·프롬프트·보이스 링크·오디오 장치·음량·선톡 타이머\n"
            f"{other_keys_line}"
            "• 🔁 사용자 selectors.json 편집본\n\n"
            "💾 복원 전 현재 설정은 로컬 backups 폴더에 자동 백업됩니다.\n"
            "정말 기본값으로 복원하시겠습니까?"
        )
        if not messagebox.askyesno("🔄 설정 기본값 복원", confirm_msg, parent=self):
            return
        if not self.winfo_exists():
            return

        if getattr(self, "_fish_mcp_login_in_progress", False):
            self._fish_mcp_cancel_login()

        live_snapshot = deepcopy(self.cfg)
        typed_fish_key = _sanitize_single_line_secret(self.fish_key_var.get())
        if typed_fish_key:
            live_snapshot["fish_api_key"] = typed_fish_key

        try:
            result = reset_settings_to_defaults(
                current_cfg=live_snapshot,
                reason="manual_reset",
                preserve_fish_api_key=True,
                reset_rvc_config=True,
                reset_user_selectors=True,
            )
        except Exception as exc:
            messagebox.showerror(
                "기본값 복원 실패",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )
            return

        if self.on_reset_defaults is not None:
            self.on_reset_defaults(result)
        else:
            self.on_saved(deepcopy(result.config))
        if not self.winfo_exists():
            return
        self._reload_from_cfg(result.config)

        # Re-sync refreshed default audio devices if live app repopulated them
        if self.app is not None:
            try:
                if hasattr(self.app, "out_choice_var"):
                    v_out = self.app.out_choice_var.get().strip()
                    if v_out and not v_out.startswith("("):
                        self.primary_out_var.set(v_out)
                if hasattr(self.app, "mic_choice_var"):
                    v_mic = self.app.mic_choice_var.get().strip()
                    if v_mic and not v_mic.startswith("(") and not is_virtual_loopback_mic_label(v_mic):
                        self.mic_input_var.set(v_mic)
                if hasattr(self.app, "trigger_out_choice_var"):
                    v_trig = self.app.trigger_out_choice_var.get().strip()
                    if v_trig and not v_trig.startswith("("):
                        self.proactive_trig_dev_var.set(v_trig)
            except Exception:
                pass
        self._refresh_fish_mcp_ui_state()
        self._refresh_tts_cache_button_label()

        fish_status = "유지됨" if result.fish_api_key_preserved else "저장된 키 없음"
        browser_status = (
            "유지됨 (BrowserProfile 보존)"
            if result.browser_profile_exists
            else "유지됨 (기본 웹 로그인 모드)"
        )
        lines = [
            "설정을 기본값으로 안전하게 복원했습니다.",
            "",
            f"• Fish Audio API 키: {fish_status}",
            f"• AI 전용 브라우저 로그인 세션 (Gemini·Claude·ChatGPT): {browser_status}",
        ]
        if result.backup_dir is not None:
            lines.append(f"• 이전 설정 백업: {result.backup_dir.name}")
        if result.warnings:
            lines.append("")
            lines.append("⚠️ 참고 사항:")
            for w in result.warnings:
                lines.append(f"  - {redact_secrets(w, self._current_secrets())}")
        messagebox.showinfo("기본값 복원 완료", "\n".join(lines), parent=self)

    def _save_and_close(self) -> None:
        try:
            raw_min = float(self.min_idle_var.get().strip())
            raw_max = float(self.max_idle_var.get().strip())
            raw_afk = int(self.afk_count_var.get().strip())
        except ValueError:
            messagebox.showerror("입력 오류", "선톡 무음 대기 시간과 AFK 횟수는 숫자로 입력해 주세요.", parent=self)
            return
        if not (math.isfinite(raw_min) and math.isfinite(raw_max)):
            messagebox.showerror("입력 오류", "선톡 무음 대기 시간은 유효한 유한 숫자(5~7200초)로 입력해 주세요.", parent=self)
            return
        min_s = max(5.0, min(3600.0, raw_min))
        max_s = max(min_s, min(7200.0, raw_max))
        afk_n = max(1, min(99, raw_afk))

        # Ensure Tab 2 voice slots reflect the active reply language BEFORE validating & copying self.cfg
        rlang = "ko" if self.reply_language_var.get() == "ko" else "ja"
        if self._voice_editor_lang != rlang:
            self._on_reply_language_var_written()

        fish_key = _sanitize_single_line_secret(self.fish_key_var.get())
        raw_ref_kr_input = self.ref_id_kr_var.get().strip()
        ref_id_kr = _clean_ref_id(raw_ref_kr_input)
        if raw_ref_kr_input and not ref_id_kr:
            messagebox.showerror(
                "유효하지 않은 KR Voice Reference ID",
                "KR Voice Reference ID 칸에 올바른 Fish Audio 보이스 URL 또는 영문/숫자 ID를 입력하거나 비워 주세요.",
                parent=self,
            )
            return
        raw_ref_jp_input = self.ref_id_jp_var.get().strip()
        ref_id_jp = _clean_ref_id(raw_ref_jp_input)
        if raw_ref_jp_input and not ref_id_jp:
            messagebox.showerror(
                "유효하지 않은 JP Voice Reference ID",
                "JP Voice Reference ID 칸에 올바른 Fish Audio 보이스 URL 또는 영문/숫자 ID를 입력하거나 비워 주세요.",
                parent=self,
            )
            return
        if ref_id_kr and ref_id_jp and ref_id_kr == ref_id_jp:
            messagebox.showwarning(
                "KR / JP 보이스 ID 중복 오류",
                "한국어(KR) 보이스 ID와 일본어(JP) 보이스 ID가 동일합니다.\n"
                "일본어 보이스 ID가 한국어 슬롯에 들어가면 한국어 발음에 일본어 억양이 섞이게 됩니다.\n\n"
                "한국어(KR) 칸에는 한국어 보이스 ID를 입력하거나 비워 둔 뒤 다시 저장해 주세요.",
                parent=self,
            )
            return
        cleaned_alt_voices_kr: dict[str, str] = {}
        cleaned_alt_voices_jp: dict[str, str] = {}
        for _ak, slot_id, lbl_kr in self._alt_voice_specs:
            raw_alt_kr = self._alt_voice_kr_vars[slot_id].get().strip()
            alt_clean_kr = _clean_ref_id(raw_alt_kr)
            if raw_alt_kr and not alt_clean_kr:
                messagebox.showerror(
                    "유효하지 않은 보조 보이스 ID (KR)",
                    f"보조 보이스 [{lbl_kr}] (KR) 칸에 올바른 Fish Audio 보이스 URL 또는 영문/숫자 ID를 입력하거나 비워 주세요.",
                    parent=self,
                )
                return
            cleaned_alt_voices_kr[slot_id] = alt_clean_kr

            raw_alt_jp = self._alt_voice_jp_vars[slot_id].get().strip()
            alt_clean_jp = _clean_ref_id(raw_alt_jp)
            if raw_alt_jp and not alt_clean_jp:
                messagebox.showerror(
                    "유효하지 않은 보조 보이스 ID (JP)",
                    f"보조 보이스 [{lbl_kr}] (JP) 칸에 올바른 Fish Audio 보이스 URL 또는 영문/숫자 ID를 입력하거나 비워 주세요.",
                    parent=self,
                )
                return
            cleaned_alt_voices_jp[slot_id] = alt_clean_jp
        ai_provider = normalize_ai_provider(self.ai_provider_var.get())
        raw_backend = (self.gemini_backend_var.get() or "browser").strip().lower()
        gem_backend = "api" if raw_backend == "api" else "browser"
        gem_key = _sanitize_single_line_secret(self.gemini_key_var.get())
        claude_key = _sanitize_single_line_secret(self.claude_key_var.get())
        openai_key = _sanitize_single_line_secret(self.openai_key_var.get())

        active_key = {"gemini": gem_key, "claude": claude_key, "chatgpt": openai_key}[ai_provider]
        active_api_name = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI(ChatGPT)"}[ai_provider]

        if gem_backend == "api" and not active_key:
            messagebox.showwarning(
                f"{active_api_name} API Key 필요",
                f"공식 {active_api_name} API 모드를 선택하셨습니다. {active_api_name} API Key를 입력하거나 전용 브라우저 모드를 선택해 주세요.",
                parent=self,
            )
            return

        self._stash_active_provider_tab3_choices()
        provider_defaults = {
            "gemini": "gemini-3.5-flash-lite",
            "claude": "claude-sonnet-5-5",
            "chatgpt": "gpt-5.4-mini",
        }
        resolved_api_models: dict[str, str] = {}
        try:
            for p_code, p_default in provider_defaults.items():
                raw_model = self._provider_api_model_selected.get(p_code, p_default)
                if gem_backend == "api" and p_code == ai_provider:
                    resolved_api_models[p_code] = _validate_api_model_name(
                        raw_model,
                        default=p_default,
                        provider=p_code,
                    )
                else:
                    resolved_api_models[p_code] = coerce_safe_api_model_id(
                        raw_model,
                        provider=p_code,
                        default=p_default,
                    )
        except ValueError as exc:
            messagebox.showerror("입력 오류", str(exc), parent=self)
            return
        gem_api_model = resolved_api_models["gemini"]
        claude_api_model = resolved_api_models["claude"]
        openai_api_model = resolved_api_models["chatgpt"]

        if colab_s2pro_backend is not None:
            colab_url_raw = self.colab_s2pro_url_var.get().strip()
            colab_enabled = bool(self.colab_s2pro_enabled_var.get())
            if colab_url_raw:
                try:
                    colab_url_raw = validate_colab_server_url(colab_url_raw, resolve_dns=False)
                except ValueError as exc:
                    if colab_enabled:
                        messagebox.showwarning("Colab S2-Pro 서버 주소 오류", str(exc), parent=self)
                        return
                    colab_url_raw = ""
                    self.colab_s2pro_url_var.set("")
        else:
            colab_url_raw = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
            colab_enabled = False

        raw_drive_folder = self.colab_s2pro_drive_folder_var.get().strip()
        clean_drive_folder = extract_google_drive_id(raw_drive_folder, kind="folder")
        if raw_drive_folder and not clean_drive_folder:
            messagebox.showwarning(
                "Drive 폴더 ID 오류",
                "Google Drive 폴더 ID 형식이 올바르지 않습니다.\n"
                "8~128자의 영문·숫자·`_`·`-` ID 또는 공식 폴더 주소(https://drive.google.com/drive/folders/...)를 입력해 주세요.",
                parent=self,
            )
            return
        if clean_drive_folder and clean_drive_folder != raw_drive_folder:
            self.colab_s2pro_drive_folder_var.set(clean_drive_folder)

        raw_notebook_id = self.colab_s2pro_notebook_id_var.get().strip()
        clean_notebook_id = extract_google_drive_id(raw_notebook_id, kind="notebook")
        if raw_notebook_id and not clean_notebook_id:
            messagebox.showwarning(
                "Colab 노트북 ID 오류",
                "Google Colab 노트북 ID 형식이 올바르지 않습니다.\n"
                "8~128자의 영문·숫자·`_`·`-` ID 또는 공식 노트북 주소(https://colab.research.google.com/drive/...)를 입력해 주세요.",
                parent=self,
            )
            return
        if clean_notebook_id and clean_notebook_id != raw_notebook_id:
            self.colab_s2pro_notebook_id_var.set(clean_notebook_id)

        # Build an isolated candidate config so failed disk saves never mutate live state
        save_cfg = deepcopy(self.cfg)
        if self.app is not None and isinstance(getattr(self.app, "cfg", None), dict):
            app_cfg = self.app.cfg
            # Merge live non-dialog keys & concurrent voice links added while SettingsDialog was open
            for live_key in (
                "selected_momotalk_entry_id",
                "temporary_call_mode",
                "subtitle_mode",
                "subtitle_font_size",
                "fish_mcp_oauth_data",
                "colab_drama3_url",
                "colab_drama3_api_key",
                "colab_drama3_drive_folder_id",
                "colab_drama3_notebook_id",
                "colab_drama3_gpu_name",
                "colab_drama3_session_active",
            ):
                if live_key in app_cfg:
                    save_cfg[live_key] = deepcopy(app_cfg[live_key])
            for v_bucket in ("saved_voices", "saved_voices_kr"):
                app_vmap = app_cfg.get(v_bucket)
                if isinstance(app_vmap, dict):
                    merged_vmap = dict(app_vmap)
                    dlg_vmap = save_cfg.get(v_bucket)
                    if isinstance(dlg_vmap, dict):
                        merged_vmap.update(dlg_vmap)
                    for del_bucket, del_slot in self._deleted_voice_slots:
                        if del_bucket == v_bucket:
                            merged_vmap.pop(del_slot, None)
                    save_cfg[v_bucket] = merged_vmap

        # Tab 0: Prompt interpretation & custom persona
        save_cfg["persona_prompt_variant"] = PERSONA_LABEL_TO_CODE.get(
            self.persona_variant_var.get().strip(), "official"
        )
        save_cfg["proactive_prompt_append"] = bool(self.proactive_prompt_var.get())
        save_cfg["reply_language"] = rlang
        save_cfg["jp_beginner_lover_mode"] = False if rlang == "ko" else bool(self.jp_beginner_coach_var.get())
        save_cfg["use_custom_persona"] = bool(self.use_custom_persona_var.get())
        save_cfg["custom_persona_prompt"] = self.txt_persona.get("1.0", tk.END).strip()

        # Tab 1 & 2: Fish Audio, MCP web credits, Colab S2-Pro, Credit-Saver, Disk Cache, Steam dir & directing
        save_cfg["fish_api_key"] = fish_key
        save_cfg["fish_mcp_fallback_enabled"] = bool(self.fish_mcp_fallback_var.get())
        save_cfg["fish_mcp_primary_mode"] = bool(self.fish_mcp_primary_var.get())
        save_cfg["fish_credit_saver_mode"] = bool(self.fish_credit_saver_var.get())
        save_cfg["fish_tts_cache_enabled"] = bool(self.fish_tts_cache_var.get())
        save_cfg["colab_s2pro_enabled"] = colab_enabled and bool(colab_url_raw)
        save_cfg["colab_s2pro_url"] = colab_url_raw
        save_cfg["colab_s2pro_api_key"] = _sanitize_single_line_secret(self.colab_s2pro_key_var.get())
        save_cfg["colab_s2pro_drive_folder_id"] = clean_drive_folder
        save_cfg["colab_s2pro_notebook_id"] = clean_notebook_id
        save_cfg["colab_s2pro_endpoint_file"] = self.colab_s2pro_endpoint_file_var.get().strip()
        save_cfg["steam_game_dir"] = self.steam_game_dir_var.get().strip()
        save_cfg["auto_voice_visibility"] = AUTO_VOICE_VIS_LABEL_TO_CODE.get(
            self.auto_voice_vis_var.get().strip(), "private"
        )
        save_cfg["auto_voice_quality_profile"] = AUTO_VOICE_PROF_LABEL_TO_CODE.get(
            self.auto_voice_prof_var.get().strip(), "plus200"
        )
        save_cfg["fish_reference_id"] = ref_id_kr if rlang == "ko" else ref_id_jp
        cid = self._current_character_id()
        for voice_bucket, main_ref, alt_map in (
            ("saved_voices_kr", ref_id_kr, cleaned_alt_voices_kr),
            ("saved_voices", ref_id_jp, cleaned_alt_voices_jp),
        ):
            if not isinstance(save_cfg.get(voice_bucket), dict):
                save_cfg[voice_bucket] = {}
            if main_ref:
                save_cfg[voice_bucket][cid] = main_ref
            elif cid:
                save_cfg[voice_bucket].pop(cid, None)
            for _ak, slot_id, _lbl in self._alt_voice_specs:
                alt_clean = alt_map.get(slot_id, "")
                if alt_clean:
                    save_cfg[voice_bucket][slot_id] = alt_clean
                else:
                    save_cfg[voice_bucket].pop(slot_id, None)
        raw_hdr = self.fish_model_hdr_var.get().strip()
        save_cfg["fish_model_header"] = (
            "s3-pro-free"
            if (is_public_release_mode() or raw_hdr not in FISH_MODEL_HEADERS)
            else raw_hdr
        )
        if is_public_release_mode():
            save_cfg["colab_s2pro_enabled"] = False
        save_cfg["streaming_speed_mode"] = SPEED_LABEL_TO_CODE.get(
            self.speed_mode_var.get().strip(), "expressive"
        )
        save_cfg["auto_emotion_directing"] = bool(self.auto_emotion_var.get())
        save_cfg["expression_boost_offset"] = float(
            BOOST_LABEL_TO_VAL.get(self.boost_preset_var.get().strip(), 0.0)
        )
        save_cfg["output_volume"] = self._safe_float(self.vol_var.get(), 1.0, 0.10, 2.00)

        # Tab 1 & 3: Multi-provider AI (Gemini / Claude / ChatGPT), subtitles, bridge mode, devices, proactive timers
        think_by_lbl = {lbl: code for code, lbl in GEMINI_THINKING_LEVELS}
        sub_eng_by_lbl = {lbl: code for code, lbl in self._all_sub_choices}

        save_cfg["ai_provider"] = ai_provider
        save_cfg["gemini_backend"] = gem_backend
        save_cfg["gemini_api_key"] = gem_key
        save_cfg["gemini_api_model"] = gem_api_model
        save_cfg["gemini_browser_model"] = self._provider_browser_model_codes.get("gemini", "hydrogen") or "hydrogen"
        save_cfg["claude_api_key"] = claude_key
        save_cfg["claude_api_model"] = claude_api_model
        save_cfg["claude_browser_model"] = self._provider_browser_model_codes.get("claude", "default") or "default"
        save_cfg["openai_api_key"] = openai_key
        save_cfg["openai_api_model"] = openai_api_model
        save_cfg["chatgpt_browser_model"] = self._provider_browser_model_codes.get("chatgpt", "default") or "default"
        save_cfg["gemini_thinking_level"] = think_by_lbl.get(self.gemini_thinking_var.get().strip(), "low")
        save_cfg["subtitle_engine"] = sub_eng_by_lbl.get(self.subtitle_engine_var.get().strip(), "auto_inline")
        save_cfg["subtitle_thinking_level"] = think_by_lbl.get(self.subtitle_thinking_var.get().strip(), "low")
        save_cfg["api_models"] = list(self._provider_extra_api_models.get("gemini") or [])
        save_cfg["claude_api_models"] = list(self._provider_extra_api_models.get("claude") or [])
        save_cfg["openai_api_models"] = list(self._provider_extra_api_models.get("chatgpt") or [])
        save_cfg["web_models"] = [[c, l] for c, l in (self._provider_account_web_models.get("gemini") or [])]
        save_cfg["claude_web_models"] = [[c, l] for c, l in (self._provider_account_web_models.get("claude") or [])]
        save_cfg["chatgpt_web_models"] = [[c, l] for c, l in (self._provider_account_web_models.get("chatgpt") or [])]
        save_cfg["web_models_schema_version"] = 2

        save_cfg["call_bridge_mode"] = "mode1"
        save_cfg["bridge_mode"] = "pc_mic"

        for dev_var, dev_key in (
            (self.primary_out_var, "primary_output_device"),
            (self.mic_input_var, "mic_input_device"),
            (self.proactive_trig_dev_var, "proactive_trigger_device"),
        ):
            dev_val = dev_var.get().strip()
            if dev_val.startswith("(") or (dev_key == "mic_input_device" and is_virtual_loopback_mic_label(dev_val)):
                save_cfg[dev_key] = ""
            elif dev_val:
                save_cfg[dev_key] = dev_val
            elif self.app is not None:
                save_cfg[dev_key] = ""

        st_lang = STT_LABEL_TO_CODE.get(self.stt_lang_var.get().strip(), "auto")
        save_cfg["stt_language"] = st_lang
        coach_active = bool(save_cfg.get("jp_beginner_lover_mode", False)) and rlang == "ja"
        save_cfg["mic_stt_language"] = (
            st_lang if st_lang in ("ja", "ko") else ("ja_beginner_bi" if coach_active else "ko_auto")
        )
        save_cfg["whisper_model"] = WHISPER_LABEL_TO_CODE.get(self.whisper_model_var.get().strip(), "auto")
        save_cfg["mic_vad_rms_threshold"] = float(VAD_PRESETS.get(self.vad_preset_var.get(), 0.010))
        save_cfg["mic_barge_in_guard"] = MIC_BARGE_IN_GUARD_LABEL_TO_CODE.get(
            self.mic_barge_in_guard_var.get().strip(),
            "normal",
        )

        save_cfg["companion_proactive_enable"] = bool(self.companion_proactive_var.get())
        save_cfg["idle_ping_min_sec"] = min_s
        save_cfg["idle_ping_max_sec"] = max_s
        save_cfg["afk_max_consecutive_pings"] = afk_n

        save_cfg["proactive_enable"] = bool(self.proactive_enable_var.get())
        save_cfg["proactive_timeout_sec"] = float(
            PROACTIVE_TIMEOUT_VALS.get(self.proactive_timeout_var.get().strip(), 18.0)
        )
        save_cfg["proactive_trigger_volume"] = float(
            PROACTIVE_VOL_VALS.get(self.proactive_vol_var.get().strip(), 1.0)
        )

        sv_to_save: dict[str, Any] | None = None
        if self._sv_available and self._sv_cfg is not None:
            try:
                raw_sv_thresh = float(self.sv_threshold_var.get().strip())
                raw_sv_cool = float(self.sv_cooldown_var.get().strip())
                raw_sv_stuck = float(self.sv_stuck_sec_var.get().strip())
            except ValueError:
                messagebox.showerror(
                    "입력 오류",
                    "화면 공유 민감도, 쿨다운, 정지 감지 시간은 숫자로 입력해 주세요.",
                    parent=self,
                )
                return
            if not (math.isfinite(raw_sv_thresh) and math.isfinite(raw_sv_cool) and math.isfinite(raw_sv_stuck)):
                messagebox.showerror(
                    "입력 오류",
                    "화면 공유 숫자 설정은 유효한 유한 숫자로 입력해 주세요.",
                    parent=self,
                )
                return
            from src.screen_vision.config import sanitize_screen_vision_config, save_screen_vision_config

            cand_sv = deepcopy(self._sv_cfg)
            if self.app is not None and isinstance(getattr(self.app, "_sv_cfg", None), dict):
                live_sv = self.app._sv_cfg
                for live_k in (
                    "target_kind",
                    "target_monitor_index",
                    "target_window_title",
                    "target_window_process",
                    "mini_overlay_enabled",
                    "mini_overlay_x",
                    "mini_overlay_y",
                    "mini_overlay_alpha",
                ):
                    if live_k in live_sv:
                        cand_sv[live_k] = deepcopy(live_sv[live_k])
            cand_sv["mode"] = "econ_study" if self.sv_mode_var.get().strip() == "econ_study" else "active_chat"
            cand_sv["active_chat_auto_react"] = bool(self.sv_auto_react_var.get())
            cand_sv["active_chat_change_threshold"] = max(3.0, min(45.0, raw_sv_thresh))
            cand_sv["active_chat_cooldown_sec"] = max(5.0, min(120.0, raw_sv_cool))
            cand_sv["study_stuck_enabled"] = bool(self.sv_stuck_enabled_var.get())
            cand_sv["study_stuck_sec"] = max(45.0, min(900.0, raw_sv_stuck))
            cand_sv["study_board_auto_open"] = bool(self.sv_board_auto_open_var.get())
            cand_sv["dedup_identical_turns"] = bool(self.sv_dedup_var.get())
            cand_sv["privacy_auto_pause"] = bool(self.sv_privacy_auto_pause_var.get())
            cand_sv["privacy_denylist"] = list(self._sv_denylist)
            cand_sv["hotkeys_enabled"] = bool(self.sv_hotkeys_enabled_var.get())
            sv_to_save = sanitize_screen_vision_config(cand_sv)

        try:
            save_user_config(save_cfg)
        except Exception as exc:
            messagebox.showerror(
                "설정 저장 실패",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )
            return

        if sv_to_save is not None:
            try:
                if not save_screen_vision_config(sv_to_save):
                    raise OSError("screen_vision_config.json 파일을 저장하지 못했습니다.")
                self._sv_cfg = deepcopy(sv_to_save)
            except Exception as exc:
                messagebox.showerror(
                    "화면 공유 설정 저장 실패",
                    redact_secrets(str(exc), self._current_secrets()),
                    parent=self,
                )
                return

        self.cfg = save_cfg
        self.on_saved(self.cfg)
        if self.app is not None and getattr(self.app, "mic_stt", None) is not None:
            try:
                self.app.mic_stt.configure(barge_in_guard=save_cfg["mic_barge_in_guard"])
            except Exception:
                pass
        if sv_to_save is not None:
            if self.on_screen_vision_saved is not None:
                try:
                    self.on_screen_vision_saved(deepcopy(sv_to_save))
                except Exception:
                    pass
            elif self.app is not None and hasattr(self.app, "apply_screen_vision_config"):
                try:
                    self.app.apply_screen_vision_config(deepcopy(sv_to_save))
                except Exception:
                    pass
        self.destroy()
