"""
Mode 1 Live Companion Call, Mic/STT, Settings & Process Exit Mixin (`BridgeCompanionMixin`)
-------------------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Houses synced web models,
settings/reset orchestration, live microphone & echo guard, browser login confirmation,
companion turn worker, watchdog loop, and graceful exit / Colab GPU release guard.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tkinter import messagebox
from typing import Any

from src.controller.bridge_directing import (
    APP_DISPLAY_NAME,
    ROOT_DIR,
    _ECHO_NORM_RE,
    _HANGUL_RE,
    _OUTPUT_VOLUME_MAX,
    _OUTPUT_VOLUME_MIN,
    _CombinedCancelEvent,
    _br_attr,
    _call_build_idle_ping_archetype_cue,
    _call_build_long_turn_persona_refresh_block,
    _call_build_memory_context_block,
    _call_build_per_turn_persona_anchor,
    _safe_cfg_float,
    _safe_cfg_int,
    _safe_cfg_model_header,
    _supported_kwarg_names,
    build_alt_voice_prompt_block,
    resolve_sentence_voice_persona,
    resolve_voice_persona_prompt,
    save_bridge_config,
)
from src.controller.companion_state_machine import CompanionState
from src.controller.gemini_connector import (
    AI_PROVIDER_LABELS,
    AI_PROVIDER_SHORT_NAMES,
    GEMINI_BROWSER_MODEL_LABELS,
    GEMINI_THINKING_LEVEL_LABELS,
    IDLE_PING_TOKEN,
    get_provider_api_models,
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
from src.controller.persona_enhancer import (
    build_fanon_enhancement_block,
    get_llm_temperature_for_variant,
)
from src.controller.persona_trait_weights import (
    build_trait_weights_turn_anchor,
    is_trait_profile_active,
)
from src.controller.proactive_lead_engine import _norm_dev_key
from src.controller.settings_dialog import (
    BOOST_PRESET_LABELS,
    PERSONA_LABEL_TO_CODE,
    PERSONA_VARIANT_LABELS,
    PROACTIVE_TIMEOUT_LABELS,
    PROACTIVE_VOL_LABELS,
    SPEED_LABEL_TO_CODE,
    SPEED_MODE_LABELS,
    STT_LANG_LABELS,
    SettingsDialog,
)
from src.controller.subtitle_translator import (
    SUBTITLE_MODES,
    SubtitleEntry,
    build_character_ko_style_guide,
    contains_japanese,
    resolve_subtitle_engine_label,
)
from src.extractor.build_fish_reference import clear_steam_voice_availability_cache
from src.utils.app_paths import (
    get_browser_profile_dir,
    save_user_config,
)
from src.utils.common import redact_secrets_safe as _redact_secrets
from src.utils.settings_recovery import (
    SettingsResetResult,
    is_virtual_loopback_mic_label,
    reset_browser_profile,
    reset_settings_to_defaults,
)


class BridgeCompanionMixin:
    """Live companion turn loop, mic/STT callbacks, settings/reset flow, and process exit cleanup."""

    # =========================================================================
    # Mode 1: Distributable PC Mic + Mode C Gemini + 5-State Proactive Engine
    # =========================================================================

    def _apply_synced_web_models(
        self,
        models: list[tuple[str, str]],
        tier: str,
        persist: bool = True,
        provider: str | None = None,
    ) -> None:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        if not self._is_valid_synced_web_models(models, p):
            return
        clean_models = [
            (str(it[0]).strip(), str(it[1]).strip())
            for it in models
            if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
        ]
        unlocked_codes = {c for c, _ in clean_models}
        with self._cfg_persist_lock:
            if p == "gemini":
                self._account_web_models = list(clean_models)
                if tier:
                    self._web_account_tier = tier
                    self.cfg["web_account_tier"] = tier
                self.cfg["web_models"] = [[c, l] for c, l in clean_models]
                self.cfg["web_models_schema_version"] = 2
                self._extra_web_models = [(c, l) for c, l in clean_models if c not in GEMINI_BROWSER_MODEL_LABELS]

                cur_bmodel = str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen")
                if cur_bmodel not in unlocked_codes:
                    self.cfg["gemini_browser_model"] = "hydrogen" if "hydrogen" in unlocked_codes else clean_models[0][0]
                cur_sub = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
                if cur_sub.startswith("web:") and cur_sub[4:].strip() not in unlocked_codes:
                    self.cfg["subtitle_engine"] = "auto_inline"
            elif p == "claude":
                self.cfg["claude_web_models"] = [[c, l] for c, l in clean_models]
                if tier:
                    self.cfg["claude_web_account_tier"] = tier
                cur_bmodel = str(self.cfg.get("claude_browser_model", "default") or "default")
                if cur_bmodel not in unlocked_codes:
                    self.cfg["claude_browser_model"] = "default" if "default" in unlocked_codes else clean_models[0][0]
                cur_sub = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
                if cur_sub.startswith("claude_web:") and cur_sub[11:].strip() not in unlocked_codes:
                    self.cfg["subtitle_engine"] = "auto_inline"
            else:
                self.cfg["chatgpt_web_models"] = [[c, l] for c, l in clean_models]
                if tier:
                    self.cfg["chatgpt_web_account_tier"] = tier
                cur_bmodel = str(self.cfg.get("chatgpt_browser_model", "default") or "default")
                if cur_bmodel not in unlocked_codes:
                    self.cfg["chatgpt_browser_model"] = "default" if "default" in unlocked_codes else clean_models[0][0]
                cur_sub = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
                if cur_sub.startswith("chatgpt_web:") and cur_sub[12:].strip() not in unlocked_codes:
                    self.cfg["subtitle_engine"] = "auto_inline"

            if persist:
                _br_attr("save_bridge_config", save_bridge_config)(self.cfg)
        self._schedule_ui(self._refresh_companion_badges)

    def _discover_web_models_async(
        self,
        provider: str | None = None,
        *,
        only_when_idle: bool = False,
    ) -> None:
        if getattr(self, "_closing", False):
            return
        target_p = normalize_ai_provider(provider or self._get_ai_provider())
        with self._web_model_discover_lock:
            if self._web_model_discover_inflight:
                return
            self._web_model_discover_inflight = True

        def _probe() -> None:
            try:
                if getattr(self, "_closing", False):
                    return
                if only_when_idle:
                    if (
                        (not self.companion_running)
                        or self._call_ui_state != "connected"
                        or (not self._companion_turn_queue.empty())
                        or self.companion_sm.get_status().state != CompanionState.IDLE
                    ):
                        return
                if not self._is_browser_provider_active(target_p):
                    return
                try:
                    models, tier = self.gemini_mgr.browser.sync_account_web_models(allow_connect=False)
                except Exception:
                    models, tier = [], ""
                if self._is_valid_synced_web_models(models, target_p):
                    self._apply_synced_web_models(models, tier, persist=True, provider=target_p)
            finally:
                with self._web_model_discover_lock:
                    self._web_model_discover_inflight = False

        threading.Thread(target=_probe, daemon=True, name="discover-web-models").start()

    def _auto_sync_cached_web_models_async(self) -> None:
        """Silently refresh account-tier web models on startup if idle and a saved login profile exists."""
        if (
            getattr(self, "_closing", False)
            or getattr(self, "_onboarding_active", False)
            or self.companion_running
            or self.running
            or self._call_ui_state != "idle"
        ):
            return
        target_p = self._get_ai_provider()
        if self._is_valid_synced_web_models(self._get_active_account_web_models(target_p), target_p):
            return
        try:
            prof = get_browser_profile_dir() / "Default"
            if not prof.exists():
                return
        except Exception:
            return

        def _probe() -> None:
            if (
                getattr(self, "_closing", False)
                or self.companion_running
                or self.running
                or self._call_ui_state != "idle"
                or self._get_ai_provider() != target_p
            ):
                return
            try:
                if not self._is_browser_provider_active(target_p):
                    self.gemini_mgr.set_provider(target_p, browser_model=self._get_active_browser_model(target_p))
                if (
                    getattr(self, "_closing", False)
                    or self.companion_running
                    or self.running
                    or self._call_ui_state != "idle"
                ):
                    return
                models, tier = self.gemini_mgr.browser.sync_account_web_models(allow_connect=True)
            except Exception:
                models, tier = [], ""
            if self._is_valid_synced_web_models(models, target_p):
                self._apply_synced_web_models(models, tier, persist=True, provider=target_p)
                short = AI_PROVIDER_SHORT_NAMES[target_p]
                tier_txt = f"{tier} 계정" if tier else f"웹 {short} 계정"
                self.log(f"[계정 모델 자동 동기화] {tier_txt} 사용 가능 모델 {len(models)}개 반영 완료.")

        th = threading.Thread(target=_probe, daemon=True, name="auto-sync-web-models")
        self._track_startup_bg_thread(th)
        th.start()

    def sync_companion_models_async(self, ui_cb: Any = None, provider_override: str | None = None) -> None:
        target_p = normalize_ai_provider(provider_override or self._get_ai_provider())
        short = AI_PROVIDER_SHORT_NAMES[target_p]
        backend = str(self.cfg.get("gemini_backend", "browser"))
        use_browser = bool(ui_cb is not None or backend == "browser")
        if ui_cb is None and hasattr(self, "btn_sync_models") and self.btn_sync_models is not None:
            try:
                self.btn_sync_models.configure(state="disabled", text="동기화 중...")
            except Exception:
                pass

        def _restore_btn() -> None:
            if hasattr(self, "btn_sync_models") and self.btn_sync_models is not None:
                try:
                    self.btn_sync_models.configure(state="normal", text="🔄 계정 모델 동기화")
                except Exception:
                    pass

        def _worker() -> None:
            models: list[tuple[str, str]] = []
            tier = ""
            reason = ""
            try:
                if use_browser:
                    if not self._is_browser_provider_active(target_p):
                        self._abort_active_browser_prompt()
                        self.gemini_mgr.set_provider(target_p, browser_model=self._get_active_browser_model(target_p))
                    raw_models, tier = self.gemini_mgr.browser.sync_account_web_models(allow_connect=True)
                    if not self._is_valid_synced_web_models(raw_models, target_p):
                        models = []
                        if tier in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED", "NO_PICKER", "EMPTY_MENU", "CANCELLED"):
                            reason = tier
                        elif tier.startswith("PROBE_ERR:"):
                            reason = tier
                        else:
                            reason = "EMPTY_MENU"
                    else:
                        models = list(raw_models)
                    if models:
                        self._apply_synced_web_models(models, tier, persist=True, provider=target_p)
                        tier_txt = f"{tier} 계정" if tier else f"웹 {short} 계정"
                        self.log(f"[계정 모델 동기화] {tier_txt} 선택 가능 모델 {len(models)}개를 대화·자막 목록에 반영했습니다.")
                    elif ui_cb is None:
                        if reason == "CHALLENGE_REQUIRED":
                            self.log(f"[계정 모델 동기화 안내] 먼저 전용 브라우저에서 {short} 보안 확인(Cloudflare)을 완료한 뒤 [✅ 확인 완료]를 눌러 주세요.")
                        elif reason == "LOGIN_REQUIRED" or self.gemini_mgr.browser.login_mode_active:
                            self.log(f"[계정 모델 동기화 안내] 먼저 전용 브라우저에서 {short} 로그인을 완료한 뒤 [✅ 로그인 완료 확인]을 눌러 주세요.")
                        else:
                            self.log(f"[계정 모델 동기화 안내] 브라우저 모델 목록을 불러오지 못했습니다 ({reason or '응답 없음'}). 기존 목록을 유지합니다.")
                else:
                    api_key = self._get_active_api_key(target_p)
                    api_name = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI"}[target_p]
                    if not api_key:
                        self.log(f"[계정 모델 동기화 안내] 공식 {api_name} API 모드에서는 설정에서 {api_name} API Key를 먼저 입력해 주세요.")
                    else:
                        fetched_raw = self.gemini_mgr.get_api_backend(target_p).list_generate_models(api_key)
                        fetched = self._sanitize_api_model_list(fetched_raw, target_p)
                        if fetched:
                            list_key = {"gemini": "api_models", "claude": "claude_api_models", "chatgpt": "openai_api_models"}[target_p]
                            auto_switch_msg = ""
                            with self._cfg_persist_lock:
                                self.cfg[list_key] = list(fetched)
                                if target_p == "gemini":
                                    self._extra_api_models = list(fetched)
                                    cur_gem_model = self._get_active_api_model("gemini")
                                    if cur_gem_model not in fetched:
                                        best_free = pick_best_gemini_free_model(fetched)
                                        self.cfg["gemini_api_model"] = best_free
                                        auto_switch_msg = (
                                            f"[계정 모델 자동 전환] 기존 Gemini 모델 '{cur_gem_model}'이(가) 계정 사용 가능 목록에 없어 "
                                            f"'{best_free}'(으)로 자동 전환했습니다."
                                        )
                                else:
                                    m_cfg_key = "claude_api_model" if target_p == "claude" else "openai_api_model"
                                    cur_m = self._get_active_api_model(target_p)
                                    if cur_m not in fetched:
                                        pref_ids = [code for code, _lbl in get_provider_api_models(target_p)]
                                        best_m = next((c for c in pref_ids if c in fetched), fetched[0])
                                        self.cfg[m_cfg_key] = best_m
                                        auto_switch_msg = (
                                            f"[계정 모델 자동 전환] 기존 {api_name} 모델 '{cur_m}'이(가) 계정 사용 가능 목록에 없어 "
                                            f"'{best_m}'(으)로 자동 전환했습니다."
                                        )
                                _br_attr("save_bridge_config", save_bridge_config)(self.cfg)
                            if auto_switch_msg:
                                self.log(auto_switch_msg)
                            self.log(f"[계정 모델 동기화] {api_name} API 사용 가능 모델 {len(fetched)}개를 반영했습니다.")
                        elif ui_cb is None:
                            self.log(f"[계정 모델 동기화 안내] {api_name} API에서 사용 가능한 모델 목록을 불러오지 못했습니다.")
            except Exception as exc:
                reason = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                if ui_cb is None:
                    self.log(f"[계정 모델 동기화 오류] {reason}")
            finally:
                self._schedule_ui(_restore_btn)
                self._schedule_ui(self._refresh_companion_badges)
                if ui_cb is not None:
                    try:
                        ui_cb(models, tier, reason)
                    except Exception:
                        pass

        threading.Thread(target=_worker, daemon=True, name="sync-companion-models").start()

    def _refresh_companion_badges(self) -> None:
        self._extra_api_models = self._sanitize_api_model_list(self.cfg.get("api_models", []), "gemini")
        raw_cfg_web = self.cfg.get("web_models")
        if isinstance(raw_cfg_web, list):
            parsed_web = [
                (str(it[0]).strip(), str(it[1]).strip())
                for it in raw_cfg_web
                if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
            ]
            self._account_web_models = parsed_web
            self._extra_web_models = [(c, l) for c, l in parsed_web if c not in GEMINI_BROWSER_MODEL_LABELS]
        else:
            self._account_web_models = []
            self._extra_web_models = []
        self._web_account_tier = str(self.cfg.get("web_account_tier", "") or "").strip()

        p = self._get_ai_provider()
        short = AI_PROVIDER_SHORT_NAMES[p]
        backend = str(self.cfg.get("gemini_backend", "browser"))
        api_model = self._get_active_api_model(p)
        chat_thinking = str(self.cfg.get("gemini_thinking_level", "low") or "low")
        if p == "gemini":
            browser_model, chat_thinking = split_legacy_browser_model(
                str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen"),
                chat_thinking,
            )
            self.cfg["gemini_browser_model"] = browser_model
        else:
            browser_model = self._get_active_browser_model(p)
            if chat_thinking not in GEMINI_THINKING_LEVEL_LABELS:
                chat_thinking = "low"
        self.cfg["gemini_thinking_level"] = chat_thinking
        t_short = GEMINI_THINKING_LEVEL_LABELS.get(chat_thinking, chat_thinking)

        if backend == "api":
            api_name = {"gemini": "Gemini API", "claude": "Claude API", "chatgpt": "OpenAI API"}[p]
            badge = f"⚡ {api_name} ({api_model} · {t_short})"
            known_api = get_provider_api_models(p)
            known_api_labels = dict(known_api)
            known_api_codes = {c for c, _ in known_api}
            for extra in self._get_active_extra_api_models(p):
                if extra not in known_api_codes:
                    known_api.append((extra, extra))
                    known_api_codes.add(extra)
            choices = [lbl for _, lbl in known_api]
            cur_val = known_api_labels.get(api_model, api_model)
            cmb_state = "normal"
        else:
            all_web = self._active_web_models(p)
            all_web_labels = {c: l for c, l in all_web}
            if browser_model not in all_web_labels and all_web:
                def_b = get_provider_default_browser_model(p)
                browser_model = def_b if def_b in all_web_labels else all_web[0][0]
                cfg_key = {"gemini": "gemini_browser_model", "claude": "claude_browser_model", "chatgpt": "chatgpt_browser_model"}[p]
                self.cfg[cfg_key] = browser_model
            b_lbl = all_web_labels.get(browser_model, browser_model)
            active_tier = self._get_active_web_tier(p)
            tier_tag = f"[{active_tier}]" if active_tier else ""
            prov_tag = "" if p == "gemini" else f" {short}"
            badge = f"🌐 전용 브라우저{prov_tag}{tier_tag} ({b_lbl.split('(')[0].strip()} · {t_short})"
            choices = [lbl for _, lbl in all_web]
            cur_val = all_web_labels.get(browser_model, choices[0] if choices else "")
            cmb_state = "readonly"
            self.gemini_mgr.browser.selected_model_code = browser_model
            self.gemini_mgr.browser.selected_thinking_level = chat_thinking

        cur_fish_hdr = _safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free"))
        if self._is_colab_s2pro_enabled():
            if getattr(self, "_colab_s2pro_offline_warned", False):
                tts_badge = f"🐟 Fish {cur_fish_hdr} (Colab 폴백)"
            else:
                gpu_short = self._format_short_gpu_label(self._resolve_active_colab_gpu_name())
                tts_badge = f"☁️ Colab S2-Pro ({gpu_short})" if gpu_short else "☁️ Colab S2-Pro"
        elif self._should_prefer_fish_mcp():
            tts_badge = "🐟 Fish MCP"
        else:
            tts_badge = f"🐟 Fish ({cur_fish_hdr})"
        mode_tag = "🎙️ PC 마이크"
        d3_badge_suffix = ""
        try:
            d3_bg_st = getattr(self, "_drama3_bg_state", None)
            if isinstance(d3_bg_st, dict) and d3_bg_st.get("running"):
                d3_gpu_lbl = str(d3_bg_st.get("gpu_type") or "").strip()
                d3_badge_suffix = f"  |  🎭 Drama 3 ({d3_gpu_lbl}) 연결 중..." if d3_gpu_lbl else "  |  🎭 Drama 3 연결 중..."
            elif bool(getattr(self, "_colab_drama3_session_active", False)):
                d3_cache = self._get_drama3_status_cache() if hasattr(self, "_get_drama3_status_cache") else None
                if isinstance(d3_cache, dict) and d3_cache.get("online"):
                    d3_g = self._format_short_gpu_label(str(d3_cache.get("gpu") or self.cfg.get("colab_drama3_gpu_name", "") or ""))
                    d3_badge_suffix = f"  |  🎭 Drama 3 ({d3_g})" if d3_g else "  |  🎭 Drama 3"
        except Exception:
            d3_badge_suffix = ""
        self._update_tts_engine_pills()
        mode_chip = getattr(self, "lbl_momo_mode_chip", None)
        if mode_chip is not None:
            try:
                if mode_chip.winfo_exists():
                    mode_chip.configure(text="🎙️ PC 마이크", bg="#F1F5F9", fg="#475569")
            except Exception:
                pass
        self.companion_backend_badge_var.set(f"{badge}  |  🔊 {tts_badge}  |  {mode_tag}{d3_badge_suffix}")
        self.companion_model_var.set(cur_val)
        self.companion_thinking_var.set(t_short)
        if hasattr(self, "cmb_companion_model") and self.cmb_companion_model is not None:
            self.cmb_companion_model.configure(values=choices, state=cmb_state)

        sub_eng = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        if sub_eng == "auto_llm":
            sub_eng = "auto_inline"
            self.cfg["subtitle_engine"] = sub_eng
        sub_thinking = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
        if sub_thinking not in GEMINI_THINKING_LEVEL_LABELS:
            sub_thinking = "low"
            self.cfg["subtitle_thinking_level"] = sub_thinking
        sub_choices = self._subtitle_choices()
        if hasattr(self, "cmb_subtitle_engine") and self.cmb_subtitle_engine is not None:
            self.cmb_subtitle_engine.configure(values=[lbl for _, lbl in sub_choices])
        self.subtitle_engine_var.set(resolve_subtitle_engine_label(sub_eng, sub_choices))
        self.subtitle_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS[sub_thinking])
        self._sync_subtitle_thinking_widget()

        lo = int(round(_safe_cfg_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0)))
        hi = int(round(_safe_cfg_float(self.cfg.get("idle_ping_max_sec", 75.0), 75.0, float(lo), 3600.0)))
        afk_n = _safe_cfg_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 20)
        self.companion_range_var.set(f"무음 대기: {lo}~{hi}초 랜덤 · {afk_n}회 무응답 시 AFK")

    def _restart_companion_mic_nonblocking(self, mic_lbl: str) -> None:
        if not self.companion_running or not mic_lbl or mic_lbl not in self.in_map:
            return
        mic_idx, mic_sr = self.in_map[mic_lbl]
        fallback_mics = self._build_mic_fallback_candidates(mic_lbl)
        sid = self._companion_session_id

        def _worker() -> None:
            if not self.companion_running or sid != self._companion_session_id:
                return
            try:
                self.mic_stt.stop()
                if not self.companion_running or sid != self._companion_session_id:
                    return
                self._companion_mic_error = ""
                self._mic_meter_active_device_label = mic_lbl
                self._mic_meter_last_audio_mono = time.monotonic()
                self._mic_meter_last_visual_state = ""
                self.mic_stt.start(mic_idx, mic_sr, mic_lbl, fallback_candidates=fallback_mics)
                short_mic = self._format_short_mic_name(mic_lbl)
                ready_txt = f"🎤 {short_mic} 준비됨" if short_mic else "🎤 마이크 대기 중"
                self._schedule_ui(
                    lambda rt=ready_txt: self._set_live_mic_bar_visual(0, "#38BDF8", text_fg="#38BDF8", text=rt)
                )
                self.log(f"🎙️ [마이크 실시간 전환] 입력 장치를 '{mic_lbl}'(으)로 즉시 전환했습니다.")
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                self.log(f"⚠️ [마이크 전환 오류] {safe_exc}")

        threading.Thread(target=_worker, daemon=True, name="switch-companion-mic").start()

    def _close_browser_nonblocking(self) -> None:
        def _worker() -> None:
            try:
                if hasattr(self.gemini_mgr, "browser") and self.gemini_mgr.browser.is_running():
                    self.gemini_mgr.browser.close()
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="close-browser-on-api-switch").start()

    def open_public_onboarding_wizard(self, start_step: int = 1) -> None:
        """
        Launch the mandatory 2-step first-run onboarding wizard (public release mode only).
          Step 1: AI account login (Gemini Chrome web login by default, or Claude/ChatGPT/API)
          Step 2: Fish Audio API key issuance & live authentication check
        """
        if getattr(self, "_closing", False):
            return
        existing = getattr(self, "_onboarding_wizard_dlg", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.lift()
                    existing.focus_force()
                    return
            except Exception:
                pass

        from src.controller.onboarding_wizard import PublicOnboardingWizard

        prev_provider = self._get_ai_provider()
        prev_backend = str(self.cfg.get("gemini_backend", "browser") or "browser")
        self._onboarding_active = True

        def _on_completed(final_cfg: dict[str, Any]) -> None:
            self._onboarding_active = False
            self._onboarding_wizard_dlg = None
            with self._cfg_persist_lock:
                self.cfg.update(final_cfg)
            self._tts_error_notice_shown = False
            self._fish_mcp_fallback_logged = False
            self._fish_mcp_auth_warned = False
            self._fish_mcp_quota_warned = False

            new_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
            new_backend = str(self.cfg.get("gemini_backend", "browser") or "browser")
            self.cfg["ai_provider"] = new_provider
            self.ai_provider_var.set(new_provider)
            self._update_ai_provider_toggle_style()
            self._browser_toggle_var.set(f"🌐 {AI_PROVIDER_SHORT_NAMES[new_provider]} 화면 보기")

            self.api_key_var.set(str(self.cfg.get("fish_api_key", "") or ""))
            self.model_hdr_var.set(_safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free")))

            for _prov in ("gemini", "claude", "chatgpt"):
                self._get_active_api_model(_prov)
            for _prov, _lkey in (
                ("gemini", "api_models"),
                ("claude", "claude_api_models"),
                ("chatgpt", "openai_api_models"),
            ):
                if isinstance(self.cfg.get(_lkey), list):
                    _clean_list = self._sanitize_api_model_list(self.cfg.get(_lkey), _prov)
                    self.cfg[_lkey] = _clean_list
                    if _prov == "gemini":
                        self._extra_api_models = list(_clean_list)

            wm_field = {
                "gemini": "web_models",
                "claude": "claude_web_models",
                "chatgpt": "chatgpt_web_models",
            }[new_provider]
            tier_field = {
                "gemini": "web_account_tier",
                "claude": "claude_web_account_tier",
                "chatgpt": "chatgpt_web_account_tier",
            }[new_provider]
            raw_web = self.cfg.get(wm_field)
            if isinstance(raw_web, list) and len(raw_web) > 0:
                parsed_web = [
                    (str(it[0]).strip(), str(it[1]).strip())
                    for it in raw_web
                    if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
                ]
                if parsed_web:
                    self._apply_synced_web_models(
                        parsed_web,
                        str(self.cfg.get(tier_field, "") or "").strip(),
                        persist=False,
                        provider=new_provider,
                    )

            active_new_bmodel = self._get_active_browser_model(new_provider)
            self._sync_calling_quick_bar()
            if new_provider != prev_provider:
                self._on_ai_provider_changed_for_screen_vision(new_provider)
            self._refresh_companion_badges()
            self._refresh_momotalk_header_and_cards()

            if new_backend == "api":
                if prev_backend == "browser":
                    self._close_browser_nonblocking()
                if new_provider != prev_provider:
                    self._switch_browser_provider_nonblocking(
                        new_provider,
                        active_new_bmodel,
                        relaunch_call=False,
                    )
            elif new_provider != prev_provider:
                self._switch_browser_provider_nonblocking(
                    new_provider,
                    active_new_bmodel,
                    relaunch_call=False,
                )

            self._auto_sync_fish_account_models_async()
            prov_name = AI_PROVIDER_SHORT_NAMES.get(new_provider, "Gemini")
            mode_lbl = "공식 API" if new_backend == "api" else "Chrome 웹 로그인"
            self.log(
                f"🎉 [초기 설정 완료] {prov_name} ({mode_lbl}) + Fish Audio API 키 연동이 완료되었습니다! "
                "학생을 고르고 [📞 통화 시작]을 눌러 바로 대화해 보세요."
            )

        def _on_abort_exit() -> None:
            self._onboarding_active = False
            self._onboarding_wizard_dlg = None
            self.log("ℹ️ [초기 설정 중단] 필수 초기 설정을 마치지 않아 프로그램을 종료합니다.")
            self._on_app_closing()

        dlg = PublicOnboardingWizard(
            self.root,
            self.cfg,
            app=self,
            start_step=start_step,
            on_completed=_on_completed,
            on_abort_exit=_on_abort_exit,
        )
        self._onboarding_wizard_dlg = dlg

    def open_settings_dialog(self, first_run: bool = False, initial_tab: int = 0) -> None:
        saved_flag = [False]
        prev_provider = self._get_ai_provider()
        prev_backend = str(self.cfg.get("gemini_backend", "browser") or "browser")
        prev_bmodel = self._get_active_browser_model(prev_provider)
        prev_bthink = str(self.cfg.get("gemini_thinking_level", "low"))
        prev_steam_dir = str(self.cfg.get("steam_game_dir", "") or "").strip()
        prev_mic = str(self.mic_choice_var.get() or self.cfg.get("mic_input_device", "") or "").strip()
        prev_whisper_model = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
        prev_s2_enabled = bool(self.cfg.get("colab_s2pro_enabled", False))
        prev_s2_url = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
        prev_s2_key = str(self.cfg.get("colab_s2pro_api_key", "") or "").strip()

        def _on_saved(updated_cfg: dict[str, Any]) -> None:
            saved_flag[0] = True
            with self._cfg_persist_lock:
                self.cfg.update(updated_cfg)
            self._tts_error_notice_shown = False
            new_s2_enabled = bool(self.cfg.get("colab_s2pro_enabled", False))
            new_s2_url = str(self.cfg.get("colab_s2pro_url", "") or "").strip()
            new_s2_key = str(self.cfg.get("colab_s2pro_api_key", "") or "").strip()
            if (new_s2_enabled != prev_s2_enabled) or (new_s2_url != prev_s2_url) or (new_s2_key != prev_s2_key):
                self._colab_s2pro_offline_warned = False
                self._colab_keepalive_busy_fail_streak = 0
                if new_s2_url != prev_s2_url and not str(updated_cfg.get("colab_s2pro_gpu_name", "") or "").strip():
                    self.cfg["colab_s2pro_gpu_name"] = ""
                self._invalidate_colab_backend_state(recycle_client=True)
                if self._is_colab_s2pro_enabled():
                    self._colab_session_started_in_app = True
                    self._colab_exit_release_done = False
                    self._prewarm_colab_s2pro_current_char()
                self._notify_studio_colab_status_changed()
            new_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
            new_backend = str(self.cfg.get("gemini_backend", "browser") or "browser")
            self.cfg["ai_provider"] = new_provider
            self.ai_provider_var.set(new_provider)
            self._update_ai_provider_toggle_style()
            self._browser_toggle_var.set(f"🌐 {AI_PROVIDER_SHORT_NAMES[new_provider]} 화면 보기")
            new_steam_dir = str(self.cfg.get("steam_game_dir", "") or "").strip()
            if new_steam_dir != prev_steam_dir:
                clear_steam_voice_availability_cache()
                self._clear_drama3_ref_bundle_cache()
                if hasattr(self, "momotalk_assets") and self.momotalk_assets is not None:
                    self.momotalk_assets.set_ba_root_hint(new_steam_dir or None)
                    self._start_momotalk_assets_index_async()

            # Sync Tab 0..3 settings back to App Tk variables & MomoTalk UI
            pvar = str(self.cfg.get("persona_prompt_variant", "official") or "official")
            self.persona_variant_var.set(PERSONA_VARIANT_LABELS.get(pvar, PERSONA_VARIANT_LABELS["official"]))
            self.proactive_prompt_var.set(bool(self.cfg.get("proactive_prompt_append", True)))
            rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
            self.reply_language_var.set(rlang)
            self._update_reply_language_toggle_style()
            self.jp_beginner_coach_var.set(False if rlang == "ko" else bool(self.cfg.get("jp_beginner_lover_mode", False)))
            self._update_jp_coach_toggle_style()

            self.api_key_var.set(str(self.cfg.get("fish_api_key", "") or ""))
            self._is_tts_cache_enabled()
            self._fish_mcp_fallback_logged = False
            self._fish_mcp_auth_warned = False
            self._fish_mcp_quota_warned = False
            saved_char_voice = self._get_saved_voice_id(self.current_char_id, reply_lang=rlang) or (
                "" if rlang == "ko" else str(self.cfg.get("fish_reference_id", "") or "")
            )
            self.ref_id_var.set(saved_char_voice)
            self.model_hdr_var.set(_safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free")))

            smode = str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive")
            self.speed_mode_var.set(SPEED_MODE_LABELS.get(smode, SPEED_MODE_LABELS["expressive"]))
            self.auto_emotion_var.set(bool(self.cfg.get("auto_emotion_directing", True)))
            sboost = _safe_cfg_float(self.cfg.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
            self.boost_preset_var.set(BOOST_PRESET_LABELS[min(BOOST_PRESET_LABELS.keys(), key=lambda k: abs(k - sboost))])
            self.vol_var.set(_safe_cfg_float(self.cfg.get("output_volume", 1.0), 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX))

            slang = str(self.cfg.get("stt_language", "auto") or "auto")
            self.stt_lang_var.set(STT_LANG_LABELS.get(slang, STT_LANG_LABELS["auto"]))

            p_out = str(self.cfg.get("primary_output_device", "") or "").strip()
            if p_out and p_out in self.out_map:
                self.out_choice_var.set(p_out)
            m_in = str(self.cfg.get("mic_input_device", "") or "").strip()
            if m_in and is_virtual_loopback_mic_label(m_in):
                self.cfg["mic_input_device"] = ""
                m_in = ""
            if m_in and m_in in self.mic_inputs and m_in in self.in_map:
                self.mic_choice_var.set(m_in)
            t_out = str(self.cfg.get("proactive_trigger_device", "") or "").strip()
            if t_out and t_out in self.out_map:
                self.trigger_out_choice_var.set(t_out)

            self.companion_proactive_var.set(bool(self.cfg.get("companion_proactive_enable", True)))
            self.proactive_enable_var.set(bool(self.cfg.get("proactive_enable", True)))
            ptime = _safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0)
            self.proactive_timeout_var.set(PROACTIVE_TIMEOUT_LABELS[min(PROACTIVE_TIMEOUT_LABELS.keys(), key=lambda k: abs(k - ptime))])
            pvol = _safe_cfg_float(self.cfg.get("proactive_trigger_volume", 1.0), 1.0, 0.0, 2.5)
            self.proactive_vol_var.set(PROACTIVE_VOL_LABELS[min(PROACTIVE_VOL_LABELS.keys(), key=lambda k: abs(k - pvol))])

            for _prov in ("gemini", "claude", "chatgpt"):
                self._get_active_api_model(_prov)
            for _prov, _lkey in (
                ("gemini", "api_models"),
                ("claude", "claude_api_models"),
                ("chatgpt", "openai_api_models"),
            ):
                if isinstance(self.cfg.get(_lkey), list):
                    _clean_list = self._sanitize_api_model_list(self.cfg.get(_lkey), _prov)
                    self.cfg[_lkey] = _clean_list
                    if _prov == "gemini":
                        self._extra_api_models = list(_clean_list)
            raw_web = self.cfg.get("web_models")
            if isinstance(raw_web, list):
                parsed_web = [
                    (str(it[0]).strip(), str(it[1]).strip())
                    for it in raw_web
                    if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
                ]
                self._account_web_models = parsed_web
                self._extra_web_models = [(c, l) for c, l in parsed_web if c not in GEMINI_BROWSER_MODEL_LABELS]
            else:
                self._account_web_models = []
                self._extra_web_models = []
            self._web_account_tier = str(self.cfg.get("web_account_tier", "") or "").strip()

            new_bmodel, new_bthink = split_legacy_browser_model(
                str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen"),
                str(self.cfg.get("gemini_thinking_level", "low") or "low"),
            )
            self.cfg["gemini_browser_model"] = new_bmodel
            self.cfg["gemini_thinking_level"] = new_bthink
            self.companion_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS.get(new_bthink, GEMINI_THINKING_LEVEL_LABELS["low"]))

            sub_choices = self._subtitle_choices()
            self.cmb_subtitle_engine.configure(values=[lbl for _, lbl in sub_choices])
            self.subtitle_engine_var.set(resolve_subtitle_engine_label(str(self.cfg.get("subtitle_engine", "auto_inline")), sub_choices))
            st_code = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
            self.subtitle_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS.get(st_code, GEMINI_THINKING_LEVEL_LABELS["low"]))
            self._sync_subtitle_thinking_widget()

            try:
                if hasattr(self, "mode_notebook"):
                    self.mode_notebook.select(0)
            except Exception:
                pass

            active_new_bmodel = self._get_active_browser_model(new_provider)
            provider_or_backend_changed = (new_provider != prev_provider) or (new_backend != prev_backend)
            will_relaunch_call = bool(provider_or_backend_changed and self.companion_running)
            self._sync_calling_quick_bar()
            if new_provider != prev_provider:
                self._on_ai_provider_changed_for_screen_vision(new_provider)
            elif self._sv_available:
                self._refresh_screen_vision_bar_ui()
            inv_sl = getattr(self, "_invalidate_study_library_toc_cache", None)
            if callable(inv_sl):
                inv_sl()
            notify_sl = getattr(self, "_notify_study_library_ui_changed", None)
            if callable(notify_sl):
                notify_sl()
            self.watchdog.configure(
                enabled=bool(self.proactive_enable_var.get()),
                silence_timeout_sec=_safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0),
            )
            self.companion_sm.configure(
                proactive_enabled=bool(self.companion_proactive_var.get()),
                min_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0),
                max_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_max_sec", 75.0), 75.0, 5.0, 3600.0),
                max_consecutive_pings=_safe_cfg_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 20),
            )
            self._sync_mic_stt_config()
            new_whisper_model = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
            if new_whisper_model != prev_whisper_model:
                self.log(f"🔄 [Whisper 모델 변경] '{prev_whisper_model}' → '{new_whisper_model}' 백그라운드 전환을 시작합니다...")
                self._preload_whisper_async()
            if (
                self.companion_running
                and m_in
                and m_in != prev_mic
                and m_in in self.mic_inputs
                and m_in in self.in_map
                and not is_virtual_loopback_mic_label(m_in)
            ):
                self._restart_companion_mic_nonblocking(m_in)
            self._refresh_persona_summary_ui()
            self._refresh_companion_badges()
            self._refresh_momotalk_header_and_cards()
            if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                self._refresh_character_filter_list(keep_current=True)
            else:
                self._render_roster_visible(force_all=True)
            # T-12: Coalesce settings-save resets so changing provider/backend + persona/language
            # never triggers two separate reset_companion_conversation_async() / double-greet calls.
            self._on_active_persona_potentially_changed(
                "설정/커스텀 프롬프트 변경",
                suppress_reset=will_relaunch_call,
            )
            if provider_or_backend_changed:
                if new_provider != prev_provider:
                    self.log(f"🤖 [AI 엔진 변경] {AI_PROVIDER_LABELS[new_provider]} 설정이 적용되었습니다.")
                if new_backend != prev_backend:
                    b_lbl = "공식 API" if new_backend == "api" else "전용 브라우저"
                    self.log(f"🔄 [AI 연결 방식 변경] {AI_PROVIDER_SHORT_NAMES[new_provider]} {b_lbl} 모드로 전환합니다.")
                if new_backend == "api" and prev_backend == "browser":
                    self._close_browser_nonblocking()
                    if self.companion_running:
                        self._companion_session_ready = True
                        self._switch_browser_provider_nonblocking(
                            new_provider,
                            active_new_bmodel,
                            relaunch_call=True,
                        )
                    elif new_provider != prev_provider:
                        self._switch_browser_provider_nonblocking(
                            new_provider,
                            active_new_bmodel,
                            relaunch_call=False,
                        )
                else:
                    self._switch_browser_provider_nonblocking(
                        new_provider,
                        active_new_bmodel,
                        relaunch_call=bool(self.companion_running),
                    )
            elif new_backend == "browser" and (
                active_new_bmodel != prev_bmodel or new_bthink != prev_bthink
            ):
                self.gemini_mgr.browser.set_chat_model_async(active_new_bmodel, new_bthink)
            self.log("[환경 설정 적용] %LOCALAPPDATA%\\VoiceCompanionData\\config.json 저장 및 실시간 반영 완료.")

        for _prov in ("gemini", "claude", "chatgpt"):
            self._get_active_api_model(_prov)
        self._extra_api_models = self._sanitize_api_model_list(self.cfg.get("api_models", []), "gemini")
        dlg_kwargs: dict[str, Any] = {
            "on_saved": _on_saved,
            "first_run": first_run,
            "on_open_logs": self.open_status_log_window,
            "extra_api_models": self._extra_api_models,
            "extra_web_models": self._extra_web_models,
            "web_models": self._account_web_models or None,
            "on_sync_web_models": self.sync_companion_models_async,
            "app": self,
            "initial_tab": initial_tab,
            "on_reset_defaults": self.apply_reset_settings_result,
            "on_reset_browser_profile": self.perform_browser_profile_reset,
            "on_screen_vision_saved": self.apply_screen_vision_config,
        }
        try:
            dlg = _br_attr("SettingsDialog", SettingsDialog)(self.root, self.cfg, **dlg_kwargs)
        except TypeError:
            dlg_kwargs.pop("on_screen_vision_saved", None)
            try:
                dlg = _br_attr("SettingsDialog", SettingsDialog)(self.root, self.cfg, **dlg_kwargs)
            except TypeError:
                dlg_kwargs.pop("on_reset_browser_profile", None)
                dlg = _br_attr("SettingsDialog", SettingsDialog)(self.root, self.cfg, **dlg_kwargs)

        def _on_settings_destroyed(ev: Any) -> None:
            if getattr(ev, "widget", None) is not dlg or saved_flag[0] or getattr(self, "_closing", False):
                return
            try:
                cfg_p = self._get_ai_provider()
                if self.gemini_mgr.browser.provider != cfg_p:
                    self._switch_browser_provider_nonblocking(
                        cfg_p,
                        self._get_active_browser_model(cfg_p),
                        relaunch_call=False,
                    )
            except Exception:
                pass

        try:
            dlg.bind("<Destroy>", _on_settings_destroyed, add="+")
        except Exception:
            pass

    def apply_reset_settings_result(self, result: SettingsResetResult) -> None:
        """Apply a `SettingsResetResult` cleanly to all live UI variables, caches, and subsystems (preserving Fish key & Gemini login)."""
        if self.companion_running or self.running or self._call_ui_state != "idle":
            self.stop_momotalk_call()
        self.abort_current_playback()

        prev_whisper_model = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
        with self._cfg_persist_lock:
            self.cfg.clear()
            self.cfg.update(deepcopy(result.config))

        try:
            self.fish_mcp_backend.logout()
        except Exception:
            pass
        self._fish_mcp_fallback_logged = False
        self._fish_mcp_auth_warned = False
        self._fish_mcp_quota_warned = False
        self._tts_error_notice_shown = False
        self._colab_s2pro_offline_warned = False
        if getattr(self, "colab_s2pro_backend", None) is not None:
            self.colab_s2pro_backend.reset_cache()
        self._colab_drama3_offline_warned = False
        self._set_drama3_status_cache(None)
        self._clear_drama3_ref_bundle_cache()
        if getattr(self, "colab_drama3_backend", None) is not None:
            _d3_reset = getattr(self.colab_drama3_backend, "invalidate_endpoint_state", None) or getattr(
                self.colab_drama3_backend, "reset_cache", None
            )
            if callable(_d3_reset):
                try:
                    _d3_reset()
                except Exception:
                    pass
        self._sub_api_no_key_warned = False
        self._kr_fallback_warned.clear()
        self._recent_tts_jp_lines.clear()
        self._recent_tts_turn_openers.clear()
        self._sticky_ja_hits = 0
        with self._zero_shot_cache_lock:
            self._zero_shot_wav_cache.clear()

        self._extra_api_models = self._sanitize_api_model_list(self.cfg.get("api_models", []), "gemini")
        self._account_web_models = []
        self._extra_web_models = []
        self._web_account_tier = ""

        init_cid = str(self.cfg.get("selected_character_id", "Aru") or "Aru")
        if init_cid not in self.characters:
            init_cid = "Aru" if "Aru" in self.characters else next(iter(self.characters), "Aru")
        init_eid = (
            init_cid
            if init_cid in self.momotalk_entry_map
            else (self.momotalk_entries[0]["entry_id"] if self.momotalk_entries else init_cid)
        )
        self.current_char_id = init_cid
        self.current_momotalk_entry_id = init_eid

        self.school_filter_var.set("전체 학원")
        self.search_var.set("")
        self.temporary_call_var.set(bool(self.cfg.get("temporary_call_mode", False)))
        self._update_ephemeral_toggle_style()

        new_provider = normalize_ai_provider(self.cfg.get("ai_provider", "gemini"))
        self.cfg["ai_provider"] = new_provider
        self.ai_provider_var.set(new_provider)
        self._update_ai_provider_toggle_style()
        self._browser_toggle_var.set(f"🌐 {AI_PROVIDER_SHORT_NAMES[new_provider]} 화면 보기")

        pvar = str(self.cfg.get("persona_prompt_variant", "official") or "official")
        self.persona_variant_var.set(PERSONA_VARIANT_LABELS.get(pvar, PERSONA_VARIANT_LABELS["official"]))
        self.proactive_prompt_var.set(bool(self.cfg.get("proactive_prompt_append", True)))

        rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
        self.reply_language_var.set(rlang)
        self._update_reply_language_toggle_style()
        self.jp_beginner_coach_var.set(False if rlang == "ko" else bool(self.cfg.get("jp_beginner_lover_mode", False)))
        self._update_jp_coach_toggle_style()

        self.api_key_var.set(str(self.cfg.get("fish_api_key", "") or ""))
        saved_char_voice = self._get_saved_voice_id(self.current_char_id, reply_lang=rlang) or (
            "" if rlang == "ko" else str(self.cfg.get("fish_reference_id", "") or "")
        )
        self.ref_id_var.set(saved_char_voice)
        self.model_hdr_var.set(_safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free")))

        slang = str(self.cfg.get("stt_language", "auto") or "auto")
        self.stt_lang_var.set(STT_LANG_LABELS.get(slang, STT_LANG_LABELS["auto"]))
        smode = str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive")
        self.speed_mode_var.set(SPEED_MODE_LABELS.get(smode, SPEED_MODE_LABELS["expressive"]))
        self.auto_emotion_var.set(bool(self.cfg.get("auto_emotion_directing", True)))
        sboost = _safe_cfg_float(self.cfg.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
        self.boost_preset_var.set(BOOST_PRESET_LABELS[min(BOOST_PRESET_LABELS.keys(), key=lambda k: abs(k - sboost))])
        self.pause_sec_var.set(_safe_cfg_float(self.cfg.get("pause_threshold_sec", 0.33), 0.33, 0.1, 3.0))
        self.vol_var.set(_safe_cfg_float(self.cfg.get("output_volume", 1.0), 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX))

        self.companion_proactive_var.set(bool(self.cfg.get("companion_proactive_enable", True)))
        self.proactive_enable_var.set(bool(self.cfg.get("proactive_enable", True)))
        ptime = _safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0)
        self.proactive_timeout_var.set(PROACTIVE_TIMEOUT_LABELS[min(PROACTIVE_TIMEOUT_LABELS.keys(), key=lambda k: abs(k - ptime))])
        pvol = _safe_cfg_float(self.cfg.get("proactive_trigger_volume", 1.0), 1.0, 0.1, 2.0)
        self.proactive_vol_var.set(PROACTIVE_VOL_LABELS[min(PROACTIVE_VOL_LABELS.keys(), key=lambda k: abs(k - pvol))])

        sub_mode = str(self.cfg.get("subtitle_mode", "jp_kr") or "jp_kr")
        if sub_mode not in SUBTITLE_MODES:
            sub_mode = "jp_kr"
        self.subtitle_mode_var.set(sub_mode)
        self._update_subtitle_mode_buttons_style()
        self._apply_subtitle_font_size(
            _safe_cfg_int(self.cfg.get("subtitle_font_size", 11), 11, 9, 18),
            persist=False,
        )

        new_bmodel, new_bthink = split_legacy_browser_model(
            str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen"),
            str(self.cfg.get("gemini_thinking_level", "low") or "low"),
        )
        self.cfg["gemini_browser_model"] = new_bmodel
        self.cfg["gemini_thinking_level"] = new_bthink
        self.companion_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS.get(new_bthink, GEMINI_THINKING_LEVEL_LABELS["low"]))

        sub_choices = self._subtitle_choices()
        if hasattr(self, "cmb_subtitle_engine") and self.cmb_subtitle_engine is not None:
            self.cmb_subtitle_engine.configure(values=[lbl for _, lbl in sub_choices])
        self.subtitle_engine_var.set(
            resolve_subtitle_engine_label(str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline"), sub_choices)
        )
        st_code = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
        self.subtitle_thinking_var.set(GEMINI_THINKING_LEVEL_LABELS.get(st_code, GEMINI_THINKING_LEVEL_LABELS["low"]))
        self._sync_subtitle_thinking_widget()

        try:
            if hasattr(self, "mode_notebook"):
                self.mode_notebook.select(0)
        except Exception:
            pass

        self.out_choice_var.set("")
        self.mic_choice_var.set("")
        self.in_choice_var.set("")
        self.trigger_out_choice_var.set("")
        self.refresh_audio_devices(reinit_portaudio=False, log_info=False)

        self._is_tts_cache_enabled()
        self.watchdog.configure(
            enabled=bool(self.proactive_enable_var.get()),
            silence_timeout_sec=_safe_cfg_float(self.cfg.get("proactive_timeout_sec", 18.0), 18.0, 5.0, 3600.0),
        )
        self.companion_sm.configure(
            proactive_enabled=bool(self.companion_proactive_var.get()),
            min_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0),
            max_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_max_sec", 75.0), 75.0, 5.0, 3600.0),
            max_consecutive_pings=_safe_cfg_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 20),
        )
        self._sync_mic_stt_config()
        self.mic_stt.set_character_context(self.current_char)
        new_whisper_model = str(self.cfg.get("whisper_model", "auto") or "auto").strip().lower()
        if new_whisper_model != prev_whisper_model:
            self._preload_whisper_async()

        clear_steam_voice_availability_cache()
        if hasattr(self, "momotalk_assets") and self.momotalk_assets is not None:
            self.momotalk_assets.set_ba_root_hint(None)
            self._start_momotalk_assets_index_async()

        # Reset Gemini runtime target without touching BrowserProfile (login cookies preserved!)
        self.gemini_mgr.invalidate_session()
        self.gemini_mgr.browser.selected_model_code = new_bmodel
        self.gemini_mgr.browser.selected_thinking_level = new_bthink
        if not self._try_fast_set_provider_if_idle(new_provider, new_bmodel):
            self._switch_browser_provider_nonblocking(new_provider, new_bmodel, relaunch_call=False)
        if hasattr(self.gemini_mgr, "reload_selectors"):
            def _reload_sel() -> None:
                try:
                    self.gemini_mgr.reload_selectors()
                except Exception:
                    pass

            threading.Thread(target=_reload_sel, daemon=True, name="reload-selectors-reset").start()

        self._clear_subtitle_translator_context()
        self._sync_calling_quick_bar()
        self._refresh_persona_summary_ui()
        self._refresh_companion_badges()
        self._refresh_character_filter_list(keep_current=True)
        self._refresh_momotalk_header_and_cards()
        self._last_active_persona_key = self._resolve_active_persona_for_gemini()

        fish_st = "유지됨" if result.fish_api_key_preserved else "저장된 키 없음"
        gem_st = "유지됨(BrowserProfile 보존)" if result.browser_profile_exists else "유지됨(웹 로그인 기본 모드)"
        bak_part = f" | 백업: {result.backup_dir}" if result.backup_dir is not None else ""
        self.log(f"🔄 [설정 기본값 복원 완료] Fish API 키: {fish_st} | AI 브라우저 로그인 세션: {gem_st}{bak_part}")

    def perform_browser_profile_reset(self) -> tuple[bool, str]:
        """Gracefully close the AI browser and clear BrowserProfile cookies/cache without touching Fish key or memories."""
        if self.companion_running or self.running or self._call_ui_state != "idle":
            self.stop_momotalk_call()
        self.abort_current_playback()
        self._abort_active_browser_prompt()
        self.gemini_mgr.invalidate_session()
        try:
            close_thr = threading.Thread(target=self.gemini_mgr.browser.close, daemon=True, name="browser-close-reset-profile")
            close_thr.start()
            close_thr.join(timeout=3.0)
        except Exception:
            pass
        ok, msg = reset_browser_profile()
        if ok:
            self._account_web_models = []
            self._extra_web_models = []
            self._web_account_tier = ""
            with self._cfg_persist_lock:
                for k in ("web_models", "claude_web_models", "chatgpt_web_models"):
                    self.cfg[k] = []
                for k in ("web_account_tier", "claude_web_account_tier", "chatgpt_web_account_tier"):
                    self.cfg[k] = ""
                _br_attr("save_bridge_config", save_bridge_config)(self.cfg)
            self._refresh_companion_badges()
            self.log(f"🌐 [브라우저 프로필 초기화 완료] {msg}")
        else:
            self.log(f"⚠️ [브라우저 프로필 초기화 실패] {msg}")
        return ok, msg

    def reset_browser_profile_ui(self, parent: Any = None) -> tuple[bool, str] | None:
        """Confirm and clear AI dedicated BrowserProfile (Gemini/Claude/ChatGPT web cookies/cache)."""
        owner = parent if parent is not None else self.root
        confirm_msg = (
            "AI 전용 브라우저의 로그인 쿠키·캐시 폴더(BrowserProfile)를 초기화합니다.\n"
            "Cloudflare 무한 반복, 로그인 오류, 프로필 잠금 오류 해결에 효과적입니다.\n\n"
            "【유지되는 항목】\n"
            "• ✅ Fish Audio API 키 및 모든 앱 설정\n"
            "• ✅ 대화 기억 노트 및 선생님 프로필 (memory)\n"
            "• ✅ 평소 사용하시는 일반 Chrome / Edge 브라우저\n\n"
            "【초기화되는 항목】\n"
            "• 🌐 전용 브라우저 내 AI 웹 로그인 세션 (Gemini · Claude · ChatGPT)\n"
            "  (다음 통화 시 해당 AI 웹 계정에 다시 한 번 로그인하시면 됩니다.)\n\n"
            "지금 브라우저 프로필을 초기화하시겠습니까?"
        )
        if not messagebox.askyesno("🌐 브라우저 로그인 프로필 초기화", confirm_msg, parent=owner):
            return None
        ok, msg = self.perform_browser_profile_reset()
        if ok:
            messagebox.showinfo("🌐 브라우저 프로필 초기화 완료", msg, parent=owner)
        else:
            messagebox.showwarning("브라우저 프로필 초기화 실패", msg, parent=owner)
        return ok, msg

    def reset_settings_to_defaults_ui(self, parent: Any = None) -> SettingsResetResult | None:
        """Confirm and restore all user settings to defaults while preserving Fish Audio API key & AI browser login."""
        owner = parent if parent is not None else self.root
        confirm_msg = (
            "사용자 설정 오류나 버그가 발생한 경우 모든 앱 설정을 초기 기본값으로 복원합니다.\n\n"
            "【유지되는 항목】\n"
            "• ✅ Fish Audio API 키\n"
            "• ✅ AI 전용 브라우저 로그인 세션 (Gemini·Claude·ChatGPT · BrowserProfile)\n"
            "• ✅ 대화 기억 노트 및 선생님 프로필 (memory)\n\n"
            "【기본값으로 초기화되는 항목】\n"
            "• 🔁 AI 엔진(제미니 웹 기본)·모델·추론·자막·프롬프트·보이스 링크·오디오 장치·음량·선톡 타이머\n"
            "• 🔁 기타 API 키 (Gemini/Claude/OpenAI API 키, Fish MCP OAuth, Colab S2-Pro 토큰)\n"
            "• 🔁 사용자 selectors.json 편집본\n\n"
            "💾 복원 전 현재 설정은 로컬 backups 폴더에 자동 백업됩니다.\n"
            "정말 기본값으로 복원하시겠습니까?"
        )
        if not messagebox.askyesno("🔄 설정 기본값 복원", confirm_msg, parent=owner):
            return None

        live_snapshot = deepcopy(self.cfg)
        typed_fish_key = str(self._read_tk_var_safe("api_key_var", "") or "").strip()
        if typed_fish_key:
            live_snapshot["fish_api_key"] = typed_fish_key

        try:
            result = reset_settings_to_defaults(
                app_root=ROOT_DIR,
                current_cfg=live_snapshot,
                reason="manual_reset",
                preserve_fish_api_key=True,
                reset_rvc_config=True,
                reset_user_selectors=True,
            )
        except Exception as exc:
            safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            messagebox.showerror("기본값 복원 실패", safe_exc, parent=owner)
            return None

        self.apply_reset_settings_result(result)
        fish_status = "유지됨" if result.fish_api_key_preserved else "저장된 키 없음"
        gemini_status = (
            "유지됨 (BrowserProfile 보존)"
            if result.browser_profile_exists
            else "유지됨 (기본 웹 로그인 모드)"
        )
        summary_lines = [
            "설정을 기본값으로 안전하게 복원했습니다.",
            "",
            f"• Fish Audio API 키: {fish_status}",
            f"• AI 브라우저 로그인 세션: {gemini_status}",
        ]
        if result.backup_dir is not None:
            summary_lines.append(f"• 자동 백업 경로: {result.backup_dir}")
        if result.warnings:
            summary_lines.append("")
            summary_lines.append("참고: " + "; ".join(result.warnings[:3]))
        messagebox.showinfo("🔄 기본값 복원 완료", "\n".join(summary_lines), parent=owner)
        return result

    def _on_companion_proactive_toggled(self) -> None:
        self.save_settings_ui(silent=True)

    def _resolve_active_persona_for_gemini(
        self,
        *,
        include_variant_block: bool = True,
        char_data: dict[str, Any] | None = None,
        char_id: str | None = None,
        entry_id: str | None = None,
        reply_lang: str | None = None,
        variant_code: str | None = None,
    ) -> tuple[str, bool]:
        """Return (persona_prompt, use_japanese_lock).

        When `char_data` / `char_id` / `entry_id` / `reply_lang` / `variant_code` are passed (turn-worker
        snapshot), they are used verbatim so a mid-dequeue character switch can never mix two personas (T-11).
        """
        rlang = (
            ("ko" if str(reply_lang).strip().lower() == "ko" else "ja")
            if reply_lang is not None
            else self._get_reply_language()
        )
        is_ko = rlang == "ko"
        coach_on = bool(
            self._read_tk_var_safe("jp_beginner_coach_var", bool(self.cfg.get("jp_beginner_lover_mode", False)))
        ) and (not is_ko)
        if bool(self.cfg.get("use_custom_persona", False)):
            custom = str(self.cfg.get("custom_persona_prompt") or "").strip()
            if is_ko:
                return f"{custom}\n\n[답변 언어 설정: 한국어]\n반드시 자연스러운 한국어로만 대답하세요.", False
            if coach_on:
                return build_jp_beginner_lover_coach_prompt(None, custom), True
            # T-10: Japanese reply mode must keep the JP output lock / bilingual inline / JP repair active
            return custom, True
        c = char_data if isinstance(char_data, dict) and char_data else self.current_char
        if char_id:
            cur_cid = str(char_id)
        elif isinstance(char_data, dict) and char_data:
            cur_cid = str(char_data.get("id") or self.current_char_id)
        else:
            cur_cid = str(self.current_char_id)
        if variant_code is not None and str(variant_code).strip():
            vcode = str(variant_code).strip()
            if vcode not in PERSONA_VARIANT_LABELS:
                vcode = "official"
        else:
            cfg_vcode = str(self.cfg.get("persona_prompt_variant", "official") or "official")
            pvar_lbl = self._read_tk_var_safe(
                "persona_variant_var",
                PERSONA_VARIANT_LABELS.get(cfg_vcode, PERSONA_VARIANT_LABELS["official"]),
            )
            vcode = PERSONA_LABEL_TO_CODE.get(str(pvar_lbl), cfg_vcode if cfg_vcode in PERSONA_VARIANT_LABELS else "official")
        trait_prof = self.get_current_char_trait_profile(cur_cid)
        prompt, _ = resolve_voice_persona_prompt(
            c,
            vcode,
            include_enhancement=include_variant_block,
            include_dna=True,
            reply_lang=rlang,
            trait_profile=trait_prof,
        )
        eid = entry_id if entry_id is not None else getattr(self, "current_momotalk_entry_id", "")
        prompt = f"{prompt}{self._build_costume_prompt_line(cur_cid, eid, is_ko=is_ko)}"
        alt_voice_rule = build_alt_voice_prompt_block(c, reply_lang=rlang)
        if is_ko:
            prompt = f"[답변 언어 설정: 한국어]\n{prompt}" if prompt else "[답변 언어 설정: 한국어]"
            if alt_voice_rule:
                prompt = f"{prompt}\n\n{alt_voice_rule}"
            return prompt, False
        if coach_on:
            prompt = build_jp_beginner_lover_coach_prompt(c, prompt)
        if alt_voice_rule:
            prompt = f"{prompt}\n\n{alt_voice_rule}"
        return prompt, True

    def _build_costume_prompt_line(self, base_cid: str, entry_id: str | None, *, is_ko: bool) -> str:
        """Return the MomoTalk costume/status prompt line for `entry_id` (only when it belongs to `base_cid`)."""
        ent = getattr(self, "momotalk_entry_map", {}).get(entry_id or "")
        if ent is None or ent.get("base_cid") != base_cid or not ent.get("costume_label_kr"):
            return ""
        costume_kr = str(ent["costume_label_kr"]).strip()
        if is_ko:
            costume_line = f"\n\n【의상·모모톡 상태】\n- 현재 의상: {ent.get('name_kr', '')} ({costume_kr})"
            status_kr = str(ent.get("status_message_kr") or "").strip()
            if status_kr:
                costume_line += f"\n- 현재 모모톡 한마디: \"{status_kr}\""
            return costume_line
        costume_line = f"\n\n【衣装・モモトーク状態】\n・現在の衣装：{ent.get('name_kr', '')}（{costume_kr}）"
        if ent.get("status_message_jp"):
            costume_line += f"\n・現在のモモトーク一言：「{ent['status_message_jp']}」"
        elif ent.get("status_message_kr"):
            costume_line += f"\n・現在のモモトーク一言：「{ent['status_message_kr']}」"
        return costume_line

    def _on_active_persona_potentially_changed(
        self,
        reason_kr: str,
        *,
        suppress_reset: bool = False,
    ) -> None:
        """Sync character mic STT hints and open a fresh Gemini chat when active persona changes."""
        self.mic_stt.set_character_context(self.current_char)
        new_key = self._resolve_active_persona_for_gemini()
        if new_key == getattr(self, "_last_active_persona_key", None):
            return
        self._last_active_persona_key = new_key
        if not getattr(self, "_ui_boot_complete", False):
            return
        if self.companion_running and self._companion_session_ready and (not suppress_reset):
            cur_short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
            self.log(f"🔄 [{reason_kr}] 이전 대화 기록과 섞이지 않도록 새 {cur_short} 채팅방을 열고 첫인사를 다시 시작합니다.")
            self.reset_companion_conversation_async()
        elif self.companion_running:
            # Character/variant/language changed while browser boot/login is in progress or while a coalesced
            # provider/backend relaunch is about to reset the session: sync memory session & context immediately
            # so Turn 1 never leaks the old student's memories and we never double-reset (T-12).
            self._clear_subtitle_translator_context()
            self.gemini_mgr.invalidate_session()
            cur_base_cid, cur_track = self._get_active_memory_key()
            cur_rlang = self._get_reply_language()
            cur_vcode = (
                "custom"
                if bool(self.cfg.get("use_custom_persona", False))
                else PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
            )
            with self._active_memory_session_lock:
                active_sess = dict(self._active_memory_session) if self._active_memory_session else None
            if (not active_sess) or (
                active_sess.get("base_cid") != cur_base_cid
                or active_sess.get("track") != cur_track
                or active_sess.get("persona_variant") != cur_vcode
                or active_sess.get("reply_language") != cur_rlang
            ):
                self._finalize_active_memory_session(run_summary=True)
                self._start_active_memory_session()
        else:
            self.gemini_mgr.invalidate_session()

    def _set_barge_in_duck(self, active: bool) -> None:
        self._barge_in_ducking = bool(active)

    def _is_companion_mic_allowed(self) -> bool:
        return bool(
            self.companion_running
            and self._companion_session_ready
            and not self._companion_mic_error
            and self._call_ui_state != "calling"
        )

    @staticmethod
    def _normalize_echo_text(text: str) -> str:
        return _ECHO_NORM_RE.sub("", text or "").lower()

    def _is_speaker_echo(self, text: str) -> bool:
        if not self.mic_stt.last_utterance_during_playback:
            return False
        if self._get_reply_language() != "ko" and _HANGUL_RE.search(text or ""):
            return False
        norm_in = self._normalize_echo_text(text)
        if len(norm_in) < 2:
            return False
        recent_lines = list(self._recent_tts_jp_lines)[-4:]
        if not recent_lines:
            return False
        norm_lines = [self._normalize_echo_text(ln) for ln in recent_lines]
        norm_lines = [ln for ln in norm_lines if ln]
        if not norm_lines:
            return False
        # Short 2-3 char replies (e.g. "はい", "うん", "大丈夫") are frequent real user answers;
        # only classify as echo if they match an entire recent short AI clause, not an arbitrary substring.
        if len(norm_in) < 4:
            return any(norm_in == ln for ln in norm_lines)
        recent_blob = "".join(norm_lines)
        return bool(recent_blob and norm_in in recent_blob)

    def _on_companion_mic_onset(self) -> None:
        if self.companion_sm.on_mic_voice_start(time.monotonic()):
            self.log("🎙️ [음성 감지] 사용자 발화 시작 → 무음 선톡 타이머 0초 초기화 (LISTENING)")

    def _on_companion_mic_empty(self) -> None:
        self.companion_sm.on_stt_empty(time.monotonic())

    def _on_companion_mic_transcribed(self, text: str) -> None:
        if not self.companion_running:
            return
        clean = (text or "").strip()
        if not clean:
            self.companion_sm.on_stt_empty(time.monotonic())
            return
        if self._is_speaker_echo(clean):
            self.log(f"[에코 필터] 캐릭터 음성 되울림으로 판단해 무시했습니다: {clean}")
            self.companion_sm.on_stt_empty(time.monotonic())
            return

        now = time.monotonic()
        with self.companion_sm._lock:
            cur_state = self.companion_sm.state
            pre_state = self.companion_sm._pre_listen_state
        pb_busy = now < (self._active_audio_playing_until + 0.25)
        sl_reading_active = bool(
            getattr(self, "_is_study_library_reading_active", lambda: False)()
        )
        interrupted_unspoken_fragment = ""
        if (
            cur_state in (CompanionState.SPEAKING, CompanionState.THINKING)
            or pre_state in (CompanionState.SPEAKING, CompanionState.THINKING)
            or pb_busy
            or sl_reading_active
        ):
            if sl_reading_active:
                pause_fn = getattr(self, "_pause_study_library_for_barge_in", None)
                if callable(pause_fn):
                    pause_fn()
            with self._turn_interrupt_lock:
                self._active_turn_interrupt.set()
                self.abort_current_playback()
                self._active_audio_playing_until = 0.0
                self._barge_in_ducking = False
                if (not sl_reading_active) and (not pb_busy):
                    prev_unspoken = getattr(self, "_inflight_unspoken_user_turn", None)
                    self._inflight_unspoken_user_turn = None
                    if (
                        isinstance(prev_unspoken, tuple)
                        and len(prev_unspoken) == 2
                        and isinstance(prev_unspoken[0], str)
                        and (now - float(prev_unspoken[1])) <= 12.0
                    ):
                        prev_txt = prev_unspoken[0].strip()
                        if prev_txt and prev_txt != clean and (len(prev_txt) + len(clean) + 1) <= 320:
                            interrupted_unspoken_fragment = prev_txt
                else:
                    self._inflight_unspoken_user_turn = None
            self._abort_active_browser_prompt()
            if sl_reading_active:
                self.log(f"📚🎙️ [낭독 중 끼어들기] 책갈피 저장 및 일시정지 후 질문 즉시 전송: {clean}")
            elif interrupted_unspoken_fragment:
                self.log(
                    f"🔗 [이어말하기 병합] 직전 미응답 발화와 합쳐 전송합니다: {interrupted_unspoken_fragment} + {clean}"
                )
            else:
                self.log(f"🎙️ [끼어들기 반영] 캐릭터 발화·생성 중단 후 새 발화 즉시 전송: {clean}")

        merged = ""
        enqueued = False
        with self._turn_interrupt_lock:
            confirmed = self.companion_sm.on_user_speech_confirmed(now)
            if confirmed:
                confirmed_seq = self.companion_sm.current_turn_seq
                pending_users: list[str] = []
                if interrupted_unspoken_fragment:
                    pending_users.append(interrupted_unspoken_fragment)
                while True:
                    try:
                        q_kind, q_payload = self._companion_turn_queue.get_nowait()
                        if q_kind == "user" and str(q_payload).strip():
                            pending_users.append(str(q_payload).strip())
                    except queue.Empty:
                        break
                merged = " ".join([*pending_users, clean]).strip()
                enqueued = self._enqueue_companion_turn("user", merged, revert_turn_seq=confirmed_seq)
        if confirmed:
            if enqueued:
                if self._momotalk_char_activated and self._call_ui_state == "connected":
                    def _append_sensei_sub(txt_u: str = clean) -> None:
                        self._subtitle_seq += 1
                        self._append_subtitle_entry_fast(
                            SubtitleEntry(
                                entry_id=self._subtitle_seq,
                                char_id="__sensei__",
                                char_name_kr="선생님",
                                char_name_jp="先生",
                                jp_text=txt_u,
                                kr_text=txt_u,
                                is_turn_start=True,
                            )
                        )

                    self._schedule_ui(_append_sensei_sub)
                self._record_memory_turn(
                    role="user",
                    jp_text=merged,
                    kr_text=merged,
                    raw_stt=merged,
                )
                if self._screen_watcher is not None:
                    try:
                        self._screen_watcher.mark_turn_activity()
                    except Exception:
                        pass
            else:
                self.log("[안내] 새 발화를 대기열에 추가할 수 없습니다.")

    def _on_companion_mic_meter(self, rms: float, peak: float, is_speaking: bool) -> None:
        if bool(getattr(self, "running", False)) and not bool(getattr(self, "companion_running", False)):
            return
        rms_val = float(rms) if (isinstance(rms, (int, float)) and math.isfinite(rms)) else 0.0
        peak_val = float(peak) if (isinstance(peak, (int, float)) and math.isfinite(peak)) else 0.0
        rms_val = max(0.0, rms_val)
        peak_val = max(0.0, peak_val)
        speaking = bool(is_speaking)

        now = time.monotonic()
        tts_playing = now < (float(getattr(self, "_active_audio_playing_until", 0.0) or 0.0) + 0.25)
        last_audio = float(getattr(self, "_mic_meter_last_audio_mono", 0.0) or 0.0)
        if speaking or rms_val >= 0.0005 or tts_playing or last_audio <= 0.0:
            self._mic_meter_last_audio_mono = now
            silent_for = 0.0
        else:
            silent_for = max(0.0, now - last_audio)

        norm = min(1.0, max(math.sqrt(rms_val / 0.08), peak_val * 1.4))
        bar_px = int(round(norm * 94))

        if speaking:
            state_code = "speaking"
            label_text = "🎤 음성 감지 중! (말하는 중)"
            text_fg = "#4ADE80"
            bar_fill = "#22C55E"
            bar_px = max(24, bar_px)
        elif rms_val >= 0.002:
            state_code = "live"
            label_text = "🎤 입력 감지됨 (대기)"
            text_fg = "#38BDF8"
            bar_fill = "#38BDF8"
            bar_px = max(8, bar_px)
        elif rms_val < 0.0005 and (not tts_playing) and silent_for >= 8.0:
            state_code = "dead_silence"
            label_text = "🔇 마이크 무음 (장치/음소거 확인)"
            text_fg = "#FBBF24"
            bar_fill = "#F59E0B"
            bar_px = 0
        else:
            state_code = "idle"
            label_text = "🎤 마이크 대기 중"
            text_fg = "#94A3B8"
            bar_fill = "#64748B"

        prev_state = str(getattr(self, "_mic_meter_last_visual_state", "") or "")
        last_ui = float(getattr(self, "_mic_meter_last_ui_mono", 0.0) or 0.0)
        prev_bar = int(getattr(self, "_mic_meter_last_bar_px", -1))
        state_changed = state_code != prev_state
        if not state_changed:
            if (now - last_ui) < 0.070:
                return
            if bar_px == prev_bar and label_text == self._last_companion_meter:
                return

        self._mic_meter_last_ui_mono = now
        self._mic_meter_last_visual_state = state_code
        self._mic_meter_last_bar_px = bar_px
        self._last_companion_meter = label_text

        def _apply_mic_ui(px=bar_px, fill=bar_fill, fg=text_fg, txt=label_text) -> None:
            if bool(getattr(self, "running", False)) and not bool(getattr(self, "companion_running", False)):
                return
            self._set_live_mic_bar_visual(px, fill, text_fg=fg, text=txt)

        self._schedule_ui(_apply_mic_ui)

    def _on_companion_mic_error(self, msg: str) -> None:
        self._companion_mic_error = msg
        self.log(f"[마이크 오류] {msg}")
        self._schedule_ui(
            lambda m=msg: (
                self.companion_state_var.set(f"⚠️ {m}"),
                self.lbl_companion_state.config(fg="#dc2626"),
            )
        )

    def _build_mic_fallback_candidates(self, primary_lbl: str) -> list[tuple[int | None, int, str]]:
        """Build ordered microphone fallback list across MME -> DirectSound -> WASAPI -> OS default."""
        candidates: list[tuple[int | None, int, str]] = []
        seen_idx: set[int | None] = set()
        target_key = _norm_dev_key(primary_lbl)

        def _api_rank(lbl: str) -> int:
            low = lbl.lower()
            if "mme" in low:
                return 0
            if "directsound" in low:
                return 1
            if "wasapi" in low:
                return 2
            return 3

        same_dev = [
            (idx, sr, lbl)
            for idx, lbl, sr in self.inputs
            if "wdm-ks" not in lbl.lower()
            and not is_virtual_loopback_mic_label(lbl)
            and _norm_dev_key(lbl) == target_key
        ]
        same_dev.sort(key=lambda item: (_api_rank(item[2]), item[0]))
        for idx, sr, lbl in same_dev:
            if idx not in seen_idx:
                seen_idx.add(idx)
                candidates.append((idx, int(sr), lbl))

        for lbl in self.mic_inputs:
            if is_virtual_loopback_mic_label(lbl):
                continue
            if lbl in self.in_map:
                idx, sr = self.in_map[lbl]
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    candidates.append((idx, int(sr), lbl))

        candidates.append((None, 44100, "Windows 기본 마이크"))
        return candidates

    def toggle_gemini_browser_window(
        self,
        provider_override: str | None = None,
        *,
        force_visible: bool | None = None,
    ) -> None:
        provider = normalize_ai_provider(provider_override or self._get_ai_provider())
        short = AI_PROVIDER_SHORT_NAMES[provider]
        is_active_app_provider = provider == self._get_ai_provider()

        def _worker() -> None:
            # Lock-free fast path: when browser is already running for this provider,
            # show/toggle HWND visibility directly without acquiring _io_lock via set_provider().
            if self._is_browser_provider_active(provider):
                new_vis = bool(force_visible) if force_visible is not None else (not self.gemini_mgr.browser.window_visible)
                self.gemini_mgr.browser.set_window_visible(new_vis)
                lbl = f"🌐 {short} 화면 숨기기" if new_vis else f"🌐 {short} 화면 보기"
                if is_active_app_provider:
                    self._schedule_ui(lambda l=lbl: self._browser_toggle_var.set(l))
                self.log(f"[전용 브라우저] {short} 창 {'표시' if new_vis else '백그라운드 숨김'} 전환 완료.")
                return

            if not self._is_browser_provider_active(provider):
                self._abort_active_browser_prompt()
                self.gemini_mgr.set_provider(provider, browser_model=self._get_active_browser_model(provider))
            if self.gemini_mgr.browser.is_running():
                new_vis = bool(force_visible) if force_visible is not None else (not self.gemini_mgr.browser.window_visible)
                self.gemini_mgr.browser.set_window_visible(new_vis)
                lbl = f"🌐 {short} 화면 숨기기" if new_vis else f"🌐 {short} 화면 보기"
                if is_active_app_provider:
                    self._schedule_ui(lambda l=lbl: self._browser_toggle_var.set(l))
                self.log(f"[전용 브라우저] {short} 창 {'표시' if new_vis else '백그라운드 숨김'} 전환 완료.")
            else:
                site_url = {"gemini": "gemini.google.com", "claude": "claude.ai", "chatgpt": "chatgpt.com"}[provider]
                self.log(f"[전용 브라우저] {site_url} 세션을 여는 중입니다...")
                ok, reason = self._ensure_browser_ready_and_check_login(show_if_ready=True)
                if ok:
                    if is_active_app_provider:
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                    self.log(f"[전용 브라우저] {short} 로그인 세션 확인 완료 (표시 상태).")
                    if not self.companion_running:
                        self._discover_web_models_async(provider=provider)
                elif reason == "CHALLENGE_REQUIRED":
                    if is_active_app_provider:
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                    self.log(f"[{short} 보안 확인 필요] 열린 브라우저 창에서 Cloudflare 사람 확인을 완료한 뒤 [✅ 확인 완료]를 눌러 주세요.")
                elif reason == "LOGIN_REQUIRED":
                    if is_active_app_provider:
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                    self.log(f"[{short} 로그인 필요] 열린 브라우저 창에서 로그인 후 [✅ 로그인 완료 확인]을 눌러 주세요.")
                elif reason not in ("CANCELLED", "ABORTED"):
                    safe_r = _redact_secrets(str(reason), extra_secrets=self._active_secret_values())
                    self.log(f"[전용 브라우저 오류] {safe_r}")

        threading.Thread(target=_worker, daemon=True, name="toggle-browser-win").start()

    def confirm_browser_login_async(self, provider_override: str | None = None) -> None:
        provider = normalize_ai_provider(provider_override or self._get_ai_provider())
        short = AI_PROVIDER_SHORT_NAMES[provider]
        is_active_app_provider = provider == self._get_ai_provider()

        with self._login_confirm_lock:
            if self._login_confirm_inflight:
                self.log(f"[로그인 확인] 이미 {short} 로그인 검증이 진행 중입니다. 잠시만 기다려 주세요.")
                return
            self._login_confirm_inflight = True

        session_id = self._companion_session_id
        was_companion_running = bool(self.companion_running)
        session_cancel_ev = self._companion_cancel_event if was_companion_running else None
        if was_companion_running and is_active_app_provider and self._call_ui_state == "calling":
            self._schedule_ui(
                lambda sid=session_id, s=short: self._set_calling_stage(
                    f"🔄 {s} 로그인/보안 상태를 확인하는 중...",
                    fg="#FDE68A",
                    session_id=sid,
                )
            )

        def _worker() -> None:
            try:
                self.log(f"[로그인 확인] {short} 로그인 세션을 검증하고 백그라운드로 전환합니다...")
                # Cancel any in-flight turn & abort active browser prompt BEFORE acquiring _io_lock
                if self.companion_running and is_active_app_provider:
                    self._cancel_active_companion_turn(drain_queue=True, abort_browser=True)
                else:
                    self._abort_active_browser_prompt()

                if self._closing:
                    return
                if was_companion_running and (
                    (not self.companion_running)
                    or session_id != self._companion_session_id
                    or (session_cancel_ev is not None and session_cancel_ev.is_set())
                ):
                    self.log(f"[로그인 확인 중단] 통화가 종료되어 {short} 브라우저 재시작을 취소했습니다.")
                    return

                self.gemini_mgr.set_provider(provider, browser_model=self._get_active_browser_model(provider))
                if was_companion_running and (
                    (not self.companion_running)
                    or session_id != self._companion_session_id
                    or (session_cancel_ev is not None and session_cancel_ev.is_set())
                ):
                    self.log(f"[로그인 확인 중단] 통화가 종료되어 {short} 브라우저 재시작을 취소했습니다.")
                    return
                complete_fn = (
                    self.gemini_mgr.complete_interactive_login
                    if hasattr(self.gemini_mgr, "complete_interactive_login")
                    else self.gemini_mgr.browser.complete_interactive_login
                )
                try:
                    ok, reason = complete_fn(cancel_event=session_cancel_ev)
                except TypeError:
                    ok, reason = complete_fn()
                if self._closing:
                    return

                if ok:
                    if is_active_app_provider:
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 보기"))
                    self.log("[로그인 완료] 세션이 %LOCALAPPDATA%\\VoiceCompanionData\\BrowserProfile 에 안전하게 저장되었습니다!")
                    if was_companion_running:
                        if (
                            self.companion_running
                            and session_id == self._companion_session_id
                            and self._get_ai_provider() == provider
                        ):
                            self._schedule_ui(lambda: self._set_calling_login_required(False))
                            self._schedule_ui(self._clear_calling_error)
                            self._companion_session_ready = True
                            if self._call_ui_state == "calling":
                                try:
                                    self._refresh_active_call_memory_context(max_recent_turns=6)
                                except Exception:
                                    self._push_memory_context_to_connector(
                                        str(getattr(self, "_active_call_memory_context", "") or "")
                                    )
                                self._calling_prime_started_mono = time.monotonic()
                                self._calling_delay_hint_shown = False
                                self._schedule_ui(
                                    lambda sid=session_id, s=short: self._set_calling_stage(
                                        f"🧠 {s} 첫인사 응답 기다리는 중...",
                                        session_id=sid,
                                    )
                                )
                                self._ringback_state.resume()
                                with self._turn_interrupt_lock:
                                    self._drain_companion_turn_queue()
                                    self.companion_sm.on_opening_greeting_started(time.monotonic())
                                    prime_seq = self.companion_sm.current_turn_seq
                                    self._enqueue_companion_turn("prime", "", revert_turn_seq=prime_seq)
                            else:
                                # T-08: Refresh & push latest memory context (including mid-call turns/checkpoints)
                                # before invalidating so the next turn re-primes with up-to-date memory.
                                try:
                                    self._refresh_active_call_memory_context(max_recent_turns=6)
                                except Exception:
                                    self._push_memory_context_to_connector(
                                        str(getattr(self, "_active_call_memory_context", "") or "")
                                    )
                                self.gemini_mgr.invalidate_session()
                                self.log(f"✅ [{short} 복구 완료] 브라우저 세션이 복구되었습니다. 계속 대화하실 수 있습니다.")
                        else:
                            self.log(f"[로그인 완료] 통화가 이미 종료되어 {short} 첫인사를 생략하고 세션을 보관했습니다.")
                    else:
                        self._schedule_ui(lambda: self._set_calling_login_required(False))
                        if not self.companion_running:
                            self._discover_web_models_async(provider=provider)
                elif reason not in ("CANCELLED", "ABORTED"):
                    safe_reason = _redact_secrets(str(reason), extra_secrets=self._active_secret_values())
                    is_challenge = reason == "CHALLENGE_REQUIRED" or "challenge" in safe_reason.lower()
                    if (
                        was_companion_running
                        and self.companion_running
                        and session_id == self._companion_session_id
                        and self._get_ai_provider() == provider
                    ):
                        self.gemini_mgr.browser.set_window_visible(True)
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                        self._schedule_ui(
                            lambda sid=session_id, pr=provider, k=("challenge" if is_challenge else "login"): self._enter_auth_recovery_ui(
                                sid,
                                pr,
                                kind=k,
                            )
                        )
                    if is_challenge:
                        self.log(
                            f"[보안 확인 미완료] 아직 {short} 보안 확인(Cloudflare) 화면입니다 ({safe_reason}). 브라우저 창에서 사람 확인을 마친 뒤 다시 눌러 주세요."
                        )
                    else:
                        self.log(
                            f"[로그인 미완료] 아직 {short} 로그인 화면입니다 ({safe_reason}). 브라우저 창에서 로그인을 마친 뒤 다시 눌러 주세요."
                        )
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                self.log(f"[로그인 확인 오류] {safe_exc}")
            finally:
                with self._login_confirm_lock:
                    self._login_confirm_inflight = False

        threading.Thread(target=_worker, daemon=True, name="confirm-browser-login").start()

    def _drain_companion_turn_queue(self) -> None:
        while not self._companion_turn_queue.empty():
            try:
                self._companion_turn_queue.get_nowait()
            except queue.Empty:
                break

    def _enqueue_companion_turn(
        self,
        kind: str,
        payload: Any,
        *,
        revert_turn_seq: int | None = None,
    ) -> bool:
        try:
            self._companion_turn_queue.put_nowait((kind, payload))
            self._companion_turn_wakeup.set()
            return True
        except queue.Full:
            if revert_turn_seq is not None:
                try:
                    self.companion_sm.on_turn_finished(
                        time.monotonic(),
                        expected_turn_seq=revert_turn_seq,
                    )
                except Exception:
                    pass
            return False

    def reset_companion_conversation_async(self) -> None:
        provider = self._get_ai_provider()
        backend = str(self.cfg.get("gemini_backend", "browser"))
        self._clear_subtitle_translator_context()
        if not self.companion_running:
            self.gemini_mgr.invalidate_session()
            self._abort_active_browser_prompt()
            threading.Thread(
                target=lambda b=backend, p=provider: self.gemini_mgr.reset_conversation(b, provider=p),
                daemon=True,
                name="gemini-reset-chat",
            ).start()
            self.log("[이번 통화 새 주제로] 저장된 장기 기억은 유지한 채 다음 시작 시 새 채팅방에서 시작합니다.")
            return
        self._cancel_active_companion_turn(drain_queue=True, abort_browser=True)
        self._recent_tts_jp_lines.clear()
        self._recent_tts_turn_openers.clear()
        self.gemini_mgr.invalidate_session()
        cur_base_cid, cur_track = self._get_active_memory_key()
        cur_rlang = self._get_reply_language()
        cur_vcode = (
            "custom"
            if bool(self.cfg.get("use_custom_persona", False))
            else PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
        )
        with self._active_memory_session_lock:
            active_sess = dict(self._active_memory_session) if self._active_memory_session else None
        if active_sess and (
            active_sess.get("base_cid") != cur_base_cid
            or active_sess.get("track") != cur_track
            or active_sess.get("persona_variant") != cur_vcode
            or active_sess.get("reply_language") != cur_rlang
        ):
            self._finalize_active_memory_session(run_summary=True)
            self._start_active_memory_session()
        elif not bool(self.temporary_call_var.get()):
            exclude_sid = str(active_sess.get("session_id") or "") if active_sess else ""
            mem_ctx, _ = _call_build_memory_context_block(
                self.memory_mgr,
                base_cid=cur_base_cid,
                track=cur_track,
                char_data=None if cur_base_cid == "__custom__" else self.current_char,
                current_variant=cur_vcode,
                reply_lang=cur_rlang,
                exclude_session_id=exclude_sid,
            )
            self._active_call_memory_context = mem_ctx
            self._push_memory_context_to_connector(mem_ctx)
        if backend == "api":
            self.gemini_mgr.reset_conversation(backend, provider=provider)
        self.log("🔄 [이번 통화 새 주제로] 저장된 장기 기억은 유지한 채 현재 통화만 새 화제로 다시 시작합니다.")
        with self._turn_interrupt_lock:
            self.companion_sm.on_opening_greeting_started(time.monotonic())
            prime_seq = self.companion_sm.current_turn_seq
            self._enqueue_companion_turn("prime", "", revert_turn_seq=prime_seq)

    def retry_companion_call_async(self) -> None:
        """Retry connecting / greeting from the calling error state without losing the active call session."""
        if not self.companion_running:
            self.start_momotalk_call()
            return
        if self._call_ui_state != "calling":
            self.reset_companion_conversation_async()
            return
        session_id = self._companion_session_id
        cancel_ev = self._companion_cancel_event
        provider = self._get_ai_provider()
        short = AI_PROVIDER_SHORT_NAMES[provider]
        backend = str(self.cfg.get("gemini_backend", "browser"))

        self._clear_calling_error()
        self._set_calling_login_required(False)
        self._calling_delay_hint_shown = False
        self._cancel_active_companion_turn(drain_queue=True, abort_browser=True)
        self.gemini_mgr.invalidate_session()
        self._ringback_state.start()

        if backend == "browser" and not self._companion_session_ready:
            self._calling_prime_started_mono = 0.0
            self._set_calling_stage(f"🌐 {short} 전용 브라우저 다시 연결 중...", session_id=session_id)
            self._launch_companion_boot_thread(
                session_id=session_id,
                cancel_ev=cancel_ev,
                provider=provider,
                backend=backend,
            )
            return

        if backend == "api":
            self.gemini_mgr.reset_conversation(backend, provider=provider)
        self._calling_prime_started_mono = time.monotonic()
        self._set_calling_stage(
            f"🧠 {short} 첫인사 응답 다시 기다리는 중..." if backend == "browser" else f"⚡ {short} API 첫인사 응답 다시 기다리는 중...",
            session_id=session_id,
        )
        self.log(f"🔄 [{short} 다시 시도] 첫인사 연결을 다시 시도합니다...")
        with self._turn_interrupt_lock:
            self.companion_sm.on_opening_greeting_started(time.monotonic())
            prime_seq = self.companion_sm.current_turn_seq
            self._enqueue_companion_turn("prime", "", revert_turn_seq=prime_seq)

    def _launch_companion_boot_thread(
        self,
        *,
        session_id: int,
        cancel_ev: threading.Event,
        provider: str,
        backend: str,
    ) -> None:
        short = AI_PROVIDER_SHORT_NAMES[provider]

        def _boot_gemini() -> None:
            if self._closing or (not self.companion_running) or session_id != self._companion_session_id or cancel_ev.is_set():
                return
            if backend == "browser":
                self.log(f"[모드 1 시작] 전용 브라우저 {short} 세션을 준비 중입니다...")
                self._schedule_ui(
                    lambda sid=session_id, s=short: self._set_calling_stage(
                        f"🌐 {s} 전용 브라우저 준비 중...",
                        session_id=sid,
                    )
                )
                try:
                    self.gemini_mgr.set_provider(provider, browser_model=self._get_active_browser_model(provider))
                except Exception as exc:
                    if session_id != self._companion_session_id or cancel_ev.is_set() or not self.companion_running:
                        return
                    safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                    self.log(f"[{short} 브라우저 오류] {safe_exc}")
                    self._ringback_state.stop()
                    self._schedule_ui(
                        lambda sid=session_id, pr=provider, d=safe_exc: self._enter_calling_error_ui(
                            sid,
                            pr,
                            backend="browser",
                            title=f"⚠️ {AI_PROVIDER_SHORT_NAMES[pr]} 브라우저 시작 실패",
                            detail=d,
                        )
                    )
                    return

                if self._closing or (not self.companion_running) or session_id != self._companion_session_id or cancel_ev.is_set():
                    return

                ok, reason = self._ensure_browser_ready_and_check_login(
                    show_if_ready=False,
                    cancel_event=cancel_ev,
                )
                if self._closing or (not self.companion_running) or session_id != self._companion_session_id or cancel_ev.is_set():
                    return
                if not ok:
                    if reason in ("CANCELLED", "ABORTED"):
                        return
                    if reason in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                        auth_kind = "challenge" if reason == "CHALLENGE_REQUIRED" else "login"
                        self._ringback_state.pause()
                        self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                        self._schedule_ui(
                            lambda sid=session_id, pr=provider, k=auth_kind: self._enter_auth_recovery_ui(
                                sid,
                                pr,
                                kind=k,
                            )
                        )
                        if auth_kind == "challenge":
                            self.log(
                                f"🛡️ [{short} 보안 확인 안내] 열린 브라우저 창에서 Cloudflare 사람 확인을 완료한 뒤 [✅ 확인 완료] 버튼을 눌러 주세요!"
                            )
                        else:
                            self.log(
                                f"🔑 [{short} 로그인 안내] 열린 브라우저 창에서 {short} 로그인을 완료한 뒤 [✅ 로그인 확인] 버튼을 눌러 주세요!"
                            )
                    else:
                        safe_reason = _redact_secrets(str(reason), extra_secrets=self._active_secret_values())
                        self.log(f"[{short} 브라우저 오류] {safe_reason}")
                        self._ringback_state.stop()
                        self._schedule_ui(
                            lambda sid=session_id, pr=provider, d=safe_reason: self._enter_calling_error_ui(
                                sid,
                                pr,
                                backend="browser",
                                title=f"⚠️ {AI_PROVIDER_SHORT_NAMES[pr]} 브라우저 연결 실패",
                                detail=d,
                            )
                        )
                    return
                self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 보기"))
                self._schedule_ui(lambda: self._set_calling_login_required(False))

            if (
                (not self._closing)
                and self.companion_running
                and session_id == self._companion_session_id
                and (not cancel_ev.is_set())
            ):
                self._companion_session_ready = True
                self._calling_prime_started_mono = time.monotonic()
                self._calling_delay_hint_shown = False
                self._schedule_ui(
                    lambda sid=session_id, s=short, b=backend: self._set_calling_stage(
                        f"🧠 {s} 첫인사 응답 기다리는 중..." if b == "browser" else f"⚡ {s} API 첫인사 응답 기다리는 중...",
                        session_id=sid,
                    )
                )
                self._schedule_pending_memory_recovery_async()
                with self._turn_interrupt_lock:
                    self._drain_companion_turn_queue()
                    self.companion_sm.on_opening_greeting_started(time.monotonic())
                    prime_seq = self.companion_sm.current_turn_seq
                    self._enqueue_companion_turn("prime", "", revert_turn_seq=prime_seq)

        threading.Thread(target=_boot_gemini, daemon=True, name=f"boot-companion-{session_id}").start()

    def trigger_manual_companion_ping_async(self) -> None:
        if not self.companion_running:
            messagebox.showinfo("모드 1 대기 중", "먼저 [▶️ AI 보이스 대화 시작]을 눌러 대화를 시작해 주세요.")
            return
        short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
        with self._turn_interrupt_lock:
            triggered = self.companion_sm.trigger_manual_ping(time.monotonic())
            if triggered:
                ping_seq = self.companion_sm.current_turn_seq
                enqueued = self._enqueue_companion_turn("ping", IDLE_PING_TOKEN, revert_turn_seq=ping_seq)
            else:
                enqueued = False
        if triggered:
            if enqueued:
                self.log(f"💬 [수동 선톡 테스트] {short}에게 '[IDLE_PING]'을 전송합니다!")
            else:
                self.log("[수동 선톡 대기] 대화 대기열이 가득 차 있어 잠시 후 다시 시도해 주세요.")
        else:
            st = self.companion_sm.get_status().kr_label
            self.log(f"[수동 선톡 대기] 현재 상태({st})가 완료된 후 다시 시도해 주세요.")

    def toggle_companion_mode(self) -> None:
        if self.companion_running:
            stop_sl = getattr(self, "study_library_stop_reading", None)
            if callable(stop_sl):
                try:
                    stop_sl(save_bookmark=True)
                except Exception:
                    pass
            stop_short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
            with self._companion_session_lock:
                self._companion_session_id += 1
                self._audio_session_id += 1
            self.companion_running = False
            self._companion_session_ready = False
            self._companion_mic_error = ""
            self._companion_cancel_event.set()
            with self._turn_interrupt_lock:
                self._active_turn_interrupt.set()
                self._drain_companion_turn_queue()
            self._companion_turn_wakeup.set()
            self._abort_active_browser_prompt()
            self._barge_in_ducking = False
            self._recent_tts_jp_lines.clear()
            self._recent_tts_turn_openers.clear()
            self._clear_subtitle_translator_context()
            clear_sv_cache = getattr(self, "_clear_sv_frame_cache", None)
            if callable(clear_sv_cache):
                clear_sv_cache()
            self.mic_stt.stop()
            self.companion_sm.stop_session()
            self.gemini_mgr.invalidate_session()
            self.abort_current_playback()
            self._finalize_active_memory_session(run_summary=not self._closing)
            if self.tts_executor is not None:
                try:
                    self.tts_executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                self.tts_executor = None
            self.btn_companion_toggle.config(text="▶️ AI 보이스 대화 시작", bg="#16a34a")
            self.companion_state_var.set("⚪ 중지됨")
            self._mic_meter_last_audio_mono = 0.0
            self._mic_meter_last_visual_state = ""
            self._mic_meter_last_bar_px = -1
            self._mic_meter_active_device_label = ""
            self._last_companion_meter = "🎤 마이크 중지됨"
            self._set_live_mic_bar_visual(0, "#64748B", text_fg="#94A3B8", text="🎤 마이크 중지됨")
            self.log(f"[모드 1 중지] PC 마이크 + {stop_short} 보이스 대화를 종료했습니다.")
            return

        self.running = False

        self.refresh_audio_devices(reinit_portaudio=True, log_info=False)
        self.save_settings_ui(silent=True)

        if not self._has_fish_tts_credentials():
            messagebox.showwarning(
                "Fish Audio 인증 필요",
                "먼저 ⚙️ 설정 창에서 Fish Audio API Key를 입력하거나 공식 MCP 웹 크레딧(OAuth)에 로그인해 주세요.",
            )
            self.open_settings_dialog(first_run=True, initial_tab=1)
            return

        provider = self._get_ai_provider()
        short = AI_PROVIDER_SHORT_NAMES[provider]
        backend = str(self.cfg.get("gemini_backend", "browser"))
        if backend == "api" and not self._get_active_api_key(provider):
            api_lbl = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI(ChatGPT)"}[provider]
            messagebox.showwarning(
                f"{api_lbl} API Key 필요",
                f"공식 {api_lbl} API 모드용 {api_lbl} API Key를 입력하거나 전용 브라우저 모드로 전환해 주세요.",
            )
            self.open_settings_dialog(first_run=False, initial_tab=1)
            return

        mic_lbl = self.mic_choice_var.get().strip()
        if (
            not mic_lbl
            or mic_lbl.startswith("(")
            or is_virtual_loopback_mic_label(mic_lbl)
            or mic_lbl not in self.in_map
        ):
            messagebox.showwarning(
                "마이크 장치 필요",
                "PC에 연결된 물리 마이크 입력 장치를 찾을 수 없습니다.\n마이크를 연결한 뒤 [🔄 장치 새로고침]을 눌러 다시 시도해 주세요.",
            )
            return

        self._drain_companion_turn_queue()

        self.abort_current_playback()
        self.stop_playback_flag.clear()
        with self._companion_session_lock:
            self._companion_session_id += 1
            self._audio_session_id += 1
            session_id = self._companion_session_id
            audio_sid = self._audio_session_id
        session_cancel_ev = threading.Event()
        self._companion_cancel_event = session_cancel_ev
        with self._turn_interrupt_lock:
            self._active_turn_interrupt = threading.Event()
        self._barge_in_ducking = False
        self._recent_tts_jp_lines.clear()
        self._recent_tts_turn_openers.clear()
        self._clear_subtitle_translator_context()
        clear_sv_cache_start = getattr(self, "_clear_sv_frame_cache", None)
        if callable(clear_sv_cache_start):
            clear_sv_cache_start()
        self._tts_error_notice_shown = False
        with self._active_tts_lock:
            self._active_tts_inflight = 0
        self._active_audio_playing_until = 0.0
        self._post_playback_guard_until = 0.0
        self._companion_clause_seq = 0
        self._companion_mic_error = ""
        self._companion_session_ready = (backend == "api")

        self._start_active_memory_session()
        self.tts_executor = ThreadPoolExecutor(max_workers=2)
        self.companion_running = True
        self.companion_sm.start_session(time.monotonic())
        self._mic_meter_last_audio_mono = time.monotonic()
        self._mic_meter_last_ui_mono = 0.0
        self._mic_meter_last_visual_state = ""
        self._mic_meter_last_bar_px = -1
        self._mic_meter_active_device_label = mic_lbl
        short_mic = self._format_short_mic_name(mic_lbl)
        ready_mic_txt = f"🎤 {short_mic} 준비됨" if short_mic else "🎤 마이크 대기 중"
        self._last_companion_meter = ready_mic_txt
        self._set_live_mic_bar_visual(0, "#38BDF8", text_fg="#38BDF8", text=ready_mic_txt)
        self.btn_companion_toggle.config(text="⏹ AI 보이스 대화 중지", bg="#dc2626")
        self.companion_state_var.set("🔄 초기화 중...")
        self.log(f"💡 [안내] {short} 브라우저 안의 마이크 버튼을 누를 필요 없이, 이 프로그램이 PC 마이크를 상시 연속 감지합니다.")

        self._output_stream_ready.clear()
        threading.Thread(
            target=self._audio_player_loop,
            kwargs={"audio_sid": audio_sid, "companion_sid": session_id},
            daemon=True,
        ).start()
        threading.Thread(
            target=self._clause_order_drainer_loop,
            kwargs={"audio_sid": audio_sid},
            daemon=True,
        ).start()
        threading.Thread(
            target=self._tts_prefetch_loop,
            kwargs={"audio_sid": audio_sid},
            daemon=True,
        ).start()
        threading.Thread(
            target=self._companion_turn_worker,
            kwargs={"session_id": session_id, "session_cancel_ev": session_cancel_ev},
            daemon=True,
        ).start()
        threading.Thread(
            target=self._companion_watchdog_loop,
            kwargs={"session_id": session_id},
            daemon=True,
        ).start()

        mic_idx, mic_sr = self.in_map[mic_lbl]
        fallback_mics = self._build_mic_fallback_candidates(mic_lbl)
        self._sync_mic_stt_config()
        self.mic_stt.set_character_context(self.current_char)
        try:
            self.mic_stt.start(mic_idx, mic_sr, mic_lbl, fallback_candidates=fallback_mics)
        except Exception as exc:
            safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self._abort_bridge_on_device_error(f"[마이크 시작 오류] {safe_exc}")
            return

        if self._is_colab_s2pro_enabled():
            self._prewarm_colab_s2pro_current_char()

        self._launch_companion_boot_thread(
            session_id=session_id,
            cancel_ev=session_cancel_ev,
            provider=provider,
            backend=backend,
        )

    def _wait_for_audio_drain_only(
        self,
        interrupt_event: threading.Event | None = None,
        session_id: int | None = None,
    ) -> None:
        """Wait until all prefetched Fish Audio clauses finish playing (without transitioning SM to IDLE)."""
        deadline = time.monotonic() + 90.0
        while (
            self.companion_running
            and (session_id is None or session_id == self._companion_session_id)
            and time.monotonic() < deadline
        ):
            if interrupt_event is not None and interrupt_event.is_set():
                break
            with self._active_tts_lock:
                inflight = self._active_tts_inflight
            busy = (
                inflight > 0
                or (not self.tts_queue.empty())
                or (not self.ordered_clause_queue.empty())
                or (not self.pcm_play_queue.empty())
                or (time.monotonic() < self._active_audio_playing_until + 0.22)
            )
            if not busy:
                break
            time.sleep(0.06)
        self._post_playback_guard_until = 0.0

    def _wait_for_audio_drain_and_idle(
        self,
        expected_turn_seq: int | None = None,
        interrupt_event: threading.Event | None = None,
        session_id: int | None = None,
    ) -> None:
        """Wait until all prefetched Fish Audio clauses finish playing before returning to IDLE/AFK."""
        self._wait_for_audio_drain_only(interrupt_event=interrupt_event, session_id=session_id)
        if interrupt_event is not None and interrupt_event.is_set():
            return
        if session_id is not None and session_id != self._companion_session_id:
            return
        new_state = self.companion_sm.on_turn_finished(time.monotonic(), expected_turn_seq=expected_turn_seq)
        if new_state == CompanionState.AFK:
            self.log("⏸ [자리 비움(AFK) 전환] 연속 무응답 선톡 한도에 도달해 타이머를 일시 정지합니다. 말을 걸면 즉시 재개됩니다.")

    def _classify_companion_error(
        self,
        provider: str,
        backend: str,
        exc: Exception | str,
    ) -> tuple[str, str, str]:
        """Classify companion error into (category, scrubbed_err, concise_summary)."""
        p = normalize_ai_provider(provider)
        short = AI_PROVIDER_SHORT_NAMES[p]
        secrets = self._active_secret_values()
        safe_err = _redact_secrets(str(exc or ""), extra_secrets=secrets)
        low = safe_err.lower()
        compact = " ".join(safe_err.split())
        if len(compact) > 120:
            compact = compact[:117] + "..."

        if any(
            tok in low
            for tok in (
                "[challenge_required]",
                "challenge_required",
                "cloudflare",
                "turnstile",
                "just a moment",
                "human verification",
                "보안 확인",
            )
        ):
            return (
                "challenge",
                safe_err,
                f"{short} 보안 확인(Cloudflare 사람 확인)이 필요합니다. 브라우저 창에서 완료 후 [✅ 확인 완료]를 눌러 주세요.",
            )
        if (
            "[login_required]" in low
            or "login_required" in low
            or (
                backend == "browser"
                and any(tok in low for tok in ("로그인", "unauthenticated", "sign in", "세션 만료", "session expired"))
            )
        ):
            return (
                "login",
                safe_err,
                f"{short} 로그인이 필요하거나 세션이 만료되었습니다. 브라우저 창에서 로그인 후 [✅ 확인 완료]를 눌러 주세요.",
            )
        if (
            isinstance(exc, TimeoutError)
            or "[response_timeout]" in low
            or "response_timeout" in low
            or "timeout" in low
            or "timed out" in low
            or "시간 초과" in safe_err
        ):
            hint = (
                f"{short} 응답이 시간 내에 시작되지 않았습니다. [🌐 {short} 창 보기]로 팝업·로그인을 확인하거나 [🔄 다시 시도]를 눌러 주세요."
                if backend == "browser"
                else f"{short} API 응답 시간이 초과되었습니다. 네트워크 상태나 추론 설정을 확인한 뒤 [🔄 다시 시도]를 눌러 주세요."
            )
            return "timeout", safe_err, hint
        if "[provider_error]" in low or "provider_error" in low:
            return "provider_error", safe_err, compact or f"{short} 서비스 오류 또는 사용량 제한이 감지되었습니다."
        return "other", safe_err, compact or f"{short} 응답 생성 중 오류가 발생했습니다."

    def _format_companion_error_notice(self, provider: str, backend: str, exc: Exception) -> tuple[str, str]:
        """Redact secrets from `exc` and craft a concise, actionable Korean subtitle notice."""
        p = normalize_ai_provider(provider)
        short = AI_PROVIDER_SHORT_NAMES[p]
        api_name = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI"}[p]
        def_model_hint = get_provider_default_api_model(p)
        secrets = self._active_secret_values()
        safe_err = _redact_secrets(str(exc or ""), extra_secrets=secrets)
        low = safe_err.lower()
        compact = " ".join(safe_err.split())
        if len(compact) > 100:
            compact = compact[:97] + "..."

        if any(
            tok in low
            for tok in (
                "[challenge_required]",
                "challenge_required",
                "cloudflare",
                "turnstile",
                "just a moment",
                "human verification",
                "보안 확인",
            )
        ):
            notice = (
                f"{short} 전용 브라우저에서 보안 확인(Cloudflare 사람 확인)이 필요합니다. "
                f"열린 브라우저 창에서 보안 확인을 마친 뒤 [✅ 확인 완료]를 눌러 주세요."
            )
        elif (
            "[login_required]" in low
            or "login_required" in low
            or (
                backend == "browser"
                and any(tok in low for tok in ("로그인", "unauthenticated", "sign in", "세션 만료", "session expired"))
            )
        ):
            notice = (
                f"{short} 전용 브라우저 로그인이 필요하거나 세션이 만료되었습니다. "
                f"브라우저 창에서 로그인을 마친 뒤 [✅ 확인 완료]를 누르거나 ⚙️ 설정에서 API 모드로 전환해 주세요."
            )
        elif any(
            tok in low
            for tok in (
                "api_key_invalid",
                "api key not valid",
                "invalid api key",
                "invalid_api_key",
                "incorrect api key",
                "authentication_error",
                "unauthorized",
                "http 401",
            )
        ):
            notice = (
                f"{api_name} API 키가 올바르지 않거나 만료되었습니다. "
                f"⚙️ 설정에서 API 키를 확인하거나 무료 전용 브라우저 모드로 전환해 주세요."
            )
        elif any(
            tok in low
            for tok in (
                "429",
                "529",
                "overloaded",
                "quota",
                "rate limit",
                "rate_limit",
                "resource_exhausted",
                "billing",
                "credit",
                "한도",
                "결제",
                "유료",
            )
        ):
            if backend == "browser":
                notice = (
                    f"{short} 웹 사용량 제한 또는 일시적 혼잡이 감지되었습니다. "
                    f"잠시 후 [🔄 다시 시도]하거나 브라우저 창 상태를 확인해 주세요."
                )
            else:
                notice = (
                    f"{api_name} 호출 한도(쿼터)에 도달했거나 현재 계정에서 사용할 수 없는 모델입니다. "
                    f"잠시 후 다시 시도하거나 ⚙️ 설정에서 기본 모델({def_model_hint} 등) 또는 전용 브라우저 모드로 전환해 주세요."
                )
        elif "[provider_error]" in low or "provider_error" in low:
            notice = (
                f"{short} 서비스 오류 또는 메시지 제한이 발생했습니다. "
                f"브라우저 창 메시지를 확인한 뒤 [🔄 다시 시도]해 주세요."
            )
        elif any(tok in low for tok in ("api key", "http 403", "permission_denied", "forbidden")):
            notice = (
                f"{api_name} API 접근 권한이 거부되었습니다. "
                f"⚙️ 설정에서 API 키 권한을 확인하거나 무료 전용 브라우저 모드로 전환해 주세요."
            )
        elif any(
            tok in low
            for tok in (
                "유효하지 않은",
                "invalid",
                "model not found",
                "http 404",
                "404",
                "not_found",
                "deprecated",
                "unsupported",
            )
        ):
            notice = (
                f"{short} 모델을 불러오지 못했습니다. "
                f"⚙️ 설정에서 [계정 모델 동기화]를 실행하거나 기본 모델로 변경해 주세요."
            )
        elif (
            isinstance(exc, TimeoutError)
            or "[response_timeout]" in low
            or "response_timeout" in low
            or any(
                tok in low
                for tok in (
                    "timeout",
                    "timed out",
                    "시간 초과",
                    "connection",
                    "network",
                    "dns",
                    "ssl",
                    "cdp",
                    "websocket",
                    "브라우저",
                )
            )
        ):
            if backend == "browser":
                notice = (
                    f"{short} 브라우저 응답이 시간 내에 도착하지 않았거나 일시적인 네트워크·연결 지연이 발생했습니다. "
                    f"[🌐 {short} 창 보기]로 로그인·보안 팝업·오류를 확인하거나 [🔄 다시 시도]를 눌러 주세요."
                )
            else:
                notice = (
                    f"{short} 연결이 지연되거나 일시적인 네트워크 오류가 발생했습니다. "
                    f"잠시 후 다시 시도하거나 네트워크 연결을 확인해 주세요."
                )
        else:
            notice = (
                f"{short} 응답 생성 중 오류가 발생했습니다. "
                f"⚙️ 설정 또는 상태 로그에서 원인을 확인해 주세요."
            )

        if compact:
            notice = f"{notice} (상세: {compact})"
        notice = _redact_secrets(notice, extra_secrets=secrets)
        return safe_err, notice

    def _prime_companion_greeting(self, prime_kwargs: dict[str, Any]) -> str:
        """Call `gemini_mgr.prime_and_greet` with feature-detection for forward-compat kwargs like `char_data`, `study_library_toc`, & `notebook_name`."""
        fn = self.gemini_mgr.prime_and_greet
        call_kwargs = dict(prime_kwargs)
        opt_keys = ("char_data", "study_library_toc", "notebook_name")
        supported = _supported_kwarg_names(fn)
        if supported is not None:
            for opt_key in opt_keys:
                if opt_key in call_kwargs and opt_key not in supported:
                    call_kwargs.pop(opt_key, None)
        for _ in range(3):
            try:
                return str(fn(**call_kwargs) or "")
            except TypeError as exc:
                err_s = str(exc)
                if "unexpected keyword argument" not in err_s:
                    raise
                removed = False
                for opt_key in opt_keys:
                    if opt_key in call_kwargs and opt_key in err_s:
                        call_kwargs.pop(opt_key, None)
                        removed = True
                if not removed:
                    raise
        return ""

    def _send_companion_message(self, send_kwargs: dict[str, Any]) -> str:
        """Call `gemini_mgr.send_message` with feature-detection for `turn_prefix_addon`, `char_data`, `study_library_toc`, etc. (C1/T-05)."""
        fn = self.gemini_mgr.send_message
        call_kwargs = dict(send_kwargs)
        addon = str(call_kwargs.get("turn_prefix_addon") or "").strip()
        supported = _supported_kwarg_names(fn)

        def _fold_addon_into_user_text(kw: dict[str, Any], addon_txt: str) -> None:
            kw.pop("turn_prefix_addon", None)
            if addon_txt:
                u_txt = str(kw.get("user_text") or "").strip()
                kw["user_text"] = f"{addon_txt}\n\n{u_txt}" if u_txt else addon_txt

        opt_keys = (
            "char_data",
            "persona_refresh_block",
            "image_bytes",
            "image_mime",
            "enable_study_visual_filter",
            "study_visual_cb",
            "study_library_toc",
            "notebook_name",
        )
        if supported is not None:
            if "turn_prefix_addon" in call_kwargs and "turn_prefix_addon" not in supported:
                _fold_addon_into_user_text(call_kwargs, addon)
            for opt_key in opt_keys:
                if opt_key in call_kwargs and opt_key not in supported:
                    call_kwargs.pop(opt_key, None)

        for _ in range(5):
            try:
                return str(fn(**call_kwargs) or "")
            except TypeError as exc:
                err_s = str(exc)
                if "unexpected keyword argument" not in err_s:
                    raise
                removed = False
                if "turn_prefix_addon" in call_kwargs and "turn_prefix_addon" in err_s:
                    _fold_addon_into_user_text(call_kwargs, addon)
                    removed = True
                for opt_key in opt_keys:
                    if opt_key in call_kwargs and opt_key in err_s:
                        call_kwargs.pop(opt_key, None)
                        removed = True
                if not removed:
                    raise
        return ""

    def _execute_study_reading_page(
        self,
        pkt: Any,
        *,
        turn_char: dict[str, Any],
        use_custom_persona: bool,
        provider: str,
        backend: str,
        active_api_key: str,
        active_api_model: str,
        browser_model: str,
        chat_thinking: str,
        persona_prompt: str,
        use_jp_lock: bool,
        use_ko_lock: bool,
        reply_lang: str,
        bilingual_inline: bool,
        ko_style_guide: str,
        jp_coach_on: bool,
        mem_ctx: str,
        vcode: str,
        variant_directive: str,
        persona_anchor: str,
        persona_refresh_block: str,
        llm_temp: float,
        study_toc: str,
        study_notebook_name: str = "",
        combined_cancel: Any,
        cur_turn_cancel: threading.Event,
        session_id: int | None,
        enqueue_tts_fn: Any,
        on_sentence: Any,
        on_sentence_pair: Any,
    ) -> tuple[str, bool]:
        """Execute a single page of live book reading (direct KO TTS for clean docs OR Gemini Vision streaming) and auto-advance."""
        reader = getattr(self, "_sl_reader", None)
        sl_cfg = getattr(self, "_sl_cfg", None)
        sl_auto_board = bool(getattr(sl_cfg, "auto_study_board", True)) if sl_cfg is not None else True
        notify_sl = getattr(self, "_notify_study_library_ui_changed", None)
        if callable(notify_sl):
            notify_sl()

        page_obj = getattr(pkt, "page", None)
        book_obj = getattr(pkt, "book", None)
        book_title = str(getattr(book_obj, "title", "") or getattr(page_obj, "book_title", "") or "교재")
        pdf_p = int(getattr(page_obj, "pdf_page", 0) or 0)
        printed_p = getattr(page_obj, "printed_page", None)
        page_disp = f"본문 {printed_p}쪽(PDF {pdf_p}쪽)" if printed_p is not None else f"{pdf_p}쪽"
        pkt_gen = int(getattr(pkt, "generation", 0) or 0)
        reply_out = ""

        if bool(getattr(pkt, "use_direct_tts", False)) and bool(getattr(pkt, "tts_chunks", None)) and use_ko_lock:
            chunks = list(pkt.tts_chunks)
            start_sidx = max(0, int(getattr(pkt, "start_sentence_idx", 0) or 0))
            spoken_direct: list[str] = []
            self.log(f"📖 [원문 직접 낭독] {book_title} {page_disp} ({len(chunks)}문장 · LLM 지연 0ms)")
            for offset, chunk in enumerate(chunks):
                abs_idx = start_sidx + offset
                if (
                    combined_cancel.is_set()
                    or (not self.companion_running)
                    or (session_id is not None and session_id != self._companion_session_id)
                ):
                    if reader is not None:
                        try:
                            reader.mark_sentence_progress(abs_idx, generation=pkt_gen, persist=True)
                        except Exception:
                            pass
                    break
                if reader is not None:
                    snap_now = reader.get_snapshot()
                    if (not reader.is_reading()) or int(getattr(snap_now, "generation", 0) or 0) != pkt_gen:
                        break
                    reader.mark_sentence_progress(abs_idx, generation=pkt_gen, persist=False)

                # Keep a small lookahead window while real TTS workers are active so barge-in bookmarks stay sentence-accurate
                while (
                    offset > 0
                    and getattr(self, "tts_executor", None) is not None
                    and (not combined_cancel.is_set())
                    and self.companion_running
                    and (session_id is None or session_id == self._companion_session_id)
                ):
                    with self._active_tts_lock:
                        inflight_now = self._active_tts_inflight
                    if inflight_now <= 0 and self.ordered_clause_queue.empty():
                        break
                    if (self.tts_queue.qsize() + self.ordered_clause_queue.qsize()) < 2:
                        break
                    combined_cancel.wait(0.05)

                if combined_cancel.is_set():
                    if reader is not None:
                        try:
                            reader.mark_sentence_progress(abs_idx, generation=pkt_gen, persist=True)
                        except Exception:
                            pass
                    break

                enqueue_tts_fn(chunk, offset == 0)
                spoken_direct.append(chunk)
            reply_out = " ".join(spoken_direct).strip()
        else:
            mode_str = str(getattr(pkt, "mode", "read_explain") or "read_explain")
            if reply_lang == "ko":
                mode_verb = "원문 그대로 읽어 줘." if mode_str == "read_faithful" else "핵심을 알기 쉽게 해설하며 읽어 줘."
                read_user_text = f"'{book_title}' {page_disp}을(를) {mode_verb}"
            else:
                mode_verb_ja = "そのまま音読して。" if mode_str == "read_faithful" else "わかりやすく解説しながら読んで。"
                page_disp_ja = f"印刷 p.{printed_p}（PDF {pdf_p}ページ）" if printed_p is not None else f"{pdf_p}ページ"
                read_user_text = f"『{book_title}』の{page_disp_ja}を{mode_verb_ja}"

            pkt_img = getattr(pkt, "image_bytes", None)
            eff_img = bytes(pkt_img) if (provider == "gemini" and pkt_img) else None
            eff_visual = bool(
                provider == "gemini" and (bool(getattr(pkt, "enable_study_visual", False)) or sl_auto_board)
            )
            pkt_source_meta: dict[str, Any] = {
                "source_kind": "study_library",
                "book_title": book_title,
                "shelf_name": str(getattr(book_obj, "shelf", "") or getattr(page_obj, "shelf", "") or ""),
                "printed_page": printed_p,
                "pdf_page": pdf_p if pdf_p > 0 else None,
                "total_pages": (int(getattr(book_obj, "page_count", 0) or 0) or None),
                "active_title": "",
                "section_title": str(getattr(page_obj, "heading", "") or ""),
            }
            send_kwargs: dict[str, Any] = {
                "backend_mode": backend,
                "api_key": active_api_key,
                "api_model": active_api_model,
                "persona_prompt": persona_prompt,
                "use_japanese_lock": use_jp_lock,
                "user_text": read_user_text,
                "on_sentence": on_sentence,
                "cancel_event": combined_cancel,
                "browser_model": browser_model,
                "thinking_level": chat_thinking,
                "bilingual_inline": bilingual_inline,
                "ko_style_guide": ko_style_guide,
                "on_sentence_pair": on_sentence_pair if bilingual_inline else None,
                "jp_beginner_coach": jp_coach_on,
                "use_korean_lock": use_ko_lock,
                "memory_context": mem_ctx,
                "provider": provider,
                "persona_variant": vcode,
                "variant_directive": variant_directive,
                "persona_anchor": persona_anchor,
                "persona_refresh_block": persona_refresh_block,
                "temperature": llm_temp,
                "char_data": None if use_custom_persona else turn_char,
            }
            if study_toc:
                send_kwargs["study_library_toc"] = study_toc
            if study_notebook_name:
                send_kwargs["notebook_name"] = study_notebook_name
            addon_txt = str(getattr(pkt, "prompt_addon", "") or "").strip()
            if addon_txt:
                send_kwargs["turn_prefix_addon"] = addon_txt
            if eff_img is not None or eff_visual:
                if eff_img is not None:
                    set_force_fn = getattr(self, "_set_sv_force_next_attach", None)
                    if callable(set_force_fn):
                        set_force_fn(True)
                send_kwargs["image_bytes"] = eff_img
                send_kwargs["image_mime"] = "image/jpeg"
                send_kwargs["enable_study_visual_filter"] = eff_visual
                send_kwargs["study_visual_cb"] = (
                    (
                        lambda spec, ch=turn_char, ao=sl_auto_board, sib=eff_img, sm=pkt_source_meta: self._on_study_visual_from_call(
                            spec,
                            turn_char=ch,
                            auto_open_override=ao,
                            source_image_bytes=sib,
                            source_image_mime="image/jpeg",
                            source_meta=sm,
                        )
                    )
                    if eff_visual
                    else None
                )
            reply_out = self._send_companion_message(send_kwargs)
            if study_notebook_name and callable(notify_sl):
                notify_sl()

        auto_advanced = False
        if (
            (not combined_cancel.is_set())
            and self.companion_running
            and (session_id is None or session_id == self._companion_session_id)
            and reader is not None
        ):
            self._wait_for_audio_drain_only(interrupt_event=cur_turn_cancel, session_id=session_id)
            # Pause briefly if user is actively speaking mid-barge-in before advancing to the next page
            listen_wait_end = time.monotonic() + 1.2
            while (
                (not combined_cancel.is_set())
                and self.companion_running
                and (session_id is None or session_id == self._companion_session_id)
                and time.monotonic() < listen_wait_end
            ):
                with self.companion_sm._lock:
                    sm_listening = self.companion_sm.state == CompanionState.LISTENING
                if (not self._barge_in_ducking) and (not sm_listening):
                    break
                time.sleep(0.05)

            if (
                (not combined_cancel.is_set())
                and self.companion_running
                and (session_id is None or session_id == self._companion_session_id)
                and reader.is_reading()
            ):
                next_snap = reader.advance_after_page(expected_generation=pkt_gen)
                if next_snap is not None and reader.is_reading():
                    if callable(notify_sl):
                        notify_sl()
                    enq_fn = getattr(self, "_enqueue_study_read_page_turn", None)
                    if callable(enq_fn):
                        auto_advanced = bool(
                            enq_fn(
                                generation=int(getattr(next_snap, "generation", 0) or 0),
                                interrupt_existing=False,
                            )
                        )
                elif not reader.is_reading():
                    snap_after = reader.get_snapshot()
                    if str(getattr(snap_after, "state", "") or "").lower() == "idle":
                        self.log(f"📚 [라이브 낭독 완료] '{book_title}'의 마지막 페이지까지 모두 읽었습니다.")
                    if callable(notify_sl):
                        notify_sl()
        return reply_out, auto_advanced

    def _companion_turn_worker(
        self,
        *,
        session_id: int | None = None,
        session_cancel_ev: threading.Event | None = None,
    ) -> None:
        base_cancel_ev = session_cancel_ev if session_cancel_ev is not None else self._companion_cancel_event
        while self.companion_running and (session_id is None or session_id == self._companion_session_id):
            if base_cancel_ev.is_set():
                break
            item: tuple[str, str] | None = None
            with self._turn_interrupt_lock:
                try:
                    item = self._companion_turn_queue.get_nowait()
                except queue.Empty:
                    self._companion_turn_wakeup.clear()
                    item = None
                if item is not None:
                    if (
                        (not self.companion_running)
                        or (session_id is not None and session_id != self._companion_session_id)
                        or base_cancel_ev.is_set()
                    ):
                        break
                    cur_turn_cancel = threading.Event()
                    self._active_turn_interrupt = cur_turn_cancel
                    with self._playback_lock:
                        self.stop_playback_flag.clear()
                        turn_playback_gen = self.playback_gen_id
                    my_turn_seq = self.companion_sm.current_turn_seq
            if item is None:
                self._companion_turn_wakeup.wait(timeout=0.02)
                continue

            kind, payload = item
            if kind == "user":
                with self._turn_interrupt_lock:
                    self._inflight_unspoken_user_turn = (str(payload or "").strip(), time.monotonic())
            else:
                with self._turn_interrupt_lock:
                    self._inflight_unspoken_user_turn = None
            combined_cancel = _CombinedCancelEvent(base_cancel_ev, cur_turn_cancel)
            # T-11: snapshot the active character + MomoTalk entry ONCE so a mid-dequeue character switch
            # can never mix Character B's persona prompt with Character A's anchor/refresh/voice.
            turn_char_id = str(self.current_char_id or "")
            turn_char = self.characters.get(turn_char_id) or self.current_char
            turn_entry_id = str(getattr(self, "current_momotalk_entry_id", "") or turn_char_id)

            provider = self._get_ai_provider()
            short = AI_PROVIDER_SHORT_NAMES[provider]
            backend = str(self.cfg.get("gemini_backend", "browser"))
            active_api_key = self._get_active_api_key(provider)
            active_api_model = self._get_active_api_model(provider)
            browser_model = self._get_active_browser_model(provider)
            chat_thinking = str(self.cfg.get("gemini_thinking_level", "low") or "low")
            if chat_thinking not in GEMINI_THINKING_LEVEL_LABELS:
                chat_thinking = "low"
            sub_engine = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
            if sub_engine == "auto_llm":
                sub_engine = "auto_inline"
            sub_mode = str(self._read_tk_var_safe("subtitle_mode_var", self.cfg.get("subtitle_mode", "jp_kr")) or "jp_kr")
            reply_lang = self._get_reply_language()
            use_ko_lock = reply_lang == "ko"
            jp_coach_on = bool(
                self._read_tk_var_safe("jp_beginner_coach_var", bool(self.cfg.get("jp_beginner_lover_mode", False)))
            ) and (not use_ko_lock)
            use_custom_persona = bool(self.cfg.get("use_custom_persona", False))
            cfg_vcode = str(self.cfg.get("persona_prompt_variant", "official") or "official")
            pvar_lbl = self._read_tk_var_safe(
                "persona_variant_var",
                PERSONA_VARIANT_LABELS.get(cfg_vcode, PERSONA_VARIANT_LABELS["official"]),
            )
            vcode = "official" if use_custom_persona else PERSONA_LABEL_TO_CODE.get(
                str(pvar_lbl),
                cfg_vcode if cfg_vcode in PERSONA_VARIANT_LABELS else "official",
            )
            persona_prompt, use_jp_lock = self._resolve_active_persona_for_gemini(
                include_variant_block=False,
                char_data=turn_char,
                char_id=turn_char_id,
                entry_id=turn_entry_id,
                reply_lang=reply_lang,
                variant_code=vcode,
            )
            custom_prompt_raw = str(self.cfg.get("custom_persona_prompt") or "").strip() if use_custom_persona else ""
            bilingual_inline = bool(use_jp_lock and (not use_ko_lock) and sub_mode != "jp_only" and sub_engine == "auto_inline")
            variant_directive = (
                ""
                if use_custom_persona
                else build_fanon_enhancement_block(turn_char, vcode, reply_lang=reply_lang)
            )
            persona_anchor = _call_build_per_turn_persona_anchor(
                turn_char,
                vcode,
                reply_lang=reply_lang,
                use_custom=use_custom_persona,
                recent_spoken_lines=list(self._recent_tts_jp_lines),
                recent_turn_openers=list(self._recent_tts_turn_openers),
                bilingual_inline=bilingual_inline,
                custom_prompt=custom_prompt_raw,
            )
            turn_trait_prof = None if use_custom_persona else self.get_current_char_trait_profile(turn_char_id)
            if is_trait_profile_active(turn_trait_prof):
                trait_turn_line = build_trait_weights_turn_anchor(turn_trait_prof, reply_lang=reply_lang)
                if trait_turn_line:
                    persona_anchor = f"{persona_anchor}\n{trait_turn_line}" if persona_anchor else trait_turn_line
            active_ent = self.momotalk_entry_map.get(turn_entry_id)
            costume_kr_turn = (
                str(active_ent.get("costume_label_kr") or "").strip()
                if (active_ent is not None and active_ent.get("base_cid") == turn_char_id and active_ent.get("costume_label_kr"))
                else ""
            )
            # Always build the long-turn refresh block; connector decides the cadence (API + Browser).
            persona_refresh_block = _call_build_long_turn_persona_refresh_block(
                turn_char,
                vcode,
                reply_lang,
                bilingual_inline=bilingual_inline,
                use_custom_persona=use_custom_persona,
                custom_prompt=custom_prompt_raw,
                costume_label_kr=costume_kr_turn,
                log_fn=self.log,
            )
            llm_temp = 0.84 if use_custom_persona else get_llm_temperature_for_variant(vcode)
            ko_style_guide = (
                build_character_ko_style_guide(
                    None if use_custom_persona else turn_char,
                    jp_beginner_coach=jp_coach_on,
                    persona_variant=vcode,
                )
                if use_jp_lock
                else ""
            )
            t_start = time.time()

            emitted_tts_any = False
            turn_recorded_opener = False
            turn_spoken_parts: list[str] = []
            turn_kr_futures: list[Future[str] | None] = []
            reply = ""
            prime_err: Exception | None = None

            def _enqueue_companion_tts(
                sentence: str,
                is_first: bool,
                kr_fut: Future[str] | None = None,
            ) -> None:
                nonlocal emitted_tts_any, turn_recorded_opener
                if (
                    (not self.companion_running)
                    or (session_id is not None and session_id != self._companion_session_id)
                    or combined_cancel.is_set()
                ):
                    return
                voice_key, stripped_sent = resolve_sentence_voice_persona(turn_char, sentence)
                if use_jp_lock:
                    clean_sent = sanitize_japanese_tts_text(stripped_sent, preserve_voice_tag=False)
                    if (not clean_sent) or (not contains_japanese(clean_sent)):
                        self.log(f"[Companion][TTS차단] 일본어 미포함/한국어 대사 차단: {sentence[:40]!r}")
                        return
                elif use_ko_lock:
                    clean_sent = sanitize_korean_tts_text(stripped_sent, preserve_voice_tag=False)
                    if (not clean_sent) or (not has_korean_script(clean_sent)):
                        self.log(f"[Companion][TTS차단] 한국어 미포함/일본어 대사 차단: {sentence[:40]!r}")
                        return
                else:
                    clean_sent = strip_voice_persona_tags(stripped_sent)
                first_flag = bool(is_first or (not emitted_tts_any))
                emitted_tts_any = True
                if first_flag:
                    with self._turn_interrupt_lock:
                        self._inflight_unspoken_user_turn = None
                turn_spoken_parts.append(clean_sent)
                turn_kr_futures.append(kr_fut)
                self._recent_tts_jp_lines.append(clean_sent)
                if first_flag and not turn_recorded_opener:
                    self._recent_tts_turn_openers.append(clean_sent)
                    turn_recorded_opener = True
                self.companion_sm.on_speaking_started(time.monotonic())

                speed_lbl_cur = str(self._read_tk_var_safe("speed_mode_var", self._live_speed_mode_lbl) or "")
                speed_code_cur = SPEED_LABEL_TO_CODE.get(
                    speed_lbl_cur,
                    str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive"),
                )
                split_tail = ""
                head_sent = clean_sent
                if (
                    first_flag
                    and speed_code_cur != "full_turn"
                    and self._is_colab_s2pro_enabled()
                    and self.colab_s2pro_backend.should_fast_split_opening_clause()
                ):
                    head_sent, split_tail = _br_attr("split_s2pro_opening_clause")(clean_sent)

                if split_tail:
                    # Submit short Clause #1a + parallel Clause #1b immediately so SGLang-Omni runs batch=2!
                    self._companion_clause_seq += 1
                    self.tts_queue.put(
                        (
                            self._companion_clause_seq,
                            head_sent,
                            t_start,
                            0.14,
                            True,
                            kr_fut,
                            voice_key,
                            turn_playback_gen,
                            turn_char,
                            clean_sent,
                            False,
                        )
                    )
                    self._companion_clause_seq += 1
                    self.tts_queue.put(
                        (
                            self._companion_clause_seq,
                            split_tail,
                            t_start,
                            0.14,
                            False,
                            None,
                            voice_key,
                            turn_playback_gen,
                            turn_char,
                            "",
                            True,
                        )
                    )
                else:
                    self._companion_clause_seq += 1
                    self.tts_queue.put(
                        (
                            self._companion_clause_seq,
                            clean_sent,
                            t_start,
                            0.14,
                            first_flag,
                            kr_fut,
                            voice_key,
                            turn_playback_gen,
                            turn_char,
                        )
                    )

            def _on_sentence(sentence: str, is_first: bool) -> None:
                _enqueue_companion_tts(sentence, is_first)

            def _on_sentence_pair(jp_sent: str, kr_fut: Future[str], is_first: bool) -> None:
                _enqueue_companion_tts(jp_sent, is_first, kr_fut=kr_fut)

            mem_ctx = str(getattr(self, "_active_call_memory_context", "") or "")
            get_toc_fn = getattr(self, "_get_study_library_toc_summary", None)
            study_toc = str(get_toc_fn(reply_lang=reply_lang) or "") if callable(get_toc_fn) else ""
            get_nb_fn = getattr(self, "get_active_study_notebook_name", None)
            study_notebook_name = str(get_nb_fn() or "").strip() if callable(get_nb_fn) else ""
            sl_enabled = bool(getattr(self, "_is_study_library_enabled", lambda: False)())
            sl_cfg_cur = getattr(self, "_sl_cfg", None) if sl_enabled else None
            sl_auto_board = bool(getattr(sl_cfg_cur, "auto_study_board", True)) if sl_cfg_cur is not None else False

            try:
                if kind == "prime":
                    self._calling_prime_started_mono = time.monotonic()
                    self._calling_delay_hint_shown = False
                    if self._call_ui_state == "calling":
                        self._schedule_ui(
                            lambda sid=session_id, s=short, b=backend, nb=study_notebook_name: self._set_calling_stage(
                                (
                                    f"📓 '{nb}' 노트북 연결 및 첫인사 응답 기다리는 중..."
                                    if (b == "browser" and nb)
                                    else (
                                        f"🧠 {s} 첫인사 응답 기다리는 중..."
                                        if b == "browser"
                                        else f"⚡ {s} API 첫인사 응답 기다리는 중..."
                                    )
                                ),
                                session_id=sid,
                            )
                        )
                    self.log(f"🧠 [새 대화 시작 · {short}] 캐릭터 페르소나({vcode})와 [IDLE_PING] 시스템 규칙을 전송합니다...")
                    prime_kwargs: dict[str, Any] = {
                        "backend_mode": backend,
                        "api_key": active_api_key,
                        "api_model": active_api_model,
                        "persona_prompt": persona_prompt,
                        "use_japanese_lock": use_jp_lock,
                        "on_sentence": _on_sentence,
                        "cancel_event": combined_cancel,
                        "browser_model": browser_model,
                        "thinking_level": chat_thinking,
                        "bilingual_inline": bilingual_inline,
                        "ko_style_guide": ko_style_guide,
                        "on_sentence_pair": _on_sentence_pair if bilingual_inline else None,
                        "jp_beginner_coach": jp_coach_on,
                        "use_korean_lock": use_ko_lock,
                        "memory_context": mem_ctx,
                        "provider": provider,
                        "persona_variant": vcode,
                        "variant_directive": variant_directive,
                        "temperature": llm_temp,
                        "char_data": None if use_custom_persona else turn_char,
                    }
                    if study_toc:
                        prime_kwargs["study_library_toc"] = study_toc
                    if study_notebook_name:
                        prime_kwargs["notebook_name"] = study_notebook_name
                    reply = self._prime_companion_greeting(prime_kwargs)
                    if study_notebook_name:
                        notify_sl_p = getattr(self, "_notify_study_library_ui_changed", None)
                        if callable(notify_sl_p):
                            notify_sl_p()
                elif kind == "study_read_page":
                    sl_reader = getattr(self, "_sl_reader", None)
                    p_dict = payload if isinstance(payload, dict) else {}
                    expected_gen = int(p_dict.get("generation", 0) or 0)
                    if sl_reader is not None and sl_reader.is_reading():
                        snap_now = sl_reader.get_snapshot()
                        if expected_gen <= 0 or int(getattr(snap_now, "generation", 0) or 0) == expected_gen:
                            pkt = sl_reader.prepare_current_page(
                                reply_lang=reply_lang,
                                bilingual_inline=bilingual_inline,
                                vision_supported=(provider == "gemini"),
                                char_data=None if use_custom_persona else turn_char,
                                cfg=sl_cfg_cur,
                            )
                            if pkt is not None and (not combined_cancel.is_set()):
                                reply, _auto_adv = self._execute_study_reading_page(
                                    pkt,
                                    turn_char=turn_char,
                                    use_custom_persona=use_custom_persona,
                                    provider=provider,
                                    backend=backend,
                                    active_api_key=active_api_key,
                                    active_api_model=active_api_model,
                                    browser_model=browser_model,
                                    chat_thinking=chat_thinking,
                                    persona_prompt=persona_prompt,
                                    use_jp_lock=use_jp_lock,
                                    use_ko_lock=use_ko_lock,
                                    reply_lang=reply_lang,
                                    bilingual_inline=bilingual_inline,
                                    ko_style_guide=ko_style_guide,
                                    jp_coach_on=jp_coach_on,
                                    mem_ctx=mem_ctx,
                                    vcode=vcode,
                                    variant_directive=variant_directive,
                                    persona_anchor=persona_anchor,
                                    persona_refresh_block=persona_refresh_block,
                                    llm_temp=llm_temp,
                                    study_toc=study_toc,
                                    study_notebook_name=study_notebook_name,
                                    combined_cancel=combined_cancel,
                                    cur_turn_cancel=cur_turn_cancel,
                                    session_id=session_id,
                                    enqueue_tts_fn=_enqueue_companion_tts,
                                    on_sentence=_on_sentence,
                                    on_sentence_pair=_on_sentence_pair,
                                )
                else:
                    if kind == "ping":
                        self.log(f"🤖 [선톡 발동] 침묵 감지 → {short}에게 '[IDLE_PING]' 전송 중...")

                    sv_frame: Any = None
                    sv_mode = "active_chat"
                    sv_image_bytes: bytes | None = None
                    sv_image_mime = "image/jpeg"
                    board_source_image_bytes: bytes | None = None
                    board_source_image_mime = "image/jpeg"
                    board_source_meta: dict[str, Any] | None = None
                    sv_enable_study_filter = False
                    sv_auto_open_override: bool | None = None
                    outgoing_user_text = ""
                    # C1/T-05: per-turn live-only context (screen addon, study library addon, idle archetype cue)
                    # travels via `turn_prefix_addon` so it NEVER lands in the connector's `_history` / browser counter.
                    turn_addons: list[str] = []
                    handled_by_study_reader = False

                    if kind in ("screen_react", "study_checkin", "instant_look"):
                        p_dict = payload if isinstance(payload, dict) else {}
                        sv_frame = p_dict.get("frame")
                        base_prompt = str(p_dict.get("prompt_hint") or "").strip()
                        if not base_prompt:
                            if kind == "instant_look":
                                base_prompt = "지금 내가 보고 있는 화면을 봐 줘!"
                            elif kind == "study_checkin":
                                base_prompt = "[STUDY_STUCK_CHECKIN]"
                            else:
                                base_prompt = "[SCREEN_CHANGE_REACT]"
                        outgoing_user_text = base_prompt
                        if provider == "gemini" and self._sv_available:
                            try:
                                from src.screen_vision import build_screen_turn_addon

                                sv_mode = str(
                                    self._screen_watcher.mode
                                    if self._screen_watcher is not None
                                    else self._sv_cfg.get("mode", "active_chat")
                                )
                                sv_active_title = str(getattr(sv_frame, "active_title", "") or "")
                                sv_dedup = bool(getattr(sv_frame, "deduplicated", False))
                                sv_priv = bool(getattr(sv_frame, "blocked_by_privacy", False))
                                frame_bytes = (
                                    bytes(sv_frame.jpeg_bytes)
                                    if (
                                        sv_frame is not None
                                        and getattr(sv_frame, "jpeg_bytes", None)
                                        and not sv_priv
                                    )
                                    else b""
                                )
                                screen_addon = str(
                                    build_screen_turn_addon(
                                        char_data=None if use_custom_persona else turn_char,
                                        mode=sv_mode,
                                        trigger_kind=kind,
                                        active_title=sv_active_title,
                                        has_image=bool(frame_bytes),
                                        deduplicated=sv_dedup,
                                        privacy_paused=sv_priv,
                                        reply_lang=reply_lang,
                                        bilingual_inline=bilingual_inline,
                                    )
                                    or ""
                                )
                                if screen_addon.strip():
                                    turn_addons.append(screen_addon.strip())
                                sv_image_bytes = frame_bytes or None
                                if frame_bytes:
                                    set_force_fn = getattr(self, "_set_sv_force_next_attach", None)
                                    if callable(set_force_fn):
                                        set_force_fn(False)
                                cache_fn = getattr(self, "_cache_sv_turn_frame", None)
                                if callable(cache_fn):
                                    b_img, b_mime, eff_title = cache_fn(
                                        frame_bytes or None,
                                        active_title=sv_active_title,
                                        image_mime="image/jpeg",
                                        deduplicated=sv_dedup,
                                        blocked_by_privacy=sv_priv,
                                    )
                                    board_source_image_bytes = b_img
                                    board_source_image_mime = b_mime
                                else:
                                    board_source_image_bytes = frame_bytes or None
                                    eff_title = sv_active_title
                                build_meta_fn = getattr(self, "_build_screen_vision_source_meta", None)
                                if callable(build_meta_fn) and not sv_priv:
                                    board_source_meta = build_meta_fn(eff_title)
                                sv_enable_study_filter = bool(sv_mode == "econ_study" and kind != "study_checkin")
                            except Exception as sv_exc:
                                self.log(f"⚠️ [화면 공유 프롬프트 조합 실패] {sv_exc}")
                    else:
                        outgoing_user_text = str(payload or "")
                        if kind == "ping" and not use_custom_persona:
                            idle_cue = _call_build_idle_ping_archetype_cue(turn_char, reply_lang)
                            if idle_cue:
                                turn_addons.append(idle_cue)

                        sv_is_active = bool(
                            provider == "gemini"
                            and self._sv_available
                            and self._screen_watcher is not None
                            and self._screen_watcher.enabled
                            and (not self._screen_watcher.paused)
                        )
                        peeked_sv_frame: Any = None
                        study_took_vision = False
                        if kind == "user" and sl_enabled and getattr(self, "_sl_index", None) is not None:
                            try:
                                from src.study_library import (
                                    StudyIntent,
                                    retrieve_turn_context,
                                    save_study_library_config,
                                )
                                from src.study_library.retriever import needs_screen_title_hint

                                sl_index = self._sl_index
                                sl_bookmarks = getattr(self, "_sl_bookmarks", None)
                                sl_reader = getattr(self, "_sl_reader", None)
                                consume_bi = getattr(self, "_consume_study_barge_in_context", None)
                                barge_in_ctx = consume_bi() if callable(consume_bi) else None
                                sl_snap = sl_reader.get_snapshot() if sl_reader is not None else None
                                sl_was_reading = bool(sl_reader is not None and sl_reader.is_reading())
                                sl_was_paused = bool(sl_reader is not None and sl_reader.is_paused())

                                cur_bid = ""
                                cur_page = 0
                                if barge_in_ctx is not None:
                                    cur_bid, cur_page = barge_in_ctx
                                elif sl_snap is not None and str(getattr(sl_snap, "book_id", "") or "").strip():
                                    cur_bid = str(sl_snap.book_id).strip()
                                    cur_page = int(getattr(sl_snap, "pdf_page", 0) or 0)
                                elif sl_cfg_cur is not None:
                                    cur_bid = str(getattr(sl_cfg_cur, "active_book_id", "") or "").strip()
                                    if cur_bid and sl_bookmarks is not None:
                                        bm0 = sl_bookmarks.get(cur_bid)
                                        if bm0 is not None:
                                            cur_page = int(getattr(bm0, "pdf_page", 0) or 0)

                                has_bm = bool(
                                    (sl_snap is not None and getattr(sl_snap, "has_bookmark", False))
                                    or (sl_bookmarks is not None and sl_bookmarks.get_last() is not None)
                                )

                                get_sv_title_fn = getattr(self, "_get_active_screen_vision_title_hint", None)
                                sv_title_hint = (
                                    str(get_sv_title_fn() or "").strip()
                                    if (sv_is_active and callable(get_sv_title_fn))
                                    else ""
                                )
                                # Only peek Screen Vision when user issued a book-less explicit command
                                # (e.g. "해설편 70쪽 봐줘" / "73쪽 읽어줘") AND we don't have a cached window title yet.
                                if sv_is_active and (not sv_title_hint):
                                    active_books_now = sl_index.list_books(cfg=sl_cfg_cur, active_only=True)
                                    if needs_screen_title_hint(outgoing_user_text, active_books_now):
                                        want_force_peek = bool(
                                            getattr(self, "_get_sv_force_next_attach", lambda: False)()
                                        )
                                        try:
                                            if want_force_peek:
                                                try:
                                                    peeked_sv_frame = self._screen_watcher.capture_for_user_turn(
                                                        force_attach=True
                                                    )
                                                except TypeError:
                                                    peeked_sv_frame = self._screen_watcher.capture_for_user_turn()
                                            else:
                                                peeked_sv_frame = self._screen_watcher.capture_for_user_turn()
                                        except Exception:
                                            peeked_sv_frame = None
                                        if peeked_sv_frame is not None:
                                            sv_title_hint = str(getattr(peeked_sv_frame, "active_title", "") or "").strip()
                                            p_priv = bool(getattr(peeked_sv_frame, "blocked_by_privacy", False))
                                            p_bytes = (
                                                bytes(peeked_sv_frame.jpeg_bytes)
                                                if (getattr(peeked_sv_frame, "jpeg_bytes", None) and not p_priv)
                                                else b""
                                            )
                                            cache_fn = getattr(self, "_cache_sv_turn_frame", None)
                                            if callable(cache_fn):
                                                cache_fn(
                                                    p_bytes or None,
                                                    active_title=sv_title_hint,
                                                    image_mime="image/jpeg",
                                                    deduplicated=bool(getattr(peeked_sv_frame, "deduplicated", False)),
                                                    blocked_by_privacy=p_priv,
                                                )

                                sl_res = retrieve_turn_context(
                                    outgoing_user_text,
                                    sl_index,
                                    sl_cfg_cur,
                                    current_book_id=cur_bid,
                                    current_pdf_page=cur_page,
                                    is_reading=bool(sl_was_reading or barge_in_ctx is not None),
                                    has_bookmark=has_bm,
                                    reply_lang=reply_lang,
                                    bilingual_inline=bilingual_inline,
                                    vision_supported=(provider == "gemini"),
                                    char_data=None if use_custom_persona else turn_char,
                                    bookmark_store=sl_bookmarks,
                                    screen_vision_active=sv_is_active,
                                    screen_active_title=sv_title_hint,
                                )

                                # If user just interrupted active reading with an implicit question about the current page,
                                # automatically attach the paused page's JPEG + Study Board context!
                                if (
                                    barge_in_ctx is not None
                                    and str(getattr(sl_res.intent, "kind", "none")) == "none"
                                    and str(getattr(sl_res.intent, "reason", "")) != "casual_chat_guard"
                                ):
                                    forced_qa = StudyIntent(
                                        kind="lookup_qa",
                                        book_id=barge_in_ctx[0],
                                        pdf_page=barge_in_ctx[1],
                                        query_text=outgoing_user_text,
                                        confidence=0.95,
                                        reason="barge_in_followup",
                                    )
                                    sl_res = retrieve_turn_context(
                                        outgoing_user_text,
                                        sl_index,
                                        sl_cfg_cur,
                                        current_book_id=barge_in_ctx[0],
                                        current_pdf_page=barge_in_ctx[1],
                                        is_reading=False,
                                        has_bookmark=has_bm,
                                        reply_lang=reply_lang,
                                        bilingual_inline=bilingual_inline,
                                        vision_supported=(provider == "gemini"),
                                        char_data=None if use_custom_persona else turn_char,
                                        forced_intent=forced_qa,
                                        bookmark_store=sl_bookmarks,
                                        screen_vision_active=False,
                                    )

                                intent_kind = str(getattr(sl_res.intent, "kind", "none") or "none")
                                notify_sl = getattr(self, "_notify_study_library_ui_changed", None)

                                if intent_kind == "pause_reading":
                                    if sl_reader is not None:
                                        sl_reader.pause(persist=True)
                                    if callable(notify_sl):
                                        notify_sl()
                                    if sl_res.prompt_addon:
                                        turn_addons.insert(0, sl_res.prompt_addon.strip())
                                    else:
                                        pause_hint = (
                                            "[로컬 공부 서재 · 교재 페이지 참조 상황]\n- 사용자가 방금 교재 낭독 일시정지를 요청했고 현재 위치에 책갈피를 저장했다. 캐릭터 말투로 짧고 자연스럽게 알겠다고만 대답하라."
                                            if reply_lang == "ko"
                                            else "[ローカル勉強書庫・教材ページ参照状況]\n・ユーザーが音読の一時停止を求め、現在の位置にしおりを保存した。キャラクター口調で短く自然に了解とだけ答えよ。"
                                        )
                                        turn_addons.insert(0, pause_hint)
                                elif intent_kind in ("read_faithful", "read_explain", "resume_reading") and sl_reader is not None:
                                    started_snap = None
                                    if intent_kind == "resume_reading":
                                        started_snap = sl_reader.resume(book_id=str(getattr(sl_res.intent, "book_id", "") or ""))
                                    else:
                                        t_bid = (
                                            str(sl_res.book.book_id)
                                            if sl_res.book is not None
                                            else str(getattr(sl_res.intent, "book_id", "") or cur_bid)
                                        )
                                        t_page = (
                                            int(sl_res.pages[0].pdf_page)
                                            if sl_res.pages
                                            else getattr(sl_res.intent, "pdf_page", None)
                                        )
                                        if t_bid:
                                            if sl_cfg_cur is not None:
                                                with self._sl_lock:
                                                    sl_cfg_cur.active_book_id = t_bid
                                                    sl_cfg_cur.reading_mode = intent_kind
                                                    self._sl_toc_cache_key = None
                                                    self._sl_toc_cache_val = ""
                                                try:
                                                    save_study_library_config(sl_cfg_cur)
                                                except Exception:
                                                    pass
                                            started_snap = sl_reader.start_reading(
                                                t_bid,
                                                pdf_page=t_page,
                                                sentence_idx=0,
                                                mode=intent_kind,
                                            )
                                    if started_snap is not None and sl_reader.is_reading():
                                        pkt = sl_reader.prepare_current_page(
                                            reply_lang=reply_lang,
                                            bilingual_inline=bilingual_inline,
                                            vision_supported=(provider == "gemini"),
                                            char_data=None if use_custom_persona else turn_char,
                                            cfg=sl_cfg_cur,
                                        )
                                        if pkt is not None:
                                            reply, _auto_adv = self._execute_study_reading_page(
                                                pkt,
                                                turn_char=turn_char,
                                                use_custom_persona=use_custom_persona,
                                                provider=provider,
                                                backend=backend,
                                                active_api_key=active_api_key,
                                                active_api_model=active_api_model,
                                                browser_model=browser_model,
                                                chat_thinking=chat_thinking,
                                                persona_prompt=persona_prompt,
                                                use_jp_lock=use_jp_lock,
                                                use_ko_lock=use_ko_lock,
                                                reply_lang=reply_lang,
                                                bilingual_inline=bilingual_inline,
                                                ko_style_guide=ko_style_guide,
                                                jp_coach_on=jp_coach_on,
                                                mem_ctx=mem_ctx,
                                                vcode=vcode,
                                                variant_directive=variant_directive,
                                                persona_anchor=persona_anchor,
                                                persona_refresh_block=persona_refresh_block,
                                                llm_temp=llm_temp,
                                                study_toc=study_toc,
                                                study_notebook_name=study_notebook_name,
                                                combined_cancel=combined_cancel,
                                                cur_turn_cancel=cur_turn_cancel,
                                                session_id=session_id,
                                                enqueue_tts_fn=_enqueue_companion_tts,
                                                on_sentence=_on_sentence,
                                                on_sentence_pair=_on_sentence_pair,
                                            )
                                            handled_by_study_reader = True
                                    elif sl_res.prompt_addon:
                                        turn_addons.insert(0, sl_res.prompt_addon.strip())
                                elif intent_kind in ("next_page", "prev_page") and sl_reader is not None:
                                    delta = 1 if intent_kind == "next_page" else -1
                                    if sl_was_reading or sl_was_paused or barge_in_ctx is not None:
                                        stepped = sl_reader.step_page(delta, persist=True)
                                        if stepped is not None:
                                            if not sl_reader.is_reading():
                                                stepped = sl_reader.resume(book_id=stepped.book_id)
                                            if stepped is not None and sl_reader.is_reading():
                                                pkt = sl_reader.prepare_current_page(
                                                    reply_lang=reply_lang,
                                                    bilingual_inline=bilingual_inline,
                                                    vision_supported=(provider == "gemini"),
                                                    char_data=None if use_custom_persona else turn_char,
                                                    cfg=sl_cfg_cur,
                                                )
                                                if pkt is not None:
                                                    reply, _auto_adv = self._execute_study_reading_page(
                                                        pkt,
                                                        turn_char=turn_char,
                                                        use_custom_persona=use_custom_persona,
                                                        provider=provider,
                                                        backend=backend,
                                                        active_api_key=active_api_key,
                                                        active_api_model=active_api_model,
                                                        browser_model=browser_model,
                                                        chat_thinking=chat_thinking,
                                                        persona_prompt=persona_prompt,
                                                        use_jp_lock=use_jp_lock,
                                                        use_ko_lock=use_ko_lock,
                                                        reply_lang=reply_lang,
                                                        bilingual_inline=bilingual_inline,
                                                        ko_style_guide=ko_style_guide,
                                                        jp_coach_on=jp_coach_on,
                                                        mem_ctx=mem_ctx,
                                                        vcode=vcode,
                                                        variant_directive=variant_directive,
                                                        persona_anchor=persona_anchor,
                                                        persona_refresh_block=persona_refresh_block,
                                                        llm_temp=llm_temp,
                                                        study_toc=study_toc,
                                                        study_notebook_name=study_notebook_name,
                                                        combined_cancel=combined_cancel,
                                                        cur_turn_cancel=cur_turn_cancel,
                                                        session_id=session_id,
                                                        enqueue_tts_fn=_enqueue_companion_tts,
                                                        on_sentence=_on_sentence,
                                                        on_sentence_pair=_on_sentence_pair,
                                                    )
                                                    handled_by_study_reader = True
                                    if (not handled_by_study_reader) and sl_res.matched:
                                        if sl_res.book is not None and sl_res.pages:
                                            sl_reader.jump_to_page(
                                                pdf_page=sl_res.pages[0].pdf_page,
                                                book_id=sl_res.book.book_id,
                                                persist=True,
                                            )
                                            if callable(notify_sl):
                                                notify_sl()
                                        if sl_res.prompt_addon:
                                            turn_addons.insert(0, sl_res.prompt_addon.strip())
                                        if provider == "gemini" and sl_res.image_bytes:
                                            sv_image_bytes = bytes(sl_res.image_bytes)
                                            sv_image_mime = str(sl_res.image_mime or "image/jpeg")
                                            board_source_image_bytes = sv_image_bytes
                                            board_source_image_mime = sv_image_mime
                                            study_took_vision = True
                                        if sl_res.book is not None:
                                            prim_p = sl_res.pages[0] if sl_res.pages else None
                                            board_source_meta = {
                                                "source_kind": "study_library",
                                                "book_title": str(sl_res.book.title or ""),
                                                "shelf_name": str(sl_res.book.shelf or ""),
                                                "printed_page": prim_p.printed_page if prim_p is not None else None,
                                                "pdf_page": prim_p.pdf_page if prim_p is not None else None,
                                                "total_pages": int(sl_res.book.page_count) if int(sl_res.book.page_count or 0) > 0 else None,
                                                "active_title": "",
                                                "section_title": str(prim_p.heading or "") if prim_p is not None else "",
                                            }
                                        if provider == "gemini" and (sl_res.enable_study_visual or sl_auto_board):
                                            sv_enable_study_filter = True
                                            sv_auto_open_override = sl_auto_board
                                elif sl_res.matched:
                                    # lookup_qa match: preserve paused barge-in reading bookmark if reader is PAUSED!
                                    if sl_res.book is not None and sl_res.pages:
                                        if sl_reader is not None and (not sl_reader.is_reading()) and (not sl_reader.is_paused()):
                                            sl_reader.jump_to_page(
                                                pdf_page=sl_res.pages[0].pdf_page,
                                                book_id=sl_res.book.book_id,
                                                persist=True,
                                            )
                                            if sl_cfg_cur is not None and sl_cfg_cur.active_book_id != sl_res.book.book_id:
                                                with self._sl_lock:
                                                    sl_cfg_cur.active_book_id = sl_res.book.book_id
                                                    self._sl_toc_cache_key = None
                                                    self._sl_toc_cache_val = ""
                                                try:
                                                    save_study_library_config(sl_cfg_cur)
                                                except Exception:
                                                    pass
                                        if callable(notify_sl):
                                            notify_sl()
                                    if sl_res.prompt_addon:
                                        turn_addons.insert(0, sl_res.prompt_addon.strip())
                                    if provider == "gemini" and sl_res.image_bytes:
                                        sv_image_bytes = bytes(sl_res.image_bytes)
                                        sv_image_mime = str(sl_res.image_mime or "image/jpeg")
                                        board_source_image_bytes = sv_image_bytes
                                        board_source_image_mime = sv_image_mime
                                        study_took_vision = True
                                    if sl_res.book is not None:
                                        prim_p = sl_res.pages[0] if sl_res.pages else None
                                        board_source_meta = {
                                            "source_kind": "study_library",
                                            "book_title": str(sl_res.book.title or ""),
                                            "shelf_name": str(sl_res.book.shelf or ""),
                                            "printed_page": prim_p.printed_page if prim_p is not None else None,
                                            "pdf_page": prim_p.pdf_page if prim_p is not None else None,
                                            "total_pages": int(sl_res.book.page_count) if int(sl_res.book.page_count or 0) > 0 else None,
                                            "active_title": "",
                                            "section_title": str(prim_p.heading or "") if prim_p is not None else "",
                                        }
                                    if provider == "gemini" and (sl_res.enable_study_visual or sl_auto_board):
                                        sv_enable_study_filter = True
                                        sv_auto_open_override = sl_auto_board
                            except Exception as sl_exc:
                                self.log(f"⚠️ [공부 서재 검색 오류] {sl_exc}")

                        # If Study Library sent a textbook page to Gemini this turn (or handled live reading),
                        # force the NEXT Screen Vision turn to re-attach a fresh monitor JPEG instead of
                        # deduplicating against the pre-override Screen Vision frame!
                        if study_took_vision or handled_by_study_reader:
                            set_force_fn = getattr(self, "_set_sv_force_next_attach", None)
                            if callable(set_force_fn):
                                set_force_fn(True)

                        # Smart Screen Vision Arbitration: only capture monitor if Study Library did NOT attach a PDF page
                        if (
                            (not handled_by_study_reader)
                            and (not study_took_vision)
                            and sv_is_active
                        ):
                            try:
                                from src.screen_vision import build_screen_turn_addon

                                want_force_attach = bool(
                                    getattr(self, "_get_sv_force_next_attach", lambda: False)()
                                )
                                if peeked_sv_frame is not None:
                                    sv_frame = peeked_sv_frame
                                elif want_force_attach:
                                    try:
                                        sv_frame = self._screen_watcher.capture_for_user_turn(force_attach=True)
                                    except TypeError:
                                        sv_frame = self._screen_watcher.capture_for_user_turn()
                                else:
                                    sv_frame = self._screen_watcher.capture_for_user_turn()
                                if sv_frame is not None:
                                    sv_mode = str(self._screen_watcher.mode)
                                    sv_active_title = str(getattr(sv_frame, "active_title", "") or "")
                                    sv_dedup = bool(getattr(sv_frame, "deduplicated", False))
                                    sv_priv = bool(getattr(sv_frame, "blocked_by_privacy", False))
                                    frame_bytes = (
                                        bytes(sv_frame.jpeg_bytes)
                                        if (
                                            getattr(sv_frame, "jpeg_bytes", None)
                                            and not sv_priv
                                        )
                                        else b""
                                    )
                                    if frame_bytes and want_force_attach:
                                        set_force_fn = getattr(self, "_set_sv_force_next_attach", None)
                                        if callable(set_force_fn):
                                            set_force_fn(False)
                                    screen_addon = str(
                                        build_screen_turn_addon(
                                            char_data=None if use_custom_persona else turn_char,
                                            mode=sv_mode,
                                            trigger_kind=kind,
                                            active_title=sv_active_title,
                                            has_image=bool(frame_bytes),
                                            deduplicated=sv_dedup,
                                            privacy_paused=sv_priv,
                                            reply_lang=reply_lang,
                                            bilingual_inline=bilingual_inline,
                                        )
                                        or ""
                                    )
                                    if screen_addon.strip():
                                        turn_addons.insert(0, screen_addon.strip())
                                    sv_image_bytes = frame_bytes or None
                                    cache_fn = getattr(self, "_cache_sv_turn_frame", None)
                                    if callable(cache_fn):
                                        b_img, b_mime, eff_title = cache_fn(
                                            frame_bytes or None,
                                            active_title=sv_active_title,
                                            image_mime="image/jpeg",
                                            deduplicated=sv_dedup,
                                            blocked_by_privacy=sv_priv,
                                        )
                                        board_source_image_bytes = b_img
                                        board_source_image_mime = b_mime
                                    else:
                                        board_source_image_bytes = frame_bytes or None
                                        eff_title = sv_active_title
                                    build_meta_fn = getattr(self, "_build_screen_vision_source_meta", None)
                                    if callable(build_meta_fn) and not sv_priv:
                                        board_source_meta = build_meta_fn(eff_title)
                                    sv_enable_study_filter = sv_enable_study_filter or bool(sv_mode == "econ_study")
                            except Exception as sv_exc:
                                self.log(f"⚠️ [화면 공유 턴 캡처 오류] {sv_exc}")

                        # Auto Study Board whenever Study Library is enabled + auto_study_board=True on Gemini (EVEN IF Screen Vision is OFF!)
                        if (not handled_by_study_reader) and provider == "gemini" and sl_enabled and sl_auto_board:
                            sv_enable_study_filter = True
                            if sv_auto_open_override is None:
                                sv_auto_open_override = True

                    if not handled_by_study_reader:
                        turn_prefix_addon = "\n\n".join(a for a in turn_addons if a).strip()
                        send_kwargs: dict[str, Any] = {
                            "backend_mode": backend,
                            "api_key": active_api_key,
                            "api_model": active_api_model,
                            "persona_prompt": persona_prompt,
                            "use_japanese_lock": use_jp_lock,
                            "user_text": outgoing_user_text,
                            "on_sentence": _on_sentence,
                            "cancel_event": combined_cancel,
                            "browser_model": browser_model,
                            "thinking_level": chat_thinking,
                            "bilingual_inline": bilingual_inline,
                            "ko_style_guide": ko_style_guide,
                            "on_sentence_pair": _on_sentence_pair if bilingual_inline else None,
                            "jp_beginner_coach": jp_coach_on,
                            "use_korean_lock": use_ko_lock,
                            "memory_context": mem_ctx,
                            "provider": provider,
                            "persona_variant": vcode,
                            "variant_directive": variant_directive,
                            "persona_anchor": persona_anchor,
                            "persona_refresh_block": persona_refresh_block,
                            "temperature": llm_temp,
                            "char_data": None if use_custom_persona else turn_char,
                        }
                        if study_toc:
                            send_kwargs["study_library_toc"] = study_toc
                        if study_notebook_name:
                            send_kwargs["notebook_name"] = study_notebook_name
                        if turn_prefix_addon:
                            send_kwargs["turn_prefix_addon"] = turn_prefix_addon
                        if sv_image_bytes is not None or sv_enable_study_filter:
                            send_kwargs["image_bytes"] = sv_image_bytes if provider == "gemini" else None
                            send_kwargs["image_mime"] = sv_image_mime
                            send_kwargs["enable_study_visual_filter"] = bool(sv_enable_study_filter and provider == "gemini")
                            send_kwargs["study_visual_cb"] = (
                                (
                                    lambda spec, ch=turn_char, ao=sv_auto_open_override, sib=board_source_image_bytes, sim=board_source_image_mime, sm=board_source_meta: self._on_study_visual_from_call(
                                        spec,
                                        turn_char=ch,
                                        auto_open_override=ao,
                                        source_image_bytes=sib,
                                        source_image_mime=sim,
                                        source_meta=sm,
                                    )
                                )
                                if (sv_enable_study_filter and provider == "gemini")
                                else None
                            )
                        reply = self._send_companion_message(send_kwargs)
                        if study_notebook_name:
                            notify_sl_s = getattr(self, "_notify_study_library_ui_changed", None)
                            if callable(notify_sl_s):
                                notify_sl_s()
                if reply and (not combined_cancel.is_set()):
                    with self._turn_interrupt_lock:
                        self._inflight_unspoken_user_turn = None
                    self.log(f"💬 [{short} 응답] {reply}")
                if (turn_spoken_parts or reply) and (not combined_cancel.is_set()):
                    spoken_joined = " ".join(p for p in turn_spoken_parts if p).strip()
                    kr_resolved: list[str] = []
                    for kf in turn_kr_futures:
                        if kf is None:
                            continue
                        try:
                            val = str(kf.result(timeout=1.5) or "").strip()
                            if val:
                                kr_resolved.append(val)
                        except Exception:
                            pass
                    kr_joined = " ".join(kr_resolved).strip()
                    if (not kr_joined) and (not use_ko_lock) and turn_spoken_parts:
                        cached_kr: list[str] = []
                        for p in turn_spoken_parts:
                            try:
                                ck = self.subtitle_translator._cache_key(
                                    p,
                                    turn_char,
                                    persona_variant=vcode,
                                    jp_beginner_coach=jp_coach_on,
                                )
                                cv = self.subtitle_translator._cache_get(ck)
                                if cv:
                                    cached_kr.append(cv)
                            except Exception:
                                pass
                        if cached_kr:
                            kr_joined = " ".join(cached_kr).strip()
                    clean_reply_fallback = str(reply or "")
                    if "[STUDY_VISUAL]" in clean_reply_fallback.upper():
                        try:
                            from src.controller.llm_stream_parsers import _strip_study_visual_for_storage

                            clean_reply_fallback = _strip_study_visual_for_storage(clean_reply_fallback)
                        except Exception:
                            pass
                    if use_ko_lock:
                        jp_save = spoken_joined or strip_voice_persona_tags(clean_reply_fallback)
                        kr_save = jp_save
                    else:
                        jp_save = spoken_joined or strip_voice_persona_tags(clean_reply_fallback)
                        kr_save = kr_joined
                    drift_info = getattr(self.gemini_mgr, "last_turn_register_drift", None)
                    had_register_drift = bool(isinstance(drift_info, dict) and drift_info.get("drifted"))
                    self._record_memory_turn(
                        role="assistant",
                        jp_text=jp_save,
                        kr_text=kr_save,
                        is_proactive_ping=(kind in ("ping", "screen_react", "study_checkin")),
                        register_drift=had_register_drift,
                    )
            except Exception as exc:
                prime_err = exc
                still_mine = (
                    (not combined_cancel.is_set())
                    and self.companion_running
                    and (session_id is None or session_id == self._companion_session_id)
                )
                if still_mine:
                    with self._turn_interrupt_lock:
                        self._inflight_unspoken_user_turn = None
                    err_kind, _cls_safe, short_reason = self._classify_companion_error(provider, backend, exc)
                    safe_err, user_notice = self._format_companion_error_notice(provider, backend, exc)
                    self.log(f"[{short} 연동 오류] {safe_err}")

                    if kind == "prime" and self._call_ui_state == "calling":
                        if err_kind in ("login", "challenge") and backend == "browser":
                            self._ringback_state.pause()
                            self._companion_session_ready = False
                            try:
                                self.gemini_mgr.browser.set_window_visible(True)
                            except Exception:
                                pass
                            self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                            cur_sid = self._companion_session_id if session_id is None else session_id
                            self._schedule_ui(
                                lambda sid=cur_sid, pr=provider, k=err_kind, d=short_reason: self._enter_auth_recovery_ui(
                                    sid,
                                    pr,
                                    kind=k,
                                    detail=d,
                                )
                            )
                        else:
                            self._ringback_state.stop()
                            err_title = (
                                f"⏱️ {short} 첫인사 응답 시간 초과"
                                if err_kind == "timeout"
                                else f"⚠️ {short} 첫인사 연결 실패"
                            )
                            cur_sid = self._companion_session_id if session_id is None else session_id
                            self._schedule_ui(
                                lambda sid=cur_sid, pr=provider, b=backend, t=err_title, d=user_notice: self._enter_calling_error_ui(
                                    sid,
                                    pr,
                                    backend=b,
                                    title=t,
                                    detail=d,
                                )
                            )
                    else:
                        if getattr(self, "_momotalk_char_activated", False):
                            def _append_err_sub(notice_txt: str = user_notice, prov_short: str = short) -> None:
                                self._subtitle_seq += 1
                                self._append_subtitle_entry_fast(
                                    SubtitleEntry(
                                        entry_id=self._subtitle_seq,
                                        char_id="__system__",
                                        char_name_kr=f"{prov_short} 연결 안내",
                                        char_name_jp="",
                                        jp_text=notice_txt,
                                        kr_text=notice_txt,
                                        is_turn_start=True,
                                    )
                                )

                            self._schedule_ui(_append_err_sub)
                        if err_kind in ("login", "challenge") and backend == "browser":
                            self._companion_session_ready = False
                            try:
                                self.gemini_mgr.browser.set_window_visible(True)
                            except Exception:
                                pass
                            self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                            cur_sid = self._companion_session_id if session_id is None else session_id
                            self._schedule_ui(
                                lambda sid=cur_sid, pr=provider, k=err_kind, d=short_reason: self._enter_auth_recovery_ui(
                                    sid,
                                    pr,
                                    kind=k,
                                    detail=d,
                                )
                            )
            finally:
                still_mine = (
                    (not combined_cancel.is_set())
                    and self.companion_running
                    and (session_id is None or session_id == self._companion_session_id)
                )
                prime_ok = bool(emitted_tts_any or (reply and str(reply).strip()))
                if kind == "prime" and still_mine:
                    if prime_err is None and prime_ok:
                        if self._call_ui_state == "calling":
                            self._ringback_state.stop()
                            cur_sid = self._companion_session_id if session_id is None else session_id
                            self._schedule_ui(lambda sid=cur_sid: self._on_call_connected_ui(expected_session_id=sid))
                    elif prime_err is None and (not prime_ok):
                        self.log(f"[{short} 응답 비어 있음] 첫인사 응답이 비어 있어 통화를 연결하지 않았습니다.")
                        if self._call_ui_state == "calling":
                            self._ringback_state.stop()
                            empty_detail = (
                                f"{short} 첫인사 응답을 받지 못했습니다. [🌐 {short} 창 보기]로 로그인·보안 확인·팝업을 확인하거나 [🔄 다시 시도]를 눌러 주세요."
                                if backend == "browser"
                                else f"{short} API 응답이 비어 있습니다. 모델/추론 설정을 확인하거나 [🔄 다시 시도]를 눌러 주세요."
                            )
                            cur_sid = self._companion_session_id if session_id is None else session_id
                            self._schedule_ui(
                                lambda sid=cur_sid, pr=provider, b=backend, d=empty_detail: self._enter_calling_error_ui(
                                    sid,
                                    pr,
                                    backend=b,
                                    title=f"⚠️ {AI_PROVIDER_SHORT_NAMES[pr]} 첫인사 응답 없음",
                                    detail=d,
                                )
                            )
                        elif getattr(self, "_momotalk_char_activated", False):
                            empty_sub = f"{short}에서 빈 응답이 반환되었습니다. 잠시 후 다시 말씀하시거나 [🔄] 버튼으로 대화를 새로 시작해 주세요."
                            self._schedule_ui(
                                lambda msg=empty_sub, ps=short: (
                                    setattr(self, "_subtitle_seq", self._subtitle_seq + 1),
                                    self._append_subtitle_entry_fast(
                                        SubtitleEntry(
                                            entry_id=self._subtitle_seq,
                                            char_id="__system__",
                                            char_name_kr=f"{ps} 연결 안내",
                                            char_name_jp="",
                                            jp_text=msg,
                                            kr_text=msg,
                                            is_turn_start=True,
                                        )
                                    ),
                                )
                            )
                self._wait_for_audio_drain_and_idle(
                    expected_turn_seq=my_turn_seq,
                    interrupt_event=cur_turn_cancel,
                    session_id=session_id,
                )
                if self._screen_watcher is not None:
                    try:
                        self._screen_watcher.mark_turn_activity()
                    except Exception:
                        pass
                if (
                    kind == "prime"
                    and prime_err is None
                    and prime_ok
                    and backend == "browser"
                    and (not combined_cancel.is_set())
                    and self.companion_running
                    and (session_id is None or session_id == self._companion_session_id)
                    and not self._is_valid_synced_web_models(self._get_active_account_web_models(provider), provider)
                ):
                    self._discover_web_models_async(provider=provider, only_when_idle=True)

    def _companion_watchdog_loop(self, *, session_id: int | None = None) -> None:
        last_ui = 0.0
        last_ui_pair: tuple[str, str] | None = None
        while self.companion_running and (session_id is None or session_id == self._companion_session_id):
            now = time.monotonic()
            if (
                self._companion_session_ready
                and (not self._companion_mic_error)
                and self._call_ui_state == "connected"
                and (not bool(getattr(self, "_is_study_library_reading_active", lambda: False)()))
            ):
                with self._turn_interrupt_lock:
                    if self.companion_sm.tick(now):
                        ping_seq = self.companion_sm.current_turn_seq
                        self._enqueue_companion_turn("ping", IDLE_PING_TOKEN, revert_turn_seq=ping_seq)

            if (now - last_ui) >= 0.25:
                last_ui = now
                if self._companion_mic_error:
                    msg = f"⚠️ {self._companion_mic_error}"
                    col = "#dc2626"
                elif not self._companion_session_ready:
                    cur_short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
                    if self.gemini_mgr.browser.login_mode_active:
                        msg = f"🔑 {cur_short} 로그인/보안 확인 대기 중 ([✅ 확인 완료] 클릭)"
                        col = "#d97706"
                    else:
                        msg = f"🔄 {cur_short} 세션 준비 중..."
                        col = "#d97706"
                else:
                    st = self.companion_sm.get_status(now)
                    if st.state == CompanionState.IDLE:
                        if st.proactive_enabled:
                            msg = (
                                f"🟢 대기 중 (IDLE) — 무음 {int(st.elapsed_idle_sec)}/{int(st.target_idle_sec)}s "
                                f"(선톡 {st.consecutive_pings}/{st.max_pings})"
                            )
                            col = "#0f766e"
                        else:
                            msg = "🟢 대기 중 (IDLE) — 선톡 꺼짐"
                            col = "#0f766e"
                    elif st.state == CompanionState.LISTENING:
                        msg = "🎙️ 사용자 말하기 (LISTENING — 타이머 초기화)"
                        col = "#16a34a"
                    elif st.state == CompanionState.THINKING:
                        cur_short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
                        msg = f"🧠 {cur_short} 응답 중 (THINKING)"
                        col = "#d97706"
                    elif st.state == CompanionState.SPEAKING:
                        msg = "🔊 Fish Audio 재생 중 (SPEAKING)"
                        col = "#2563eb"
                    else:
                        msg = "⏸ 자리 비움 (AFK — 말을 걸면 재개)"
                        col = "#dc2626"

                if (msg, col) != last_ui_pair:
                    last_ui_pair = (msg, col)
                    def _upd(m=msg, c=col) -> None:
                        self.companion_state_var.set(m)
                        self.lbl_companion_state.config(fg=c)

                    self._schedule_ui(_upd)
            time.sleep(0.15)

    def _cleanup_on_exit(self) -> None:
        self._closing = True
        with self._companion_session_lock:
            self._companion_session_id += 1
            self._audio_session_id += 1
        with self._whisper_lock:
            self._whisper_load_gen += 1
        self.running = False
        self.companion_running = False
        self._stop_keepalive_event.set()
        if not getattr(self, "_colab_exit_release_invoked_by_close", False):
            try:
                self._auto_release_colab_gpu_on_close(force_during_closing=True)
            except Exception:
                pass
        try:
            stop_all_ssh = getattr(_br_attr("colab_s2pro_backend"), "stop_all_colab_ssh_tunnels", None)
            if callable(stop_all_ssh):
                stop_all_ssh()
        except Exception:
            pass
        try:
            lproc = getattr(self, "_colab_launcher_proc", None)
            self._colab_launcher_proc = None
            if lproc is not None and lproc.poll() is None:
                lproc.terminate()
        except Exception:
            pass
        try:
            self._cleanup_story_dub()
        except Exception:
            pass
        try:
            self._cleanup_study_library()
        except Exception:
            pass
        try:
            clear_sv_cache_exit = getattr(self, "_clear_sv_frame_cache", None)
            if callable(clear_sv_cache_exit):
                clear_sv_cache_exit()
        except Exception:
            pass
        try:
            self._cleanup_screen_vision()
        except Exception:
            pass
        if threading.current_thread() is threading.main_thread():
            try:
                vr_dlg = getattr(self, "_voice_reader_studio_dlg", None)
                self._voice_reader_studio_dlg = None
                if vr_dlg is not None and vr_dlg.winfo_exists():
                    vr_dlg.destroy()
            except Exception:
                pass
        else:
            self._voice_reader_studio_dlg = None
        try:
            self._companion_cancel_event.set()
        except Exception:
            pass
        try:
            with self._turn_interrupt_lock:
                self._active_turn_interrupt.set()
                self._drain_companion_turn_queue()
            self._companion_turn_wakeup.set()
        except Exception:
            pass
        self._abort_active_browser_prompt()
        try:
            self._finalize_active_memory_session(run_summary=False)
        except Exception:
            pass
        self._stop_momotalk_asset_worker(join_timeout=2.0)
        if threading.current_thread() is threading.main_thread():
            self._cancel_pending_after_timers()
        try:
            self._ringback_state.stop()
        except Exception:
            pass
        try:
            self.abort_current_playback()
        except Exception:
            pass
        try:
            ex = getattr(self, "tts_executor", None)
            self.tts_executor = None
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        try:
            self.mic_stt.stop()
        except Exception:
            pass
        try:
            # Run browser/client teardown with a bounded join so closing the app never hangs on _io_lock
            close_thr = threading.Thread(target=self.gemini_mgr.close, daemon=True, name="gemini-close-exit")
            close_thr.start()
            close_thr.join(timeout=2.5)
        except Exception:
            pass
        try:
            self.subtitle_translator.close()
        except Exception:
            pass
        try:
            if getattr(self, "fish_mcp_backend", None) is not None:
                self.fish_mcp_backend.close()
        except Exception:
            pass
        try:
            if getattr(self, "colab_s2pro_backend", None) is not None:
                self.colab_s2pro_backend.close()
        except Exception:
            pass
        try:
            self._clear_drama3_ref_bundle_cache()
            if getattr(self, "colab_drama3_backend", None) is not None:
                self.colab_drama3_backend.close()
        except Exception:
            pass
        try:
            with self._http_client_lock:
                hc = self._http_client
                self._http_client = None
            if hc is not None:
                hc.close()
        except Exception:
            pass
        try:
            bg_lock = getattr(self, "_startup_bg_threads_lock", None)
            if bg_lock is not None:
                with bg_lock:
                    bg_threads = list(getattr(self, "_startup_bg_threads", ()))
                    self._startup_bg_threads.clear()
            else:
                bg_threads = []
            cur_t = threading.current_thread()
            join_deadline = time.monotonic() + 0.8
            for th in bg_threads:
                is_alive_fn = getattr(th, "is_alive", None)
                join_fn = getattr(th, "join", None)
                if th is None or th is cur_t or not callable(is_alive_fn) or not is_alive_fn():
                    continue
                rem = join_deadline - time.monotonic()
                if rem <= 0.0:
                    break
                if callable(join_fn):
                    try:
                        join_fn(timeout=min(0.25, rem))
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            ui_q = getattr(self, "_ui_queue", None)
            if ui_q is not None:
                while True:
                    try:
                        ui_q.get_nowait()
                    except queue.Empty:
                        break
        except Exception:
            pass
        try:
            atexit.unregister(self._cleanup_on_exit)
        except Exception:
            pass
        if not getattr(self, "_signal_exit_in_progress", False):
            self._uninstall_process_exit_handlers()
        _br_attr("_remove_bridge_pid_file")()

    def _maybe_prompt_colab_gpu_release_on_close(self) -> None:
        """
        On interactive window close, if Colab S2-Pro is enabled with a configured URL+token
        and a fast bounded liveness check (<=2.0s) confirms the server is currently online,
        offer 1-click remote GPU shutdown before exiting. Never prompts or blocks in headless/test
        mode or when Colab is disabled/offline.
        """
        if getattr(self, "_closing", False):
            return
        if os.environ.get("VOICE_COMPANION_HEADLESS", "").strip() == "1":
            return
        if not self._is_colab_s2pro_enabled():
            return
        if not str(self.cfg.get("colab_s2pro_api_key", "") or "").strip():
            return
        root = getattr(self, "root", None)
        if root is None:
            return
        try:
            if (not root.winfo_exists()) or (not root.winfo_viewable()):
                return
        except Exception:
            return

        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is None:
            return

        # Strictly bounded <=2.0s liveness probe so offline/unreachable tunnels never stall app exit
        reachable = [False]

        def _probe() -> None:
            try:
                ok, _rtt = backend.ping_health(timeout=2.0)
                reachable[0] = bool(ok)
            except Exception:
                reachable[0] = False

        probe_th = threading.Thread(target=_probe, daemon=True, name="colab-exit-probe")
        probe_th.start()
        probe_th.join(timeout=2.2)
        if not reachable[0]:
            return

        try:
            should_release = messagebox.askyesno(
                "Colab GPU 반납 확인",
                "Colab S2-Pro GPU 서버가 아직 켜져 있습니다.\n"
                "지금 원격으로 종료하고 GPU를 반납할까요?\n"
                "('아니요'를 선택해도 프로그램 종료 시 자동 반납되며, 비정상 종료 시 30분 안전장치가 작동합니다)",
                parent=root,
            )
        except Exception:
            return
        if not should_release:
            return

        # Bounded shutdown request so app exit remains snappy even if tunnel tears down immediately
        def _shutdown() -> None:
            try:
                self.colab_s2pro_shutdown_gpu(unassign=True, timeout=6.0)
            except Exception:
                pass

        sd_th = threading.Thread(target=_shutdown, daemon=True, name="colab-exit-shutdown")
        sd_th.start()
        sd_th.join(timeout=6.5)

    def _auto_release_colab_gpu_on_close(
        self,
        *,
        force_during_closing: bool = False,
        max_wait_sec: float | None = None,
    ) -> bool:
        """
        Automatically disconnect and return active Colab GPU runtimes — BOTH S2-Pro (+ local Colab
        CLI `ba-s2pro` session) AND Drama 3 — when the user closes the application (no popup!).
        Sends `POST /v1/admin/shutdown` directly (no fragile `/v1/health` pre-gate that fails while
        GPU is busy), falls back to `stop_local_cli_session_if_present()` for S2-Pro even when the
        Cloudflare tunnel is unreachable/rotated, and uses an atomic once-guard + bounded timeout
        so closing is idempotent and never hangs indefinitely.
        """
        if getattr(self, "_skip_colab_shutdown_on_exit", False):
            return False
        if (not force_during_closing) and getattr(self, "_closing", False):
            return False
        if os.environ.get("VOICE_COMPANION_HEADLESS", "").strip() == "1":
            return False

        cfg = getattr(self, "cfg", None)
        colab_enabled = False
        try:
            colab_enabled = bool(self._is_colab_s2pro_enabled())
        except Exception:
            colab_enabled = False
        cfg_colab_flag = bool(cfg.get("colab_s2pro_enabled", False)) if isinstance(cfg, dict) else False
        session_started = bool(getattr(self, "_colab_session_started_in_app", False))
        pres_s2_meta = getattr(self, "_s2pro_preserved_session", None)
        if not isinstance(pres_s2_meta, dict) and isinstance(cfg, dict):
            cand_p_s2 = cfg.get("colab_s2pro_preserved_session")
            pres_s2_meta = cand_p_s2 if isinstance(cand_p_s2, dict) else None
        has_preserved_s2 = bool(
            isinstance(pres_s2_meta, dict)
            and (pres_s2_meta.get("session_id") or pres_s2_meta.get("endpoint") or pres_s2_meta.get("gpu_type"))
        )
        pres_s2_ep = str((pres_s2_meta or {}).get("endpoint") or "").strip() if isinstance(pres_s2_meta, dict) else ""
        s2pro_eligible = bool(colab_enabled or cfg_colab_flag or session_started or has_preserved_s2)

        backend = self._get_colab_s2pro_backend() if s2pro_eligible else None
        api_key = str(cfg.get("colab_s2pro_api_key", "") or "").strip() if isinstance(cfg, dict) else ""
        backend_configured = False
        if backend is not None:
            try:
                backend_configured = bool(getattr(backend, "is_configured", lambda: False)())
            except Exception:
                backend_configured = False
        can_http_shutdown = bool(
            s2pro_eligible and (colab_enabled or session_started) and api_key and backend is not None and backend_configured
        )

        has_local_cli = False
        if s2pro_eligible:
            has_local_fn = getattr(_br_attr("colab_s2pro_backend"), "_has_local_colab_cli_session", None)
            if callable(has_local_fn):
                try:
                    has_local_cli = bool(has_local_fn())
                except Exception:
                    has_local_cli = False
        need_s2pro_cli_cleanup = bool(has_local_cli or has_preserved_s2)

        # Immediately cancel any in-flight Drama 3 auto-connect (including app-owned background worker)
        # and wait briefly for it to interrupt `colab new` / unwind cleanly so it NEVER orphans a GPU (`N5`)!
        for _ev_attr in ("_colab_drama3_auto_connect_cancel_ev", "_drama3_bg_cancel_event"):
            _ev_obj = getattr(self, _ev_attr, None)
            if _ev_obj is not None:
                try:
                    _ev_obj.set()
                except Exception:
                    pass
        d3_bg_th = getattr(self, "_drama3_bg_thread", None)
        if d3_bg_th is not None and d3_bg_th is not threading.current_thread():
            try:
                if d3_bg_th.is_alive():
                    bg_wait = 3.0 if max_wait_sec is None else max(0.5, min(3.0, float(max_wait_sec) * 0.4))
                    d3_bg_th.join(timeout=bg_wait)
            except Exception:
                pass

        # Independently check whether a Colab Drama 3 GPU session (HTTP or local `ba-drama3` CLI) needs teardown
        can_drama3_shutdown = False
        d3_http_active = False
        has_local_drama3_cli = False
        d3_backend = None
        has_preserved_d3 = False
        if self.is_drama3_available():
            pres_d3_meta = getattr(self, "_drama3_preserved_session", None)
            if not isinstance(pres_d3_meta, dict) and isinstance(cfg, dict):
                cand_p_d3 = cfg.get("colab_drama3_preserved_session")
                pres_d3_meta = cand_p_d3 if isinstance(cand_p_d3, dict) else None
            has_preserved_d3 = bool(
                isinstance(pres_d3_meta, dict)
                and (pres_d3_meta.get("session_id") or pres_d3_meta.get("endpoint") or pres_d3_meta.get("gpu_type"))
            )
            has_d3_cli_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
            if callable(has_d3_cli_fn):
                try:
                    has_local_drama3_cli = bool(has_d3_cli_fn())
                except Exception:
                    has_local_drama3_cli = False
            d3_backend = self._get_colab_drama3_backend()
            d3_key = str(cfg.get("colab_drama3_api_key", "") or "").strip() if isinstance(cfg, dict) else ""
            d3_configured = False
            if d3_backend is not None and d3_key:
                try:
                    d3_configured = bool(getattr(d3_backend, "is_configured", lambda: False)())
                except Exception:
                    d3_configured = False
            if d3_configured:
                d3_cached = self._get_drama3_status_cache() or {}
                d3_last_info = getattr(d3_backend, "last_health_info", None)
                d3_http_active = bool(
                    getattr(self, "_colab_drama3_session_active", False)
                    or (bool(cfg.get("colab_drama3_session_active", False)) if isinstance(cfg, dict) else False)
                    or bool(d3_cached.get("online", False))
                    or (
                        (not bool(getattr(self, "_colab_drama3_offline_warned", False)))
                        and isinstance(d3_last_info, dict)
                        and bool(d3_last_info.get("ok"))
                    )
                )
                can_drama3_shutdown = d3_http_active
            if has_local_drama3_cli or has_preserved_d3:
                can_drama3_shutdown = True

        if (not can_http_shutdown) and (not need_s2pro_cli_cleanup) and (not can_drama3_shutdown):
            return False

        rel_lock = getattr(self, "_colab_exit_release_lock", None)
        if rel_lock is not None:
            with rel_lock:
                if getattr(self, "_colab_exit_release_done", False):
                    return False
                self._colab_exit_release_done = True
        else:
            if getattr(self, "_colab_exit_release_done", False):
                return False
            self._colab_exit_release_done = True

        # Immediately stop keepalive daemon so no heartbeat or CLI touch races with remote shutdown
        stop_ev = getattr(self, "_stop_keepalive_event", None)
        if stop_ev is not None:
            try:
                stop_ev.set()
            except Exception:
                pass

        # Best-effort visual status feedback on window title so user sees clean Colab teardown
        if threading.current_thread() is threading.main_thread():
            root = getattr(self, "root", None)
            if root is not None:
                try:
                    if root.winfo_exists():
                        root.title(f"{APP_DISPLAY_NAME} — Colab GPU 연결 종료 중...")
                        root.update_idletasks()
                except Exception:
                    pass

        http_timeout = 6.0 if max_wait_sec is None else max(1.5, min(6.0, float(max_wait_sec) * 0.6))
        default_join = 14.0 if (need_s2pro_cli_cleanup or has_local_drama3_cli or has_preserved_d3) else 7.0
        join_timeout = default_join if max_wait_sec is None else max(2.0, float(max_wait_sec))

        released_s2pro = [False]
        released_drama3 = [False]
        worker_threads: list[threading.Thread] = []

        if can_http_shutdown or need_s2pro_cli_cleanup:
            def _shutdown_s2pro() -> None:
                try:
                    if can_http_shutdown:
                        ok_sd, _msg_sd = self.colab_s2pro_shutdown_gpu(unassign=True, timeout=http_timeout)
                        released_s2pro[0] = bool(ok_sd)
                    elif need_s2pro_cli_cleanup:
                        ok_cli = False
                        stop_cli_fn = getattr(backend, "stop_local_cli_session_if_present", None) if backend is not None else None
                        cli_budget = max(4.0, join_timeout - 1.0)
                        s2_mod_sd = _br_attr("colab_s2pro_backend")
                        resolve_fn = getattr(s2_mod_sd, "resolve_colab_cli_bin", None)
                        raw_stop_fn = getattr(s2_mod_sd, "stop_colab_cli_session", None)
                        unassign_s2_fn = getattr(s2_mod_sd, "unassign_colab_cli_endpoint", None)
                        cbin = resolve_fn() if callable(resolve_fn) else None
                        if has_local_cli and callable(stop_cli_fn):
                            ok_cli, _msg_cli = stop_cli_fn(timeout_sec=cli_budget)
                        elif cbin and callable(raw_stop_fn):
                            ok_cli, _msg_cli = raw_stop_fn(colab_bin=cbin, timeout_sec=cli_budget)
                        if (not ok_cli) and pres_s2_ep and callable(unassign_s2_fn):
                            ok_un, _msg_un = unassign_s2_fn(pres_s2_ep, colab_bin=cbin, timeout_sec=cli_budget)
                            if ok_un:
                                ok_cli = True
                        released_s2pro[0] = bool(ok_cli)
                        if ok_cli:
                            self._colab_session_started_in_app = False
                            try:
                                self._s2pro_preserved_session = None
                            except Exception:
                                pass
                            if isinstance(cfg, dict):
                                lock = getattr(self, "_cfg_persist_lock", None)
                                try:
                                    if lock is not None:
                                        with lock:
                                            cfg["colab_s2pro_enabled"] = False
                                            cfg.pop("colab_s2pro_preserved_session", None)
                                            _br_attr("save_user_config", save_user_config)(cfg)
                                    else:
                                        cfg["colab_s2pro_enabled"] = False
                                        cfg.pop("colab_s2pro_preserved_session", None)
                                        _br_attr("save_user_config", save_user_config)(cfg)
                                except Exception:
                                    pass
                except Exception:
                    released_s2pro[0] = False

            s2_th = threading.Thread(target=_shutdown_s2pro, daemon=True, name="colab-exit-auto-shutdown")
            worker_threads.append(s2_th)

        if can_drama3_shutdown:
            def _shutdown_drama3() -> None:
                try:
                    if d3_http_active or has_preserved_d3:
                        sd_fn = getattr(self, "shutdown_colab_drama3", None)
                        if callable(sd_fn):
                            sd_kw = self._filter_supported_kwargs(
                                sd_fn,
                                {"unassign": True, "timeout": http_timeout},
                            )
                            res = sd_fn(**sd_kw)
                            released_drama3[0] = bool(res.get("ok")) if isinstance(res, dict) else bool(res)
                    elif has_local_drama3_cli:
                        cli_budget = max(4.0, join_timeout - 1.0)
                        stop_local_fn = (
                            getattr(d3_backend, "stop_local_cli_session_if_present", None)
                            if d3_backend is not None
                            else None
                        )
                        if callable(stop_local_fn):
                            ok_d3_cli, _m = stop_local_fn(timeout_sec=cli_budget)
                            released_drama3[0] = bool(ok_d3_cli)
                        else:
                            stop_fn = getattr(_br_attr("colab_drama3_backend"), "stop_colab_cli_drama3_session", None)
                            res_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
                            cbin = res_fn() if callable(res_fn) else None
                            if cbin and callable(stop_fn):
                                ok_d3_cli, _m = stop_fn(colab_bin=cbin, timeout_sec=cli_budget)
                                released_drama3[0] = bool(ok_d3_cli)
                        if released_drama3[0]:
                            self._mark_colab_drama3_session_active(False)
                except Exception:
                    released_drama3[0] = False

            d3_th = threading.Thread(target=_shutdown_drama3, daemon=True, name="colab-drama3-exit-auto-shutdown")
            worker_threads.append(d3_th)

        deadline = time.monotonic() + join_timeout
        for th in worker_threads:
            th.start()
        for th in worker_threads:
            rem = max(0.05, deadline - time.monotonic())
            th.join(timeout=rem)
        return bool(released_s2pro[0] or released_drama3[0])

    def _handle_process_exit_signal(
        self,
        *,
        reason: str = "signal",
        max_wait_sec: float | None = None,
        exit_process: bool = True,
    ) -> None:
        """
        Idempotent exit entrypoint for SIGINT / SIGTERM / Windows console close events so Colab GPU
        and local CLI sessions are released cleanly even when closed outside WM_DELETE_WINDOW.
        """
        sig_lock = getattr(self, "_signal_exit_lock", None)
        cur_tid = threading.get_ident()
        already_done = False
        acquired = False
        if sig_lock is not None:
            if getattr(self, "_signal_exit_owner_tid", 0) == cur_tid:
                return
            acquired = sig_lock.acquire(timeout=max(2.0, float(max_wait_sec or 8.0) + 1.0))
            if not acquired:
                if exit_process:
                    os._exit(0)
                return
            try:
                if getattr(self, "_signal_exit_in_progress", False):
                    already_done = True
                else:
                    self._signal_exit_in_progress = True
                    self._signal_exit_owner_tid = cur_tid
            except Exception:
                sig_lock.release()
                raise
        else:
            if getattr(self, "_signal_exit_in_progress", False):
                already_done = True
            else:
                self._signal_exit_in_progress = True

        try:
            if not already_done:
                try:
                    self._auto_release_colab_gpu_on_close(
                        force_during_closing=True,
                        max_wait_sec=max_wait_sec,
                    )
                except Exception:
                    pass
                self._colab_exit_release_invoked_by_close = True
                try:
                    self._cleanup_on_exit()
                except Exception:
                    pass
        finally:
            if acquired and sig_lock is not None:
                if getattr(self, "_signal_exit_owner_tid", 0) == cur_tid:
                    self._signal_exit_owner_tid = 0
                sig_lock.release()

        if exit_process:
            try:
                if threading.current_thread() is threading.main_thread() and getattr(self, "root", None) is not None:
                    self.root.destroy()
            except Exception:
                pass
            os._exit(0)

    def _install_process_exit_handlers(self) -> None:
        """Register SIGINT/SIGTERM/SIGBREAK and Windows SetConsoleCtrlHandler hooks (invoked from main() only)."""
        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                sig_val = getattr(signal, sig_name, None)
                if sig_val is None:
                    continue
                try:
                    signal.signal(
                        sig_val,
                        lambda _sn, _fr, _name=sig_name: self._handle_process_exit_signal(
                            reason=_name,
                            max_wait_sec=8.0,
                            exit_process=True,
                        ),
                    )
                except Exception:
                    pass
        if os.name == "nt" and getattr(self, "_win_console_ctrl_handler", None) is None:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                HANDLER_ROUTINE = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)
                k32.SetConsoleCtrlHandler.argtypes = [HANDLER_ROUTINE, ctypes.c_int]
                k32.SetConsoleCtrlHandler.restype = ctypes.c_int

                def _ctrl_cb(ctrl_type: int) -> int:
                    # Handle only 2=CTRL_CLOSE, 5=CTRL_LOGOFF, 6=CTRL_SHUTDOWN here so
                    # 0=CTRL_C and 1=CTRL_BREAK flow directly to SIGINT/SIGBREAK on the main thread.
                    if ctrl_type in (2, 5, 6):
                        # Windows gives ~5s for CTRL_CLOSE/LOGOFF/SHUTDOWN before hard-terminating
                        self._handle_process_exit_signal(
                            reason=f"win_ctrl_{ctrl_type}",
                            max_wait_sec=4.2,
                            exit_process=False,
                        )
                    return 0

                cb = HANDLER_ROUTINE(_ctrl_cb)
                if k32.SetConsoleCtrlHandler(cb, 1):
                    self._win_console_ctrl_handler = cb
            except Exception:
                pass

    def _uninstall_process_exit_handlers(self) -> None:
        cb = getattr(self, "_win_console_ctrl_handler", None)
        if cb is not None:
            self._win_console_ctrl_handler = None
            if os.name == "nt":
                try:
                    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    k32.SetConsoleCtrlHandler(cb, 0)
                except Exception:
                    pass

    def restart_preserving_colab(self, *, open_studio: bool = True) -> bool:
        """
        Relaunch this PC app cleanly WITHOUT disconnecting or shutting down any active
        Colab S2-Pro or Colab Drama 3 GPU session, passing `--wait-pid` so the new process
        cleanly takes over the single-instance lock and reuses the live Colab connection.
        """
        try:
            self._skip_colab_shutdown_on_exit = True
            self._colab_exit_release_invoked_by_close = True
            # A1-4 fix: Always launch `aru_fish_bridge.py` (NOT `bridge_companion_mixin.py`!)
            br_file = _br_attr("__file__", "")
            entry_script = Path(br_file).resolve() if br_file else (ROOT_DIR / "src" / "controller" / "aru_fish_bridge.py").resolve()
            if entry_script.name != "aru_fish_bridge.py":
                entry_script = (ROOT_DIR / "src" / "controller" / "aru_fish_bridge.py").resolve()
            cmd = [sys.executable, str(entry_script), f"--wait-pid={os.getpid()}"]
            if open_studio:
                cmd.append("--open-studio")
            if self._is_colab_s2pro_enabled():
                cmd.append("--colab-s2pro")
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                close_fds=(os.name != "nt"),
                creationflags=creation_flags,
            )
            self.log("🔄 [코랩 연결 유지 재시작] Colab GPU 연결을 유지한 채 PC 앱을 새 버전으로 다시 엽니다...")
            self._cleanup_on_exit()
            try:
                self.root.destroy()
            except Exception:
                pass
            os._exit(0)
        except Exception as exc:
            self._skip_colab_shutdown_on_exit = False
            self._colab_exit_release_invoked_by_close = False
            self.log(f"⚠️ [코랩 유지 재시작 실패] {_redact_secrets(str(exc))}")
            return False

    def _on_app_closing(self) -> None:
        self._auto_release_colab_gpu_on_close()
        self._colab_exit_release_invoked_by_close = True
        self._cleanup_on_exit()
        try:
            self.root.destroy()
        except Exception:
            pass
        os._exit(0)
