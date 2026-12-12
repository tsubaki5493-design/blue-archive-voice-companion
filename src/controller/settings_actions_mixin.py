"""
Settings Dialog Event & Async Action Handlers (`SettingsActionsMixin`)
----------------------------------------------------------------------
Extracted from `settings_dialog.py` (Phase 3 modularization). Houses live app variable
sync, provider/model switching, Steam extraction, Fish MCP auth, and optional Colab
S2-Pro connection/Drive discovery/GPU shutdown handlers.
"""

from __future__ import annotations

import os
import subprocess
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import pyperclip

from src.controller.gemini_connector import (
    AI_PROVIDER_LABELS,
    AI_PROVIDER_SHORT_NAMES,
    OfficialClaudeApiBackend,
    OfficialGeminiApiBackend,
    OfficialOpenAIApiBackend,
    coerce_safe_api_model_id,
    extract_safe_api_model_id,
    get_provider_api_models,
    get_provider_default_api_model,
    get_provider_default_browser_model,
    normalize_ai_provider,
    pick_best_gemini_free_model,
)
from src.controller.settings_tabs_mixin import (
    AUTO_VOICE_PROF_LABEL_TO_CODE,
    AUTO_VOICE_VIS_LABEL_TO_CODE,
    BOOST_LABEL_TO_VAL,
    FISH_MODEL_HEADERS,
    PERSONA_LABEL_TO_CODE,
    SPEED_LABEL_TO_CODE,
    _build_api_warning_text,
    _clean_ref_id,
    _sanitize_single_line_secret,
    _sd_attr,
    _validate_user_selectors_path,
    open_safe_external_url,
)
from src.controller.subtitle_translator import (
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
)
from src.utils.settings_recovery import (
    extract_google_drive_id,
    is_virtual_loopback_mic_label,
)


class SettingsActionsMixin:
    """Live sync, validation, provider switching, and background worker actions for `SettingsDialog`."""

    # ------------------------------------------------------------------ Helpers
    def _push_live_app_vars(self, push_key_ref: bool = False, sync_variant: bool = False) -> None:
        if self.app is None:
            return
        if sync_variant and hasattr(self.app, "persona_variant_var"):
            new_var_label = self.persona_variant_var.get()
            old_var_label = self.app.persona_variant_var.get()
            self.app.persona_variant_var.set(new_var_label)
            if new_var_label != old_var_label:
                if hasattr(self.app, "_refresh_momotalk_header_and_cards"):
                    self.app._refresh_momotalk_header_and_cards()
                if hasattr(self.app, "_on_active_persona_potentially_changed"):
                    self.app._on_active_persona_potentially_changed("페르소나 해석 버전 변경")
        if hasattr(self.app, "proactive_prompt_var"):
            self.app.proactive_prompt_var.set(bool(self.proactive_prompt_var.get()))
        if hasattr(self.app, "reply_language_var"):
            rlang_val = "ko" if self.reply_language_var.get() == "ko" else "ja"
            self.app.reply_language_var.set(rlang_val)
            if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
                self.app.cfg["reply_language"] = rlang_val
            if hasattr(self.app, "_update_reply_language_toggle_style"):
                self.app._update_reply_language_toggle_style()
        if hasattr(self.app, "jp_beginner_coach_var"):
            self.app.jp_beginner_coach_var.set(bool(self.jp_beginner_coach_var.get()))
            if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
                self.app.cfg["jp_beginner_lover_mode"] = bool(self.jp_beginner_coach_var.get())
            if hasattr(self.app, "_update_jp_coach_toggle_style"):
                self.app._update_jp_coach_toggle_style()
        if push_key_ref:
            if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
                self.app.cfg["steam_game_dir"] = self.steam_game_dir_var.get().strip()
                self.app.cfg["auto_voice_visibility"] = AUTO_VOICE_VIS_LABEL_TO_CODE.get(
                    self.auto_voice_vis_var.get().strip(), "private"
                )
                self.app.cfg["auto_voice_quality_profile"] = AUTO_VOICE_PROF_LABEL_TO_CODE.get(
                    self.auto_voice_prof_var.get().strip(), "plus200"
                )
                self.app.cfg["fish_mcp_fallback_enabled"] = bool(self.fish_mcp_fallback_var.get())
                self.app.cfg["fish_mcp_primary_mode"] = bool(self.fish_mcp_primary_var.get())
                self.app.cfg["fish_credit_saver_mode"] = bool(self.fish_credit_saver_var.get())
                self.app.cfg["fish_tts_cache_enabled"] = bool(self.fish_tts_cache_var.get())
            if hasattr(self.app, "api_key_var"):
                self.app.api_key_var.set(self.fish_key_var.get().strip())
            cid = self._current_character_id()
            rlang = self._get_reply_lang()
            clean_kr = _clean_ref_id(self.ref_id_kr_var.get())
            clean_jp = _clean_ref_id(self.ref_id_jp_var.get())
            if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict) and cid:
                existing_kr = _clean_ref_id(str((self.app.cfg.get("saved_voices_kr") or {}).get(cid) or ""))
                if clean_jp:
                    self.app.cfg.setdefault("saved_voices", {})[cid] = clean_jp
                if clean_kr:
                    # Never silently overwrite an existing distinct KR voice ID with the JP voice ID
                    if not (clean_jp and clean_kr == clean_jp and existing_kr and existing_kr != clean_jp):
                        self.app.cfg.setdefault("saved_voices_kr", {})[cid] = clean_kr
                    else:
                        clean_kr = existing_kr
            if hasattr(self.app, "ref_id_var"):
                self.app.ref_id_var.set(clean_kr if rlang == "ko" else clean_jp)
            if hasattr(self.app, "model_hdr_var"):
                self.app.model_hdr_var.set(self.fish_model_hdr_var.get())
            if hasattr(self.app, "speed_mode_var"):
                self.app.speed_mode_var.set(self.speed_mode_var.get())
                if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
                    self.app.cfg["streaming_speed_mode"] = SPEED_LABEL_TO_CODE.get(
                        self.speed_mode_var.get().strip(), "expressive"
                    )
            if hasattr(self.app, "auto_emotion_var"):
                self.app.auto_emotion_var.set(bool(self.auto_emotion_var.get()))
            if hasattr(self.app, "boost_preset_var"):
                self.app.boost_preset_var.set(self.boost_preset_var.get())
            if hasattr(self.app, "vol_var"):
                vol_val = float(self.vol_var.get())
                self.app.vol_var.set(vol_val)
                if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
                    self.app.cfg["output_volume"] = vol_val
            if hasattr(self.app, "out_choice_var") and self.primary_out_var.get():
                self.app.out_choice_var.set(self.primary_out_var.get())

    def _run_app_method(
        self,
        method_name: str,
        *,
        release_grab: bool = False,
        push_key_ref: bool = False,
        sync_variant: bool = False,
    ) -> None:
        if self.app is None or not hasattr(self.app, method_name):
            return
        self._push_live_app_vars(push_key_ref=push_key_ref, sync_variant=sync_variant)
        if release_grab:
            try:
                self.grab_release()
            except Exception:
                pass
        getattr(self.app, method_name)()

    def _refresh_app_devices(self) -> None:
        if self.app is None or not hasattr(self.app, "refresh_devices"):
            return
        self.app.refresh_devices()
        out_vals = list(getattr(self.app, "primary_outputs", []) or [])
        mic_vals = list(getattr(self.app, "mic_inputs", []) or [])
        trig_vals = list(getattr(self.app, "trigger_outputs", []) or [])
        self.cmb_set_out.configure(values=out_vals)
        self.cmb_set_mic.configure(values=mic_vals)
        self.cmb_set_trig.configure(values=trig_vals)
        if hasattr(self.app, "out_choice_var") and self.app.out_choice_var.get():
            self.primary_out_var.set(self.app.out_choice_var.get())
        if hasattr(self.app, "mic_choice_var") and self.app.mic_choice_var.get():
            m_val = self.app.mic_choice_var.get().strip()
            self.mic_input_var.set("" if (m_val.startswith("(") or is_virtual_loopback_mic_label(m_val)) else m_val)
        if hasattr(self.app, "trigger_out_choice_var") and self.app.trigger_out_choice_var.get():
            self.proactive_trig_dev_var.set(self.app.trigger_out_choice_var.get())

    def _apply_provider_step1_ui(self, provider: str) -> None:
        p = normalize_ai_provider(provider)
        short = AI_PROVIDER_SHORT_NAMES[p]
        if p == "claude":
            br_txt = "🌐 전용 브라우저 연동 — claude.ai 웹 로그인 (기본 · 권장 · 무료 계정 안정)"
            api_txt = "⚡ 공식 Claude API 연동 — Anthropic API 키 (고급 사용자용 · 한도/과금 주의)"
        elif p == "chatgpt":
            br_txt = "🌐 전용 브라우저 연동 — chatgpt.com 웹 로그인 (기본 · 권장 · 무료 계정 안정)"
            api_txt = "⚡ 공식 ChatGPT API 연동 — OpenAI API 키 (고급 사용자용 · 한도/과금 주의)"
        else:
            br_txt = "🌐 전용 브라우저 연동 — gemini.google.com 웹 로그인 (기본 · 권장 · 무료 계정 안정)"
            api_txt = "⚡ 공식 Gemini API 연동 — Google AI Studio 키 (고급 사용자용 · 한도/과금 주의)"
        if hasattr(self, "rb_backend_browser"):
            self.rb_backend_browser.configure(text=br_txt)
        if hasattr(self, "rb_backend_api"):
            self.rb_backend_api.configure(text=api_txt)
        if hasattr(self, "btn_br_toggle"):
            self.btn_br_toggle.configure(text=f"🌐 {short} 창 보기/숨기기")
        if hasattr(self, "btn_br_login_confirm"):
            self.btn_br_login_confirm.configure(text=f"✅ {short} 로그인 완료 확인")
        self._sync_backend_mode_ui()

    def _sync_backend_mode_ui(self) -> None:
        mode = (self.gemini_backend_var.get() or "browser").strip().lower()
        if mode not in ("browser", "api"):
            mode = "browser"
        p = normalize_ai_provider(self.ai_provider_var.get())
        short = AI_PROVIDER_SHORT_NAMES[p]

        if hasattr(self, "lbl_browser_default_hint"):
            self.lbl_browser_default_hint.configure(
                text=(
                    "✅ 기본 권장 모드: 별도의 AI API 키가 필요하지 않습니다!\n"
                    f"• 아래 [🌐 {short} 창 보기/숨기기] 또는 통화 시작 시 열리는 전용 웹 창에서 "
                    "한 번만 로그인하면 한도 초과(429)·과금 걱정 없이 안정적으로 대화할 수 있습니다."
                )
            )

        for row_attr, p_key in (
            ("_row_gem_key", "gemini"),
            ("_row_claude_key", "claude"),
            ("_row_openai_key", "chatgpt"),
        ):
            row = getattr(self, row_attr, None)
            if row is not None:
                row.pack_forget()
                if p_key == p:
                    row.pack(fill="x")

        for attr in ("lbl_browser_default_hint", "lbl_api_warning_banner", "_api_key_rows_host", "_row_br_controls"):
            w = getattr(self, attr, None)
            if w is not None:
                w.pack_forget()

        if mode == "api":
            if hasattr(self, "lbl_api_warning_banner"):
                self.lbl_api_warning_banner.pack(fill="x", pady=(2, 6))
            if hasattr(self, "_api_key_rows_host"):
                self._api_key_rows_host.pack(fill="x", pady=(0, 2))
        else:
            if hasattr(self, "lbl_browser_default_hint"):
                self.lbl_browser_default_hint.pack(fill="x", pady=(2, 6))
            if hasattr(self, "_row_br_controls"):
                self._row_br_controls.pack(fill="x", pady=(2, 0))
        self._refresh_tab_scroll(1, defer=True)

    def _on_backend_mode_changed(self) -> None:
        new_mode = (self.gemini_backend_var.get() or "browser").strip().lower()
        if new_mode not in ("browser", "api"):
            new_mode = "browser"
            self.gemini_backend_var.set("browser")
        prev_mode = getattr(self, "_last_backend_ui", "browser")
        if new_mode == "api" and prev_mode != "api":
            provider = normalize_ai_provider(self.ai_provider_var.get())
            warn_msg = _build_api_warning_text(provider) + "\n\n그래도 공식 API 키 모드로 전환하시겠습니까?"
            proceed = messagebox.askyesno(
                "⚠️ 공식 API 모드 · 키 발급 주의 안내",
                warn_msg,
                parent=self,
            )
            if self._destroyed or not self.winfo_exists():
                return
            if not proceed:
                self.gemini_backend_var.set("browser")
                self._last_backend_ui = "browser"
                self._sync_backend_mode_ui()
                return
        self._last_backend_ui = new_mode
        self._sync_backend_mode_ui()

    def _stash_active_provider_tab3_choices(self) -> None:
        prev_p = self._active_provider_ui
        bmodel_by_lbl = {lbl: code for code, lbl in self._all_browser_models}
        cur_b_code = bmodel_by_lbl.get(
            self.gemini_browser_model_var.get().strip(),
            self._provider_browser_model_codes.get(prev_p, get_provider_default_browser_model(prev_p)),
        )
        self._provider_browser_model_codes[prev_p] = cur_b_code
        typed_api = self.gemini_model_var.get().strip()
        if not typed_api:
            self._provider_api_model_selected[prev_p] = get_provider_default_api_model(prev_p)
            return
        cleaned_api = extract_safe_api_model_id(typed_api, provider=prev_p)
        if cleaned_api:
            self._provider_api_model_selected[prev_p] = cleaned_api
        elif (self.gemini_backend_var.get().strip() or "browser") == "api":
            self._provider_api_model_selected[prev_p] = typed_api
        else:
            self._provider_api_model_selected[prev_p] = coerce_safe_api_model_id(
                self._provider_api_model_selected.get(prev_p),
                provider=prev_p,
            )

    def _on_ai_provider_ui_changed(self) -> None:
        new_p = normalize_ai_provider(self.ai_provider_var.get())
        if new_p != self._active_provider_ui:
            self._stash_active_provider_tab3_choices()
            self._active_provider_ui = new_p
        self._apply_provider_step1_ui(new_p)
        self._refresh_provider_model_catalogs(new_p)

        if hasattr(self, "lbl_step3_provider"):
            self.lbl_step3_provider.configure(
                text=f"현재 선택된 AI 엔진: {AI_PROVIDER_LABELS[new_p]}  (1단계 탭 또는 메인 상단에서 즉시 변경 가능)"
            )
        if hasattr(self, "cmb_browser_model"):
            self.cmb_browser_model.configure(values=[lbl for _, lbl in self._all_browser_models])
            b_code = self._provider_browser_model_codes.get(new_p, get_provider_default_browser_model(new_p))
            def_b = get_provider_default_browser_model(new_p)
            self.gemini_browser_model_var.set(
                self._browser_lbl_by_code.get(
                    b_code,
                    self._browser_lbl_by_code.get(def_b, self._all_browser_models[0][1] if self._all_browser_models else ""),
                )
            )
        if hasattr(self, "cmb_api_model"):
            api_vals = self._build_api_model_dropdown_values(new_p)
            self.cmb_api_model.configure(values=api_vals)
            self.gemini_model_var.set(
                self._provider_api_model_selected.get(new_p, get_provider_default_api_model(new_p))
            )
        if hasattr(self, "cmb_sub_engine"):
            self.cmb_sub_engine.configure(values=[lbl for _, lbl in self._all_sub_choices])
            valid_sub_lbls = {lbl for _, lbl in self._all_sub_choices}
            if self.subtitle_engine_var.get().strip() not in valid_sub_lbls:
                self.subtitle_engine_var.set(resolve_subtitle_engine_label("auto_inline", self._all_sub_choices))
            self._sync_sub_thinking_state()

    def _sync_selected_provider_to_app(self) -> None:
        if self.app is None:
            return
        new_p = normalize_ai_provider(self.ai_provider_var.get())
        if hasattr(self.app, "set_ai_provider"):
            try:
                self.app.set_ai_provider(new_p, save=False, restart_call=False)
                return
            except Exception:
                pass
        if hasattr(self.app, "cfg") and isinstance(self.app.cfg, dict):
            self.app.cfg["ai_provider"] = new_p
        mgr = getattr(self.app, "gemini_mgr", None)
        if mgr is not None:
            import threading

            def _bg_switch() -> None:
                try:
                    if hasattr(mgr, "abort_active_prompt"):
                        mgr.abort_active_prompt()
                    mgr.set_provider(new_p)
                except Exception:
                    pass

            threading.Thread(target=_bg_switch, daemon=True, name="settings-switch-provider").start()

    def _open_active_provider_browser(self) -> None:
        if self.app is None or not hasattr(self.app, "toggle_gemini_browser_window"):
            return
        new_p = normalize_ai_provider(self.ai_provider_var.get())
        try:
            self.app.toggle_gemini_browser_window(provider_override=new_p)
        except TypeError:
            self._sync_selected_provider_to_app()
            self._run_app_method("toggle_gemini_browser_window")

    def _confirm_active_provider_login(self) -> None:
        if self.app is None or not hasattr(self.app, "confirm_browser_login_async"):
            return
        new_p = normalize_ai_provider(self.ai_provider_var.get())
        try:
            self.app.confirm_browser_login_async(provider_override=new_p)
        except TypeError:
            self._sync_selected_provider_to_app()
            self._run_app_method("confirm_browser_login_async")

    def _toggle_fish_eye(self) -> None:
        self._show_fish_key = not self._show_fish_key
        self.ent_fish_key.config(show="" if self._show_fish_key else "*")

    def _toggle_gem_eye(self) -> None:
        self._show_gem_key = not self._show_gem_key
        self.ent_gem_key.config(show="" if self._show_gem_key else "*")

    def _toggle_claude_eye(self) -> None:
        self._show_claude_key = not self._show_claude_key
        self.ent_claude_key.config(show="" if self._show_claude_key else "*")

    def _toggle_openai_eye(self) -> None:
        self._show_openai_key = not self._show_openai_key
        self.ent_openai_key.config(show="" if self._show_openai_key else "*")

    def _current_secrets(self) -> tuple[str, ...]:
        import json as _json

        secrets: list[str] = []
        for var in (
            self.fish_key_var,
            self.gemini_key_var,
            self.claude_key_var,
            self.openai_key_var,
            self.colab_s2pro_key_var,
        ):
            try:
                val = var.get().strip()
                if val:
                    secrets.append(val)
            except Exception:
                pass
        for cfg_src in (self.cfg, getattr(self.app, "cfg", None) if self.app is not None else None):
            if not isinstance(cfg_src, dict):
                continue
            d3_key = str(cfg_src.get("colab_drama3_api_key") or "").strip()
            if len(d3_key) >= 6 and d3_key not in secrets:
                secrets.append(d3_key)
            raw_oauth = cfg_src.get("fish_mcp_oauth_data")
            if not raw_oauth:
                continue
            try:
                oauth_obj = raw_oauth if isinstance(raw_oauth, dict) else _json.loads(str(raw_oauth))
                if isinstance(oauth_obj, dict):
                    stack: list[Any] = [oauth_obj]
                    while stack:
                        cur = stack.pop()
                        if isinstance(cur, dict):
                            for ok, ov in cur.items():
                                if isinstance(ov, (dict, list)):
                                    stack.append(ov)
                                elif str(ok).lower() in ("access_token", "refresh_token", "client_secret", "id_token"):
                                    sv = str(ov or "").strip()
                                    if len(sv) >= 6 and sv not in secrets:
                                        secrets.append(sv)
                        elif isinstance(cur, list):
                            stack.extend(cur)
            except Exception:
                pass
        return tuple(secrets)

    def _get_fish_mcp_connection_status(self) -> tuple[bool, str]:
        connected = False
        status_txt = "미연결"
        if self.app is not None and hasattr(self.app, "get_fish_mcp_ui_status"):
            try:
                connected, status_txt = self.app.get_fish_mcp_ui_status()
            except Exception:
                connected, status_txt = False, "미연결"
        else:
            raw_oauth = str(self.cfg.get("fish_mcp_oauth_data") or "").strip()
            if raw_oauth and ("access_token" in raw_oauth or "refresh_token" in raw_oauth):
                connected = True
                status_txt = "연결됨"
        return bool(connected), str(status_txt or ("연결됨" if connected else "미연결"))

    def _has_cached_fish_mcp_balance(self) -> bool:
        if self.app is not None and hasattr(self.app, "fish_mcp_has_cached_balance"):
            try:
                return bool(self.app.fish_mcp_has_cached_balance())
            except Exception:
                return False
        backend = getattr(self.app, "fish_mcp_backend", None) if self.app is not None else None
        if backend is not None and hasattr(backend, "get_cached_balance"):
            try:
                bal = backend.get_cached_balance()
                return isinstance(bal, dict) and bal.get("remaining_credits") is not None
            except Exception:
                return False
        return False

    def _refresh_fish_mcp_ui_state(self) -> None:
        if not hasattr(self, "lbl_fish_mcp_status"):
            return
        connected, status_txt = self._get_fish_mcp_connection_status()
        has_app = self.app is not None
        login_busy = bool(getattr(self, "_fish_mcp_login_in_progress", False))
        refresh_busy = bool(getattr(self, "_fish_mcp_refresh_in_progress", False))
        self._fish_mcp_busy = login_busy or refresh_busy

        if login_busy:
            live_txt = str(getattr(self, "_fish_mcp_live_status", "") or "").strip()
            self.lbl_fish_mcp_status.configure(
                text=live_txt or "브라우저에서 Fish Audio 로그인 대기 중...",
                bg="#FEF3C7",
                fg="#92400E",
            )
        elif refresh_busy:
            if connected and self._has_cached_fish_mcp_balance():
                self.lbl_fish_mcp_status.configure(text=status_txt, bg="#ECFDF5", fg="#047857")
            else:
                self.lbl_fish_mcp_status.configure(
                    text="크레딧 잔액 동기화 중...",
                    bg="#E0F2FE",
                    fg="#0369A1",
                )
        elif connected:
            self.lbl_fish_mcp_status.configure(text=status_txt, bg="#ECFDF5", fg="#047857")
        else:
            self.lbl_fish_mcp_status.configure(text=status_txt or "미연결", bg="#F1F5F9", fg="#475569")

        if hasattr(self, "btn_fish_mcp_login"):
            if login_busy:
                cancelling = (
                    getattr(self, "_fish_mcp_cancelled_seq", 0) == getattr(self, "_fish_mcp_login_seq", 0)
                    and getattr(self, "_fish_mcp_login_seq", 0) > 0
                )
                self.btn_fish_mcp_login.configure(
                    state=("disabled" if cancelling else "normal"),
                    text=("취소 중..." if cancelling else "로그인 취소"),
                    bg="#FEE2E2",
                    fg="#B91C1C",
                )
            else:
                self.btn_fish_mcp_login.configure(
                    state=("disabled" if (not has_app or refresh_busy) else "normal"),
                    text=("계정 재로그인" if connected else "웹 크레딧 로그인 (공식 MCP OAuth)"),
                    bg="#DBEAFE",
                    fg="#1D4ED8",
                )
        if hasattr(self, "btn_fish_mcp_refresh"):
            self.btn_fish_mcp_refresh.configure(
                state=("normal" if (has_app and connected and not login_busy and not refresh_busy) else "disabled"),
                text=("조회 중..." if refresh_busy else "잔액 새로고침"),
            )
        if hasattr(self, "btn_fish_mcp_logout"):
            self.btn_fish_mcp_logout.configure(
                state=("normal" if (has_app and connected and not login_busy and not refresh_busy) else "disabled")
            )

    def _refresh_tts_cache_button_label(self) -> None:
        if not hasattr(self, "btn_clear_tts_cache"):
            return
        size_mb = 0.0
        entry_count = 0
        if self.app is not None and hasattr(self.app, "get_tts_cache_stats"):
            try:
                stats = self.app.get_tts_cache_stats()
                if isinstance(stats, dict):
                    total_bytes = int(stats.get("total_bytes") or stats.get("size_bytes") or 0)
                    entry_count = int(stats.get("file_count") or stats.get("entry_count") or stats.get("count") or 0)
                    size_mb = total_bytes / (1024.0 * 1024.0)
            except Exception:
                pass
        if entry_count > 0:
            self.btn_clear_tts_cache.configure(text=f"캐시 비우기 ({size_mb:.1f} MB · {entry_count}개)")
        else:
            self.btn_clear_tts_cache.configure(text=f"캐시 비우기 ({size_mb:.1f} MB)")

    def _fish_mcp_cancel_login(self) -> None:
        if not self._fish_mcp_login_in_progress:
            return
        cancel_seq = self._fish_mcp_login_seq
        self._fish_mcp_cancelled_seq = cancel_seq
        self._fish_mcp_live_status = "로그인 취소 중..."
        attempt_ev = getattr(self, "_fish_mcp_attempt_cancel_event", None)
        if attempt_ev is not None:
            try:
                attempt_ev.set()
            except Exception:
                pass
        self._refresh_fish_mcp_ui_state()
        if self.app is not None and hasattr(self.app, "fish_mcp_cancel_login"):
            try:
                self.app.fish_mcp_cancel_login()
            except Exception:
                pass

        # Guarantee UI unblocks promptly even if a backend/mock ignores cancel_login
        def _ensure_unblocked() -> None:
            if not self.winfo_exists():
                return
            if self._fish_mcp_login_in_progress and self._fish_mcp_login_seq == cancel_seq:
                self._fish_mcp_login_in_progress = False
                self._fish_mcp_live_status = ""
                self._fish_mcp_login_seq += 1
                self._refresh_fish_mcp_ui_state()

        self._schedule_after(1500, _ensure_unblocked)

    def _fish_mcp_login_async(self) -> None:
        import inspect
        import threading

        if not self.winfo_exists():
            return
        if self.app is None or not hasattr(self.app, "fish_mcp_login_blocking"):
            return
        if self._fish_mcp_login_in_progress:
            self._fish_mcp_cancel_login()
            return
        if self._fish_mcp_refresh_in_progress or getattr(self, "_fish_mcp_prompt_open", False):
            return

        # If already signed in, let the user sync credits without re-authorizing, or explicitly re-login
        if self._get_fish_mcp_connection_status()[0]:
            self._fish_mcp_prompt_open = True
            try:
                choice = messagebox.askyesnocancel(
                    "이미 Fish Audio 계정에 연결됨",
                    (
                        "이미 Fish Audio 공식 MCP 계정에 연결되어 있습니다.\n\n"
                        "• [예(Y)]: 기존 연결을 유지하고 크레딧 잔액만 즉시 동기화 (재인증 불필요)\n"
                        "• [아니오(N)]: 브라우저에서 다시 로그인 / 다른 계정으로 전환\n"
                        "• [취소]: 작업 취소"
                    ),
                    parent=self,
                )
            finally:
                self._fish_mcp_prompt_open = False
            # Re-check widget & concurrency state after modal nested event loop returns
            if not self.winfo_exists() or self._fish_mcp_login_in_progress or self._fish_mcp_refresh_in_progress:
                return
            if choice is None:
                return
            if choice is True:
                self._fish_mcp_refresh_balance_async(silent=False)
                return

        self._fish_mcp_login_seq += 1
        my_seq = self._fish_mcp_login_seq
        attempt_cancel_ev = threading.Event()
        self._fish_mcp_attempt_cancel_event = attempt_cancel_ev
        self._fish_mcp_login_in_progress = True
        self._fish_mcp_live_status = "브라우저에서 Fish Audio 로그인 대기 중..."
        self._refresh_fish_mcp_ui_state()

        # Snapshot secrets on the Tk main thread — never touch Tk vars/widgets from worker threads
        secrets_snapshot = self._current_secrets()
        state_lock = threading.Lock()
        state_box: dict[str, Any] = {
            "status": "",
            "done": False,
            "ok": False,
            "msg": "",
        }

        def _on_status(status_text: str) -> None:
            safe_txt = redact_secrets(str(status_text or "").strip(), secrets_snapshot)
            if not safe_txt:
                return
            with state_lock:
                state_box["status"] = safe_txt

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                if attempt_cancel_ev.is_set():
                    ok = False
                    msg = "OAuth 로그인이 취소되었습니다."
                else:
                    fn = self.app.fish_mcp_login_blocking
                    call_kwargs: dict[str, Any] = {}
                    try:
                        sig = inspect.signature(fn)
                        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        if has_var_kw or "status_cb" in sig.parameters:
                            call_kwargs["status_cb"] = _on_status
                        if has_var_kw or "cancel_check" in sig.parameters:
                            call_kwargs["cancel_check"] = attempt_cancel_ev.is_set
                    except Exception:
                        call_kwargs = {}
                    ok, msg = fn(**call_kwargs)
            except Exception as exc:
                ok = False
                msg = redact_secrets(str(exc), secrets_snapshot)
            finally:
                with state_lock:
                    state_box["ok"] = bool(ok)
                    state_box["msg"] = str(msg or "")
                    state_box["done"] = True

        def _poll() -> None:
            if not self.winfo_exists() or self._fish_mcp_login_seq != my_seq:
                return
            with state_lock:
                cur_status = str(state_box["status"] or "")
                is_done = bool(state_box["done"])
                ok = bool(state_box["ok"])
                msg = str(state_box["msg"] or "")

            if not is_done:
                if (
                    cur_status
                    and cur_status != self._fish_mcp_live_status
                    and self._fish_mcp_cancelled_seq != my_seq
                ):
                    self._fish_mcp_live_status = cur_status
                    self.lbl_fish_mcp_status.configure(text=cur_status, bg="#FEF3C7", fg="#92400E")
                self._schedule_after(60, _poll)
                return

            was_user_cancel = self._fish_mcp_cancelled_seq == my_seq
            try:
                self._fish_mcp_login_in_progress = False
                self._fish_mcp_live_status = ""
                if self._fish_mcp_attempt_cancel_event is attempt_cancel_ev:
                    self._fish_mcp_attempt_cancel_event = None
                if isinstance(getattr(self.app, "cfg", None), dict):
                    self.cfg["fish_mcp_oauth_data"] = self.app.cfg.get("fish_mcp_oauth_data", "")
            finally:
                self._refresh_fish_mcp_ui_state()

            if was_user_cancel and not ok:
                return
            safe_msg = redact_secrets(msg, self._current_secrets())
            if ok:
                messagebox.showinfo(
                    "Fish Audio MCP 연결 완료",
                    safe_msg or "Fish Audio 공식 MCP 웹 크레딧 계정 연결이 완료되었습니다!",
                    parent=self,
                )
            else:
                messagebox.showwarning(
                    "Fish Audio MCP 로그인 실패",
                    safe_msg or "로그인을 완료하지 못했습니다. 다시 시도해 주세요.",
                    parent=self,
                )

        threading.Thread(target=_worker, daemon=True, name="fish-mcp-oauth-login").start()
        self._schedule_after(60, _poll)

    def _fish_mcp_refresh_balance_async(self, *, silent: bool = False) -> None:
        import threading

        if not self.winfo_exists():
            return
        if self.app is None or not hasattr(self.app, "fish_mcp_refresh_balance_blocking"):
            return
        if (
            self._fish_mcp_login_in_progress
            or self._fish_mcp_refresh_in_progress
            or getattr(self, "_fish_mcp_prompt_open", False)
        ):
            return
        self._fish_mcp_refresh_in_progress = True
        self._refresh_fish_mcp_ui_state()

        secrets_snapshot = self._current_secrets()
        state_lock = threading.Lock()
        state_box: dict[str, Any] = {"done": False, "ok": False, "msg": ""}

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                ok, msg = self.app.fish_mcp_refresh_balance_blocking()
            except Exception as exc:
                ok = False
                msg = redact_secrets(str(exc), secrets_snapshot)
            finally:
                with state_lock:
                    state_box["ok"] = bool(ok)
                    state_box["msg"] = str(msg or "")
                    state_box["done"] = True

        def _poll() -> None:
            if not self.winfo_exists():
                return
            with state_lock:
                is_done = bool(state_box["done"])
                ok = bool(state_box["ok"])
                msg = str(state_box["msg"] or "")
            if not is_done:
                self._schedule_after(60, _poll)
                return

            try:
                self._fish_mcp_refresh_in_progress = False
                if isinstance(getattr(self.app, "cfg", None), dict):
                    self.cfg["fish_mcp_oauth_data"] = self.app.cfg.get("fish_mcp_oauth_data", "")
            finally:
                self._refresh_fish_mcp_ui_state()
            if not ok and msg:
                if silent:
                    if self._get_fish_mcp_connection_status()[0] and not self._has_cached_fish_mcp_balance():
                        self.lbl_fish_mcp_status.configure(
                            text="연결됨 · 잔액 조회 실패 (새로고침 클릭)",
                            bg="#FEF3C7",
                            fg="#92400E",
                        )
                else:
                    messagebox.showwarning(
                        "잔액 조회 실패",
                        redact_secrets(msg, self._current_secrets()),
                        parent=self,
                    )

        threading.Thread(target=_worker, daemon=True, name="fish-mcp-balance-refresh").start()
        self._schedule_after(60, _poll)

    def _fish_mcp_logout_clicked(self) -> None:
        if self.app is None or not hasattr(self.app, "fish_mcp_logout"):
            return
        if self._fish_mcp_login_in_progress or self._fish_mcp_refresh_in_progress:
            return
        if not messagebox.askyesno(
            "Fish Audio MCP 연결 해제",
            "저장된 Fish Audio 공식 MCP OAuth 로그인 토큰을 삭제하고 연결을 해제할까요?",
            parent=self,
        ):
            return
        if self._destroyed or not self.winfo_exists():
            return
        try:
            self.app.fish_mcp_logout()
            self.cfg["fish_mcp_oauth_data"] = ""
        except Exception as exc:
            messagebox.showwarning(
                "연결 해제 오류",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )
        self._refresh_fish_mcp_ui_state()

    def _clear_tts_cache_clicked(self) -> None:
        if self.app is None or not hasattr(self.app, "clear_tts_cache"):
            return
        try:
            removed = int(self.app.clear_tts_cache() or 0)
            self._refresh_tts_cache_button_label()
            messagebox.showinfo(
                "로컬 TTS 캐시 비우기 완료",
                f"로컬 TTS 캐시 {removed}개 항목을 삭제했습니다.",
                parent=self,
            )
        except Exception as exc:
            messagebox.showwarning(
                "캐시 삭제 오류",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )

    def _open_external_url(self, url: str) -> None:
        try:
            open_safe_external_url(url)
        except Exception as exc:
            messagebox.showerror(
                "링크 열기 차단",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )

    def _open_api_key_portal_with_warning(self, provider: str, url: str) -> None:
        p = normalize_ai_provider(provider)
        warn_msg = (
            _build_api_warning_text(p)
            + "\n\n위 주의사항을 확인했으며 API 키 발급 페이지를 열까요?"
        )
        confirmed = messagebox.askokcancel(
            "⚠️ AI API 키 발급 전 주의 안내",
            warn_msg,
            parent=self,
        )
        if not confirmed:
            return
        self._open_external_url(url)

    def _paste_into(self, var: tk.StringVar, clean_ref: bool = False) -> None:
        try:
            raw_clip = pyperclip.paste() or ""
        except Exception as exc:
            messagebox.showwarning(
                "클립보드 읽기 실패",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )
            return
        raw = _sanitize_single_line_secret(raw_clip)
        if not raw:
            messagebox.showwarning("클립보드 비어 있음", "먼저 복사한 값을 클립보드에 담아 주세요.", parent=self)
            return
        if clean_ref:
            cleaned = _clean_ref_id(raw)
            if not cleaned:
                messagebox.showwarning(
                    "유효하지 않은 Voice ID",
                    "올바른 Fish Audio 보이스 URL 또는 32자리 ID를 복사해 주세요.",
                    parent=self,
                )
                return
            var.set(cleaned)
        else:
            var.set(raw)

    def _open_user_data_dir(self) -> None:
        try:
            p = get_user_data_dir()
            if "\x00" in str(p) or p.is_symlink():
                raise ValueError("Refusing to open invalid or symlinked user data directory")
            resolved = p.resolve()
            if not resolved.is_dir() or not resolved.is_absolute():
                raise ValueError("User data directory is not accessible")
            if os.name == "nt":
                if str(resolved).startswith(("/", "-")):
                    raise ValueError("Invalid Windows directory path")
                os.startfile(str(resolved), "explore")  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror(
                "폴더 열기 실패",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )

    def _handle_open_logs(self) -> None:
        if self.on_open_logs is None:
            return
        try:
            self.grab_release()
        except Exception:
            pass
        self.on_open_logs()

    def _sync_sub_thinking_state(self) -> None:
        sub_eng_by_lbl = {lbl: code for code, lbl in self._all_sub_choices}
        code = sub_eng_by_lbl.get(self.subtitle_engine_var.get().strip(), "auto_inline")
        if hasattr(self, "cmb_sub_thinking") and self.cmb_sub_thinking is not None:
            self.cmb_sub_thinking.configure(state="disabled" if code == "fast_nmt" else "readonly")

    def _sync_web_models_async(self) -> None:
        if self._on_sync_web_models is None:
            messagebox.showinfo("안내", "전용 브라우저 로그인 완료 후 자동으로 계정 모델이 동기화됩니다.", parent=self)
            return
        target_p = normalize_ai_provider(self.ai_provider_var.get())
        self.btn_sync_web_models.configure(state="disabled", text="동기화 중...")

        def _on_done(models: list[tuple[str, str]], tier: str, err: str) -> None:
            def _apply() -> None:
                if self._destroyed or not self.winfo_exists():
                    return
                self.btn_sync_web_models.configure(state="normal", text="🔄 웹 모델 동기화")
                clean_models = [
                    (str(it[0]).strip(), str(it[1]).strip())
                    for it in (models or [])
                    if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
                ]
                is_default_only = len(clean_models) <= 1 and (
                    not clean_models or clean_models[0][0].lower() == "default"
                )
                if err and (not clean_models or is_default_only):
                    messagebox.showwarning(
                        "웹 모델 동기화 안내",
                        redact_secrets(str(err), self._current_secrets()),
                        parent=self,
                    )
                    return
                if not clean_models or is_default_only:
                    messagebox.showinfo(
                        "동기화 안내",
                        "현재 계정에서 모델 선택 메뉴를 읽지 못했습니다. 기존 모델 목록을 유지합니다.",
                        parent=self,
                    )
                    return
                self._provider_account_web_models[target_p] = list(clean_models)
                if tier:
                    tier_key = {
                        "gemini": "web_account_tier",
                        "claude": "claude_web_account_tier",
                        "chatgpt": "chatgpt_web_account_tier",
                    }[target_p]
                    self.cfg[tier_key] = tier
                if self._active_provider_ui == target_p:
                    self._refresh_provider_model_catalogs(target_p)
                    self.cmb_browser_model.configure(values=[lbl for _, lbl in self._all_browser_models])
                    if self.gemini_browser_model_var.get().strip() not in set(self._browser_lbl_by_code.values()):
                        def_code = get_provider_default_browser_model(target_p)
                        fallback_code = def_code if def_code in self._browser_lbl_by_code else self._all_browser_models[0][0]
                        self.gemini_browser_model_var.set(self._browser_lbl_by_code[fallback_code])
                    self.cmb_sub_engine.configure(values=[lbl for _, lbl in self._all_sub_choices])
                    valid_sub_lbls = {lbl for _, lbl in self._all_sub_choices}
                    if self.subtitle_engine_var.get().strip() not in valid_sub_lbls:
                        self.subtitle_engine_var.set(resolve_subtitle_engine_label("auto_inline", self._all_sub_choices))
                    self._sync_sub_thinking_state()
                short = AI_PROVIDER_SHORT_NAMES[target_p]
                tier_txt = f"{tier} 계정" if tier else f"웹 {short} 계정"
                messagebox.showinfo("동기화 완료", f"{tier_txt} 사용 가능 모델 {len(clean_models)}개를 불러왔습니다.", parent=self)

            self._enqueue_ui(_apply)

        try:
            self._on_sync_web_models(_on_done, provider_override=target_p)  # type: ignore[call-arg]
        except TypeError:
            try:
                self._on_sync_web_models(_on_done)
            except Exception as exc:
                if not self._destroyed and self.winfo_exists():
                    self.btn_sync_web_models.configure(state="normal", text="🔄 웹 모델 동기화")
                    messagebox.showwarning(
                        "웹 모델 동기화 오류",
                        redact_secrets(str(exc), self._current_secrets()),
                        parent=self,
                    )
        except Exception as exc:
            if not self._destroyed and self.winfo_exists():
                self.btn_sync_web_models.configure(state="normal", text="🔄 웹 모델 동기화")
                messagebox.showwarning(
                    "웹 모델 동기화 오류",
                    redact_secrets(str(exc), self._current_secrets()),
                    parent=self,
                )

    def _fetch_api_models_async(self, provider: str | None = None) -> None:
        import threading

        target_p = normalize_ai_provider(provider or self.ai_provider_var.get())
        key_var = {
            "gemini": self.gemini_key_var,
            "claude": self.claude_key_var,
            "chatgpt": self.openai_key_var,
        }[target_p]
        btn_widget = {
            "gemini": self.btn_fetch_api_models,
            "claude": self.btn_fetch_claude_models,
            "chatgpt": self.btn_fetch_openai_models,
        }[target_p]
        api_name = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI"}[target_p]
        key = key_var.get().strip()
        if not key:
            messagebox.showinfo(f"{api_name} API Key 필요", f"먼저 {api_name} API Key를 입력한 뒤 모델 목록을 조회해 주세요.", parent=self)
            return
        btn_widget.configure(state="disabled", text="조회 중...")

        def _worker() -> None:
            err_msg = ""
            fetched: list[str] = []
            try:
                api: Any = (
                    _sd_attr("OfficialClaudeApiBackend", OfficialClaudeApiBackend)()
                    if target_p == "claude"
                    else (_sd_attr("OfficialOpenAIApiBackend", OfficialOpenAIApiBackend)() if target_p == "chatgpt" else _sd_attr("OfficialGeminiApiBackend", OfficialGeminiApiBackend)())
                )
                try:
                    fetched = api.list_generate_models(key)
                finally:
                    api.close()
            except Exception as exc:
                err_msg = redact_secrets(str(exc), (key,))

            def _done() -> None:
                if self._destroyed or not self.winfo_exists():
                    return
                btn_widget.configure(state="normal", text="🔄 API 모델 조회")
                if err_msg:
                    messagebox.showwarning(
                        "모델 조회 실패",
                        redact_secrets(err_msg, self._current_secrets()),
                        parent=self,
                    )
                    return
                if not fetched:
                    messagebox.showinfo("조회 완료", f"사용 가능한 {api_name} 모델을 찾지 못했습니다.", parent=self)
                    return
                clean_fetched: list[str] = []
                seen_f: set[str] = set()
                for m in fetched:
                    cid = extract_safe_api_model_id(m, provider=target_p)
                    if cid and cid not in seen_f:
                        seen_f.add(cid)
                        clean_fetched.append(cid)
                if not clean_fetched:
                    messagebox.showinfo("조회 완료", f"사용 가능한 {api_name} 모델을 찾지 못했습니다.", parent=self)
                    return
                self._provider_extra_api_models[target_p] = list(clean_fetched)
                raw_cur = (
                    self.gemini_model_var.get().strip()
                    if self._active_provider_ui == target_p
                    else self._provider_api_model_selected.get(target_p, "")
                )
                cur = extract_safe_api_model_id(raw_cur, provider=target_p)
                fetched_set = set(clean_fetched)
                if (not cur) or (cur not in fetched_set):
                    if target_p == "gemini":
                        selected_model = pick_best_gemini_free_model(clean_fetched, preferred=cur)
                    else:
                        preset_codes = [code for code, _ in get_provider_api_models(target_p)]
                        selected_model = next((m for m in preset_codes if m in fetched_set), clean_fetched[0])
                    self._provider_api_model_selected[target_p] = selected_model
                    if self._active_provider_ui == target_p:
                        self.gemini_model_var.set(selected_model)
                    selected_notice = f"\n\n자동 선택된 권장 모델: {selected_model}"
                else:
                    self._provider_api_model_selected[target_p] = cur
                    if self._active_provider_ui == target_p:
                        self.gemini_model_var.set(cur)
                    selected_notice = f"\n\n현재 선택된 모델: {cur}"
                if self._active_provider_ui == target_p:
                    self._refresh_provider_model_catalogs(target_p)
                    api_vals = self._build_api_model_dropdown_values(target_p)
                    self.cmb_api_model.configure(values=api_vals)
                    self.cmb_sub_engine.configure(values=[lbl for _, lbl in self._all_sub_choices])
                messagebox.showinfo(
                    "조회 완료",
                    f"{api_name} API 모델 {len(clean_fetched)}개를 불러왔습니다.{selected_notice}",
                    parent=self,
                )

            self._enqueue_ui(_done)

        threading.Thread(target=_worker, daemon=True, name=f"fetch-{target_p}-models").start()

    def _edit_selectors_json(self) -> None:
        try:
            p = _validate_user_selectors_path(ensure_user_selectors_copy())
            if os.name == "nt":
                sys_root = Path(os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows")
                notepad = sys_root / "System32" / "notepad.exe"
                if not notepad.is_file():
                    raise FileNotFoundError("Windows notepad.exe를 찾을 수 없습니다.")
                subprocess.Popen([str(notepad), str(p)], shell=False)
        except Exception as exc:
            messagebox.showerror(
                "selectors.json 열기 실패",
                redact_secrets(str(exc), self._current_secrets()),
                parent=self,
            )

    def _get_reply_lang(self) -> str:
        return "ko" if self.reply_language_var.get() == "ko" else "ja"

    def _refresh_steam_dir_status_label(self) -> None:
        if not hasattr(self, "lbl_steam_dir_status"):
            return
        typed = self.steam_game_dir_var.get().strip()
        if typed:
            if is_valid_ba_game_dir(typed):
                self.lbl_steam_dir_status.configure(text=f"✅ 지정된 스팀 폴더 확인됨: {typed}", fg="#047857")
            else:
                self.lbl_steam_dir_status.configure(
                    text="⚠️ 지정한 경로에서 BlueArchive_Data 리소스를 찾지 못했습니다. 폴더를 다시 확인해 주세요.",
                    fg="#B45309",
                )
            return
        found = discover_steam_blue_archive_dir()
        if found is not None:
            self.lbl_steam_dir_status.configure(text=f"✅ 자동 감지됨: {found}", fg="#047857")
        else:
            self.lbl_steam_dir_status.configure(
                text="ℹ️ 스팀 블루 아카이브 미감지 (설치되어 있다면 [📁 폴더 지정]으로 한 번만 등록해 주세요)",
                fg="#64748B",
            )

    def _browse_steam_game_dir(self) -> None:
        picked = filedialog.askdirectory(title="스팀 BlueArchive 설치 폴더 선택", parent=self)
        if not picked:
            return
        from pathlib import Path

        p = Path(picked)
        if p.name.lower() == "bluearchive_data":
            p = p.parent
        self.steam_game_dir_var.set(str(p))
        self._refresh_steam_dir_status_label()

    def _auto_detect_steam_game_dir(self) -> None:
        found = discover_steam_blue_archive_dir(use_cache=False)
        if found is not None:
            self.steam_game_dir_var.set(str(found))
            self._refresh_steam_dir_status_label()
            messagebox.showinfo("스팀 폴더 감지 완료", f"블루 아카이브 설치 폴더를 찾았습니다!\n{found}", parent=self)
        else:
            self._refresh_steam_dir_status_label()
            messagebox.showwarning(
                "자동 감지 실패",
                "스팀 블루 아카이브 설치 폴더를 자동으로 찾지 못했습니다.\n[📁 폴더 지정]을 눌러 직접 선택해 주세요.",
                parent=self,
            )

    def _sync_voice_vars_from_app_cfg(self) -> None:
        """Pull newly linked KR & JP main/alt voice IDs from `self.app.cfg` without erasing unsaved user edits."""
        if self._destroyed or not self.winfo_exists() or self.app is None or not isinstance(getattr(self.app, "cfg", None), dict):
            return
        app_jp = dict(self.app.cfg.get("saved_voices") or {})
        app_kr = dict(self.app.cfg.get("saved_voices_kr") or {})
        self.cfg["saved_voices"] = app_jp
        self.cfg["saved_voices_kr"] = app_kr
        cur_cid = self._current_character_id()
        cur_rlang = self._get_reply_lang()
        latest_kr = str(app_kr.get(cur_cid) or "").strip()
        latest_jp = str(app_jp.get(cur_cid) or "").strip()
        if latest_kr:
            self._deleted_voice_slots.discard(("saved_voices_kr", cur_cid))
            if latest_kr != self.ref_id_kr_var.get().strip():
                self.ref_id_kr_var.set(latest_kr)
        if latest_jp:
            self._deleted_voice_slots.discard(("saved_voices", cur_cid))
            if latest_jp != self.ref_id_jp_var.get().strip():
                self.ref_id_jp_var.set(latest_jp)
        latest_active = latest_kr if cur_rlang == "ko" else latest_jp
        if latest_active:
            self.cfg["fish_reference_id"] = latest_active
            if hasattr(self.app, "ref_id_var"):
                try:
                    self.app.ref_id_var.set(latest_active)
                except Exception:
                    pass
        for _ak, slot_id, _lbl in self._alt_voice_specs:
            alt_kr = str(app_kr.get(slot_id) or "").strip()
            alt_jp = str(app_jp.get(slot_id) or "").strip()
            if alt_kr:
                self._deleted_voice_slots.discard(("saved_voices_kr", slot_id))
                if slot_id in self._alt_voice_kr_vars:
                    self._alt_voice_kr_vars[slot_id].set(alt_kr)
            if alt_jp:
                self._deleted_voice_slots.discard(("saved_voices", slot_id))
                if slot_id in self._alt_voice_jp_vars:
                    self._alt_voice_jp_vars[slot_id].set(alt_jp)
        self._refresh_voice_ref_status_ui()

    def _auto_create_current_voice(self) -> None:
        if self.app is None:
            return
        if not hasattr(self.app, "auto_generate_current_student_voice_async"):
            self._run_app_method("auto_create_aru_model_async", push_key_ref=True)
            return
        self._push_live_app_vars(push_key_ref=True)

        def _on_done(res: dict[str, Any]) -> None:
            if not isinstance(res, dict) or not res.get("ok"):
                return
            self._enqueue_ui(self._sync_voice_vars_from_app_cfg)

        self.app.auto_generate_current_student_voice_async(on_done=_on_done)

    def _auto_create_alt_voice(self, alt_key: str, slot_id: str) -> None:
        if self.app is None or not hasattr(self.app, "auto_generate_current_student_voice_async"):
            return
        self._push_live_app_vars(push_key_ref=True)
        fallback_lang_tag = "KR" if self._get_reply_lang() == "ko" else "JP"

        def _on_alt_done(res: dict[str, Any]) -> None:
            if not res.get("ok"):
                return
            mid = str(res.get("model_id") or "").strip()
            if not mid:
                return
            is_kr = str(res.get("lang") or fallback_lang_tag).strip().upper() == "KR"

            def _upd() -> None:
                if self._destroyed or not self.winfo_exists():
                    return
                bucket = "saved_voices_kr" if is_kr else "saved_voices"
                self.cfg.setdefault(bucket, {})[slot_id] = mid
                target_map = self._alt_voice_kr_vars if is_kr else self._alt_voice_jp_vars
                if slot_id in target_map:
                    target_map[slot_id].set(mid)

            self._enqueue_ui(_upd)

        self.app.auto_generate_current_student_voice_async(
            alt_voice_key=alt_key,
            on_done=_on_alt_done,
        )

    def _collect_voice_test_overrides(
        self,
        *,
        alt_slot_id: str = "",
        alt_var: tk.StringVar | None = None,
    ) -> dict[str, Any] | None:
        """Build an ephemeral settings override dict for Voice Test without mutating `self.app.cfg` or `config.json`."""
        rlang = self._get_reply_lang()
        cid = self._current_character_id()
        colab_enabled = bool(self.colab_s2pro_enabled_var.get()) if _sd_attr("colab_s2pro_backend", None) is not None else False
        colab_url_raw = self.colab_s2pro_url_var.get().strip() if _sd_attr("colab_s2pro_backend", None) is not None else ""
        colab_url = ""
        if colab_url_raw and _sd_attr("colab_s2pro_backend", None) is not None:
            try:
                colab_url = _sd_attr("validate_colab_server_url")(colab_url_raw, resolve_dns=False)
            except ValueError as exc:
                if colab_enabled:
                    messagebox.showwarning("Colab S2-Pro 서버 주소 오류", str(exc), parent=self)
                    return None
                colab_url = ""

        clean_kr = _clean_ref_id(self.ref_id_kr_var.get())
        clean_jp = _clean_ref_id(self.ref_id_jp_var.get())
        saved_voices_override: dict[str, str] = {}
        saved_voices_kr_override: dict[str, str] = {}
        if cid:
            if clean_jp:
                saved_voices_override[cid] = clean_jp
            if clean_kr:
                saved_voices_kr_override[cid] = clean_kr
        if alt_slot_id:
            for target_map, is_kr_bucket, var_map in (
                (saved_voices_kr_override, True, self._alt_voice_kr_vars),
                (saved_voices_override, False, self._alt_voice_jp_vars),
            ):
                v = var_map.get(alt_slot_id)
                if v is None and alt_var is not None and ((rlang == "ko") == is_kr_bucket):
                    v = alt_var
                if v is None:
                    continue
                clean_alt = _clean_ref_id(v.get())
                target_map[alt_slot_id] = clean_alt  # empty string signals explicit clear in ephemeral test

        raw_hdr = self.fish_model_hdr_var.get().strip()
        is_pub = is_public_release_mode()
        return {
            "reply_language": rlang,
            "persona_variant": PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get().strip(), "official"),
            "jp_beginner_lover_mode": False if rlang == "ko" else bool(self.jp_beginner_coach_var.get()),
            "use_custom_persona": bool(self.use_custom_persona_var.get()),
            "fish_api_key": _sanitize_single_line_secret(self.fish_key_var.get()),
            "fish_reference_id": clean_kr if rlang == "ko" else clean_jp,
            "saved_voices_override": saved_voices_override,
            "saved_voices_kr_override": saved_voices_kr_override,
            "fish_model_header": "s3-pro-free" if (is_pub or raw_hdr not in FISH_MODEL_HEADERS) else raw_hdr,
            "fish_mcp_fallback_enabled": bool(self.fish_mcp_fallback_var.get()),
            "fish_mcp_primary_mode": bool(self.fish_mcp_primary_var.get()),
            "fish_credit_saver_mode": bool(self.fish_credit_saver_var.get()),
            "fish_tts_cache_enabled": bool(self.fish_tts_cache_var.get()),
            "colab_s2pro_enabled": False if is_pub else bool(colab_enabled and colab_url),
            "colab_s2pro_url": "" if is_pub else colab_url,
            "colab_s2pro_api_key": "" if is_pub else _sanitize_single_line_secret(self.colab_s2pro_key_var.get()),
            "steam_game_dir": self.steam_game_dir_var.get().strip(),
            "streaming_speed_mode": SPEED_LABEL_TO_CODE.get(self.speed_mode_var.get().strip(), "expressive"),
            "auto_emotion_directing": bool(self.auto_emotion_var.get()),
            "expression_boost_offset": float(BOOST_LABEL_TO_VAL.get(self.boost_preset_var.get().strip(), 0.0)),
            "output_volume": self._safe_float(self.vol_var.get(), 1.0, 0.10, 2.00),
            "primary_output_device": self.primary_out_var.get().strip(),
        }

    def _test_current_voice(self) -> None:
        if self.app is None or not hasattr(self.app, "test_aru_tts_async"):
            return
        overrides = self._collect_voice_test_overrides()
        if overrides is None:
            return
        try:
            self.app.test_aru_tts_async(overrides=overrides)
        except TypeError:
            self.app.test_aru_tts_async()

    def _test_alt_voice(self, alt_key: str, slot_id: str, alt_var: tk.StringVar | None = None) -> None:
        if self.app is None or not hasattr(self.app, "test_alt_voice_tts_async"):
            return
        overrides = self._collect_voice_test_overrides(alt_slot_id=slot_id, alt_var=alt_var)
        if overrides is None:
            return
        try:
            self.app.test_alt_voice_tts_async(alt_key, overrides=overrides)
        except TypeError:
            self.app.test_alt_voice_tts_async(alt_key)

    def _open_batch_voice_dialog(self) -> None:
        if self.app is None:
            return
        from src.controller.fish_batch_dialog import FishBatchDialog

        # Push latest typed API key so batch dialog can use it immediately without needing Save first
        typed_key = _sanitize_single_line_secret(self.fish_key_var.get())
        if typed_key:
            self.cfg["fish_api_key"] = typed_key
            self.app.cfg["fish_api_key"] = typed_key

        persist_cb = getattr(self.app, "_persist_batch_voice_link_locked", None)

        def _sync_cfg_from_app_on_main() -> None:
            """Keep SettingsDialog's local cfg copy & dual KR/JP ref vars synchronized so Save never overwrites batch links."""
            self._sync_voice_vars_from_app_cfg()

        def _on_linked(cid: str, lang_up: str, mid: str) -> None:
            bucket = "saved_voices_kr" if str(lang_up or "").upper() == "KR" else "saved_voices"

            def _apply_app_ui() -> None:
                if not callable(persist_cb) and isinstance(getattr(self.app, "cfg", None), dict):
                    self.app.cfg.setdefault(bucket, {})[cid] = mid
                if (
                    getattr(self.app, "_momotalk_sort_mode", "default") == "heart"
                    or bool(getattr(self.app, "_roster_voice_only", False))
                ):
                    self.app._refresh_character_filter_list(keep_current=True)
                else:
                    self.app._render_roster_visible(force_all=True)
                self.app._refresh_momotalk_header_and_cards()
                _sync_cfg_from_app_on_main()

            if hasattr(self.app, "_schedule_ui"):
                try:
                    self.app._schedule_ui(_apply_app_ui)
                    return
                except Exception:
                    pass
            # Fallback when app has no _schedule_ui (e.g. lightweight test mocks)
            def _fallback_main() -> None:
                if not callable(persist_cb) and isinstance(getattr(self.app, "cfg", None), dict):
                    self.app.cfg.setdefault(bucket, {})[cid] = mid
                _sync_cfg_from_app_on_main()

            self._enqueue_ui(_fallback_main)

        def _on_done() -> None:
            try:
                _sync_cfg_from_app_on_main()
                self.app._refresh_momotalk_header_and_cards()
                self.app._render_roster_visible(force_all=True)
            except Exception:
                pass

        cfg_for_batch = (
            self.app._snapshot_cfg_locked()
            if hasattr(self.app, "_snapshot_cfg_locked")
            else self.app.cfg
        )
        FishBatchDialog(
            self,
            cfg=cfg_for_batch,
            characters=self.app.characters,
            api_key_getter=lambda: _sanitize_single_line_secret(self.fish_key_var.get()),
            on_model_linked=_on_linked,
            on_finished=_on_done,
            persist_voice_link_cb=persist_cb if callable(persist_cb) else None,
        )

    def _open_colab_nb_safe(self) -> None:
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        try:
            raw_nb = self.colab_s2pro_notebook_id_var.get().strip()
            clean_nb = extract_google_drive_id(raw_nb, kind="notebook")
            if raw_nb and not clean_nb:
                self.colab_s2pro_status_var.set(
                    "⚠️ Colab 노트북 ID 형식이 올바르지 않습니다. ID 또는 https://colab.research.google.com/drive/... 주소를 입력해 주세요."
                )
                return
            if clean_nb:
                if clean_nb != raw_nb:
                    self.colab_s2pro_notebook_id_var.set(clean_nb)
                safe_nb = _sd_attr("validate_colab_notebook_url")(_sd_attr("build_colab_notebook_url")(clean_nb))
                webbrowser.open(safe_nb, new=2)
                return

            env_nb = extract_google_drive_id(
                os.environ.get("BA_COLAB_S2PRO_NOTEBOOK_ID", "").strip(),
                kind="notebook",
            )
            if env_nb:
                safe_nb = _sd_attr("validate_colab_notebook_url")(_sd_attr("build_colab_notebook_url")(env_nb))
                webbrowser.open(safe_nb, new=2)
                return

            discover_ids_fn = getattr(_sd_attr("colab_s2pro_backend", None), "auto_discover_colab_drive_ids", None)
            if not callable(discover_ids_fn):
                safe_home = _sd_attr("validate_colab_notebook_url")(_sd_attr("build_colab_notebook_url")(""))
                webbrowser.open(safe_home, new=2)
                self.colab_s2pro_status_var.set(
                    "⚠️ 전용 노트북 ID가 비어 있어 Colab 홈을 열었습니다. 최근 목록에서 S2-Pro 노트북을 선택해 주세요."
                )
                return

            if getattr(self, "_colab_open_nb_in_progress", False):
                return
            self._colab_open_nb_in_progress = True
            need_folder = not self.colab_s2pro_drive_folder_var.get().strip()
            secrets_snapshot = self._current_secrets()
            self.colab_s2pro_status_var.set("🔍 Google Drive에서 Colab S2-Pro 노트북을 자동 탐지하는 중...")
            try:
                if hasattr(self, "btn_colab_s2pro_open"):
                    self.btn_colab_s2pro_open.configure(state="disabled")
            except Exception:
                pass

            def _worker() -> None:
                disc_nb = ""
                disc_folder = ""
                err_msg = ""
                try:
                    discovered = discover_ids_fn()
                    if isinstance(discovered, dict):
                        disc_nb = extract_google_drive_id(
                            str(discovered.get("notebook_id") or "").strip(),
                            kind="notebook",
                        )
                        if need_folder:
                            disc_folder = extract_google_drive_id(
                                str(discovered.get("drive_folder_id") or "").strip(),
                                kind="folder",
                            )
                except Exception as exc:
                    err_msg = redact_secrets(str(exc), secrets_snapshot)

                def _apply() -> None:
                    self._colab_open_nb_in_progress = False
                    if self._destroyed:
                        return
                    try:
                        if not self.winfo_exists():
                            return
                    except Exception:
                        return
                    try:
                        if hasattr(self, "btn_colab_s2pro_open"):
                            self.btn_colab_s2pro_open.configure(state="normal")
                    except Exception:
                        pass
                    try:
                        if disc_nb and not self.colab_s2pro_notebook_id_var.get().strip():
                            self.colab_s2pro_notebook_id_var.set(disc_nb)
                        if disc_folder and not self.colab_s2pro_drive_folder_var.get().strip():
                            self.colab_s2pro_drive_folder_var.set(disc_folder)

                        effective_nb = (
                            extract_google_drive_id(
                                self.colab_s2pro_notebook_id_var.get().strip(),
                                kind="notebook",
                            )
                            or disc_nb
                        )
                        safe_nb = _sd_attr("validate_colab_notebook_url")(_sd_attr("build_colab_notebook_url")(effective_nb))
                        webbrowser.open(safe_nb, new=2)

                        if effective_nb:
                            self.colab_s2pro_status_var.set(
                                "✅ Google Drive에서 Colab S2-Pro 노트북을 자동 탐지해 열었습니다. (저장 시 ID가 함께 유지됩니다)"
                            )
                        elif err_msg:
                            self.colab_s2pro_status_var.set(
                                f"⚠️ Drive 노트북 자동 탐지 실패({err_msg}) — Colab 홈을 열었습니다. 최근 목록에서 S2-Pro 노트북을 선택해 주세요."
                            )
                        else:
                            self.colab_s2pro_status_var.set(
                                "⚠️ Drive에서 전용 노트북을 찾지 못해 Colab 홈을 열었습니다. 최근 목록에서 BlueArchive_FishS2Pro_Server_Colab.ipynb 를 열어 주세요."
                            )
                    except Exception as exc:
                        self.colab_s2pro_status_var.set(
                            f"⚠️ Colab 노트북 주소 오류: {redact_secrets(str(exc), self._current_secrets())}"
                        )

                self._enqueue_ui(_apply)

            try:
                threading.Thread(target=_worker, daemon=True, name="colab-s2pro-open-nb").start()
            except Exception as exc:
                self._colab_open_nb_in_progress = False
                try:
                    if hasattr(self, "btn_colab_s2pro_open"):
                        self.btn_colab_s2pro_open.configure(state="normal")
                except Exception:
                    pass
                self.colab_s2pro_status_var.set(
                    f"⚠️ Colab 노트북 자동 탐지 시작 오류: {redact_secrets(str(exc), secrets_snapshot)}"
                )
        except Exception as exc:
            self._colab_open_nb_in_progress = False
            self.colab_s2pro_status_var.set(
                f"⚠️ Colab 노트북 주소 오류: {redact_secrets(str(exc), self._current_secrets())}"
            )

    def _colab_s2pro_paste_bundle(self) -> None:
        raw_clip = ""
        try:
            raw_clip = str(self.clipboard_get() or "")
        except Exception:
            try:
                import pyperclip

                raw_clip = str(pyperclip.paste() or "")
            except Exception:
                raw_clip = ""

        try:
            parsed_url, parsed_key = _sd_attr("parse_colab_connection_bundle")(raw_clip)
        except ValueError as exc:
            self.colab_s2pro_status_var.set(f"⚠️ {redact_secrets(str(exc), self._current_secrets())}")
            return

        self.colab_s2pro_url_var.set(parsed_url)
        if parsed_key:
            self.colab_s2pro_key_var.set(parsed_key)
        self.colab_s2pro_enabled_var.set(True)
        key_note = "URL + 인증 토큰" if parsed_key else "URL"
        self.colab_s2pro_status_var.set(f"📋 클립보드에서 {key_note} 자동 입력 완료 — 연결 테스트 진행 중...")
        self._colab_s2pro_test_health_async()

    def _colab_s2pro_auto_discover_async(self) -> None:
        if self._destroyed:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        raw_folder = self.colab_s2pro_drive_folder_var.get().strip()
        folder_id = extract_google_drive_id(raw_folder, kind="folder")
        if raw_folder and not folder_id:
            self.colab_s2pro_status_var.set(
                "⚠️ Drive 폴더 ID 형식이 올바르지 않습니다. 폴더 ID 또는 https://drive.google.com/drive/folders/... 주소를 입력해 주세요."
            )
            return
        if folder_id and folder_id != raw_folder:
            self.colab_s2pro_drive_folder_var.set(folder_id)

        raw_nb = self.colab_s2pro_notebook_id_var.get().strip()
        notebook_id = extract_google_drive_id(raw_nb, kind="notebook")
        if notebook_id and notebook_id != raw_nb:
            self.colab_s2pro_notebook_id_var.set(notebook_id)

        need_folder = not folder_id
        need_notebook = not raw_nb
        if need_folder:
            self.colab_s2pro_status_var.set(
                "🔄 Google Drive에서 폴더 ID 및 실행 중인 Colab S2-Pro 서버 주소를 자동 탐지하는 중..."
            )
        else:
            self.colab_s2pro_status_var.set("🔄 Google Drive에서 실행 중인 Colab S2-Pro 서버 주소를 찾는 중...")
        ep_file = self.colab_s2pro_endpoint_file_var.get().strip()
        secrets_snapshot = self._current_secrets()
        try:
            self.btn_colab_s2pro_auto.configure(state="disabled")
        except Exception:
            pass

        def _worker() -> None:
            info: dict[str, Any] | None = None
            err_msg = ""
            eff_folder_id = folder_id
            disc_folder = ""
            disc_nb = ""

            if need_folder or need_notebook:
                discover_ids_fn = getattr(_sd_attr("colab_s2pro_backend", None), "auto_discover_colab_drive_ids", None)
                if callable(discover_ids_fn):
                    try:
                        discovered = discover_ids_fn()
                        if isinstance(discovered, dict):
                            if need_folder:
                                disc_folder = extract_google_drive_id(
                                    str(discovered.get("drive_folder_id") or "").strip(),
                                    kind="folder",
                                )
                                if disc_folder:
                                    eff_folder_id = disc_folder
                            if need_notebook:
                                disc_nb = extract_google_drive_id(
                                    str(discovered.get("notebook_id") or "").strip(),
                                    kind="notebook",
                                )
                    except Exception:
                        pass

                if disc_folder or disc_nb:
                    def _apply_discovered_ids(
                        _f: str = disc_folder,
                        _n: str = disc_nb,
                    ) -> None:
                        if self._destroyed:
                            return
                        try:
                            if not self.winfo_exists():
                                return
                        except Exception:
                            return
                        if _f and not self.colab_s2pro_drive_folder_var.get().strip():
                            self.colab_s2pro_drive_folder_var.set(_f)
                        if _n and not self.colab_s2pro_notebook_id_var.get().strip():
                            self.colab_s2pro_notebook_id_var.set(_n)
                        self.colab_s2pro_status_var.set(
                            "🔄 Drive ID 자동 탐지 완료 — 실행 중인 Colab S2-Pro 서버 주소를 조회하는 중..."
                        )

                    self._enqueue_ui(_apply_discovered_ids)

            if self._destroyed:
                return

            try:
                info = _sd_attr("discover_endpoint_from_drive")(
                    timeout_sec=12.0,
                    endpoint_file=ep_file or None,
                    drive_folder_id=eff_folder_id or None,
                )
            except Exception as exc:
                err_msg = redact_secrets(str(exc), secrets_snapshot)

            def _apply() -> None:
                if self._destroyed:
                    return
                try:
                    if not self.winfo_exists():
                        return
                except Exception:
                    return
                try:
                    self.btn_colab_s2pro_auto.configure(state="normal")
                except Exception:
                    pass
                if disc_folder and not self.colab_s2pro_drive_folder_var.get().strip():
                    self.colab_s2pro_drive_folder_var.set(disc_folder)
                if disc_nb and not self.colab_s2pro_notebook_id_var.get().strip():
                    self.colab_s2pro_notebook_id_var.set(disc_nb)
                if err_msg:
                    self.colab_s2pro_status_var.set(f"❌ Drive 자동 조회 오류: {err_msg}")
                    return
                if not info or not info.get("url"):
                    if disc_folder or disc_nb:
                        self.colab_s2pro_status_var.set(
                            "⚠️ Drive ID는 자동 복구했지만 실행 중인 서버를 찾지 못했습니다. [☁️ Colab 서버 노트북 열기] 후 다시 시도하거나 [📋 연결 정보 붙여넣기]를 눌러 주세요."
                        )
                    elif not eff_folder_id and not ep_file:
                        self.colab_s2pro_status_var.set(
                            "⚠️ Drive 폴더 ID를 자동 탐지하지 못했습니다. 폴더 ID를 직접 입력하거나 Colab 출력의 1줄 연결 정보를 [📋 연결 정보 붙여넣기]로 입력해 주세요."
                        )
                    else:
                        self.colab_s2pro_status_var.set(
                            "⚠️ Drive에서 실행 중인 서버를 찾지 못했습니다. Colab 출력의 1줄 연결 정보를 복사해 [📋 연결 정보 붙여넣기]를 눌러 주세요."
                        )
                    return
                self.colab_s2pro_url_var.set(str(info.get("url") or "").strip())
                if info.get("api_key"):
                    self.colab_s2pro_key_var.set(str(info.get("api_key") or "").strip())
                self.colab_s2pro_enabled_var.set(True)
                gpu_lbl = str(info.get("gpu") or "Colab GPU")
                self.colab_s2pro_status_var.set(f"✅ Drive 자동 불러오기 성공 ({gpu_lbl}) — 연결 테스트 진행 중...")
                self._colab_s2pro_test_health_async()

            self._enqueue_ui(_apply)

        try:
            threading.Thread(target=_worker, daemon=True, name="colab-s2pro-discover").start()
        except Exception as exc:
            try:
                self.btn_colab_s2pro_auto.configure(state="normal")
            except Exception:
                pass
            self.colab_s2pro_status_var.set(
                f"❌ Drive 자동 조회 시작 오류: {redact_secrets(str(exc), secrets_snapshot)}"
            )

    def _colab_s2pro_test_health_async(self) -> None:
        if self._destroyed or not self.winfo_exists():
            return
        url = self.colab_s2pro_url_var.get().strip()
        key = self.colab_s2pro_key_var.get().strip()
        if not url:
            self.colab_s2pro_status_var.set("⚠️ 먼저 Colab S2-Pro 서버 주소(https://....trycloudflare.com)를 입력해 주세요.")
            return
        self.colab_s2pro_status_var.set("🧪 Colab S2-Pro 서버 연결 및 응답 속도 확인 중...")
        secrets_snapshot = self._current_secrets()
        try:
            self.btn_colab_s2pro_test.configure(state="disabled")
        except Exception:
            pass

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                if self.app is not None and hasattr(self.app, "colab_s2pro_check_health"):
                    ok, msg, _rtt, _refs = self.app.colab_s2pro_check_health(override_url=url, override_key=key)
                else:
                    tmp_backend = _sd_attr("ColabS2ProBackend")(url_getter=lambda: url, api_key_getter=lambda: key)
                    try:
                        ok, msg, _rtt, _refs = tmp_backend.check_health()
                    finally:
                        tmp_backend.close()
            except Exception as exc:
                ok = False
                msg = f"연결 확인 오류: {exc}"
            safe_msg = redact_secrets(str(msg or ""), secrets_snapshot)

            def _apply() -> None:
                if self._destroyed or not self.winfo_exists():
                    return
                try:
                    self.btn_colab_s2pro_test.configure(state="normal")
                except Exception:
                    pass
                prefix = "✅" if ok else "❌"
                self.colab_s2pro_status_var.set(f"{prefix} {safe_msg}")
                if ok and self.app is not None and hasattr(self.app, "_prewarm_colab_s2pro_current_char"):
                    try:
                        self.app._prewarm_colab_s2pro_current_char(override_url=url, override_key=key)
                    except Exception:
                        pass

            self._enqueue_ui(_apply)

        threading.Thread(target=_worker, daemon=True, name="colab-s2pro-health").start()

    def _colab_s2pro_shutdown_gpu_async(self) -> None:
        if self._destroyed or not self.winfo_exists():
            return
        url = self.colab_s2pro_url_var.get().strip()
        key = self.colab_s2pro_key_var.get().strip()
        if not url:
            self.colab_s2pro_status_var.set("⚠️ 반납할 Colab S2-Pro 서버 주소가 입력되어 있지 않습니다.")
            return
        if not key:
            self.colab_s2pro_status_var.set(
                "⚠️ 인증 토큰(Key)이 없어 원격 GPU 반납을 실행할 수 없습니다. Colab [2단계 셀]을 직접 실행해 주세요."
            )
            return

        if not messagebox.askyesno(
            "Colab GPU 원격 반납",
            "현재 실행 중인 Colab S2-Pro GPU 서버를 원격으로 종료하고 GPU를 반납할까요?\n\n"
            "(다음에 다시 쓰려면 2_코랩_실행하기.bat 또는 Colab 1단계 셀을 실행하면 됩니다.)",
            parent=self,
        ):
            return
        if self._destroyed or not self.winfo_exists():
            return

        self.colab_s2pro_status_var.set("🛑 Colab S2-Pro 서버 원격 종료 및 GPU 반납을 요청하는 중...")
        secrets_snapshot = self._current_secrets()
        try:
            self.btn_colab_s2pro_shutdown.configure(state="disabled")
        except Exception:
            pass

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                if self.app is not None and hasattr(self.app, "colab_s2pro_shutdown_gpu"):
                    ok, msg = self.app.colab_s2pro_shutdown_gpu(unassign=True, override_url=url, override_key=key)
                else:
                    tmp_backend = _sd_attr("ColabS2ProBackend")(url_getter=lambda: url, api_key_getter=lambda: key)
                    try:
                        ok, msg = tmp_backend.request_remote_shutdown(unassign=True)
                    finally:
                        tmp_backend.close()
            except Exception as exc:
                ok = False
                msg = f"원격 GPU 반납 요청 오류: {exc}"
            safe_msg = redact_secrets(str(msg or ""), secrets_snapshot)

            def _apply() -> None:
                if self._destroyed or not self.winfo_exists():
                    return
                try:
                    self.btn_colab_s2pro_shutdown.configure(state="normal")
                except Exception:
                    pass
                prefix = "✅" if ok else "❌"
                self.colab_s2pro_status_var.set(f"{prefix} {safe_msg}")
                if ok:
                    self.colab_s2pro_enabled_var.set(False)
                try:
                    if ok:
                        messagebox.showinfo("Colab GPU 반납 완료", safe_msg, parent=self)
                    else:
                        messagebox.showwarning("Colab GPU 반납 안내", safe_msg, parent=self)
                except Exception:
                    pass

            self._enqueue_ui(_apply)

        threading.Thread(target=_worker, daemon=True, name="colab-s2pro-shutdown").start()
