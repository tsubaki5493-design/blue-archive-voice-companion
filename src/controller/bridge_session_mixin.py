"""
Memory Timeline, Call Stage UI, Provider Switching & Subtitle Mixin (`BridgeSessionMixin`)
------------------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Houses per-character memory
sessions & summarizer worker, MomoTalk header/cards/call stage UI, character filtering,
multi-provider LLM switching, and real-time subtitle translation & rendering.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from concurrent.futures import Future
from tkinter import messagebox
from typing import Any

import numpy as np

from src.controller.bridge_directing import (
    PATCH15_FILTER_LABEL,
    _BRIDGE_LOGGER,
    _OUTPUT_VOLUME_MAX,
    _OUTPUT_VOLUME_MIN,
    _call_build_memory_context_block,
    _fn_accepts_kwarg,
    _safe_cfg_float,
    extract_model_id,
    is_momotalk_released_character,
    is_patch15_character,
    load_all_character_configs,
    load_momotalk_profiles,
)
from src.controller.gemini_connector import (
    AI_PROVIDER_LABELS,
    AI_PROVIDER_SHORT_NAMES,
    GEMINI_THINKING_LEVEL_LABELS,
    GEMINI_THINKING_LEVELS,
    coerce_safe_api_model_id,
    extract_safe_api_model_id,
    get_provider_browser_models,
    get_provider_default_api_model,
    get_provider_default_browser_model,
    normalize_ai_provider,
    split_legacy_browser_model,
)
from src.controller.ko_speech_profiles import extract_ko_speech_profile
from src.controller.memory_dialog import MemoryNoteDialog
from src.controller.memory_manager import (
    MEMORY_TRACK_LABELS,
    format_timestamp_safe,
    parse_memory_extraction_json,
)
from src.controller.persona_enhancer import get_variant_badge_info
from src.controller.persona_trait_dialog import open_persona_trait_weights_dialog
from src.controller.persona_trait_weights import (
    format_trait_badge_text,
    get_character_trait_profile,
    is_trait_profile_active,
    set_character_trait_profile,
)
from src.controller.settings_dialog import (
    ENABLE_ON_DEMAND_VOICE_UI,
    PERSONA_LABEL_TO_CODE,
    PERSONA_VARIANT_LABELS,
)
from src.controller.subtitle_translator import (
    SUBTITLE_MODES,
    SubtitleEntry,
    contains_japanese,
    get_subtitle_engine_choices,
    resolve_subtitle_engine_label,
)
from src.extractor.ba_momotalk_assets import MomoTalkCallAudioFX
from src.utils.common import redact_secrets_safe as _redact_secrets


class BridgeSessionMixin:
    """Memory sessions, call stage/canvas UI, provider/language switching, and subtitle translation."""

    def open_memory_note_dialog(self, initial_tab: int = 0) -> None:
        if self._momotalk_char_activated:
            base_cid, track = self._get_active_memory_key()
            eid = self.current_momotalk_entry_id or self.current_char_id
            ent = self.momotalk_entry_map.get(eid) or {}
            disp_name = "커스텀 페르소나" if base_cid == "__custom__" else str(ent.get("name_kr") or self.current_char.get("name_kr") or base_cid)
        else:
            base_cid, track, disp_name = "", "official", "선생님 프로필"
        MemoryNoteDialog(
            self.root,
            self.memory_mgr,
            base_cid=base_cid,
            student_name_kr=disp_name,
            track=track,
            on_changed=self._on_memory_data_changed,
            initial_tab=initial_tab,
        )

    def _on_memory_data_changed(self) -> None:
        self._recent_called_entry_ids = self.memory_mgr.get_recent_entry_ids()
        if getattr(self, "_momotalk_nav_tab", "all") == "recent":
            self._refresh_character_filter_list(keep_current=True)
        self._refresh_momotalk_header_and_cards()

    def _delete_history_session(self, base_cid: str, track: str, session_id: str) -> None:
        if not messagebox.askyesno(
            "통화 기록 삭제",
            "이 통화 기록을 모모톡 타임라인에서 삭제할까요?\n(장기 기억 수정/되돌리기는 🧠 기억 노트에서 할 수 있습니다.)",
        ):
            return
        if self.memory_mgr.delete_session(base_cid, track, session_id):
            self.log(f"🗑️ [기록 삭제] 통화 세션({session_id})을 삭제했습니다.")
            self._on_memory_data_changed()

    def _render_momotalk_history_timeline(self, base_cid: str, track: str, disp_name: str, eid: str) -> None:
        if not hasattr(self, "history_box"):
            return
        b = self.memory_mgr.get_student_bucket(base_cid, track)
        sessions = [s for s in (b.get("sessions") or []) if s.get("turns")]
        tr_lbl = MEMORY_TRACK_LABELS.get(track, track)
        conf_n = len(b.get("confirmed_memories") or [])
        pend_n = len(b.get("pending_memories") or [])
        meta_parts = [f"💬 지난 모모톡 기록 ({len(sessions)}회)", tr_lbl, f"기억 {conf_n}개"]
        if pend_n > 0:
            meta_parts.append(f"⏳ 보류 {pend_n}개")
        self.lbl_history_meta.configure(text="  ·  ".join(meta_parts))

        mode = self.subtitle_mode_var.get()
        if mode not in SUBTITLE_MODES:
            mode = "jp_kr"

        self.history_box.configure(state="normal")
        self.history_box.delete("1.0", tk.END)
        self._history_img_refs = []

        for s_idx, sess in enumerate(sessions[-15:]):
            sid = str(sess.get("session_id") or "")
            s_time_str = format_timestamp_safe(
                sess.get("started_at") or sess.get("ended_at"),
                "%Y-%m-%d %H:%M",
                "이전 통화",
            )
            s_turns = sess.get("turns") or []
            costume_lbl = str(sess.get("costume_label_kr") or "").strip()
            costume_tag = f" · {costume_lbl}" if costume_lbl else ""
            if s_idx > 0:
                self.history_box.insert(tk.END, "\n")
            self.history_box.insert(
                tk.END,
                f"  ── {s_time_str} 통화{costume_tag} ({len(s_turns)}턴)  ",
                "sess_div",
            )
            del_btn = tk.Button(
                self.history_box,
                text="삭제",
                command=lambda c=base_cid, t=track, x=sid: self._delete_history_session(c, t, x),
                bg="#FEE2E2",
                fg="#B91C1C",
                activebackground="#FECACA",
                font=("Malgun Gothic", 7, "bold"),
                relief="flat",
                padx=5,
                pady=0,
                cursor="hand2",
            )
            self.history_box.window_create(tk.END, window=del_btn)
            self.history_box.insert(tk.END, " ──  \n", "sess_div")

            s_eid = str(sess.get("entry_id") or eid)
            prev_role = ""
            for turn in s_turns:
                role = str(turn.get("role") or "")
                if role == "user":
                    raw_u = str(turn.get("raw_stt") or turn.get("kr_text") or turn.get("jp_text") or "").strip()
                    corr_u = str(turn.get("corrected_text") or "").strip()
                    shown_u = corr_u or raw_u
                    if not shown_u:
                        continue
                    if prev_role != "user":
                        self.history_box.insert(tk.END, "▸ 선생님\n", "sensei_speaker")
                    self.history_box.insert(tk.END, f" {shown_u} \n", "sensei_line")
                    if corr_u and raw_u and corr_u != raw_u:
                        self.history_box.insert(tk.END, f"✨ 문맥 교정됨 (원문: {raw_u})\n", "stt_fixed_note")
                    prev_role = "user"
                else:
                    jp = str(turn.get("jp_text") or "").strip()
                    kr = str(turn.get("kr_text") or "").strip()
                    if not jp and not kr:
                        continue
                    if prev_role != "assistant":
                        av = self._get_momotalk_photo("portrait", s_eid, 22, "#FFFFFF", "#FB7390")
                        if av is not None:
                            self._history_img_refs.append(av)
                            self.history_box.image_create(tk.END, image=av)
                            self.history_box.insert(tk.END, f" ▸ {disp_name}\n", "speaker")
                        else:
                            self.history_box.insert(tk.END, f"▸ {disp_name}\n", "speaker")
                    if mode == "jp_only":
                        self.history_box.insert(tk.END, f"{jp or kr}\n", "jp_dual_line")
                    elif mode == "kr_only":
                        self.history_box.insert(tk.END, f"{kr or jp}\n", "kr_dual_line")
                    else:
                        if jp and kr and jp == kr:
                            self.history_box.insert(tk.END, f"{jp}\n", "jp_dual_line")
                        else:
                            if jp:
                                self.history_box.insert(tk.END, f"{jp}\n", "jp_dual_line")
                            if kr:
                                self.history_box.insert(tk.END, f"{kr}\n", "kr_dual_line")
                    prev_role = "assistant"

        self.history_box.see(tk.END)
        self.history_box.configure(state="disabled")

    def _push_memory_context_to_connector(self, mem_ctx: str) -> bool:
        """Push updated memory context into `gemini_mgr` when `update_memory_context` is supported (T-08)."""
        mgr = getattr(self, "gemini_mgr", None)
        fn = getattr(mgr, "update_memory_context", None)
        if not callable(fn):
            return False
        try:
            fn(str(mem_ctx or ""))
            return True
        except Exception as exc:
            _BRIDGE_LOGGER.warning("gemini_mgr.update_memory_context failed: %s", exc, exc_info=True)
            return False

    def _refresh_active_call_memory_context(
        self,
        *,
        base_cid: str | None = None,
        track: str | None = None,
        max_recent_turns: int | None = 0,
        exclude_session_id: str = "",
    ) -> str:
        """Rebuild `_active_call_memory_context` for the active session and push it to the connector (T-08)."""
        with self._active_memory_session_lock:
            cur_sess = dict(self._active_memory_session) if self._active_memory_session else None
        if not cur_sess or cur_sess.get("ephemeral"):
            return ""
        sess_cid = str(cur_sess.get("base_cid") or "")
        sess_track = str(cur_sess.get("track") or "")
        if base_cid is not None and sess_cid != base_cid:
            return ""
        if track is not None and sess_track != track:
            return ""
        ch_data = None if sess_cid == "__custom__" else (
            self.characters.get(sess_cid) if isinstance(getattr(self, "characters", None), dict) else None
        )
        if ch_data is None and sess_cid != "__custom__" and sess_cid == getattr(self, "current_char_id", ""):
            ch_data = getattr(self, "current_char", None)
        refreshed_ctx, _ = _call_build_memory_context_block(
            self.memory_mgr,
            base_cid=sess_cid,
            track=sess_track,
            char_data=ch_data,
            current_variant=str(cur_sess.get("persona_variant") or "official"),
            reply_lang=str(cur_sess.get("reply_language") or self._get_reply_language()),
            max_recent_turns=max_recent_turns,
            exclude_session_id=exclude_session_id,
        )
        self._active_call_memory_context = refreshed_ctx
        self._push_memory_context_to_connector(refreshed_ctx)
        return refreshed_ctx

    def _start_active_memory_session(self) -> None:
        """Open a persistent session (unless ephemeral) and capture the memory context for this call."""
        base_cid, track = self._get_active_memory_key()
        rlang = self._get_reply_language()
        cur_vcode = (
            "custom"
            if bool(self.cfg.get("use_custom_persona", False))
            else PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
        )
        is_eph = bool(self.temporary_call_var.get())
        if is_eph:
            with self._active_memory_session_lock:
                self._active_memory_session = {
                    "base_cid": base_cid,
                    "track": track,
                    "persona_variant": cur_vcode,
                    "reply_language": rlang,
                    "session_id": "",
                    "ephemeral": True,
                }
            self._active_call_memory_context = ""
            self._push_memory_context_to_connector("")
            self.log("🕵️ [임시 통화] 기억 주입 및 대화 기록 저장을 건너뜁니다.")
            return

        try:
            mem_ctx, has_past = _call_build_memory_context_block(
                self.memory_mgr,
                base_cid=base_cid,
                track=track,
                char_data=None if base_cid == "__custom__" else self.current_char,
                current_variant=cur_vcode,
                reply_lang=rlang,
            )
            self._active_call_memory_context = mem_ctx
            self._push_memory_context_to_connector(mem_ctx)
            if mem_ctx:
                counts = self.memory_mgr.get_student_memory_counts(base_cid, track)
                reset_note = (
                    " · 직전 대사 톤 리셋"
                    if ("[페르소나 전환 안내]" in mem_ctx or "[ペルソナ切替案内]" in mem_ctx)
                    else ""
                )
                self.log(
                    f"🧠 [기억 연동] 확정 기억 {counts['confirmed']}개 · 화제 {counts['threads']}개 · "
                    f"{'이전 대화 맥락' if has_past else '공통 선생님 프로필'}을 반영합니다{reset_note}."
                )

            eid = getattr(self, "current_momotalk_entry_id", self.current_char_id)
            ent = self.momotalk_entry_map.get(eid) or {}
            costume_kr = str(ent.get("costume_label_kr") or "").strip() if ent.get("is_costume_variant") else ""
            begin_kwargs: dict[str, Any] = {
                "base_cid": base_cid,
                "track": track,
                "entry_id": base_cid if ent.get("is_costume_variant") else eid,
                "costume_label_kr": costume_kr,
                "reply_language": rlang,
                "persona_variant": cur_vcode,
            }
            if _fn_accepts_kwarg(self.memory_mgr.begin_session, "char_data"):
                begin_kwargs["char_data"] = None if base_cid == "__custom__" else self.current_char
            try:
                sess_id = self.memory_mgr.begin_session(**begin_kwargs)
            except TypeError:
                begin_kwargs.pop("char_data", None)
                sess_id = self.memory_mgr.begin_session(**begin_kwargs)
            with self._active_memory_session_lock:
                self._active_memory_session = {
                    "base_cid": base_cid,
                    "track": track,
                    "persona_variant": cur_vcode,
                    "reply_language": rlang,
                    "session_id": sess_id,
                    "ephemeral": False,
                }
        except Exception as exc:
            safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self.log(f"⚠️ [기억 시작 경고] 기억 저장소 접근 오류({safe_exc}) → 이번 통화는 임시 통화(비저장)로 안전하게 진행합니다.")
            with self._active_memory_session_lock:
                self._active_memory_session = {
                    "base_cid": base_cid,
                    "track": track,
                    "persona_variant": cur_vcode,
                    "reply_language": rlang,
                    "session_id": "",
                    "ephemeral": True,
                }
            self._active_call_memory_context = ""
            self._push_memory_context_to_connector("")

    def _record_memory_turn(
        self,
        role: str,
        jp_text: str = "",
        kr_text: str = "",
        raw_stt: str = "",
        is_proactive_ping: bool = False,
        register_drift: bool = False,
    ) -> None:
        with self._active_memory_session_lock:
            sess = dict(self._active_memory_session) if self._active_memory_session else None
        if not sess or sess.get("ephemeral") or not sess.get("session_id"):
            return
        try:
            append_kwargs: dict[str, Any] = {
                "base_cid": sess["base_cid"],
                "track": sess["track"],
                "session_id": sess["session_id"],
                "role": role,
                "jp_text": jp_text,
                "kr_text": kr_text,
                "raw_stt": raw_stt,
                "is_proactive_ping": is_proactive_ping,
            }
            if _fn_accepts_kwarg(self.memory_mgr.append_turn, "register_drift"):
                append_kwargs["register_drift"] = bool(register_drift)
            try:
                _n, should_cp = self.memory_mgr.append_turn(**append_kwargs)
            except TypeError:
                append_kwargs.pop("register_drift", None)
                _n, should_cp = self.memory_mgr.append_turn(**append_kwargs)
            if should_cp:
                self._enqueue_memory_summary(sess["base_cid"], sess["track"], sess["session_id"], is_checkpoint=True)
        except Exception as exc:
            self.log(f"[기억 기록 경고] {exc}")

    def _finalize_active_memory_session(self, run_summary: bool = True) -> None:
        with self._active_memory_session_lock:
            sess = self._active_memory_session
            self._active_memory_session = None
        if not sess or sess.get("ephemeral") or not sess.get("session_id"):
            return
        try:
            res = self.memory_mgr.end_session(
                base_cid=sess["base_cid"],
                track=sess["track"],
                session_id=sess["session_id"],
            )
            if res.get("kept"):
                self._recent_called_entry_ids = self.memory_mgr.get_recent_entry_ids()
                if not self._closing:
                    self._schedule_ui(self._on_memory_data_changed)
            if run_summary and res.get("needs_summary"):
                self._enqueue_memory_summary(sess["base_cid"], sess["track"], sess["session_id"], is_checkpoint=False)
        except Exception as exc:
            self.log(f"[기억 종료 처리 경고] {exc}")

    def _ensure_memory_summary_worker(self) -> None:
        if self._memory_summary_worker_started:
            return
        self._memory_summary_worker_started = True
        threading.Thread(
            target=self._memory_summary_worker_loop,
            daemon=True,
            name="memory-summary-worker",
        ).start()

    def _enqueue_memory_summary(self, base_cid: str, track: str, session_id: str, is_checkpoint: bool = False) -> None:
        if self._closing or not base_cid or not session_id:
            return
        key = (base_cid, track, session_id)
        with self._memory_summary_inflight_lock:
            if key in self._memory_summary_inflight:
                # Preserve call-end / follow-up summary requests arriving while a checkpoint is in-flight
                self._memory_summary_pending_rescan.add(key)
                return
            self._memory_summary_inflight.add(key)
        self._ensure_memory_summary_worker()
        try:
            self._memory_summary_queue.put_nowait((base_cid, track, session_id, bool(is_checkpoint)))
        except queue.Full:
            with self._memory_summary_inflight_lock:
                self._memory_summary_inflight.discard(key)

    def _schedule_pending_memory_recovery_async(self) -> None:
        """Pick up any crash-interrupted unsummarized sessions gently once a Gemini backend is ready."""
        if self._memory_recovery_scheduled or self._closing:
            return
        self._memory_recovery_scheduled = True

        def _scan() -> None:
            try:
                pending = self.memory_mgr.list_pending_summary_targets()
                for bcid, tr, sid in pending[:5]:
                    self._enqueue_memory_summary(bcid, tr, sid, is_checkpoint=False)
            except Exception:
                pass

        threading.Thread(target=_scan, daemon=True, name="memory-recovery-scan").start()

    def _memory_summary_worker_loop(self) -> None:
        while not self._closing:
            try:
                base_cid, track, session_id, is_checkpoint = self._memory_summary_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            key = (base_cid, track, session_id)
            try:
                ch_data = None if base_cid == "__custom__" else self.characters.get(base_cid)
                req = self.memory_mgr.prepare_summary_request(
                    base_cid=base_cid,
                    track=track,
                    session_id=session_id,
                    char_data=ch_data,
                )
                if req is None:
                    continue
                provider = self._get_ai_provider()
                backend = str(self.cfg.get("gemini_backend", "browser"))
                # Claude & ChatGPT Web enforce single concurrent stream per account:
                # defer mid-call LLM summary extraction to call end instead of opening a 2nd CDP tab mid-call,
                # but STILL push the latest locally stored memory context into the connector (T-08).
                if is_checkpoint and self.companion_running and backend == "browser" and provider in ("claude", "chatgpt"):
                    short = AI_PROVIDER_SHORT_NAMES[provider]
                    try:
                        self._refresh_active_call_memory_context(
                            base_cid=base_cid,
                            track=track,
                            max_recent_turns=6,
                        )
                    except Exception:
                        pass
                    self.log(f"🧠 [기억 정제 연기] {short} 웹 단일 스트림 보호를 위해 중간 체크포인트 요약을 통화 종료 시점으로 연기하고 최신 맥락만 동기화합니다.")
                    continue
                active_key = self._get_active_api_key(provider)
                active_api_model = self._get_active_api_model(provider)
                b_model = self._get_active_browser_model(provider)
                kind_lbl = "중간 체크포인트" if is_checkpoint else "통화 종료"
                self.log(f"🧠 [기억 정제 시작] {base_cid} ({kind_lbl} · 문맥 오타 교정 및 핵심 기억 추출 중)...")
                raw_out = self.gemini_mgr.run_background_task(
                    backend_mode=backend,
                    api_key=active_key,
                    api_model=active_api_model,
                    prompt=req["prompt"],
                    browser_model=b_model,
                    thinking_level="low",
                    timeout_sec=45.0,
                    provider=provider,
                )
                if not raw_out:
                    continue
                parsed = parse_memory_extraction_json(raw_out)
                if parsed is None:
                    self.log("[기억 정제 경고] 요약 응답 JSON 해석에 실패해 기존 기억을 안전하게 유지합니다.")
                    continue
                stats = self.memory_mgr.apply_extraction_result(
                    base_cid=base_cid,
                    track=track,
                    session_id=session_id,
                    parsed=parsed,
                    covered_turn_count=int(req["covered_turn_count"]),
                    snapshot_reason=f"{kind_lbl} 자동 요약 전 백업",
                )
                self.log(
                    f"🧠 [기억 정제 완료] 확정 +{stats['added_confirmed']} · 승격 +{stats['promoted']} · "
                    f"보류 +{stats['added_pending']} · STT 교정 {stats['stt_repaired']}건"
                )
                # Refresh active call memory context immediately and push to connector so long calls retain earlier turns (T-08)
                try:
                    self._refresh_active_call_memory_context(
                        base_cid=base_cid,
                        track=track,
                        max_recent_turns=0,
                    )
                except Exception:
                    pass
                if not self._closing:
                    self._schedule_ui(self._refresh_momotalk_header_and_cards)
            except Exception as exc:
                self.log(f"[기억 정제 오류] {exc}")
            finally:
                rescan_needed = False
                with self._memory_summary_inflight_lock:
                    self._memory_summary_inflight.discard(key)
                    if key in self._memory_summary_pending_rescan:
                        self._memory_summary_pending_rescan.discard(key)
                        rescan_needed = True
                if rescan_needed and not self._closing:
                    self._enqueue_memory_summary(base_cid, track, session_id, is_checkpoint=False)

    def get_current_char_trait_profile(self, char_id: str | None = None) -> dict[str, Any]:
        """Return the active Layer-3 personality trait profile for `char_id` (or current character)."""
        cid = str(char_id or getattr(self, "current_char_id", "") or "").strip()
        return get_character_trait_profile(getattr(self, "cfg", None), cid)

    def _notify_studio_trait_weights_changed(self) -> None:
        studio = getattr(self, "_voice_reader_studio_dlg", None)
        if studio is not None and not getattr(studio, "_destroyed", False):
            refresher = getattr(studio, "refresh_trait_weights_ui", None)
            if callable(refresher):
                try:
                    refresher()
                except Exception:
                    pass

    def open_persona_trait_weights_dialog(
        self,
        char_id: str | None = None,
        *,
        traits_only: bool = False,
        parent: Any = None,
        on_saved_extra: Any = None,
    ) -> Any:
        """Open the MomoTalk Persona/Language+Traits modal (or `traits_only=True` compact editor from Studio)."""
        cid = str(char_id or getattr(self, "current_char_id", "") or "").strip()
        if not cid:
            chars = getattr(self, "characters", None) or {}
            cid = "Aru" if "Aru" in chars else next(iter(chars), "")
        if not cid:
            return None
        existing = getattr(self, "_persona_trait_dlg", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    same_target = (
                        str(getattr(existing, "char_id", "") or "") == cid
                        and bool(getattr(existing, "_traits_only", False)) == bool(traits_only)
                    )
                    if same_target:
                        existing.lift()
                        existing.focus_force()
                        return existing
                    existing.destroy()
            except Exception:
                pass
        ch = (getattr(self, "characters", None) or {}).get(cid) or getattr(self, "current_char", None) or {}
        cname = str(ch.get("name_kr") or cid)
        cur_prof = self.get_current_char_trait_profile(cid)

        cur_rlang = self._get_reply_language()
        cur_pvar = PERSONA_LABEL_TO_CODE.get(
            self.persona_variant_var.get() if hasattr(self, "persona_variant_var") else "",
            str(self.cfg.get("persona_prompt_variant", "official") or "official"),
        )
        initial_persona_settings = {
            "persona_prompt_variant": cur_pvar,
            "proactive_prompt_append": (
                bool(self.proactive_prompt_var.get())
                if hasattr(self, "proactive_prompt_var")
                else bool(self.cfg.get("proactive_prompt_append", True))
            ),
            "reply_language": cur_rlang,
            "jp_beginner_lover_mode": (
                False
                if cur_rlang == "ko"
                else (
                    bool(self.jp_beginner_coach_var.get())
                    if hasattr(self, "jp_beginner_coach_var")
                    else bool(self.cfg.get("jp_beginner_lover_mode", False))
                )
            ),
            "use_custom_persona": bool(self.cfg.get("use_custom_persona", False)),
            "custom_persona_prompt": str(self.cfg.get("custom_persona_prompt", "") or ""),
        }

        def _on_saved_traits_only(saved_cid: str, new_prof: dict[str, Any]) -> None:
            with self._cfg_persist_lock:
                set_character_trait_profile(self.cfg, saved_cid, new_prof)
            self._persist_cfg_locked()
            self._refresh_momotalk_header_and_cards()
            self._notify_studio_trait_weights_changed()
            if callable(on_saved_extra):
                try:
                    on_saved_extra(saved_cid, new_prof)
                except Exception:
                    pass
            badge = format_trait_badge_text(new_prof)
            if badge:
                self.log(f"🎭 [{cname} 성격 가중치 저장] {badge} (원본 JSON 유지 · 로컬 설정 반영)")
            else:
                self.log(f"🎭 [{cname} 성격 가중치 초기화] 기본 원작 설정으로 복원했습니다.")
            if saved_cid == getattr(self, "current_char_id", ""):
                self._on_active_persona_potentially_changed("성격 가중치 변경")

        def _on_saved_all(saved_cid: str, new_prof: dict[str, Any], new_ps: dict[str, Any]) -> None:
            prev_rlang = self._get_reply_language()
            new_rlang = "ko" if str(new_ps.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
            new_pvar = str(new_ps.get("persona_prompt_variant", "official") or "official").strip()
            if new_pvar not in PERSONA_VARIANT_LABELS:
                new_pvar = "official"
            new_proactive = bool(new_ps.get("proactive_prompt_append", True))
            new_coach = False if new_rlang == "ko" else bool(new_ps.get("jp_beginner_lover_mode", False))
            new_use_custom = bool(new_ps.get("use_custom_persona", False))
            new_custom_prompt = str(new_ps.get("custom_persona_prompt", "") or "")

            lang_changed = new_rlang != prev_rlang
            if lang_changed and hasattr(self, "ref_id_var"):
                prev_voice = extract_model_id(self.ref_id_var.get())
                if self.current_char_id and prev_voice:
                    self._set_saved_voice_id(self.current_char_id, prev_voice, reply_lang=prev_rlang)

            with self._cfg_persist_lock:
                set_character_trait_profile(self.cfg, saved_cid, new_prof)
                self.cfg["persona_prompt_variant"] = new_pvar
                self.cfg["proactive_prompt_append"] = new_proactive
                self.cfg["reply_language"] = new_rlang
                self.cfg["jp_beginner_lover_mode"] = new_coach
                self.cfg["use_custom_persona"] = new_use_custom
                self.cfg["custom_persona_prompt"] = new_custom_prompt

            if hasattr(self, "persona_variant_var"):
                self.persona_variant_var.set(PERSONA_VARIANT_LABELS.get(new_pvar, PERSONA_VARIANT_LABELS["official"]))
            if hasattr(self, "proactive_prompt_var"):
                self.proactive_prompt_var.set(new_proactive)
            if hasattr(self, "reply_language_var"):
                self.reply_language_var.set(new_rlang)
            self._update_reply_language_toggle_style()
            if hasattr(self, "jp_beginner_coach_var"):
                self.jp_beginner_coach_var.set(new_coach)
            self._update_jp_coach_toggle_style()

            if lang_changed and hasattr(self, "ref_id_var"):
                new_voice = self._get_saved_voice_id(self.current_char_id, reply_lang=new_rlang)
                self.ref_id_var.set(new_voice)
                with self._cfg_persist_lock:
                    self.cfg["fish_reference_id"] = new_voice

            self._persist_cfg_locked()
            self._sync_mic_stt_config()
            self._refresh_persona_summary_ui()
            self._refresh_companion_badges()
            self._refresh_momotalk_header_and_cards()
            self._notify_studio_trait_weights_changed()
            if lang_changed:
                self._refresh_character_filter_list(keep_current=True)
            if callable(on_saved_extra):
                try:
                    on_saved_extra(saved_cid, new_prof)
                except Exception:
                    pass

            badge = format_trait_badge_text(new_prof)
            mode_txt = "커스텀 페르소나" if new_use_custom else PERSONA_VARIANT_LABELS.get(new_pvar, new_pvar)
            lang_txt = "한국어" if new_rlang == "ko" else ("일본어+눈높이" if new_coach else "일본어")
            trait_txt = f" · 성격 {badge}" if badge else ""
            self.log(f"🎭 [{cname} 페르소나·성격 저장] {mode_txt} · {lang_txt}{trait_txt}")
            self._on_active_persona_potentially_changed("페르소나·언어·성격 가중치 변경")

        dlg = open_persona_trait_weights_dialog(
            parent if parent is not None else self.root,
            char_id=cid,
            char_name=cname,
            initial_profile=cur_prof,
            on_save=_on_saved_traits_only,
            initial_persona_settings=initial_persona_settings,
            on_save_all=(None if traits_only else _on_saved_all),
            app=self,
            traits_only=bool(traits_only),
        )
        self._persona_trait_dlg = dlg
        return dlg

    def _refresh_momotalk_header_and_cards(self) -> None:
        if not hasattr(self, "btn_momotalk_call"):
            return

        if not self._momotalk_char_activated:
            self.lbl_momo_hdr_avatar.configure(image="", text="")
            self.lbl_momo_hdr_name.configure(text="")
            self.lbl_momo_hdr_sub.configure(text="")
            if hasattr(self, "lbl_momo_hdr_heart"):
                self.lbl_momo_hdr_heart.pack_forget()
            if hasattr(self, "lbl_momo_hdr_persona_badge"):
                self.lbl_momo_hdr_persona_badge.pack_forget()
            if hasattr(self, "lbl_momo_hdr_trait_badge"):
                self.lbl_momo_hdr_trait_badge.pack_forget()
            if hasattr(self, "lbl_momo_card_heart"):
                self.lbl_momo_card_heart.place_forget()
            if hasattr(self, "btn_momotalk_auto_voice"):
                self.btn_momotalk_auto_voice.pack_forget()
            if hasattr(self, "_momo_card_voice_bar"):
                self._momo_card_voice_bar.pack_forget()
            self.btn_momotalk_call.configure(
                state="disabled",
                text="📞",
                bg="#E2E8F0",
                fg="#94A3B8",
            )
            if hasattr(self, "btn_momotalk_memory"):
                self.btn_momotalk_memory.configure(state="disabled", text="🧠", bg="#F1F5F9", fg="#94A3B8")
            if hasattr(self, "btn_momotalk_traits"):
                self.btn_momotalk_traits.configure(state="normal", text="🎭", bg="#FFF1F4", fg="#BE185D")
            self._momo_card_outer.place_forget()
            if hasattr(self, "_momo_card_scroll"):
                self._momo_card_scroll.pack_forget()
            if hasattr(self, "_momo_history_frame"):
                self._momo_history_frame.pack_forget()
            self._momo_empty_logo_lbl.place(relx=0.5, rely=0.48, anchor="center")
            self.btn_momo_start_cta.configure(
                state="disabled",
                text="📞",
                bg="#E2E8F0",
                fg="#94A3B8",
            )
            return

        eid = self.current_momotalk_entry_id or self.current_char_id
        ent = self.momotalk_entry_map.get(eid) or {}
        ch = self.current_char
        disp_name = str(ent.get("name_kr") or ch.get("name_kr") or eid)
        status_msg = str(ent.get("status_message_kr") or "").strip()

        hdr_av = self._get_momotalk_photo("portrait", eid, 42, "#FFFFFF", "#FB7390")
        if hdr_av is not None:
            self._hdr_avatar_ref = hdr_av
            self.lbl_momo_hdr_avatar.configure(image=hdr_av)
        self.lbl_momo_hdr_name.configure(text=disp_name)
        self.lbl_momo_hdr_sub.configure(text=status_msg)
        has_voice_link = self._has_active_language_voice_link(eid)
        if hasattr(self, "lbl_momo_hdr_heart"):
            if has_voice_link:
                hdr_heart, _ = self._get_momotalk_heart_photo(size=18, enqueue=True)
                if hdr_heart is not None:
                    self._hdr_heart_ref = hdr_heart
                    self.lbl_momo_hdr_heart.configure(image=hdr_heart)
                    self.lbl_momo_hdr_heart.pack(side="left", padx=(6, 0))
                else:
                    self.lbl_momo_hdr_heart.pack_forget()
            else:
                self.lbl_momo_hdr_heart.pack_forget()
        if hasattr(self, "lbl_momo_hdr_persona_badge"):
            p_vcode = PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
            b_txt, b_bg, b_fg = get_variant_badge_info(
                p_vcode,
                use_custom=bool(self.cfg.get("use_custom_persona", False)),
            )
            self.lbl_momo_hdr_persona_badge.configure(text=b_txt, bg=b_bg, fg=b_fg)
            self.lbl_momo_hdr_persona_badge.pack(side="left", padx=(8, 0))
        active_trait_prof = self.get_current_char_trait_profile(self.current_char_id)
        trait_badge_txt = format_trait_badge_text(active_trait_prof)
        if hasattr(self, "lbl_momo_hdr_trait_badge"):
            if trait_badge_txt and not bool(self.cfg.get("use_custom_persona", False)):
                self.lbl_momo_hdr_trait_badge.configure(text=trait_badge_txt, bg="#FFF1F4", fg="#BE185D")
                self.lbl_momo_hdr_trait_badge.pack(side="left", padx=(6, 0))
            else:
                self.lbl_momo_hdr_trait_badge.pack_forget()
        if hasattr(self, "btn_momotalk_traits"):
            if is_trait_profile_active(active_trait_prof):
                self.btn_momotalk_traits.configure(state="normal", text="🎭", bg="#FFF1F4", fg="#BE185D")
            else:
                self.btn_momotalk_traits.configure(state="normal", text="🎭", bg="#F1F5F9", fg="#475569")
        if hasattr(self, "lbl_momo_card_heart"):
            if has_voice_link:
                card_heart, _ = self._get_momotalk_heart_photo(size=24, enqueue=True)
                if card_heart is not None:
                    self._card_heart_ref = card_heart
                    self.lbl_momo_card_heart.configure(image=card_heart)
                    self.lbl_momo_card_heart.place(relx=1.0, rely=0.0, anchor="ne", x=12, y=-8)
                else:
                    self.lbl_momo_card_heart.place_forget()
            else:
                self.lbl_momo_card_heart.place_forget()

        if self._call_ui_state in ("calling", "connected"):
            self.btn_momotalk_call.configure(state="normal", text="📵", bg="#EF4444", fg="#FFFFFF")
        else:
            self.btn_momotalk_call.configure(state="normal", text="📞", bg="#FB7390", fg="#FFFFFF")

        base_cid, track = self._get_active_memory_key()
        mem_counts = self.memory_mgr.get_student_memory_counts(base_cid, track)
        has_hist = mem_counts["sessions"] > 0

        if hasattr(self, "btn_momotalk_memory"):
            if mem_counts["pending"] > 0:
                self.btn_momotalk_memory.configure(
                    state="normal",
                    text=f"🧠 {mem_counts['confirmed']}+",
                    bg="#FEF3C7",
                    fg="#92400E",
                )
            elif mem_counts["confirmed"] > 0:
                self.btn_momotalk_memory.configure(
                    state="normal",
                    text=f"🧠 {mem_counts['confirmed']}",
                    bg="#FFEAF0",
                    fg="#D94B6A",
                )
            else:
                self.btn_momotalk_memory.configure(
                    state="normal",
                    text="🧠",
                    bg="#F1F5F9",
                    fg="#475569",
                )
        self._update_ephemeral_toggle_style()
        self._update_missing_voice_cta_ui()

        self._momo_empty_logo_lbl.place_forget()
        if has_hist and (not self._idle_force_profile_card) and hasattr(self, "_momo_history_frame"):
            self._momo_card_outer.place_forget()
            if hasattr(self, "_momo_card_scroll"):
                self._momo_card_scroll.pack_forget()
            self._momo_history_frame.pack(fill="both", expand=True)
            self._render_momotalk_history_timeline(base_cid, track, disp_name, eid)
        else:
            if hasattr(self, "_momo_history_frame"):
                self._momo_history_frame.pack_forget()
            if hasattr(self, "_momo_card_scroll"):
                self._momo_card_scroll.pack(fill="both", expand=True)
            self._momo_card_outer.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.72)
            if hasattr(self, "btn_card_back_to_history"):
                if has_hist:
                    self.btn_card_back_to_history.pack(pady=(10, 0))
                else:
                    self.btn_card_back_to_history.pack_forget()
            self._sync_momo_card_scroll_layout()
            if hasattr(self, "_momo_card_scroll"):
                self._momo_card_scroll.scroll_to_top()

        card_av = self._get_momotalk_photo("portrait", eid, 104, "#FFFFFF", "#FB7390")
        if card_av is not None:
            self._card_avatar_ref = card_av
            self.lbl_momo_card_avatar.configure(image=card_av)
        self.lbl_momo_card_title.configure(text=disp_name)
        self.lbl_momo_card_status.configure(text=status_msg)
        self.btn_momo_start_cta.configure(
            state="normal",
            text="📞",
            bg="#FB7390",
            fg="#FFFFFF",
        )
        if hasattr(self, "lbl_live_char_name"):
            self.lbl_live_char_name.configure(text=disp_name)
        if hasattr(self, "lbl_calling_name"):
            self.lbl_calling_name.configure(text=disp_name)
            self.lbl_calling_sub.configure(text=status_msg)

    def _format_missing_voice_cta_tooltip(self) -> str:
        if not self._momotalk_char_activated:
            return ""
        cid = self.current_char_id
        v_lang = self._voice_lang_code()
        gen_state = self._get_active_voice_gen_state(cid, v_lang)
        if gen_state is not None:
            return gen_state[1] or "목소리를 자동 생성·연결하는 중입니다..."
        from src.controller.fish_batch_builder import get_student_voice_availability

        avail = get_student_voice_availability(self.current_char, lang=v_lang, cfg=self.cfg)
        if avail == "unvoiced_npc":
            return "인게임 음성이 없는 NPC입니다. 클릭해 Fish Audio 공개 보이스를 검색·연결할 수 있습니다."
        if avail == "fallback_other_lang":
            other = "일본어(JP)" if v_lang == "KR" else "한국어(KR)"
            return f"현재 언어 음성 팩이 없어 대신 {other} 원음으로 Fish Audio 보이스를 자동 생성하고 링크를 연결합니다."
        lang_nm = "🇰🇷 한국어 더빙" if v_lang == "KR" else "🇯🇵 일본어 원음"
        return (
            f"이 학생의 {lang_nm} 목소리 링크가 없습니다.\n"
            "클릭 한 번으로 스팀 원음 추출 → Fish Audio 보이스 자동 생성 → 모모톡 링크 연결까지 한 번에 완료합니다."
        )

    def _update_missing_voice_cta_ui(self) -> None:
        if not hasattr(self, "btn_momotalk_auto_voice") or not hasattr(self, "_momo_card_voice_bar"):
            return
        if (
            not ENABLE_ON_DEMAND_VOICE_UI
            or not self._momotalk_char_activated
            or bool(self.cfg.get("use_custom_persona", False))
            or self._call_ui_state in ("calling", "connected")
        ):
            self.btn_momotalk_auto_voice.pack_forget()
            self._momo_card_voice_bar.pack_forget()
            return

        cid = self.current_char_id
        v_lang = self._voice_lang_code()
        other_lang = "JP" if v_lang == "KR" else "KR"
        gen_state = self._get_active_voice_gen_state(cid, v_lang)
        has_active_link = self._has_active_language_voice_link(cid)
        has_jp, has_kr = self._get_student_voice_link_flags(cid)

        from src.controller.fish_batch_builder import get_student_voice_availability

        avail = get_student_voice_availability(self.current_char, lang=v_lang, cfg=self.cfg)
        other_linked = has_jp if other_lang == "JP" else has_kr

        # Active generation in progress for this student -> display live progress pill & card status
        if gen_state is not None:
            stage, msg = gen_state
            stage_short = {
                "sync": "⏳ 계정 확인 중...",
                "extract": "⏳ 원음 추출 중...",
                "upload": "⏳ 보이스 생성 중...",
                "alt": "⏳ 보조 보이스 생성...",
                "link": "⏳ 링크 연결 중...",
            }.get(stage, "⏳ 생성 중...")
            self.btn_momotalk_auto_voice.configure(
                text=stage_short,
                state="disabled",
                bg="#FEF3C7",
                fg="#92400E",
            )
            if not self.btn_momotalk_auto_voice.winfo_manager():
                self.btn_momotalk_auto_voice.pack(side="right", padx=(0, 6))
            self.btn_momo_card_auto_voice.configure(
                text=stage_short,
                state="disabled",
                bg="#FEF3C7",
                fg="#92400E",
            )
            self.lbl_momo_card_voice_status.configure(text=msg, fg="#B45309")
            if not self._momo_card_voice_bar.winfo_manager():
                self._momo_card_voice_bar.pack(pady=(12, 0))
            self._sync_momo_card_scroll_layout()
            return

        # Already linked for current language (or JP-only student in KR mode whose JP link is already set) -> hide cleanly
        if has_active_link or (avail == "fallback_other_lang" and other_linked):
            self.btn_momotalk_auto_voice.pack_forget()
            self._momo_card_voice_bar.pack_forget()
            self._sync_momo_card_scroll_layout()
            return

        if avail == "unvoiced_npc":
            hdr_txt = "🔍 보이스 검색"
            card_txt = "🔍 Fish Audio 공개 보이스 검색 · 연결"
            hint_txt = "인게임 보이스 미실장 캐릭터예요 — 공개 보이스를 검색해 바로 연결할 수 있어요"
            bg_c, fg_c, abg_c, afg_c = "#EFF6FF", "#1D4ED8", "#DBEAFE", "#1E40AF"
        elif avail == "fallback_other_lang":
            fb_lbl = "🇯🇵 일본어 원음" if other_lang == "JP" else "🇰🇷 한국어 더빙"
            hdr_txt = f"✨ {other_lang} 원음 생성"
            card_txt = f"✨ {fb_lbl} 자동 생성 · 연결"
            hint_txt = "이 언어 더빙 팩이 없는 학생이에요 — 원음 보이스를 자동 생성해 바로 연결합니다"
            bg_c, fg_c, abg_c, afg_c = "#FFF1F4", "#D94B6A", "#FECDD3", "#BE185D"
        elif v_lang == "KR":
            hdr_txt = "✨ KR 목소리 생성"
            card_txt = "✨ 🇰🇷 한국어 목소리 자동 생성 · 연결"
            hint_txt = (
                "한국어 더빙 링크가 아직 없어요 — 버튼 한 번으로 자동 생성하고 연결합니다"
                if has_jp
                else "목소리 링크가 없어요 — 버튼 한 번으로 한국어 보이스를 자동 생성·연결합니다"
            )
            bg_c, fg_c, abg_c, afg_c = "#F0FDFA", "#0F766E", "#CCFBF1", "#115E59"
        else:
            hdr_txt = "✨ 목소리 생성"
            card_txt = "✨ 🇯🇵 일본어 목소리 자동 생성 · 연결"
            hint_txt = "목소리 링크가 없어요 — 버튼 한 번으로 자동 생성하고 모모톡에 바로 연결합니다"
            bg_c, fg_c, abg_c, afg_c = "#FFF1F4", "#D94B6A", "#FECDD3", "#BE185D"

        self.btn_momotalk_auto_voice.configure(
            text=hdr_txt,
            state="normal",
            bg=bg_c,
            fg=fg_c,
            activebackground=abg_c,
            activeforeground=afg_c,
        )
        if not self.btn_momotalk_auto_voice.winfo_manager():
            self.btn_momotalk_auto_voice.pack(side="right", padx=(0, 6))

        self.btn_momo_card_auto_voice.configure(
            text=card_txt,
            state="normal",
            bg=bg_c,
            fg=fg_c,
            activebackground=abg_c,
            activeforeground=afg_c,
        )
        self.lbl_momo_card_voice_status.configure(text=hint_txt, fg="#64748B")
        if not self._momo_card_voice_bar.winfo_manager():
            self._momo_card_voice_bar.pack(pady=(12, 0))
        self._sync_momo_card_scroll_layout()

    def _on_click_quick_auto_voice(self) -> None:
        """1-click main screen CTA: auto-generate & link voice, or open search for unvoiced NPCs."""
        if not ENABLE_ON_DEMAND_VOICE_UI or not self._momotalk_char_activated:
            return
        cid = self.current_char_id
        v_lang = self._voice_lang_code()
        other_lang = "JP" if v_lang == "KR" else "KR"
        from src.controller.fish_batch_builder import get_student_voice_availability

        avail = get_student_voice_availability(self.current_char, lang=v_lang, cfg=self.cfg)
        if avail == "unvoiced_npc":
            self.open_voice_search_dialog()
            return
        target_lang = other_lang if avail == "fallback_other_lang" else v_lang
        self.auto_generate_current_student_voice_async(target_cid=cid, target_lang=target_lang)

    def select_momotalk_character(self, entry_or_cid: str) -> None:
        ent = self.momotalk_entry_map.get(entry_or_cid)
        if ent is not None:
            eid = ent["entry_id"]
            bcid = ent["base_cid"]
        elif entry_or_cid in self.characters:
            eid = entry_or_cid
            bcid = entry_or_cid
        else:
            return
        if bcid not in self.characters:
            return
        prev_eid = getattr(self, "current_momotalk_entry_id", "")
        self._momotalk_char_activated = True
        self._idle_force_profile_card = False
        self.current_momotalk_entry_id = eid
        self.cfg["selected_momotalk_entry_id"] = eid
        self._apply_selected_character(bcid)
        if prev_eid != eid:
            self._on_active_persona_potentially_changed(f"모모톡 선택: {ent.get('name_kr', eid) if ent else eid}")
        self._sync_roster_selection_visual()
        if self._call_ui_state == "calling":
            self._redraw_calling_canvas()

    def _on_live_nudge_clicked(self) -> None:
        if self.companion_running:
            self.trigger_manual_companion_ping_async()
        elif self.running:
            self.trigger_manual_nudge_async()

    def toggle_momotalk_call(self) -> None:
        if self._call_ui_state in ("calling", "connected") or self.companion_running or self.running:
            self.stop_momotalk_call()
        else:
            self.start_momotalk_call()

    def start_momotalk_call(self) -> None:
        if not self._momotalk_char_activated:
            messagebox.showinfo("학생 선택 필요", "먼저 왼쪽 모모톡 목록에서 대화할 학생을 눌러 주세요.")
            return
        if self.companion_running or self.running or self._call_ui_state in ("calling", "connected"):
            return

        # Pre-check credentials & Whisper before starting ringback/calling screen
        if not self._has_fish_tts_credentials():
            messagebox.showwarning(
                "Fish Audio 인증 필요",
                "먼저 ⚙️ 설정 창에서 Fish Audio API Key를 입력하거나 공식 MCP 웹 크레딧(OAuth)에 로그인해 주세요.",
            )
            self.open_settings_dialog(first_run=True, initial_tab=1)
            return

        provider = self._get_ai_provider()
        backend = str(self.cfg.get("gemini_backend", "browser"))
        if backend == "api" and not self._get_active_api_key(provider):
            api_lbl = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI(ChatGPT)"}[provider]
            messagebox.showwarning(
                f"{api_lbl} API Key 필요",
                f"먼저 ⚙️ 설정 창에서 {api_lbl} API Key를 입력하거나 전용 브라우저 모드로 전환해 주세요.",
            )
            self.open_settings_dialog(first_run=False, initial_tab=1)
            return

        if self.whisper_model is None:
            messagebox.showinfo("잠시만 기다려 주세요", "로컬 Whisper 음성인식 모델이 아직 초기화 중입니다. 2~3초 뒤 다시 눌러 주세요.")
            return

        # Guard if this student's voice is currently being auto-generated, or offer 1-click auto-create when missing
        if (
            ENABLE_ON_DEMAND_VOICE_UI
            and not bool(self.cfg.get("use_custom_persona", False))
            and not self._is_colab_s2pro_enabled()
        ):
            cid_chk = self.current_char_id
            v_lang_chk = self._voice_lang_code()
            gen_st = self._get_active_voice_gen_state(cid_chk, v_lang_chk)
            if gen_st is not None:
                messagebox.showinfo(
                    "목소리 생성 진행 중",
                    f"지금 [{self.current_char.get('name_kr', cid_chk)}]의 목소리를 자동 생성하고 있습니다.\n"
                    "잠시만 기다려 주시면 완료 즉시 통화할 수 있어요!",
                )
                return

            has_active_link = self._has_active_language_voice_link(cid_chk)
            has_any_link = self._has_student_voice_link(cid_chk)
            # In KR mode, if JP link already exists, Fish Audio can speak Korean via JP model without blocking.
            # Prompt only when there is NO usable voice link at all for this student!
            if not has_active_link and not (v_lang_chk == "KR" and has_any_link):
                from src.controller.fish_batch_builder import get_student_voice_availability

                avail = get_student_voice_availability(self.current_char, lang=v_lang_chk, cfg=self.cfg)
                cname_chk = str(self.current_char.get("name_kr") or cid_chk)
                other_lang_chk = "JP" if v_lang_chk == "KR" else "KR"
                if avail == "unvoiced_npc":
                    open_srch = messagebox.askyesno(
                        "목소리 링크 없음 (미실장 NPC)",
                        f"[{cname_chk}]은(는) 인게임 음성이 미실장된 NPC이며 연결된 목소리 링크가 없습니다.\n\n"
                        "지금 Fish Audio 공개 보이스 검색기를 열어 목소리를 연결할까요?",
                    )
                    if open_srch:
                        self.open_voice_search_dialog()
                    return
                target_gen_lang = other_lang_chk if avail == "fallback_other_lang" else v_lang_chk
                lang_label = "한국어 더빙" if target_gen_lang == "KR" else "일본어 원음"
                choice = messagebox.askyesnocancel(
                    "목소리 링크 없음 — 1클릭 자동 생성",
                    f"[{cname_chk}]의 목소리 링크가 아직 연결되지 않았습니다.\n\n"
                    f"• [예(Y)] 지금 바로 {lang_label} 목소리를 자동 생성·연결하고 통화 시작 (권장)\n"
                    "• [아니오(N)] 링크 없이 로컬 Zero-Shot으로 바로 통화 시작\n"
                    "• [취소] 돌아가기",
                )
                if choice is None:
                    return
                if choice is True:
                    self.auto_generate_current_student_voice_async(
                        target_cid=cid_chk,
                        target_lang=target_gen_lang,
                        start_call_after=True,
                    )
                    return

        # CRITICAL PRIVACY INVARIANT: every new call starts with Screen Share OFF
        self._set_screen_share_enabled(False, silent=True)

        self._calling_login_required = False
        self._calling_auth_kind = ""
        self._calling_error_text = ""
        self._calling_prime_started_mono = 0.0
        self._calling_delay_hint_shown = False
        _p_init = self._get_ai_provider()
        _s_init = AI_PROVIDER_SHORT_NAMES[_p_init]
        _b_init = str(self.cfg.get("gemini_backend", "browser"))
        self._calling_stage_text = (
            f"🌐 {_s_init} 전용 브라우저 준비 중..."
            if _b_init == "browser"
            else f"⚡ {_s_init} API 첫인사 준비 중..."
        )
        eid = getattr(self, "current_momotalk_entry_id", self.current_char_id)
        ent_rec = self.momotalk_entry_map.get(eid)
        if ent_rec is not None and ent_rec.get("is_costume_variant"):
            bcid_rec = str(ent_rec.get("base_cid") or self.current_char_id)
            if bcid_rec in self.momotalk_entry_map:
                eid = bcid_rec
        if not bool(self.temporary_call_var.get()):
            if eid and eid not in self._recent_called_entry_ids:
                self._recent_called_entry_ids.insert(0, eid)
            elif eid in self._recent_called_entry_ids:
                self._recent_called_entry_ids.remove(eid)
                self._recent_called_entry_ids.insert(0, eid)
            try:
                self.memory_mgr.record_recent_call(
                    base_cid=self.current_char_id,
                    entry_id=eid,
                    increment_calls=False,
                )
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                self.log(f"⚠️ [최근 통화 기록 경고] 저장소 접근 오류({safe_exc})를 무시하고 통화를 진행합니다.")
        self._ringback_state.start()
        self._set_call_ui_state("calling")
        if self._is_colab_s2pro_enabled():
            self._prewarm_colab_s2pro_current_char()

        self.toggle_companion_mode()

        if not self.companion_running:
            self._ringback_state.stop()
            self._set_call_ui_state("idle")

    def stop_momotalk_call(self) -> None:
        self._set_screen_share_enabled(False, silent=True)
        stop_sl = getattr(self, "study_library_stop_reading", None)
        if callable(stop_sl):
            try:
                stop_sl(save_bookmark=True)
            except Exception:
                pass
        self._ringback_state.stop()
        if self.companion_running:
            self.toggle_companion_mode()
        self.running = False
        self._calling_login_required = False
        self._calling_auth_kind = ""
        self._calling_error_text = ""
        self._calling_stage_text = ""
        self._calling_prime_started_mono = 0.0
        self._calling_delay_hint_shown = False
        self._set_call_ui_state("idle")

    def _sync_calling_quick_bar(self) -> None:
        if not hasattr(self, "_calling_quick_bar"):
            return
        try:
            self._calling_quick_bar.pack_forget()
        except Exception:
            pass
        is_m1_browser = str(self.cfg.get("gemini_backend", "browser")) == "browser"
        if (
            self._call_ui_state == "calling"
            and is_m1_browser
            and (not self._calling_login_required)
            and (not self._calling_error_text)
        ):
            short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
            if hasattr(self, "btn_calling_open_browser"):
                self.btn_calling_open_browser.configure(text=f"🌐 {short} 창 보기")
            try:
                self._calling_quick_bar.pack(pady=(2, 4))
            except Exception:
                pass
        self._sync_calling_scroll_layout()

    def _set_calling_stage(self, text: str, *, fg: str = "#CBD5E1", session_id: int | None = None) -> None:
        if session_id is not None and session_id != self._companion_session_id:
            return
        self._calling_stage_text = str(text or "")
        if hasattr(self, "lbl_calling_stage"):
            try:
                self.lbl_calling_stage.configure(text=self._calling_stage_text, fg=fg)
            except Exception:
                pass

    def _clear_calling_error(self) -> None:
        self._calling_error_text = ""
        if hasattr(self, "_calling_error_bar"):
            try:
                self._calling_error_bar.pack_forget()
            except Exception:
                pass
        if self._call_ui_state == "calling" and not self._calling_login_required:
            if hasattr(self, "lbl_calling_status"):
                try:
                    self.lbl_calling_status.configure(text="통화 연결 중...", fg="#FDA4AF")
                except Exception:
                    pass
            self._sync_calling_quick_bar()

    def _set_calling_error(
        self,
        title: str,
        detail: str,
        *,
        provider: str | None = None,
        backend: str = "browser",
        session_id: int | None = None,
    ) -> None:
        if session_id is not None and session_id != self._companion_session_id:
            return
        p = normalize_ai_provider(provider or self._get_ai_provider())
        short = AI_PROVIDER_SHORT_NAMES[p]
        safe_detail = _redact_secrets(str(detail or ""), extra_secrets=self._active_secret_values())
        self._calling_error_text = safe_detail or title
        self._calling_prime_started_mono = 0.0
        self._calling_delay_hint_shown = False
        self._set_calling_login_required(False)
        if hasattr(self, "_calling_quick_bar"):
            try:
                self._calling_quick_bar.pack_forget()
            except Exception:
                pass
        if hasattr(self, "lbl_calling_status"):
            try:
                self.lbl_calling_status.configure(text="⚠️ 연결 실패", fg="#FCA5A5")
            except Exception:
                pass
        if hasattr(self, "lbl_calling_stage"):
            try:
                self.lbl_calling_stage.configure(text="", fg="#CBD5E1")
            except Exception:
                pass
        if hasattr(self, "lbl_calling_error_title"):
            try:
                self.lbl_calling_error_title.configure(text=title)
            except Exception:
                pass
        if hasattr(self, "lbl_calling_error_detail"):
            try:
                self.lbl_calling_error_detail.configure(text=safe_detail)
            except Exception:
                pass
        if hasattr(self, "btn_calling_error_browser"):
            try:
                self.btn_calling_error_browser.pack_forget()
                if backend == "browser":
                    self.btn_calling_error_browser.configure(text=f"🌐 {short} 창 보기")
                    self.btn_calling_error_browser.pack(side="left", padx=(0, 6), before=self.btn_calling_error_retry)
            except Exception:
                pass
        if hasattr(self, "_calling_error_bar") and self._call_ui_state == "calling":
            try:
                self._calling_error_bar.pack(pady=(6, 4))
            except Exception:
                pass
        self._sync_calling_scroll_layout()
        if hasattr(self, "_momo_calling_scroll") and hasattr(self, "_calling_error_bar"):
            try:
                def _scroll_err_bar() -> None:
                    if getattr(self, "_closing", False):
                        return
                    try:
                        if self._momo_calling_scroll.winfo_exists() and self._calling_error_bar.winfo_exists():
                            self._momo_calling_scroll.scroll_to_widget(self._calling_error_bar, pad=12)
                    except Exception:
                        pass

                self._momo_calling_scroll.after_idle(_scroll_err_bar)
            except Exception:
                pass

    def _enter_auth_recovery_ui(
        self,
        session_id: int,
        provider: str,
        *,
        kind: str = "login",
        detail: str = "",
    ) -> None:
        if session_id != self._companion_session_id or not self.companion_running:
            return
        if normalize_ai_provider(provider) != self._get_ai_provider():
            return
        self._set_calling_login_required(True, kind=kind, detail=detail)

    def _enter_calling_error_ui(
        self,
        session_id: int,
        provider: str,
        *,
        backend: str,
        title: str,
        detail: str,
    ) -> None:
        if session_id != self._companion_session_id or not self.companion_running:
            return
        if self._call_ui_state == "calling":
            self._set_calling_error(title, detail, provider=provider, backend=backend, session_id=session_id)

    def _set_calling_login_required(
        self,
        required: bool,
        *,
        kind: str = "login",
        detail: str = "",
    ) -> None:
        self._calling_login_required = bool(required)
        self._calling_auth_kind = kind if self._calling_login_required else ""
        if not hasattr(self, "btn_hdr_login_confirm"):
            return
        short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
        is_challenge = self._calling_auth_kind == "challenge"
        if self._calling_login_required:
            self._calling_error_text = ""
            self._calling_prime_started_mono = 0.0
            self._calling_delay_hint_shown = False
            if hasattr(self, "_calling_error_bar"):
                try:
                    self._calling_error_bar.pack_forget()
                except Exception:
                    pass
            if hasattr(self, "_calling_quick_bar"):
                try:
                    self._calling_quick_bar.pack_forget()
                except Exception:
                    pass

            hdr_txt = "✅ 보안 확인 완료" if is_challenge else "✅ 로그인 확인"
            calling_status_txt = f"🛡️ {short} 보안 확인 대기 중..." if is_challenge else f"🔑 {short} 로그인 대기 중..."
            calling_msg = (
                f"🛡️ {short} 보안 확인(Cloudflare 사람 확인)이 필요합니다.\n열린 브라우저 창에서 확인을 마친 뒤 [✅ 확인 완료]를 눌러 주세요."
                if is_challenge
                else f"🔑 {short} 로그인이 필요합니다.\n열린 브라우저 창에서 로그인을 완료한 뒤 [✅ 확인 완료]를 눌러 주세요."
            )
            connected_msg = (
                f"🛡️ {short} 보안 확인 필요 — 브라우저 창에서 확인 후 [✅ 확인 완료]를 눌러 주세요."
                if is_challenge
                else f"🔑 {short} 로그인/세션 복구 필요 — 창에서 로그인 후 [✅ 확인 완료]를 눌러 주세요."
            )
            stage_hint = (
                f"{short} 브라우저의 사람 확인을 직접 완료해 주세요"
                if is_challenge
                else f"{short} 브라우저 창에서 계정에 로그인해 주세요"
            )
            if detail:
                safe_d = _redact_secrets(str(detail), extra_secrets=self._active_secret_values())
                if safe_d and len(safe_d) <= 120:
                    stage_hint = safe_d

            try:
                self.btn_hdr_login_confirm.configure(text=hdr_txt)
                self.btn_hdr_login_confirm.pack(side="right", padx=(6, 0), before=self.btn_hdr_settings)
            except Exception:
                pass
            if hasattr(self, "lbl_calling_login_msg"):
                self.lbl_calling_login_msg.configure(text=calling_msg)
            if hasattr(self, "btn_calling_login_browser"):
                self.btn_calling_login_browser.configure(text=f"🌐 {short} 창 열기")
            if hasattr(self, "btn_calling_login_confirm"):
                self.btn_calling_login_confirm.configure(text="✅ 확인 완료")
            if hasattr(self, "lbl_connected_auth_msg"):
                self.lbl_connected_auth_msg.configure(text=connected_msg)
            if hasattr(self, "btn_connected_auth_browser"):
                self.btn_connected_auth_browser.configure(text=f"🌐 {short} 창 열기")

            if self._call_ui_state == "calling":
                if hasattr(self, "_connected_auth_bar"):
                    try:
                        self._connected_auth_bar.pack_forget()
                    except Exception:
                        pass
                if hasattr(self, "_calling_login_bar"):
                    try:
                        self._calling_login_bar.pack(pady=(6, 4))
                    except Exception:
                        pass
                if hasattr(self, "lbl_calling_status"):
                    self.lbl_calling_status.configure(text=calling_status_txt, fg="#FDE68A")
                self._set_calling_stage(stage_hint, fg="#FDE68A")
                self._sync_calling_scroll_layout()
                if hasattr(self, "_momo_calling_scroll") and hasattr(self, "_calling_login_bar"):
                    try:
                        def _scroll_login_bar() -> None:
                            if getattr(self, "_closing", False):
                                return
                            try:
                                if self._momo_calling_scroll.winfo_exists() and self._calling_login_bar.winfo_exists():
                                    self._momo_calling_scroll.scroll_to_widget(self._calling_login_bar, pad=12)
                            except Exception:
                                pass

                        self._momo_calling_scroll.after_idle(_scroll_login_bar)
                    except Exception:
                        pass
            elif self._call_ui_state == "connected":
                if hasattr(self, "_calling_login_bar"):
                    try:
                        self._calling_login_bar.pack_forget()
                    except Exception:
                        pass
                if hasattr(self, "_connected_auth_bar"):
                    try:
                        self._connected_auth_bar.pack(fill="x")
                    except Exception:
                        pass
        else:
            try:
                self.btn_hdr_login_confirm.pack_forget()
            except Exception:
                pass
            if hasattr(self, "_calling_login_bar"):
                try:
                    self._calling_login_bar.pack_forget()
                except Exception:
                    pass
            if hasattr(self, "_connected_auth_bar"):
                try:
                    self._connected_auth_bar.pack_forget()
                except Exception:
                    pass
            if hasattr(self, "lbl_calling_status") and self._call_ui_state == "calling" and not self._calling_error_text:
                self.lbl_calling_status.configure(text="통화 연결 중...", fg="#FDA4AF")
                self._sync_calling_quick_bar()

    def _set_call_ui_state(self, state: str) -> None:
        if state not in ("idle", "calling", "connected"):
            state = "idle"
        with self._call_state_lock:
            self._call_ui_state = state
            now = time.monotonic()
            if state == "calling":
                self._call_started_mono = now
            elif state == "connected":
                self._call_connected_mono = now

        # Cancel timers if leaving active call state
        if state == "idle":
            if self._call_anim_after_id is not None:
                try:
                    self.root.after_cancel(self._call_anim_after_id)
                except Exception:
                    pass
                self._call_anim_after_id = None
            if self._call_timer_after_id is not None:
                try:
                    self.root.after_cancel(self._call_timer_after_id)
                except Exception:
                    pass
                self._call_timer_after_id = None
            self._calling_error_text = ""
            self._calling_stage_text = ""
            self._calling_prime_started_mono = 0.0
            self._calling_delay_hint_shown = False
            if hasattr(self, "_calling_error_bar"):
                try:
                    self._calling_error_bar.pack_forget()
                except Exception:
                    pass
            if hasattr(self, "_calling_quick_bar"):
                try:
                    self._calling_quick_bar.pack_forget()
                except Exception:
                    pass
            self._set_calling_login_required(False)

        if not hasattr(self, "_momo_center_stack"):
            return

        for frame in (self._momo_idle_frame, self._momo_calling_frame, self._momo_connected_bar, self._momo_subtitle_host):
            try:
                frame.pack_forget()
            except Exception:
                pass

        if state == "idle":
            self._momo_idle_frame.pack(fill="both", expand=True)
        elif state == "calling":
            if self._call_anim_after_id is not None:
                try:
                    self.root.after_cancel(self._call_anim_after_id)
                except Exception:
                    pass
                self._call_anim_after_id = None
            if self._call_timer_after_id is not None:
                try:
                    self.root.after_cancel(self._call_timer_after_id)
                except Exception:
                    pass
                self._call_timer_after_id = None
            self._momo_calling_frame.pack(fill="both", expand=True)
            self._call_anim_phase = 0.0
            self.lbl_calling_timer.configure(text="00:00")
            if self._calling_error_text:
                self.lbl_calling_status.configure(text="⚠️ 연결 실패", fg="#FCA5A5")
            elif self._calling_login_required:
                short = AI_PROVIDER_SHORT_NAMES[self._get_ai_provider()]
                self.lbl_calling_status.configure(
                    text=f"🛡️ {short} 보안 확인 대기 중..." if self._calling_auth_kind == "challenge" else f"🔑 {short} 로그인 대기 중...",
                    fg="#FDE68A",
                )
            else:
                self.lbl_calling_status.configure(text="통화 연결 중...", fg="#FDA4AF")
                if hasattr(self, "_calling_error_bar"):
                    try:
                        self._calling_error_bar.pack_forget()
                    except Exception:
                        pass
            if hasattr(self, "lbl_calling_stage"):
                self.lbl_calling_stage.configure(
                    text=self._calling_stage_text,
                    fg="#FDE68A" if self._calling_login_required else "#CBD5E1",
                )
            self._sync_calling_quick_bar()
            self._sync_calling_scroll_layout()
            if hasattr(self, "_momo_calling_scroll"):
                self._momo_calling_scroll.scroll_to_top()
            self._redraw_calling_canvas()
            self._animate_calling_canvas()
            self._tick_call_timer()
        else:
            if self._call_anim_after_id is not None:
                try:
                    self.root.after_cancel(self._call_anim_after_id)
                except Exception:
                    pass
                self._call_anim_after_id = None
            if self._call_timer_after_id is not None:
                try:
                    self.root.after_cancel(self._call_timer_after_id)
                except Exception:
                    pass
                self._call_timer_after_id = None
            self._calling_error_text = ""
            self._calling_prime_started_mono = 0.0
            self._calling_delay_hint_shown = False
            if hasattr(self, "_calling_error_bar"):
                try:
                    self._calling_error_bar.pack_forget()
                except Exception:
                    pass
            if hasattr(self, "_calling_quick_bar"):
                try:
                    self._calling_quick_bar.pack_forget()
                except Exception:
                    pass
            self._set_calling_login_required(False)
            self._momo_connected_bar.pack(fill="x")
            self._momo_subtitle_host.pack(fill="both", expand=True)
            self.lbl_live_call_timer.configure(text="00:00")
            self._update_tts_engine_pills()
            self._rerender_subtitles()
            self._tick_call_timer()
            if self._sv_available:
                self._refresh_screen_vision_targets(silent=True)
                self._refresh_screen_vision_bar_ui()
            if getattr(self, "_sl_available", False):
                notify_sl = getattr(self, "_notify_study_library_ui_changed", None)
                if callable(notify_sl):
                    notify_sl()

        self._refresh_momotalk_header_and_cards()

    def _on_call_connected_ui(self, expected_session_id: int | None = None) -> None:
        if expected_session_id is not None and expected_session_id != self._companion_session_id:
            return
        with self._call_state_lock:
            if self._call_ui_state != "calling":
                return
        if not (self.companion_running or self.running):
            return
        self._set_call_ui_state("connected")
        cname = self.current_char.get("name_kr", self.current_char_id)
        self.log(f"📞 [통화 연결 완료] '{cname}'과(와) 실시간 보이스 통화 및 대사 자막 표시를 시작합니다.")

    def _complete_call_connection_from_audio_thread(
        self,
        stream: Any,
        play_sr: int,
        expected_session_id: int | None = None,
        expected_audio_sid: int | None = None,
    ) -> None:
        if expected_session_id is not None and expected_session_id != self._companion_session_id:
            return
        if expected_audio_sid is not None and expected_audio_sid != self._audio_session_id:
            return
        should_chime = False
        with self._call_state_lock:
            if self._call_ui_state == "calling":
                self._call_ui_state = "connected"
                self._call_connected_mono = time.monotonic()
                should_chime = True
        self._ringback_state.stop()
        if should_chime:
            if stream is not None:
                try:
                    chime = MomoTalkCallAudioFX.build_connect_pickup_chime(play_sr, volume=0.25)
                    vol = _safe_cfg_float(self._live_vol, 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX)
                    if vol != 1.0:
                        chime = np.clip(chime * vol, -0.95, 0.95).astype(np.float32)
                    stream.write(chime)
                except Exception:
                    pass
            # Run UI transition cleanly (note _call_ui_state is now "connected", so apply UI switch directly)
            def _apply_connected() -> None:
                if expected_session_id is not None and expected_session_id != self._companion_session_id:
                    return
                if expected_audio_sid is not None and expected_audio_sid != self._audio_session_id:
                    return
                if not (self.companion_running or self.running):
                    self._set_call_ui_state("idle")
                    return
                self._set_call_ui_state("connected")
                cname = self.current_char.get("name_kr", self.current_char_id)
                self.log(f"📞 [통화 연결 완료] '{cname}'과(와) 실시간 보이스 통화 및 자막을 시작합니다.")

            self._schedule_ui(_apply_connected)

    def _redraw_calling_canvas(self) -> None:
        if not hasattr(self, "calling_canvas"):
            return
        cv = self.calling_canvas
        cx, cy = 120, 100
        items = self._calling_canvas_items
        rings = items.get("rings")
        if not rings:
            cv.delete("all")
            rings = [cv.create_oval(cx - 58, cy - 58, cx + 58, cy + 58, outline="#FB7390", width=3) for _ in range(3)]
            items["rings"] = rings
            items["border"] = cv.create_oval(cx - 60, cy - 60, cx + 60, cy + 60, outline="#FB7390", width=2)
            items["portrait_item"] = cv.create_image(cx, cy)
            items["portrait_eid"] = None

        # Update 3 animated expanding concentric pulse rings in-place (zero canvas item churn)
        for k, ring_id in enumerate(rings):
            prog = (self._call_anim_phase + k / 3.0) % 1.0
            r = 58 + prog * 54
            col = "#FB7390" if prog < 0.35 else ("#F472B6" if prog < 0.70 else "#475569")
            width = max(1, int(round(3.5 * (1.0 - prog))))
            cv.coords(ring_id, cx - r, cy - r, cx + r, cy + r)
            cv.itemconfigure(ring_id, outline=col, width=width)

        cur_eid = getattr(self, "current_momotalk_entry_id", "") or self.current_char_id
        portrait, is_final = self._resolve_momotalk_photo("portrait", cur_eid, 114, "#263040", "#FB7390", enqueue=True)
        if portrait is not None and (
            items.get("portrait_eid") != cur_eid
            or (is_final and not items.get("portrait_final", False))
            or portrait is not self._calling_portrait_ref
        ):
            self._calling_portrait_ref = portrait
            items["portrait_eid"] = cur_eid
            items["portrait_final"] = is_final
            cv.itemconfigure(items["portrait_item"], image=portrait)

    def _animate_calling_canvas(self) -> None:
        self._call_anim_after_id = None
        if self._call_ui_state != "calling" or getattr(self, "_closing", False):
            return
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return
        self._call_anim_phase = (self._call_anim_phase + 0.035) % 1.0
        self._redraw_calling_canvas()
        if self._call_ui_state == "calling" and not getattr(self, "_closing", False):
            try:
                self._call_anim_after_id = self.root.after(55, self._animate_calling_canvas)
            except Exception:
                self._call_anim_after_id = None

    def _tick_call_timer(self) -> None:
        self._call_timer_after_id = None
        state = self._call_ui_state
        if state not in ("calling", "connected") or getattr(self, "_closing", False):
            self._last_call_timer_txt = ""
            return
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return
        ref = self._call_started_mono if state == "calling" else self._call_connected_mono
        secs = max(0, int(time.monotonic() - ref))
        mm, ss = divmod(secs, 60)
        txt = f"{mm:02d}:{ss:02d}"
        cache_key = f"{state}:{txt}"
        try:
            if cache_key != self._last_call_timer_txt:
                self._last_call_timer_txt = cache_key
                if state == "calling" and hasattr(self, "lbl_calling_timer"):
                    self.lbl_calling_timer.configure(text=txt)
                elif state == "connected" and hasattr(self, "lbl_live_call_timer"):
                    self.lbl_live_call_timer.configure(text=txt)
            if (
                state == "calling"
                and self.companion_running
                and (not self._calling_login_required)
                and (not self._calling_error_text)
                and self._calling_prime_started_mono > 0.0
                and (not self._calling_delay_hint_shown)
                and (time.monotonic() - self._calling_prime_started_mono) >= 10.0
            ):
                self._calling_delay_hint_shown = True
                p_cur = self._get_ai_provider()
                short_cur = AI_PROVIDER_SHORT_NAMES[p_cur]
                if str(self.cfg.get("gemini_backend", "browser")) == "browser":
                    self._set_calling_stage(
                        f"⏳ {short_cur} 응답이 지연 중입니다 — [🌐 {short_cur} 창 보기]로 팝업·로그인을 확인해 보세요",
                        fg="#FDE68A",
                    )
                else:
                    self._set_calling_stage(
                        f"⏳ {short_cur} API 응답이 지연 중입니다 — 잠시만 기다려 주세요",
                        fg="#FDE68A",
                    )
            self._call_timer_after_id = self.root.after(250, self._tick_call_timer)
        except Exception:
            self._call_timer_after_id = None

    def reload_characters_from_disk(self) -> None:
        self.characters = load_all_character_configs()
        self.momotalk_entries, self.momotalk_entry_map = load_momotalk_profiles(self.characters)
        self.subtitle_translator.update_characters(self.characters)
        schools = sorted({c.get("school", "기타") for c in self.characters.values() if c.get("school")})
        vals = ["전체 학원", PATCH15_FILTER_LABEL] + schools
        self.cmb_school.config(values=vals)
        self._refresh_character_filter_list(keep_current=True)
        self._on_active_persona_potentially_changed("페르소나 새로고침")
        self.log(f"[새로고침 완료] config/characters 폴더에서 총 {len(self.characters)}명의 캐릭터 페르소나를 불러왔습니다.")

    def _ensure_search_indices(self) -> None:
        entries = getattr(self, "momotalk_entries", [])
        sig = (id(self.characters), len(self.characters), id(entries), len(entries))
        if sig == self._search_index_sig:
            return
        self._search_index_sig = sig

        char_cache: list[tuple[str, str, bool, str, str]] = []
        for cid, c in self.characters.items():
            if not is_momotalk_released_character(c):
                continue
            patch15 = is_patch15_character(c)
            school = str(c.get("school", ""))
            haystack = " ".join(
                (
                    cid,
                    str(c.get("name_kr", "")),
                    str(c.get("name_jp", "")),
                    str(c.get("ruby_jp", "")),
                    school,
                    str(c.get("club", "")),
                )
            ).lower()
            tag_patch = "⭐ " if patch15 else ""
            tag_npc = " [NPC]" if c.get("category") == "npc" else ""
            disp = f"{tag_patch}{c.get('name_kr', cid)} ({c.get('name_jp', '')}) — {school}{tag_npc}"
            char_cache.append((cid, school, patch15, haystack, disp))
        self._char_search_cache = char_cache

        momo_rows: list[tuple[dict[str, Any], str, str]] = []
        seen_base_cids: set[str] = set()
        for ent in entries:
            if ent.get("is_costume_variant"):
                continue
            eid = ent["entry_id"]
            bcid = ent["base_cid"]
            if bcid in seen_base_cids:
                continue
            seen_base_cids.add(bcid)
            ch = self.characters.get(bcid) or {}
            hay = " ".join(
                (
                    eid,
                    bcid,
                    str(ent.get("name_kr") or ""),
                    str(ent.get("full_name_kr") or ""),
                    str(ent.get("status_message_kr") or ""),
                    str(ch.get("name_jp") or ""),
                    str(ch.get("ruby_jp") or ""),
                )
            ).lower()
            momo_rows.append((ent, eid, hay))

        self._momotalk_search_default = sorted(
            momo_rows,
            key=lambda row: (
                int(row[0].get("default_order", 9999)),
                0 if not row[0].get("is_costume_variant") else 1,
                str(row[0].get("name_kr") or ""),
            ),
        )
        self._momotalk_search_name = sorted(
            momo_rows,
            key=lambda row: (str(row[0].get("name_kr") or ""), row[1]),
        )

    def _refresh_character_filter_list(self, keep_current: bool = True) -> None:
        self._ensure_search_indices()
        sch = self.school_filter_var.get()
        q = self.search_var.get().strip().lower()
        nav_tab = getattr(self, "_momotalk_nav_tab", "all")
        sort_mode = getattr(self, "_momotalk_sort_mode", "default")

        # 1. Maintain off-screen legacy character combo (one base persona per character)
        self.display_to_cid.clear()
        cid_to_disp: dict[str, str] = {}
        disp_list: list[str] = []
        matched_base_cids: list[str] = []
        is_patch_filter = sch == PATCH15_FILTER_LABEL
        is_all_school = sch == "전체 학원"
        for cid, school, patch15, haystack, disp in self._char_search_cache:
            if is_patch_filter:
                if not patch15:
                    continue
            elif not is_all_school and school != sch:
                continue
            if q and q not in haystack:
                continue
            self.display_to_cid[disp] = cid
            cid_to_disp[cid] = disp
            disp_list.append(disp)
            matched_base_cids.append(cid)
        self.cmb_char.config(values=disp_list)

        # 2. Filter & sort MomoTalk roster entries using precomputed sorted indices
        voice_only = bool(getattr(self, "_roster_voice_only", False))
        if nav_tab == "recent":
            recent_ids = list(getattr(self, "_recent_called_entry_ids", []) or [])
            recent_pos = {eid: idx for idx, eid in enumerate(recent_ids)}
            matched_recent = [
                (recent_pos[eid], eid)
                for _ent, eid, hay in self._momotalk_search_default
                if eid in recent_pos and (not q or q in hay) and (not voice_only or self._has_active_language_voice_link(eid))
            ]
            matched_recent.sort()
            filtered_eids = [eid for _, eid in matched_recent]
        else:
            source_rows = self._momotalk_search_name if sort_mode == "name" else self._momotalk_search_default
            filtered_eids = [
                eid
                for _ent, eid, hay in source_rows
                if (not q or q in hay) and (not voice_only or self._has_active_language_voice_link(eid))
            ]
            if sort_mode == "heart":
                filtered_eids.sort(key=lambda eid: 0 if self._has_active_language_voice_link(eid) else 1)

        self._momotalk_filtered_cids = filtered_eids
        self._last_scrollregion = (0, 0)
        filter_key = (q, nav_tab, sort_mode, voice_only, self._get_reply_language())
        if filter_key != getattr(self, "_last_roster_filter_key", None):
            self._last_roster_filter_key = filter_key
            if hasattr(self, "roster_canvas"):
                try:
                    self.roster_canvas.yview_moveto(0.0)
                    self._last_yview_top = 0.0
                except Exception:
                    pass
        if hasattr(self, "lbl_roster_count"):
            hdr_lbl = "최근 통화" if nav_tab == "recent" else "학생"
            v_suffix = " 💗" if voice_only else ""
            self.lbl_roster_count.configure(text=f"{hdr_lbl}{v_suffix} ({len(filtered_eids)})")

        if not matched_base_cids:
            self.char_display_var.set("검색 결과 없음")
        elif (not getattr(self, "_ui_boot_complete", False)) or (self.current_char_id not in self.characters):
            target_cid = self.current_char_id if self.current_char_id in cid_to_disp else matched_base_cids[0]
            self.char_display_var.set(cid_to_disp[target_cid])
            self._apply_selected_character(target_cid)
        elif self.current_char_id in cid_to_disp:
            self.char_display_var.set(cid_to_disp[self.current_char_id])
        else:
            # Keep active character & live call untouched while user is merely filtering/searching roster
            self.char_display_var.set(cid_to_disp[matched_base_cids[0]])
        self._render_roster_visible(force_all=True)

    def _on_char_combo_selected(self, _event=None) -> None:
        cid = self.display_to_cid.get(self.char_display_var.get())
        if cid:
            self.select_momotalk_character(cid)

    def _clear_subtitle_translator_context(self) -> None:
        tr = getattr(self, "subtitle_translator", None)
        clear_fn = getattr(tr, "clear_context", None) if tr is not None else None
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
        elif tr is not None:
            ctx = getattr(tr, "_recent_context", None)
            if ctx is not None and hasattr(ctx, "clear"):
                try:
                    ctx.clear()
                except Exception:
                    pass

    def _apply_selected_character(self, cid: str) -> None:
        prev_cid = self.current_char_id
        # Save previous character's voice ID if non-empty
        prev_voice = extract_model_id(self.ref_id_var.get())
        if prev_cid and prev_voice:
            self._set_saved_voice_id(prev_cid, prev_voice)

        self.current_char_id = cid
        cur_ent = self.momotalk_entry_map.get(getattr(self, "current_momotalk_entry_id", ""))
        if cur_ent is None or cur_ent.get("base_cid") != cid:
            self.current_momotalk_entry_id = cid
        self._sticky_ja_hits = 0
        self.cfg["selected_character_id"] = cid
        self.cfg["selected_momotalk_entry_id"] = self.current_momotalk_entry_id
        c = self.current_char
        persona = c.get("persona") or {}
        sm = persona.get("speech_mechanics_jp") or {}

        saved_voice = self._get_saved_voice_id(cid)
        self.ref_id_var.set(saved_voice)
        self.cfg["fish_reference_id"] = saved_voice
        if getattr(self, "_ui_boot_complete", False):
            self._persist_cfg_locked()

        is_ko_mode = self._get_reply_language() == "ko"
        if is_ko_mode:
            ko_prof = extract_ko_speech_profile(c)
            fp = str(ko_prof.get("first_person_kr") or "저").split("(", 1)[0].strip() or "저"
            s_addr = str(ko_prof.get("sensei_address_kr") or c.get("user_title") or "선생님").split("(", 1)[0].strip() or "선생님"
            ko_pol_map = {"jondaetmal": "존댓말", "banmal": "반말", "haoche": "하오체", "mixed": "혼용"}
            ko_pol_lbl = ko_pol_map.get(str(ko_prof.get("polarity") or ""), "고유어조")
            speech_meta = f"1인칭(KR): {fp}  |  호칭: {s_addr}  |  말투(KR): {ko_pol_lbl}"
        else:
            fp = sm.get("first_person") or "私"
            s_addr = sm.get("sensei_address") or c.get("user_title_jp") or "先生"
            speech_meta = f"1인칭: {fp}  |  선생님 호칭: {s_addr}"
        v_lang = self._voice_lang_code()
        cv_name = ((c.get("voice_variants") or {}).get(v_lang) or {}).get("voice_actor") or (
            ((c.get("voice_variants") or {}).get("JP") or {}).get("voice_actor") or "보이스 미실장/NPC"
        )
        voiced_packs = len(((c.get("local_voice_packs") or {}).get(v_lang.lower()) or []))
        pack_tag = (
            f"스팀 음성팩 {voiced_packs}개"
            if (voiced_packs and v_lang == "JP")
            else (
                f"스팀 KR 음성팩 {voiced_packs}개"
                if voiced_packs
                else ("스팀 보이스 보유" if c.get("molru_prefix") and c.get("category") != "npc" else "보이스 미실장 NPC")
            )
        )

        self.lbl_char_badge.config(
            text=f"🎓 [{c.get('school', '')} · {c.get('club', '')}] {c.get('name_kr', cid)} ({c.get('name_jp', '')})  |  CV({v_lang}): {cv_name} ({pack_tag})  |  {speech_meta}"
        )
        vap = persona.get("voice_acting_profile") or {}
        if vap:
            arch_kr = vap.get("archetype_kr", "표준형")
            b_t = vap.get("base_temperature", 0.72)
            s_t = vap.get("spike_temperature", 0.84)
            d_tag = vap.get("default_s2_tag", "")
            sp_tag = vap.get("spike_directing", "")
            wh_tag = vap.get("whisper_directing", "")
            open_tics = " / ".join((vap.get("opening_reactions_jp") or [])[:3])
            forb = vap.get("forbidden_s2_tags") or []
            guard_note = f" (OOC 차단: {', '.join(forb)})" if forb else ""
            if sp_tag or wh_tag:
                tone_summary = f"기본: {d_tag} · 급변: {sp_tag} · 속삭임: {wh_tag}"
            else:
                tone_summary = f"기본 톤: {d_tag}  |  첫 호흡 리액션: {open_tics}"
            self.lbl_acting_badge.config(
                text=f"🎭 연기 프로파일: [{arch_kr}] temp {b_t:.2f}→{s_t:.2f}{guard_note}  |  {tone_summary}"
            )
        else:
            self.lbl_acting_badge.config(text="")
        self._refresh_persona_summary_ui()
        self.btn_test_tts.config(text=f"🔊 [{c.get('name_kr', cid)}] 시그니처 대사 테스트")
        if getattr(self, "_ui_boot_complete", False) and self._is_colab_s2pro_enabled():
            self._prewarm_colab_s2pro_current_char(char_override=c)
        self.mic_stt.set_character_context(c)
        self._refresh_momotalk_header_and_cards()
        if prev_cid != cid:
            self._clear_subtitle_translator_context()
            self._on_active_persona_potentially_changed(f"캐릭터 변경: {c.get('name_kr', cid)}")

    def _on_persona_variant_changed(self, _event=None) -> None:
        self._refresh_persona_summary_ui()
        self.save_settings_ui(silent=True)
        self._refresh_momotalk_header_and_cards()
        self._on_active_persona_potentially_changed("페르소나 해석 모드 변경")

    def _get_ai_provider(self) -> str:
        raw = self._read_tk_var_safe("ai_provider_var", self.cfg.get("ai_provider", "gemini"))
        return normalize_ai_provider(raw or self.cfg.get("ai_provider", "gemini"))

    def _get_active_api_key(self, provider: str | None = None) -> str:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        key_name = {"gemini": "gemini_api_key", "claude": "claude_api_key", "chatgpt": "openai_api_key"}[p]
        return str(self.cfg.get(key_name, "") or "").strip()

    def _is_matching_provider_api_model(self, model_id: str, provider: str) -> bool:
        p = normalize_ai_provider(provider)
        low = str(model_id or "").strip().lower()
        if not low:
            return False
        if p == "gemini":
            return not low.startswith(("claude-", "gpt-"))
        if p == "claude":
            return not low.startswith(("gemini-", "gpt-"))
        return not low.startswith(("gemini-", "claude-"))

    def _sanitize_api_model_list(self, raw_models: Any, provider: str) -> list[str]:
        p = normalize_ai_provider(provider)
        if not isinstance(raw_models, (list, tuple)):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for item in raw_models:
            cid = extract_safe_api_model_id(item, provider=p)
            if cid and cid not in seen and self._is_matching_provider_api_model(cid, p):
                seen.add(cid)
                out.append(cid)
        return out

    def _get_active_api_model(self, provider: str | None = None) -> str:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        cfg_key = {"gemini": "gemini_api_model", "claude": "claude_api_model", "chatgpt": "openai_api_model"}[p]
        default_m = get_provider_default_api_model(p)
        clean = coerce_safe_api_model_id(self.cfg.get(cfg_key, default_m), provider=p, default=default_m)
        if not self._is_matching_provider_api_model(clean, p):
            clean = default_m
        if isinstance(self.cfg, dict) and cfg_key in self.cfg and self.cfg.get(cfg_key) != clean:
            self.cfg[cfg_key] = clean
        return clean

    def _get_active_browser_model(self, provider: str | None = None) -> str:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        if p == "gemini":
            b_m, _ = split_legacy_browser_model(
                str(self.cfg.get("gemini_browser_model", "hydrogen") or "hydrogen"),
                str(self.cfg.get("gemini_thinking_level", "low") or "low"),
            )
            return b_m
        cfg_key = "claude_browser_model" if p == "claude" else "chatgpt_browser_model"
        return str(self.cfg.get(cfg_key, "default") or "default").strip() or "default"

    def _get_active_extra_api_models(self, provider: str | None = None) -> list[str]:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        if p == "gemini":
            return self._sanitize_api_model_list(self._extra_api_models, "gemini")
        cfg_key = "claude_api_models" if p == "claude" else "openai_api_models"
        return self._sanitize_api_model_list(self.cfg.get(cfg_key, []), p)

    @staticmethod
    def _is_valid_synced_web_models(models: Any, provider: str | None = None) -> bool:
        if not isinstance(models, (list, tuple)) or not models:
            return False
        clean = [
            (str(it[0]).strip(), str(it[1]).strip())
            for it in models
            if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
        ]
        if not clean:
            return False
        if len(clean) == 1 and clean[0][0].lower() == "default":
            return False
        return True

    def _get_active_account_web_models(self, provider: str | None = None) -> list[tuple[str, str]]:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        if p == "gemini":
            parsed = list(self._account_web_models)
        else:
            cfg_key = "claude_web_models" if p == "claude" else "chatgpt_web_models"
            raw = self.cfg.get(cfg_key) or []
            parsed = [
                (str(it[0]).strip(), str(it[1]).strip())
                for it in raw
                if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[0]).strip() and str(it[1]).strip()
            ]
        return parsed if self._is_valid_synced_web_models(parsed, p) else []

    def _abort_active_browser_prompt(self) -> None:
        """Cooperatively abort any in-flight browser prompt/boot/sync so _io_lock releases quickly."""
        try:
            if hasattr(self.gemini_mgr, "abort_active_prompt"):
                self.gemini_mgr.abort_active_prompt()
            elif hasattr(self.gemini_mgr.browser, "abort_active_prompt"):
                self.gemini_mgr.browser.abort_active_prompt()
        except Exception:
            pass

    def _is_browser_provider_active(self, provider: str) -> bool:
        """Lock-free check whether the isolated browser is already running for `provider`."""
        p = normalize_ai_provider(provider)
        try:
            if hasattr(self.gemini_mgr, "is_provider_active"):
                return bool(self.gemini_mgr.is_provider_active(p))
        except Exception:
            pass
        try:
            br = self.gemini_mgr.browser
            return normalize_ai_provider(getattr(br, "provider", "")) == p and bool(br.is_running())
        except Exception:
            return False

    def _ensure_browser_ready_and_check_login(
        self,
        *,
        show_if_ready: bool = False,
        allow_interactive_login: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        fn = (
            self.gemini_mgr.ensure_ready_and_check_login
            if hasattr(self.gemini_mgr, "ensure_ready_and_check_login")
            else self.gemini_mgr.browser.ensure_ready_and_check_login
        )
        try:
            return fn(
                show_if_ready=show_if_ready,
                allow_interactive_login=allow_interactive_login,
                cancel_event=cancel_event,
            )
        except TypeError:
            return fn(
                show_if_ready=show_if_ready,
                allow_interactive_login=allow_interactive_login,
            )

    def _cancel_active_companion_turn(self, *, drain_queue: bool = True, abort_browser: bool = True) -> None:
        with self._turn_interrupt_lock:
            self._active_turn_interrupt.set()
            self.abort_current_playback()
            self._active_audio_playing_until = 0.0
            self._barge_in_ducking = False
            if drain_queue:
                self._drain_companion_turn_queue()
        if abort_browser:
            self._abort_active_browser_prompt()

    def _try_fast_set_provider_if_idle(self, new_p: str, browser_model: str) -> bool:
        """Apply set_provider synchronously ONLY when no browser process/CDP is running and _io_lock is uncontended."""
        br = getattr(self.gemini_mgr, "browser", None)
        if br is None or self.companion_running:
            return False
        io_lock = getattr(br, "_io_lock", None)
        if io_lock is None:
            return False
        acquired = False
        try:
            acquired = bool(io_lock.acquire(blocking=False))
            if not acquired:
                return False
            if br.is_running() or getattr(br, "_cdp", None) is not None:
                return False
            self.gemini_mgr.set_provider(new_p, browser_model=browser_model)
            return True
        except Exception:
            return False
        finally:
            if acquired:
                try:
                    io_lock.release()
                except Exception:
                    pass

    def _switch_browser_provider_nonblocking(
        self,
        new_p: str,
        browser_model: str,
        *,
        relaunch_call: bool = False,
    ) -> None:
        """Switch provider without ever blocking the Tk main thread on _io_lock."""
        p = normalize_ai_provider(new_p)
        short = AI_PROVIDER_SHORT_NAMES[p]
        backend = str(self.cfg.get("gemini_backend", "browser"))

        if (not relaunch_call) and self._try_fast_set_provider_if_idle(p, browser_model):
            return

        if self.companion_running:
            self._cancel_active_companion_turn(drain_queue=True, abort_browser=True)
            self.gemini_mgr.invalidate_session()
        else:
            self._abort_active_browser_prompt()

        with self._provider_switch_lock:
            self._provider_switch_seq += 1
            my_seq = self._provider_switch_seq

        if relaunch_call and self.companion_running:
            if backend == "api" and not self._get_active_api_key(p):
                api_lbl = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI(ChatGPT)"}[p]
                self.log(f"⚠️ [{short} API 키 필요] 설정 창에서 {api_lbl} API Key를 입력하거나 전용 브라우저 모드로 전환해 주세요.")
                threading.Thread(
                    target=self._run_bg_provider_switch,
                    args=(p, browser_model, my_seq),
                    daemon=True,
                    name="switch-ai-provider",
                ).start()
                self.open_settings_dialog(first_run=False, initial_tab=1)
                return

            if backend == "browser":
                self._companion_session_ready = False
                session_id = self._companion_session_id
                cancel_ev = self._companion_cancel_event
                if self._call_ui_state == "calling":
                    self._clear_calling_error()
                    self._set_calling_login_required(False)
                    self._set_calling_stage(f"🌐 {short} 전용 브라우저 전환 중...", session_id=session_id)
                    self._ringback_state.resume()

                def _relaunch_browser() -> None:
                    with self._provider_switch_lock:
                        if my_seq != self._provider_switch_seq:
                            return
                    if (
                        self._closing
                        or (not self.companion_running)
                        or session_id != self._companion_session_id
                        or cancel_ev.is_set()
                        or self._get_ai_provider() != p
                    ):
                        return
                    self.log(f"🌐 [{short} 브라우저 전환] 전용 브라우저에서 {short} 세션을 준비 중입니다...")
                    try:
                        self.gemini_mgr.set_provider(p, browser_model=browser_model)
                    except Exception as exc:
                        safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                        self.log(f"[{short} 브라우저 전환 오류] {safe_exc}")
                        if session_id == self._companion_session_id and self.companion_running:
                            self._ringback_state.stop()
                            if self._call_ui_state == "calling":
                                self._schedule_ui(
                                    lambda sid=session_id, pr=p, d=safe_exc: self._enter_calling_error_ui(
                                        sid,
                                        pr,
                                        backend="browser",
                                        title=f"⚠️ {AI_PROVIDER_SHORT_NAMES[pr]} 브라우저 전환 실패",
                                        detail=d,
                                    )
                                )
                            elif (not cancel_ev.is_set()) and self._get_ai_provider() == p:
                                self._companion_session_ready = True
                        return
                    if (
                        self._closing
                        or (not self.companion_running)
                        or session_id != self._companion_session_id
                        or cancel_ev.is_set()
                        or self._get_ai_provider() != p
                    ):
                        return
                    ok, reason = self._ensure_browser_ready_and_check_login(
                        show_if_ready=False,
                        cancel_event=cancel_ev,
                    )
                    if (
                        self._closing
                        or (not self.companion_running)
                        or session_id != self._companion_session_id
                        or cancel_ev.is_set()
                        or self._get_ai_provider() != p
                    ):
                        return
                    if not ok:
                        if reason in ("CANCELLED", "ABORTED"):
                            return
                        if reason in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                            auth_kind = "challenge" if reason == "CHALLENGE_REQUIRED" else "login"
                            self._ringback_state.pause()
                            self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 숨기기"))
                            self._schedule_ui(
                                lambda sid=session_id, pr=p, k=auth_kind: self._enter_auth_recovery_ui(sid, pr, kind=k)
                            )
                            if auth_kind == "challenge":
                                self.log(
                                    f"🛡️ [{short} 보안 확인 안내] 열린 브라우저 창에서 Cloudflare 사람 확인을 완료한 뒤 [✅ 확인 완료]를 눌러 주세요!"
                                )
                            else:
                                self.log(
                                    f"🔑 [{short} 로그인 안내] 열린 브라우저 창에서 {short} 로그인을 완료한 뒤 [✅ 확인 완료]를 눌러 주세요!"
                                )
                        else:
                            safe_reason = _redact_secrets(str(reason), extra_secrets=self._active_secret_values())
                            self.log(f"[{short} 브라우저 오류] {safe_reason}")
                            self._ringback_state.stop()
                            if self._call_ui_state == "calling":
                                self._schedule_ui(
                                    lambda sid=session_id, pr=p, d=safe_reason: self._enter_calling_error_ui(
                                        sid,
                                        pr,
                                        backend="browser",
                                        title=f"⚠️ {AI_PROVIDER_SHORT_NAMES[pr]} 브라우저 연결 실패",
                                        detail=d,
                                    )
                                )
                            else:
                                if (
                                    self.companion_running
                                    and session_id == self._companion_session_id
                                    and (not cancel_ev.is_set())
                                    and self._get_ai_provider() == p
                                ):
                                    self._companion_session_ready = True

                                def _append_relaunch_err(pr_short: str = short, err_txt: str = safe_reason) -> None:
                                    self._subtitle_seq += 1
                                    self._append_subtitle_entry_fast(
                                        SubtitleEntry(
                                            entry_id=self._subtitle_seq,
                                            char_id="__system__",
                                            char_name_kr=f"{pr_short} 연결 안내",
                                            char_name_jp="",
                                            jp_text=f"{pr_short} 브라우저 전환에 실패했습니다: {err_txt}",
                                            kr_text=f"{pr_short} 브라우저 전환에 실패했습니다: {err_txt}",
                                            is_turn_start=True,
                                        )
                                    )

                                self._schedule_ui(_append_relaunch_err)
                        return
                    self._schedule_ui(lambda s=short: self._browser_toggle_var.set(f"🌐 {s} 화면 보기"))
                    self._schedule_ui(lambda: self._set_calling_login_required(False))
                    if (
                        self.companion_running
                        and session_id == self._companion_session_id
                        and (not cancel_ev.is_set())
                        and self._get_ai_provider() == p
                    ):
                        self._companion_session_ready = True
                        self._calling_prime_started_mono = time.monotonic()
                        self._calling_delay_hint_shown = False
                        self._schedule_ui(
                            lambda sid=session_id, s=short: self._set_calling_stage(
                                f"🧠 {s} 첫인사 응답 기다리는 중...",
                                session_id=sid,
                            )
                        )
                        self._schedule_ui(lambda sid=session_id: self._reset_conversation_if_session(sid))

                threading.Thread(target=_relaunch_browser, daemon=True, name="switch-ai-browser").start()
                return

            # API backend while call is active
            threading.Thread(
                target=self._run_bg_provider_switch,
                args=(p, browser_model, my_seq),
                daemon=True,
                name="switch-ai-provider",
            ).start()
            self.reset_companion_conversation_async()
            return

        threading.Thread(
            target=self._run_bg_provider_switch,
            args=(p, browser_model, my_seq),
            daemon=True,
            name="switch-ai-provider",
        ).start()

    def _run_bg_provider_switch(self, provider: str, browser_model: str, expected_seq: int) -> None:
        with self._provider_switch_lock:
            if expected_seq != self._provider_switch_seq or self._closing:
                return
            try:
                self.gemini_mgr.set_provider(provider, browser_model=browser_model)
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                self.log(f"[AI 엔진 전환 오류] {safe_exc}")

    def _reset_conversation_if_session(self, expected_session_id: int) -> None:
        if expected_session_id != self._companion_session_id or not self.companion_running:
            return
        self.reset_companion_conversation_async()

    def _get_active_web_tier(self, provider: str | None = None) -> str:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        if p == "gemini":
            return str(self._web_account_tier or self.cfg.get("web_account_tier", "") or "").strip()
        cfg_key = "claude_web_account_tier" if p == "claude" else "chatgpt_web_account_tier"
        return str(self.cfg.get(cfg_key, "") or "").strip()

    def _update_ai_provider_toggle_style(self) -> None:
        if not hasattr(self, "btn_hdr_ai_gemini"):
            return
        cur = self._get_ai_provider()
        active_style = {
            "bg": "#FFFFFF",
            "fg": "#D94B6A",
            "activebackground": "#FFEAF0",
            "activeforeground": "#BE185D",
            "font": ("Malgun Gothic", 8, "bold"),
        }
        inactive_style = {
            "bg": "#E45C7A",
            "fg": "#FFF1F4",
            "activebackground": "#D94B6A",
            "activeforeground": "#FFFFFF",
            "font": ("Malgun Gothic", 8),
        }
        for p_code, btn in (
            ("gemini", self.btn_hdr_ai_gemini),
            ("claude", self.btn_hdr_ai_claude),
            ("chatgpt", self.btn_hdr_ai_chatgpt),
        ):
            btn.configure(**(active_style if cur == p_code else inactive_style))

    def set_ai_provider(self, provider: str, *, save: bool = True, restart_call: bool = True) -> None:
        new_p = normalize_ai_provider(provider)
        prev_p = self._get_ai_provider()
        self.ai_provider_var.set(new_p)
        self.cfg["ai_provider"] = new_p
        self._update_ai_provider_toggle_style()
        short = AI_PROVIDER_SHORT_NAMES[new_p]
        self._browser_toggle_var.set(f"🌐 {short} 화면 보기")

        if new_p != prev_p:
            # If subtitle engine belonged to the previous provider, reset smoothly to auto_inline
            cur_sub = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
            if cur_sub not in ("auto_inline", "fast_nmt"):
                self.cfg["subtitle_engine"] = "auto_inline"
            self.log(f"🤖 [AI 엔진 전환] {AI_PROVIDER_LABELS[new_p]} 모드로 전환했습니다.")
        self._refresh_companion_badges()
        self._sync_calling_quick_bar()
        self._on_ai_provider_changed_for_screen_vision(new_p)
        notify_sl = getattr(self, "_notify_study_library_ui_changed", None)
        if callable(notify_sl):
            notify_sl()
        if save:
            self._persist_cfg_locked()

        if new_p != prev_p:
            self._switch_browser_provider_nonblocking(
                new_p,
                self._get_active_browser_model(new_p),
                relaunch_call=bool(restart_call and self.companion_running),
            )

    def _update_reply_language_toggle_style(self) -> None:
        if not hasattr(self, "btn_hdr_lang_ja") or not hasattr(self, "btn_hdr_lang_ko"):
            return
        is_ko = self._get_reply_language() == "ko"
        active_style = {
            "bg": "#FFFFFF",
            "fg": "#D94B6A",
            "activebackground": "#FFEAF0",
            "activeforeground": "#BE185D",
            "font": ("Malgun Gothic", 9, "bold"),
        }
        inactive_style = {
            "bg": "#E45C7A",
            "fg": "#FFF1F4",
            "activebackground": "#D94B6A",
            "activeforeground": "#FFFFFF",
            "font": ("Malgun Gothic", 9),
        }
        self.btn_hdr_lang_ja.configure(**(inactive_style if is_ko else active_style))
        self.btn_hdr_lang_ko.configure(**(active_style if is_ko else inactive_style))

    def set_reply_language(self, lang_code: str) -> None:
        new_lang = "ko" if str(lang_code or "").strip().lower() == "ko" else "ja"
        prev_lang = self._get_reply_language()
        if new_lang == prev_lang and self.cfg.get("reply_language") == new_lang:
            self._update_reply_language_toggle_style()
            return
        # Save current character's voice ID under the previous language before switching
        prev_voice = extract_model_id(self.ref_id_var.get())
        if self.current_char_id and prev_voice:
            self._set_saved_voice_id(self.current_char_id, prev_voice, reply_lang=prev_lang)

        self.reply_language_var.set(new_lang)
        self.cfg["reply_language"] = new_lang
        coach_turned_off = False
        if new_lang == "ko" and bool(self.jp_beginner_coach_var.get()):
            self.jp_beginner_coach_var.set(False)
            self.cfg["jp_beginner_lover_mode"] = False
            self._update_jp_coach_toggle_style()
            coach_turned_off = True

        new_voice = self._get_saved_voice_id(self.current_char_id, reply_lang=new_lang)
        self.ref_id_var.set(new_voice)
        self.cfg["fish_reference_id"] = new_voice
        self._update_reply_language_toggle_style()
        self._apply_selected_character(self.current_char_id)
        self._refresh_character_filter_list(keep_current=True)
        self.save_settings_ui(silent=True)
        self._sync_mic_stt_config()

        if new_lang == "ko":
            extra = " (일본어 코칭은 자동 해제되었습니다)" if coach_turned_off else ""
            self.log(f"🇰🇷 [답변 언어: 한국어] 학생들이 캐릭터 고유 말투를 유지한 자연스러운 한국어로 대답합니다.{extra}")
        else:
            self.log("🇯🇵 [답변 언어: 일본어] 학생들이 원작 일본어 구어체로 대답합니다.")
        self._on_active_persona_potentially_changed(f"답변 언어 변경: {'한국어' if new_lang == 'ko' else '일본어'}")
        inv_sl = getattr(self, "_invalidate_study_library_toc_cache", None)
        if callable(inv_sl):
            inv_sl()
        notify_sl = getattr(self, "_notify_study_library_ui_changed", None)
        if callable(notify_sl):
            notify_sl()

    def _update_jp_coach_toggle_style(self) -> None:
        if not hasattr(self, "btn_hdr_jp_coach") or self.btn_hdr_jp_coach is None:
            return
        active = bool(self.jp_beginner_coach_var.get())
        if active:
            self.btn_hdr_jp_coach.configure(
                text="💖 일본어 코칭 ON",
                bg="#FFFFFF",
                fg="#D94B6A",
                activebackground="#FFEAF0",
                activeforeground="#BE185D",
                font=("Malgun Gothic", 9, "bold"),
            )
        else:
            self.btn_hdr_jp_coach.configure(
                text="🌱 일본어 코칭 OFF",
                bg="#E45C7A",
                fg="#FFF1F4",
                activebackground="#D94B6A",
                activeforeground="#FFFFFF",
                font=("Malgun Gothic", 9, "bold"),
            )

    def _sync_mic_stt_config(self) -> None:
        coach_on = bool(self.jp_beginner_coach_var.get()) and self._get_reply_language() == "ja"
        lang_cfg = str(self.cfg.get("stt_language", "auto") or "auto").strip()
        eff_lang = lang_cfg if lang_cfg in ("ja", "ko") else ("ja_beginner_bi" if coach_on else "ko_auto")
        self.cfg["mic_stt_language"] = eff_lang
        base_sil = _safe_cfg_float(self.cfg.get("mic_silence_end_sec", 0.68), 0.68, 0.35, 2.5)
        eff_sil = max(base_sil, 1.08) if coach_on else base_sil
        eff_beam = 3 if getattr(self, "_whisper_is_cuda", False) else 1
        rms_th = _safe_cfg_float(self.cfg.get("mic_vad_rms_threshold", 0.010), 0.010, 0.002, 0.15)
        try:
            self.mic_stt.configure(
                rms_threshold=rms_th,
                silence_end_sec=eff_sil,
                stt_language=eff_lang,
                beam_size=eff_beam,
            )
        except TypeError:
            self.mic_stt.configure(
                rms_threshold=rms_th,
                silence_end_sec=eff_sil,
                stt_language=eff_lang,
            )

    def toggle_jp_beginner_coach_mode(self) -> None:
        new_val = not bool(self.jp_beginner_coach_var.get())
        if new_val and self._get_reply_language() == "ko":
            prev_voice = extract_model_id(self.ref_id_var.get())
            if self.current_char_id and prev_voice:
                self._set_saved_voice_id(self.current_char_id, prev_voice, reply_lang="ko")
            self.reply_language_var.set("ja")
            self.cfg["reply_language"] = "ja"
            ja_voice = self._get_saved_voice_id(self.current_char_id, reply_lang="ja")
            self.ref_id_var.set(ja_voice)
            self.cfg["fish_reference_id"] = ja_voice
            self._update_reply_language_toggle_style()
            self._refresh_momotalk_header_and_cards()
            self._refresh_character_filter_list(keep_current=True)
            self.log("🇯🇵 [일본어 코칭 연동] 답변 언어를 자동으로 일본어로 전환했습니다.")
        self.jp_beginner_coach_var.set(new_val)
        self.cfg["jp_beginner_lover_mode"] = new_val
        self._update_jp_coach_toggle_style()
        self.save_settings_ui(silent=True)
        self._sync_mic_stt_config()
        if new_val:
            self.log("🌸 [일본어 코칭 ON] 캐릭터 페르소나는 유지한 채, 일본어가 서툰 상대에게 맞춰 쉬운 일상 일본어로 자연스럽게 배려하는 모드가 활성화되었습니다(선생님식 교정 없음).")
        else:
            self.log("🌱 [일본어 코칭 OFF] 기본 캐릭터 회화 모드로 복귀했습니다.")
        self._on_active_persona_potentially_changed("서툰 일본어 배려 모드 ON" if new_val else "서툰 일본어 배려 모드 OFF")

    def _refresh_persona_summary_ui(self) -> None:
        c = self.current_char
        persona = c.get("persona") or {}
        fanon = persona.get("fanon_dc_ba_gallery") or {}
        vcode = PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
        if vcode == "official" or not fanon:
            self.lbl_char_summary.config(
                text=f"📘 [공식 원작 정사] {persona.get('summary', '')}",
                fg="#334155",
            )
        else:
            f_sum = fanon.get("summary_kr", persona.get("summary", ""))
            if len(f_sum) > 195:
                f_sum = f_sum[:192] + "..."
            if vcode == "fanon_optimal_blend":
                blend_kr = fanon.get("optimal_blend_ratio_kr") or fanon.get("mainstream_tendency_kr", "캐릭터 맞춤 최적 배합")
                self.lbl_char_summary.config(
                    text=f"🌟 [프롬프트 2-D 최적배합 · {blend_kr}] {f_sum}",
                    fg="#0f766e",
                )
            else:
                tendency = fanon.get("mainstream_tendency_kr", "2차창작 인기 해석")
                color_map = {
                    "fanon_mainstream": "#4338ca",
                    "fanon_pure_love": "#be185d",
                    "fanon_spicy_meme": "#b45309",
                }
                self.lbl_char_summary.config(
                    text=f"🔥 [2차창작 · {tendency}] {f_sum}",
                    fg=color_map.get(vcode, "#4338ca"),
                )

    def _update_subtitle_mode_buttons_style(self) -> None:
        cur = self.subtitle_mode_var.get()
        for code, btn in self._subtitle_mode_btns.items():
            if code == cur:
                btn.config(bg="#FFEAF0", fg="#D94B6A", font=("Malgun Gothic", 9, "bold"))
            else:
                btn.config(bg="#F1F5F9", fg="#64748B", font=("Malgun Gothic", 9))

    def _on_subtitle_mode_changed(self) -> None:
        self._update_subtitle_mode_buttons_style()
        self._rerender_subtitles()
        if self._subtitle_entries:
            self._mirror_subtitle_to_mini_overlay(self._subtitle_entries[-1])
        if self._call_ui_state == "idle":
            self._refresh_momotalk_header_and_cards()
        self.save_settings_ui(silent=True)

    def clear_subtitles(self) -> None:
        self._subtitle_entries.clear()
        self._rerender_subtitles()

    def toggle_setup_panels_collapse(self) -> None:
        self._setup_panels_collapsed = not self._setup_panels_collapsed
        if self._setup_panels_collapsed:
            for pnl in (self.f1, self.f2):
                if pnl is not None:
                    pnl.pack_forget()
            if self.btn_toggle_setup is not None:
                self.btn_toggle_setup.config(text="🔽 초기설정 펼치기")
        else:
            if self.f1 is not None and self.f0 is not None:
                self.f1.pack(fill="x", padx=16, pady=2, after=self.f0)
            if self.f2 is not None and self.f1 is not None:
                self.f2.pack(fill="x", padx=16, pady=2, after=self.f1)
            if self.btn_toggle_setup is not None:
                self.btn_toggle_setup.config(text="🔼 초기설정 접기")

    def _active_web_models(self, provider: str | None = None) -> list[tuple[str, str]]:
        p = normalize_ai_provider(provider or self._get_ai_provider())
        acct_web = self._get_active_account_web_models(p)
        if acct_web:
            seen = {c for c, _ in acct_web}
            extra = [(c, l) for c, l in (self._extra_web_models if p == "gemini" else []) if c not in seen]
            return list(acct_web) + extra
        base = get_provider_browser_models(p)
        base_codes = {c for c, _ in base}
        extra = [(c, l) for c, l in (self._extra_web_models if p == "gemini" else []) if c not in base_codes]
        return base + extra

    def _subtitle_choices(self) -> list[tuple[str, str]]:
        p = self._get_ai_provider()
        cur_sub = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        extra_api = self._get_active_extra_api_models(p)
        api_prefix = {"gemini": "api:", "claude": "claude_api:", "chatgpt": "openai_api:"}[p]
        web_prefix = {"gemini": "web:", "claude": "claude_web:", "chatgpt": "chatgpt_web:"}[p]
        if cur_sub.startswith(api_prefix):
            suffix = extract_safe_api_model_id(cur_sub[len(api_prefix) :], provider=p)
            if suffix and self._is_matching_provider_api_model(suffix, p) and suffix not in extra_api:
                extra_api.append(suffix)
        extra_web = list(self._extra_web_models) if p == "gemini" else []
        if cur_sub.startswith(web_prefix):
            suffix = cur_sub[len(web_prefix) :].strip()
            active_web_codes = {c for c, _ in self._active_web_models(p)}
            if suffix and suffix not in active_web_codes and all(c != suffix for c, _ in extra_web):
                extra_web.append((suffix, f"🌐 웹 {AI_PROVIDER_SHORT_NAMES[p]}: {suffix}"))
        acct_web = self._get_active_account_web_models(p)
        return get_subtitle_engine_choices(
            extra_api_models=extra_api,
            extra_web_models=extra_web,
            web_models=acct_web or None,
            provider=p,
        )

    def _sync_subtitle_thinking_widget(self) -> None:
        if not hasattr(self, "cmb_subtitle_thinking") or self.cmb_subtitle_thinking is None:
            return
        cur_eng = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        self.cmb_subtitle_thinking.configure(state="disabled" if cur_eng == "fast_nmt" else "readonly")

    def _on_subtitle_engine_changed(self, _event: Any = None) -> None:
        choices = self._subtitle_choices()
        lbl_to_code = {lbl: code for code, lbl in choices}
        code = lbl_to_code.get(self.subtitle_engine_var.get().strip(), "auto_inline")
        self.cfg["subtitle_engine"] = code
        self._persist_cfg_locked()
        self._sync_subtitle_thinking_widget()
        self.log(f"[자막 모델 변경] {resolve_subtitle_engine_label(code, choices)}")

    def _on_subtitle_thinking_changed(self, _event: Any = None) -> None:
        lbl_to_code = {lbl: code for code, lbl in GEMINI_THINKING_LEVELS}
        level = lbl_to_code.get(self.subtitle_thinking_var.get().strip(), "low")
        self.cfg["subtitle_thinking_level"] = level
        self._persist_cfg_locked()
        self.log(f"[자막 추론 품질 변경] {GEMINI_THINKING_LEVEL_LABELS.get(level, level)}")

    def _on_companion_model_changed(self, _event: Any = None) -> None:
        p = self._get_ai_provider()
        short = AI_PROVIDER_SHORT_NAMES[p]
        backend = str(self.cfg.get("gemini_backend", "browser"))
        sel = self.companion_model_var.get().strip()
        lvl = str(self.cfg.get("gemini_thinking_level", "low") or "low")
        if lvl not in GEMINI_THINKING_LEVEL_LABELS:
            lvl = "low"
        if backend == "api":
            fallback_m = self._get_active_api_model(p)
            active_web = self._active_web_models(p)
            web_tokens = {c for c, _ in active_web} | {l for _, l in active_web}
            raw_sel = "" if sel in web_tokens else sel
            code = coerce_safe_api_model_id(raw_sel, provider=p, default=fallback_m)
            if not self._is_matching_provider_api_model(code, p):
                code = fallback_m
            cfg_key = {"gemini": "gemini_api_model", "claude": "claude_api_model", "chatgpt": "openai_api_model"}[p]
            self.cfg[cfg_key] = code
            self.log(f"[대화 모델 변경] {short} API -> {code} (추론: {GEMINI_THINKING_LEVEL_LABELS.get(lvl, lvl)})")
        else:
            all_web = self._active_web_models(p)
            lbl_to_code = {lbl: code for code, lbl in all_web}
            def_b = get_provider_default_browser_model(p)
            code = lbl_to_code.get(sel, def_b)
            cfg_key = {"gemini": "gemini_browser_model", "claude": "claude_browser_model", "chatgpt": "chatgpt_browser_model"}[p]
            self.cfg[cfg_key] = code
            if p == "gemini" and code in ("carbon_4", "carbon"):
                self.log("💡 [참고] 4 카본은 Google AI Ultra 계정 전용입니다. 미구독 계정에서는 업그레이드 안내가 자동 취소됩니다.")
            self.gemini_mgr.browser.set_chat_model_async(code, lvl)
            b_lbl = dict(all_web).get(code, code)
            self.log(f"[대화 모델 변경] 웹 {short} -> {b_lbl} (추론: {GEMINI_THINKING_LEVEL_LABELS.get(lvl, lvl)})")
        self._persist_cfg_locked()
        self._refresh_companion_badges()

    def _on_companion_thinking_changed(self, _event: Any = None) -> None:
        p = self._get_ai_provider()
        short = AI_PROVIDER_SHORT_NAMES[p]
        lbl_to_code = {lbl: code for code, lbl in GEMINI_THINKING_LEVELS}
        lvl = lbl_to_code.get(self.companion_thinking_var.get().strip(), "low")
        self.cfg["gemini_thinking_level"] = lvl
        backend = str(self.cfg.get("gemini_backend", "browser"))
        if backend == "api":
            api_code = self._get_active_api_model(p)
            self.log(f"[대화 추론 품질 변경] {short} API({api_code}) -> {GEMINI_THINKING_LEVEL_LABELS.get(lvl, lvl)}")
        else:
            b_code = self._get_active_browser_model(p)
            if p == "gemini":
                self.cfg["gemini_browser_model"] = b_code
            self.gemini_mgr.browser.set_chat_model_async(b_code, lvl)
            self.log(f"[대화 추론 품질 변경] 웹 {short}({b_code}) -> {GEMINI_THINKING_LEVEL_LABELS.get(lvl, lvl)}")
        self._persist_cfg_locked()
        self._refresh_companion_badges()

    def _translate_subtitle_with_llm(
        self,
        jp_text: str,
        style_guide: str,
        context_lines: list[str],
        engine: str,
        thinking_level: str = "low",
    ) -> str:
        """Route subtitle refinement requests to active/selected AI API (Gemini/Claude/OpenAI) or hidden browser tab."""
        if getattr(self, "_closing", False):
            return ""
        eff = (engine or "auto_inline").strip()
        eff_level = thinking_level if thinking_level in GEMINI_THINKING_LEVEL_LABELS else "low"
        if eff == "auto_llm":
            eff = "auto_inline"
        elif eff == "browser_hydrogen_low":
            eff, eff_level = "web:hydrogen", "low"
        elif eff == "browser_hydrogen_high":
            eff, eff_level = "web:hydrogen", "high"
        elif eff in ("browser_flash_lite", "web:flash_lite"):
            eff = "web:auto"
        elif eff in ("web:pro_31", "web:argon_4"):
            eff = "web:neon_4"

        if eff == "fast_nmt":
            return ""

        provider = self._get_ai_provider()
        backend = str(self.cfg.get("gemini_backend", "browser"))

        def _web_timeout(model_code: str, level: str) -> float:
            if level == "xhigh":
                return 60.0
            if level == "high":
                return 48.0
            if level == "medium":
                return 34.0
            return 20.0 if model_code in ("auto", "flash_lite", "haiku", "mini") else 26.0

        def _call_provider_api(target_p: str, target_model: str) -> str:
            k = self._get_active_api_key(target_p)
            if not k:
                return ""
            default_m = self._get_active_api_model(target_p)
            m = coerce_safe_api_model_id(target_model, provider=target_p, default=default_m)
            if not self._is_matching_provider_api_model(m, target_p):
                m = default_m
            return self.gemini_mgr.get_api_backend(target_p).translate_short_line(
                api_key=k,
                model=m,
                jp_text=jp_text,
                style_guide=style_guide,
                context_lines=context_lines,
                thinking_level=eff_level,
            )

        def _is_single_stream_web_busy(target_browser_p: str | None = None) -> bool:
            active_bp = normalize_ai_provider(target_browser_p or self.gemini_mgr.browser.provider)
            return bool(self.companion_running and backend == "browser" and active_bp in ("claude", "chatgpt"))

        for prefix, target_p in (("web:", "gemini"), ("claude_web:", "claude"), ("chatgpt_web:", "chatgpt")):
            if eff.startswith(prefix):
                b_model = eff[len(prefix) :].strip() or get_provider_default_browser_model(target_p)
                if self.gemini_mgr.browser.provider != target_p:
                    # Avoid hijacking an active different-provider browser; fall back to current browser or API
                    if backend == "api":
                        out_fb = _call_provider_api(provider, self._get_active_api_model(provider))
                        if out_fb:
                            return out_fb
                    b_model = self._get_active_browser_model(self.gemini_mgr.browser.provider)
                if _is_single_stream_web_busy(self.gemini_mgr.browser.provider):
                    out_fb = _call_provider_api(provider, self._get_active_api_model(provider))
                    return out_fb or ""
                return self.gemini_mgr.browser.translate_via_browser_tab(
                    jp_text=jp_text,
                    style_guide=style_guide,
                    context_lines=context_lines,
                    model_code=b_model,
                    thinking_level=eff_level,
                    timeout_sec=_web_timeout(b_model, eff_level),
                )

        for prefix, target_p in (("api:", "gemini"), ("claude_api:", "claude"), ("openai_api:", "chatgpt")):
            if eff.startswith(prefix):
                default_sub_m = self._get_active_api_model(target_p)
                sub_api_model = coerce_safe_api_model_id(
                    eff[len(prefix) :].strip(),
                    provider=target_p,
                    default=default_sub_m,
                )
                if not self._is_matching_provider_api_model(sub_api_model, target_p):
                    sub_api_model = default_sub_m
                out = _call_provider_api(target_p, sub_api_model)
                if out:
                    return out
                if _is_single_stream_web_busy(self.gemini_mgr.browser.provider):
                    return ""
                if not self._get_active_api_key(target_p) and not self._sub_api_no_key_warned:
                    self._sub_api_no_key_warned = True
                    api_lbl = {"gemini": "Gemini", "claude": "Claude", "chatgpt": "OpenAI"}[target_p]
                    cur_short = AI_PROVIDER_SHORT_NAMES[self.gemini_mgr.browser.provider]
                    self.log(f"⚠️ [자막 API 전환] {api_lbl} API 키가 없어 '{sub_api_model}' 대신 로그인된 웹 {cur_short}로 자동 폴백합니다.")
                fb_model = self._get_active_browser_model(self.gemini_mgr.browser.provider)
                return self.gemini_mgr.browser.translate_via_browser_tab(
                    jp_text=jp_text,
                    style_guide=style_guide,
                    context_lines=context_lines,
                    model_code=fb_model,
                    thinking_level=eff_level,
                    timeout_sec=_web_timeout(fb_model, eff_level),
                )

        if eff == "auto_inline":
            b_active = self._get_active_browser_model(provider)
            if backend == "api":
                out = _call_provider_api(provider, self._get_active_api_model(provider))
                if out:
                    return out
            # Claude & ChatGPT web enforce a strict single concurrent stream per account:
            # avoid spawning a 2nd translator tab while main conversation is active.
            if provider in ("claude", "chatgpt") and backend == "browser" and self.companion_running:
                out = _call_provider_api(provider, self._get_active_api_model(provider))
                return out or ""
            if self.gemini_mgr.browser.is_running() and not self.gemini_mgr.browser.login_mode_active:
                out = self.gemini_mgr.browser.translate_via_browser_tab(
                    jp_text=jp_text,
                    style_guide=style_guide,
                    context_lines=context_lines,
                    model_code=b_active,
                    thinking_level=eff_level,
                    timeout_sec=_web_timeout(b_active, eff_level),
                )
                if out:
                    return out
            out = _call_provider_api(provider, self._get_active_api_model(provider))
            if out:
                return out
            if provider in ("claude", "chatgpt") and backend == "browser":
                return ""
            return self.gemini_mgr.browser.translate_via_browser_tab(
                jp_text=jp_text,
                style_guide=style_guide,
                context_lines=context_lines,
                model_code=b_active,
                thinking_level=eff_level,
                timeout_sec=_web_timeout(b_active, eff_level),
            )
        return ""

    def _prepare_subtitle_bundle(
        self,
        clean_jp: str,
        char_data: dict[str, Any] | None,
        is_turn_start: bool,
        pre_kr_future: Future[str] | None = None,
    ) -> dict[str, Any]:
        """Build thread-safe progressive subtitle state synced to Fish Audio playback start."""
        c = char_data or self.current_char
        sub_engine = str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        if sub_engine == "auto_llm":
            sub_engine = "auto_inline"
        sub_thinking = str(self.cfg.get("subtitle_thinking_level", "low") or "low")
        p_var = PERSONA_LABEL_TO_CODE.get(
            self._live_persona_variant_lbl,
            str(self.cfg.get("persona_prompt_variant") or "official"),
        )
        jp_coach = bool(self.cfg.get("jp_beginner_lover_mode", False)) and (self._get_reply_language() == "ja")
        refine_box: dict[str, Any] = {"text": "", "done": False, "entry": None}
        will_refine = False
        kr_future = pre_kr_future

        def _make_refine_cb(box: dict[str, Any]) -> Any:
            def _on_refined(refined_ko: str) -> None:
                with self._subtitle_lock:
                    box["done"] = True
                    box["text"] = refined_ko
                    entry = box["entry"]
                if entry is not None:
                    def _apply() -> None:
                        if entry in self._subtitle_entries:
                            if refined_ko:
                                entry.kr_text = refined_ko
                            entry.refining = False
                            self._rerender_subtitles()
                            if self._subtitle_entries and self._subtitle_entries[-1] is entry:
                                self._mirror_subtitle_to_mini_overlay(entry)

                    self._schedule_ui(_apply)

            return _on_refined

        if kr_future is None and clean_jp:
            kr_future, will_refine = self.subtitle_translator.submit_progressive(
                clean_jp,
                char_data=c,
                engine=sub_engine,
                thinking_level=sub_thinking,
                on_refined=_make_refine_cb(refine_box),
                persona_variant=p_var,
                jp_beginner_coach=jp_coach,
            )

        active_eid = str(c.get("id") or self.current_char_id)
        active_name = str(c.get("name_kr") or self.current_char_id)
        if active_eid == self.current_char_id:
            ent = self.momotalk_entry_map.get(getattr(self, "current_momotalk_entry_id", ""))
            if ent is not None and ent.get("base_cid") == active_eid:
                active_eid = str(ent["entry_id"])
                active_name = str(ent.get("name_kr") or active_name)

        return {
            "type": "subtitle_start",
            "char_id": active_eid,
            "char_name_kr": active_name,
            "char_name_jp": str(c.get("name_jp") or ""),
            "char_data": c,
            "jp_text": clean_jp,
            "kr_future": kr_future,
            "pre_inline": pre_kr_future is not None,
            "subtitle_engine": sub_engine,
            "subtitle_thinking_level": sub_thinking,
            "persona_variant": p_var,
            "jp_beginner_coach": jp_coach,
            "will_refine": will_refine,
            "refine_box": refine_box,
            "refine_cb_factory": _make_refine_cb,
            "is_turn_start": bool(is_turn_start),
        }

    def _insert_subtitle_entry(
        self,
        entry: SubtitleEntry,
        prev_cid: str | None,
        has_previous: bool,
        mode: str,
    ) -> None:
        show_header = entry.is_turn_start or (entry.char_id != prev_cid)
        if has_previous and show_header:
            self.subtitle_box.insert(tk.END, "\n")

        if entry.char_id == "__sensei__":
            if show_header:
                self.subtitle_box.insert(tk.END, "▸ 선생님\n", "sensei_speaker")
            s_txt = (entry.kr_text or entry.jp_text or "").strip()
            if s_txt:
                self.subtitle_box.insert(tk.END, f" {s_txt} \n", "sensei_line")
            return

        if entry.char_id == "__system__":
            if show_header:
                hdr = (entry.char_name_kr or "시스템 안내").strip()
                self.subtitle_box.insert(tk.END, f"⚠️ {hdr}\n", "system_speaker")
            sys_txt = (entry.kr_text or entry.jp_text or "").strip()
            if sys_txt:
                self.subtitle_box.insert(tk.END, f" {sys_txt} \n", "system_line")
            return

        if show_header:
            speaker = entry.char_name_kr or entry.char_name_jp or entry.char_id or "캐릭터"
            avatar = self._get_momotalk_photo("portrait", entry.char_id, 24, "#FFFFFF", "#FB7390")
            if avatar is not None:
                self._subtitle_img_refs.append(avatar)
                self.subtitle_box.image_create(tk.END, image=avatar)
                self.subtitle_box.insert(tk.END, f" ▸ {speaker}\n", "speaker")
            else:
                self.subtitle_box.insert(tk.END, f"▸ {speaker}\n", "speaker")

        jp = (entry.jp_text or "").strip()
        kr = (entry.kr_text or "").strip()
        if mode == "jp_only":
            if jp:
                self.subtitle_box.insert(tk.END, f"{jp}\n", "jp_only_line")
        elif mode == "kr_only":
            if kr:
                self.subtitle_box.insert(tk.END, kr, "kr_only_line")
                if entry.refining:
                    self.subtitle_box.insert(tk.END, " ⟳", "refining_tag")
                self.subtitle_box.insert(tk.END, "\n", "kr_only_line")
            elif entry.pending:
                self.subtitle_box.insert(tk.END, "(자막 번역 중...)\n", "pending_line")
            elif jp:
                self.subtitle_box.insert(tk.END, f"{jp}\n", "kr_only_line")
        else:  # jp_kr
            if jp and kr and jp == kr:
                self.subtitle_box.insert(tk.END, f"{jp}\n", "jp_dual_line")
            else:
                if jp:
                    self.subtitle_box.insert(tk.END, f"{jp}\n", "jp_dual_line")
                if kr:
                    self.subtitle_box.insert(tk.END, kr, "kr_dual_line")
                    if entry.refining:
                        self.subtitle_box.insert(tk.END, " ⟳", "refining_tag")
                    self.subtitle_box.insert(tk.END, "\n", "kr_dual_line")
                elif entry.pending and contains_japanese(jp):
                    self.subtitle_box.insert(tk.END, "(자막 번역 중...)\n", "pending_line")

    def _append_subtitle_entry_fast(self, entry: SubtitleEntry) -> None:
        """Append a newly added subtitle entry in O(1) without wiping existing Text content."""
        prev_cid = self._subtitle_entries[-1].char_id if self._subtitle_entries else None
        had_prev = bool(self._subtitle_entries)
        self._subtitle_entries.append(entry)
        self._mirror_subtitle_to_mini_overlay(entry)
        if len(self._subtitle_entries) > 250:
            self._subtitle_entries = self._subtitle_entries[-250:]
            self._rerender_subtitles()
            return
        if not hasattr(self, "subtitle_box") or self.subtitle_box is None:
            return
        mode = self.subtitle_mode_var.get()
        if mode not in SUBTITLE_MODES:
            mode = "jp_kr"
        was_placeholder = bool(self._subtitle_has_placeholder)
        try:
            prev_first, prev_last = self.subtitle_box.yview()
            at_bottom = was_placeholder or (prev_last >= 0.96) or (not self._subtitle_user_scrolled_up)
        except Exception:
            prev_first, at_bottom = 0.0, True
        self.subtitle_box.configure(state="normal")
        if self._subtitle_has_placeholder:
            self.subtitle_box.delete("1.0", tk.END)
            self._subtitle_img_refs = []
            self._subtitle_has_placeholder = False
        self._insert_subtitle_entry(entry, prev_cid=prev_cid, has_previous=had_prev, mode=mode)
        if at_bottom:
            self.subtitle_box.see(tk.END)
        else:
            try:
                self.subtitle_box.yview_moveto(prev_first)
            except Exception:
                pass
        self.subtitle_box.configure(state="disabled")

    def _rerender_subtitles(self) -> None:
        if not hasattr(self, "subtitle_box") or self.subtitle_box is None:
            return
        mode = self.subtitle_mode_var.get()
        if mode not in SUBTITLE_MODES:
            mode = "jp_kr"

        was_placeholder = bool(self._subtitle_has_placeholder)
        try:
            prev_first, prev_last = self.subtitle_box.yview()
            at_bottom = was_placeholder or (prev_last >= 0.96) or (not self._subtitle_user_scrolled_up)
        except Exception:
            prev_first, at_bottom = 0.0, True

        self.subtitle_box.configure(state="normal")
        self.subtitle_box.delete("1.0", tk.END)
        self._subtitle_img_refs = []

        if not self._subtitle_entries:
            self.subtitle_box.insert(
                tk.END,
                "대화를 시작하면 캐릭터의 실시간 대사 자막이 이곳에 표시됩니다.\n",
                "placeholder",
            )
            self._subtitle_has_placeholder = True
            self._subtitle_user_scrolled_up = False
            btn_j = getattr(self, "btn_sub_jump_bottom", None)
            if btn_j is not None:
                try:
                    btn_j.pack_forget()
                except Exception:
                    pass
            self.subtitle_box.configure(state="disabled")
            return

        self._subtitle_has_placeholder = False
        prev_cid: str | None = None
        for idx, entry in enumerate(self._subtitle_entries):
            self._insert_subtitle_entry(entry, prev_cid=prev_cid, has_previous=(idx > 0), mode=mode)
            prev_cid = entry.char_id

        if at_bottom:
            self.subtitle_box.see(tk.END)
        else:
            try:
                self.subtitle_box.yview_moveto(prev_first)
            except Exception:
                pass
        self.subtitle_box.configure(state="disabled")

    def _schedule_subtitle_from_playback(self, item: dict[str, Any]) -> None:
        jp_text = str(item.get("jp_text") or "").strip()
        if not jp_text:
            return
        kr_future = item.get("kr_future")
        pre_inline = bool(item.get("pre_inline", False))
        sub_engine = str(item.get("subtitle_engine") or self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline")
        if sub_engine == "auto_llm":
            sub_engine = "auto_inline"
        sub_thinking = str(item.get("subtitle_thinking_level") or self.cfg.get("subtitle_thinking_level", "low") or "low")
        p_var = str(item.get("persona_variant") or self.cfg.get("persona_prompt_variant", "official") or "official")
        jp_coach = bool(item.get("jp_beginner_coach", False))
        char_data = item.get("char_data")
        will_refine = bool(item.get("will_refine", False))
        refine_box = item.get("refine_box")
        refine_cb_factory = item.get("refine_cb_factory")

        def _append_on_ui() -> None:
            self._subtitle_seq += 1
            kr_text = ""
            pending = False
            if kr_future is not None:
                if kr_future.done():
                    try:
                        kr_text = str(kr_future.result() or "").strip()
                    except Exception:
                        kr_text = ""
                    if pre_inline and kr_text:
                        self.subtitle_translator.record_dialogue_pair(
                            jp_text,
                            kr_text,
                            char_data=char_data,
                            quality=f"llm:auto_inline:{sub_thinking}",
                            persona_variant=p_var,
                            jp_beginner_coach=jp_coach,
                        )
                else:
                    pending = True

            refining_now = bool(will_refine)
            if isinstance(refine_box, dict):
                with self._subtitle_lock:
                    if refine_box.get("done"):
                        refined_val = str(refine_box.get("text") or "").strip()
                        if refined_val:
                            kr_text = refined_val
                        refining_now = False

            entry = SubtitleEntry(
                entry_id=self._subtitle_seq,
                char_id=str(item.get("char_id") or ""),
                char_name_kr=str(item.get("char_name_kr") or ""),
                char_name_jp=str(item.get("char_name_jp") or ""),
                jp_text=jp_text,
                kr_text=kr_text,
                is_turn_start=bool(item.get("is_turn_start", True)),
                pending=pending,
                refining=refining_now,
            )
            if isinstance(refine_box, dict):
                with self._subtitle_lock:
                    refine_box["entry"] = entry
                    if refine_box.get("done"):
                        refined_val = str(refine_box.get("text") or "").strip()
                        if refined_val:
                            entry.kr_text = refined_val
                        entry.refining = False

            self._append_subtitle_entry_fast(entry)

            def _hook_future(fut_obj: Any, is_inline: bool) -> None:
                def _on_translated(fut: Any) -> None:
                    try:
                        resolved = str(fut.result() or "").strip()
                    except Exception:
                        resolved = ""

                    if is_inline and (not resolved) and contains_japanese(jp_text):
                        fb_box = {"text": "", "done": False, "entry": entry}
                        fb_cb = refine_cb_factory(fb_box) if callable(refine_cb_factory) else None
                        fb_fut, fb_ref = self.subtitle_translator.submit_progressive(
                            jp_text,
                            char_data=char_data,
                            engine=sub_engine,
                            thinking_level=sub_thinking,
                            on_refined=fb_cb,
                            persona_variant=p_var,
                            jp_beginner_coach=jp_coach,
                        )
                        def _mark_ref() -> None:
                            with self._subtitle_lock:
                                if fb_box.get("done"):
                                    return
                                if entry in self._subtitle_entries:
                                    entry.refining = bool(fb_ref)
                        self._schedule_ui(_mark_ref)
                        _hook_future(fb_fut, False)
                        return

                    if is_inline and resolved:
                        self.subtitle_translator.record_dialogue_pair(
                            jp_text,
                            resolved,
                            char_data=char_data,
                            quality=f"llm:auto_inline:{sub_thinking}",
                            persona_variant=p_var,
                            jp_beginner_coach=jp_coach,
                        )

                    def _update_entry() -> None:
                        if entry in self._subtitle_entries:
                            if resolved:
                                entry.kr_text = resolved
                            entry.pending = False
                            self._rerender_subtitles()
                            if self._subtitle_entries and self._subtitle_entries[-1] is entry:
                                self._mirror_subtitle_to_mini_overlay(entry)

                    self._schedule_ui(_update_entry)

                fut_obj.add_done_callback(_on_translated)

            if pending and kr_future is not None:
                _hook_future(kr_future, pre_inline)
            elif pre_inline and (not kr_text) and contains_japanese(jp_text):
                fb_box = {"text": "", "done": False, "entry": entry}
                fb_cb = refine_cb_factory(fb_box) if callable(refine_cb_factory) else None
                fb_fut, fb_ref = self.subtitle_translator.submit_progressive(
                    jp_text,
                    char_data=char_data,
                    engine=sub_engine,
                    thinking_level=sub_thinking,
                    on_refined=fb_cb,
                    persona_variant=p_var,
                    jp_beginner_coach=jp_coach,
                )
                entry.pending = not fb_fut.done()
                entry.refining = bool(fb_ref)
                if fb_fut.done():
                    try:
                        entry.kr_text = str(fb_fut.result() or "").strip()
                    except Exception:
                        pass
                else:
                    _hook_future(fb_fut, False)
                self._rerender_subtitles()

        self._schedule_ui(_append_on_ui)
