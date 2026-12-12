"""
TTS Synthesis, Voice Search, Persona Inspector & Audio Playback Mixin (`BridgeTtsMixin`)
----------------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Houses persona inspector,
voice search/auto-gen, Fish Audio REST & MCP cached synthesis, optional Colab S2-Pro
adaptive streaming (via `_br_attr`), WSOLA tempo, and clause playback pipelines.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import queue
import shutil
import subprocess
import threading
import time
import tkinter as tk
from concurrent.futures import Future
from math import gcd
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

import httpx
import msgpack
import numpy as np
import pyperclip
import requests
import sounddevice as sd

from src.controller.bridge_directing import (
    FISH_MCP_FALLBACK_HTTP_STATUSES,
    FISH_MODEL_URL,
    FISH_PCM_SR,
    FISH_TTS_URL,
    MAX_FISH_SEARCH_RESPONSE_BYTES,
    MAX_HTTP_ERROR_BYTES,
    MAX_TTS_STREAM_BYTES,
    MAX_ZEROSHOT_WAV_BYTES,
    ROOT_DIR,
    StreamingPolyphaseResampler,
    _CJK_KANJI_RE,
    _CUSTOM_MD_STRIP_RE,
    _HANGUL_RE,
    _JP_PAREN_SPLIT_RE,
    _KANA_RE,
    _OUTPUT_VOLUME_MAX,
    _OUTPUT_VOLUME_MIN,
    _NoColabError,
    _apply_micro_fade_1d,
    _br_attr,
    _mono_to_stereo,
    _read_bounded_httpx_error,
    _resample_pcm_1d,
    _reveal_file_in_explorer,
    _safe_cfg_float,
    _safe_cfg_int,
    _safe_cfg_model_header,
    apply_credit_saver_to_tts_text,
    build_alt_voice_prompt_block,
    direct_character_emotion_and_prosody,
    extract_model_id,
    resolve_sentence_voice_persona,
    resolve_voice_persona_prompt,
    save_bridge_config,
)
from src.controller.fish_mcp_backend import (
    FishMcpAuthError,
    FishMcpError,
    FishMcpQuotaError,
)
from src.controller.gemini_connector import (
    GEMINI_THINKING_LEVELS,
    JAPANESE_VOICE_OUTPUT_LOCK,
    KOREAN_VOICE_OUTPUT_LOCK,
    extract_safe_api_model_id,
    strip_voice_persona_tags,
)
from src.controller.jp_conversation_coach import build_jp_beginner_lover_coach_prompt
from src.controller.ko_speech_profiles import extract_ko_speech_profile
from src.controller.persona_enhancer import (
    build_character_dna_block,
    build_fanon_enhancement_block,
    build_korean_native_voice_prompt,
    has_character_dna_header,
)
from src.controller.persona_trait_weights import get_character_trait_profile
from src.controller.proactive_lead_engine import (
    build_proactive_lead_prompt,
    ensure_trigger_wavs_cached,
    match_device_label_by_name,
)
from src.controller.settings_dialog import (
    BOOST_LABEL_TO_VAL,
    PERSONA_LABEL_TO_CODE,
    PERSONA_VARIANT_LABELS,
    PROACTIVE_TIMEOUT_VALS,
    PROACTIVE_VOL_VALS,
    SPEED_LABEL_TO_CODE,
    STT_LABEL_TO_CODE,
)
from src.controller.signature_voice_clips import (
    DEFAULT_INTER_SEGMENT_GAP_SEC,
    DEFAULT_TTS_ACTIVE_RMS,
    ClauseSegment,
    has_signature_specs,
    measure_active_speech_rms,
    normalize_signature_lang,
    split_clause_with_signature_clips,
)
from src.controller.subtitle_translator import SubtitleEntry
from src.controller.tts_cache import TtsDiskCache, decode_audio_bytes_to_pcm
from src.extractor.build_fish_reference import (
    build_alt_voice_char_data,
    build_character_fish_reference,
)
from src.utils.app_paths import get_user_models_dir
from src.utils.common import (
    redact_secrets_safe as _redact_secrets,
    soft_limit_pcm_f32,
    validate_fish_api_url as _validate_fish_api_url,
)
from src.utils.settings_recovery import is_virtual_loopback_mic_label
from src.utils.ui_scroll import (
    attach_scrollable_mousewheel,
    bind_responsive_wrap,
    fit_window_to_screen,
    make_pinned_footer,
)


class BridgeTtsMixin:
    """Persona inspector, Fish/MCP/Colab S2-Pro TTS synthesis, WSOLA tempo, and playback queues."""

    def abort_current_playback(self) -> None:
        with self._playback_lock:
            self.playback_gen_id += 1
            self.stop_playback_flag.set()
        for q in (self.tts_queue, self.ordered_clause_queue, self.pcm_play_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def open_reference_folder(self) -> None:
        c = self.current_char
        v_lang = self._voice_lang_code()
        comb_wav, _ = self._char_ref_paths(c["id"], lang=v_lang)
        allowed_roots = (get_user_models_dir(), ROOT_DIR / "models")
        if comb_wav.exists():
            _reveal_file_in_explorer(comb_wav, allowed_roots)
            return

        def _extract_worker() -> None:
            self.log(f"[스팀 추출] '{c.get('name_kr', c['id'])}' ({v_lang})의 스팀 원음(.molru)에서 깨끗한 스튜디오 WAV를 추출 중입니다...")
            try:
                res = build_character_fish_reference(c, lang=v_lang, game_dir=self._get_resolved_ba_game_dir())
                self.log(f"[추출 완료] {res['clip_count']}개 클립 ({res['total_duration_sec']}초) -> {res['combined_wav']}")
                _reveal_file_in_explorer(Path(res["combined_wav"]), allowed_roots)
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                self.log(f"[스팀 추출 안내] {safe_exc}")
                self._schedule_ui(lambda m=safe_exc: messagebox.showwarning("스팀 음성 팩 안내", m))

        threading.Thread(target=_extract_worker, daemon=True).start()

    def _build_copyable_voice_prompt(
        self,
        c: dict[str, Any],
        vcode: str,
        *,
        is_ko: bool,
        lead_applied: bool,
        coach_applied: bool,
    ) -> tuple[str, str]:
        """Build full clipboard voice prompt including costume line, alt-voice rule, and output lock (T-14)."""
        rlang = "ko" if is_ko else "ja"
        prompt, vlabel = resolve_voice_persona_prompt(c, vcode, reply_lang=rlang)
        if not prompt:
            return "", vlabel
        base_cid = str(c.get("id") or self.current_char_id or "")
        costume_line = self._build_costume_prompt_line(
            base_cid,
            getattr(self, "current_momotalk_entry_id", ""),
            is_ko=is_ko,
        )
        if costume_line:
            prompt = f"{prompt}{costume_line}"
        alt_voice_rule = build_alt_voice_prompt_block(c, reply_lang=rlang)
        if alt_voice_rule:
            prompt = f"{prompt}\n\n{alt_voice_rule}"
        if lead_applied:
            prompt = _br_attr("build_proactive_lead_prompt", build_proactive_lead_prompt)(c, prompt, reply_lang=rlang)
        if coach_applied:
            prompt = build_jp_beginner_lover_coach_prompt(c, prompt)
        if is_ko:
            if KOREAN_VOICE_OUTPUT_LOCK not in prompt:
                prompt = f"{prompt}\n\n{KOREAN_VOICE_OUTPUT_LOCK}"
        elif JAPANESE_VOICE_OUTPUT_LOCK not in prompt:
            prompt = f"{prompt}\n\n{JAPANESE_VOICE_OUTPUT_LOCK}"
        return prompt, vlabel

    def copy_jp_prompt(self) -> None:
        c = self.current_char
        vcode = PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
        is_ko = self._get_reply_language() == "ko"
        lead_applied = bool(self.proactive_prompt_var.get())
        coach_applied = bool(self.jp_beginner_coach_var.get()) and (not is_ko)
        prompt, vlabel = self._build_copyable_voice_prompt(
            c,
            vcode,
            is_ko=is_ko,
            lead_applied=lead_applied,
            coach_applied=coach_applied,
        )
        if not prompt:
            messagebox.showwarning("프롬프트 없음", "선택한 캐릭터의 통화용 프롬프트가 비어 있습니다.")
            return
        if not self._copy_to_clipboard(prompt):
            messagebox.showwarning("복사 실패", "클립보드가 다른 프로그램에서 사용 중입니다. 잠시 후 다시 시도해 주세요.")
            return
        self.save_settings_ui(silent=True)
        lead_tag = " + [선제 질문·대화 리드 규칙]" if lead_applied else ""
        coach_tag = " + [🌸 서툰 일본어 눈높이 배려]" if coach_applied else (" + [🇰🇷 한국어 답변]" if is_ko else "")
        self.log(f"[프롬프트 복사] '{c.get('name_kr')}' ({c.get('name_jp')}) — {vlabel}{lead_tag}{coach_tag} 복사 완료!")
        lang_desc = "한국어 100%" if is_ko else "일본어 100%"
        messagebox.showinfo(
            f"통화용 {'한국어' if is_ko else '일본어'} 프롬프트 복사 완료",
            f"[{c.get('name_kr')} ({c.get('name_jp')})]\n적용 버전: {vlabel}{lead_tag}{coach_tag}\n\n{lang_desc} 실시간 AI 음성통화 전용 프롬프트가 클립보드에 복사되었습니다!\n(공식 원작 해석 프롬프트1과 2차창작 프롬프트2는 완전히 분리되어 보존됩니다.)",
        )

    def copy_rp_chat_prompt(self) -> None:
        c = self.current_char
        persona = c.get("persona") or {}
        is_ko = self._get_reply_language() == "ko"
        rlang = "ko" if is_ko else "ja"
        cfg_vcode = str(self.cfg.get("persona_prompt_variant", "official") or "official")
        vcode = PERSONA_LABEL_TO_CODE.get(
            self.persona_variant_var.get(),
            cfg_vcode if cfg_vcode in PERSONA_VARIANT_LABELS else "official",
        )
        vlabel = PERSONA_VARIANT_LABELS.get(vcode, PERSONA_VARIANT_LABELS["official"])
        base_cid = str(c.get("id") or self.current_char_id or "")

        if is_ko:
            name_kr = str(c.get("name_kr") or base_cid).strip()
            rp_header = (
                f"당신은 블루 아카이브의 '{name_kr}'입니다. "
                "문장 길이 제한 없이 캐릭터의 내면 심리·모모톡·대면 대화를 100% 재현하는 한국어 심층 RP·채팅 페르소나를 수행하세요."
            )
            prompt = build_korean_native_voice_prompt(
                c,
                variant_code=vcode,
                include_voice_rules=False,
                include_dna=True,
                include_enhancement=(vcode != "official"),
                include_samples=True,
                header_override=rp_header,
            ).strip()
            if not prompt:
                prompt, _ = resolve_voice_persona_prompt(c, vcode, reply_lang="ko")
        else:
            prompt = str(persona.get("japanese_rp_chat_prompt") or persona.get("gemini_live_voice_prompt") or "").strip()
            if prompt:
                if not has_character_dna_header(prompt):
                    dna_block = build_character_dna_block(c, variant_code=vcode, reply_lang="ja").strip()
                    if dna_block:
                        prompt = f"{prompt}\n\n{dna_block}"
                if vcode != "official":
                    enh = build_fanon_enhancement_block(c, vcode, reply_lang="ja").strip()
                    if enh:
                        prompt = f"{prompt}\n\n{enh}"

        if not prompt:
            messagebox.showwarning("프롬프트 없음", "선택한 캐릭터의 RP 프롬프트가 비어 있습니다.")
            return

        costume_line = self._build_costume_prompt_line(
            base_cid,
            getattr(self, "current_momotalk_entry_id", ""),
            is_ko=is_ko,
        )
        if costume_line:
            prompt = f"{prompt}{costume_line}"
        alt_voice_rule = build_alt_voice_prompt_block(c, reply_lang=rlang)
        if alt_voice_rule:
            prompt = f"{prompt}\n\n{alt_voice_rule}"

        if not self._copy_to_clipboard(prompt):
            messagebox.showwarning("복사 실패", "클립보드가 다른 프로그램에서 사용 중입니다. 잠시 후 다시 시도해 주세요.")
            return
        lang_tag = "🇰🇷 한국어" if is_ko else "🇯🇵 일본어"
        self.log(f"[RP 프롬프트 복사] '{c.get('name_kr')}' ({c.get('name_jp')}) — {vlabel} ({lang_tag}) 심층 채팅/RP 페르소나 복사 완료!")
        messagebox.showinfo(
            f"심층 RP·채팅 {'한국어' if is_ko else '일본어'} 프롬프트 복사 완료",
            f"[{c.get('name_kr')} ({c.get('name_jp')})]\n적용 버전: {vlabel} ({lang_tag})\n\n문장 길이 제한 없이 캐릭터의 내면 심리·모모톡·대면 대화를 100% 재현하는 {'한국어' if is_ko else '일본어'} 심층 RP 프롬프트가 복사되었습니다!",
        )

    def open_persona_inspector(self) -> None:
        c = self.current_char
        persona = c.get("persona") or {}
        sm = persona.get("speech_mechanics_jp") or {}
        quotes = persona.get("verbatim_reference_quotes_jp") or []
        fanon = persona.get("fanon_dc_ba_gallery") or {}

        win = tk.Toplevel(self.root)
        win.title(f"공식 원작 vs 2차창작 정밀 분석 — {c.get('name_kr')} ({c.get('name_jp')})")
        win.configure(bg="#ffffff")
        fit_window_to_screen(win, 920, 720, min_w=600, min_h=440, center_on=self.root)

        # Pinned bottom footer packed FIRST so Close / Copy All stay visible on compact screens
        ftr = make_pinned_footer(win, bg="#f8fafc", border_color="#e2e8f0", padx=12, pady=(8, 10))
        tk.Label(
            ftr,
            text="Ctrl+F 본문 검색 · Esc 창 닫기",
            bg="#f8fafc",
            fg="#64748b",
            font=("Malgun Gothic", 8),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        qbar = tk.Frame(win, bg="#f8fafc", padx=12, pady=8, highlightbackground="#e2e8f0", highlightthickness=1)
        qbar.pack(fill="x", padx=12, pady=(10, 0))

        def _quick_copy(vcode: str) -> None:
            is_ko = self._get_reply_language() == "ko"
            lead_applied = bool(self.proactive_prompt_var.get())
            coach_applied = bool(self.jp_beginner_coach_var.get()) and (not is_ko)
            p_txt, p_lbl = self._build_copyable_voice_prompt(
                c,
                vcode,
                is_ko=is_ko,
                lead_applied=lead_applied,
                coach_applied=coach_applied,
            )
            if p_txt:
                if not self._copy_to_clipboard(p_txt):
                    messagebox.showwarning("복사 실패", "클립보드가 다른 프로그램에서 사용 중입니다. 잠시 후 다시 시도해 주세요.", parent=win)
                    return
                self.persona_variant_var.set(PERSONA_VARIANT_LABELS[vcode])
                self._on_persona_variant_changed()
                lead_tag = " + [선제 질문·대화 리드]" if lead_applied else ""
                coach_tag = " + [🌸 서툰 일본어 눈높이 배려]" if coach_applied else (" + [🇰🇷 한국어 답변]" if is_ko else "")
                self.log(f"[상세창 복사] '{c.get('name_kr')}' — {p_lbl}{lead_tag}{coach_tag} 복사 및 적용 완료!")
                messagebox.showinfo("복사 완료", f"[{c.get('name_kr')}]\n{p_lbl}{lead_tag}{coach_tag}\n클립보드에 복사되었습니다!", parent=win)

        # 2-row compact button layout so all 5 copy buttons stay unclipped even at 600px width
        q_row1 = tk.Frame(qbar, bg="#f8fafc")
        q_row1.pack(fill="x")
        tk.Label(q_row1, text="원클릭 복사:", bg="#f8fafc", fg="#1e293b", font=("Malgun Gothic", 9, "bold")).pack(
            side="left", padx=(0, 6)
        )
        tk.Button(
            q_row1,
            text="📘 프롬프트1 (공식 정사)",
            command=lambda: _quick_copy("official"),
            bg="#dbeafe",
            fg="#1e40af",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=2)
        tk.Button(
            q_row1,
            text="🌟 2-D (최적배합 통합 · 추천)",
            command=lambda: _quick_copy("fanon_optimal_blend"),
            bg="#ccfbf1",
            fg="#115e59",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=2)

        q_row2 = tk.Frame(qbar, bg="#f8fafc")
        q_row2.pack(fill="x", pady=(5, 0))
        tk.Button(
            q_row2,
            text="🎭 2-A (주류·순애드리프트)",
            command=lambda: _quick_copy("fanon_mainstream"),
            bg="#e0e7ff",
            fg="#3730a3",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(0, 3))
        tk.Button(
            q_row2,
            text="💖 2-B (고습도 순애)",
            command=lambda: _quick_copy("fanon_pure_love"),
            bg="#fce7f3",
            fg="#9d174d",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=3)
        tk.Button(
            q_row2,
            text="🔥 2-C (매운맛 음해·개그)",
            command=lambda: _quick_copy("fanon_spicy_meme"),
            bg="#fef3c7",
            fg="#92400e",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=3)

        # Inline find bar for quick navigation inside long character reports
        find_bar = tk.Frame(win, bg="#ffffff", padx=12, pady=6)
        find_bar.pack(fill="x")
        find_var = tk.StringVar(value="")
        find_status_var = tk.StringVar(value="")
        tk.Label(find_bar, text="🔍 본문 찾기:", bg="#ffffff", fg="#475569", font=("Malgun Gothic", 8, "bold")).pack(
            side="left", padx=(0, 6)
        )
        ent_find = tk.Entry(
            find_bar,
            textvariable=find_var,
            bg="#f8fafc",
            fg="#0f172a",
            relief="flat",
            highlightbackground="#cbd5e1",
            highlightthickness=1,
            font=("Malgun Gothic", 9),
            width=26,
        )
        ent_find.pack(side="left", padx=(0, 6))
        match_ranges: list[tuple[str, str]] = []
        match_idx = [-1]

        txt_host = tk.Frame(win, bg="#ffffff")
        txt_host.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        txt = scrolledtext.ScrolledText(txt_host, font=("Malgun Gothic", 10), wrap="word", padx=14, pady=12)
        txt.pack(fill="both", expand=True)
        txt.tag_configure("find_hit", background="#fef08a", foreground="#0f172a")
        txt.tag_configure("find_cur", background="#fb7390", foreground="#ffffff")
        attach_scrollable_mousewheel(txt, container=txt_host, yview_widget=txt, units=3, enable_keyboard=False)

        def _refresh_find(*_args: object) -> None:
            if not txt.winfo_exists():
                return
            txt.tag_remove("find_hit", "1.0", tk.END)
            txt.tag_remove("find_cur", "1.0", tk.END)
            match_ranges.clear()
            match_idx[0] = -1
            q = find_var.get().strip()
            if not q:
                find_status_var.set("")
                return
            pos = "1.0"
            while True:
                hit = txt.search(q, pos, stopindex=tk.END, nocase=True)
                if not hit:
                    break
                end_pos = f"{hit}+{len(q)}c"
                txt.tag_add("find_hit", hit, end_pos)
                match_ranges.append((hit, end_pos))
                pos = end_pos
            if match_ranges:
                _jump_find(0)
            else:
                find_status_var.set("일치 없음")

        def _jump_find(delta: int) -> None:
            if not match_ranges or not txt.winfo_exists():
                return
            if match_idx[0] < 0:
                match_idx[0] = 0
            else:
                match_idx[0] = (match_idx[0] + delta) % len(match_ranges)
            txt.tag_remove("find_cur", "1.0", tk.END)
            st, en = match_ranges[match_idx[0]]
            txt.tag_add("find_cur", st, en)
            txt.see(st)
            find_status_var.set(f"{match_idx[0] + 1} / {len(match_ranges)}")

        tk.Button(
            find_bar,
            text="▲ 이전",
            command=lambda: _jump_find(-1),
            bg="#f1f5f9",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 3))
        tk.Button(
            find_bar,
            text="▼ 다음",
            command=lambda: _jump_find(1),
            bg="#f1f5f9",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))
        tk.Label(find_bar, textvariable=find_status_var, bg="#ffffff", fg="#64748b", font=("Malgun Gothic", 8)).pack(
            side="left"
        )
        find_var.trace_add("write", _refresh_find)
        ent_find.bind("<Return>", lambda _e: (_jump_find(1), "break")[1])

        def _copy_full_report() -> None:
            try:
                pyperclip.copy(txt.get("1.0", tk.END).strip())
                messagebox.showinfo("복사 완료", "페르소나 정밀 분석 리포트 전체를 복사했습니다.", parent=win)
            except Exception:
                pass

        tk.Button(
            ftr,
            text="닫기 (Esc)",
            command=win.destroy,
            bg="#e2e8f0",
            fg="#334155",
            activebackground="#cbd5e1",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            ftr,
            text="📋 전체 리포트 복사",
            command=_copy_full_report,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        ).pack(side="right")

        def _focus_find(_e: Any = None) -> str:
            try:
                ent_find.focus_set()
                ent_find.selection_range(0, tk.END)
            except Exception:
                pass
            return "break"

        win.bind("<Escape>", lambda _e: win.destroy())
        win.bind("<Control-f>", _focus_find)
        win.bind("<Control-F>", _focus_find)

        vap = persona.get("voice_acting_profile") or {}
        vap_lines = []
        if vap:
            extra_vap = []
            if vap.get("spike_directing"):
                extra_vap.append(f"• 감정 급변(Spike) 디렉팅 태그: {vap.get('spike_directing')}")
            if vap.get("whisper_directing"):
                extra_vap.append(f"• 속삭임·데레(Whisper) 디렉팅 태그: {vap.get('whisper_directing')}")
            if vap.get("pitch_baseline") or vap.get("tempo_baseline"):
                extra_vap.append(f"• 음역 / 템포 가이드: pitch={vap.get('pitch_baseline', '')} / tempo={vap.get('tempo_baseline', '')}")
            if vap.get("steam_clip_curation_guide"):
                extra_vap.append(f"• Steam 클립 WAV 큐레이션 가이드: {vap.get('steam_clip_curation_guide')}")
            vap_lines = [
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                "【2-B. 캐릭터 고유 성우 감정·호흡 디렉팅 프로파일 (Fish S3 / s2.1-pro)】",
                f"• 연기 성향 아키타입: {vap.get('archetype_kr', '')} ({vap.get('archetype', '')})",
                f"• 기본 텐션 / 감정 급변 온도: base_temp={vap.get('base_temperature')} → spike_temp={vap.get('spike_temperature')} (top_p={vap.get('top_p')})",
                f"• 호흡 최소 길이 / 문장 휴지: min_clause={vap.get('min_clause_sec')}s / end_pause={vap.get('end_pause_sec')}s",
                f"• 기본 연기 디렉팅 태그: {vap.get('default_s2_tag', '')}",
                *extra_vap,
                f"• 허용 감정 태그: {', '.join(vap.get('allowed_s2_tags') or [])}",
                f"• 캐릭터 붕괴 방지(차단 태그): {', '.join(vap.get('forbidden_s2_tags') or ['없음'])}",
                "",
            ]

        fanon_lines = []
        if fanon:
            memes = fanon.get("representative_memes_kr") or []
            emp = fanon.get("empirical_18m_stats") or {}
            emp_lines = []
            if emp:
                top_t = emp.get("top_comic_titles_kr") or []
                emp_lines = [
                    f"• 18개월 개념글 실증 통계 ({emp.get('period', '2025.05~2026.11')}): "
                    f"총 {int(emp.get('recommend_comic_count') or 0):,}건 "
                    f"(창작 {int(emp.get('creation_count') or 0):,}건 / 번역 {int(emp.get('translation_count') or 0):,}건) · "
                    f"누적 추천 {int(emp.get('total_recommends') or 0):,}회",
                    *(
                        ["• 해당 캐릭터 18개월 최고추천 개념글 만화 TOP:", *[f"  - {tt}" for tt in top_t]]
                        if top_t
                        else []
                    ),
                ]
            tiers = fanon.get("fanon_tiers") or {}
            tier_lines = []
            if isinstance(tiers, dict) and tiers:
                tier_lines.append("• 단계별(Lv.1~Lv.3) 동적 페르소나 구성:")
                for tkey in ("Lv.1", "Lv.2", "Lv.3"):
                    tobj = tiers.get(tkey)
                    if not isinstance(tobj, dict):
                        continue
                    tname = tobj.get("tier_name", tkey)
                    wpct = tobj.get("blend_weight_pct")
                    wpct_str = f" ({wpct}%)" if wpct is not None else ""
                    if tkey == "Lv.3":
                        trigs = tobj.get("triggers") or []
                        t_labels = [str(tr.get("label_kr") or tr.get("trigger_key") or "") for tr in trigs if isinstance(tr, dict)]
                        detail = ", ".join(x for x in t_labels if x)
                        tier_lines.append(f"  - {tkey}{wpct_str} [{tname}]: {len(trigs)}종 트리거" + (f" ({detail})" if detail else ""))
                    else:
                        t_items = tobj.get("items") or []
                        t_titles = [str(it.get("title_kr") or "") for it in t_items if isinstance(it, dict)]
                        detail = ", ".join(x for x in t_titles[:3] if x)
                        if len(t_titles) > 3:
                            detail += f" 외 {len(t_titles) - 3}건"
                        tier_lines.append(f"  - {tkey}{wpct_str} [{tname}]: {len(t_items)}건" + (f" ({detail})" if detail else ""))
            fanon_lines = [
                "",
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                "【6. 인기 만화 2차 창작 해석 (공식과 별도 분리)】",
                f"• 분석 기준: {fanon.get('source_basis', '인기 만화 2차 창작 해석')}",
                *emp_lines,
                f"• 2차창작 주류 소비 비중: {fanon.get('mainstream_tendency_kr', '')}",
                f"• 프롬프트 2-D 캐릭터 맞춤 최적 배합비: {fanon.get('optimal_blend_ratio_kr', '')}",
                f"• 2차창작 요약: {fanon.get('summary_kr', '')}",
                "• 대표 만화 클리셰 · 정실/습도 · 음해/발작버튼 밈:",
                *[f"  - {m}" for m in memes],
                *tier_lines,
                "",
                "──────────────────────────────────────────────────",
                "【6-D. 프롬프트 2-D: 캐릭터별 2차창작 최적 배합 통합본 통화 프롬프트 (日本語 · 추천)】",
                fanon.get("voice_prompt_optimal_blend_jp", ""),
                "",
                "──────────────────────────────────────────────────",
                "【6-A. 프롬프트 2-A: 2차창작 주류 종합 · 순애 드리프트 통화 프롬프트 (日本語)】",
                fanon.get("voice_prompt_mainstream_jp", ""),
                "",
                "──────────────────────────────────────────────────",
                "【6-B. 프롬프트 2-B: 2차창작 고습도 순애 · 정실 무브 통화 프롬프트 (日本語)】",
                fanon.get("voice_prompt_pure_love_jp", ""),
                "",
                "──────────────────────────────────────────────────",
                "【6-C. 프롬프트 2-C: 2차창작 매운맛 개그 · 음해 · 발작버튼 통화 프롬프트 (日本語)】",
                fanon.get("voice_prompt_spicy_meme_jp", ""),
            ]

        extra_meta = []
        if persona.get("timeline_basis"):
            extra_meta.append(f"■ 타임라인 기준: {persona.get('timeline_basis')}")
        if persona.get("compendium_upgrade_note"):
            extra_meta.append(f"■ 패치 업그레이드 노트: {persona.get('compendium_upgrade_note')}")
        forb_expr = sm.get("forbidden_expressions") or []
        forb_line = [f"• 발화 금칙어 (절대 사용 금지): {', '.join(forb_expr)}"] if forb_expr else []

        ko_prof_insp = extract_ko_speech_profile(c)
        ko_pol_labels = {"jondaetmal": "존댓말(높임말)", "banmal": "반말", "haoche": "하오체", "mixed": "혼용"}
        ko_pol_disp = ko_pol_labels.get(str(ko_prof_insp.get("polarity") or ""), str(ko_prof_insp.get("polarity") or "고유어조"))
        ko_src_labels = {"json": "JSON speech_mechanics_kr", "special": "특수 KR 프로파일", "derived": "자동 유도", "fallback": "기본 폴백"}
        ko_src_disp = ko_src_labels.get(str(ko_prof_insp.get("source") or ""), str(ko_prof_insp.get("source") or ""))
        ko_sm_lines = [
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"【2-KR. 한국어 공식 말투 메커니즘 (출처: {ko_src_disp} · 층위: {ko_pol_disp})】",
            f"• 한국어 일인칭: {ko_prof_insp.get('first_person_kr', '')}",
            f"• 한국어 선생님 호칭: {ko_prof_insp.get('sensei_address_kr', '')}",
            *(
                [f"• 한국어 주변 인물 호칭: {ko_prof_insp.get('peer_address_kr')}"]
                if ko_prof_insp.get("peer_address_kr")
                else []
            ),
            f"• 한국어 기본 어조: {ko_prof_insp.get('register_kr', '')}",
            f"• 대표 한국어 어미: {', '.join(ko_prof_insp.get('signature_endings_kr') or [])}",
            f"• 한국어 감탄사·웃음·추임새: {', '.join(ko_prof_insp.get('interjections_kr') or [])}",
            *(
                [f"• 한국어 발화 금칙어: {', '.join(ko_prof_insp.get('forbidden_kr') or [])}"]
                if ko_prof_insp.get("forbidden_kr")
                else []
            ),
            *(
                ["• 한국어 어조 참고 대사:", *[f"  \"{sl}\"" for sl in (ko_prof_insp.get("sample_lines_kr") or [])[:3]]]
                if ko_prof_insp.get("sample_lines_kr")
                else []
            ),
            "",
        ]

        report_lines = [
            f"■ 캐릭터: {c.get('name_kr')} / {c.get('name_jp')} ({c.get('ruby_jp', '')})",
            f"■ 소속: {c.get('school')} ({c.get('school_jp', '')}) — {c.get('club')} ({c.get('club_jp', '')})",
            f"■ 공식 정사 요약: {persona.get('summary', '')}",
            *extra_meta,
            "",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "【1. 공식 원작 심층 성격 · 내면 심리 · 갭모에 분석 (메인/인연/이벤트 시나리오 정사)】",
            persona.get("personality_analysis_kr", "(상세 분석 정보)"),
            "",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "【2. 일본어 원문 말투 메커니즘 (口調・一人称・二人称・語尾)】",
            f"• 일인칭 (一人称): {sm.get('first_person', '')}",
            f"• 선생님 호칭 (先生の呼び方): {sm.get('sensei_address', c.get('user_title_jp', ''))}",
            f"• 주변 인물 호칭: {sm.get('peer_address_examples', '')}",
            f"• 기본 어조 (基本口調): {sm.get('base_register', '')}",
            f"• 대표 어미 (語尾): {', '.join(sm.get('signature_endings') or [])}",
            f"• 감탄사 · 웃음소리 · 말버릇: {', '.join(sm.get('interjections_and_laughs') or [])}",
            f"• 모모톡 문체 특징: {sm.get('texting_momotalk_style', '')}",
            f"• 감정 변화 · 갭모에 전환: {sm.get('emotional_and_gap_shifts', '')}",
            *forb_line,
            "",
            *ko_sm_lines,
            *vap_lines,
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "【3. 인게임 원문 레퍼런스 대사 (日本語 Verbatim Quotes)】",
            *[f"  「{q}」" for q in quotes],
            "",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "【4. 프롬프트 1: 공식 원작 해석 실시간 AI 음성통화 프롬프트 (日本語)】",
            persona.get("gemini_live_voice_prompt", ""),
            "",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "【5. 공식 심층 텍스트 채팅 / 롤플레잉 프롬프트 (日本語)】",
            persona.get("japanese_rp_chat_prompt", ""),
            *fanon_lines,
        ]
        txt.insert("1.0", "\n".join(report_lines))
        txt.configure(state="disabled")

    def save_settings_ui(self, silent: bool = False) -> bool:
        clean_id = extract_model_id(self.ref_id_var.get())
        self.ref_id_var.set(clean_id)
        self.cfg["emotion_engine_version"] = 4
        self.cfg["selected_character_id"] = self.current_char_id
        self.cfg["persona_prompt_variant"] = PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), "official")
        self.cfg["fish_api_key"] = self.api_key_var.get().strip()
        self.cfg["fish_reference_id"] = clean_id
        self.cfg["reply_language"] = self._get_reply_language()
        if clean_id:
            self._set_saved_voice_id(self.current_char_id, clean_id)
        self.cfg["fish_model_header"] = _safe_cfg_model_header(self.model_hdr_var.get())
        st_lang = STT_LABEL_TO_CODE.get(self.stt_lang_var.get(), "auto")
        self.cfg["stt_language"] = st_lang
        coach_active = bool(self.jp_beginner_coach_var.get()) and self._get_reply_language() == "ja"
        self.cfg["mic_stt_language"] = (
            st_lang if st_lang in ("ja", "ko") else ("ja_beginner_bi" if coach_active else "ko_auto")
        )
        self.cfg["streaming_speed_mode"] = SPEED_LABEL_TO_CODE.get(self.speed_mode_var.get(), "expressive")
        self.cfg["auto_emotion_directing"] = bool(self.auto_emotion_var.get())
        self.cfg["expression_boost_offset"] = _safe_cfg_float(BOOST_LABEL_TO_VAL.get(self.boost_preset_var.get(), 0.0), 0.0, -0.5, 0.5)
        try:
            raw_pause = self.pause_sec_var.get()
        except Exception:
            raw_pause = self.cfg.get("pause_threshold_sec", 0.33)
        try:
            raw_vol = self.vol_var.get()
        except Exception:
            raw_vol = self.cfg.get("output_volume", 1.0)
        self.cfg["pause_threshold_sec"] = _safe_cfg_float(raw_pause, 0.33, 0.1, 3.0)
        self.cfg["output_volume"] = _safe_cfg_float(raw_vol, 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX)
        self.cfg["proactive_prompt_append"] = bool(self.proactive_prompt_var.get())
        self.cfg["jp_beginner_lover_mode"] = bool(self.jp_beginner_coach_var.get())
        self.cfg["temporary_call_mode"] = bool(self.temporary_call_var.get())
        self.cfg["proactive_enable"] = bool(self.proactive_enable_var.get())
        self.cfg["proactive_timeout_sec"] = float(PROACTIVE_TIMEOUT_VALS.get(self.proactive_timeout_var.get(), 18.0))
        self.cfg["proactive_trigger_volume"] = float(PROACTIVE_VOL_VALS.get(self.proactive_vol_var.get(), 1.0))
        self.cfg["proactive_trigger_device"] = self.trigger_out_choice_var.get()
        self.cfg["primary_output_device"] = self.out_choice_var.get()
        mic_val = self.mic_choice_var.get().strip()
        if mic_val and not mic_val.startswith("(") and not is_virtual_loopback_mic_label(mic_val):
            self.cfg["mic_input_device"] = mic_val
        elif is_virtual_loopback_mic_label(self.cfg.get("mic_input_device", "")):
            self.cfg["mic_input_device"] = ""
        self.cfg["companion_proactive_enable"] = bool(self.companion_proactive_var.get())
        self.cfg["subtitle_mode"] = self.subtitle_mode_var.get()
        sub_choices = self._subtitle_choices()
        sub_lbl_to_code = {lbl: code for code, lbl in sub_choices}
        self.cfg["subtitle_engine"] = sub_lbl_to_code.get(
            self.subtitle_engine_var.get().strip(),
            str(self.cfg.get("subtitle_engine", "auto_inline") or "auto_inline"),
        )
        t_lbl_to_code = {lbl: code for code, lbl in GEMINI_THINKING_LEVELS}
        self.cfg["subtitle_thinking_level"] = t_lbl_to_code.get(
            self.subtitle_thinking_var.get().strip(),
            str(self.cfg.get("subtitle_thinking_level", "low") or "low"),
        )
        self.cfg["gemini_thinking_level"] = t_lbl_to_code.get(
            self.companion_thinking_var.get().strip(),
            str(self.cfg.get("gemini_thinking_level", "low") or "low"),
        )
        p = self._get_ai_provider()
        api_cfg_key = {"gemini": "gemini_api_model", "claude": "claude_api_model", "chatgpt": "openai_api_model"}[p]
        web_cfg_key = {"gemini": "gemini_browser_model", "claude": "claude_browser_model", "chatgpt": "chatgpt_browser_model"}[p]
        backend = str(self.cfg.get("gemini_backend", "browser"))
        comp_sel = self.companion_model_var.get().strip()
        if backend == "api":
            existing_safe = self._get_active_api_model(p)
            extracted = ""
            if comp_sel:
                active_web = self._active_web_models(p)
                web_tokens = {c for c, _ in active_web} | {l for _, l in active_web}
                if comp_sel not in web_tokens:
                    cand = extract_safe_api_model_id(comp_sel, provider=p)
                    if cand and self._is_matching_provider_api_model(cand, p):
                        extracted = cand
            self.cfg[api_cfg_key] = extracted or existing_safe
        elif comp_sel:
            web_lbl_to_code = {lbl: code for code, lbl in self._active_web_models(p)}
            if comp_sel in web_lbl_to_code:
                self.cfg[web_cfg_key] = web_lbl_to_code[comp_sel]
        self.cfg["bridge_mode"] = "pc_mic"
        self.cfg["call_bridge_mode"] = "mode1"
        self._persist_cfg_locked()
        self.watchdog.configure(
            enabled=self.cfg["proactive_enable"],
            silence_timeout_sec=self.cfg["proactive_timeout_sec"],
        )
        self.companion_sm.configure(
            proactive_enabled=self.cfg["companion_proactive_enable"],
            min_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_min_sec", 45.0), 45.0, 5.0, 3600.0),
            max_idle_sec=_safe_cfg_float(self.cfg.get("idle_ping_max_sec", 75.0), 75.0, 5.0, 3600.0),
            max_consecutive_pings=_safe_cfg_int(self.cfg.get("afk_max_consecutive_pings", 2), 2, 1, 20),
        )
        self._sync_mic_stt_config()
        if getattr(self, "_ui_boot_complete", False):
            self._render_roster_visible(force_all=True)
        if not silent:
            self.log(f"[설정 저장] API 키, 감정 디렉팅 및 '{self.current_char.get('name_kr')}' 보이스 ID 설정을 저장했습니다.")
        return True

    def paste_api_key_and_save(self) -> None:
        raw = self._paste_from_clipboard().strip()
        if not raw:
            messagebox.showwarning("클립보드 비어있음", "먼저 Fish Audio 개발자 메뉴에서 API Key를 복사해 주세요!")
            return
        self.api_key_var.set(raw)
        self.save_settings_ui(silent=True)
        self.log(f"[API Key 저장 완료] 길이 {len(raw)}자 키가 등록되었습니다!")
        messagebox.showinfo("API Key 등록 완료", "Fish Audio API Key가 입력 및 저장되었습니다!")

    def paste_url_from_clipboard(self) -> None:
        raw = self._paste_from_clipboard().strip()
        if not raw:
            messagebox.showwarning("클립보드 비어있음", "먼저 Fish Audio 사이트에서 원하는 블루 아카이브 캐릭터 페이지 주소(URL)를 복사해 주세요!")
            return
        mid = extract_model_id(raw)
        if not mid:
            messagebox.showwarning(
                "유효하지 않은 보이스 ID",
                "올바른 Fish Audio 모델 ID(32자리 16진수) 또는 https://fish.audio/.../m/<ID> 주소가 아닙니다.",
            )
            return
        self.ref_id_var.set(mid)
        self.save_settings_ui(silent=True)
        cname = self.current_char.get("name_kr", self.current_char_id)
        self.log(f"[보이스 장착 완료] '{cname}' 전용 보이스 ID 저장 완료: {mid}")
        messagebox.showinfo("보이스 적용 완료", f"[{cname}] 모델 ID [{mid}]가 적용 및 자동 기억되었습니다!\n바로 [🔊 일본어 시그니처 대사 들어보기]를 눌러 테스트해 보세요!")

    def open_voice_search_dialog(self) -> None:
        api_key = self.api_key_var.get().strip() or str(self.cfg.get("fish_api_key", "") or "").strip()
        if not api_key:
            messagebox.showwarning("API Key 필요", "인기 보이스 검색을 위해 먼저 1단계에 Fish Audio API Key를 입력해 주세요!\n(키 발급 전이라면 브라우저에서 마음에 드는 보이스 주소만 복사해 [📋 복사한 URL 바로 적용]을 누르셔도 됩니다.)")
            return

        c = self.current_char
        target_cid = str(c.get("id") or self.current_char_id or "Aru").strip()
        target_rlang = self._get_reply_language()
        default_query = _JP_PAREN_SPLIT_RE.split(c.get("name_jp", "陸八魔アル"))[0].strip()

        dlg = tk.Toplevel(self.root)
        dlg.title(f"Fish Audio 인기 보이스 검색기 — {c.get('name_kr')} ({default_query})")
        dlg.configure(bg="#ffffff")
        fit_window_to_screen(dlg, 740, 500, min_w=520, min_h=360, center_on=self.root)

        # Pinned footer packed FIRST so Apply/Close actions are ALWAYS reachable
        ftr = make_pinned_footer(dlg, bg="#f8fafc", border_color="#e2e8f0", padx=12, pady=(8, 10))

        top = tk.Frame(dlg, bg="#ffffff", padx=12, pady=10)
        top.pack(fill="x")
        q_var = tk.StringVar(value=default_query)
        status_var = tk.StringVar(value="")
        lbl_hint = tk.Label(
            top,
            text=f"검색어 (현재 캐릭터 일본어명 자동 입력됨 — 성/이름만 검색하거나 '{c['id']}', 'ブルーアーカイブ' 등도 가능):",
            bg="#ffffff",
            fg="#334155",
            font=("Malgun Gothic", 9),
            anchor="w",
            justify="left",
        )
        lbl_hint.pack(fill="x")
        bind_responsive_wrap(lbl_hint, pad=28, min_wrap=240, container=top)
        s_row = tk.Frame(top, bg="#ffffff")
        s_row.pack(fill="x", pady=6)
        tk.Label(top, textvariable=status_var, bg="#ffffff", fg="#64748b", font=("Malgun Gothic", 8)).pack(anchor="w")

        tree_wrap = tk.Frame(dlg, bg="#ffffff")
        tree_wrap.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        cols = ("title", "tasks", "id")
        tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", height=12)
        tree_sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=tree_sb.set)
        tree.heading("title", text="보이스 모델 이름")
        tree.heading("tasks", text="사용 횟수(인기도)")
        tree.heading("id", text="Model ID")
        tree.column("title", width=340, minwidth=160, stretch=True)
        tree.column("tasks", width=110, minwidth=80, anchor="e", stretch=False)
        tree.column("id", width=210, minwidth=140, stretch=False)
        tree_sb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        attach_scrollable_mousewheel(tree, container=tree_wrap, yview_widget=tree, units=3, enable_keyboard=False)

        search_seq = [0]

        def _fetch_search_items(query_text: str) -> tuple[int, list[dict[str, Any]], str]:
            search_url = _validate_fish_api_url(FISH_MODEL_URL)
            with requests.get(
                search_url,
                headers={"Authorization": f"Bearer {api_key}"},
                params={"page_size": 25, "title": query_text, "sort_by": "task_count"},
                timeout=15,
                verify=True,
                allow_redirects=False,
                stream=True,
            ) as resp:
                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=32768):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > MAX_FISH_SEARCH_RESPONSE_BYTES:
                        raise ValueError("Fish Audio 검색 응답 크기가 허용 한도를 초과했습니다.")
                raw_txt = buf.decode("utf-8", errors="replace")
                if resp.status_code != 200:
                    return resp.status_code, [], _redact_secrets(raw_txt[:200], extra_secrets=(api_key,))
                parsed = json.loads(raw_txt) if raw_txt else {}
                raw_items = parsed.get("items") if isinstance(parsed, dict) else []
                return 200, (raw_items if isinstance(raw_items, list) else []), ""

        def _do_search() -> None:
            if getattr(self, "_closing", False):
                return
            try:
                if not dlg.winfo_exists():
                    return
            except Exception:
                return
            query_now = q_var.get().strip()
            search_seq[0] += 1
            my_seq = search_seq[0]
            for row in tree.get_children():
                tree.delete(row)
            status_var.set("🔍 Fish Audio 인기 보이스를 검색하는 중...")
            btn_search.configure(state="disabled")

            def _worker() -> None:
                err_kind = ""
                err_msg = ""
                rows_out: list[tuple[str, str, str]] = []
                try:
                    status_code, items, err_preview = _fetch_search_items(query_now)
                    if status_code == 200:
                        if not items and len(query_now) >= 4:
                            short_q = str(c.get("name_jp") or "")[-3:]
                            if short_q:
                                st2, items2, _ = _fetch_search_items(short_q)
                                if st2 == 200:
                                    items = items2
                        for it in items:
                            if not isinstance(it, dict):
                                continue
                            mid = extract_model_id(str(it.get("_id") or it.get("id") or ""))
                            if not mid:
                                continue
                            title = str(it.get("title") or "")
                            tasks = _safe_cfg_int(it.get("task_count"), 0, 0)
                            rows_out.append((title, f"{tasks:,}", mid))
                    else:
                        err_kind = "검색 실패"
                        err_msg = f"HTTP {status_code}: {err_preview}"
                except Exception as exc:
                    err_kind = "오류"
                    err_msg = _redact_secrets(str(exc), extra_secrets=(api_key,))

                def _apply_results() -> None:
                    try:
                        if not dlg.winfo_exists() or my_seq != search_seq[0]:
                            return
                        btn_search.configure(state="normal")
                        if err_kind:
                            status_var.set(f"⚠️ {err_kind}")
                            messagebox.showerror(err_kind, err_msg, parent=dlg)
                            return
                        for row in tree.get_children():
                            tree.delete(row)
                        for vals in rows_out:
                            tree.insert("", tk.END, values=vals)
                        status_var.set(f"검색 완료: {len(rows_out)}개 보이스")
                    except Exception:
                        pass

                self._schedule_ui(_apply_results)

            threading.Thread(target=_worker, daemon=True, name="fish-voice-search").start()

        def _select_item(_event=None) -> None:
            sel = tree.selection()
            if not sel:
                return
            vals = tree.item(sel[0], "values")
            if not vals or len(vals) < 3:
                return
            title, _, mid = vals[0], vals[1], vals[2]
            clean_mid = extract_model_id(str(mid or ""))
            if not clean_mid:
                return
            with self._cfg_persist_lock:
                self._set_saved_voice_id(target_cid, clean_mid, reply_lang=target_rlang)
                if self.current_char_id == target_cid and self._get_reply_language() == target_rlang:
                    self.cfg["fish_reference_id"] = clean_mid
                _br_attr("save_bridge_config", save_bridge_config)(self.cfg)
            if self.current_char_id == target_cid and self._get_reply_language() == target_rlang:
                self.ref_id_var.set(clean_mid)
            if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                self._refresh_character_filter_list(keep_current=True)
            else:
                self._render_roster_visible(force_all=True)
            self._refresh_momotalk_header_and_cards()
            self.log(f"[인기 보이스 장착] [{c.get('name_kr')}] '{title}' (ID: {clean_mid}) 저장 완료!")
            dlg.destroy()

        btn_search = tk.Button(
            s_row,
            text="🔍 인기순 검색",
            command=_do_search,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        btn_search.pack(side="right", padx=(6, 0))
        ent = tk.Entry(s_row, textvariable=q_var, font=("Malgun Gothic", 10))
        ent.pack(side="left", fill="x", expand=True)

        tk.Button(
            ftr,
            text="닫기 (Esc)",
            command=dlg.destroy,
            bg="#e2e8f0",
            fg="#334155",
            activebackground="#cbd5e1",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            ftr,
            text="✅ 선택 보이스 장착",
            command=_select_item,
            bg="#16a34a",
            fg="#ffffff",
            activebackground="#15803d",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=14,
            pady=5,
            cursor="hand2",
        ).pack(side="right")
        tk.Label(
            ftr,
            text="팁: 더블클릭 또는 Enter로 바로 장착",
            bg="#f8fafc",
            fg="#64748b",
            font=("Malgun Gothic", 8),
            anchor="w",
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        ent.bind("<Return>", lambda _e: _do_search())
        tree.bind("<Double-1>", _select_item)
        tree.bind("<Return>", _select_item)
        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        ent.focus_set()
        init_search_aid = [dlg.after(100, _do_search)]

        def _on_search_dlg_destroy(ev: Any) -> None:
            if getattr(ev, "widget", None) is not dlg:
                return
            aid = init_search_aid[0]
            if aid is not None:
                init_search_aid[0] = None
                try:
                    dlg.after_cancel(aid)
                except Exception:
                    pass

        dlg.bind("<Destroy>", _on_search_dlg_destroy, add="+")

    def auto_generate_current_student_voice_async(
        self,
        *,
        target_cid: str | None = None,
        target_lang: str | None = None,
        visibility_override: str | None = None,
        alt_voice_key: str | None = None,
        force_recreate: bool = False,
        start_call_after: bool = False,
        show_success_popup: bool = True,
        on_done: Any = None,
        http_session: Any = None,
    ) -> None:
        """
        Distribution-ready 1-click on-demand student voice generator & auto-linker.
        Extracts studio WAVs from Steam (auto-discovered across all drives), checks the user's
        Fish Audio account first to prevent duplicates, uploads & links straight into MomoTalk,
        and guides recovery if Steam folder or Fish Audio private slot quota needs attention.
        """
        api_key = self.api_key_var.get().strip() or str(self.cfg.get("fish_api_key", "") or "").strip()
        if not api_key:
            open_set = messagebox.askyesno(
                "Fish Audio API Key 필요",
                "학생 목소리를 자동 생성·연결하려면 먼저 Fish Audio API Key가 필요합니다.\n\n"
                "지금 설정 창 1단계를 열어 API Key를 입력할까요?",
            )
            if open_set:
                self.open_settings_dialog(first_run=False, initial_tab=1)
            return

        self.save_settings_ui(silent=True)
        base_cid = str(target_cid or self.current_char_id or "Aru").strip()
        base_char = self.characters.get(base_cid) or self.current_char
        if alt_voice_key:
            alt_char = build_alt_voice_char_data(base_char, alt_voice_key)
            if alt_char is None:
                return
            char_data = alt_char
            slot_cid = str(char_data["id"])
        else:
            char_data = base_char
            slot_cid = str(char_data.get("id") or base_cid)

        v_lang = "KR" if str(target_lang or self._voice_lang_code()).strip().upper() == "KR" else "JP"
        rlang = "ko" if v_lang == "KR" else "ja"
        inflight_key = (base_cid, v_lang)

        with self._voice_gen_lock:
            if inflight_key in self._voice_gen_inflight:
                self.log(f"[안내] '{char_data.get('name_kr', slot_cid)}' ({v_lang}) 목소리 생성이 이미 진행 중입니다.")
                return
            self._voice_gen_inflight[inflight_key] = ("sync", f"🔍 [{char_data.get('name_kr', slot_cid)} ({v_lang})] 준비 중...")

        self._refresh_momotalk_header_and_cards()

        def _set_stage(stage: str, msg: str) -> None:
            with self._voice_gen_lock:
                if inflight_key in self._voice_gen_inflight:
                    self._voice_gen_inflight[inflight_key] = (stage, msg)
            self._schedule_ui(self._refresh_momotalk_header_and_cards)

        def _on_linked_ui(linked_cid: str, linked_lang: str, linked_mid: str) -> None:
            def _apply_ui() -> None:
                linked_rlang = "ko" if linked_lang.upper() == "KR" else "ja"
                with self._cfg_persist_lock:
                    self._set_saved_voice_id(linked_cid, linked_mid, reply_lang=linked_rlang)
                    if linked_cid == self.current_char_id and self._get_reply_language() == linked_rlang:
                        self.cfg["fish_reference_id"] = linked_mid
                if linked_cid == self.current_char_id and self._get_reply_language() == linked_rlang:
                    self.ref_id_var.set(linked_mid)
                if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                    self._refresh_character_filter_list(keep_current=True)
                else:
                    self._render_roster_visible(force_all=True)
                self._refresh_momotalk_header_and_cards()

            self._schedule_ui(_apply_ui)

        def _worker() -> None:
            from src.controller.fish_batch_builder import auto_generate_and_link_student_voice

            res: dict[str, Any] = {"ok": False, "fatal_code": "", "error": "알 수 없는 오류"}
            try:
                res = auto_generate_and_link_student_voice(
                    char_data=char_data,
                    lang=v_lang,
                    api_key=api_key,
                    cfg=self._snapshot_cfg_locked(),
                    characters=self.characters,
                    visibility=visibility_override,
                    game_dir=self._get_resolved_ba_game_dir(),
                    include_cover=True,
                    check_account_first=not force_recreate,
                    include_alt_voices=(not bool(alt_voice_key)),
                    force_recreate=force_recreate,
                    asset_mgr=getattr(self, "momotalk_assets", None),
                    http_session=http_session,
                    on_stage=_set_stage,
                    on_model_linked=_on_linked_ui,
                    log_cb=self.log,
                    persist_voice_link_cb=self._persist_batch_voice_link_locked,
                )
            except Exception as exc:
                safe_exc = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                res = {"ok": False, "fatal_code": "", "error": f"모델 생성 중 예외 발생: {safe_exc}"}
                self.log(f"[오류] {res['error']}")
            finally:
                with self._voice_gen_lock:
                    self._voice_gen_inflight.pop(inflight_key, None)

            def _finish_on_ui() -> None:
                if getattr(self, "_closing", False):
                    return
                if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                    self._refresh_character_filter_list(keep_current=True)
                else:
                    self._render_roster_visible(force_all=True)
                self._refresh_momotalk_header_and_cards()

                if callable(on_done):
                    try:
                        on_done(res)
                    except Exception:
                        pass

                nm = str(char_data.get("name_kr") or slot_cid)
                if res.get("ok"):
                    mid = str(res.get("model_id") or "")
                    src_kind = str(res.get("source") or "created")
                    alt_ok = [a for a in (res.get("alt_results") or []) if a.get("ok")]
                    alt_note = f"\n🎭 보조 보이스 {len(alt_ok)}종도 함께 자동 연결되었습니다." if alt_ok else ""
                    if start_call_after and self.current_char_id == base_cid:
                        self.start_momotalk_call()
                        return
                    if show_success_popup:
                        if src_kind == "account_sync":
                            messagebox.showinfo(
                                "기존 보이스 자동 연결 완료",
                                f"내 Fish Audio 계정에 이미 만들어 둔 [{nm} ({v_lang})] 모델을 찾아 바로 연결했습니다!{alt_note}\n"
                                f"Model ID: {mid}\n\n💗 모모톡 하트가 활성화되었으며 바로 통화할 수 있습니다!",
                            )
                        else:
                            vis_used = str(res.get("visibility") or "private")
                            messagebox.showinfo(
                                "보이스 자동 생성 · 연결 완료",
                                f"[{nm} ({v_lang})] 목소리가 자동 생성되어 모모톡에 연결되었습니다! ({vis_used}){alt_note}\n"
                                f"Model ID: {mid}\n\n💗 이제 바로 📞 통화 버튼을 눌러 대화해 보세요!",
                            )
                    return

                # Smart end-user recovery flows for distributed PCs
                fcode = str(res.get("fatal_code") or "")
                err_txt = _redact_secrets(
                    str(res.get("error") or "모델 생성 실패"),
                    extra_secrets=self._active_secret_values(),
                )

                if fcode == "AUTH_ERROR":
                    if messagebox.askyesno(
                        "Fish Audio API Key 확인 필요",
                        f"{err_txt}\n\n설정 창 1단계를 열어 API Key를 확인하시겠습니까?",
                    ):
                        self.open_settings_dialog(first_run=False, initial_tab=1)
                    return

                if fcode == "STEAM_MISSING":
                    pick_choice = messagebox.askyesnocancel(
                        "스팀 블루 아카이브 폴더 안내",
                        "스팀 블루 아카이브 설치 폴더를 자동으로 찾지 못했습니다.\n\n"
                        "• [예(Y)] 직접 `BlueArchive` 설치 폴더 지정하기 (한 번만 지정하면 자동 저장 후 즉시 생성)\n"
                        "• [아니오(N)] 스팀 없이 Fish Audio 공개 보이스 검색하기\n"
                        "• [취소] 닫기",
                    )
                    if pick_choice is True:
                        picked = filedialog.askdirectory(title="스팀 BlueArchive 설치 폴더를 선택해 주세요")
                        if picked:
                            if self._apply_steam_game_dir(picked):
                                self.log(f"✅ [스팀 경로 저장] '{self.cfg.get('steam_game_dir')}' — 목소리 생성을 자동으로 이어서 진행합니다.")
                                self.auto_generate_current_student_voice_async(
                                    target_cid=base_cid,
                                    target_lang=v_lang,
                                    visibility_override=visibility_override,
                                    alt_voice_key=alt_voice_key,
                                    force_recreate=force_recreate,
                                    start_call_after=start_call_after,
                                    show_success_popup=show_success_popup,
                                    on_done=on_done,
                                )
                            else:
                                messagebox.showwarning(
                                    "폴더 확인 필요",
                                    "선택한 폴더 안에서 블루 아카이브 리소스(`BlueArchive_Data/StreamingAssets/...`)를 찾지 못했습니다.\n"
                                    "`.../steamapps/common/BlueArchive` 폴더를 선택해 주세요.",
                                )
                    elif pick_choice is False:
                        self.open_voice_search_dialog()
                    return

                if fcode == "NO_VOICE_PACK":
                    fb_lang = str(res.get("fallback_lang") or "").strip().upper()
                    if fb_lang in ("JP", "KR") and fb_lang != v_lang:
                        fb_lbl = "일본어(JP) 원음" if fb_lang == "JP" else "한국어(KR) 더빙"
                        if messagebox.askyesno(
                            "대체 언어 보이스 생성 안내",
                            f"[{nm}]은(는) 스팀 클라이언트에 {v_lang} 음성 팩이 아직 없습니다.\n\n"
                            f"대신 {fb_lbl}으로 목소리를 자동 생성·연결할까요?\n"
                            "(일본어 원음 모델로도 한국어/일본어 대화를 자연스럽게 발화할 수 있습니다.)",
                        ):
                            self.auto_generate_current_student_voice_async(
                                target_cid=base_cid,
                                target_lang=fb_lang,
                                visibility_override=visibility_override,
                                alt_voice_key=alt_voice_key,
                                force_recreate=force_recreate,
                                start_call_after=start_call_after,
                                show_success_popup=show_success_popup,
                                on_done=on_done,
                            )
                        return
                    if messagebox.askyesno(
                        "보이스 미실장 캐릭터 안내",
                        f"{err_txt}\n\n대신 Fish Audio 공개 보이스 검색기에서 목소리를 찾아 연결할까요?",
                    ):
                        self.open_voice_search_dialog()
                    return

                if fcode == "QUOTA_LIMIT":
                    req_vis = str(res.get("requested_visibility") or "private").strip().lower()
                    if req_vis == "private":
                        q_choice = messagebox.askyesnocancel(
                            "Fish Audio 비공개 슬롯 한도 도달",
                            "Fish Audio 비공개(private) 보이스 슬롯 한도에 도달했습니다.\n"
                            "(Plus 요금제는 비공개 10개 한도 · 공개(public) 무제한)\n\n"
                            "• [예(Y)] 공개(public) 모델로 바로 다시 생성 & 자동 연결하기\n"
                            "• [아니오(N)] 이미 올라간 공개 보이스 검색기 열기\n"
                            "• [취소] 닫기 (추출된 로컬 WAV로 Zero-Shot 발화 가능)",
                        )
                        if q_choice is True:
                            self.auto_generate_current_student_voice_async(
                                target_cid=base_cid,
                                target_lang=v_lang,
                                visibility_override="public",
                                alt_voice_key=alt_voice_key,
                                force_recreate=force_recreate,
                                start_call_after=start_call_after,
                                show_success_popup=show_success_popup,
                                on_done=on_done,
                            )
                        elif q_choice is False:
                            self.open_voice_search_dialog()
                        return

                    comb_wav = Path(str(res.get("combined_wav") or ""))
                    samples_dir = Path(str(res.get("samples_dir") or ""))
                    sample_wavs = sorted(samples_dir.glob("*.wav")) if samples_dir.is_dir() else []
                    target_wav = comb_wav if comb_wav.is_file() else (sample_wavs[0] if sample_wavs else comb_wav)
                    q_choice2 = messagebox.askyesnocancel(
                        "Fish Audio 요금제/크레딧 한도 안내 (WAV 추출 완료)",
                        (
                            f"{err_txt}\n\n"
                            f"[{nm} ({v_lang})] 고품질 스튜디오 WAV는 이미 내 PC에 정상 추출되었습니다!\n\n"
                            "• [예(Y)] 이미 공유된 공개 보이스 검색기 열기\n"
                            "• [아니오(N)] 방금 추출된 WAV 폴더 열기 (웹 업로드 또는 Zero-Shot)\n"
                            "• [취소] 닫기"
                        ),
                    )
                    if q_choice2 is True:
                        self.open_voice_search_dialog()
                    elif q_choice2 is False and target_wav.exists():
                        _reveal_file_in_explorer(target_wav, (get_user_models_dir(), ROOT_DIR / "models"))
                    return

                safe_err_popup = _redact_secrets(err_txt, extra_secrets=self._active_secret_values())
                messagebox.showerror("보이스 자동 생성 실패", safe_err_popup[:380])

            self._schedule_ui(_finish_on_ui)

        threading.Thread(target=_worker, daemon=True, name=f"auto-voice-{slot_cid}-{v_lang}").start()

    def auto_create_aru_model_async(self) -> None:
        """Backwards-compatible entry point invoked from Settings Tab 2."""
        self.auto_generate_current_student_voice_async()

    def _get_trigger_wavs(self) -> dict[str, tuple[np.ndarray, int]]:
        tdir = _br_attr("_get_trigger_cache_dir")()
        with self.trigger_cache_lock:
            if (not self.trigger_wav_cache) or self._trigger_cache_loaded_dir != tdir:
                self.trigger_wav_cache = ensure_trigger_wavs_cached(tdir)
                self._trigger_cache_loaded_dir = tdir
            return self.trigger_wav_cache

    def _preload_trigger_wavs_async(self) -> None:
        if getattr(self, "_closing", False):
            return

        def _worker() -> None:
            if getattr(self, "_closing", False):
                return
            try:
                wavs = self._get_trigger_wavs()
                self.log(f"[선제 발화 준비] 로컬 SAPI 트리거 음성 {len(wavs)}종 캐시 완료 (과금 0원).")
            except Exception as exc:
                self.log(f"[선제 발화 경고] 트리거 음성 초기화 실패: {exc}")

        th = threading.Thread(target=_worker, daemon=True, name="trigger-wav-preload")
        self._track_startup_bg_thread(th)
        th.start()

    def _on_proactive_settings_changed(self, _event=None) -> None:
        self.save_settings_ui(silent=True)

    def _open_device_stereo_stream(
        self,
        dev_lbl: str,
        preferred_sr: int = FISH_PCM_SR,
        blocksize: int = 512,
    ) -> tuple[sd.OutputStream, int, bool]:
        dev_idx, dev_sr = self.out_map.get(dev_lbl, (None, 44100))
        sr_candidates = (dev_sr, preferred_sr) if "wasapi" in dev_lbl.lower() else (preferred_sr, dev_sr)
        last_exc: Exception | None = None
        for sr in sr_candidates:
            for bs in (blocksize, 1024):
                stream = None
                try:
                    stream = sd.OutputStream(
                        samplerate=int(sr),
                        channels=2,
                        dtype="float32",
                        device=dev_idx,
                        blocksize=bs,
                    )
                    stream.start()
                    self._inc_pa_stream()
                    return stream, int(sr), (int(sr) != preferred_sr)
                except Exception as exc:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    last_exc = exc
        raise last_exc if last_exc is not None else RuntimeError(f"출력 장치 열기 실패: {dev_lbl}")

    def _play_trigger_oneshot(self, key: str = "nudge_manual") -> None:
        trig_lbl = str(self._read_tk_var_safe("trigger_out_choice_var", self._live_trigger_out_choice or self.cfg.get("proactive_trigger_device", "")) or "")
        if not trig_lbl:
            self.log("[트리거 안내] 선택된 트리거 스피커 장치가 없습니다.")
            return
        try:
            wavs = self._get_trigger_wavs()
            entry = wavs.get(key) or wavs.get("nudge_manual") or next(iter(wavs.values()), None)
            if entry is None:
                self.log("[트리거 안내] 사용할 수 있는 로컬 트리거 음성이 없습니다.")
                return
            audio, src_sr = entry
            vol_lbl = str(self._read_tk_var_safe("proactive_vol_var", self._live_proactive_vol_lbl) or "")
            vol = _safe_cfg_float(PROACTIVE_VOL_VALS.get(vol_lbl, self.cfg.get("proactive_trigger_volume", 1.0)), 1.0, 0.1, 2.0)
            stream, out_sr, _ = self._open_device_stereo_stream(trig_lbl, preferred_sr=src_sr, blocksize=1024)
            try:
                # 0.60s inaudible ultrasonic pilot (-94dB) wakes NVIDIA HDMI/DP monitor DAC cleanly
                n_warm = max(2, (int(out_sr * 0.60) // 2) * 2)
                warm_1d = np.tile(np.array([2e-5, -2e-5], dtype=np.float32), n_warm // 2)
                stream.write(np.column_stack([warm_1d, warm_1d]))
                sig = np.clip(audio * vol, -0.98, 0.98).astype(np.float32)
                if src_sr > 0 and out_sr > 0 and out_sr != src_sr:
                    g = gcd(src_sr, out_sr)
                    sig = np.clip(_resample_pcm_1d(sig, out_sr // g, src_sr // g), -0.98, 0.98).astype(np.float32)
                stream.write(np.column_stack([sig, sig]))
                stream.write(np.zeros((int(out_sr * 0.15), 2), dtype=np.float32))
            finally:
                self._close_pa_stream(stream)
            self.log(f"📢 [수동 트리거 송출 완료] '{trig_lbl}' @ {out_sr}Hz (볼륨 {int(vol * 100)}%)")
        except Exception as exc:
            self.log(f"[트리거 송출 오류] {exc}")

    def trigger_manual_nudge_async(self) -> None:
        if not self.running:
            self.refresh_audio_devices(reinit_portaudio=True, log_info=False)
        self.save_settings_ui(silent=True)
        if self.running:
            self.watchdog.record_manual_nudge(time.monotonic())
            try:
                self.trigger_play_queue.put_nowait("nudge_manual")
                self.log("💬 [수동 선제 발화] 보조 스피커로 대화 리드 트리거를 송출합니다!")
            except queue.Full:
                pass
        else:
            threading.Thread(target=self._play_trigger_oneshot, args=("nudge_manual",), daemon=True).start()

    def _resolve_saved_voice_id_with_overrides(
        self,
        cid: str,
        *,
        reply_lang: str,
        overrides: dict[str, Any] | None = None,
        allow_jp_fallback: bool = False,
    ) -> str:
        if isinstance(overrides, dict):
            key_primary = "saved_voices_kr_override" if reply_lang == "ko" else "saved_voices_override"
            ov_map = overrides.get(key_primary)
            if isinstance(ov_map, dict) and cid in ov_map:
                ov_val = extract_model_id(ov_map.get(cid, ""))
                if ov_val or not allow_jp_fallback:
                    return ov_val
            if allow_jp_fallback and reply_lang == "ko":
                ov_jp = overrides.get("saved_voices_override")
                if isinstance(ov_jp, dict) and cid in ov_jp:
                    ov_jp_val = extract_model_id(ov_jp.get(cid, ""))
                    if ov_jp_val:
                        return ov_jp_val
        return self._get_saved_voice_id(cid, reply_lang=reply_lang, allow_jp_fallback=allow_jp_fallback)

    def test_aru_tts_async(self, *, overrides: dict[str, Any] | None = None) -> None:
        pipeline_active = self._is_audio_pipeline_active()
        if not pipeline_active:
            self.refresh_audio_devices(reinit_portaudio=True, log_info=False)
        if overrides is None:
            self.save_settings_ui(silent=True)
        if not self._has_fish_tts_credentials(overrides=overrides):
            messagebox.showwarning(
                "Fish Audio 인증 필요",
                "먼저 ⚙️ 설정 창에서 Fish Audio API Key를 입력하거나 공식 MCP 웹 크레딧(OAuth)에 로그인해 주세요!",
            )
            return
        c = self.current_char
        persona = c.get("persona") or {}
        if isinstance(overrides, dict) and "reply_language" in overrides:
            rlang = "ko" if str(overrides.get("reply_language") or "").strip().lower() == "ko" else "ja"
        else:
            rlang = self._get_reply_language()
        if rlang == "ko":
            ko_prof = extract_ko_speech_profile(c)
            user_title = str(ko_prof.get("sensei_address_kr") or c.get("user_title") or "선생님").split("(", 1)[0].split("/", 1)[0].strip() or "선생님"
            is_casual = str(ko_prof.get("polarity") or "") == "banmal"
            kr_samples = [str(x).strip() for x in (ko_prof.get("sample_lines_kr") or []) if str(x).strip()]
            sample_line = (
                str(persona.get("sample_tts_line_kr") or "").strip()
                or (kr_samples[0] if kr_samples else "")
                or (
                    f"{user_title}, 기다리고 있었어! 오늘도 나랑 즐겁게 얘기하자!"
                    if is_casual
                    else f"{user_title}, 기다리고 있었어요! 오늘도 잘 부탁드려요!"
                )
            )
        else:
            sample_line = (
                persona.get("sample_tts_line_jp")
                or (persona.get("verbatim_reference_quotes_jp") or [""])[0]
                or "先生、今日もよろしくお願いしますね！"
            )
        if pipeline_active:
            with self._playback_lock:
                cur_gen = self.playback_gen_id
                if not self._barge_in_ducking:
                    self.stop_playback_flag.clear()
            self.tts_queue.put((0, sample_line, time.time(), 0.12, True, None, "", cur_gen, c, "", False, overrides))
        else:
            threading.Thread(
                target=self._synthesize_and_play_oneshot,
                args=(sample_line,),
                kwargs={"overrides": overrides},
                daemon=True,
            ).start()

    def test_alt_voice_tts_async(self, alt_key: str, *, overrides: dict[str, Any] | None = None) -> None:
        """Play a sample line using an alt voice persona (e.g. Kisaki's `kiki` mode) right from Settings."""
        pipeline_active = self._is_audio_pipeline_active()
        if not pipeline_active:
            self.refresh_audio_devices(reinit_portaudio=True, log_info=False)
        if overrides is None:
            self.save_settings_ui(silent=True)
        if not self._has_fish_tts_credentials(overrides=overrides):
            messagebox.showwarning(
                "Fish Audio 인증 필요",
                "먼저 ⚙️ 설정 창에서 Fish Audio API Key를 입력하거나 공식 MCP 웹 크레딧(OAuth)에 로그인해 주세요!",
            )
            return
        c = self.current_char
        alts = c.get("alt_voice_personas") if isinstance(c, dict) else None
        spec = (alts or {}).get(alt_key) if isinstance(alts, dict) else None
        if not isinstance(spec, dict):
            return
        if isinstance(overrides, dict) and "reply_language" in overrides:
            rlang = "ko" if str(overrides.get("reply_language") or "").strip().lower() == "ko" else "ja"
        else:
            rlang = self._get_reply_language()
        if rlang == "ko":
            sample_line = str(spec.get("sample_tts_line_kr") or "안녕하세요, 선생님! 키키예요!")
        else:
            sample_line = str(spec.get("sample_tts_line_jp") or "先生こんにちは！キキです！")
        tagged = f"[VOICE:{alt_key}] {sample_line}"
        if pipeline_active:
            with self._playback_lock:
                cur_gen = self.playback_gen_id
                if not self._barge_in_ducking:
                    self.stop_playback_flag.clear()
            self.tts_queue.put((0, sample_line, time.time(), 0.12, True, None, alt_key, cur_gen, c, "", False, overrides))
        else:
            threading.Thread(
                target=self._synthesize_and_play_oneshot,
                args=(tagged,),
                kwargs={"overrides": overrides},
                daemon=True,
            ).start()

    def _build_fish_request(
        self,
        text: str,
        latency_mode: str = "balanced",
        clause_rms: float = 0.0,
        voice_persona_key: str = "",
        char_override: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
        reading_style_override: dict[str, Any] | None = None,
    ) -> tuple[dict[str, str], bytes, str, dict[str, Any]]:
        ov = overrides if isinstance(overrides, dict) else None
        api_key = (
            str(ov.get("fish_api_key", "") or "").strip()
            if (ov is not None and "fish_api_key" in ov)
            else str(self.cfg.get("fish_api_key", "") or "").strip()
        )
        base_char = char_override if isinstance(char_override, dict) else self.current_char
        base_cid = str(base_char.get("id") or self.current_char_id)
        is_current_char = base_cid == self.current_char_id
        if ov is not None and "reply_language" in ov:
            rlang = "ko" if str(ov.get("reply_language") or "").strip().lower() == "ko" else "ja"
            v_lang = "KR" if rlang == "ko" else "JP"
        else:
            rlang = self._get_reply_language()
            v_lang = self._voice_lang_code()

        # Resolve sentence-level alt voice switching (e.g. Kisaki <-> Kiki via `[VOICE:kiki]` or smart fallback)
        det_vkey, clean_input_text = resolve_sentence_voice_persona(base_char, text)
        eff_vkey = (voice_persona_key or det_vkey or "").strip().lower()
        alt_char = build_alt_voice_char_data(base_char, eff_vkey) if eff_vkey else None
        c = alt_char if alt_char is not None else base_char
        cid = str(c.get("id") or base_cid)
        alt_spec = ((base_char.get("alt_voice_personas") or {}).get(eff_vkey) or {}) if alt_char is not None else {}
        voice_persona_label = str(alt_spec.get("label_kr") or eff_vkey).split("(")[0].strip() if alt_char is not None else ""
        cfg_ref_raw = (
            ov.get("fish_reference_id", "")
            if (ov is not None and "fish_reference_id" in ov)
            else self.cfg.get("fish_reference_id", "")
        )

        if alt_char is not None:
            ref_id = self._resolve_saved_voice_id_with_overrides(cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=False)
            if not ref_id and rlang == "ko":
                # Prefer local KR Zero-Shot pure alt WAV if available; else fall back to alt JP model
                alt_comb_kr, alt_sdir_kr = self._char_ref_paths(cid, lang="KR")
                has_local_kr = alt_comb_kr.exists() or (alt_sdir_kr.exists() and any(alt_sdir_kr.glob("*.wav")))
                if not has_local_kr:
                    alt_jp_id = self._resolve_saved_voice_id_with_overrides(cid, reply_lang="ja", overrides=ov, allow_jp_fallback=False)
                    if alt_jp_id:
                        ref_id = alt_jp_id
        else:
            ref_id = (
                extract_model_id(cfg_ref_raw)
                if is_current_char
                else self._resolve_saved_voice_id_with_overrides(cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=False)
            )
            if not ref_id and rlang == "ko":
                kr_saved = self._resolve_saved_voice_id_with_overrides(cid, reply_lang="ko", overrides=ov, allow_jp_fallback=False)
                if kr_saved:
                    ref_id = kr_saved
                else:
                    jp_fallback = self._resolve_saved_voice_id_with_overrides(cid, reply_lang="ja", overrides=ov, allow_jp_fallback=False)
                    if jp_fallback:
                        ref_id = jp_fallback
                        if cid not in self._kr_fallback_warned:
                            self._kr_fallback_warned.add(cid)
                            self.log(
                                f"💡 [한국어 보이스 안내] '{c.get('name_kr', cid)}' 한국어 전용 모델이 아직 없어 기존 일본어 모델로 한국어를 발화합니다. "
                                "한국어 성우 더빙 원음을 쓰려면 [⚙️ 설정 → 1단계 보이스 자동 생성]을 눌러주세요!"
                            )
        raw_hdr = ov.get("fish_model_header", self.cfg.get("fish_model_header", "s3-pro-free")) if ov is not None else self.cfg.get("fish_model_header", "s3-pro-free")
        model_hdr = _safe_cfg_model_header(raw_hdr)
        auto_dir = bool(ov["auto_emotion_directing"]) if (ov is not None and "auto_emotion_directing" in ov) else bool(self._read_tk_var_safe("auto_emotion_var", self._live_auto_emotion))
        if ov is not None and "expression_boost_offset" in ov:
            boost_val = _safe_cfg_float(ov.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
        else:
            boost_lbl = str(self._read_tk_var_safe("boost_preset_var", self._live_boost_preset_lbl) or "")
            boost_val = _safe_cfg_float(BOOST_LABEL_TO_VAL.get(boost_lbl, self.cfg.get("expression_boost_offset", 0.0)), 0.0, -0.5, 0.5)
        if ov is not None and "persona_variant" in ov:
            p_var = str(ov.get("persona_variant") or "official")
        else:
            p_var_lbl = str(self._read_tk_var_safe("persona_variant_var", self._live_persona_variant_lbl) or "")
            p_var = PERSONA_LABEL_TO_CODE.get(p_var_lbl, str(self.cfg.get("persona_prompt_variant") or "official"))
        credit_saver_enabled = bool(ov["fish_credit_saver_mode"]) if (ov is not None and "fish_credit_saver_mode" in ov) else bool(self.cfg.get("fish_credit_saver_mode", True))
        hdr_low = str(model_hdr or "").strip().lower()
        api_credit_saver = credit_saver_enabled and not (
            hdr_low in ("s3-pro-free", "s2.1-pro-free") or hdr_low.endswith("-free")
        )
        use_custom_flag = bool(ov["use_custom_persona"]) if (ov is not None and "use_custom_persona" in ov) else bool(self.cfg.get("use_custom_persona", False))
        jp_coach_flag = bool(ov["jp_beginner_lover_mode"]) if (ov is not None and "jp_beginner_lover_mode" in ov) else bool(self.cfg.get("jp_beginner_lover_mode", False))

        use_custom_non_jp = use_custom_flag and not bool(_KANA_RE.search(clean_input_text))
        if use_custom_non_jp:
            clean_custom = _CUSTOM_MD_STRIP_RE.sub("", clean_input_text).strip()
            dir_info = {
                "clean_text": clean_custom,
                "tts_text": clean_custom,
                "s2_tag": "",
                "cue": "custom_persona",
                "archetype": "",
                "forbidden_s2_tags": [],
                "persona_variant": "custom",
                "speed": 1.00,
                "temperature": 0.72,
                "top_p": 0.78,
                "repetition_penalty": 1.12,
            }
        else:
            dir_info = direct_character_emotion_and_prosody(
                c,
                clean_input_text,
                clause_rms=clause_rms,
                auto_direct=auto_dir,
                boost_offset=boost_val,
                model_hdr=model_hdr,
                persona_variant=p_var,
                jp_beginner_coach=jp_coach_flag and (rlang == "ja"),
                credit_saver=api_credit_saver,
                trait_profile=get_character_trait_profile(getattr(self, "cfg", None), c.get("id")),
            )
        dir_info["voice_persona_key"] = eff_vkey if alt_char is not None else ""
        dir_info["voice_persona_label"] = voice_persona_label
        dir_info["voice_slot_id"] = cid
        dir_info["reference_id"] = ref_id
        dir_info["reply_lang"] = rlang
        dir_info["model_header"] = model_hdr
        dir_info.setdefault("persona_variant", p_var)
        dir_info.setdefault("speed", 1.00)
        if credit_saver_enabled:
            dir_info["mcp_tts_text"] = apply_credit_saver_to_tts_text(
                dir_info["tts_text"],
                cue=str(dir_info.get("cue") or ""),
                archetype=str(dir_info.get("archetype") or ""),
                forbidden=set(dir_info.get("forbidden_s2_tags") or ()),
            )
        else:
            dir_info["mcp_tts_text"] = dir_info["tts_text"]
        if isinstance(reading_style_override, dict):
            if "tts_text" in reading_style_override and str(reading_style_override["tts_text"] or "").strip():
                dir_info["tts_text"] = str(reading_style_override["tts_text"]).strip()
            if "s2_tag" in reading_style_override:
                dir_info["s2_tag"] = str(reading_style_override["s2_tag"] or "")
            if "temperature" in reading_style_override:
                dir_info["temperature"] = float(reading_style_override["temperature"])
            if "top_p" in reading_style_override:
                dir_info["top_p"] = float(reading_style_override["top_p"])
            if "repetition_penalty" in reading_style_override:
                dir_info["repetition_penalty"] = float(reading_style_override["repetition_penalty"])
            if "speed" in reading_style_override:
                dir_info["speed"] = float(reading_style_override["speed"])
            elif "speed_scale" in reading_style_override:
                dir_info["speed"] = float(dir_info.get("speed", 1.00) or 1.00) * float(reading_style_override["speed_scale"])
            dir_info["mcp_tts_text"] = dir_info["tts_text"]
        tts_text = str(dir_info.get("tts_text") or "").strip() or str(clean_input_text or text or "").strip()
        if isinstance(reading_style_override, dict) and (
            "speed" in reading_style_override or "speed_scale" in reading_style_override
        ):
            tts_speed = round(max(0.80, min(1.25, float(dir_info.get("speed", 1.00)))), 2)
        else:
            tts_speed = round(max(0.85, min(1.18, float(dir_info.get("speed", 1.00)))), 2)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "model": model_hdr,
        }
        chunk_len = 250 if latency_mode == "normal" else 200
        s3_payload_lang = rlang if (hdr_low.startswith("s3") and rlang in ("ja", "ko")) else ""
        if ref_id:
            headers["Content-Type"] = "application/json"
            payload_obj: dict[str, Any] = {
                "text": tts_text,
                "reference_id": ref_id,
                "format": "pcm",
                "sample_rate": FISH_PCM_SR,
                "chunk_length": chunk_len,
                "normalize": True,
                "latency": latency_mode,
                "temperature": dir_info["temperature"],
                "top_p": dir_info["top_p"],
                "repetition_penalty": dir_info["repetition_penalty"],
            }
            if s3_payload_lang:
                payload_obj["language"] = s3_payload_lang
            if abs(tts_speed - 1.0) >= 0.005:
                payload_obj["prosody"] = {"speed": tts_speed, "volume": 0.0}
            payload_bytes = json.dumps(
                payload_obj,
                ensure_ascii=False,
            ).encode("utf-8")
            mode_tag = f"ID:{ref_id[:8]}"
        else:
            comb_wav, samples_dir = self._char_ref_paths(cid, lang=v_lang)
            sample_wavs = sorted(samples_dir.glob("*.wav")) if samples_dir.exists() else []
            if not sample_wavs and not comb_wav.exists():
                ov_steam = str(ov.get("steam_game_dir", "") or "").strip() if ov is not None else ""
                eff_gdir = Path(ov_steam) if ov_steam else self._get_resolved_ba_game_dir()
                try:
                    res = build_character_fish_reference(c, lang=v_lang, game_dir=eff_gdir)
                    sample_wavs = res["sample_files"]
                    comb_wav = res["combined_wav"]
                except Exception:
                    if v_lang == "KR":
                        comb_wav, samples_dir = self._char_ref_paths(cid, lang="JP")
                        sample_wavs = sorted(samples_dir.glob("*.wav")) if samples_dir.exists() else []
                        if not sample_wavs and not comb_wav.exists():
                            try:
                                res = build_character_fish_reference(c, lang="JP", game_dir=eff_gdir)
                                sample_wavs = res["sample_files"]
                                comb_wav = res["combined_wav"]
                            except Exception:
                                if alt_char is None:
                                    raise
                    elif alt_char is None:
                        raise

            # Safety fallback for alt voice if neither alt model ID nor Steam alt WAV exists: fall back to base voice ID
            if alt_char is not None and not sample_wavs and not comb_wav.exists():
                base_ref_id = extract_model_id(cfg_ref_raw) or self._resolve_saved_voice_id_with_overrides(
                    base_cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=True
                )
                if base_ref_id:
                    dir_info["reference_id"] = base_ref_id
                    headers["Content-Type"] = "application/json"
                    fb_payload: dict[str, Any] = {
                        "text": tts_text,
                        "reference_id": base_ref_id,
                        "format": "pcm",
                        "sample_rate": FISH_PCM_SR,
                        "chunk_length": chunk_len,
                        "normalize": True,
                        "latency": latency_mode,
                        "temperature": dir_info["temperature"],
                        "top_p": dir_info["top_p"],
                        "repetition_penalty": dir_info["repetition_penalty"],
                    }
                    if s3_payload_lang:
                        fb_payload["language"] = s3_payload_lang
                    if abs(tts_speed - 1.0) >= 0.005:
                        fb_payload["prosody"] = {"speed": tts_speed, "volume": 0.0}
                    payload_bytes = json.dumps(
                        fb_payload,
                        ensure_ascii=False,
                    ).encode("utf-8")
                    return headers, payload_bytes, f"ID:{base_ref_id[:8]}(base-fb)", dir_info

            transcript_map: dict[str, str] = {}
            tr_json = samples_dir / "transcripts.json"
            if tr_json.exists():
                try:
                    transcript_map = json.loads(tr_json.read_text(encoding="utf-8"))
                except Exception:
                    transcript_map = {}

            # Send up to 3 cleanest studio clips (~15-22s total) with verbatim transcripts if available;
            # otherwise fall back to the stitched studio reference WAV (far more stable than 1 short 5s clip).
            ref_wavs = sample_wavs[:3] if sample_wavs else ([comb_wav] if comb_wav.exists() else [])
            references_payload = []
            for ref_wav in ref_wavs:
                if ref_wav.is_symlink() or not ref_wav.is_file():
                    continue
                st_wav = ref_wav.stat()
                if st_wav.st_size > MAX_ZEROSHOT_WAV_BYTES:
                    continue
                ref_key = str(ref_wav)
                ref_mtime = int(st_wav.st_mtime_ns)
                with self._zero_shot_cache_lock:
                    cached_wav = self._zero_shot_wav_cache.get(ref_key)
                if cached_wav is not None and cached_wav[0] == ref_mtime:
                    wav_bytes = cached_wav[1]
                else:
                    wav_bytes = ref_wav.read_bytes()
                    with self._zero_shot_cache_lock:
                        if len(self._zero_shot_wav_cache) >= 16:
                            self._zero_shot_wav_cache.clear()
                        self._zero_shot_wav_cache[ref_key] = (ref_mtime, wav_bytes)
                ref_txt = str(transcript_map.get(ref_wav.name) or transcript_map.get(ref_wav.stem) or "").strip()
                references_payload.append({"audio": wav_bytes, "text": ref_txt})

            if not references_payload:
                raise RuntimeError(f"Zero-Shot 참조 음성 WAV를 찾을 수 없습니다 ({cid}/{v_lang}).")

            headers["Content-Type"] = "application/msgpack"
            zs_payload: dict[str, Any] = {
                "text": tts_text,
                "references": references_payload,
                "format": "pcm",
                "sample_rate": FISH_PCM_SR,
                "chunk_length": chunk_len,
                "normalize": True,
                "latency": latency_mode,
                "temperature": dir_info["temperature"],
                "top_p": dir_info["top_p"],
                "repetition_penalty": dir_info["repetition_penalty"],
            }
            if s3_payload_lang:
                zs_payload["language"] = s3_payload_lang
            if abs(tts_speed - 1.0) >= 0.005:
                zs_payload["prosody"] = {"speed": tts_speed, "volume": 0.0}
            payload_bytes = msgpack.packb(
                zs_payload,
                use_bin_type=True,
            )
            mode_tag = f"Zero-Shot({len(references_payload)}clip)"
        return headers, payload_bytes, mode_tag, dir_info

    def _build_mcp_tts_context(
        self,
        text: str,
        clause_rms: float = 0.0,
        voice_persona_key: str = "",
        char_override: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve character directing, Credit-Saver MCP text, and saved public `voice_id` without requiring Steam WAVs."""
        ov = overrides if isinstance(overrides, dict) else None
        base_char = char_override if isinstance(char_override, dict) else self.current_char
        base_cid = str(base_char.get("id") or self.current_char_id)
        is_current_char = base_cid == self.current_char_id
        if ov is not None and "reply_language" in ov:
            rlang = "ko" if str(ov.get("reply_language") or "").strip().lower() == "ko" else "ja"
        else:
            rlang = self._get_reply_language()

        det_vkey, clean_input_text = resolve_sentence_voice_persona(base_char, text)
        eff_vkey = (voice_persona_key or det_vkey or "").strip().lower()
        alt_char = build_alt_voice_char_data(base_char, eff_vkey) if eff_vkey else None
        c = alt_char if alt_char is not None else base_char
        cid = str(c.get("id") or base_cid)
        alt_spec = ((base_char.get("alt_voice_personas") or {}).get(eff_vkey) or {}) if alt_char is not None else {}
        voice_persona_label = str(alt_spec.get("label_kr") or eff_vkey).split("(")[0].strip() if alt_char is not None else ""
        cfg_ref_raw = (
            ov.get("fish_reference_id", "")
            if (ov is not None and "fish_reference_id" in ov)
            else self.cfg.get("fish_reference_id", "")
        )

        if alt_char is not None:
            ref_id = self._resolve_saved_voice_id_with_overrides(cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=(rlang == "ko"))
            if not ref_id:
                ref_id = (extract_model_id(cfg_ref_raw) if is_current_char else "") or self._resolve_saved_voice_id_with_overrides(
                    base_cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=True
                )
        else:
            ref_id = extract_model_id(cfg_ref_raw) if is_current_char else ""
            if not ref_id:
                ref_id = self._resolve_saved_voice_id_with_overrides(cid, reply_lang=rlang, overrides=ov, allow_jp_fallback=(rlang == "ko"))

        raw_hdr = ov.get("fish_model_header", self.cfg.get("fish_model_header", "s3-pro-free")) if ov is not None else self.cfg.get("fish_model_header", "s3-pro-free")
        model_hdr = _safe_cfg_model_header(raw_hdr)
        auto_dir = bool(ov["auto_emotion_directing"]) if (ov is not None and "auto_emotion_directing" in ov) else bool(self._read_tk_var_safe("auto_emotion_var", self._live_auto_emotion))
        if ov is not None and "expression_boost_offset" in ov:
            boost_val = _safe_cfg_float(ov.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
        else:
            boost_lbl = str(self._read_tk_var_safe("boost_preset_var", self._live_boost_preset_lbl) or "")
            boost_val = _safe_cfg_float(BOOST_LABEL_TO_VAL.get(boost_lbl, self.cfg.get("expression_boost_offset", 0.0)), 0.0, -0.5, 0.5)
        if ov is not None and "persona_variant" in ov:
            p_var = str(ov.get("persona_variant") or "official")
        else:
            p_var_lbl = str(self._read_tk_var_safe("persona_variant_var", self._live_persona_variant_lbl) or "")
            p_var = PERSONA_LABEL_TO_CODE.get(p_var_lbl, str(self.cfg.get("persona_prompt_variant") or "official"))
        credit_saver_enabled = bool(ov["fish_credit_saver_mode"]) if (ov is not None and "fish_credit_saver_mode" in ov) else bool(self.cfg.get("fish_credit_saver_mode", True))
        use_custom_flag = bool(ov["use_custom_persona"]) if (ov is not None and "use_custom_persona" in ov) else bool(self.cfg.get("use_custom_persona", False))
        jp_coach_flag = bool(ov["jp_beginner_lover_mode"]) if (ov is not None and "jp_beginner_lover_mode" in ov) else bool(self.cfg.get("jp_beginner_lover_mode", False))

        use_custom_non_jp = use_custom_flag and not bool(_KANA_RE.search(clean_input_text))
        if use_custom_non_jp:
            clean_custom = _CUSTOM_MD_STRIP_RE.sub("", clean_input_text).strip()
            dir_info = {
                "clean_text": clean_custom,
                "tts_text": clean_custom,
                "s2_tag": "",
                "cue": "custom_persona",
                "archetype": "",
                "forbidden_s2_tags": [],
                "persona_variant": "custom",
                "speed": 1.00,
                "temperature": 0.72,
                "top_p": 0.78,
                "repetition_penalty": 1.12,
            }
        else:
            dir_info = direct_character_emotion_and_prosody(
                c,
                clean_input_text,
                clause_rms=clause_rms,
                auto_direct=auto_dir,
                boost_offset=boost_val,
                model_hdr=model_hdr,
                persona_variant=p_var,
                jp_beginner_coach=jp_coach_flag and (rlang == "ja"),
                credit_saver=credit_saver_enabled,
                trait_profile=get_character_trait_profile(getattr(self, "cfg", None), c.get("id")),
            )
        dir_info["voice_persona_key"] = eff_vkey if alt_char is not None else ""
        dir_info["voice_persona_label"] = voice_persona_label
        dir_info["voice_slot_id"] = cid
        dir_info["reference_id"] = ref_id
        dir_info["reply_lang"] = rlang
        dir_info["model_header"] = model_hdr
        dir_info.setdefault("persona_variant", p_var)
        dir_info.setdefault("speed", 1.00)
        dir_info["mcp_tts_text"] = dir_info["tts_text"]
        return dir_info

    def _compute_tts_cache_key(self, dir_info: dict[str, Any], backend_tag: str, tts_text: str) -> str:
        cid = str(dir_info.get("voice_slot_id") or self.current_char_id or "default").strip()
        rlang = str(dir_info.get("reply_lang") or self._get_reply_language()).strip().lower()
        ref_id = str(dir_info.get("reference_id") or "default").strip().lower()
        pvar = str(dir_info.get("persona_variant") or "official").strip().lower()
        spd = float(dir_info.get("speed", 1.00) or 1.00)
        voice_slot = f"{rlang}:{ref_id}:{pvar}:{spd:.2f}"
        return TtsDiskCache.make_key(cid, voice_slot, backend_tag, tts_text)

    def _synthesize_via_mcp_cached(
        self,
        dir_info: dict[str, Any],
        *,
        cancel_check: Any,
        cache_enabled_override: bool | None = None,
    ) -> tuple[np.ndarray, int, bool, int] | None:
        """
        Check local `TtsDiskCache` first, otherwise synthesize via `FishMcpBackend` with Credit-Saver text.
        Returns `(mono_float32, sample_rate, from_cache, utf8_bytes)` or `None` on cancellation/error.
        """
        mcp_text = str(dir_info.get("mcp_tts_text") or dir_info.get("tts_text") or dir_info.get("clean_text") or "").strip()
        if not mcp_text:
            return None
        utf8_bytes = len(mcp_text.encode("utf-8"))
        cache_enabled = (
            bool(cache_enabled_override) and (getattr(self, "tts_cache", None) is not None)
            if cache_enabled_override is not None
            else self._is_tts_cache_enabled()
        )
        cache_key = self._compute_tts_cache_key(dir_info, "fish_mcp", mcp_text)

        if cache_enabled:
            try:
                hit = self.tts_cache.get_pcm(cache_key)
                if hit is not None:
                    return hit[0], hit[1], True, utf8_bytes
            except Exception:
                pass

        if cancel_check is not None and cancel_check():
            return None

        voice_id = str(dir_info.get("reference_id") or "").strip() or None
        rlang = str(dir_info.get("reply_lang") or self._get_reply_language()).strip().lower()
        try:
            pcm_f32, src_sr, raw_audio = self.fish_mcp_backend.synthesize_to_pcm(
                mcp_text,
                voice_id=voice_id,
                language=rlang,
                cancel_check=cancel_check,
            )
        except FishMcpAuthError as exc:
            self._last_mcp_tts_error_msg = (
                "🔑 Fish Audio 공식 MCP 인증이 만료되었거나 필요합니다. ⚙️ 설정 → 1단계에서 다시 로그인하거나 Fish API 키를 입력해 주세요."
            )
            if not self._fish_mcp_auth_warned:
                self._fish_mcp_auth_warned = True
                self.log(
                    f"🔑 [Fish MCP 인증 만료] 공식 MCP OAuth 로그인이 만료되었거나 필요합니다. "
                    f"⚙️ 설정 → 1단계에서 다시 로그인해 주세요. ({exc})"
                )
            else:
                self.log(f"[Fish MCP 인증 오류] {exc}")
            return None
        except FishMcpQuotaError as exc:
            self._last_mcp_tts_error_msg = (
                "💳 Fish Audio MCP 웹 크레딧 한도에 도달했습니다. ⚙️ 설정에서 잔액을 확인하거나 API 키·크레딧 절약 모드를 확인해 주세요."
            )
            if not self._fish_mcp_quota_warned:
                self._fish_mcp_quota_warned = True
                self.log(
                    f"💳 [Fish MCP 웹 크레딧 부족] 무료/패키지 웹 크레딧 한도에 도달했습니다. "
                    f"⚙️ 설정에서 잔액을 확인하거나 로컬 TTS 캐시·크레딧 절약 모드를 활용해 주세요. ({exc})"
                )
            else:
                self.log(f"[Fish MCP 크레딧 한도] {exc}")
            return None
        except FishMcpError as exc:
            self._last_mcp_tts_error_msg = f"⚠️ Fish Audio MCP 음성 합성 오류가 발생했습니다: {_redact_secrets(str(exc), extra_secrets=self._active_secret_values())[:140]}"
            if cancel_check is None or not cancel_check():
                self.log(f"[Fish MCP 합성 오류] {exc}")
            return None

        self._last_mcp_tts_error_msg = ""

        if cancel_check is not None and cancel_check():
            return None

        if cache_enabled:
            try:
                if raw_audio:
                    self.tts_cache.put_audio_bytes(cache_key, raw_audio, ext="auto")
                else:
                    self.tts_cache.put_pcm(cache_key, pcm_f32, src_sr)
            except Exception:
                pass

        return pcm_f32, src_sr, False, utf8_bytes

    def _get_tts_active_rms(self, char_id: str, lang: str) -> float:
        key = f"{str(char_id or '').strip()}::{normalize_signature_lang(lang)}"
        lock = getattr(self, "_last_tts_active_rms_lock", None)
        table = getattr(self, "_last_tts_active_rms_by_voice", None)
        if lock is None or not isinstance(table, dict):
            return DEFAULT_TTS_ACTIVE_RMS
        with lock:
            val = table.get(key)
        if val is None or (not np.isfinite(val)) or val <= 0.01:
            return DEFAULT_TTS_ACTIVE_RMS
        return float(val)

    def _record_tts_active_rms(self, char_id: str, lang: str, pcm_f32: np.ndarray) -> None:
        cid = str(char_id or "").strip()
        nlang = normalize_signature_lang(lang)
        if not cid or not has_signature_specs(cid, nlang):
            return
        rms = measure_active_speech_rms(pcm_f32)
        if (not np.isfinite(rms)) or rms < 0.02 or rms > 0.65:
            return
        key = f"{cid}::{nlang}"
        lock = getattr(self, "_last_tts_active_rms_lock", None)
        table = getattr(self, "_last_tts_active_rms_by_voice", None)
        if lock is None or not isinstance(table, dict):
            return
        with lock:
            prev = table.get(key)
            table[key] = float(0.60 * rms + 0.40 * prev) if prev is not None else float(rms)

    def _resolve_signature_segments(
        self,
        char_data: dict[str, Any],
        text: str,
        *,
        voice_persona_key: str = "",
        overrides: dict[str, Any] | None = None,
    ) -> tuple[str, str, list[ClauseSegment], str]:
        """
        Resolve `(sig_char_id, sig_lang, segments, voice_prefix_tag)` for hybrid original signature playback.
        Returns `segments` with 0 `"sig"` items (fast O(1) path) whenever no local signature clip applies.
        """
        ov = overrides if isinstance(overrides, dict) else None
        det_vkey, stripped_text = resolve_sentence_voice_persona(char_data, text)
        eff_vkey = (voice_persona_key or det_vkey or "").strip().lower()
        alt_char = build_alt_voice_char_data(char_data, eff_vkey) if eff_vkey else None
        eff_char = alt_char if alt_char is not None else char_data
        cid = str(eff_char.get("id") or self.current_char_id).strip()
        vprefix = f"[VOICE:{eff_vkey}] " if eff_vkey else ""

        if ov is not None and "reply_language" in ov:
            rlang = "ko" if str(ov.get("reply_language") or "").strip().lower() == "ko" else "ja"
        else:
            rlang = self._get_reply_language()
        # Honor actual script when text clearly contains Hangul without Kana (or Kana without Hangul)
        if _HANGUL_RE.search(stripped_text) and not _KANA_RE.search(stripped_text):
            sig_lang = "KR"
        elif _KANA_RE.search(stripped_text) and not _HANGUL_RE.search(stripped_text):
            sig_lang = "JP"
        else:
            sig_lang = "KR" if rlang == "ko" else "JP"

        if not has_signature_specs(cid, sig_lang):
            return cid, sig_lang, [ClauseSegment(kind="tts", text=stripped_text)], vprefix

        splice_enabled = (
            bool(ov.get("signature_studio_splice_enabled"))
            if (ov is not None and "signature_studio_splice_enabled" in ov)
            else bool(self.cfg.get("signature_studio_splice_enabled", False))
        )
        if not splice_enabled:
            return cid, sig_lang, [ClauseSegment(kind="tts", text=stripped_text)], vprefix

        mgr = getattr(self, "signature_clip_manager", None)
        if mgr is None:
            return cid, sig_lang, [ClauseSegment(kind="tts", text=stripped_text)], vprefix

        ov_steam = str(ov.get("steam_game_dir", "") or "").strip() if ov is not None else ""
        avail = mgr.get_available_clip_keys(cid, sig_lang, steam_dir_override=ov_steam or None)
        if not avail:
            return cid, sig_lang, [ClauseSegment(kind="tts", text=stripped_text)], vprefix

        segs = split_clause_with_signature_clips(cid, sig_lang, stripped_text, available_clip_keys=avail)
        return cid, sig_lang, segs, vprefix

    def _emit_mono_pcm_to_clause_queue(
        self,
        mono_f32: np.ndarray,
        src_sr: int,
        *,
        my_gen: int,
        play_sr: int,
        vol: float,
        clause_pcm_q: queue.Queue[Any],
        sub_bundle: Any,
        log_line: str,
        trailing_silence_sec: float = 0.025,
    ) -> None:
        """Feed `(mono_float32, src_sr)` through StreamingPolyphaseResampler -> 4ms micro-fade -> clip -> stereo -> clause_pcm_q."""
        if (not self._is_audio_pipeline_active()) or my_gen != self.playback_gen_id or self.stop_playback_flag.is_set():
            return
        arr = np.asarray(mono_f32, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if arr.size == 0:
            return

        if log_line:
            self.log(log_line)
        if sub_bundle is not None:
            clause_pcm_q.put(sub_bundle)

        need_resample = int(src_sr) != int(play_sr)
        resampler = StreamingPolyphaseResampler(int(src_sr), int(play_sr)) if need_resample else None
        fade_tail_n = max(4, int(play_sr * 0.004))
        tail_hold = np.empty(0, dtype=np.float32)
        first_emitted = True
        scale = np.float32(vol)
        step = 2048

        for offset in range(0, arr.size, step):
            if (not self._is_audio_pipeline_active()) or my_gen != self.playback_gen_id or self.stop_playback_flag.is_set():
                return
            audio_f32 = arr[offset : offset + step].astype(np.float32, copy=True)
            audio_f32 *= scale
            if resampler is not None:
                audio_f32 = resampler.process(audio_f32)
                if audio_f32.size == 0:
                    continue
            else:
                if tail_hold.size:
                    audio_f32 = np.concatenate([tail_hold, audio_f32])
                if audio_f32.size <= fade_tail_n:
                    tail_hold = audio_f32
                    continue
                tail_hold = audio_f32[-fade_tail_n:]
                audio_f32 = audio_f32[:-fade_tail_n]
            if first_emitted:
                audio_f32 = _apply_micro_fade_1d(audio_f32, play_sr, fade_in=True, fade_ms=4.0)
                first_emitted = False
            audio_f32 = soft_limit_pcm_f32(audio_f32)
            clause_pcm_q.put((int(play_sr), _mono_to_stereo(audio_f32)))

        if self._is_audio_pipeline_active() and my_gen == self.playback_gen_id and not self.stop_playback_flag.is_set():
            tail_f32 = resampler.flush() if resampler is not None else tail_hold
            if tail_f32.size > 0:
                tail_f32 = _apply_micro_fade_1d(
                    tail_f32, play_sr, fade_in=first_emitted, fade_out=True, fade_ms=4.0
                )
                tail_f32 = soft_limit_pcm_f32(tail_f32)
                clause_pcm_q.put((int(play_sr), _mono_to_stereo(tail_f32)))
            if trailing_silence_sec > 0.0:
                clause_pcm_q.put((int(play_sr), np.zeros((int(play_sr * trailing_silence_sec), 2), dtype=np.float32)))

    def _write_mono_pcm_to_oneshot_stream(
        self,
        mono_f32: np.ndarray,
        src_sr: int,
        *,
        stream: sd.OutputStream,
        play_sr: int,
        vol: float,
        sub_bundle: Any,
        log_line: str,
        trailing_silence_sec: float = 0.12,
    ) -> None:
        """Play `(mono_float32, src_sr)` through StreamingPolyphaseResampler -> 4ms micro-fade -> clip -> stereo OutputStream."""
        if self.stop_playback_flag.is_set():
            return
        arr = np.asarray(mono_f32, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if arr.size == 0:
            return

        if log_line:
            self.log(log_line)
        if sub_bundle is not None:
            self._schedule_subtitle_from_playback(sub_bundle)

        need_resample = int(src_sr) != int(play_sr)
        resampler = StreamingPolyphaseResampler(int(src_sr), int(play_sr)) if need_resample else None
        fade_tail_n = max(4, int(play_sr * 0.004))
        tail_hold = np.empty(0, dtype=np.float32)
        first_emitted = True
        scale = np.float32(vol)
        step = 2048

        for offset in range(0, arr.size, step):
            if self.stop_playback_flag.is_set():
                return
            audio_f32 = arr[offset : offset + step].astype(np.float32, copy=True)
            audio_f32 *= scale
            if resampler is not None:
                audio_f32 = resampler.process(audio_f32)
                if audio_f32.size == 0:
                    continue
            else:
                if tail_hold.size:
                    audio_f32 = np.concatenate([tail_hold, audio_f32])
                if audio_f32.size <= fade_tail_n:
                    tail_hold = audio_f32
                    continue
                tail_hold = audio_f32[-fade_tail_n:]
                audio_f32 = audio_f32[:-fade_tail_n]
            if first_emitted:
                audio_f32 = _apply_micro_fade_1d(audio_f32, play_sr, fade_in=True, fade_ms=4.0)
                first_emitted = False
            audio_f32 = soft_limit_pcm_f32(audio_f32)
            stream.write(_mono_to_stereo(audio_f32))

        if not self.stop_playback_flag.is_set():
            tail_f32 = resampler.flush() if resampler is not None else tail_hold
            if tail_f32.size > 0:
                tail_f32 = _apply_micro_fade_1d(
                    tail_f32, play_sr, fade_in=first_emitted, fade_out=True, fade_ms=4.0
                )
                tail_f32 = soft_limit_pcm_f32(tail_f32)
                stream.write(_mono_to_stereo(tail_f32))
            if trailing_silence_sec > 0.0:
                stream.write(np.zeros((int(play_sr * trailing_silence_sec), 2), dtype=np.float32))

    def _open_stereo_output_stream(self, *, out_lbl_override: str | None = None) -> tuple[sd.OutputStream, int, bool]:
        out_lbl = str(out_lbl_override or "").strip() or str(self._read_tk_var_safe("out_choice_var", self._live_out_choice) or "")
        return self._open_device_stereo_stream(out_lbl, preferred_sr=FISH_PCM_SR, blocksize=512)

    def _build_colab_s2pro_tts_context(
        self,
        text: str,
        clause_rms: float = 0.0,
        voice_persona_key: str = "",
        char_override: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve rich S2-Pro emotion directing + character studio reference slot (credit_saver=False since Colab is free/unlimited!)."""
        ov = overrides if isinstance(overrides, dict) else None
        base_char = char_override if isinstance(char_override, dict) else self.current_char
        base_cid = str(base_char.get("id") or self.current_char_id)
        if ov is not None and "reply_language" in ov:
            rlang = "ko" if str(ov.get("reply_language") or "").strip().lower() == "ko" else "ja"
        else:
            rlang = self._get_reply_language()

        det_vkey, clean_input_text = resolve_sentence_voice_persona(base_char, text)
        eff_vkey = (voice_persona_key or det_vkey or "").strip().lower()
        alt_char = build_alt_voice_char_data(base_char, eff_vkey) if eff_vkey else None
        c = alt_char if alt_char is not None else base_char
        cid = str(c.get("id") or base_cid)
        alt_spec = ((base_char.get("alt_voice_personas") or {}).get(eff_vkey) or {}) if alt_char is not None else {}
        voice_persona_label = str(alt_spec.get("label_kr") or eff_vkey).split("(")[0].strip() if alt_char is not None else ""

        auto_dir = bool(ov["auto_emotion_directing"]) if (ov is not None and "auto_emotion_directing" in ov) else bool(self._read_tk_var_safe("auto_emotion_var", self._live_auto_emotion))
        if ov is not None and "expression_boost_offset" in ov:
            boost_val = _safe_cfg_float(ov.get("expression_boost_offset", 0.0), 0.0, -0.5, 0.5)
        else:
            boost_lbl = str(self._read_tk_var_safe("boost_preset_var", self._live_boost_preset_lbl) or "")
            boost_val = _safe_cfg_float(BOOST_LABEL_TO_VAL.get(boost_lbl, self.cfg.get("expression_boost_offset", 0.0)), 0.0, -0.5, 0.5)
        if ov is not None and "persona_variant" in ov:
            p_var = str(ov.get("persona_variant") or "official")
        else:
            p_var_lbl = str(self._read_tk_var_safe("persona_variant_var", self._live_persona_variant_lbl) or "")
            p_var = PERSONA_LABEL_TO_CODE.get(p_var_lbl, str(self.cfg.get("persona_prompt_variant") or "official"))
        use_custom_flag = bool(ov["use_custom_persona"]) if (ov is not None and "use_custom_persona" in ov) else bool(self.cfg.get("use_custom_persona", False))
        jp_coach_flag = bool(ov["jp_beginner_lover_mode"]) if (ov is not None and "jp_beginner_lover_mode" in ov) else bool(self.cfg.get("jp_beginner_lover_mode", False))
        use_custom_non_jp = use_custom_flag and not bool(_KANA_RE.search(clean_input_text))

        if use_custom_non_jp:
            clean_custom = _CUSTOM_MD_STRIP_RE.sub("", clean_input_text).strip()
            dir_info: dict[str, Any] = {
                "clean_text": clean_custom,
                "tts_text": clean_custom,
                "s2_tag": "",
                "cue": "custom_persona",
                "archetype": "",
                "forbidden_s2_tags": [],
                "persona_variant": "custom",
                "speed": 1.00,
                "temperature": 0.72,
                "top_p": 0.78,
                "repetition_penalty": 1.12,
            }
        else:
            dir_info = direct_character_emotion_and_prosody(
                c,
                clean_input_text,
                clause_rms=clause_rms,
                auto_direct=auto_dir,
                boost_offset=boost_val,
                model_hdr="s2-pro",
                persona_variant=p_var,
                jp_beginner_coach=jp_coach_flag and (rlang == "ja"),
                credit_saver=False,
                trait_profile=get_character_trait_profile(getattr(self, "cfg", None), c.get("id")),
            )
        # Sanitize tags & sampling params strictly for open-source S2-Pro weights
        # (prevents Japanese prose panic tags / [excited] / temp>=0.85 from causing cracked shrieks)
        safe_tts, safe_tag, safe_temp, safe_top_p, safe_rep_pen = _br_attr("sanitize_s2pro_open_weights_directing")(
            str(dir_info.get("tts_text") or dir_info.get("clean_text") or ""),
            cue=str(dir_info.get("cue") or ""),
            auto_direct=auto_dir and (not use_custom_non_jp),
            temperature=float(dir_info.get("temperature", 0.72)),
            top_p=float(dir_info.get("top_p", 0.78)),
            repetition_penalty=float(dir_info.get("repetition_penalty", 1.12)),
            forbidden_tags=dir_info.get("forbidden_s2_tags") or (),
        )
        dir_info["tts_text"] = safe_tts
        dir_info["s2_tag"] = safe_tag
        dir_info["temperature"] = safe_temp
        dir_info["top_p"] = safe_top_p
        dir_info["repetition_penalty"] = safe_rep_pen

        dir_info["voice_persona_key"] = eff_vkey if alt_char is not None else ""
        dir_info["voice_persona_label"] = voice_persona_label
        dir_info["voice_slot_id"] = cid
        dir_info["char_obj"] = c
        dir_info["reference_id"] = f"ba_{cid}_{'KR' if rlang == 'ko' else 'JP'}"
        dir_info["reply_lang"] = rlang
        dir_info["model_header"] = "colab-s2-pro"
        dir_info.setdefault("persona_variant", p_var)
        dir_info.setdefault("speed", 1.00)
        return dir_info

    def _get_colab_s2pro_backend(self) -> Any:
        return getattr(self, "colab_s2pro", None) or getattr(self, "colab_s2pro_backend", None)

    @staticmethod
    def _filter_supported_kwargs(fn: Any, extra_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Return subset of `extra_kwargs` accepted by `fn` (keeps compatibility with legacy/mock backends)."""
        if not extra_kwargs:
            return {}
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return dict(extra_kwargs)
            return {k: v for k, v in extra_kwargs.items() if k in params}
        except (TypeError, ValueError):
            return {}

    def _ensure_colab_s2pro_char_ref(
        self,
        char_data: dict[str, Any] | None = None,
        reply_lang: str | None = None,
        *,
        backend_override: Any | None = None,
        quality_mode: str | None = None,
    ) -> str:
        """Ensure a character's studio reference WAV+transcript is registered on Colab S2-Pro."""
        backend = backend_override if backend_override is not None else self._get_colab_s2pro_backend()
        if backend is None:
            raise _br_attr("ColabS2ProUnavailableError", _NoColabError)("Colab S2-Pro 백엔드가 초기화되지 않았습니다.")
        target_char = char_data if isinstance(char_data, dict) else self.current_char
        cid = str((target_char.get("id") if isinstance(target_char, dict) else None) or self.current_char_id or "").strip()
        if not cid:
            raise _br_attr("ColabS2ProError", _NoColabError)("대상 캐릭터 ID를 확인할 수 없습니다.")
        raw_lang = str(reply_lang if reply_lang is not None else self._get_reply_language()).strip().lower()
        eff_lang = "ko" if raw_lang in ("ko", "kr", "korean") else "ja"
        ensure_fn = getattr(backend, "ensure_character_reference", None)
        if not callable(ensure_fn):
            raise _br_attr("ColabS2ProUnavailableError", _NoColabError)("Colab S2-Pro 참조 음성 등록 기능을 사용할 수 없습니다.")
        opt_kw = (
            self._filter_supported_kwargs(ensure_fn, {"quality_mode": quality_mode})
            if quality_mode
            else {}
        )
        return str(
            ensure_fn(
                cid,
                eff_lang,
                char_data=target_char if isinstance(target_char, dict) else None,
                **opt_kw,
            )
        )

    def _ensure_colab_s2pro_char_ref_for_char(
        self,
        char_data: dict[str, Any],
        reply_lang: str = "ja",
        *,
        backend_override: Any | None = None,
        quality_mode: str | None = None,
    ) -> str:
        """Ensure an explicit character's studio reference is registered on Colab without touching `current_char`."""
        return self._ensure_colab_s2pro_char_ref(
            char_data=char_data,
            reply_lang=reply_lang,
            backend_override=backend_override,
            quality_mode=quality_mode,
        )

    def _resolve_reading_language(self, text: str, reply_lang: str = "ja") -> str:
        """Resolve `"ja"` or `"ko"` for document reading (auto-detecting Hangul vs Kana/Kanji cleanly)."""
        raw = str(reply_lang or "auto").strip().lower()
        if raw in ("ko", "kr", "korean"):
            return "ko"
        if raw in ("ja", "jp", "japanese"):
            return "ja"
        sample = str(text or "")
        hangul_n = len(_HANGUL_RE.findall(sample))
        kana_n = len(_KANA_RE.findall(sample))
        if hangul_n > 0:
            if kana_n == 0 or hangul_n >= kana_n:
                return "ko"
            return "ja"
        if kana_n > 0 or _CJK_KANJI_RE.search(sample):
            return "ja"
        return self._get_reply_language()

    @staticmethod
    def _clamp_reading_speed(speed: float) -> float:
        try:
            val = float(speed)
            if not math.isfinite(val):
                val = 1.0
        except (TypeError, ValueError):
            val = 1.0
        return round(max(0.80, min(1.25, val)), 2)

    @staticmethod
    def _finalize_chunk_pcm_f32(raw_audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.95, neginf=-0.95).astype(np.float32, copy=False)
        return np.ascontiguousarray(soft_limit_pcm_f32(arr), dtype=np.float32)

    def _decode_streamed_audio_bytes(self, raw_bytes: bytes, *, default_sr: int = FISH_PCM_SR) -> tuple[np.ndarray, int]:
        if len(raw_bytes) < 2:
            return np.zeros(0, dtype=np.float32), int(default_sr)
        if raw_bytes[:4] == b"RIFF":
            pcm_f32, decoded_sr = decode_audio_bytes_to_pcm(raw_bytes)
            return self._finalize_chunk_pcm_f32(pcm_f32), int(decoded_sr or default_sr)
        even_len = len(raw_bytes) & ~1
        if even_len < 2:
            return np.zeros(0, dtype=np.float32), int(default_sr)
        pcm_f32 = np.frombuffer(raw_bytes[:even_len], dtype=np.int16).astype(np.float32) / np.float32(32768.0)
        return self._finalize_chunk_pcm_f32(pcm_f32), int(default_sr)

    @staticmethod
    def _wsola_time_stretch_f32(audio_f32: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
        """Pure-NumPy pitch-preserving WSOLA time-scale modification (fallback when FFmpeg is absent)."""
        arr = np.asarray(audio_f32, dtype=np.float32)
        n = int(arr.size)
        sr = max(8000, int(sample_rate or FISH_PCM_SR))
        spd = max(0.5, min(2.0, float(speed)))
        if n < 2048 or abs(spd - 1.0) < 0.02:
            return arr

        win_len = max(256, int(round(sr * 0.024)))
        if win_len % 2 != 0:
            win_len += 1
        hop_syn = win_len // 2
        if n <= win_len + hop_syn:
            return arr

        hop_ana = max(1, int(round(hop_syn * spd)))
        search_rad = max(16, min(hop_syn // 2, int(round(sr * 0.006))))
        window = np.hanning(win_len).astype(np.float32)

        est_out = max(win_len, int(round(n / spd)))
        n_frames = max(1, (est_out - win_len) // hop_syn + 2)
        buf_len = (n_frames + 1) * hop_syn + win_len
        out = np.zeros(buf_len, dtype=np.float32)
        norm = np.zeros(buf_len, dtype=np.float32)

        # First frame at position 0
        first_frame = arr[:win_len]
        out[:win_len] += first_frame * window
        norm[:win_len] += window
        prev_ana = 0

        for k in range(1, n_frames):
            syn_pos = k * hop_syn
            nom_ana = int(round(k * hop_syn * spd))
            if nom_ana + win_len > n:
                break

            # Natural continuation reference from previous selected analysis frame
            nat_pos = prev_ana + hop_syn
            best_ana = nom_ana
            if nat_pos + hop_syn <= n:
                ref_seg = arr[nat_pos : nat_pos + hop_syn]
                lo = max(0, nom_ana - search_rad)
                hi = min(n - win_len, nom_ana + search_rad)
                if hi > lo:
                    search_region = arr[lo : hi + hop_syn]
                    if search_region.size >= ref_seg.size:
                        corr = np.correlate(search_region, ref_seg, mode="valid")
                        if corr.size > 0:
                            best_ana = lo + int(np.argmax(corr))

            frame = arr[best_ana : best_ana + win_len]
            if frame.size < win_len:
                break
            out[syn_pos : syn_pos + win_len] += frame * window
            norm[syn_pos : syn_pos + win_len] += window
            prev_ana = best_ana

        valid_end = min(est_out, int(np.max(np.nonzero(norm > 1e-4)[0]) + 1) if np.any(norm > 1e-4) else est_out)
        if valid_end <= 0:
            return arr
        stretched = out[:valid_end] / np.maximum(norm[:valid_end], np.float32(1e-4))
        return np.ascontiguousarray(stretched, dtype=np.float32)

    @classmethod
    def _apply_pitch_preserving_tempo(
        cls,
        audio_f32: np.ndarray,
        sample_rate: int,
        speed: float,
    ) -> np.ndarray:
        """
        Apply pitch-preserving tempo adjustment when `abs(speed - 1.0) >= 0.02`.
        Prefers FFmpeg's studio `atempo` filter and falls back cleanly to pure-NumPy WSOLA.
        Skips sub-46ms buffers (`< 2048` samples) to avoid frame-edge distortion.
        """
        arr = np.asarray(audio_f32, dtype=np.float32)
        spd = max(0.80, min(1.25, float(speed if math.isfinite(float(speed)) else 1.0)))
        sr = max(8000, int(sample_rate or FISH_PCM_SR))
        if arr.size < 2048 or abs(spd - 1.0) < 0.02:
            return arr

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            for cand in (ROOT_DIR / "tools" / "ffmpeg.exe", ROOT_DIR / "ffmpeg.exe"):
                if cand.exists():
                    ffmpeg_bin = str(cand)
                    break

        if ffmpeg_bin:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "f32le",
                        "-ar",
                        str(sr),
                        "-ac",
                        "1",
                        "-i",
                        "pipe:0",
                        "-filter:a",
                        f"atempo={spd:.4f}",
                        "-f",
                        "f32le",
                        "-ar",
                        str(sr),
                        "-ac",
                        "1",
                        "pipe:1",
                    ],
                    input=np.ascontiguousarray(arr, dtype="<f4").tobytes(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=20.0,
                    creationflags=creationflags,
                )
                if proc.returncode == 0 and len(proc.stdout) >= 4:
                    aligned = len(proc.stdout) & ~3
                    out_arr = np.frombuffer(proc.stdout[:aligned], dtype="<f4").astype(np.float32, copy=True)
                    if out_arr.size > 0:
                        return cls._finalize_chunk_pcm_f32(out_arr)
            except Exception:
                pass

        return cls._finalize_chunk_pcm_f32(cls._wsola_time_stretch_f32(arr, sr, spd))

    def _synthesize_text_chunk_via_colab_s2pro(
        self,
        raw_text: str,
        *,
        target_char: dict[str, Any],
        eff_lang: str,
        reading_style: str,
        clamped_speed: float,
        cancel_check: Any,
        persona_variant: str | None = None,
    ) -> tuple[np.ndarray, int, str]:
        backend = self._get_colab_s2pro_backend()
        if backend is None or not bool(getattr(backend, "is_configured", lambda: False)()):
            raise _br_attr("ColabS2ProUnavailableError", _NoColabError)(
                "Colab S2-Pro 서버가 설정되어 있지 않습니다. ⚙️ 설정 → 1단계에서 Colab 서버 주소와 인증 토큰을 연결해 주세요.",
                error_kind="unconfigured",
                reconnectable=False,
                retryable=False,
            )
        if cancel_check():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Colab S2-Pro"

        # 1) Extract optional [VOICE:...] persona tag first, then parse & strip ALL [...] acting tags
        det_vkey, after_voice_tag = resolve_sentence_voice_persona(target_char, raw_text)
        spoken_text, inline_cues = _br_attr("parse_inline_acting_tags")(after_voice_tag)
        if not spoken_text.strip():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Colab S2-Pro"

        ov: dict[str, Any] = {
            "reply_language": eff_lang,
            "auto_emotion_directing": True,
            "use_custom_persona": False,
            "jp_beginner_lover_mode": False,
        }
        if persona_variant is not None and str(persona_variant).strip():
            ov["persona_variant"] = _br_attr("normalize_studio_persona_variant")(persona_variant)

        s2_dir = self._build_colab_s2pro_tts_context(
            spoken_text,
            clause_rms=0.12,
            voice_persona_key=det_vkey,
            char_override=target_char,
            overrides=ov,
        )
        slot_char = s2_dir.get("char_obj") if isinstance(s2_dir.get("char_obj"), dict) else target_char
        slot_cid = str(s2_dir.get("voice_slot_id") or target_char.get("id") or self.current_char_id or "Aru").strip()

        # 2) Resolve inline Korean acting cues + reading_style tonal offset WITHOUT turning off directing
        prosody = _br_attr("resolve_acting_prosody_for_engine")(
            inline_cues,
            char_data=slot_char,
            engine="colab_s2pro",
            reading_style=reading_style,
            base_temp=float(s2_dir.get("temperature", 0.72)),
            base_top_p=float(s2_dir.get("top_p", 0.78)),
            base_rep_pen=float(s2_dir.get("repetition_penalty", 1.12)),
            base_speed=clamped_speed,
        )
        temperature = float(prosody["temperature"])
        top_p = float(prosody["top_p"])
        rep_pen = float(prosody["repetition_penalty"])
        eff_speed = float(prosody["speed"])

        clean_plain = str(s2_dir.get("clean_text") or "").strip() or spoken_text
        # Safety pass: strip any leftover brackets & tame scream vowels while keeping clean spoken text
        safe_plain, _ignored_tag, _st, _sp, _srp = _br_attr("sanitize_s2pro_open_weights_directing")(
            clean_plain,
            cue="",
            auto_direct=False,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=rep_pen,
            forbidden_tags=s2_dir.get("forbidden_s2_tags") or (),
        )
        safe_body = safe_plain or clean_plain

        existing_safe_tag = str(s2_dir.get("s2_tag") or "").strip()
        if existing_safe_tag.lower() not in _br_attr("SAFE_COLAB_S2PRO_TAGS", ()):
            existing_safe_tag = ""
        # Inline acting tag takes priority; otherwise preserve character tag or reading_style soft hint
        if inline_cues:
            chosen_tag = str(prosody.get("tag") or "").strip()
        else:
            chosen_tag = existing_safe_tag or str(prosody.get("tag") or "").strip()

        tts_text = _br_attr("apply_safe_tag_to_spoken_text")(safe_body, chosen_tag, engine="colab_s2pro") or safe_body

        # 3) Register studio multi-clip reference (~80-120s) when supported by Colab backend
        self._ensure_colab_s2pro_char_ref_for_char(
            slot_char,
            eff_lang,
            backend_override=backend,
            quality_mode="studio_multi",
        )

        if cancel_check():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Colab S2-Pro"

        s2_chunk_len, s2_max_tokens = _br_attr("resolve_s2pro_streaming_params")("full_turn", len(tts_text))
        stream_fn = getattr(backend, "stream_tts_pcm", None) or getattr(backend, "stream_tts_pcm16", None)
        if not callable(stream_fn):
            raise _br_attr("ColabS2ProUnavailableError", _NoColabError)("Colab S2-Pro 스트리밍 백엔드 인터페이스를 찾을 수 없습니다.")

        studio_extra_kw = self._filter_supported_kwargs(
            stream_fn,
            {"streaming": False, "quality_mode": "studio_multi"},
        )

        pcm_parts: list[bytes] = []
        total_bytes = 0
        src_sr = FISH_PCM_SR
        first_chunk = True
        for item in stream_fn(
            tts_text,
            char_id=slot_cid,
            reply_lang=eff_lang,
            char_data=slot_char,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=rep_pen,
            chunk_length=s2_chunk_len,
            max_new_tokens=s2_max_tokens,
            cancel_check=cancel_check,
            **studio_extra_kw,
        ):
            if cancel_check():
                return np.zeros(0, dtype=np.float32), src_sr, "Colab S2-Pro"
            if isinstance(item, tuple) and len(item) >= 2:
                pcm_chunk, chunk_sr = item[0], int(item[1] or FISH_PCM_SR)
            else:
                pcm_chunk, chunk_sr = item, FISH_PCM_SR
            if not pcm_chunk:
                continue
            if first_chunk:
                first_chunk = False
                if chunk_sr > 0:
                    src_sr = chunk_sr
                self.last_http_activity = time.time()
                self._colab_s2pro_offline_warned = False
                self._sync_detected_colab_gpu_name_from_backend(backend)
            total_bytes += len(pcm_chunk)
            if total_bytes > MAX_TTS_STREAM_BYTES:
                self.log(f"[Colab S2-Pro 보안 경고] 단일 스트림 크기 한도({MAX_TTS_STREAM_BYTES}B) 초과로 중단했습니다.")
                break
            pcm_parts.append(bytes(pcm_chunk))

        if cancel_check():
            return np.zeros(0, dtype=np.float32), src_sr, "Colab S2-Pro"
        raw_pcm = b"".join(pcm_parts)
        if len(raw_pcm) < 2:
            raise _br_attr("ColabS2ProError", _NoColabError)("Colab S2-Pro 서버가 빈 오디오를 반환했습니다.")
        audio_f32, out_sr = self._decode_streamed_audio_bytes(raw_pcm, default_sr=src_sr)
        if audio_f32.size == 0:
            raise _br_attr("ColabS2ProError", _NoColabError)("Colab S2-Pro 오디오 디코딩 결과가 비어 있습니다.")

        # 4) Apply pitch-preserving speed adjustment on Colab S2-Pro audio when speed deviates >= 2%
        if abs(eff_speed - 1.0) >= 0.02:
            audio_f32 = self._apply_pitch_preserving_tempo(audio_f32, out_sr, eff_speed)
        return audio_f32, out_sr, "Colab S2-Pro"

    def _synthesize_text_chunk_via_fish(
        self,
        raw_text: str,
        *,
        target_char: dict[str, Any],
        eff_lang: str,
        reading_style: str,
        clamped_speed: float,
        cancel_check: Any,
        persona_variant: str | None = None,
    ) -> tuple[np.ndarray, int, str]:
        target_cid = str(target_char.get("id") or self.current_char_id or "Aru").strip()
        target_name = str(target_char.get("name_kr") or target_cid).strip()
        fish_api_key = str(self.cfg.get("fish_api_key", "") or "").strip()
        mcp_authed = self._is_fish_mcp_authenticated()
        if not fish_api_key and not mcp_authed:
            raise RuntimeError(
                "사용 가능한 음성 엔진이 없습니다. ⚙️ 설정 → 1단계에서 Colab S2-Pro 서버를 연결하거나 "
                "Fish Audio API 키 / 공식 MCP 로그인을 완료해 주세요."
            )
        if cancel_check():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"

        # 1) Resolve optional [VOICE:...] tag, then parse & strip ALL [...] inline acting tags BEFORE directing
        det_vkey, after_voice_tag = resolve_sentence_voice_persona(target_char, raw_text)
        spoken_text, inline_cues = _br_attr("parse_inline_acting_tags")(after_voice_tag)
        if not spoken_text.strip():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"

        resolved_ref_id = self._get_saved_voice_id(
            target_cid,
            reply_lang=eff_lang,
            allow_jp_fallback=(eff_lang == "ko"),
        )
        if not resolved_ref_id and target_cid == self.current_char_id and eff_lang == self._get_reply_language():
            resolved_ref_id = extract_model_id(str(self.cfg.get("fish_reference_id", "") or ""))
        if eff_lang == "ko" and resolved_ref_id:
            kr_direct_id = self._get_saved_voice_id(target_cid, reply_lang="ko", allow_jp_fallback=False)
            jp_direct_id = self._get_saved_voice_id(target_cid, reply_lang="ja", allow_jp_fallback=False)
            if (not kr_direct_id) or (jp_direct_id and resolved_ref_id == jp_direct_id):
                warn_key = f"studio_kr_jp_fb::{target_cid}"
                warned_set = getattr(self, "_kr_fallback_warned", None)
                if not isinstance(warned_set, set):
                    warned_set = set()
                    self._kr_fallback_warned = warned_set
                if warn_key not in warned_set:
                    warned_set.add(warn_key)
                    try:
                        kr_hint_tail = (
                            "⚙️ 설정에서 한국어 보이스를 연결하거나 Colab Drama 3 엔진을 사용해 주세요."
                            if self.is_drama3_available()
                            else "⚙️ 설정에서 한국어 보이스를 연결해 주세요."
                        )
                        self.log(
                            f"⚠️ [파일 낭독 한국어 주의] '{target_name}'의 한국어 Fish 보이스가 없거나 일본어 ID와 동일해 "
                            f"일본어 보이스로 합성됩니다(한국어에 일본어 억양이 섞일 수 있음). {kr_hint_tail}"
                        )
                    except Exception:
                        pass

        eff_pvar = (
            _br_attr("normalize_studio_persona_variant")(persona_variant)
            if (persona_variant is not None and str(persona_variant).strip())
            else str(self.cfg.get("persona_prompt_variant") or "official")
        )
        model_hdr = _safe_cfg_model_header(self.cfg.get("fish_model_header", "s3-pro-free"))

        # Keep auto_emotion_directing=True across ALL reading styles (auto / calm / bright / gentle)
        ov: dict[str, Any] = {
            "reply_language": eff_lang,
            "fish_reference_id": resolved_ref_id,
            "auto_emotion_directing": True,
            "persona_variant": eff_pvar,
            "use_custom_persona": False,
            "jp_beginner_lover_mode": False,
        }

        alt_char = build_alt_voice_char_data(target_char, det_vkey) if det_vkey else None
        eff_char = alt_char if alt_char is not None else target_char

        base_dir = direct_character_emotion_and_prosody(
            eff_char,
            spoken_text,
            clause_rms=0.12,
            auto_direct=True,
            boost_offset=0.0,
            model_hdr=model_hdr,
            persona_variant=eff_pvar,
            jp_beginner_coach=False,
            credit_saver=False,
            trait_profile=get_character_trait_profile(getattr(self, "cfg", None), target_char.get("id"))
            if bool((getattr(self, "cfg", None) or {}).get("voice_reader_apply_trait_weights", True))
            else None,
        )
        prosody = _br_attr("resolve_acting_prosody_for_engine")(
            inline_cues,
            char_data=eff_char,
            engine="fish",
            reading_style=reading_style,
            base_temp=float(base_dir.get("temperature", 0.72)),
            base_top_p=float(base_dir.get("top_p", 0.78)),
            base_rep_pen=float(base_dir.get("repetition_penalty", 1.12)),
            base_speed=clamped_speed,
        )

        # Inline acting tag takes strict priority: when an inline cue intentionally resolves to
        # neutral `""` (e.g. [차분하게], [부드럽게], [다정하게], [진지하게]), NEVER override it with
        # auto-detected `char_tag` (`[whisper]`/`[angry]`). For untagged reading chunks, suppress
        # extreme ASMR `[whisper]` and shouting `[angry]` auto-tags triggered by ellipses (`...`) or
        # study phrasing (`안 돼요`, `조금만`) so tone stays smooth and consistent across long scripts.
        char_tag = str(base_dir.get("s2_tag") or "").strip()
        if inline_cues:
            final_tag = str(prosody.get("tag") or "").strip()
        else:
            safe_char_tag = "" if char_tag.lower() in ("[whisper]", "[angry]") else char_tag
            final_tag = safe_char_tag or str(prosody.get("tag") or "").strip()

        clean_body = str(base_dir.get("clean_text") or "").strip() or spoken_text
        if str(model_hdr or "").strip().lower().startswith(("s2", "s3")) and final_tag:
            final_tts_text = _br_attr("apply_safe_tag_to_spoken_text")(clean_body, final_tag, engine="fish") or clean_body
        else:
            final_tag = ""
            final_tts_text = clean_body

        if reading_style == "auto":
            char_speed = float(base_dir.get("speed", 1.0) or 1.0)
            final_speed = round(max(0.80, min(1.25, char_speed * clamped_speed * float(prosody.get("speed_scale", 1.0)))), 2)
        else:
            final_speed = float(prosody["speed"])

        style_override: dict[str, Any] = {
            "tts_text": final_tts_text,
            "s2_tag": final_tag,
            "temperature": float(prosody["temperature"]),
            "top_p": float(prosody["top_p"]),
            "repetition_penalty": float(prosody["repetition_penalty"]),
            "speed": final_speed,
        }

        # 2) Fish MCP path (when MCP primary or no Direct API key)
        if self._should_prefer_fish_mcp():
            mcp_dir = self._build_mcp_tts_context(
                spoken_text,
                clause_rms=0.12,
                voice_persona_key=det_vkey,
                char_override=target_char,
                overrides=ov,
            )
            mcp_dir["tts_text"] = style_override["tts_text"]
            mcp_dir["mcp_tts_text"] = style_override["tts_text"]
            mcp_dir["s2_tag"] = style_override["s2_tag"]
            mcp_dir["temperature"] = style_override["temperature"]
            mcp_dir["top_p"] = style_override["top_p"]
            mcp_dir["repetition_penalty"] = style_override["repetition_penalty"]
            mcp_dir["speed"] = style_override["speed"]
            if mcp_dir.get("reference_id"):
                mcp_res = self._synthesize_via_mcp_cached(mcp_dir, cancel_check=cancel_check)
                if cancel_check():
                    return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"
                if mcp_res is not None:
                    pcm_f32, src_sr, _from_cache, _nbytes = mcp_res
                    return self._finalize_chunk_pcm_f32(pcm_f32), int(src_sr or FISH_PCM_SR), "Fish Audio"
                if not fish_api_key:
                    raise RuntimeError(
                        self._last_mcp_tts_error_msg
                        or f"Fish Audio MCP 음성 합성에 실패했습니다 ({target_name})."
                    )
            elif not fish_api_key:
                raise RuntimeError(
                    f"'{target_name}' 캐릭터의 Fish Audio 보이스 ID가 등록되어 있지 않습니다. "
                    "⚙️ 설정에서 보이스를 연결하거나 Colab S2-Pro 서버를 사용해 주세요."
                )

        if not fish_api_key:
            raise RuntimeError(
                f"Fish Audio API 키가 설정되어 있지 않습니다 ({target_name}). "
                "⚙️ 설정 → 1단계에서 API 키를 입력하거나 Colab S2-Pro / Fish MCP를 사용해 주세요."
            )

        # 3) Fish Direct Cloud API path (`format="pcm"` / WAV decode + MCP fallback on 402/429/404/410)
        try:
            headers, payload_bytes, _mode_tag, dir_info = self._build_fish_request(
                spoken_text,
                latency_mode="normal",
                clause_rms=0.12,
                voice_persona_key=det_vkey,
                char_override=target_char,
                overrides=ov,
                reading_style_override=style_override,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            raise RuntimeError(
                f"'{target_name}' 캐릭터의 Fish Audio 보이스 ID 또는 로컬 참조 음성을 찾을 수 없습니다 ({exc}). "
                "⚙️ 설정에서 보이스를 연결하거나 Colab S2-Pro 서버를 사용해 주세요."
            ) from exc

        if cancel_check():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"

        tts_url = _validate_fish_api_url(FISH_TTS_URL)
        pcm_parts: list[bytes] = []
        total_bytes = 0
        fallback_status: int | None = None

        try:
            with self.http_client.stream("POST", tts_url, headers=headers, content=payload_bytes) as resp:
                self.last_http_activity = time.time()
                if resp.status_code != 200:
                    err_body = _read_bounded_httpx_error(resp, MAX_HTTP_ERROR_BYTES)
                    if (
                        resp.status_code in FISH_MCP_FALLBACK_HTTP_STATUSES
                        and self._can_fallback_to_fish_mcp()
                        and dir_info.get("reference_id")
                    ):
                        fallback_status = int(resp.status_code)
                    else:
                        if resp.status_code == 402:
                            raise RuntimeError(
                                "Fish Audio 크레딧이 부족합니다 (HTTP 402). 잔액을 충전하거나 Colab S2-Pro를 사용해 주세요."
                            )
                        if resp.status_code in (401, 403):
                            raise RuntimeError(
                                f"Fish Audio API 키 인증에 실패했습니다 (HTTP {resp.status_code}). ⚙️ 설정에서 API 키를 확인해 주세요."
                            )
                        if resp.status_code == 429:
                            raise RuntimeError(
                                "Fish Audio 요청 한도를 초과했습니다 (HTTP 429). 잠시 후 다시 시도해 주세요."
                            )
                        safe_err = _redact_secrets(err_body[:220], extra_secrets=self._active_secret_values())
                        raise RuntimeError(f"Fish Audio 음성 합성 오류 (HTTP {resp.status_code}): {safe_err}")
                else:
                    for chunk in resp.iter_bytes(chunk_size=4096):
                        if cancel_check():
                            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > MAX_TTS_STREAM_BYTES:
                            self.log(f"[Fish TTS 보안 경고] 단일 스트림 크기 한도({MAX_TTS_STREAM_BYTES}B) 초과로 중단했습니다.")
                            break
                        pcm_parts.append(bytes(chunk))
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Fish Audio 서버 연결 오류 ({type(exc).__name__}): 네트워크 상태를 확인해 주세요.") from exc

        if fallback_status is not None:
            mcp_res = self._synthesize_via_mcp_cached(dir_info, cancel_check=cancel_check)
            if cancel_check():
                return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"
            if mcp_res is not None:
                pcm_f32, src_sr, _from_cache, _nbytes = mcp_res
                return self._finalize_chunk_pcm_f32(pcm_f32), int(src_sr or FISH_PCM_SR), "Fish Audio"
            raise RuntimeError(
                self._last_mcp_tts_error_msg
                or f"Fish Audio HTTP {fallback_status} 오류 및 MCP 폴백 합성에 실패했습니다 ({target_name})."
            )

        if cancel_check():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, "Fish Audio"

        raw_audio = b"".join(pcm_parts)
        audio_f32, out_sr = self._decode_streamed_audio_bytes(raw_audio, default_sr=FISH_PCM_SR)
        if audio_f32.size == 0:
            raise RuntimeError(f"Fish Audio 서버가 빈 오디오를 반환했습니다 ({target_name}).")
        return audio_f32, out_sr, "Fish Audio"

    def synthesize_text_chunk_pcm(
        self,
        text: str,
        *,
        char_data: dict,
        reply_lang: str = "ja",
        reading_style: str = "auto",
        speed: float = 1.0,
        engine_preference: str = "auto",
        cancel_event: threading.Event | None = None,
        persona_variant: str | None = None,
        allow_colab_fallback: bool = True,
    ) -> tuple[np.ndarray, int, str]:
        """
        Synthesize one text chunk for ANY character into mono float32 PCM (`[-1, 1]`) without
        mutating `self.current_char` or disrupting active call streams / `tts_queue`.
        Returns `(pcm_f32_mono, sample_rate, engine_label)`.

        When `allow_colab_fallback=False`, Colab S2-Pro unavailable/auth errors are propagated
        directly instead of silently falling back to Fish Audio (prevents silent engine mixing!).
        """
        def _is_cancelled() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        raw_text = str(text or "").strip()
        pref = str(engine_preference or "auto").strip().lower()
        if pref == "fish_api":
            pref = "fish"
        if pref not in ("auto", "colab_s2pro", "fish"):
            pref = "auto"

        want_colab = self.is_colab_s2pro_available() and (
            (pref == "colab_s2pro") or (pref == "auto" and self._is_colab_s2pro_enabled())
        )
        if _is_cancelled():
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, ("Colab S2-Pro" if want_colab else "Fish Audio")
        if not raw_text:
            return np.zeros(0, dtype=np.float32), FISH_PCM_SR, ("Colab S2-Pro" if want_colab else "Fish Audio")

        target_char = dict(char_data) if isinstance(char_data, dict) and char_data else dict(self.current_char)
        target_name = str(target_char.get("name_kr") or target_char.get("id") or self.current_char_id or "캐릭터").strip()
        # Strip inline Korean acting tags BEFORE auto-detecting JP vs KO reading language!
        spoken_probe, _probe_cues = _br_attr("parse_inline_acting_tags")(raw_text)
        eff_lang = self._resolve_reading_language(spoken_probe or raw_text, reply_lang)
        clamped_speed = self._clamp_reading_speed(speed)
        style = str(reading_style or "auto").strip().lower()
        if style not in ("auto", "calm", "bright", "gentle"):
            style = "auto"

        has_fish_creds = bool(str(self.cfg.get("fish_api_key", "") or "").strip() or self._is_fish_mcp_authenticated())

        if want_colab:
            try:
                return self._synthesize_text_chunk_via_colab_s2pro(
                    raw_text,
                    target_char=target_char,
                    eff_lang=eff_lang,
                    reading_style=style,
                    clamped_speed=clamped_speed,
                    cancel_check=_is_cancelled,
                    persona_variant=persona_variant,
                )
            except _br_attr("ColabS2ProAuthError", _NoColabError) as exc:
                self._colab_s2pro_offline_warned = True
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass
                self._notify_studio_colab_status_changed()
                if not allow_colab_fallback:
                    raise
                if pref == "colab_s2pro" or not has_fish_creds:
                    raise RuntimeError(
                        f"Colab S2-Pro 인증 토큰 오류 ({exc}). ⚙️ 설정 → 1단계에서 인증 토큰을 확인해 주세요."
                    ) from exc
                self.log(f"⚠️ [파일 낭독] Colab S2-Pro 인증 오류로 Fish Audio로 자동 전환합니다: {exc}")
            except _br_attr("ColabS2ProUnavailableError", _NoColabError) as exc:
                self._colab_s2pro_offline_warned = True
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass
                self._notify_studio_colab_status_changed()
                if not allow_colab_fallback:
                    raise
                if pref == "colab_s2pro" or not has_fish_creds:
                    raise RuntimeError(f"Colab S2-Pro 음성 합성 실패 ({target_name}): {exc}") from exc
                self.log(f"⚠️ [파일 낭독] Colab S2-Pro 연결 오류({exc})로 Fish Audio로 자동 전환합니다.")
            except (_br_attr("ColabS2ProError", _NoColabError), FileNotFoundError, RuntimeError, ValueError) as exc:
                if not allow_colab_fallback:
                    raise
                if pref == "colab_s2pro" or not has_fish_creds:
                    raise RuntimeError(f"Colab S2-Pro 음성 합성 실패 ({target_name}): {exc}") from exc
                self.log(f"⚠️ [파일 낭독] Colab S2-Pro 오류({exc})로 Fish Audio로 자동 전환합니다.")

        return self._synthesize_text_chunk_via_fish(
            raw_text,
            target_char=target_char,
            eff_lang=eff_lang,
            reading_style=style,
            clamped_speed=clamped_speed,
            cancel_check=_is_cancelled,
            persona_variant=persona_variant,
        )

    def _stream_colab_s2pro_adaptive(
        self,
        *,
        tts_text: str,
        s2_dir: dict[str, Any],
        speed_code: str,
        play_sr: int,
        vol: float,
        cache_enabled: bool,
        s2_cache_key: str,
        cancel_check: Any,
        on_playback_start: Any,
        emit_stereo: Any,
        trailing_silence_sec: float,
        backend_override: _br_attr("ColabS2ProBackend") | None = None,
    ) -> bool:
        """
        Stream Colab S2-Pro PCM16 with mathematical minimum-cushion adaptive pre-buffering.
        Buffers only until `buffered_audio_sec >= cushion_sec` OR stream EOF (whichever comes
        first), then seamlessly streams remaining chunks through the same polyphase resampler
        & 4ms micro-fade state (0% mid-sentence cutouts, 0 phase seams, ~50ms barge-in abort,
        and full `tts_cache` saving). Returns True if any audio chunk was received.
        """
        s2_backend = backend_override if backend_override is not None else self.colab_s2pro_backend
        cushion_sec = s2_backend.compute_prebuffer_cushion_sec(
            tts_text,
            speed=float(s2_dir.get("speed", 1.0) or 1.0),
        )
        s2_chunk_len, s2_max_tokens = _br_attr("resolve_s2pro_streaming_params")(speed_code, len(tts_text))

        first_chunk = True
        playback_started = False
        first_emitted = True
        leftover = b""
        pcm_scale = np.float32(vol / 32768.0)
        resampler_s2: StreamingPolyphaseResampler | None = None
        active_src_sr = FISH_PCM_SR
        fade_tail_n = max(4, int(play_sr * 0.004))
        tail_hold = np.empty(0, dtype=np.float32)
        prebuf_chunks: list[bytes] = []
        raw_pcm_chunks: list[bytes] = []
        total_pcm_bytes = 0
        cur_burst_bytes = 0
        last_chunk_mono = 0.0
        burst_durs: list[float] = []
        emit_block_sec = 0.0
        t_stream_start = time.perf_counter()

        def _feed_pcm_bytes(chunk_bytes: bytes) -> None:
            nonlocal leftover, tail_hold, first_emitted, emit_block_sec
            if not chunk_bytes:
                return
            # Slice into <=4096B (~46ms @ 44.1kHz) frames so barge-in stops playback promptly
            for off in range(0, len(chunk_bytes), 4096):
                if cancel_check():
                    return
                sl = chunk_bytes[off : off + 4096]
                buf = leftover + sl
                even_len = len(buf) & ~1
                if even_len == 0:
                    leftover = buf
                    continue
                leftover = buf[even_len:]

                audio_f32 = np.frombuffer(buf[:even_len], dtype=np.int16).astype(np.float32)
                audio_f32 *= pcm_scale
                if resampler_s2 is not None:
                    audio_f32 = resampler_s2.process(audio_f32)
                    if audio_f32.size == 0:
                        continue
                else:
                    if tail_hold.size:
                        audio_f32 = np.concatenate([tail_hold, audio_f32])
                    if audio_f32.size <= fade_tail_n:
                        tail_hold = audio_f32
                        continue
                    tail_hold = audio_f32[-fade_tail_n:]
                    audio_f32 = audio_f32[:-fade_tail_n]
                if first_emitted:
                    audio_f32 = _apply_micro_fade_1d(audio_f32, play_sr, fade_in=True, fade_ms=4.0)
                    first_emitted = False
                audio_f32 = soft_limit_pcm_f32(audio_f32)
                t_e0 = time.perf_counter()
                emit_stereo(_mono_to_stereo(audio_f32))
                emit_block_sec += time.perf_counter() - t_e0

        def _begin_playback(reached_eof: bool) -> None:
            nonlocal playback_started
            if playback_started or cancel_check():
                return
            playback_started = True
            buf_audio_sec = (total_pcm_bytes / 2.0) / float(max(8000, active_src_sr))
            on_playback_start(cushion_sec, buf_audio_sec, reached_eof)
            if prebuf_chunks:
                joined_pre = b"".join(prebuf_chunks)
                prebuf_chunks.clear()
                _feed_pcm_bytes(joined_pre)

        for pcm_chunk, src_sr in s2_backend.stream_tts_pcm(
            tts_text,
            char_id=str(s2_dir["voice_slot_id"]),
            reply_lang=str(s2_dir["reply_lang"]),
            char_data=s2_dir.get("char_obj"),
            temperature=float(s2_dir.get("temperature", 0.70)),
            top_p=float(s2_dir.get("top_p", 0.76)),
            repetition_penalty=float(s2_dir.get("repetition_penalty", 1.12)),
            chunk_length=s2_chunk_len,
            max_new_tokens=s2_max_tokens,
            cancel_check=cancel_check,
        ):
            if cancel_check():
                break
            now_mono = time.perf_counter()
            if first_chunk:
                first_chunk = False
                if backend_override is None:
                    self._sync_detected_colab_gpu_name_from_backend(s2_backend)
                    if self._colab_s2pro_offline_warned:
                        self._colab_s2pro_offline_warned = False
                        self._schedule_ui(self._refresh_companion_badges)
                    else:
                        self._schedule_ui(self._update_tts_engine_pills)
                self.last_http_activity = time.time()
                active_src_sr = int(src_sr or FISH_PCM_SR)
                if active_src_sr != int(play_sr):
                    resampler_s2 = StreamingPolyphaseResampler(active_src_sr, play_sr)
            elif last_chunk_mono > 0.0 and (now_mono - last_chunk_mono) >= 0.12 and cur_burst_bytes > 0:
                burst_durs.append((cur_burst_bytes / 2.0) / float(max(8000, active_src_sr)))
                cur_burst_bytes = 0

            cur_burst_bytes += len(pcm_chunk)
            total_pcm_bytes += len(pcm_chunk)
            if cache_enabled or has_signature_specs(str(s2_dir.get("voice_slot_id") or ""), str(s2_dir.get("reply_lang") or "")):
                raw_pcm_chunks.append(pcm_chunk)

            if not playback_started:
                prebuf_chunks.append(pcm_chunk)
                buffered_audio_sec = (total_pcm_bytes / 2.0) / float(max(8000, active_src_sr))
                if cushion_sec <= 0.0 or buffered_audio_sec >= cushion_sec:
                    _begin_playback(reached_eof=False)
            else:
                _feed_pcm_bytes(pcm_chunk)
            # Refresh after emit so any synchronous blocking sink (`stream.write`) never fakes a server gap
            last_chunk_mono = time.perf_counter()

        if first_chunk:
            return False

        if not cancel_check():
            # Skip RTF/burst update when a synchronous blocking sink (oneshot `stream.write`) throttled
            # the HTTP loop, so 1.0x real-time playback pacing never skews fast-GPU RTF or burst estimates.
            if emit_block_sec <= 0.20:
                t_req_start = s2_backend.get_last_tts_request_start()
                eff_start = t_req_start if t_req_start >= t_stream_start else t_stream_start
                wall_sec = time.perf_counter() - eff_start
                audio_dur_sec = (total_pcm_bytes / 2.0) / float(max(8000, active_src_sr))
                obs_burst = min(3.5, max(burst_durs)) if burst_durs else None
                s2_backend.record_stream_observation(
                    audio_dur_sec,
                    wall_sec,
                    burst_audio_sec=obs_burst,
                )
            if not playback_started:
                _begin_playback(reached_eof=True)
            if not cancel_check():
                tail_f32 = resampler_s2.flush() if resampler_s2 is not None else tail_hold
                if tail_f32.size > 0:
                    tail_f32 = _apply_micro_fade_1d(
                        tail_f32, play_sr, fade_in=first_emitted, fade_out=True, fade_ms=4.0
                    )
                    tail_f32 = soft_limit_pcm_f32(tail_f32)
                    emit_stereo(_mono_to_stereo(tail_f32))
                if trailing_silence_sec > 0.0:
                    emit_stereo(np.zeros((int(play_sr * trailing_silence_sec), 2), dtype=np.float32))
            if raw_pcm_chunks and not cancel_check():
                try:
                    joined = b"".join(raw_pcm_chunks)
                    even_total = len(joined) & ~1
                    if even_total >= 2:
                        unscaled = np.frombuffer(joined[:even_total], dtype=np.int16).astype(np.float32) * np.float32(
                            1.0 / 32768.0
                        )
                        self._record_tts_active_rms(
                            str(s2_dir.get("voice_slot_id") or ""),
                            str(s2_dir.get("reply_lang") or ""),
                            unscaled,
                        )
                        if cache_enabled:
                            self.tts_cache.put_pcm(s2_cache_key, unscaled, active_src_sr)
                except Exception:
                    pass
        return True

    def _synthesize_and_play_oneshot(self, text: str, *, overrides: dict[str, Any] | None = None) -> None:
        self.stop_playback_flag.set()
        with self._oneshot_tts_lock:
            self._synthesize_and_play_oneshot_locked(text, overrides=overrides)

    def _synthesize_and_play_oneshot_locked(self, text: str, *, overrides: dict[str, Any] | None = None) -> None:
        self.stop_playback_flag.clear()
        ov = overrides if isinstance(overrides, dict) else None
        t_start = time.time()
        c = self.current_char
        cname = c.get("name_kr", self.current_char_id)
        stream: sd.OutputStream | None = None
        cancel_fn = self.stop_playback_flag.is_set
        try:
            out_override = str(ov.get("primary_output_device", "") or "").strip() if ov is not None else ""
            stream, play_sr, need_resample = self._open_stereo_output_stream(out_lbl_override=out_override or None)
            raw_vol = ov.get("output_volume", self.cfg.get("output_volume", 1.0)) if ov is not None else self.cfg.get("output_volume", 1.0)
            vol = _safe_cfg_float(raw_vol, 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX)

            sig_cid, sig_lang, sig_segments, sig_vprefix = self._resolve_signature_segments(c, text, overrides=ov)
            has_sig = any(seg.kind == "sig" for seg in sig_segments)
            if not has_sig:
                self._synthesize_oneshot_tts_segment(
                    text,
                    stream=stream,
                    play_sr=play_sr,
                    need_resample=need_resample,
                    vol=vol,
                    t_start=t_start,
                    overrides=ov,
                    sig_cid=sig_cid,
                    sig_lang=sig_lang,
                )
                return

            full_clean = strip_voice_persona_tags(text).strip()
            full_sub_bundle = self._prepare_subtitle_bundle(full_clean, c, is_turn_start=True) if full_clean else None
            sub_emitted = False
            ov_steam = str(ov.get("steam_game_dir", "") or "").strip() if ov is not None else ""
            n_segs = len(sig_segments)
            for seg_idx, seg in enumerate(sig_segments):
                if cancel_fn():
                    break
                is_last = seg_idx == (n_segs - 1)
                if seg_idx > 0 and DEFAULT_INTER_SEGMENT_GAP_SEC > 0.0:
                    stream.write(np.zeros((int(play_sr * DEFAULT_INTER_SEGMENT_GAP_SEC), 2), dtype=np.float32))
                if seg.kind == "sig":
                    clip_res = self.signature_clip_manager.get_clip_pcm(
                        sig_cid,
                        sig_lang,
                        seg.clip_key,
                        target_active_rms=self._get_tts_active_rms(sig_cid, sig_lang),
                        steam_dir_override=ov_steam or None,
                    )
                    if clip_res is not None:
                        clip_f32, clip_sr = clip_res
                        ttfa = time.time() - t_start
                        log_line = f"🎵 [{cname} 발화 (원본 시그니처 보이스 '{seg.label}' | ⚡{ttfa:.2f}s)] {seg.text}"
                        self._write_mono_pcm_to_oneshot_stream(
                            clip_f32,
                            clip_sr,
                            stream=stream,
                            play_sr=play_sr,
                            vol=vol,
                            sub_bundle=(full_sub_bundle if not sub_emitted else None),
                            log_line=log_line,
                            trailing_silence_sec=(0.12 if is_last else 0.0),
                        )
                        sub_emitted = True
                        continue
                self._synthesize_oneshot_tts_segment(
                    f"{sig_vprefix}{seg.text}",
                    stream=stream,
                    play_sr=play_sr,
                    need_resample=need_resample,
                    vol=vol,
                    t_start=t_start,
                    overrides=ov,
                    sub_bundle_override=(full_sub_bundle if not sub_emitted else None),
                    suppress_subtitle=sub_emitted,
                    trailing_silence_sec=(0.12 if is_last else 0.0),
                    sig_cid=sig_cid,
                    sig_lang=sig_lang,
                )
                sub_emitted = True
        except Exception as exc:
            self.log(f"[재생/레퍼런스 오류] {exc}")
        finally:
            self._close_pa_stream(stream)

    def _synthesize_oneshot_tts_segment(
        self,
        text: str,
        *,
        stream: sd.OutputStream,
        play_sr: int,
        need_resample: bool,
        vol: float,
        t_start: float,
        overrides: dict[str, Any] | None = None,
        sub_bundle_override: Any = None,
        suppress_subtitle: bool = False,
        trailing_silence_sec: float = 0.12,
        sig_cid: str = "",
        sig_lang: str = "JP",
    ) -> None:
        ov = overrides if isinstance(overrides, dict) else None
        c = self.current_char
        cname = c.get("name_kr", self.current_char_id)
        ephemeral_s2_backend: _br_attr("ColabS2ProBackend") | None = None
        cancel_fn = self.stop_playback_flag.is_set
        eff_fish_api_key = (
            str(ov.get("fish_api_key", "") or "").strip()
            if (ov is not None and "fish_api_key" in ov)
            else str(self.cfg.get("fish_api_key", "") or "").strip()
        )
        oneshot_sub_bundle: Any = sub_bundle_override
        oneshot_sub_built = bool(suppress_subtitle or (sub_bundle_override is not None))

        def _make_oneshot_sub_bundle(clean_jp_txt: str) -> dict[str, Any] | None:
            nonlocal oneshot_sub_bundle, oneshot_sub_built
            if suppress_subtitle:
                return None
            if oneshot_sub_built:
                return oneshot_sub_bundle
            src = str(clean_jp_txt or "").strip()
            if not src:
                return None
            oneshot_sub_bundle = self._prepare_subtitle_bundle(src, c, is_turn_start=True)
            oneshot_sub_built = True
            return oneshot_sub_bundle

        try:
            cache_enabled = self._is_tts_cache_enabled(overrides=ov)

            # 0) Dedicated Google Colab Fish Audio S2-Pro Server path (Option B: Free / Unlimited / Zero Congestion)
            if self._is_colab_s2pro_enabled(overrides=ov):
                ephemeral_s2_backend = self._make_ephemeral_colab_backend(ov)
                s2_dir = self._build_colab_s2pro_tts_context(text, clause_rms=0.12, overrides=ov)
                clean_jp = str(s2_dir.get("clean_text") or "").strip()
                tts_text = str(s2_dir.get("tts_text") or clean_jp).strip()
                sub_bundle = _make_oneshot_sub_bundle(clean_jp)
                s2_cache_key = self._compute_tts_cache_key(s2_dir, "colab_s2pro", tts_text)
                if cache_enabled:
                    try:
                        cached_s2 = self.tts_cache.get_pcm(s2_cache_key)
                    except Exception:
                        cached_s2 = None
                    if cached_s2 is not None:
                        self._record_tts_active_rms(sig_cid or str(s2_dir.get("voice_slot_id") or ""), sig_lang, cached_s2[0])
                        ttfa = time.time() - t_start
                        vp_lbl = f" 🎭{s2_dir['voice_persona_label']}" if s2_dir.get("voice_persona_label") else ""
                        gpu_short = self._format_short_gpu_label(self._resolve_active_colab_gpu_name())
                        gpu_tag = f" ({gpu_short})" if gpu_short else ""
                        log_line = f"🔊 [{cname}{vp_lbl} 발화 (☁️ Colab S2-Pro{gpu_tag} ⚡캐시, {ttfa:.2f}s)] {s2_dir['clean_text']}"
                        self._write_mono_pcm_to_oneshot_stream(
                            cached_s2[0],
                            cached_s2[1],
                            stream=stream,
                            play_sr=play_sr,
                            vol=vol,
                            sub_bundle=sub_bundle,
                            log_line=log_line,
                            trailing_silence_sec=trailing_silence_sec,
                        )
                        if ephemeral_s2_backend is None:
                            self._schedule_ui(self._update_tts_engine_pills)
                        return

                oneshot_started = False
                try:
                    def _on_oneshot_start(cushion_sec: float, buf_sec: float, reached_eof: bool) -> None:
                        nonlocal oneshot_started
                        oneshot_started = True
                        ttfa = time.time() - t_start
                        act_lbl = f"{s2_dir['s2_tag']} " if s2_dir.get("s2_tag") else ""
                        vp_lbl = f" 🎭{s2_dir['voice_persona_label']}" if s2_dir.get("voice_persona_label") else ""
                        gpu_short = self._format_short_gpu_label(self._resolve_active_colab_gpu_name())
                        gpu_tag = f" ({gpu_short})" if gpu_short else ""
                        if cushion_sec > 0.0:
                            buf_tag = f" | 적응버퍼 {buf_sec:.1f}s/{cushion_sec:.1f}s{'(EOF)' if reached_eof else ''} {ttfa:.2f}s"
                        else:
                            buf_tag = f", {ttfa:.2f}s"
                        self.log(
                            f"🔊 [{cname}{vp_lbl} 발화 (☁️ Colab S2-Pro{gpu_tag} {act_lbl}temp={s2_dir['temperature']:.2f}{buf_tag})] {s2_dir['clean_text']}"
                        )
                        if sub_bundle is not None:
                            self._schedule_subtitle_from_playback(sub_bundle)

                    got_any = self._stream_colab_s2pro_adaptive(
                        tts_text=tts_text,
                        s2_dir=s2_dir,
                        speed_code="full_turn",
                        play_sr=play_sr,
                        vol=vol,
                        cache_enabled=cache_enabled,
                        s2_cache_key=s2_cache_key,
                        cancel_check=cancel_fn,
                        on_playback_start=_on_oneshot_start,
                        emit_stereo=stream.write,
                        trailing_silence_sec=trailing_silence_sec,
                        backend_override=ephemeral_s2_backend,
                    )
                    if got_any or cancel_fn():
                        return
                    if not eff_fish_api_key and not self._is_fish_mcp_authenticated():
                        self.log("☁️ [Colab S2-Pro 빈 오디오] 서버가 유효한 오디오를 반환하지 않았습니다 (대체 Fish 키/MCP 미설정).")
                        if sub_bundle is not None and not oneshot_started:
                            self._schedule_subtitle_from_playback(sub_bundle)
                        return
                except _br_attr("ColabS2ProAuthError", _NoColabError) as exc:
                    self.log(f"🔑 [Colab S2-Pro 인증 오류] {exc} (⚙️ 설정 -> 1단계에서 인증 토큰 확인)")
                    return
                except (_br_attr("ColabS2ProUnavailableError", _NoColabError), _br_attr("ColabS2ProError", _NoColabError)) as exc:
                    if ephemeral_s2_backend is None and not self._colab_s2pro_offline_warned:
                        self._colab_s2pro_offline_warned = True
                        self._schedule_ui(self._refresh_companion_badges)
                        self.log(f"☁️ [Colab S2-Pro 서버 오류] {exc} -> 기존 Fish API/MCP가 있으면 자동 폴백합니다.")
                    else:
                        self.log(f"[Colab S2-Pro 폴백] {exc}")
                    if oneshot_started or cancel_fn() or (not eff_fish_api_key and not self._is_fish_mcp_authenticated()):
                        return

            # 1) Direct Fish MCP path (when MCP primary mode is ON, or fish_api_key is empty & MCP signed in)
            if self._should_prefer_fish_mcp(overrides=ov):
                mcp_dir = self._build_mcp_tts_context(text, clause_rms=0.12, overrides=ov)
                clean_jp = str(mcp_dir.get("clean_text") or "").strip()
                sub_bundle = _make_oneshot_sub_bundle(clean_jp)
                mcp_res = self._synthesize_via_mcp_cached(
                    mcp_dir, cancel_check=cancel_fn, cache_enabled_override=cache_enabled
                )
                if mcp_res is not None:
                    pcm_f32, src_sr, from_cache, n_bytes = mcp_res
                    self._record_tts_active_rms(sig_cid or str(mcp_dir.get("voice_slot_id") or ""), sig_lang, pcm_f32)
                    ttfa = time.time() - t_start
                    vp_lbl = f" 🎭{mcp_dir['voice_persona_label']}" if mcp_dir.get("voice_persona_label") else ""
                    badge = "⚡ 캐시" if from_cache else f"🌐 MCP {n_bytes}B"
                    log_line = f"🔊 [{cname}{vp_lbl} 발화 ({badge}, {ttfa:.2f}s)] {mcp_dir['clean_text']}"
                    self._write_mono_pcm_to_oneshot_stream(
                        pcm_f32,
                        src_sr,
                        stream=stream,
                        play_sr=play_sr,
                        vol=vol,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                    return
                if cancel_fn() or not eff_fish_api_key:
                    return

            # 2) Direct Fish Cloud API path (with local TTS disk cache lookup + HTTP 402/429/404/410 MCP fallback)
            headers, payload_bytes, mode_tag, dir_info = self._build_fish_request(
                text, latency_mode="balanced", clause_rms=0.12, overrides=ov
            )
            clean_jp = str(dir_info.get("clean_text") or "").strip()
            sub_bundle = _make_oneshot_sub_bundle(clean_jp)
            api_cache_key = self._compute_tts_cache_key(
                dir_info,
                f"fish_api:{dir_info.get('model_header', 's3-pro-free')}",
                str(dir_info.get("tts_text") or ""),
            )
            if cache_enabled:
                try:
                    cached_api = self.tts_cache.get_pcm(api_cache_key)
                except Exception:
                    cached_api = None
                if cached_api is not None:
                    self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, cached_api[0])
                    ttfa = time.time() - t_start
                    vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                    log_line = f"🔊 [{cname}{vp_lbl} 발화 (⚡ 캐시 0B, {ttfa:.2f}s, {mode_tag})] {dir_info['clean_text']}"
                    self._write_mono_pcm_to_oneshot_stream(
                        cached_api[0],
                        cached_api[1],
                        stream=stream,
                        play_sr=play_sr,
                        vol=vol,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                    return

            first_chunk = True
            first_emitted = True
            leftover = b""
            pcm_scale = np.float32(vol / 32768.0)
            resampler = StreamingPolyphaseResampler(FISH_PCM_SR, play_sr) if need_resample else None
            fade_tail_n = max(4, int(play_sr * 0.004))
            tail_hold = np.empty(0, dtype=np.float32)

            tts_url = _validate_fish_api_url(FISH_TTS_URL)
            total_pcm_bytes = 0
            hit_stream_limit = False
            fallback_status: int | None = None
            raw_pcm_chunks: list[bytes] = []
            track_rms = has_signature_specs(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang)

            with self.http_client.stream("POST", tts_url, headers=headers, content=payload_bytes) as resp:
                self.last_http_activity = time.time()
                if resp.status_code != 200:
                    err_body = _read_bounded_httpx_error(resp, MAX_HTTP_ERROR_BYTES)
                    self.log(f"[Fish TTS 오류 HTTP {resp.status_code}] {err_body[:250]}")
                    if resp.status_code in FISH_MCP_FALLBACK_HTTP_STATUSES and self._can_fallback_to_fish_mcp(overrides=ov):
                        fallback_status = int(resp.status_code)
                    else:
                        return
                else:
                    for chunk in resp.iter_bytes(chunk_size=2048):
                        if self.stop_playback_flag.is_set():
                            break
                        if not chunk:
                            continue
                        total_pcm_bytes += len(chunk)
                        if total_pcm_bytes > MAX_TTS_STREAM_BYTES:
                            hit_stream_limit = True
                            self.log(f"[Fish TTS 보안 경고] 단일 스트림 크기 한도({MAX_TTS_STREAM_BYTES} bytes) 초과로 중단했습니다.")
                            break
                        if cache_enabled or track_rms:
                            raw_pcm_chunks.append(chunk)
                        if first_chunk:
                            first_chunk = False
                            ttfa = time.time() - t_start
                            act_lbl = f"{dir_info['s2_tag']} " if dir_info["s2_tag"] else ""
                            vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                            self.log(
                                f"🔊 [{cname}{vp_lbl} 발화 ({act_lbl}temp={dir_info['temperature']:.2f}, {ttfa:.2f}s, {mode_tag})] {dir_info['clean_text']}"
                            )
                            if sub_bundle is not None:
                                self._schedule_subtitle_from_playback(sub_bundle)

                        buf = leftover + chunk
                        even_len = len(buf) & ~1
                        if even_len == 0:
                            leftover = buf
                            continue
                        leftover = buf[even_len:]

                        pcm_i16 = np.frombuffer(buf[:even_len], dtype=np.int16)
                        audio_f32 = pcm_i16.astype(np.float32)
                        audio_f32 *= pcm_scale
                        if resampler is not None:
                            audio_f32 = resampler.process(audio_f32)
                            if audio_f32.size == 0:
                                continue
                        else:
                            if tail_hold.size:
                                audio_f32 = np.concatenate([tail_hold, audio_f32])
                            if audio_f32.size <= fade_tail_n:
                                tail_hold = audio_f32
                                continue
                            tail_hold = audio_f32[-fade_tail_n:]
                            audio_f32 = audio_f32[:-fade_tail_n]
                        if first_emitted:
                            audio_f32 = _apply_micro_fade_1d(audio_f32, play_sr, fade_in=True, fade_ms=4.0)
                            first_emitted = False
                        np.clip(audio_f32, -0.985, 0.985, out=audio_f32)
                        stream.write(_mono_to_stereo(audio_f32))

            if fallback_status is not None:
                if not self._fish_mcp_fallback_logged:
                    self._fish_mcp_fallback_logged = True
                    cs_lbl = "ON" if bool(self.cfg.get("fish_credit_saver_mode", True)) else "OFF"
                    self.log(
                        f"🔄 [Fish Audio MCP 자동 전환] Fish API HTTP {fallback_status} 오류로 공식 MCP 웹 크레딧으로 자동 전환합니다! "
                        f"(크레딧 절약 모드: {cs_lbl})"
                    )
                mcp_res = self._synthesize_via_mcp_cached(
                    dir_info, cancel_check=cancel_fn, cache_enabled_override=cache_enabled
                )
                if mcp_res is not None:
                    pcm_f32, src_sr, from_cache, n_bytes = mcp_res
                    self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, pcm_f32)
                    ttfa = time.time() - t_start
                    vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                    badge = "⚡ 캐시" if from_cache else f"🌐 MCP 전환 {n_bytes}B"
                    log_line = f"🔊 [{cname}{vp_lbl} 발화 ({badge}, {ttfa:.2f}s)] {dir_info['clean_text']}"
                    self._write_mono_pcm_to_oneshot_stream(
                        pcm_f32,
                        src_sr,
                        stream=stream,
                        play_sr=play_sr,
                        vol=vol,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                return

            if not self.stop_playback_flag.is_set():
                tail_f32 = resampler.flush() if resampler is not None else tail_hold
                if tail_f32.size > 0:
                    tail_f32 = _apply_micro_fade_1d(
                        tail_f32, play_sr, fade_in=first_emitted, fade_out=True, fade_ms=4.0
                    )
                    np.clip(tail_f32, -0.985, 0.985, out=tail_f32)
                    stream.write(_mono_to_stereo(tail_f32))
                if trailing_silence_sec > 0.0:
                    stream.write(np.zeros((int(play_sr * trailing_silence_sec), 2), dtype=np.float32))
                if raw_pcm_chunks and (not hit_stream_limit):
                    try:
                        joined = b"".join(raw_pcm_chunks)
                        even_total = len(joined) & ~1
                        if even_total >= 2:
                            unscaled_f32 = np.frombuffer(joined[:even_total], dtype=np.int16).astype(np.float32) * np.float32(1.0 / 32768.0)
                            self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, unscaled_f32)
                            if cache_enabled:
                                self.tts_cache.put_pcm(api_cache_key, unscaled_f32, FISH_PCM_SR)
                    except Exception:
                        pass
        finally:
            if ephemeral_s2_backend is not None:
                try:
                    ephemeral_s2_backend.close()
                except Exception:
                    pass

    def _abort_bridge_on_device_error(self, err_msg: str) -> None:
        self.log(err_msg)
        with self._companion_session_lock:
            self._audio_session_id += 1
            if self.companion_running:
                self._companion_session_id += 1
        self.running = False
        was_companion = bool(self.companion_running)
        if was_companion:
            self.companion_running = False
            self._companion_session_ready = False
            self._companion_cancel_event.set()
            with self._turn_interrupt_lock:
                self._active_turn_interrupt.set()
                self._drain_companion_turn_queue()
            self._companion_turn_wakeup.set()
            self._abort_active_browser_prompt()
            self._barge_in_ducking = False
            self.mic_stt.stop()
            self.companion_sm.stop_session()
            self.gemini_mgr.invalidate_session()
            try:
                self._finalize_active_memory_session(run_summary=not getattr(self, "_closing", False))
            except Exception:
                pass
        self._ringback_state.stop()
        self.abort_current_playback()
        ex = self.tts_executor
        self.tts_executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        cname = self.current_char.get("name_kr", self.current_char_id)

        def _reset_ui() -> None:
            try:
                self._set_call_ui_state("idle")
                if hasattr(self, "btn_companion_toggle"):
                    self.btn_companion_toggle.config(text="▶️ AI 보이스 대화 시작", bg="#16a34a")
                    self.companion_state_var.set(f"⚠️ 장치 오류: {err_msg}")
                self._set_live_mic_bar_visual(0, "#64748B", text_fg="#94A3B8", text="🎤 마이크 중지됨")
            except Exception:
                pass

        self._schedule_ui(_reset_ui)

    def _audio_player_loop(
        self,
        *,
        audio_sid: int | None = None,
        companion_sid: int | None = None,
    ) -> None:
        """Keep Stereo OutputStream open with live switching & USB-unplug recovery."""
        stream: sd.OutputStream | None = None
        play_sr = FISH_PCM_SR
        idle_zeros = np.zeros((int(play_sr * 0.008), 2), dtype=np.float32)
        active_lbl = ""

        def _session_still_active() -> bool:
            if not self._is_audio_pipeline_active():
                return False
            if audio_sid is not None and audio_sid != self._audio_session_id:
                return False
            if companion_sid is not None and (not self.companion_running or companion_sid != self._companion_session_id):
                return False
            return True

        def _primary_candidates(preferred_lbl: str) -> list[tuple[str, str]]:
            all_outs = list(self.out_map.keys())
            api_order = lambda s: (0 if "mme" in s.lower() else (1 if "directsound" in s.lower() else 2))
            seen: set[str] = set()
            cands: list[tuple[str, str]] = []

            def _add_with_alts(ui_lbl: str) -> None:
                if not ui_lbl:
                    return
                if ui_lbl in self.out_map and ui_lbl not in seen:
                    seen.add(ui_lbl)
                    cands.append((ui_lbl, ui_lbl))
                alts = [
                    alt
                    for alt in all_outs
                    if alt != ui_lbl
                    and alt not in seen
                    and match_device_label_by_name(ui_lbl, [alt], require_same_api=False) is not None
                ]
                alts.sort(key=api_order)
                for alt in alts:
                    seen.add(alt)
                    cands.append((alt, ui_lbl))

            _add_with_alts(preferred_lbl)
            for p_lbl in self.primary_outputs:
                if p_lbl != preferred_lbl:
                    _add_with_alts(p_lbl)
            return cands

        live_rs_key: tuple[int, int, int] | None = None
        live_rs_l: StreamingPolyphaseResampler | None = None
        live_rs_r: StreamingPolyphaseResampler | None = None

        def _reset_live_resampler() -> None:
            nonlocal live_rs_key, live_rs_l, live_rs_r
            live_rs_key = None
            live_rs_l = None
            live_rs_r = None

        def _flush_live_resampler(target_stream: sd.OutputStream | None, cur_sr: int) -> None:
            nonlocal live_rs_key, live_rs_l, live_rs_r
            if live_rs_l is None or live_rs_key is None or target_stream is None:
                _reset_live_resampler()
                return
            _src_sr, out_sr, rs_gen = live_rs_key
            if out_sr != cur_sr or rs_gen != self.playback_gen_id or self.stop_playback_flag.is_set():
                _reset_live_resampler()
                return
            try:
                fl_l = live_rs_l.flush()
                if live_rs_r is not None:
                    fl_r = live_rs_r.flush()
                    n = min(fl_l.size, fl_r.size)
                    if n > 0:
                        tail_st = np.column_stack([soft_limit_pcm_f32(fl_l[:n]), soft_limit_pcm_f32(fl_r[:n])])
                        target_stream.write(tail_st * 0.25 if self._barge_in_ducking else tail_st)
                elif fl_l.size > 0:
                    tail_st = _mono_to_stereo(soft_limit_pcm_f32(fl_l))
                    target_stream.write(tail_st * 0.25 if self._barge_in_ducking else tail_st)
            finally:
                _reset_live_resampler()

        def _open_primary(lbl: str) -> bool:
            nonlocal stream, play_sr, idle_zeros, active_lbl
            _reset_live_resampler()
            self._close_pa_stream(stream)
            stream = None
            last_exc: Exception | None = None
            for open_lbl, ui_lbl in _primary_candidates(lbl):
                try:
                    stream, play_sr, _ = self._open_device_stereo_stream(
                        open_lbl, preferred_sr=FISH_PCM_SR, blocksize=512
                    )
                    idle_zeros = np.zeros((int(play_sr * 0.008), 2), dtype=np.float32)
                    self._active_play_sr = play_sr
                    self._active_need_resample = play_sr != FISH_PCM_SR
                    self._output_stream_ready.set()
                    active_lbl = ui_lbl
                    if ui_lbl != lbl:
                        self._schedule_ui(lambda v=ui_lbl: self.out_choice_var.set(v))
                    self.log(f"🎧 [캐릭터 음성 출력 연결] '{open_lbl}' @ {play_sr}Hz 준비 완료")
                    return True
                except Exception as exc:
                    last_exc = exc
            self.log(f"[출력 장치 오류] {last_exc or lbl}")
            return False

        if not _session_still_active():
            self._output_stream_ready.set()
            return
        init_out_lbl = str(self._read_tk_var_safe("out_choice_var", self._live_out_choice) or "")
        if not _open_primary(init_out_lbl):
            self._output_stream_ready.set()
            if _session_still_active():
                self._abort_bridge_on_device_error("[출력 장치 오류] 사용 가능한 스피커/이어폰을 열지 못했습니다.")
            return

        consec_write_errs = 0
        try:
            while _session_still_active():
                desired_lbl = str(self._read_tk_var_safe("out_choice_var", self._live_out_choice) or "")
                if desired_lbl and desired_lbl != active_lbl:
                    if not _open_primary(desired_lbl):
                        if _session_still_active():
                            self._abort_bridge_on_device_error(f"[출력 장치 오류] '{desired_lbl}' 전환 실패")
                        break

                try:
                    q_wait = 0.022 if time.monotonic() < self._active_audio_playing_until else 0.008
                    try:
                        gen_id, raw_chunk = self.pcm_play_queue.get(timeout=q_wait)
                        has_item = True
                    except queue.Empty:
                        has_item = False
                        gen_id, raw_chunk = 0, None

                    if not _session_still_active():
                        break

                    if has_item:
                        if gen_id != self.playback_gen_id or self.stop_playback_flag.is_set():
                            _reset_live_resampler()
                            continue
                        if self._call_ui_state == "calling":
                            self._complete_call_connection_from_audio_thread(
                                stream,
                                play_sr,
                                expected_session_id=companion_sid,
                                expected_audio_sid=audio_sid,
                            )
                        if isinstance(raw_chunk, dict):
                            _flush_live_resampler(stream, play_sr)
                            if raw_chunk.get("type") == "subtitle_start":
                                self._schedule_subtitle_from_playback(raw_chunk)
                            continue
                        if (
                            isinstance(raw_chunk, tuple)
                            and len(raw_chunk) == 2
                            and isinstance(raw_chunk[0], int)
                            and isinstance(raw_chunk[1], np.ndarray)
                        ):
                            chunk_sr, stereo_chunk = raw_chunk
                        else:
                            chunk_sr, stereo_chunk = play_sr, raw_chunk

                        if chunk_sr != play_sr and isinstance(stereo_chunk, np.ndarray) and stereo_chunk.size > 0:
                            if live_rs_key != (chunk_sr, play_sr, gen_id):
                                _flush_live_resampler(stream, play_sr)
                                live_rs_key = (chunk_sr, play_sr, gen_id)
                                live_rs_l = StreamingPolyphaseResampler(chunk_sr, play_sr)
                                live_rs_r = None
                            if stereo_chunk.ndim == 2 and stereo_chunk.shape[1] >= 2:
                                if live_rs_r is None and np.array_equal(stereo_chunk[:, 0], stereo_chunk[:, 1]):
                                    out_m = live_rs_l.process(stereo_chunk[:, 0])
                                    if out_m.size == 0:
                                        continue
                                    stereo_chunk = _mono_to_stereo(soft_limit_pcm_f32(out_m))
                                else:
                                    if live_rs_r is None:
                                        live_rs_r = StreamingPolyphaseResampler(chunk_sr, play_sr)
                                    out_l = live_rs_l.process(stereo_chunk[:, 0])
                                    out_r = live_rs_r.process(stereo_chunk[:, 1])
                                    n_rs = min(out_l.size, out_r.size)
                                    if n_rs <= 0:
                                        continue
                                    stereo_chunk = np.column_stack(
                                        [soft_limit_pcm_f32(out_l[:n_rs]), soft_limit_pcm_f32(out_r[:n_rs])]
                                    )
                            else:
                                out_m = live_rs_l.process(stereo_chunk.reshape(-1))
                                if out_m.size == 0:
                                    continue
                                stereo_chunk = _mono_to_stereo(soft_limit_pcm_f32(out_m))
                        elif live_rs_l is not None:
                            _flush_live_resampler(stream, play_sr)

                        now_mono = time.monotonic()
                        chunk_dur = (
                            float(len(stereo_chunk)) / float(play_sr)
                            if (play_sr > 0 and hasattr(stereo_chunk, "__len__"))
                            else 0.0
                        )
                        self._active_audio_playing_until = max(
                            self._active_audio_playing_until,
                            now_mono + max(0.15, chunk_dur + 0.12),
                        )
                        self.watchdog.on_playback_active(now_mono)
                        if stream is not None:
                            stream.write(stereo_chunk * 0.25 if self._barge_in_ducking else stereo_chunk)
                            self._active_audio_playing_until = max(
                                self._active_audio_playing_until,
                                time.monotonic() + 0.15,
                            )
                            consec_write_errs = 0
                    else:
                        if live_rs_l is not None:
                            _flush_live_resampler(stream, play_sr)
                        if stream is not None:
                            if self._call_ui_state == "calling" and self._ringback_state.is_active:
                                vol = _safe_cfg_float(
                                    self._read_tk_var_safe("vol_var", self._live_vol),
                                    1.0,
                                    _OUTPUT_VOLUME_MIN,
                                    _OUTPUT_VOLUME_MAX,
                                )
                                ring_chunk = self._ringback_state.next_chunk(len(idle_zeros), play_sr, volume=vol)
                                stream.write(ring_chunk)
                                consec_write_errs = 0
                            else:
                                stream.write(idle_zeros)
                                consec_write_errs = 0
                except Exception as write_exc:
                    if not _session_still_active():
                        break
                    consec_write_errs += 1
                    self.log(f"[출력 스트림 복구 시도 ({consec_write_errs}/5)] {write_exc}")
                    if consec_write_errs >= 5:
                        self._abort_bridge_on_device_error(f"[출력 스트림 오류] 반복 쓰기 실패: {write_exc}")
                        break
                    self._refresh_audio_devices_data_only(reinit_portaudio=False)
                    self._schedule_ui(lambda: self.refresh_audio_devices(reinit_portaudio=False, log_info=False))
                    cur_desired = str(self._read_tk_var_safe("out_choice_var", self._live_out_choice) or "")
                    if cur_desired not in self.out_map and self.primary_outputs:
                        cur_desired = self.primary_outputs[0]
                    if not _open_primary(cur_desired):
                        if _session_still_active():
                            self._abort_bridge_on_device_error(f"[출력 스트림 오류] {write_exc}")
                        break
        finally:
            self._output_stream_ready.set()
            self._close_pa_stream(stream)

    def _surface_tts_failure_ui(
        self,
        clause_pcm_q: queue.Queue[Any],
        sub_bundle: Any,
        *,
        notice_text: str = "",
        is_fatal: bool = False,
        is_cancelled: bool = False,
        suppress_calling_error: bool = False,
    ) -> None:
        """Ensure spoken text still reaches chat/subtitles on TTS failure and surface fatal TTS auth/credit errors visibly."""
        if is_cancelled:
            return
        if sub_bundle is not None:
            clause_pcm_q.put(sub_bundle)
        safe_notice = _redact_secrets(str(notice_text or "").strip(), extra_secrets=self._active_secret_values())
        if is_fatal and safe_notice and not getattr(self, "_tts_error_notice_shown", False):
            self._tts_error_notice_shown = True
            if getattr(self, "_momotalk_char_activated", False):
                def _append_tts_err(msg: str = safe_notice) -> None:
                    self._subtitle_seq += 1
                    self._append_subtitle_entry_fast(
                        SubtitleEntry(
                            entry_id=self._subtitle_seq,
                            char_id="__system__",
                            char_name_kr="음성 합성(TTS) 안내",
                            char_name_jp="",
                            jp_text=msg,
                            kr_text=msg,
                            is_turn_start=True,
                        )
                    )

                self._schedule_ui(_append_tts_err)
            if (not suppress_calling_error) and sub_bundle is None and getattr(self, "_call_ui_state", "") == "calling":
                cur_sid = self._companion_session_id
                cur_p = self._get_ai_provider()
                cur_b = str(self.cfg.get("gemini_backend", "browser"))
                self._schedule_ui(
                    lambda sid=cur_sid, pr=cur_p, b=cur_b, d=safe_notice: self._enter_calling_error_ui(
                        sid,
                        pr,
                        backend=b,
                        title="⚠️ 음성 합성(TTS) 오류",
                        detail=d,
                    )
                )

    def _synthesize_clause_to_queue(
        self,
        my_gen: int,
        clause_no: int,
        text: str,
        t_captured: float,
        clause_rms: float,
        is_opening: bool,
        clause_pcm_q: queue.Queue[Any],
        pre_kr_future: Future[str] | None = None,
        voice_persona_key: str = "",
        turn_char: dict[str, Any] | None = None,
        subtitle_text_override: str = "",
        suppress_subtitle: bool = False,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        with self._active_tts_lock:
            self._active_tts_inflight += 1
        ov = overrides if isinstance(overrides, dict) else None
        last_sub_bundle: Any = None
        sub_bundle_built = False
        sub_emitted = False
        try:
            def _is_cancelled() -> bool:
                return (
                    (not self._is_audio_pipeline_active())
                    or my_gen != self.playback_gen_id
                    or self.stop_playback_flag.is_set()
                )

            if _is_cancelled():
                return

            if not self._output_stream_ready.is_set():
                self._output_stream_ready.wait(timeout=0.5)
                if _is_cancelled():
                    return

            if ov is not None and "streaming_speed_mode" in ov:
                speed_code = str(ov.get("streaming_speed_mode") or "expressive")
            else:
                speed_lbl = str(self._read_tk_var_safe("speed_mode_var", self._live_speed_mode_lbl) or "")
                speed_code = SPEED_LABEL_TO_CODE.get(speed_lbl, str(self.cfg.get("streaming_speed_mode", "expressive") or "expressive"))
            fish_lat = "normal" if speed_code == "full_turn" else "balanced"
            c = turn_char if isinstance(turn_char, dict) else self.current_char
            cname = c.get("name_kr", c.get("id", self.current_char_id))
            t_req = time.time()
            play_sr = int(getattr(self, "_active_play_sr", FISH_PCM_SR) or FISH_PCM_SR)
            need_resample = play_sr != FISH_PCM_SR
            raw_vol = ov.get("output_volume", self.cfg.get("output_volume", 1.0)) if ov is not None else self.cfg.get("output_volume", 1.0)
            vol = _safe_cfg_float(raw_vol, 1.0, _OUTPUT_VOLUME_MIN, _OUTPUT_VOLUME_MAX)
            cache_enabled = self._is_tts_cache_enabled(overrides=ov)
            eff_fish_api_key = (
                str(ov.get("fish_api_key", "") or "").strip()
                if (ov is not None and "fish_api_key" in ov)
                else str(self.cfg.get("fish_api_key", "") or "").strip()
            )

            def _make_sub_bundle(clean_jp_txt: str) -> dict[str, Any] | None:
                nonlocal last_sub_bundle, sub_bundle_built
                if suppress_subtitle:
                    return None
                if sub_bundle_built:
                    return last_sub_bundle
                sub_src = str(subtitle_text_override or clean_jp_txt or "").strip()
                if not sub_src:
                    return None
                last_sub_bundle = self._prepare_subtitle_bundle(
                    sub_src,
                    c,
                    is_turn_start=bool(is_opening),
                    pre_kr_future=pre_kr_future,
                )
                sub_bundle_built = True
                return last_sub_bundle

            sig_cid, sig_lang, sig_segments, sig_vprefix = self._resolve_signature_segments(
                c,
                text,
                voice_persona_key=voice_persona_key,
                overrides=ov,
            )
            has_sig = any(seg.kind == "sig" for seg in sig_segments)
            if not has_sig:
                sub_emitted = self._synthesize_clause_tts_segment_to_queue(
                    my_gen=my_gen,
                    clause_no=clause_no,
                    text=text,
                    t_captured=t_captured,
                    t_req=t_req,
                    clause_rms=clause_rms,
                    clause_pcm_q=clause_pcm_q,
                    voice_persona_key=voice_persona_key,
                    c=c,
                    cname=cname,
                    speed_code=speed_code,
                    fish_lat=fish_lat,
                    play_sr=play_sr,
                    need_resample=need_resample,
                    vol=vol,
                    cache_enabled=cache_enabled,
                    eff_fish_api_key=eff_fish_api_key,
                    ov=ov,
                    is_cancelled_fn=_is_cancelled,
                    make_sub_bundle_fn=_make_sub_bundle,
                    suppress_subtitle=suppress_subtitle,
                    trailing_silence_sec=0.025,
                    sig_cid=sig_cid,
                    sig_lang=sig_lang,
                )
                return

            full_clean = strip_voice_persona_tags(text).strip()
            full_sub_bundle = _make_sub_bundle(full_clean)
            ov_steam = str(ov.get("steam_game_dir", "") or "").strip() if ov is not None else ""
            n_segs = len(sig_segments)
            for seg_idx, seg in enumerate(sig_segments):
                if _is_cancelled():
                    break
                is_last = seg_idx == (n_segs - 1)
                seg_tail = 0.025 if is_last else 0.0
                if seg_idx > 0 and DEFAULT_INTER_SEGMENT_GAP_SEC > 0.0:
                    clause_pcm_q.put(
                        (int(play_sr), np.zeros((int(play_sr * DEFAULT_INTER_SEGMENT_GAP_SEC), 2), dtype=np.float32))
                    )
                if seg.kind == "sig":
                    clip_res = self.signature_clip_manager.get_clip_pcm(
                        sig_cid,
                        sig_lang,
                        seg.clip_key,
                        target_active_rms=self._get_tts_active_rms(sig_cid, sig_lang),
                        steam_dir_override=ov_steam or None,
                    )
                    if clip_res is not None:
                        clip_f32, clip_sr = clip_res
                        ttfa = time.time() - t_req
                        e2e = time.time() - t_captured
                        log_line = (
                            f"🎵 [{cname} 발화 #{clause_no} (원본 시그니처 보이스 '{seg.label}' | ⚡{ttfa:.2f}s | 총 {e2e:.2f}s)] "
                            f"{seg.text}"
                        )
                        self._emit_mono_pcm_to_clause_queue(
                            clip_f32,
                            clip_sr,
                            my_gen=my_gen,
                            play_sr=play_sr,
                            vol=vol,
                            clause_pcm_q=clause_pcm_q,
                            sub_bundle=(full_sub_bundle if not sub_emitted else None),
                            log_line=log_line,
                            trailing_silence_sec=seg_tail,
                        )
                        sub_emitted = True
                        continue

                seg_sub_emitted = self._synthesize_clause_tts_segment_to_queue(
                    my_gen=my_gen,
                    clause_no=clause_no,
                    text=f"{sig_vprefix}{seg.text}",
                    t_captured=t_captured,
                    t_req=time.time(),
                    clause_rms=clause_rms,
                    clause_pcm_q=clause_pcm_q,
                    voice_persona_key=voice_persona_key,
                    c=c,
                    cname=cname,
                    speed_code=speed_code,
                    fish_lat=fish_lat,
                    play_sr=play_sr,
                    need_resample=need_resample,
                    vol=vol,
                    cache_enabled=cache_enabled,
                    eff_fish_api_key=eff_fish_api_key,
                    ov=ov,
                    is_cancelled_fn=_is_cancelled,
                    make_sub_bundle_fn=(lambda _txt, sb=full_sub_bundle: sb) if not sub_emitted else (lambda _txt: None),
                    suppress_subtitle=(suppress_subtitle or sub_emitted),
                    trailing_silence_sec=seg_tail,
                    sig_cid=sig_cid,
                    sig_lang=sig_lang,
                )
                sub_emitted = sub_emitted or seg_sub_emitted
        except Exception as exc:
            self.log(f"[TTS 스트리밍 오류] {exc}")
            if not sub_emitted and last_sub_bundle is not None:
                self._surface_tts_failure_ui(
                    clause_pcm_q,
                    last_sub_bundle,
                    is_fatal=False,
                    is_cancelled=(
                        (not self._is_audio_pipeline_active())
                        or my_gen != self.playback_gen_id
                        or self.stop_playback_flag.is_set()
                    ),
                    suppress_calling_error=suppress_subtitle,
                )
        finally:
            clause_pcm_q.put(None)
            with self._active_tts_lock:
                self._active_tts_inflight = max(0, self._active_tts_inflight - 1)

    def _synthesize_clause_tts_segment_to_queue(
        self,
        *,
        my_gen: int,
        clause_no: int,
        text: str,
        t_captured: float,
        t_req: float,
        clause_rms: float,
        clause_pcm_q: queue.Queue[Any],
        voice_persona_key: str,
        c: dict[str, Any],
        cname: str,
        speed_code: str,
        fish_lat: str,
        play_sr: int,
        need_resample: bool,
        vol: float,
        cache_enabled: bool,
        eff_fish_api_key: str,
        ov: dict[str, Any] | None,
        is_cancelled_fn: Any,
        make_sub_bundle_fn: Any,
        suppress_subtitle: bool,
        trailing_silence_sec: float = 0.025,
        sig_cid: str = "",
        sig_lang: str = "JP",
    ) -> bool:
        ephemeral_s2_backend: _br_attr("ColabS2ProBackend") | None = None
        sub_emitted = False
        _is_cancelled = is_cancelled_fn
        _make_sub_bundle = make_sub_bundle_fn
        try:
            # 0) Dedicated Google Colab Fish Audio S2-Pro Server path (Option B: Free / Unlimited / Zero Congestion)
            if self._is_colab_s2pro_enabled(overrides=ov):
                ephemeral_s2_backend = self._make_ephemeral_colab_backend(ov)
                s2_dir = self._build_colab_s2pro_tts_context(
                    text,
                    clause_rms=clause_rms,
                    voice_persona_key=voice_persona_key,
                    char_override=c,
                    overrides=ov,
                )
                clean_jp = str(s2_dir.get("clean_text") or "").strip()
                tts_text = str(s2_dir.get("tts_text") or clean_jp).strip()
                sub_bundle = _make_sub_bundle(clean_jp)
                s2_cache_key = self._compute_tts_cache_key(s2_dir, "colab_s2pro", tts_text)
                if cache_enabled:
                    try:
                        cached_s2 = self.tts_cache.get_pcm(s2_cache_key)
                    except Exception:
                        cached_s2 = None
                    if cached_s2 is not None:
                        self._record_tts_active_rms(sig_cid or str(s2_dir.get("voice_slot_id") or ""), sig_lang, cached_s2[0])
                        ttfa = time.time() - t_req
                        e2e = time.time() - t_captured
                        vp_lbl = f" 🎭{s2_dir['voice_persona_label']}" if s2_dir.get("voice_persona_label") else ""
                        gpu_short = self._format_short_gpu_label(self._resolve_active_colab_gpu_name())
                        gpu_tag = f" ({gpu_short})" if gpu_short else ""
                        log_line = (
                            f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} (☁️ Colab S2-Pro{gpu_tag} ⚡캐시 | TTS {ttfa:.2f}s | 총 {e2e:.2f}s)] "
                            f"{s2_dir['clean_text']}"
                        )
                        self._emit_mono_pcm_to_clause_queue(
                            cached_s2[0],
                            cached_s2[1],
                            my_gen=my_gen,
                            play_sr=play_sr,
                            vol=vol,
                            clause_pcm_q=clause_pcm_q,
                            sub_bundle=sub_bundle,
                            log_line=log_line,
                            trailing_silence_sec=trailing_silence_sec,
                        )
                        if ephemeral_s2_backend is None:
                            self._schedule_ui(self._update_tts_engine_pills)
                        sub_emitted = True
                        return sub_emitted

                s2_started = False
                try:
                    def _on_clause_start(cushion_sec: float, buf_sec: float, reached_eof: bool) -> None:
                        nonlocal sub_emitted, s2_started
                        s2_started = True
                        ttfa = time.time() - t_req
                        e2e = time.time() - t_captured
                        act_lbl = f"{s2_dir['s2_tag']} " if s2_dir.get("s2_tag") else ""
                        vp_lbl = f" 🎭{s2_dir['voice_persona_label']}" if s2_dir.get("voice_persona_label") else ""
                        gpu_short = self._format_short_gpu_label(self._resolve_active_colab_gpu_name())
                        gpu_tag = f" ({gpu_short})" if gpu_short else ""
                        if cushion_sec > 0.0:
                            buf_tag = f" | 적응버퍼 {buf_sec:.1f}s/{cushion_sec:.1f}s{'(EOF)' if reached_eof else ''} {ttfa:.2f}s"
                        else:
                            buf_tag = f" | TTS {ttfa:.2f}s"
                        self.log(
                            f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} (☁️ Colab S2-Pro{gpu_tag} {act_lbl}temp={s2_dir['temperature']:.2f}{buf_tag} | 총 {e2e:.2f}s)] {s2_dir['clean_text']}"
                        )
                        if sub_bundle is not None:
                            clause_pcm_q.put(sub_bundle)
                            sub_emitted = True

                    got_any = self._stream_colab_s2pro_adaptive(
                        tts_text=tts_text,
                        s2_dir=s2_dir,
                        speed_code=speed_code,
                        play_sr=play_sr,
                        vol=vol,
                        cache_enabled=cache_enabled,
                        s2_cache_key=s2_cache_key,
                        cancel_check=_is_cancelled,
                        on_playback_start=_on_clause_start,
                        emit_stereo=lambda arr, _sr=play_sr: clause_pcm_q.put((_sr, arr)),
                        trailing_silence_sec=trailing_silence_sec,
                        backend_override=ephemeral_s2_backend,
                    )
                    if got_any or _is_cancelled():
                        return sub_emitted
                    if not eff_fish_api_key and not self._is_fish_mcp_authenticated():
                        self.log("☁️ [Colab S2-Pro 빈 오디오] 서버가 유효한 오디오를 반환하지 않았습니다 (대체 Fish 키/MCP 미설정).")
                        self._surface_tts_failure_ui(
                            clause_pcm_q,
                            sub_bundle if not sub_emitted else None,
                            notice_text="",
                            is_fatal=False,
                            is_cancelled=_is_cancelled(),
                            suppress_calling_error=suppress_subtitle,
                        )
                        sub_emitted = True
                        return sub_emitted
                except _br_attr("ColabS2ProAuthError", _NoColabError) as exc:
                    self.log(f"🔑 [Colab S2-Pro 인증 오류] {exc} (⚙️ 설정 -> 1단계에서 인증 토큰 확인)")
                    self._surface_tts_failure_ui(
                        clause_pcm_q,
                        sub_bundle if not sub_emitted else None,
                        notice_text="🔑 Colab S2-Pro 서버 인증 토큰이 올바르지 않습니다. ⚙️ 설정 → 1단계에서 토큰을 확인해 주세요.",
                        is_fatal=True,
                        is_cancelled=_is_cancelled(),
                        suppress_calling_error=suppress_subtitle,
                    )
                    sub_emitted = True
                    return sub_emitted
                except (_br_attr("ColabS2ProUnavailableError", _NoColabError), _br_attr("ColabS2ProError", _NoColabError)) as exc:
                    if ephemeral_s2_backend is None and not self._colab_s2pro_offline_warned:
                        self._colab_s2pro_offline_warned = True
                        self._schedule_ui(self._refresh_companion_badges)
                        self.log(f"☁️ [Colab S2-Pro 서버 오류] {exc} -> 기존 Fish API/MCP가 있으면 자동 폴백합니다.")
                    else:
                        self.log(f"[Colab S2-Pro 폴백] {exc}")
                    if s2_started:
                        return sub_emitted
                    if _is_cancelled() or (not eff_fish_api_key and not self._is_fish_mcp_authenticated()):
                        self._surface_tts_failure_ui(
                            clause_pcm_q,
                            sub_bundle if not sub_emitted else None,
                            notice_text=f"☁️ Colab S2-Pro 서버 연결 오류로 음성을 재생하지 못했습니다 ({exc}). 서버 상태 또는 Fish Audio 키를 확인해 주세요.",
                            is_fatal=True,
                            is_cancelled=_is_cancelled(),
                            suppress_calling_error=suppress_subtitle,
                        )
                        sub_emitted = True
                        return sub_emitted

            # 1) Direct Fish MCP path (when MCP primary mode is ON, or fish_api_key is empty & MCP signed in)
            if self._should_prefer_fish_mcp(overrides=ov):
                mcp_dir = self._build_mcp_tts_context(
                    text,
                    clause_rms=clause_rms,
                    voice_persona_key=voice_persona_key,
                    char_override=c,
                    overrides=ov,
                )
                clean_jp = str(mcp_dir.get("clean_text") or "").strip()
                sub_bundle = _make_sub_bundle(clean_jp)
                mcp_res = self._synthesize_via_mcp_cached(
                    mcp_dir, cancel_check=_is_cancelled, cache_enabled_override=cache_enabled
                )
                if mcp_res is not None:
                    pcm_f32, src_sr, from_cache, n_bytes = mcp_res
                    self._record_tts_active_rms(sig_cid or str(mcp_dir.get("voice_slot_id") or ""), sig_lang, pcm_f32)
                    ttfa = time.time() - t_req
                    e2e = time.time() - t_captured
                    vp_lbl = f" 🎭{mcp_dir['voice_persona_label']}" if mcp_dir.get("voice_persona_label") else ""
                    badge = "⚡ 캐시 0B" if from_cache else f"🌐 MCP {n_bytes}B"
                    log_line = (
                        f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} ({badge} | TTS {ttfa:.2f}s | 총 {e2e:.2f}s)] "
                        f"{mcp_dir['clean_text']}"
                    )
                    self._emit_mono_pcm_to_clause_queue(
                        pcm_f32,
                        src_sr,
                        my_gen=my_gen,
                        play_sr=play_sr,
                        vol=vol,
                        clause_pcm_q=clause_pcm_q,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                    sub_emitted = True
                    return sub_emitted
                if _is_cancelled() or not eff_fish_api_key:
                    self._surface_tts_failure_ui(
                        clause_pcm_q,
                        sub_bundle if not sub_emitted else None,
                        notice_text=self._last_mcp_tts_error_msg or "⚠️ Fish Audio MCP 음성 합성에 실패했습니다. ⚙️ 설정에서 인증/크레딧을 확인해 주세요.",
                        is_fatal=True,
                        is_cancelled=_is_cancelled(),
                        suppress_calling_error=suppress_subtitle,
                    )
                    sub_emitted = True
                    return sub_emitted

            # 2) Direct Fish Cloud API path (with local TTS disk cache lookup + HTTP 402/429/404/410 MCP fallback)
            headers, payload_bytes, _, dir_info = self._build_fish_request(
                text,
                latency_mode=fish_lat,
                clause_rms=clause_rms,
                voice_persona_key=voice_persona_key,
                char_override=c,
                overrides=ov,
            )
            clean_jp = str(dir_info.get("clean_text") or "").strip()
            sub_bundle = _make_sub_bundle(clean_jp)
            api_cache_key = self._compute_tts_cache_key(
                dir_info,
                f"fish_api:{dir_info.get('model_header', 's3-pro-free')}",
                str(dir_info.get("tts_text") or ""),
            )
            if cache_enabled:
                try:
                    cached_api = self.tts_cache.get_pcm(api_cache_key)
                except Exception:
                    cached_api = None
                if cached_api is not None:
                    self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, cached_api[0])
                    ttfa = time.time() - t_req
                    e2e = time.time() - t_captured
                    vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                    fish_lbl = self._friendly_fish_model_label(str(dir_info.get("model_header") or "s3-pro-free"))
                    log_line = (
                        f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} (🐟 Fish {fish_lbl} ⚡ 캐시 0B | TTS {ttfa:.2f}s | 총 {e2e:.2f}s)] "
                        f"{dir_info['clean_text']}"
                    )
                    self._emit_mono_pcm_to_clause_queue(
                        cached_api[0],
                        cached_api[1],
                        my_gen=my_gen,
                        play_sr=play_sr,
                        vol=vol,
                        clause_pcm_q=clause_pcm_q,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                    sub_emitted = True
                    return sub_emitted

            pcm_scale = np.float32(vol / 32768.0)
            resampler = StreamingPolyphaseResampler(FISH_PCM_SR, play_sr) if need_resample else None
            fade_tail_n = max(4, int(play_sr * 0.004))
            tail_hold = np.empty(0, dtype=np.float32)

            first_chunk = True
            first_emitted = True
            leftover = b""
            tts_url = _validate_fish_api_url(FISH_TTS_URL)
            total_pcm_bytes = 0
            hit_stream_limit = False
            fallback_status: int | None = None
            raw_pcm_chunks: list[bytes] = []
            track_rms = has_signature_specs(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang)

            with self.http_client.stream("POST", tts_url, headers=headers, content=payload_bytes) as resp:
                self.last_http_activity = time.time()
                if resp.status_code != 200:
                    err_body = _read_bounded_httpx_error(resp, MAX_HTTP_ERROR_BYTES)
                    self.log(f"[Fish TTS 오류 HTTP {resp.status_code}] {err_body[:220]}")
                    if resp.status_code in FISH_MCP_FALLBACK_HTTP_STATUSES and self._can_fallback_to_fish_mcp(overrides=ov):
                        fallback_status = int(resp.status_code)
                    else:
                        sc = int(resp.status_code)
                        if sc in (401, 403):
                            tts_notice = f"🔑 Fish Audio API 키가 올바르지 않거나 만료되었습니다 (HTTP {sc}). ⚙️ 설정 → 1단계에서 API 키를 확인해 주세요."
                        elif sc == 402:
                            tts_notice = "💳 Fish Audio 크레딧이 부족합니다 (HTTP 402). fish.audio 잔액을 충전하거나 ⚙️ 설정에서 MCP 웹 크레딧을 연동해 주세요."
                        elif sc == 429:
                            tts_notice = "⏳ Fish Audio 요청 한도(HTTP 429)에 도달했습니다. 잠시 후 다시 말씀하시거나 ⚙️ 설정에서 크레딧·MCP 연동을 확인해 주세요."
                        else:
                            tts_notice = f"⚠️ Fish Audio 음성 합성 오류 (HTTP {sc}): {err_body[:140]}"
                        self._surface_tts_failure_ui(
                            clause_pcm_q,
                            sub_bundle if not sub_emitted else None,
                            notice_text=tts_notice,
                            is_fatal=(sc in (401, 402, 403, 429)),
                            is_cancelled=_is_cancelled(),
                            suppress_calling_error=suppress_subtitle,
                        )
                        sub_emitted = True
                        return sub_emitted
                else:
                    for chunk in resp.iter_bytes(chunk_size=2048):
                        if _is_cancelled():
                            break
                        if not chunk:
                            continue
                        total_pcm_bytes += len(chunk)
                        if total_pcm_bytes > MAX_TTS_STREAM_BYTES:
                            hit_stream_limit = True
                            self.log(f"[Fish TTS 보안 경고] 단일 스트림 크기 한도({MAX_TTS_STREAM_BYTES} bytes) 초과로 중단했습니다.")
                            break
                        if cache_enabled or track_rms:
                            raw_pcm_chunks.append(chunk)
                        if first_chunk:
                            first_chunk = False
                            ttfa = time.time() - t_req
                            e2e = time.time() - t_captured
                            act_lbl = f"{dir_info['s2_tag']} " if dir_info["s2_tag"] else ""
                            vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                            lat_badge = "⚡" if fish_lat == "balanced" else "✨"
                            fish_lbl = self._friendly_fish_model_label(str(dir_info.get("model_header") or "s3-pro-free"))
                            self.log(
                                f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} (🐟 Fish {fish_lbl} {act_lbl}temp={dir_info['temperature']:.2f} spd={float(dir_info.get('speed', 1.0)):.2f}x | {lat_badge}TTS {ttfa:.2f}s | 총 {e2e:.2f}s)] {dir_info['clean_text']}"
                            )
                            if sub_bundle is not None:
                                clause_pcm_q.put(sub_bundle)
                                sub_emitted = True

                        buf = leftover + chunk
                        even_len = len(buf) & ~1
                        if even_len == 0:
                            leftover = buf
                            continue
                        leftover = buf[even_len:]

                        pcm_i16 = np.frombuffer(buf[:even_len], dtype=np.int16)
                        audio_f32 = pcm_i16.astype(np.float32)
                        audio_f32 *= pcm_scale
                        if resampler is not None:
                            audio_f32 = resampler.process(audio_f32)
                            if audio_f32.size == 0:
                                continue
                        else:
                            if tail_hold.size:
                                audio_f32 = np.concatenate([tail_hold, audio_f32])
                            if audio_f32.size <= fade_tail_n:
                                tail_hold = audio_f32
                                continue
                            tail_hold = audio_f32[-fade_tail_n:]
                            audio_f32 = audio_f32[:-fade_tail_n]
                        if first_emitted:
                            audio_f32 = _apply_micro_fade_1d(audio_f32, play_sr, fade_in=True, fade_ms=4.0)
                            first_emitted = False
                        np.clip(audio_f32, -0.985, 0.985, out=audio_f32)
                        clause_pcm_q.put((int(play_sr), _mono_to_stereo(audio_f32)))

            if fallback_status is not None:
                if not self._fish_mcp_fallback_logged:
                    self._fish_mcp_fallback_logged = True
                    cs_lbl = "ON" if bool(self.cfg.get("fish_credit_saver_mode", True)) else "OFF"
                    self.log(
                        f"🔄 [Fish Audio MCP 자동 전환] Fish API HTTP {fallback_status} 오류로 공식 MCP 웹 크레딧으로 자동 전환합니다! "
                        f"(크레딧 절약 모드: {cs_lbl})"
                    )
                mcp_res = self._synthesize_via_mcp_cached(
                    dir_info, cancel_check=_is_cancelled, cache_enabled_override=cache_enabled
                )
                if mcp_res is not None:
                    pcm_f32, src_sr, from_cache, n_bytes = mcp_res
                    self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, pcm_f32)
                    ttfa = time.time() - t_req
                    e2e = time.time() - t_captured
                    vp_lbl = f" 🎭{dir_info['voice_persona_label']}" if dir_info.get("voice_persona_label") else ""
                    badge = "⚡ 캐시 0B" if from_cache else f"🌐 MCP 전환 {n_bytes}B"
                    log_line = (
                        f"🔊 [{cname}{vp_lbl} 발화 #{clause_no} ({badge} | TTS {ttfa:.2f}s | 총 {e2e:.2f}s)] "
                        f"{dir_info['clean_text']}"
                    )
                    self._emit_mono_pcm_to_clause_queue(
                        pcm_f32,
                        src_sr,
                        my_gen=my_gen,
                        play_sr=play_sr,
                        vol=vol,
                        clause_pcm_q=clause_pcm_q,
                        sub_bundle=sub_bundle,
                        log_line=log_line,
                        trailing_silence_sec=trailing_silence_sec,
                    )
                    sub_emitted = True
                else:
                    self._surface_tts_failure_ui(
                        clause_pcm_q,
                        sub_bundle if not sub_emitted else None,
                        notice_text=self._last_mcp_tts_error_msg
                        or f"⚠️ Fish Audio API(HTTP {fallback_status}) 및 MCP 전환 모두 실패해 음성을 재생하지 못했습니다.",
                        is_fatal=True,
                        is_cancelled=_is_cancelled(),
                        suppress_calling_error=suppress_subtitle,
                    )
                    sub_emitted = True
                return sub_emitted

            if not _is_cancelled():
                tail_f32 = resampler.flush() if resampler is not None else tail_hold
                if tail_f32.size > 0:
                    tail_f32 = _apply_micro_fade_1d(
                        tail_f32, play_sr, fade_in=first_emitted, fade_out=True, fade_ms=4.0
                    )
                    np.clip(tail_f32, -0.985, 0.985, out=tail_f32)
                    clause_pcm_q.put((int(play_sr), _mono_to_stereo(tail_f32)))
                if trailing_silence_sec > 0.0:
                    clause_pcm_q.put((int(play_sr), np.zeros((int(play_sr * trailing_silence_sec), 2), dtype=np.float32)))
                if raw_pcm_chunks and (not hit_stream_limit):
                    try:
                        joined = b"".join(raw_pcm_chunks)
                        even_total = len(joined) & ~1
                        if even_total >= 2:
                            unscaled_f32 = np.frombuffer(joined[:even_total], dtype=np.int16).astype(np.float32) * np.float32(1.0 / 32768.0)
                            self._record_tts_active_rms(sig_cid or str(dir_info.get("voice_slot_id") or ""), sig_lang, unscaled_f32)
                            if cache_enabled:
                                self.tts_cache.put_pcm(api_cache_key, unscaled_f32, FISH_PCM_SR)
                    except Exception:
                        pass
            return sub_emitted
        finally:
            if ephemeral_s2_backend is not None:
                try:
                    ephemeral_s2_backend.close()
                except Exception:
                    pass

    def _clause_order_drainer_loop(self, *, audio_sid: int | None = None) -> None:
        """Drain parallel-synthesized clause queues strictly in clause arrival order into pcm_play_queue."""
        while self._is_audio_pipeline_active() and (audio_sid is None or audio_sid == self._audio_session_id):
            try:
                my_gen, _clause_no, clause_pcm_q = self.ordered_clause_queue.get(timeout=0.04)
            except queue.Empty:
                continue

            while self._is_audio_pipeline_active() and (audio_sid is None or audio_sid == self._audio_session_id):
                if my_gen != self.playback_gen_id or self.stop_playback_flag.is_set():
                    break
                try:
                    item = clause_pcm_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                while self._is_audio_pipeline_active() and (audio_sid is None or audio_sid == self._audio_session_id):
                    if my_gen != self.playback_gen_id or self.stop_playback_flag.is_set():
                        break
                    try:
                        self.pcm_play_queue.put((my_gen, item), timeout=0.05)
                        break
                    except queue.Full:
                        continue

    def _tts_prefetch_loop(self, *, audio_sid: int | None = None) -> None:
        """Submit Clause N+1 to 2-worker pool immediately WHILE Clause N is still streaming/playing!"""
        while self._is_audio_pipeline_active() and (audio_sid is None or audio_sid == self._audio_session_id):
            try:
                raw_item = self.tts_queue.get(timeout=0.04)
            except queue.Empty:
                continue

            enqueued_gen: int | None = None
            turn_char: dict[str, Any] | None = None
            subtitle_text_override = ""
            suppress_subtitle = False
            test_overrides: dict[str, Any] | None = None
            if len(raw_item) >= 12:
                (
                    clause_no,
                    text,
                    t_captured,
                    clause_rms,
                    is_opening,
                    pre_kr_future,
                    voice_persona_key,
                    enqueued_gen,
                    turn_char,
                    subtitle_text_override,
                    suppress_subtitle,
                    test_overrides,
                ) = raw_item[:12]
            elif len(raw_item) >= 11:
                (
                    clause_no,
                    text,
                    t_captured,
                    clause_rms,
                    is_opening,
                    pre_kr_future,
                    voice_persona_key,
                    enqueued_gen,
                    turn_char,
                    subtitle_text_override,
                    suppress_subtitle,
                ) = raw_item[:11]
            elif len(raw_item) >= 9:
                clause_no, text, t_captured, clause_rms, is_opening, pre_kr_future, voice_persona_key, enqueued_gen, turn_char = raw_item[:9]
            elif len(raw_item) == 8:
                clause_no, text, t_captured, clause_rms, is_opening, pre_kr_future, voice_persona_key, enqueued_gen = raw_item[:8]
            elif len(raw_item) == 7:
                clause_no, text, t_captured, clause_rms, is_opening, pre_kr_future, voice_persona_key = raw_item
            elif len(raw_item) == 6:
                clause_no, text, t_captured, clause_rms, is_opening, pre_kr_future = raw_item
                voice_persona_key = ""
            else:
                clause_no, text, t_captured, clause_rms, is_opening = raw_item[:5]
                pre_kr_future = None
                voice_persona_key = ""

            with self._playback_lock:
                if enqueued_gen is None:
                    if self.stop_playback_flag.is_set():
                        continue
                    my_gen = self.playback_gen_id
                elif enqueued_gen != self.playback_gen_id:
                    continue
                else:
                    my_gen = enqueued_gen

            ex = self.tts_executor
            if ex is None:
                continue
            clause_pcm_q: queue.Queue[Any] = queue.Queue()
            self.ordered_clause_queue.put((my_gen, clause_no, clause_pcm_q))
            submit_kwargs: dict[str, Any] = {}
            if subtitle_text_override:
                submit_kwargs["subtitle_text_override"] = subtitle_text_override
            if suppress_subtitle:
                submit_kwargs["suppress_subtitle"] = True
            if isinstance(test_overrides, dict):
                submit_kwargs["overrides"] = test_overrides
            try:
                ex.submit(
                    self._synthesize_clause_to_queue,
                    my_gen,
                    clause_no,
                    text,
                    t_captured,
                    clause_rms,
                    is_opening,
                    clause_pcm_q,
                    pre_kr_future,
                    voice_persona_key,
                    turn_char,
                    **submit_kwargs,
                )
            except RuntimeError:
                clause_pcm_q.put(None)
