"""
MomoTalk Chrome, Virtualized Roster, Tools Menu & Screen Vision Mixin (`BridgeUiMixin`)
---------------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Houses main MomoTalk UI
construction, portrait/roster rendering, keyboard shortcuts, tools menu, Fish batch
sync, and integrated Screen Vision / Economics Study Board controls.
"""

from __future__ import annotations

import base64
import os
import threading
import time
import tkinter as tk
from copy import deepcopy
from tkinter import messagebox, scrolledtext, ttk
from typing import Any

import pyperclip
import requests

from src.controller.bridge_directing import (
    APP_DISPLAY_NAME,
    PATCH15_FILTER_LABEL,
    ROOT_DIR,
    _BRIDGE_LOGGER,
    _attach_hover_tooltip,
    _br_attr,
    _is_screen_vision_available,
    extract_model_id,
    save_bridge_config,
)
from src.controller.companion_state_machine import CompanionState
from src.controller.gemini_connector import (
    AI_PROVIDER_SHORT_NAMES,
    GEMINI_THINKING_LEVELS,
    normalize_ai_provider,
)
from src.controller.memory_manager import persona_variant_to_memory_track
from src.controller.persona_trait_weights import format_trait_tooltip
from src.controller.settings_dialog import (
    PERSONA_LABEL_TO_CODE,
    PERSONA_VARIANT_LABELS,
)
from src.controller.subtitle_translator import (
    SUBTITLE_MODE_LABELS,
    SUBTITLE_MODES,
    SubtitleEntry,
)
from src.utils.common import redact_secrets_safe as _redact_secrets
from src.utils.ui_scroll import (
    ScrollableFrame,
    attach_scrollable_mousewheel,
    bind_responsive_wrap,
    make_pinned_footer,
)


class BridgeUiMixin:
    """MomoTalk window layout, roster virtualization, shortcuts, tools menu, and Screen Vision UI."""

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
        h = (hex_color or "#FFFFFF").strip().lstrip("#")
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        return (255, 255, 255)

    def _get_placeholder_photo(self, size: int = 50, ring_hex: str = "#E2E8F0") -> tk.PhotoImage | None:
        """Return a single shared transparent-corner silhouette PhotoImage per (size, ring) with zero per-row cost."""
        pkey = (int(size), str(ring_hex).upper())
        cached = self._placeholder_photos.get(pkey)
        if cached is not None:
            return cached
        try:
            from src.extractor.ba_momotalk_assets import render_fallback_avatar_png

            png_bytes = render_fallback_avatar_png(
                name_kr="MomoTalk",
                school_kr="",
                size=int(size),
                bg_rgb=None,
                ring_rgb=self._hex_to_rgb(ring_hex),
            )
            photo = tk.PhotoImage(data=base64.b64encode(png_bytes).decode("ascii"))
            self._placeholder_photos[pkey] = photo
            return photo
        except Exception:
            return None

    def _resolve_momotalk_photo(
        self,
        kind: str,
        key: str,
        size: int = 50,
        bg_hex: str = "#FFFFFF",
        ring_hex: str = "#FB7390",
        enqueue: bool = True,
    ) -> tuple[tk.PhotoImage | None, bool]:
        """Return `(PhotoImage | None, is_final_cached_asset)` without blocking the UI thread on LZ4."""
        skind = str(kind)
        skey = str(key)
        isize = int(size)
        sring = str(ring_hex).upper()

        if skind == "portrait":
            cache_key: tuple[Any, ...] = (skind, skey, isize, sring)
        else:
            cache_key = (skind, skey, isize, str(bg_hex).upper(), sring)

        cached = self._momotalk_photo_cache.get(cache_key)
        if cached is not None:
            return cached, True

        ring_rgb = self._hex_to_rgb(sring)
        ch = self._resolve_portrait_char_data(skey) if skind == "portrait" else {}

        has_disk = False
        if skind == "portrait":
            has_disk = self.momotalk_assets.has_cached_portrait(ch, size=isize, bg_rgb=None, ring_rgb=ring_rgb)
        elif skind == "school":
            has_disk = self.momotalk_assets.has_cached_school_icon(skey, size=isize)
        elif skind == "ui":
            has_disk = self.momotalk_assets.has_cached_ui_icon(skey, size=isize)

        if has_disk:
            png_bytes: bytes | None = None
            if skind == "portrait":
                png_bytes = self.momotalk_assets.get_portrait_png(
                    ch, size=isize, bg_rgb=None, ring_rgb=ring_rgb, cached_only=True
                )
            elif skind == "school":
                png_bytes = self.momotalk_assets.get_school_icon_png(skey, size=isize, cached_only=True)
            elif skind == "ui":
                png_bytes = self.momotalk_assets.get_ui_icon_png(skey, size=isize, cached_only=True)
            if png_bytes:
                try:
                    photo = tk.PhotoImage(data=base64.b64encode(png_bytes).decode("ascii"))
                    self._momotalk_photo_cache[cache_key] = photo
                    return photo, True
                except Exception:
                    return None, False

        # Disk cache miss: prioritize currently visible viewport via bounded LIFO deque and return instant placeholder
        if enqueue and not getattr(self, "_closing", False):
            task_key = (skind, skey, isize, sring)
            with self._bg_asset_cond:
                if task_key != getattr(self, "_bg_asset_inflight", None):
                    if task_key in self._bg_asset_pending:
                        try:
                            self._bg_asset_deque.remove(task_key)
                        except ValueError:
                            pass
                        self._bg_asset_deque.appendleft(task_key)
                    else:
                        self._bg_asset_deque.appendleft(task_key)
                        self._bg_asset_pending.add(task_key)
                        while len(self._bg_asset_deque) > 96:
                            dropped = self._bg_asset_deque.pop()
                            self._bg_asset_pending.discard(dropped)
                self._bg_asset_cond.notify()

        if skind == "portrait":
            return self._get_placeholder_photo(isize, sring), False

        fb = self._momotalk_fallback_photo_cache.get(cache_key)
        if fb is not None:
            return fb, False

        fb_bytes: bytes | None = None
        if skind == "school":
            fb_bytes = self.momotalk_assets.get_school_icon_png(skey, size=isize, cached_only=True)
        elif skind == "ui":
            fb_bytes = self.momotalk_assets.get_ui_icon_png(skey, size=isize, cached_only=True)
        if not fb_bytes:
            return None, False
        try:
            fb_photo = tk.PhotoImage(data=base64.b64encode(fb_bytes).decode("ascii"))
            self._momotalk_fallback_photo_cache[cache_key] = fb_photo
            return fb_photo, False
        except Exception:
            return None, False

    def _get_momotalk_photo(
        self,
        kind: str,
        key: str,
        size: int = 50,
        bg_hex: str = "#FFFFFF",
        ring_hex: str = "#FB7390",
    ) -> tk.PhotoImage | None:
        photo, _ = self._resolve_momotalk_photo(kind, key, size=size, bg_hex=bg_hex, ring_hex=ring_hex, enqueue=True)
        return photo

    def _on_momotalk_assets_indexed(self) -> None:
        if getattr(self, "_closing", False):
            return
        self._refresh_visible_roster_portraits(enqueue_missing=True)
        if self._momotalk_char_activated:
            self._refresh_momotalk_header_and_cards()
        if self._call_ui_state == "calling":
            self._redraw_calling_canvas()
        if self._subtitle_entries:
            self._rerender_subtitles()

    def _build_momotalk_chrome(self) -> None:
        # Off-screen container preserving all legacy/meta controls completely invisible on main screen
        self._legacy_backing_frame = tk.Frame(self.root, bg="#f8fafc")
        self.lbl_header_title = tk.Label(self._legacy_backing_frame, text=APP_DISPLAY_NAME)
        self.lbl_gpu_status = tk.Label(self._legacy_backing_frame, text="Whisper GPU 로딩 중...")
        self.btn_hdr_browser = tk.Button(
            self._legacy_backing_frame,
            text="browser",
            command=self.toggle_gemini_browser_window,
        )

        # 1. Top MomoTalk Coral-Pink Header Bar ("MomoTalk Live" + Controls)
        hdr = tk.Frame(self.root, bg="#FB7390", padx=16, pady=8)
        hdr.pack(fill="x")
        tk.Frame(self.root, bg="#E45C7A", height=2).pack(fill="x")

        h_left = tk.Frame(hdr, bg="#FB7390")
        h_left.pack(side="left")
        momo_icon = self._get_momotalk_photo("ui", "momotalk", 26, "#FB7390")
        if momo_icon is not None:
            self._hdr_momo_icon_ref = momo_icon
            tk.Label(h_left, image=momo_icon, bg="#FB7390").pack(side="left", padx=(0, 8))
        else:
            tk.Label(h_left, text="💬", bg="#FB7390", fg="#FFFFFF", font=("Segoe UI Emoji", 14, "bold")).pack(
                side="left", padx=(0, 6)
            )
        brand_row = tk.Frame(h_left, bg="#FB7390")
        brand_row.pack(side="left")
        self.lbl_hdr_brand_main = tk.Label(
            brand_row,
            text="MomoTalk",
            font=("Malgun Gothic", 14, "bold"),
            fg="#FFFFFF",
            bg="#FB7390",
        )
        self.lbl_hdr_brand_main.pack(side="left", anchor="s")
        self.lbl_hdr_brand_live = tk.Label(
            brand_row,
            text="Live",
            font=("Malgun Gothic", 8, "bold"),
            fg="#FFE4EC",
            bg="#FB7390",
        )
        self.lbl_hdr_brand_live.pack(side="left", anchor="s", padx=(3, 0), pady=(0, 2))

        self.btn_hdr_settings = tk.Button(
            hdr,
            text="⚙️",
            command=lambda: self.open_settings_dialog(first_run=False, initial_tab=1),
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 12, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_settings.pack(side="right")
        _attach_hover_tooltip(self.btn_hdr_settings, "환경 설정 열기 (Ctrl+,)")

        self.lbl_hdr_tts_engine_badge = tk.Label(
            hdr,
            text="🐟 Fish S3 Free",
            bg="#2563EB",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            padx=9,
            pady=3,
            relief="flat",
            bd=0,
            cursor="hand2",
        )
        self.lbl_hdr_tts_engine_badge.pack(side="right", padx=(0, 6))
        self.lbl_hdr_tts_engine_badge.bind(
            "<Button-1>", lambda _e: self.open_settings_dialog(first_run=False, initial_tab=1)
        )
        _attach_hover_tooltip(self.lbl_hdr_tts_engine_badge, lambda: self._get_tts_engine_badge_tooltip())

        self.btn_hdr_tools = tk.Button(
            hdr,
            text="🧰 도구",
            command=self._open_tools_menu,
            bg="#E45C7A",
            fg="#FFFFFF",
            activebackground="#D94B6A",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            bd=0,
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_hdr_tools.pack(side="right", padx=(0, 6))
        _attach_hover_tooltip(
            self.btn_hdr_tools,
            "통합 도구 (공부 서재 · 스팀 음성 추출 · Fish 일괄 업로드 · 보이스 검색 · 로그)",
        )

        if self.is_voice_reader_available():
            self.btn_hdr_file_reader = tk.Button(
                hdr,
                text="📖 파일 낭독",
                command=self.open_voice_reader_studio,
                bg="#E45C7A",
                fg="#FFFFFF",
                activebackground="#D94B6A",
                activeforeground="#FFFFFF",
                font=("Malgun Gothic", 9, "bold"),
                relief="flat",
                bd=0,
                padx=9,
                pady=3,
                cursor="hand2",
            )
            self.btn_hdr_file_reader.pack(side="right", padx=(0, 6))
            _attach_hover_tooltip(
                self.btn_hdr_file_reader,
                "문서·텍스트 파일을 선택한 캐릭터 목소리로 읽어 WAV/MP3 녹음 파일로 저장합니다 (Ctrl+R)",
            )
        else:
            self.btn_hdr_file_reader = None
        self.btn_hdr_story_dub = None

        self.btn_hdr_jp_coach = tk.Button(
            hdr,
            text="",
            command=self.toggle_jp_beginner_coach_mode,
            relief="flat",
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_hdr_jp_coach.pack(side="right", padx=(0, 6))
        self._update_jp_coach_toggle_style()
        _attach_hover_tooltip(
            self.btn_hdr_jp_coach,
            "서툰 일본어 눈높이 배려 모드 (ON 시 쉬운 일상 일본어로 천천히 대화)",
        )

        self.reply_lang_pill = tk.Frame(hdr, bg="#E45C7A", padx=2, pady=2)
        self.reply_lang_pill.pack(side="right", padx=(0, 6))
        self.btn_hdr_lang_ja = tk.Button(
            self.reply_lang_pill,
            text="🇯🇵 일본어",
            command=lambda: self.set_reply_language("ja"),
            relief="flat",
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_lang_ja.pack(side="left", padx=(0, 2))
        self.btn_hdr_lang_ko = tk.Button(
            self.reply_lang_pill,
            text="🇰🇷 한국어",
            command=lambda: self.set_reply_language("ko"),
            relief="flat",
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_lang_ko.pack(side="left")
        self._update_reply_language_toggle_style()
        _attach_hover_tooltip(self.btn_hdr_lang_ja, "캐릭터가 원작 일본어 음성으로 대답합니다")
        _attach_hover_tooltip(self.btn_hdr_lang_ko, "캐릭터가 한국어 말투로 대답합니다")

        self.ai_provider_pill = tk.Frame(hdr, bg="#E45C7A", padx=2, pady=2)
        self.ai_provider_pill.pack(side="right", padx=(0, 6))
        self.btn_hdr_ai_gemini = tk.Button(
            self.ai_provider_pill,
            text="✨ Gemini",
            command=lambda: self.set_ai_provider("gemini"),
            relief="flat",
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_ai_gemini.pack(side="left", padx=(0, 2))
        self.btn_hdr_ai_claude = tk.Button(
            self.ai_provider_pill,
            text="🧡 Claude",
            command=lambda: self.set_ai_provider("claude"),
            relief="flat",
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_ai_claude.pack(side="left", padx=(0, 2))
        self.btn_hdr_ai_chatgpt = tk.Button(
            self.ai_provider_pill,
            text="💬 GPT",
            command=lambda: self.set_ai_provider("chatgpt"),
            relief="flat",
            bd=0,
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_ai_chatgpt.pack(side="left")
        self._update_ai_provider_toggle_style()
        _attach_hover_tooltip(self.btn_hdr_ai_gemini, "대화 AI 엔진을 Google Gemini로 전환")
        _attach_hover_tooltip(self.btn_hdr_ai_claude, "대화 AI 엔진을 Anthropic Claude로 전환")
        _attach_hover_tooltip(self.btn_hdr_ai_chatgpt, "대화 AI 엔진을 OpenAI ChatGPT로 전환")

        self.btn_hdr_login_confirm = tk.Button(
            hdr,
            text="✅ 로그인 확인",
            command=self.confirm_browser_login_async,
            bg="#FEF3C7",
            fg="#92400E",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        )
        # Packed dynamically only if interactive browser login is actively needed during a call

        self.btn_hdr_colab_gpu_release: tk.Button | None = None
        if self.is_colab_s2pro_available():
            self.btn_hdr_colab_gpu_release = tk.Button(
                hdr,
                text="🛑 GPU 반납",
                command=self.request_colab_gpu_release_ui,
                bg="#BE123C",
                fg="#FFFFFF",
                activebackground="#9F1239",
                activeforeground="#FFFFFF",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                bd=0,
                padx=9,
                pady=3,
                cursor="hand2",
            )
            _attach_hover_tooltip(
                self.btn_hdr_colab_gpu_release,
                "실행 중인 Colab S2-Pro GPU 서버를 즉시 원격 종료하고 GPU를 반납합니다 (프로그램을 닫을 때도 자동 반납됩니다)",
            )
            self._refresh_colab_gpu_release_button()

        # Pinned slim app status footer (packed BEFORE main_body so it is NEVER clipped on compact screens)
        app_footer = make_pinned_footer(
            self.root,
            bg="#F8FAFC",
            border_color="#E2E8F0",
            padx=12,
            pady=(3, 4),
        )
        self._app_footer_bar = app_footer
        lbl_ftr_hint = tk.Label(
            app_footer,
            text="Ctrl+F 검색 · Ctrl+R 파일낭독 · Ctrl+, 설정 · Ctrl+M 기억 · Ctrl+L 로그",
            bg="#F8FAFC",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            cursor="hand2",
        )
        lbl_ftr_hint.pack(side="right")
        lbl_ftr_hint.bind("<Button-1>", lambda _e: self.open_settings_dialog(first_run=False, initial_tab=1))
        _attach_hover_tooltip(lbl_ftr_hint, "단축키 안내 (클릭하면 환경 설정이 열립니다)")

        self._footer_whisper_lbl = tk.Label(
            app_footer,
            text="⏳ Whisper 준비 중...",
            bg="#F8FAFC",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            cursor="hand2",
        )
        self._footer_whisper_lbl.pack(side="right", padx=(0, 12))
        self._footer_whisper_lbl.bind("<Button-1>", lambda _e: self.open_status_log_window())
        _attach_hover_tooltip(self._footer_whisper_lbl, "로컬 Whisper 음성인식 상태 (클릭하면 진단 로그 열기)")

        lbl_ftr_backend = tk.Label(
            app_footer,
            textvariable=self.companion_backend_badge_var,
            bg="#F8FAFC",
            fg="#475569",
            font=("Malgun Gothic", 8),
            anchor="w",
            cursor="hand2",
        )
        lbl_ftr_backend.pack(side="left", fill="x", expand=True)
        lbl_ftr_backend.bind("<Button-1>", lambda _e: self.open_settings_dialog(first_run=False, initial_tab=1))
        _attach_hover_tooltip(lbl_ftr_backend, "현재 활성 AI · TTS 엔진 (클릭하면 연결 설정 열기)")

        # 2. Main 3-Column MomoTalk Shell
        main_body = tk.Frame(self.root, bg="#F3F5F8")
        main_body.pack(fill="both", expand=True)

        # Col 1: Left Dark-Slate Navigation Rail (#374254)
        self.nav_rail = tk.Frame(main_body, bg="#374254", width=54)
        self.nav_rail.pack(side="left", fill="y")
        self.nav_rail.pack_propagate(False)

        self._nav_btn_all = tk.Button(
            self.nav_rail,
            text="👤",
            command=lambda: self._set_momotalk_nav_tab("all"),
            bg="#4B586E",
            fg="#FFFFFF",
            activebackground="#4B586E",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 14, "bold"),
            relief="flat",
            bd=0,
            pady=12,
            cursor="hand2",
        )
        self._nav_btn_all.pack(fill="x", pady=(10, 4))

        self._nav_btn_star = tk.Button(
            self.nav_rail,
            text="💬",
            command=lambda: self._set_momotalk_nav_tab("recent"),
            bg="#374254",
            fg="#CBD5E1",
            activebackground="#4B586E",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 14, "bold"),
            relief="flat",
            bd=0,
            pady=12,
            cursor="hand2",
        )
        self._nav_btn_star.pack(fill="x", pady=4)
        _attach_hover_tooltip(self._nav_btn_all, "전체 학생 목록")
        _attach_hover_tooltip(self._nav_btn_star, "최근 통화한 학생 (앱 재시작 시 유지)")

        self._nav_btn_story_dub = tk.Button(
            self.nav_rail,
            text="🎧\n스토리",
            command=self.open_story_dub_dialog,
            bg="#374254",
            fg="#E2E8F0",
            activebackground="#4B586E",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            bd=0,
            pady=8,
            cursor="hand2",
        )
        self._nav_btn_story_dub.pack(fill="x", pady=4)
        _attach_hover_tooltip(
            self._nav_btn_story_dub,
            "스팀 블루 아카이브 인연·메인 스토리 일본어 풀더빙 & 원문 요미가나 오버레이 (Ctrl+Shift+D)",
        )

        btn_nav_settings = tk.Button(
            self.nav_rail,
            text="⚙️",
            command=lambda: self.open_settings_dialog(first_run=False, initial_tab=1),
            bg="#374254",
            fg="#CBD5E1",
            activebackground="#4B586E",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 13, "bold"),
            relief="flat",
            bd=0,
            pady=12,
            cursor="hand2",
        )
        btn_nav_settings.pack(side="bottom", fill="x", pady=(0, 8))
        _attach_hover_tooltip(btn_nav_settings, "환경 설정 (Ctrl+,)")

        self._nav_btn_memory = tk.Button(
            self.nav_rail,
            text="🧠",
            command=lambda: self.open_memory_note_dialog(initial_tab=0 if self._momotalk_char_activated else 1),
            bg="#374254",
            fg="#CBD5E1",
            activebackground="#4B586E",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 13, "bold"),
            relief="flat",
            bd=0,
            pady=12,
            cursor="hand2",
        )
        self._nav_btn_memory.pack(side="bottom", fill="x", pady=(0, 2))
        _attach_hover_tooltip(self._nav_btn_memory, "기억 노트 & 공통 선생님 프로필 (Ctrl+M)")

        # Col 2: Student Roster Pane (Name + Brief Status Message ONLY; adapts cleanly to compact widths)
        roster_pane = tk.Frame(main_body, bg="#FFFFFF", width=315)
        roster_pane.pack(side="left", fill="y")
        roster_pane.pack_propagate(False)
        self._roster_pane = roster_pane
        tk.Frame(main_body, bg="#DCE3EC", width=1).pack(side="left", fill="y")

        def _sync_roster_pane_width(event: Any = None) -> None:
            try:
                bw = int(getattr(event, "width", 0) or main_body.winfo_width() or 0)
                if bw <= 1:
                    return
                target_w = max(240, min(325, int(bw * 0.29)))
                cur_w = int(roster_pane.cget("width") or 315)
                if abs(cur_w - target_w) >= 6:
                    roster_pane.configure(width=target_w)
            except Exception:
                pass

        main_body.bind("<Configure>", _sync_roster_pane_width, add="+")

        r_top = tk.Frame(roster_pane, bg="#FFFFFF", padx=10, pady=10)
        r_top.pack(fill="x")

        r_title_row = tk.Frame(r_top, bg="#FFFFFF")
        r_title_row.pack(fill="x", pady=(0, 8))
        self.btn_roster_sort = tk.Button(
            r_title_row,
            text="기본순 ⇅",
            command=self._toggle_momotalk_sort,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_roster_sort.pack(side="right")
        _attach_hover_tooltip(self.btn_roster_sort, "정렬 순서 전환 (기본순 → 이름순 → 💗 현재 언어 하트순)")

        self.btn_roster_voice_filter = tk.Button(
            r_title_row,
            text="💗",
            command=self._toggle_roster_voice_filter,
            bg="#F1F5F9",
            fg="#64748B",
            activebackground="#FFEAF0",
            activeforeground="#D94B6A",
            font=("Segoe UI Emoji", 8, "bold"),
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
        )
        self.btn_roster_voice_filter.pack(side="right", padx=(0, 4))
        _attach_hover_tooltip(self.btn_roster_voice_filter, "현재 언어의 목소리(Fish Audio)가 연결된 학생만 모아보기 토글")

        self.lbl_roster_count = tk.Label(
            r_title_row,
            text="학생",
            bg="#FFFFFF",
            fg="#2A3446",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        )
        self.lbl_roster_count.pack(side="left", fill="x", expand=True)

        s_box = tk.Frame(r_top, bg="#F1F5F9", highlightbackground="#CBD5E1", highlightthickness=1, padx=6, pady=4)
        s_box.pack(fill="x")
        tk.Label(s_box, text="🔍", bg="#F1F5F9", fg="#64748B", font=("Segoe UI Emoji", 9, "bold")).pack(side="left")
        btn_search_clear = tk.Button(
            s_box,
            text="✕",
            command=self._clear_momotalk_search,
            bg="#F1F5F9",
            fg="#94A3B8",
            activebackground="#E2E8F0",
            activeforeground="#334155",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=3,
            pady=0,
            cursor="hand2",
        )
        btn_search_clear.pack(side="right")
        _attach_hover_tooltip(btn_search_clear, "검색어 지우기 (Esc)")
        self.ent_momo_search = tk.Entry(
            s_box,
            textvariable=self.search_var,
            bg="#F1F5F9",
            fg="#1E293B",
            relief="flat",
            font=("Malgun Gothic", 9),
        )
        self.ent_momo_search.pack(side="left", fill="x", expand=True, padx=4)
        self.ent_momo_search.bind("<KeyRelease>", self._on_roster_search_key_release)
        self.ent_momo_search.bind("<Escape>", lambda _e: (self._clear_momotalk_search(), "break")[1])
        self.ent_momo_search.bind("<Down>", lambda _e: (self._step_roster_selection(1), "break")[1])
        self.ent_momo_search.bind("<Up>", lambda _e: (self._step_roster_selection(-1), "break")[1])
        self.ent_momo_search.bind("<Return>", self._on_roster_search_enter)
        _attach_hover_tooltip(
            self.ent_momo_search,
            "이름·일본어명·상태메시지로 빠른 검색 (Ctrl+F · ↑/↓ 이동 · Enter 선택 · Esc 초기화)",
        )

        tk.Frame(roster_pane, bg="#E2E8F0", height=1).pack(fill="x")

        list_wrap = tk.Frame(roster_pane, bg="#FFFFFF")
        list_wrap.pack(fill="both", expand=True)
        self.roster_canvas = tk.Canvas(list_wrap, bg="#FFFFFF", highlightthickness=0, bd=0, yscrollincrement=24)
        self.roster_scroll = ttk.Scrollbar(list_wrap, orient="vertical", command=self._on_roster_yview)
        self.roster_canvas.configure(yscrollcommand=self._on_roster_canvas_yscroll)
        self.roster_scroll.pack(side="right", fill="y")
        self.roster_canvas.pack(side="left", fill="both", expand=True)
        self._roster_hover_cid: str | None = None
        self._roster_img_refs: list[tk.PhotoImage] = []
        self.roster_canvas.bind("<Configure>", lambda _e: self._render_roster_visible())
        self.roster_canvas.bind("<Button-1>", self._on_roster_canvas_click)
        self.roster_canvas.bind("<Motion>", self._on_roster_canvas_motion)
        self.roster_canvas.bind("<Leave>", lambda _e: self._set_roster_hover(None))
        self._detach_roster_wheel = attach_scrollable_mousewheel(
            self.roster_canvas,
            container=list_wrap,
            yview_widget=self.roster_canvas,
            units=2,
            on_scroll=self._scroll_roster_by_units,
            enable_keyboard=True,
        )

        # Col 3: Right Profile / Calling / Live Subtitles Pane
        self._momo_right_pane = tk.Frame(main_body, bg="#FFFFFF")
        self._momo_right_pane.pack(side="left", fill="both", expand=True)

        # Top Character Profile & Emoji Call Button Bar (pack right actions FIRST so buttons NEVER clip!)
        r_hdr = tk.Frame(self._momo_right_pane, bg="#FFFFFF", padx=14, pady=9)
        r_hdr.pack(fill="x")
        tk.Frame(self._momo_right_pane, bg="#E2E8F0", height=1).pack(fill="x")

        r_hdr_actions = tk.Frame(r_hdr, bg="#FFFFFF")
        r_hdr_actions.pack(side="right", padx=(8, 0))
        self._r_hdr_actions = r_hdr_actions

        self.btn_momotalk_call = tk.Button(
            r_hdr_actions,
            text="📞",
            command=self.toggle_momotalk_call,
            state="disabled",
            bg="#E2E8F0",
            fg="#94A3B8",
            disabledforeground="#94A3B8",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 13, "bold"),
            relief="flat",
            padx=13,
            pady=6,
            cursor="hand2",
        )
        self.btn_momotalk_call.pack(side="right")
        _attach_hover_tooltip(
            self.btn_momotalk_call,
            "통화 시작 / 종료 (🎙️ PC 마이크 모드 1)",
        )

        self.btn_momotalk_memory = tk.Button(
            r_hdr_actions,
            text="🧠",
            command=lambda: self.open_memory_note_dialog(initial_tab=0),
            state="disabled",
            bg="#F1F5F9",
            fg="#64748B",
            disabledforeground="#94A3B8",
            activebackground="#FFEAF0",
            activeforeground="#D94B6A",
            font=("Segoe UI Emoji", 12, "bold"),
            relief="flat",
            padx=9,
            pady=6,
            cursor="hand2",
        )
        self.btn_momotalk_memory.pack(side="right", padx=(0, 6))
        _attach_hover_tooltip(self.btn_momotalk_memory, "이 학생의 기억 노트 · 스냅샷 복원 · 선생님 프로필 (Ctrl+M)")

        self.btn_momotalk_traits = tk.Button(
            r_hdr_actions,
            text="🎭",
            command=self.open_persona_trait_weights_dialog,
            state="normal",
            bg="#FFF1F4",
            fg="#BE185D",
            disabledforeground="#94A3B8",
            activebackground="#FFEAF0",
            activeforeground="#BE185D",
            font=("Segoe UI Emoji", 12, "bold"),
            relief="flat",
            padx=8,
            pady=6,
            cursor="hand2",
        )
        self.btn_momotalk_traits.pack(side="right", padx=(0, 6))
        _attach_hover_tooltip(
            self.btn_momotalk_traits,
            lambda: (
                "🎭 페르소나 · 언어 · 성격 가중치 통합 설정\n"
                "(프롬프트 해석 버전 · 답변 언어 · 일본어 눈높이 모드 · 커스텀 페르소나 · 성격 슬라이더)\n\n"
                + format_trait_tooltip(
                    self.get_current_char_trait_profile(),
                    str(self.current_char.get("name_kr") or self.current_char_id or ""),
                )
            ),
        )

        self.btn_momotalk_ephemeral = tk.Button(
            r_hdr_actions,
            text="🕵️ 임시",
            command=self.toggle_temporary_call_mode,
            bg="#F1F5F9",
            fg="#64748B",
            activebackground="#FEF3C7",
            activeforeground="#92400E",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=6,
            cursor="hand2",
        )
        self.btn_momotalk_ephemeral.pack(side="right", padx=(0, 6))
        _attach_hover_tooltip(
            self.btn_momotalk_ephemeral,
            "임시 통화 토글 (ON: 대화 기록·장기 기억을 저장/주입하지 않음 · 테스트용)",
        )
        self._update_ephemeral_toggle_style()

        self.lbl_momo_mode_chip = tk.Label(
            r_hdr_actions,
            text="🎙️ PC 마이크",
            bg="#F1F5F9",
            fg="#475569",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=6,
            cursor="hand2",
        )
        self.lbl_momo_mode_chip.pack(side="right", padx=(0, 6))
        self.lbl_momo_mode_chip.bind(
            "<Button-1>", lambda _e: self.open_settings_dialog(first_run=False, initial_tab=3)
        )
        _attach_hover_tooltip(self.lbl_momo_mode_chip, lambda: self._get_bridge_mode_chip_tooltip())

        # On-demand 1-click auto voice create & link button (shown dynamically ONLY when voice link is missing)
        self.btn_momotalk_auto_voice = tk.Button(
            r_hdr_actions,
            text="✨ 목소리 생성",
            command=self._on_click_quick_auto_voice,
            bg="#FFF1F4",
            fg="#D94B6A",
            activebackground="#FECDD3",
            activeforeground="#BE185D",
            disabledforeground="#92400E",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=6,
            cursor="hand2",
        )
        _attach_hover_tooltip(
            self.btn_momotalk_auto_voice,
            lambda: self._format_missing_voice_cta_tooltip(),
        )

        self.lbl_momo_hdr_avatar = tk.Label(r_hdr, bg="#FFFFFF")
        self.lbl_momo_hdr_avatar.pack(side="left", padx=(0, 10))

        r_hdr_info = tk.Frame(r_hdr, bg="#FFFFFF")
        r_hdr_info.pack(side="left", fill="x", expand=True)
        r_hdr_name_row = tk.Frame(r_hdr_info, bg="#FFFFFF")
        r_hdr_name_row.pack(fill="x")
        self.lbl_momo_hdr_name = tk.Label(
            r_hdr_name_row,
            text="",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 12, "bold"),
            anchor="w",
        )
        self.lbl_momo_hdr_name.pack(side="left")
        self.lbl_momo_hdr_heart = tk.Label(r_hdr_name_row, bg="#FFFFFF")
        self._hdr_heart_ref: tk.PhotoImage | None = None
        _attach_hover_tooltip(
            self.lbl_momo_hdr_heart,
            lambda: self._format_voice_link_tooltip(self.current_momotalk_entry_id or self.current_char_id),
        )
        self.lbl_momo_hdr_persona_badge = tk.Label(
            r_hdr_name_row,
            text="",
            bg="#EFF6FF",
            fg="#1D4ED8",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=1,
            cursor="hand2",
        )
        self.lbl_momo_hdr_persona_badge.bind(
            "<Button-1>", lambda _e: self.open_persona_trait_weights_dialog()
        )
        _attach_hover_tooltip(
            self.lbl_momo_hdr_persona_badge,
            "현재 활성 페르소나 모드 (클릭하면 페르소나 · 언어 · 성격 가중치 통합 창이 열립니다)",
        )
        self.lbl_momo_hdr_trait_badge = tk.Label(
            r_hdr_name_row,
            text="",
            bg="#FFF1F4",
            fg="#BE185D",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=1,
            cursor="hand2",
        )
        self.lbl_momo_hdr_trait_badge.bind(
            "<Button-1>", lambda _e: self.open_persona_trait_weights_dialog()
        )
        _attach_hover_tooltip(
            self.lbl_momo_hdr_trait_badge,
            lambda: format_trait_tooltip(
                self.get_current_char_trait_profile(),
                str(self.current_char.get("name_kr") or self.current_char_id or ""),
            ),
        )
        self.lbl_momo_hdr_sub = tk.Label(
            r_hdr_info,
            text="",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 9),
            anchor="w",
        )
        self.lbl_momo_hdr_sub.pack(fill="x", pady=(1, 0))

        # Center Stack container ("idle", "calling", "connected")
        self._momo_center_stack = tk.Frame(self._momo_right_pane, bg="#F6F8FB")
        self._momo_center_stack.pack(fill="both", expand=True)

        # State 1: Idle MomoTalk View
        self._momo_idle_frame = tk.Frame(self._momo_center_stack, bg="#F6F8FB")

        self._momo_empty_logo_lbl = tk.Label(self._momo_idle_frame, bg="#F6F8FB")
        empty_momo = self._get_momotalk_photo("ui", "momotalk", 88, "#F6F8FB")
        if empty_momo is not None:
            self._empty_logo_ref = empty_momo
            self._momo_empty_logo_lbl.configure(image=empty_momo)
        self._momo_empty_logo_lbl.place(relx=0.5, rely=0.48, anchor="center")

        # Overflow-safe scrollable host for the MomoTalk student profile card
        self._momo_card_scroll = ScrollableFrame(
            self._momo_idle_frame,
            bg="#F6F8FB",
            padx=0,
            pady=0,
            bottom_pad=0,
            autohide_scrollbar=True,
        )
        # Clean in-game MomoTalk student profile card (hidden until a student is clicked)
        self._momo_card_outer = tk.Frame(
            self._momo_card_scroll.inner,
            bg="#FFFFFF",
            highlightbackground="#DCE3EC",
            highlightthickness=1,
            padx=28,
            pady=24,
        )
        self.lbl_momo_card_avatar = tk.Label(self._momo_card_outer, bg="#FFFFFF")
        self.lbl_momo_card_avatar.pack(pady=(4, 14))
        self.lbl_momo_card_heart = tk.Label(self._momo_card_outer, bg="#FFFFFF")
        self._card_heart_ref: tk.PhotoImage | None = None
        _attach_hover_tooltip(
            self.lbl_momo_card_heart,
            lambda: self._format_voice_link_tooltip(self.current_momotalk_entry_id or self.current_char_id),
        )
        self.lbl_momo_card_title = tk.Label(
            self._momo_card_outer,
            text="",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 15, "bold"),
        )
        self.lbl_momo_card_title.pack()
        self._momo_card_div = tk.Frame(self._momo_card_outer, bg="#E2E8F0", height=1)
        self._momo_card_div.pack(fill="x", pady=(10, 10))
        self.lbl_momo_card_status = tk.Label(
            self._momo_card_outer,
            text="",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 10),
            wraplength=320,
            justify="center",
        )
        self.lbl_momo_card_status.pack(pady=(0, 16))
        self.btn_momo_start_cta = tk.Button(
            self._momo_card_outer,
            text="📞",
            command=self.start_momotalk_call,
            state="disabled",
            bg="#E2E8F0",
            fg="#94A3B8",
            disabledforeground="#94A3B8",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 15, "bold"),
            relief="flat",
            padx=24,
            pady=8,
            cursor="hand2",
        )
        self.btn_momo_start_cta.pack()

        # On-demand 1-click auto voice create & link bar on profile card (hidden automatically once voice is linked)
        self._momo_card_voice_bar = tk.Frame(self._momo_card_outer, bg="#FFFFFF")
        self.btn_momo_card_auto_voice = tk.Button(
            self._momo_card_voice_bar,
            text="✨ 목소리 자동 생성 · 연결",
            command=self._on_click_quick_auto_voice,
            bg="#FFF1F4",
            fg="#D94B6A",
            activebackground="#FECDD3",
            activeforeground="#BE185D",
            disabledforeground="#92400E",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=16,
            pady=7,
            cursor="hand2",
        )
        self.btn_momo_card_auto_voice.pack()
        self.lbl_momo_card_voice_status = tk.Label(
            self._momo_card_voice_bar,
            text="",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            wraplength=320,
            justify="center",
        )
        self.lbl_momo_card_voice_status.pack(pady=(4, 0))
        self._momo_card_scroll.canvas.bind("<Configure>", lambda _e: self._sync_momo_card_scroll_layout(), add="+")
        self._momo_card_outer.bind("<Configure>", lambda _e: self._sync_momo_card_scroll_layout(), add="+")
        bind_responsive_wrap(
            self.lbl_momo_card_status,
            pad=64,
            min_wrap=180,
            container=self._momo_card_outer,
            on_reflow=self._sync_momo_card_scroll_layout,
        )
        bind_responsive_wrap(
            self.lbl_momo_card_voice_status,
            pad=64,
            min_wrap=180,
            container=self._momo_card_outer,
            on_reflow=self._sync_momo_card_scroll_layout,
        )

        # Messenger-style past conversation timeline (shown automatically when student has saved history)
        self._momo_history_frame = tk.Frame(self._momo_idle_frame, bg="#F6F8FB")
        hist_bar = tk.Frame(self._momo_history_frame, bg="#FFFFFF", padx=14, pady=8)
        hist_bar.pack(fill="x")
        tk.Frame(self._momo_history_frame, bg="#E2E8F0", height=1).pack(fill="x")

        # Pack right action buttons BEFORE expanding meta label so buttons never clip!
        tk.Button(
            hist_bar,
            text="👤 프로필",
            command=self._toggle_idle_profile_card_view,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            hist_bar,
            text="🧠 기억 노트",
            command=lambda: self.open_memory_note_dialog(initial_tab=0),
            bg="#FFEAF0",
            fg="#D94B6A",
            activebackground="#FECDD3",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        btn_hist_copy = tk.Button(
            hist_bar,
            text="📋 복사",
            command=self._copy_history_text,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        )
        btn_hist_copy.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(btn_hist_copy, "표시 중인 대화 기록 전체 복사")

        self.lbl_history_meta = tk.Label(
            hist_bar,
            text="💬 지난 모모톡 기록",
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        )
        self.lbl_history_meta.pack(side="left", fill="x", expand=True)

        hist_host = tk.Frame(
            self._momo_history_frame,
            bg="#FFFFFF",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        hist_host.pack(fill="both", expand=True, padx=10, pady=8)

        self.history_box = scrolledtext.ScrolledText(
            hist_host,
            height=10,
            font=("Malgun Gothic", 10),
            bg="#FFFFFF",
            fg="#1E293B",
            wrap="word",
            padx=14,
            pady=10,
            relief="flat",
            bd=0,
            state="disabled",
        )
        self.history_box.pack(fill="both", expand=True)
        self._detach_history_wheel = attach_scrollable_mousewheel(
            self.history_box,
            container=hist_host,
            yview_widget=self.history_box,
            units=3,
            enable_keyboard=False,
        )
        self.history_box.tag_configure(
            "sess_div",
            font=("Malgun Gothic", 8, "bold"),
            foreground="#64748B",
            background="#F1F5F9",
            justify="center",
            spacing1=10,
            spacing3=6,
        )
        self.history_box.tag_configure(
            "speaker",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#D94B6A",
            spacing1=8,
            spacing3=2,
        )
        self.history_box.tag_configure(
            "sensei_speaker",
            font=("Malgun Gothic", 9, "bold"),
            foreground="#0284C7",
            justify="right",
            spacing1=8,
            spacing3=2,
        )
        self.history_box.tag_configure(
            "sensei_line",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#0F172A",
            background="#E0F2FE",
            justify="right",
            rmargin=10,
            spacing3=3,
        )
        self.history_box.tag_configure(
            "stt_fixed_note",
            font=("Malgun Gothic", 8),
            foreground="#0F766E",
            justify="right",
            rmargin=10,
            spacing3=4,
        )
        self.history_box.tag_configure(
            "jp_dual_line",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#1E293B",
            lmargin1=14,
            lmargin2=14,
            spacing3=1,
        )
        self.history_box.tag_configure(
            "kr_dual_line",
            font=("Malgun Gothic", 10),
            foreground="#475569",
            lmargin1=14,
            lmargin2=14,
            spacing3=5,
        )

        self.btn_card_back_to_history = tk.Button(
            self._momo_card_outer,
            text="💬 지난 대화 기록 보기",
            command=self._toggle_idle_profile_card_view,
            bg="#F1F5F9",
            fg="#475569",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )

        # State 2: Outgoing Phone Calling Waiting Screen (scrollable center + pinned hangup footer!)
        self._momo_calling_frame = tk.Frame(self._momo_center_stack, bg="#263040")
        calling_footer = make_pinned_footer(
            self._momo_calling_frame,
            bg="#1E293B",
            border_color="#334155",
            padx=16,
            pady=(10, 12),
        )
        self.btn_calling_hangup = tk.Button(
            calling_footer,
            text="📵 종료",
            command=self.stop_momotalk_call,
            bg="#EF4444",
            fg="#FFFFFF",
            activebackground="#DC2626",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 11, "bold"),
            relief="flat",
            padx=28,
            pady=8,
            cursor="hand2",
        )
        self.btn_calling_hangup.pack(anchor="center")

        self._momo_calling_scroll = ScrollableFrame(
            self._momo_calling_frame,
            bg="#263040",
            padx=16,
            pady=12,
            bottom_pad=16,
            autohide_scrollbar=True,
        )
        self._momo_calling_scroll.pack(fill="both", expand=True)
        self._calling_top_spacer = tk.Frame(self._momo_calling_scroll.inner, bg="#263040", height=1)
        self._calling_top_spacer.pack(fill="x")
        call_inner = tk.Frame(self._momo_calling_scroll.inner, bg="#263040")
        call_inner.pack(anchor="center", fill="x")
        self._calling_inner_frame = call_inner

        self.calling_canvas = tk.Canvas(
            call_inner,
            width=240,
            height=196,
            bg="#263040",
            highlightthickness=0,
            bd=0,
        )
        self.calling_canvas.pack(pady=(0, 6))
        self._calling_portrait_ref: tk.PhotoImage | None = None

        self.lbl_calling_name = tk.Label(
            call_inner,
            text="",
            bg="#263040",
            fg="#FFFFFF",
            font=("Malgun Gothic", 16, "bold"),
        )
        self.lbl_calling_name.pack()
        self.lbl_calling_sub = tk.Label(
            call_inner,
            text="",
            bg="#263040",
            fg="#94A3B8",
            font=("Malgun Gothic", 9),
        )
        self.lbl_calling_sub.pack(pady=(2, 10))
        self.lbl_calling_status = tk.Label(
            call_inner,
            text="통화 연결 중...",
            bg="#263040",
            fg="#FDA4AF",
            font=("Malgun Gothic", 12, "bold"),
        )
        self.lbl_calling_status.pack()
        self.lbl_calling_timer = tk.Label(
            call_inner,
            text="00:00",
            bg="#263040",
            fg="#E2E8F0",
            font=("Consolas", 11, "bold"),
        )
        self.lbl_calling_timer.pack(pady=(2, 4))

        self.lbl_calling_stage = tk.Label(
            call_inner,
            text="",
            bg="#263040",
            fg="#CBD5E1",
            font=("Malgun Gothic", 9),
            wraplength=420,
            justify="center",
        )
        self.lbl_calling_stage.pack(pady=(0, 8))

        self._calling_quick_bar = tk.Frame(call_inner, bg="#263040")
        self.btn_calling_open_browser = tk.Button(
            self._calling_quick_bar,
            text="🌐 브라우저 창 보기",
            command=lambda: self.toggle_gemini_browser_window(force_visible=True),
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_open_browser.pack()

        self._calling_login_bar = tk.Frame(call_inner, bg="#3B2F2F", padx=12, pady=8)
        self.lbl_calling_login_msg = tk.Label(
            self._calling_login_bar,
            text="🔑 로그인이 필요합니다 (로그인 완료 후 아래 버튼을 눌러 주세요)",
            bg="#3B2F2F",
            fg="#FDE68A",
            font=("Malgun Gothic", 9, "bold"),
            wraplength=420,
            justify="center",
        )
        self.lbl_calling_login_msg.pack(pady=(0, 6))
        lb_row = tk.Frame(self._calling_login_bar, bg="#3B2F2F")
        lb_row.pack()
        self.btn_calling_login_browser = tk.Button(
            lb_row,
            text="🌐 로그인 창 열기",
            command=lambda: self.toggle_gemini_browser_window(force_visible=True),
            bg="#1E40AF",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_login_browser.pack(side="left", padx=(0, 6))
        self.btn_calling_login_confirm = tk.Button(
            lb_row,
            text="✅ 완료 확인",
            command=self.confirm_browser_login_async,
            bg="#16A34A",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_login_confirm.pack(side="left")

        self._calling_error_bar = tk.Frame(call_inner, bg="#3F2429", padx=14, pady=10)
        self.lbl_calling_error_title = tk.Label(
            self._calling_error_bar,
            text="⚠️ 통화 연결에 실패했습니다",
            bg="#3F2429",
            fg="#FDA4AF",
            font=("Malgun Gothic", 10, "bold"),
            wraplength=420,
            justify="center",
        )
        self.lbl_calling_error_title.pack(pady=(0, 4))
        self.lbl_calling_error_detail = tk.Label(
            self._calling_error_bar,
            text="",
            bg="#3F2429",
            fg="#FDE2E4",
            font=("Malgun Gothic", 9),
            wraplength=420,
            justify="center",
        )
        self.lbl_calling_error_detail.pack(pady=(0, 8))
        err_row = tk.Frame(self._calling_error_bar, bg="#3F2429")
        err_row.pack()
        err_row2 = tk.Frame(self._calling_error_bar, bg="#3F2429")
        err_row2.pack(pady=(6, 0))
        self.btn_calling_error_browser = tk.Button(
            err_row,
            text="🌐 창 보기",
            command=lambda: self.toggle_gemini_browser_window(force_visible=True),
            bg="#1E40AF",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_error_retry = tk.Button(
            err_row,
            text="🔄 다시 시도",
            command=self.retry_companion_call_async,
            bg="#16A34A",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_error_settings = tk.Button(
            err_row,
            text="⚙️ 설정",
            command=lambda: self.open_settings_dialog(first_run=False, initial_tab=1),
            bg="#475569",
            fg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_calling_error_reset = tk.Button(
            err_row2,
            text="🔄 설정 기본값 복원",
            command=self.reset_settings_to_defaults_ui,
            bg="#991B1B",
            fg="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self.btn_calling_error_retry.pack(side="left", padx=(0, 6))
        self.btn_calling_error_settings.pack(side="left")
        self.btn_calling_error_reset.pack()

        self._momo_calling_scroll.canvas.bind("<Configure>", lambda _e: self._sync_calling_scroll_layout(), add="+")
        call_inner.bind("<Configure>", lambda _e: self._sync_calling_scroll_layout(), add="+")
        for _c_lbl in (
            self.lbl_calling_stage,
            self.lbl_calling_login_msg,
            self.lbl_calling_error_title,
            self.lbl_calling_error_detail,
        ):
            bind_responsive_wrap(
                _c_lbl,
                pad=52,
                min_wrap=200,
                max_wrap=520,
                container=self._momo_calling_scroll.inner,
                on_reflow=self._sync_calling_scroll_layout,
            )

        # State 3: Connected Live Call Bar + Real-Time Subtitles Host (minimal immersion bar)
        self._momo_connected_bar = tk.Frame(self._momo_center_stack, bg="#2A3446")
        live_top = tk.Frame(self._momo_connected_bar, bg="#2A3446", padx=14, pady=8)
        live_top.pack(fill="x")

        # Pack right-side live call controls BEFORE expanding name label so controls NEVER clip!
        btn_live_hangup = tk.Button(
            live_top,
            text="📵",
            command=self.stop_momotalk_call,
            bg="#EF4444",
            fg="#FFFFFF",
            activebackground="#DC2626",
            font=("Segoe UI Emoji", 10, "bold"),
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
        )
        btn_live_hangup.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(btn_live_hangup, "통화 종료 (자동 기억 정리)")

        btn_live_reset = tk.Button(
            live_top,
            text="🔄",
            command=self.reset_companion_conversation_async,
            bg="#3B82F6",
            fg="#FFFFFF",
            font=("Segoe UI Emoji", 9, "bold"),
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
        )
        btn_live_reset.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(btn_live_reset, "이번 통화만 새 주제로 시작 (저장된 장기 기억 유지)")

        btn_live_nudge = tk.Button(
            live_top,
            text="👋",
            command=self._on_live_nudge_clicked,
            bg="#0EA5E9",
            fg="#FFFFFF",
            font=("Segoe UI Emoji", 9, "bold"),
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
        )
        btn_live_nudge.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(btn_live_nudge, "캐릭터가 먼저 말 걸게 하기")

        btn_live_abort = tk.Button(
            live_top,
            text="🔇",
            command=self.abort_current_playback,
            bg="#475569",
            fg="#FFFFFF",
            font=("Segoe UI Emoji", 9, "bold"),
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
        )
        btn_live_abort.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(btn_live_abort, "현재 재생 중인 캐릭터 음성 멈추기")

        self.lbl_live_tts_badge = tk.Label(
            live_top,
            text="🐟 Fish S3 Free",
            bg="#2563EB",
            fg="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            relief="flat",
            bd=0,
            cursor="hand2",
        )
        self.lbl_live_tts_badge.pack(side="right", padx=(6, 4))
        self.lbl_live_tts_badge.bind(
            "<Button-1>", lambda _e: self.open_settings_dialog(first_run=False, initial_tab=1)
        )
        _attach_hover_tooltip(self.lbl_live_tts_badge, lambda: self._get_tts_engine_badge_tooltip())

        self.lbl_live_badge = tk.Label(
            live_top,
            text="🟢",
            bg="#2A3446",
            fg="#10B981",
            font=("Segoe UI Emoji", 9, "bold"),
        )
        self.lbl_live_badge.pack(side="left", padx=(0, 4))
        self.lbl_live_call_timer = tk.Label(
            live_top,
            text="00:00",
            bg="#2A3446",
            fg="#FFFFFF",
            font=("Consolas", 10, "bold"),
        )
        self.lbl_live_call_timer.pack(side="left", padx=(0, 10))
        self.lbl_live_char_name = tk.Label(
            live_top,
            text="",
            bg="#2A3446",
            fg="#E2E8F0",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        )
        self.lbl_live_char_name.pack(side="left", fill="x", expand=True)

        self.lbl_live_ephemeral_badge = tk.Label(
            live_top,
            text="🕵️ 임시 통화 (기억 안 함)",
            bg="#FEF3C7",
            fg="#92400E",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=2,
        )

        # Compact live voice/mic state strip during active call
        live_mic_bar = tk.Frame(self._momo_connected_bar, bg="#1E293B", padx=14, pady=4)
        live_mic_bar.pack(fill="x")
        self.lbl_live_mic_meter = tk.Label(
            live_mic_bar,
            textvariable=self.companion_meter_var,
            bg="#1E293B",
            fg="#94A3B8",
            font=("Malgun Gothic", 8, "bold"),
            anchor="e",
        )
        self.lbl_live_mic_meter.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(self.lbl_live_mic_meter, lambda: self._get_live_mic_meter_tooltip())

        self._live_mic_bar_canvas = tk.Canvas(
            live_mic_bar,
            width=96,
            height=12,
            bg="#0F172A",
            highlightthickness=1,
            highlightbackground="#334155",
            bd=0,
        )
        self._live_mic_bar_canvas.pack(side="right", padx=(8, 0), pady=2)
        self._live_mic_bar_rect_id = self._live_mic_bar_canvas.create_rectangle(
            1, 1, 1, 11, fill="#38BDF8", width=0
        )
        self._live_mic_bar_thresh_id = self._live_mic_bar_canvas.create_line(
            34, 1, 34, 11, fill="#475569", width=1
        )
        _attach_hover_tooltip(self._live_mic_bar_canvas, lambda: self._get_live_mic_meter_tooltip())

        self.lbl_live_call_state = tk.Label(
            live_mic_bar,
            textvariable=self.companion_state_var,
            bg="#1E293B",
            fg="#CBD5E1",
            font=("Malgun Gothic", 8),
            anchor="w",
        )
        self.lbl_live_call_state.pack(side="left", fill="x", expand=True)

        if self._sv_available:
            self._build_screen_vision_bar(self._momo_connected_bar)

        if self._is_study_library_ui_available():
            self._build_study_library_bar(self._momo_connected_bar)

        # Collapsible mid-call auth/Cloudflare recovery bar (shown only when login/challenge occurs mid-call)
        self._connected_auth_bar = tk.Frame(self._momo_connected_bar, bg="#3B2F2F", padx=12, pady=6)
        self.btn_connected_auth_confirm = tk.Button(
            self._connected_auth_bar,
            text="✅ 확인 완료",
            command=self.confirm_browser_login_async,
            bg="#16A34A",
            fg="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self.btn_connected_auth_confirm.pack(side="right")
        self.btn_connected_auth_browser = tk.Button(
            self._connected_auth_bar,
            text="🌐 창 열기",
            command=lambda: self.toggle_gemini_browser_window(force_visible=True),
            bg="#1E40AF",
            fg="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        )
        self.btn_connected_auth_browser.pack(side="right", padx=(0, 6))
        self.lbl_connected_auth_msg = tk.Label(
            self._connected_auth_bar,
            text="🔑 브라우저 로그인/보안 확인이 필요합니다.",
            bg="#3B2F2F",
            fg="#FDE68A",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_connected_auth_msg.pack(side="left", fill="x", expand=True, padx=(0, 8))
        bind_responsive_wrap(self.lbl_connected_auth_msg, pad=220, min_wrap=180, container=self._connected_auth_bar)

        self._momo_subtitle_host = tk.Frame(self._momo_center_stack, bg="#F3F5F8", padx=10, pady=8)
        self._momo_idle_frame.pack(fill="both", expand=True)

    def _build_ui(self) -> None:
        self._build_momotalk_chrome()

        # Minimal off-screen backing widgets kept strictly unmapped for state & test compatibility
        f0 = tk.Frame(self._legacy_backing_frame)
        f0.pack()
        self.f0 = f0
        schools = sorted({c.get("school", "기타") for c in self.characters.values() if c.get("school")})
        self.cmb_school = ttk.Combobox(
            f0,
            textvariable=self.school_filter_var,
            values=["전체 학원", PATCH15_FILTER_LABEL] + schools,
            state="readonly",
        )
        self.cmb_char = ttk.Combobox(f0, textvariable=self.char_display_var, values=[], state="readonly")
        self.lbl_char_badge = tk.Label(f0, text="")
        self.lbl_acting_badge = tk.Label(f0, text="")
        self.lbl_char_summary = tk.Label(f0, text="")
        self.cmb_persona_variant = ttk.Combobox(
            f0,
            textvariable=self.persona_variant_var,
            values=list(PERSONA_VARIANT_LABELS.values()),
            state="readonly",
        )

        f1 = tk.Frame(self._legacy_backing_frame)
        f1.pack()
        self.f1 = f1
        self.btn_open_ref = tk.Button(f1, text="ref", command=self.open_reference_folder)

        f2 = tk.Frame(self._legacy_backing_frame)
        f2.pack()
        self.f2 = f2
        self.btn_test_tts = tk.Button(f2, text="tts", command=self.test_aru_tts_async)

        f3 = tk.Frame(self._legacy_backing_frame)
        f3.pack()
        self.f3 = f3
        self.mode_notebook = ttk.Notebook(f3)
        tab_m1 = tk.Frame(self.mode_notebook)
        self.mode_notebook.add(tab_m1, text="mode1")

        self.cmb_mic = ttk.Combobox(tab_m1, textvariable=self.mic_choice_var, values=self.mic_inputs, state="readonly")
        self.cmb_out_m1 = ttk.Combobox(
            tab_m1, textvariable=self.out_choice_var, values=self.primary_outputs, state="readonly"
        )
        self.cmb_out = self.cmb_out_m1
        self.btn_login_confirm = tk.Button(tab_m1, text="login", command=self.confirm_browser_login_async)
        self.cmb_companion_model = ttk.Combobox(
            tab_m1,
            textvariable=self.companion_model_var,
            values=[lbl for _, lbl in self._active_web_models()],
            state="readonly",
        )
        self.cmb_companion_thinking = ttk.Combobox(
            tab_m1,
            textvariable=self.companion_thinking_var,
            values=[lbl for _, lbl in GEMINI_THINKING_LEVELS],
            state="readonly",
        )
        self.btn_sync_models = tk.Button(
            tab_m1, text="계정 모델 동기화", command=lambda: self.sync_companion_models_async(None)
        )
        self.btn_companion_toggle = tk.Button(tab_m1, text="AI 보이스 대화 시작", command=self.toggle_companion_mode)
        self.lbl_companion_meter = tk.Label(tab_m1, textvariable=self.companion_meter_var)
        self.lbl_companion_state = tk.Label(tab_m1, textvariable=self.companion_state_var)

        # Step 4: MomoTalk Real-Time Dialogue Subtitle Panel
        f4 = tk.Frame(
            self._momo_subtitle_host,
            bg="#FFFFFF",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        f4.pack(fill="both", expand=True)

        sub_bar = tk.Frame(f4, bg="#FFFFFF")
        sub_bar.pack(fill="x", pady=(0, 4))

        # Pack right-side subtitle utility controls FIRST so they never clip on compact widths
        btn_sub_clear = tk.Button(
            sub_bar,
            text="🧹",
            command=self.clear_subtitles,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Segoe UI Emoji", 9, "bold"),
            relief="flat",
            padx=7,
            pady=3,
            cursor="hand2",
        )
        btn_sub_clear.pack(side="right")
        _attach_hover_tooltip(btn_sub_clear, "현재 실시간 자막 화면 비우기")

        btn_sub_copy = tk.Button(
            sub_bar,
            text="📋",
            command=self._copy_subtitles_text,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Segoe UI Emoji", 9, "bold"),
            relief="flat",
            padx=7,
            pady=3,
            cursor="hand2",
        )
        btn_sub_copy.pack(side="right", padx=(0, 4))
        _attach_hover_tooltip(btn_sub_copy, "실시간 대사 자막 전체 복사")

        btn_sub_font_inc = tk.Button(
            sub_bar,
            text="A+",
            command=lambda: self._adjust_subtitle_font_size(1),
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=6,
            pady=3,
            cursor="hand2",
        )
        btn_sub_font_inc.pack(side="right", padx=(0, 3))
        _attach_hover_tooltip(btn_sub_font_inc, "자막 글자 크기 키우기")

        btn_sub_font_dec = tk.Button(
            sub_bar,
            text="A-",
            command=lambda: self._adjust_subtitle_font_size(-1),
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=6,
            pady=3,
            cursor="hand2",
        )
        btn_sub_font_dec.pack(side="right", padx=(0, 3))
        _attach_hover_tooltip(btn_sub_font_dec, "자막 글자 크기 줄이기")

        self.btn_sub_jump_bottom = tk.Button(
            sub_bar,
            text="⬇ 최신 자막",
            command=self._jump_subtitles_to_bottom,
            bg="#FFEAF0",
            fg="#D94B6A",
            activebackground="#FECDD3",
            activeforeground="#BE185D",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        )
        _attach_hover_tooltip(self.btn_sub_jump_bottom, "맨 아래 최신 자막으로 이동하고 자동 따라가기 재개")

        tk.Label(
            sub_bar,
            text="💬 실시간 대사 자막",
            bg="#FFFFFF",
            fg="#2A3446",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        # Dedicated mode selector row so all 3 Korean subtitle mode pills NEVER clip even at minsize 820px
        sub_mode_row = tk.Frame(f4, bg="#FFFFFF")
        sub_mode_row.pack(fill="x", pady=(0, 6))
        self._subtitle_mode_btns.clear()
        for mode_code in SUBTITLE_MODES:
            rb = tk.Radiobutton(
                sub_mode_row,
                text=SUBTITLE_MODE_LABELS[mode_code],
                variable=self.subtitle_mode_var,
                value=mode_code,
                indicatoron=False,
                command=self._on_subtitle_mode_changed,
                font=("Malgun Gothic", 9),
                bg="#F1F5F9",
                fg="#64748B",
                selectcolor="#FFEAF0",
                activebackground="#FFF1F4",
                activeforeground="#D94B6A",
                relief="flat",
                bd=0,
                padx=9,
                pady=3,
                cursor="hand2",
            )
            rb.pack(side="left", padx=(0, 5))
            self._subtitle_mode_btns[mode_code] = rb
        self._update_subtitle_mode_buttons_style()

        # Hidden backward-compatible subtitle/setup controls kept off-screen
        self.btn_toggle_setup = tk.Button(
            self._legacy_backing_frame,
            text="🔼 초기설정 접기",
            command=self.toggle_setup_panels_collapse,
        )
        self.cmb_subtitle_thinking = ttk.Combobox(
            self._legacy_backing_frame,
            textvariable=self.subtitle_thinking_var,
            values=[lbl for _, lbl in GEMINI_THINKING_LEVELS],
            state="readonly",
            width=11,
        )
        self.cmb_subtitle_thinking.bind("<<ComboboxSelected>>", self._on_subtitle_thinking_changed)
        self.cmb_subtitle_engine = ttk.Combobox(
            self._legacy_backing_frame,
            textvariable=self.subtitle_engine_var,
            values=[lbl for _, lbl in self._subtitle_choices()],
            state="readonly",
            width=23,
        )
        self.cmb_subtitle_engine.bind("<<ComboboxSelected>>", self._on_subtitle_engine_changed)

        self.subtitle_box = scrolledtext.ScrolledText(
            f4,
            height=8,
            font=("Malgun Gothic", self._subtitle_font_size),
            bg="#FFFFFF",
            fg="#1E293B",
            wrap="word",
            padx=16,
            pady=12,
            relief="flat",
            bd=0,
        )
        self.subtitle_box.configure(yscrollcommand=self._on_subtitle_yscroll)
        self.subtitle_box.pack(fill="both", expand=True)
        self._detach_subtitle_wheel = attach_scrollable_mousewheel(
            self.subtitle_box,
            container=f4,
            yview_widget=self.subtitle_box,
            units=3,
            enable_keyboard=False,
        )
        self.subtitle_box.tag_configure(
            "speaker",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#D94B6A",
            spacing1=8,
            spacing3=2,
        )
        self.subtitle_box.tag_configure(
            "sensei_speaker",
            font=("Malgun Gothic", 9, "bold"),
            foreground="#0284C7",
            justify="right",
            spacing1=8,
            spacing3=2,
        )
        self.subtitle_box.tag_configure(
            "sensei_line",
            font=("Malgun Gothic", 11, "bold"),
            foreground="#0F172A",
            background="#E0F2FE",
            justify="right",
            rmargin=10,
            spacing3=4,
        )
        self.subtitle_box.tag_configure(
            "system_speaker",
            font=("Malgun Gothic", 9, "bold"),
            foreground="#B45309",
            spacing1=8,
            spacing3=2,
        )
        self.subtitle_box.tag_configure(
            "system_line",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#991B1B",
            background="#FEF2F2",
            lmargin1=10,
            lmargin2=10,
            rmargin=10,
            spacing3=4,
        )
        self.subtitle_box.tag_configure(
            "jp_only_line",
            font=("Malgun Gothic", 12, "bold"),
            foreground="#1E293B",
            lmargin1=14,
            lmargin2=14,
            spacing3=3,
        )
        self.subtitle_box.tag_configure(
            "kr_only_line",
            font=("Malgun Gothic", 12, "bold"),
            foreground="#1E293B",
            lmargin1=14,
            lmargin2=14,
            spacing3=3,
        )
        self.subtitle_box.tag_configure(
            "jp_dual_line",
            font=("Malgun Gothic", 11, "bold"),
            foreground="#334155",
            lmargin1=14,
            lmargin2=14,
            spacing3=1,
        )
        self.subtitle_box.tag_configure(
            "kr_dual_line",
            font=("Malgun Gothic", 11, "bold"),
            foreground="#0369A1",
            lmargin1=14,
            lmargin2=14,
            spacing3=5,
        )
        self.subtitle_box.tag_configure(
            "pending_line",
            font=("Malgun Gothic", 10),
            foreground="#94A3B8",
            lmargin1=14,
            lmargin2=14,
            spacing3=4,
        )
        self.subtitle_box.tag_configure("refining_tag", font=("Malgun Gothic", 9, "bold"), foreground="#FB7390")
        self.subtitle_box.tag_configure("placeholder", font=("Malgun Gothic", 10), foreground="#94A3B8")
        self._apply_subtitle_font_size(self._subtitle_font_size, persist=False)
        self.subtitle_box.bind("<Control-c>", lambda e: None)
        self._rerender_subtitles()

        self.log(f"[MomoTalk 에디션 v5] 블루 아카이브 캐릭터 페르소나 {len(self.characters)}명 + Steam 모모톡 UI 로드 완료!")
        self.log("[맞춤 감정 디렉팅] 쿨·다우너/츤데레/허세폭주/하이텐션 등 캐릭터 고유 텐션에 맞춰 호흡·문장부호·Fish S3 연기 태그가 자동 적용됩니다.")

    # ------------------------------------------------------------------
    # MomoTalk Roster, Profile Card, Calling & Connection UI Controllers
    # ------------------------------------------------------------------

    ROW_H = 68

    def _set_gpu_status_ui(self, text: str, fg: str) -> None:
        try:
            self.lbl_gpu_status.config(text=text, fg=fg)
        except Exception:
            pass
        ftr_lbl = getattr(self, "_footer_whisper_lbl", None)
        if ftr_lbl is not None:
            light_fg = {
                "#4ade80": "#15803D",
                "#fbbf24": "#B45309",
                "#ef4444": "#DC2626",
            }.get(str(fg or "").lower(), "#475569")
            try:
                ftr_lbl.configure(text=text, fg=light_fg)
            except Exception:
                pass

    def _handle_main_window_shortcut(self, event: tk.Event[Any]) -> str | None:
        if getattr(self, "_closing", False):
            return None
        w = getattr(event, "widget", None)
        if w is None:
            return None
        try:
            if w.winfo_toplevel() is not self.root:
                return None
        except Exception:
            return None
        # Ignore Ctrl+Shift+... / Ctrl+Alt+... combos so global screen-vision hotkeys never collide
        state = int(getattr(event, "state", 0) or 0)
        if state & 0x0001:  # Shift
            return None
        ks = str(getattr(event, "keysym", "") or "").lower()
        kc = int(getattr(event, "keycode", 0) or 0)
        if ks == "comma" or kc == 188:
            self.open_settings_dialog(first_run=False, initial_tab=1)
            return "break"
        if ks == "f" or kc == 70:
            ent = getattr(self, "ent_momo_search", None)
            if ent is not None and ent.winfo_exists():
                try:
                    ent.focus_set()
                    ent.selection_range(0, tk.END)
                    ent.icursor(tk.END)
                except Exception:
                    pass
                return "break"
        if ks == "l" or kc == 76:
            self.open_status_log_window()
            return "break"
        if ks == "m" or kc == 77:
            self.open_memory_note_dialog(initial_tab=0 if self._momotalk_char_activated else 1)
            return "break"
        if ks == "r" or kc == 82:
            self.open_voice_reader_studio()
            return "break"
        return None

    def _on_voice_reader_shortcut(self, _event: tk.Event[Any] | None = None) -> str | None:
        if getattr(self, "_closing", False):
            return None
        self.open_voice_reader_studio()
        return "break"

    def _sync_momo_card_scroll_layout(self) -> None:
        sf = getattr(self, "_momo_card_scroll", None)
        card = getattr(self, "_momo_card_outer", None)
        if sf is None or card is None:
            return
        try:
            if not sf.winfo_exists() or not card.winfo_exists():
                return
            vp_h = max(1, int(sf.canvas.winfo_height() or 0))
            card_h = max(1, int(card.winfo_reqheight() or 0))
            target_h = max(vp_h, card_h + 44)
            cur_h = int(sf.inner.cget("height") or 0)
            if abs(cur_h - target_h) >= 2:
                sf.inner.configure(height=target_h)
            sf.refresh_scrollregion(defer=False)
        except Exception:
            pass

    def _sync_calling_scroll_layout(self) -> None:
        sf = getattr(self, "_momo_calling_scroll", None)
        spacer = getattr(self, "_calling_top_spacer", None)
        inner = getattr(self, "_calling_inner_frame", None)
        if sf is None or spacer is None or inner is None:
            return
        try:
            if not sf.winfo_exists():
                return
            vp_h = int(sf.canvas.winfo_height() or 0)
            content_h = int(inner.winfo_reqheight() or 0)
            if vp_h > 40 and content_h > 1:
                pad_top = max(4, min(140, (vp_h - content_h - 28) // 2))
            else:
                pad_top = 4
            cur_h = int(spacer.cget("height") or 1)
            if abs(cur_h - pad_top) >= 3:
                spacer.configure(height=pad_top)
            sf.refresh_scrollregion(defer=True)
        except Exception:
            pass

    def _on_subtitle_yscroll(self, first: str, last: str) -> None:
        try:
            self.subtitle_box.vbar.set(first, last)
        except Exception:
            pass
        try:
            f_val = float(first)
            l_val = float(last)
            scrolled_up = (l_val < 0.96) and not (f_val <= 1e-4 and l_val >= 1.0 - 1e-4)
        except Exception:
            scrolled_up = False
        self._subtitle_user_scrolled_up = scrolled_up
        btn = getattr(self, "btn_sub_jump_bottom", None)
        if btn is not None:
            try:
                is_mapped = bool(btn.winfo_manager())
                if scrolled_up and not is_mapped:
                    btn.pack(side="right", padx=(0, 6))
                elif (not scrolled_up) and is_mapped:
                    btn.pack_forget()
            except Exception:
                pass

    def _jump_subtitles_to_bottom(self) -> None:
        if not hasattr(self, "subtitle_box") or self.subtitle_box is None:
            return
        try:
            self._subtitle_user_scrolled_up = False
            self.subtitle_box.see(tk.END)
            btn = getattr(self, "btn_sub_jump_bottom", None)
            if btn is not None and btn.winfo_manager():
                btn.pack_forget()
        except Exception:
            pass

    def _apply_subtitle_font_size(self, size: int, *, persist: bool = True) -> None:
        clamped = max(9, min(18, int(size)))
        self._subtitle_font_size = clamped
        if hasattr(self, "subtitle_box") and self.subtitle_box is not None:
            try:
                self.subtitle_box.configure(font=("Malgun Gothic", clamped))
                self.subtitle_box.tag_configure("speaker", font=("Malgun Gothic", max(9, clamped - 1), "bold"))
                self.subtitle_box.tag_configure("sensei_speaker", font=("Malgun Gothic", max(8, clamped - 2), "bold"))
                self.subtitle_box.tag_configure("sensei_line", font=("Malgun Gothic", clamped, "bold"))
                self.subtitle_box.tag_configure("system_speaker", font=("Malgun Gothic", max(8, clamped - 2), "bold"))
                self.subtitle_box.tag_configure("system_line", font=("Malgun Gothic", max(9, clamped - 1), "bold"))
                self.subtitle_box.tag_configure("jp_only_line", font=("Malgun Gothic", clamped + 1, "bold"))
                self.subtitle_box.tag_configure("kr_only_line", font=("Malgun Gothic", clamped + 1, "bold"))
                self.subtitle_box.tag_configure("jp_dual_line", font=("Malgun Gothic", clamped, "bold"))
                self.subtitle_box.tag_configure("kr_dual_line", font=("Malgun Gothic", clamped, "bold"))
                self.subtitle_box.tag_configure("pending_line", font=("Malgun Gothic", max(9, clamped - 1)))
                self.subtitle_box.tag_configure("refining_tag", font=("Malgun Gothic", max(8, clamped - 2), "bold"))
                self.subtitle_box.tag_configure("placeholder", font=("Malgun Gothic", max(9, clamped - 1)))
            except Exception:
                pass
        if persist:
            self.cfg["subtitle_font_size"] = clamped
            if getattr(self, "_ui_boot_complete", False):
                self._persist_cfg_locked()

    def _adjust_subtitle_font_size(self, delta: int) -> None:
        self._apply_subtitle_font_size(getattr(self, "_subtitle_font_size", 11) + int(delta), persist=True)

    def _copy_subtitles_text(self) -> None:
        if not hasattr(self, "subtitle_box") or self.subtitle_box is None:
            return
        try:
            txt = self.subtitle_box.get("1.0", tk.END).strip()
            if not txt or self._subtitle_has_placeholder:
                return
            pyperclip.copy(txt)
            self.log("📋 [자막 복사] 현재 실시간 대사 자막을 클립보드에 복사했습니다.")
        except Exception:
            pass

    def _copy_history_text(self) -> None:
        if not hasattr(self, "history_box") or self.history_box is None:
            return
        try:
            txt = self.history_box.get("1.0", tk.END).strip()
            if not txt:
                return
            pyperclip.copy(txt)
            self.log("📋 [기록 복사] 표시 중인 모모톡 대화 기록을 클립보드에 복사했습니다.")
        except Exception:
            pass

    def _set_momotalk_nav_tab(self, tab: str) -> None:
        self._momotalk_nav_tab = "recent" if tab in ("recent", "starred") else "all"
        if self._momotalk_nav_tab == "all":
            self._nav_btn_all.configure(bg="#4B586E", fg="#FFFFFF")
            self._nav_btn_star.configure(bg="#374254", fg="#CBD5E1")
        else:
            self._nav_btn_all.configure(bg="#374254", fg="#CBD5E1")
            self._nav_btn_star.configure(bg="#4B586E", fg="#FFFFFF")
        self._refresh_character_filter_list(keep_current=True)

    def _toggle_momotalk_sort(self) -> None:
        order = ("default", "name", "heart")
        cur = getattr(self, "_momotalk_sort_mode", "default")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "default"
        self._momotalk_sort_mode = nxt
        lbl_map = {"default": "기본순 ⇅", "name": "이름순 ⇅", "heart": "💗 하트순 ⇅"}
        self.btn_roster_sort.configure(text=lbl_map[nxt])
        self._refresh_character_filter_list(keep_current=True)

    def _toggle_roster_voice_filter(self) -> None:
        self._roster_voice_only = not bool(getattr(self, "_roster_voice_only", False))
        btn = getattr(self, "btn_roster_voice_filter", None)
        if btn is not None:
            if self._roster_voice_only:
                btn.configure(bg="#FFEAF0", fg="#D94B6A", text="💗 ON")
            else:
                btn.configure(bg="#F1F5F9", fg="#64748B", text="💗")
        self._refresh_character_filter_list(keep_current=True)

    def _clear_momotalk_search(self) -> None:
        self.search_var.set("")
        self._refresh_character_filter_list(keep_current=True)

    def _on_roster_search_key_release(self, event: tk.Event[Any]) -> None:
        if str(getattr(event, "keysym", "") or "") in ("Up", "Down", "Return", "Escape", "Left", "Right"):
            return
        self._refresh_character_filter_list(keep_current=False)

    def _on_roster_search_enter(self, _event: tk.Event[Any] | None = None) -> str:
        cids = list(getattr(self, "_momotalk_filtered_cids", []) or [])
        if not cids:
            return "break"
        cur = self.current_momotalk_entry_id if self._momotalk_char_activated else ""
        target = cur if cur in cids else cids[0]
        self.select_momotalk_character(target)
        self._ensure_roster_index_visible(cids.index(target))
        return "break"

    def _ensure_roster_index_visible(self, idx: int) -> None:
        if not hasattr(self, "roster_canvas") or idx < 0:
            return
        total = len(getattr(self, "_momotalk_filtered_cids", []) or [])
        if total <= 0:
            return
        cv = self.roster_canvas
        total_h = max(1, total * self.ROW_H)
        view_h = max(self.ROW_H, int(cv.winfo_height() or 400))
        if total_h <= view_h:
            cv.yview_moveto(0.0)
            self._render_roster_visible()
            return
        row_top = idx * self.ROW_H
        row_bot = row_top + self.ROW_H
        top_y = float(cv.canvasy(0))
        bot_y = top_y + float(view_h)
        if row_top < top_y:
            cv.yview_moveto(max(0.0, row_top / float(total_h)))
            self._render_roster_visible()
        elif row_bot > bot_y:
            cv.yview_moveto(min(1.0, max(0.0, (row_bot - view_h) / float(total_h))))
            self._render_roster_visible()

    def _step_roster_selection(self, delta: int) -> None:
        cids = list(getattr(self, "_momotalk_filtered_cids", []) or [])
        if not cids:
            return
        cur = self.current_momotalk_entry_id if self._momotalk_char_activated else ""
        if cur in cids:
            nxt_idx = max(0, min(len(cids) - 1, cids.index(cur) + int(delta)))
        else:
            nxt_idx = 0 if delta >= 0 else len(cids) - 1
        self.select_momotalk_character(cids[nxt_idx])
        self._ensure_roster_index_visible(nxt_idx)

    def _on_roster_yview(self, *args: object) -> None:
        self.roster_canvas.yview(*args)
        self._render_roster_visible()

    def _on_roster_canvas_yscroll(self, first: str, last: str) -> None:
        self.roster_scroll.set(first, last)
        try:
            f_val = float(first)
        except Exception:
            return
        if (not getattr(self, "_rendering_roster", False)) and abs(f_val - getattr(self, "_last_yview_top", -1.0)) > 1e-4:
            self._last_yview_top = f_val
            self._render_roster_visible()

    def _scroll_roster_by_units(self, steps: int) -> bool:
        if not hasattr(self, "roster_canvas") or steps == 0:
            return False
        before = self.roster_canvas.yview()
        if before[0] <= 1e-4 and before[1] >= 1.0 - 1e-4:
            return False
        self.roster_canvas.yview_scroll(int(steps), "units")
        moved = self.roster_canvas.yview() != before
        if moved and not getattr(self, "_rendering_roster", False):
            self._render_roster_visible()
        return moved

    def _on_roster_mousewheel(self, event: tk.Event[Any]) -> None:
        delta = -1 if int(getattr(event, "delta", 0)) > 0 else 1
        self._scroll_roster_by_units(delta * 2)

    def _update_roster_row_appearance(self, slot: dict[str, Any], is_sel: bool, is_hov: bool) -> None:
        cv = self.roster_canvas
        bg_hex = "#FFEAF0" if is_sel else ("#F8FAFC" if is_hov else "#FFFFFF")
        if slot.get("bg_hex") != bg_hex:
            slot["bg_hex"] = bg_hex
            cv.itemconfigure(slot["bg"], fill=bg_hex)
        if slot.get("is_sel") != is_sel:
            slot["is_sel"] = is_sel
            cv.itemconfigure(slot["sel_bar"], state="normal" if is_sel else "hidden")
            cv.itemconfigure(slot["sel_ring"], state="normal" if is_sel else "hidden")
            cv.itemconfigure(slot["name"], fill="#D94B6A" if is_sel else "#263238")

    def _get_selected_roster_eid(self) -> str:
        """Return the unified roster row ID for the active entry (maps costume variants to their base row)."""
        if not self._momotalk_char_activated:
            return ""
        eid = str(getattr(self, "current_momotalk_entry_id", "") or "")
        ent = self.momotalk_entry_map.get(eid)
        if ent and ent.get("is_costume_variant"):
            base_cid = str(ent.get("base_cid") or "")
            if base_cid in self.momotalk_entry_map:
                return base_cid
        return eid

    def _set_roster_hover(self, cid: str | None) -> None:
        prev = getattr(self, "_roster_hover_cid", None)
        if cid == prev:
            return
        self._roster_hover_cid = cid
        active_sel = self._get_selected_roster_eid()
        for slot in getattr(self, "_roster_active_rows", {}).values():
            s_eid = slot.get("eid")
            if s_eid == prev or s_eid == cid:
                self._update_roster_row_appearance(
                    slot,
                    is_sel=bool(active_sel and s_eid == active_sel),
                    is_hov=(s_eid == cid),
                )

    def _on_roster_canvas_motion(self, event: tk.Event[Any]) -> None:
        y = self.roster_canvas.canvasy(event.y)
        idx = int(y // self.ROW_H)
        cid = self._momotalk_filtered_cids[idx] if 0 <= idx < len(self._momotalk_filtered_cids) else None
        self._set_roster_hover(cid)

    def _on_roster_canvas_click(self, event: tk.Event[Any]) -> None:
        y = self.roster_canvas.canvasy(event.y)
        idx = int(y // self.ROW_H)
        if 0 <= idx < len(self._momotalk_filtered_cids):
            self.select_momotalk_character(self._momotalk_filtered_cids[idx])

    @staticmethod
    def _clip_text(txt: str, max_chars: int) -> str:
        t = (txt or "").strip().replace("\n", " ")
        return (t[: max_chars - 1] + "…") if len(t) > max_chars else t

    def _create_roster_slot(self, w: int) -> dict[str, Any]:
        cv = self.roster_canvas
        return {
            "bg": cv.create_rectangle(0, 0, w, self.ROW_H, fill="#FFFFFF", outline="", state="hidden", tags="row"),
            "sel_bar": cv.create_rectangle(0, 0, 4, self.ROW_H, fill="#FB7390", outline="", state="hidden", tags="row"),
            "div": cv.create_line(14, self.ROW_H - 1, w - 10, self.ROW_H - 1, fill="#EDF2F7", state="hidden", tags="row"),
            "img": cv.create_image(38, 34, state="hidden", tags="row"),
            "sel_ring": cv.create_oval(14, 10, 62, 58, outline="#FB7390", width=2, state="hidden", tags="row"),
            "name": cv.create_text(
                74,
                23,
                text="",
                anchor="w",
                fill="#263238",
                font=("Malgun Gothic", 10, "bold"),
                state="hidden",
                tags="row",
            ),
            "status": cv.create_text(
                74,
                45,
                text="",
                anchor="w",
                fill="#78879B",
                font=("Malgun Gothic", 9),
                state="hidden",
                tags="row",
            ),
            "heart": cv.create_image(max(96, w - 24), 34, state="hidden", tags="row"),
            "row_idx": -1,
            "eid": "",
            "w": 0,
            "visible": False,
            "has_status": False,
            "has_voice": False,
            "is_sel": None,
            "bg_hex": "",
            "is_placeholder": True,
            "heart_is_placeholder": True,
            "photo_ref": None,
            "heart_ref": None,
        }

    def _hide_roster_slot(self, slot: dict[str, Any]) -> None:
        if not slot.get("visible", False):
            return
        cv = self.roster_canvas
        for k in ("bg", "sel_bar", "div", "img", "sel_ring", "name", "status", "heart"):
            cv.itemconfigure(slot[k], state="hidden")
        slot["visible"] = False
        slot["row_idx"] = -1
        slot["eid"] = ""
        slot["has_voice"] = False
        slot["is_sel"] = None
        slot["bg_hex"] = ""

    def _bind_roster_slot(
        self,
        slot: dict[str, Any],
        idx: int,
        eid: str,
        w: int,
        is_sel: bool,
        is_hov: bool,
        force_all: bool = False,
    ) -> None:
        cv = self.roster_canvas
        ent = self.momotalk_entry_map.get(eid) or {}
        status_msg = str(ent.get("status_message_kr") or "").strip()
        has_status = bool(status_msg)
        has_voice = self._has_active_language_voice_link(eid)
        y0 = idx * self.ROW_H
        y1 = y0 + self.ROW_H

        if not slot.get("visible", False):
            for k in ("bg", "div", "img", "name"):
                cv.itemconfigure(slot[k], state="normal")
            slot["visible"] = True
            slot["is_sel"] = None
            slot["bg_hex"] = ""

        width_changed = slot.get("w") != w
        if slot.get("row_idx") != idx or width_changed or slot.get("has_status") != has_status:
            cv.coords(slot["bg"], 0, y0, w, y1)
            cv.coords(slot["sel_bar"], 0, y0, 4, y1)
            cv.coords(slot["div"], 14, y1 - 1, w - 10, y1 - 1)
            cv.coords(slot["img"], 38, y0 + 34)
            cv.coords(slot["sel_ring"], 14, y0 + 10, 62, y0 + 58)
            cv.coords(slot["name"], 74, y0 + (23 if has_status else 34))
            if has_status:
                cv.coords(slot["status"], 74, y0 + 45)
            cv.coords(slot["heart"], max(96, w - 24), y0 + 34)
            slot["row_idx"] = idx
            slot["w"] = w

        content_changed = (
            slot.get("eid") != eid
            or slot.get("has_status") != has_status
            or slot.get("has_voice") != has_voice
            or width_changed
            or force_all
        )
        if content_changed:
            slot["eid"] = eid
            slot["has_status"] = has_status
            slot["has_voice"] = has_voice
            text_avail = max(96, w - (116 if has_voice else 88))
            name_max = max(8, min(20, int(text_avail // 13)))
            status_max = max(10, min(26, int(text_avail // 10)))
            cv.itemconfigure(slot["name"], text=self._clip_text(str(ent.get("name_kr") or eid), name_max))
            if has_status:
                cv.itemconfigure(slot["status"], text=self._clip_text(status_msg, status_max), state="normal")
            else:
                cv.itemconfigure(slot["status"], state="hidden")
            if has_voice:
                heart_img, heart_final = self._get_momotalk_heart_photo(size=22, enqueue=True)
                if heart_img is not None:
                    slot["heart_ref"] = heart_img
                    self._roster_heart_photo_ref = heart_img
                    cv.itemconfigure(slot["heart"], image=heart_img, state="normal")
                    slot["heart_is_placeholder"] = not heart_final
                else:
                    cv.itemconfigure(slot["heart"], state="hidden")
            else:
                slot["heart_ref"] = None
                slot["heart_is_placeholder"] = False
                cv.itemconfigure(slot["heart"], state="hidden")

            portrait, is_final = self._resolve_momotalk_photo(
                "portrait", eid, 48, "#FFFFFF", "#E2E8F0", enqueue=True
            )
            if portrait is not None:
                slot["photo_ref"] = portrait
                cv.itemconfigure(slot["img"], image=portrait)
            slot["is_placeholder"] = not is_final
        else:
            if slot.get("is_placeholder", True):
                portrait, is_final = self._resolve_momotalk_photo(
                    "portrait", eid, 48, "#FFFFFF", "#E2E8F0", enqueue=False
                )
                if is_final and portrait is not None:
                    slot["photo_ref"] = portrait
                    cv.itemconfigure(slot["img"], image=portrait)
                    slot["is_placeholder"] = False
            if has_voice and slot.get("heart_is_placeholder", False):
                heart_img, heart_final = self._get_momotalk_heart_photo(size=22, enqueue=False)
                if heart_final and heart_img is not None:
                    slot["heart_ref"] = heart_img
                    self._roster_heart_photo_ref = heart_img
                    cv.itemconfigure(slot["heart"], image=heart_img, state="normal")
                    slot["heart_is_placeholder"] = False

        self._update_roster_row_appearance(slot, is_sel=is_sel, is_hov=is_hov)

    def _refresh_visible_roster_portraits(self, enqueue_missing: bool = False) -> None:
        if not hasattr(self, "roster_canvas") or not getattr(self, "_roster_active_rows", None):
            return
        cv = self.roster_canvas
        changed = False
        heart_img, heart_final = self._get_momotalk_heart_photo(size=22, enqueue=enqueue_missing)
        for slot in self._roster_active_rows.values():
            if not slot.get("visible"):
                continue
            if slot.get("has_voice") and slot.get("heart_is_placeholder", False) and heart_img is not None and (heart_final or enqueue_missing):
                slot["heart_ref"] = heart_img
                self._roster_heart_photo_ref = heart_img
                cv.itemconfigure(slot["heart"], image=heart_img, state="normal")
                slot["heart_is_placeholder"] = not heart_final
                changed = True
            if not slot.get("is_placeholder", True):
                continue
            eid = str(slot.get("eid") or "")
            if not eid:
                continue
            portrait, is_final = self._resolve_momotalk_photo(
                "portrait",
                eid,
                48,
                "#FFFFFF",
                "#E2E8F0",
                enqueue=enqueue_missing,
            )
            if portrait is not None and (is_final or enqueue_missing):
                slot["photo_ref"] = portrait
                cv.itemconfigure(slot["img"], image=portrait)
                slot["is_placeholder"] = not is_final
                changed = True
        if changed:
            self._roster_img_refs = [
                s["photo_ref"] for s in self._roster_active_rows.values() if s.get("photo_ref") is not None
            ]

    def _sync_roster_selection_visual(self) -> None:
        if not getattr(self, "_roster_active_rows", None):
            self._render_roster_visible()
            return
        prev_sel = getattr(self, "_roster_last_sel_eid", "")
        cur_sel = self._get_selected_roster_eid()
        hov_cid = getattr(self, "_roster_hover_cid", None)
        self._roster_last_sel_eid = cur_sel
        self._roster_last_sel_active = bool(self._momotalk_char_activated)
        for slot in self._roster_active_rows.values():
            s_eid = slot.get("eid")
            if s_eid == prev_sel or s_eid == cur_sel:
                self._update_roster_row_appearance(
                    slot,
                    is_sel=bool(cur_sel and s_eid == cur_sel),
                    is_hov=(s_eid == hov_cid),
                )

    def _render_roster_visible(self, force_all: bool = False) -> None:
        if not hasattr(self, "roster_canvas") or getattr(self, "_rendering_roster", False):
            return
        self._rendering_roster = True
        try:
            cv = self.roster_canvas
            total = len(self._momotalk_filtered_cids)
            w = max(210, int(cv.winfo_width() or 300))
            total_h = max(1, total * self.ROW_H)
            if (w, total_h) != getattr(self, "_last_scrollregion", (0, 0)):
                self._last_scrollregion = (w, total_h)
                cv.configure(scrollregion=(0, 0, w, total_h))

            if total == 0:
                for slot in self._roster_active_rows.values():
                    self._hide_roster_slot(slot)
                    self._roster_free_pool.append(slot)
                self._roster_active_rows.clear()
                self._roster_img_refs = []
                empty_msg = "최근 통화한 학생이 없습니다." if self._momotalk_nav_tab == "recent" else "검색 결과가 없습니다."
                if self._roster_empty_text_id is None:
                    self._roster_empty_text_id = cv.create_text(
                        w // 2,
                        90,
                        text=empty_msg,
                        fill="#94A3B8",
                        font=("Malgun Gothic", 9, "bold"),
                        tags="empty_msg",
                    )
                else:
                    cv.coords(self._roster_empty_text_id, w // 2, 90)
                    cv.itemconfigure(self._roster_empty_text_id, text=empty_msg, state="normal")
                return

            if self._roster_empty_text_id is not None:
                cv.itemconfigure(self._roster_empty_text_id, state="hidden")

            top_y = float(cv.canvasy(0))
            view_h = float(max(240, cv.winfo_height() or 520))
            first_idx = max(0, int((top_y - self.ROW_H) // self.ROW_H))
            last_idx = min(total, int((top_y + view_h + self.ROW_H * 2) // self.ROW_H) + 1)

            stale = [idx for idx in self._roster_active_rows if idx < first_idx or idx >= last_idx]
            for idx in stale:
                self._roster_free_pool.append(self._roster_active_rows.pop(idx))

            cur_sel = self._get_selected_roster_eid()
            self._roster_last_sel_eid = cur_sel
            self._roster_last_sel_active = bool(self._momotalk_char_activated)
            hov_cid = getattr(self, "_roster_hover_cid", None)

            # Bind bottom-up so top-most visible uncached rows sit at the front of the LIFO extraction deque
            for i in range(last_idx - 1, first_idx - 1, -1):
                eid = self._momotalk_filtered_cids[i]
                slot = self._roster_active_rows.get(i)
                if slot is None:
                    slot = self._roster_free_pool.pop() if self._roster_free_pool else self._create_roster_slot(w)
                    self._roster_active_rows[i] = slot
                self._bind_roster_slot(
                    slot,
                    i,
                    eid,
                    w,
                    is_sel=bool(cur_sel and eid == cur_sel),
                    is_hov=(eid == hov_cid),
                    force_all=force_all,
                )

            for unused_slot in self._roster_free_pool:
                self._hide_roster_slot(unused_slot)

            self._roster_img_refs = [
                s["photo_ref"] for s in self._roster_active_rows.values() if s.get("photo_ref") is not None
            ]
        finally:
            self._rendering_roster = False

    def _get_active_memory_key(self) -> tuple[str, str]:
        """Return `(base_cid, track)` for the currently selected student and persona variant."""
        use_custom = bool(self.cfg.get("use_custom_persona", False))
        vcode = PERSONA_LABEL_TO_CODE.get(self.persona_variant_var.get(), str(self.cfg.get("persona_prompt_variant") or "official"))
        track = persona_variant_to_memory_track(vcode, use_custom_persona=use_custom)
        if use_custom:
            return "__custom__", "custom"
        return str(self.current_char_id or "Aru"), track

    def _update_ephemeral_toggle_style(self) -> None:
        is_eph = bool(self.temporary_call_var.get())
        if hasattr(self, "btn_momotalk_ephemeral"):
            if is_eph:
                self.btn_momotalk_ephemeral.configure(
                    text="🕵️ 기억 끄기 ON",
                    bg="#FEF3C7",
                    fg="#92400E",
                    activebackground="#FDE68A",
                    activeforeground="#78350F",
                )
            else:
                self.btn_momotalk_ephemeral.configure(
                    text="🕵️ 임시",
                    bg="#F1F5F9",
                    fg="#64748B",
                    activebackground="#E2E8F0",
                    activeforeground="#1E293B",
                )
        if hasattr(self, "lbl_live_ephemeral_badge"):
            try:
                if is_eph:
                    self.lbl_live_ephemeral_badge.pack(side="left", padx=(0, 8))
                else:
                    self.lbl_live_ephemeral_badge.pack_forget()
            except Exception:
                pass

    def toggle_temporary_call_mode(self) -> None:
        new_val = not bool(self.temporary_call_var.get())
        self.temporary_call_var.set(new_val)
        self.cfg["temporary_call_mode"] = new_val
        self._update_ephemeral_toggle_style()
        if getattr(self, "_ui_boot_complete", False):
            self._persist_cfg_locked()
        if new_val:
            self.log("🕵️ [임시 통화 ON] 다음 통화부터는 대화 기록과 장기 기억을 저장/주입하지 않습니다 (테스트용).")
        else:
            self.log("🧠 [임시 통화 OFF] 다음 통화부터 대화 기록 저장 및 학생별 기억 유지가 정상 동작합니다.")

    def _toggle_idle_profile_card_view(self) -> None:
        self._idle_force_profile_card = not bool(self._idle_force_profile_card)
        self._refresh_momotalk_header_and_cards()

    def _build_tools_menu(self) -> tk.Menu:
        menu = tk.Menu(
            self.root,
            tearoff=0,
            bg="#FFFFFF",
            fg="#0F172A",
            activebackground="#FFE4EC",
            activeforeground="#BE123C",
            font=("Malgun Gothic", 9),
        )
        if self._is_colab_s2pro_enabled():
            menu.add_command(
                label="🛑 Colab S2-Pro GPU 원격 반납",
                command=self.request_colab_gpu_release_ui,
            )
            menu.add_separator()
        if _br_attr("_is_screen_vision_available", _is_screen_vision_available)(ROOT_DIR):
            menu.add_command(
                label="📊 학습 보드 열기",
                command=self.open_economics_study_board,
            )
            menu.add_command(
                label="📌 항상 위 미니 자막 바 토글",
                command=self._toggle_mini_overlay,
            )
            menu.add_separator()
        if self._is_study_library_ui_available():
            menu.add_command(
                label="📚 공부 서재 설정",
                command=self._on_sl_open_dialog_clicked,
            )
            menu.add_separator()
        menu.add_command(
            label="🎧 스팀 스토리 일본어 풀더빙 (인연 · 메인)  Ctrl+Shift+D",
            command=self.open_story_dub_dialog,
        )
        menu.add_separator()
        if self.is_voice_reader_available():
            menu.add_command(
                label="📖 파일 낭독 스튜디오 (WAV/MP3 저장)  Ctrl+R",
                command=self.open_voice_reader_studio,
            )
            menu.add_separator()
        menu.add_command(
            label="🎙️ 스팀 음성 추출 · Fish 일괄 업로드",
            command=self.open_fish_batch_dialog,
        )
        menu.add_command(
            label="🔍 Fish Audio 인기 보이스 검색",
            command=self.open_voice_search_dialog,
        )
        menu.add_command(
            label="🧠 기억 노트 & 선생님 프로필",
            command=lambda: self.open_memory_note_dialog(
                initial_tab=0 if self._momotalk_char_activated else 1
            ),
        )
        menu.add_separator()
        menu.add_command(
            label="🔄 설정 기본값 복원 (Fish 키·AI 로그인 유지)",
            command=self.reset_settings_to_defaults_ui,
        )
        menu.add_command(
            label="🌐 브라우저 로그인 프로필 초기화",
            command=self.reset_browser_profile_ui,
        )
        menu.add_command(
            label="📋 상태 로그 보기",
            command=self.open_status_log_window,
        )
        return menu

    def _snapshot_cfg_locked(self) -> dict[str, Any]:
        with self._cfg_persist_lock:
            return deepcopy(self.cfg)

    def _persist_batch_voice_link_locked(self, cid: str, lang_up: str, mid: str) -> None:
        is_kr = str(lang_up or "").upper() == "KR"
        bucket = "saved_voices_kr" if is_kr else "saved_voices"
        other_bucket = "saved_voices" if is_kr else "saved_voices_kr"
        clean_mid = extract_model_id(mid)
        if not cid or not clean_mid:
            return
        with self._cfg_persist_lock:
            other_id = extract_model_id(str((self.cfg.get(other_bucket) or {}).get(cid) or ""))
            if other_id and clean_mid == other_id:
                _BRIDGE_LOGGER.warning(
                    "⚠️ [배치 보이스 언어 보호] '%s'의 %s 슬롯에 반대 언어 보이스 ID(%s…) 저장을 차단했습니다.",
                    cid,
                    "KR" if is_kr else "JP",
                    clean_mid[:8],
                )
                return
            self.cfg.setdefault(bucket, {})[cid] = clean_mid
            cur_rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
            if cid == self.current_char_id and (is_kr == (cur_rlang == "ko")):
                self.cfg["fish_reference_id"] = clean_mid
            _br_attr("save_bridge_config", save_bridge_config)(self.cfg)

    def _persist_batch_voice_links_bulk_locked(self, links: list[tuple[str, str, str]]) -> str | None:
        """Atomically persist multiple synced `(char_id, lang, model_id)` links in one disk write."""
        if not links:
            return None
        updated_active_mid: str | None = None
        any_written = False
        with self._cfg_persist_lock:
            cur_rlang = "ko" if str(self.cfg.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
            for cid, lang_up, mid in links:
                clean_mid = extract_model_id(mid)
                if not cid or not clean_mid:
                    continue
                is_kr = str(lang_up or "").upper() == "KR"
                bucket = "saved_voices_kr" if is_kr else "saved_voices"
                other_bucket = "saved_voices" if is_kr else "saved_voices_kr"
                other_id = extract_model_id(str((self.cfg.get(other_bucket) or {}).get(cid) or ""))
                if other_id and clean_mid == other_id:
                    _BRIDGE_LOGGER.warning(
                        "⚠️ [자동 동기화 언어 보호] '%s'의 %s 슬롯에 반대 언어 보이스 ID(%s…) 저장을 차단했습니다.",
                        cid,
                        "KR" if is_kr else "JP",
                        clean_mid[:8],
                    )
                    continue
                self.cfg.setdefault(bucket, {})[cid] = clean_mid
                any_written = True
                if cid == self.current_char_id and (is_kr == (cur_rlang == "ko")):
                    self.cfg["fish_reference_id"] = clean_mid
                    updated_active_mid = clean_mid
            if any_written:
                _br_attr("save_bridge_config", save_bridge_config)(self.cfg)
        return updated_active_mid

    def _auto_sync_fish_account_models_async(
        self,
        *,
        http_session: Any = None,
        timeout: float = 9.0,
        on_done: Any = None,
    ) -> threading.Thread | None:
        """
        Silently sync newly uploaded user-owned Fish Audio models (`GET /model?self=true`, read-only,
        zero credits spent) in a non-blocking background thread on app startup so manually uploaded
        web voices auto-link into `saved_voices` / `saved_voices_kr` without any user action.
        """
        if getattr(self, "_closing", False):
            return None
        api_key = str(self.cfg.get("fish_api_key") or "").strip()
        if not api_key:
            return None

        sync_lock = getattr(self, "_fish_auto_sync_lock", None)
        if sync_lock is None:
            sync_lock = threading.Lock()
            self._fish_auto_sync_lock = sync_lock
        with sync_lock:
            if getattr(self, "_fish_auto_sync_inflight", False):
                return None
            self._fish_auto_sync_inflight = True

        eff_timeout = max(2.0, min(15.0, float(timeout)))

        def _worker() -> None:
            res: dict[str, Any] = {"ok": False, "synced": 0}
            owns_sess = http_session is None
            sess: Any = http_session
            try:
                if getattr(self, "_closing", False):
                    return
                from src.controller.fish_batch_builder import sync_existing_fish_models

                if owns_sess:
                    sess = requests.Session()
                    sess.verify = True
                    sess.max_redirects = 0

                cfg_snap = self._snapshot_cfg_locked()
                pending_links: list[tuple[str, str, str]] = []
                res = sync_existing_fish_models(
                    api_key=api_key,
                    cfg=cfg_snap,
                    characters=self.characters,
                    overwrite=False,
                    prefer_new_self_owned=True,
                    http_session=sess,
                    log_cb=None,
                    max_retries=0,
                    timeout=eff_timeout,
                    persist_voice_link_cb=lambda c, l, m: pending_links.append((c, l, m)),
                )
                if getattr(self, "_closing", False):
                    return
                if res.get("ok") and pending_links:
                    active_mid = self._persist_batch_voice_links_bulk_locked(pending_links)
                    synced_cnt = len(pending_links)

                    def _apply_ui() -> None:
                        if getattr(self, "_closing", False):
                            return
                        if active_mid and hasattr(self, "ref_id_var"):
                            try:
                                self.ref_id_var.set(active_mid)
                            except Exception:
                                pass
                        try:
                            if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                                self._refresh_character_filter_list(keep_current=True)
                            else:
                                self._render_roster_visible(force_all=True)
                            self._refresh_momotalk_header_and_cards()
                        except Exception:
                            pass
                        try:
                            self.log(f"🔄 [자동 동기화] 내 Fish Audio 계정의 새 보이스 {synced_cnt}개를 자동으로 연결했습니다!")
                        except Exception:
                            pass

                    try:
                        self._schedule_ui(_apply_ui)
                    except Exception:
                        pass
            except Exception:
                # Silently ignore offline/auth/timeout errors on startup — zero popups
                pass
            finally:
                if owns_sess and sess is not None:
                    try:
                        sess.close()
                    except Exception:
                        pass
                with sync_lock:
                    self._fish_auto_sync_inflight = False
                if callable(on_done):
                    try:
                        on_done(res)
                    except Exception:
                        pass

        th = threading.Thread(target=_worker, daemon=True, name="auto-sync-fish-models")
        self._track_startup_bg_thread(th)
        th.start()
        return th

    def _open_tools_menu(self) -> None:
        menu = self._build_tools_menu()
        self._tools_menu = menu
        try:
            bx = self.btn_hdr_tools.winfo_rootx()
            by = self.btn_hdr_tools.winfo_rooty() + self.btn_hdr_tools.winfo_height() + 2
            menu.tk_popup(bx, by)
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def open_fish_batch_dialog(self) -> None:
        from src.controller.fish_batch_dialog import FishBatchDialog

        def _on_linked(cid: str, lang_up: str, mid: str) -> None:
            def _sync_ui() -> None:
                if cid == self.current_char_id and str(lang_up or "").upper() == self._voice_lang_code():
                    if hasattr(self, "ref_id_var"):
                        try:
                            self.ref_id_var.set(mid)
                        except Exception:
                            pass
                if getattr(self, "_momotalk_sort_mode", "default") == "heart" or bool(getattr(self, "_roster_voice_only", False)):
                    self._refresh_character_filter_list(keep_current=True)
                else:
                    self._render_roster_visible(force_all=True)
                self._refresh_momotalk_header_and_cards()

            try:
                self._schedule_ui(_sync_ui)
            except Exception:
                pass

        def _on_done() -> None:
            try:
                self._refresh_momotalk_header_and_cards()
                self._render_roster_visible(force_all=True)
            except Exception:
                pass

        FishBatchDialog(
            self.root,
            cfg=self._snapshot_cfg_locked(),
            characters=self.characters,
            api_key_getter=lambda: str(self.cfg.get("fish_api_key") or "").strip(),
            on_model_linked=_on_linked,
            on_finished=_on_done,
            persist_voice_link_cb=self._persist_batch_voice_link_locked,
        )

    def open_voice_reader_studio(self, *, auto_probe_drama3: bool = False) -> Any:
        """Open (or raise if already open) the Voice Reader Studio dialog for document-to-voice export."""
        if getattr(self, "_closing", False):
            return None
        try:
            from src.controller.voice_reader_studio import open_voice_reader_studio_dialog
        except ImportError as exc:
            self.log(f"⚠️ [파일 낭독 스튜디오] 모듈을 불러올 수 없습니다: {exc}")
            try:
                messagebox.showerror(
                    "파일 낭독 스튜디오 오류",
                    "파일 낭독 스튜디오 모듈(src/controller/voice_reader_studio.py)을 불러올 수 없습니다.\n"
                    f"상세: {exc}",
                    parent=self.root,
                )
            except Exception:
                pass
            return None
        try:
            dlg = open_voice_reader_studio_dialog(self)
            self._voice_reader_studio_dlg = dlg
            if auto_probe_drama3 and dlg is not None and getattr(dlg, "_has_drama3", False):
                probe_fn = getattr(dlg, "probe_drama3_status_async", None)
                if callable(probe_fn):
                    kw = self._filter_supported_kwargs(
                        probe_fn,
                        {"force_refresh": True, "auto_select_on_online": True},
                    )
                    probe_fn(**kw)
            return dlg
        except Exception as exc:
            safe_err = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self.log(f"❌ [파일 낭독 스튜디오 실행 오류] {safe_err}")
            try:
                messagebox.showerror(
                    "파일 낭독 스튜디오 오류",
                    f"파일 낭독 스튜디오 창을 여는 중 오류가 발생했습니다:\n{safe_err}",
                    parent=self.root,
                )
            except Exception:
                pass
            return None

    # ------------------------------------------------------------------ Steam Story Japanese Full-Dubbing
    def _on_story_dub_shortcut(self, _event: tk.Event[Any] | None = None) -> str | None:
        self.open_story_dub_dialog()
        return "break"

    def _update_story_dub_button_style(self, running: bool) -> None:
        nav_btn = getattr(self, "_nav_btn_story_dub", None)
        if nav_btn is not None:
            try:
                if running:
                    nav_btn.configure(
                        text="🟢\n더빙ON",
                        bg="#10B981",
                        fg="#FFFFFF",
                        activebackground="#059669",
                    )
                else:
                    nav_btn.configure(
                        text="🎧\n스토리",
                        bg="#374254",
                        fg="#E2E8F0",
                        activebackground="#4B586E",
                    )
            except Exception:
                pass
        btn = getattr(self, "btn_hdr_story_dub", None)
        if btn is None:
            return
        try:
            if running:
                btn.configure(
                    text="🟢 스토리 더빙 ON",
                    bg="#10B981",
                    activebackground="#059669",
                )
            else:
                btn.configure(
                    text="🎧 스토리 더빙",
                    bg="#4F46E5",
                    activebackground="#4338CA",
                )
        except Exception:
            pass

    def open_story_dub_dialog(self) -> Any:
        """Open (or raise if already open) the Steam Blue Archive Story Japanese Full-Dubbing panel."""
        if getattr(self, "_closing", False):
            return None
        try:
            from src.story_dub import StoryDubController
        except ImportError as exc:
            self.log(f"⚠️ [스토리 일본어 풀더빙] 모듈을 불러올 수 없습니다: {exc}")
            try:
                messagebox.showerror(
                    "스토리 풀더빙 오류",
                    f"스토리 풀더빙 모듈(src/story_dub)을 불러올 수 없습니다:\n{exc}",
                    parent=self.root,
                )
            except Exception:
                pass
            return None
        try:
            if getattr(self, "_story_dub_ctrl", None) is None:
                self._story_dub_ctrl = StoryDubController(
                    self,
                    on_running_changed=self._update_story_dub_button_style,
                )
            return self._story_dub_ctrl.open_dialog()
        except Exception as exc:
            safe_err = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
            self.log(f"❌ [스토리 풀더빙 오류] {safe_err}")
            try:
                messagebox.showerror(
                    "스토리 풀더빙 오류",
                    f"스토리 풀더빙 창을 여는 중 오류가 발생했습니다:\n{safe_err}",
                    parent=self.root,
                )
            except Exception:
                pass
            return None

    def _cleanup_story_dub(self) -> None:
        ctrl = getattr(self, "_story_dub_ctrl", None)
        self._story_dub_ctrl = None
        if ctrl is not None:
            try:
                ctrl.shutdown()
            except Exception:
                pass

    # ------------------------------------------------------------------ Local-Only Screen Vision & Study Board
    def _init_screen_vision(self) -> None:
        try:
            from src.screen_vision import (
                EconomicsStudyBoard,
                GlobalHotkeyManager,
                MiniSubtitleOverlay,
                ScreenWatcher,
                load_screen_vision_config,
            )

            self._sv_cfg = load_screen_vision_config()
            self._screen_watcher = ScreenWatcher(
                self._sv_cfg,
                is_busy_cb=self._is_screen_vision_busy,
                on_proactive_trigger=self._on_screen_proactive_trigger,
                on_status_change=self._on_screen_watcher_status_changed,
                on_log=self.log,
            )
            self._study_board = EconomicsStudyBoard(on_log=self.log)
            self._mini_overlay = MiniSubtitleOverlay(
                self.root,
                on_toggle_pause=self._on_screen_hotkey_toggle_share,
                on_instant_look=self._on_screen_instant_look,
                on_open_board=self.open_economics_study_board,
                on_close=self._on_mini_overlay_closed,
                on_position_changed=self._on_mini_overlay_position_changed,
                alpha=float(self._sv_cfg.get("mini_overlay_alpha", 0.90)),
                init_x=self._sv_cfg.get("mini_overlay_x"),
                init_y=self._sv_cfg.get("mini_overlay_y"),
            )
            self._global_hotkeys = GlobalHotkeyManager(on_log=self.log)
            self._sync_screen_vision_hotkeys()
        except Exception as exc:
            self._sv_available = False
            self._screen_watcher = None
            self._study_board = None
            self._mini_overlay = None
            self._global_hotkeys = None
            try:
                self.log(f"⚠️ [화면 공유 초기화 생략] {exc}")
            except Exception:
                pass

    def _build_screen_vision_bar(self, parent: tk.Misc) -> None:
        self._sv_target_var = tk.StringVar(value="🖥️ 모니터 1")
        self._sv_status_var = tk.StringVar(value="대기 중")

        bar = tk.Frame(parent, bg="#1E293B", padx=12, pady=5)
        bar.pack(fill="x")
        self._momo_screen_bar = bar

        # Row 1: Toggle + Mode + Expanding Target Picker + Refresh (fits comfortably even at 820px total width)
        row1 = tk.Frame(bar, bg="#1E293B")
        row1.pack(fill="x")

        self.btn_sv_toggle = tk.Button(
            row1,
            text="🖥️ 화면 공유 OFF",
            command=self._on_sv_toggle_clicked,
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            disabledforeground="#94A3B8",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_sv_toggle.pack(side="left", padx=(0, 5))
        _attach_hover_tooltip(self.btn_sv_toggle, self._get_sv_toggle_tooltip)

        self.btn_sv_mode_chat = tk.Button(
            row1,
            text="🎮 대화",
            command=lambda: self._set_screen_vision_mode("active_chat"),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=3,
            cursor="hand2",
        )
        self.btn_sv_mode_chat.pack(side="left", padx=(0, 2))
        _attach_hover_tooltip(self.btn_sv_mode_chat, "🎮 적극적 대화 모드 — 화면 변화에 맞춰 즉각 티키타카 리액션")

        self.btn_sv_mode_study = tk.Button(
            row1,
            text="📚 공부",
            command=lambda: self._set_screen_vision_mode("econ_study"),
            bg="#334155",
            fg="#CBD5E1",
            activebackground="#0F766E",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=3,
            cursor="hand2",
        )
        self.btn_sv_mode_study.pack(side="left", padx=(0, 6))
        _attach_hover_tooltip(self.btn_sv_mode_study, "📚 공부 모드 — 수식·그래프·학습 보드 자동 연동")

        self.btn_sv_refresh = tk.Button(
            row1,
            text="🔄",
            command=lambda: self._refresh_screen_vision_targets(silent=False),
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Segoe UI Emoji", 8, "bold"),
            relief="flat",
            padx=6,
            pady=2,
            cursor="hand2",
        )
        self.btn_sv_refresh.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(self.btn_sv_refresh, "모니터 및 캡처 가능한 창 목록 새로고침")

        self.cmb_sv_target = ttk.Combobox(
            row1,
            textvariable=self._sv_target_var,
            values=[],
            state="readonly",
            width=18,
        )
        self.cmb_sv_target.pack(side="left", fill="x", expand=True)
        self.cmb_sv_target.bind("<<ComboboxSelected>>", self._on_sv_target_selected)

        # Row 2: Quick Action Buttons (packed right FIRST so they NEVER clip) + Status label on left
        row2 = tk.Frame(bar, bg="#1E293B")
        row2.pack(fill="x", pady=(4, 0))

        self.btn_hdr_story_dub = tk.Button(
            row2,
            text="🎧 스토리 더빙",
            command=self.open_story_dub_dialog,
            bg="#4F46E5",
            fg="#FFFFFF",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_hdr_story_dub.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(
            self.btn_hdr_story_dub,
            "스팀 블루 아카이브 인연·메인 스토리 일본어 풀더빙 & 원문 요미가나 오버레이 (Ctrl+Shift+D)",
        )

        self.btn_sv_overlay = tk.Button(
            row2,
            text="📌 미니 바",
            command=self._toggle_mini_overlay,
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_sv_overlay.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(self.btn_sv_overlay, "항상 위 미니 자막 바 표시/숨김 (Ctrl+Shift+B)")

        self.btn_sv_board = tk.Button(
            row2,
            text="📊 학습 보드",
            command=self.open_economics_study_board,
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_sv_board.pack(side="right", padx=(4, 0))
        _attach_hover_tooltip(self.btn_sv_board, "수식·그래프·학습 보드 열기")

        self.btn_sv_instant_look = tk.Button(
            row2,
            text="👀 지금 봐!",
            command=self._on_screen_instant_look,
            bg="#0284C7",
            fg="#FFFFFF",
            activebackground="#0369A1",
            activeforeground="#FFFFFF",
            disabledforeground="#94A3B8",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_sv_instant_look.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(self.btn_sv_instant_look, self._get_sv_instant_look_tooltip)

        self.lbl_sv_status = tk.Label(
            row2,
            textvariable=self._sv_status_var,
            bg="#1E293B",
            fg="#94A3B8",
            font=("Malgun Gothic", 8),
            anchor="w",
        )
        self.lbl_sv_status.pack(side="left", fill="x", expand=True)

        self._refresh_screen_vision_bar_ui()

    def _get_sv_toggle_tooltip(self) -> str:
        if self._get_ai_provider() != "gemini":
            return "화면 공유는 제미나이 모드 전용입니다"
        if self._screen_watcher is not None and self._screen_watcher.enabled:
            return "실시간 화면 공유 끄기 (일시정지/전환 단축키: Ctrl+Shift+S)"
        return "실시간 화면 공유 켜기 — 100% RAM 캡처 (민감 창 자동 보호 · Ctrl+Shift+S)"

    def _get_sv_instant_look_tooltip(self) -> str:
        if self._get_ai_provider() != "gemini":
            return "화면 공유는 제미나이 모드 전용입니다"
        return "지금 화면을 즉시 캡처해 캐릭터에게 반응/해설 요청 (Ctrl+Shift+V)"

    def _refresh_screen_vision_targets(self, *, silent: bool = True) -> None:
        if not self._sv_available:
            return
        try:
            from src.screen_vision import list_capturable_windows, list_monitors

            monitors = list_monitors()
            windows = list_capturable_windows(exclude_pids={os.getpid()})
        except Exception as exc:
            if not silent:
                self.log(f"⚠️ [화면 공유] 모니터/창 목록 조회 실패: {exc}")
            return

        targets: list[tuple[str, dict[str, Any]]] = []
        seen_labels: set[str] = set()
        for mon in monitors:
            lbl = mon.label
            if lbl in seen_labels:
                lbl = f"{lbl} #{mon.index + 1}"
            seen_labels.add(lbl)
            targets.append(
                (
                    lbl,
                    {
                        "target_kind": "monitor",
                        "target_monitor_index": int(mon.index),
                        "target_window_title": "",
                        "target_window_process": "",
                    },
                )
            )
        for win in windows[:40]:
            lbl = win.label
            if lbl in seen_labels:
                lbl = f"{lbl} ({win.hwnd})"
            seen_labels.add(lbl)
            targets.append(
                (
                    lbl,
                    {
                        "target_kind": "window",
                        "target_monitor_index": int(self._sv_cfg.get("target_monitor_index", 0) or 0),
                        "target_window_title": win.title,
                        "target_window_process": win.process_name,
                    },
                )
            )

        if not targets:
            targets.append(
                (
                    "🖥️ 모니터 1",
                    {
                        "target_kind": "monitor",
                        "target_monitor_index": 0,
                        "target_window_title": "",
                        "target_window_process": "",
                    },
                )
            )

        self._sv_targets = targets
        labels = [lbl for lbl, _ in targets]
        selected_lbl = labels[0]
        cur_kind = str(self._sv_cfg.get("target_kind") or "monitor")
        if cur_kind == "window":
            want_title = str(self._sv_cfg.get("target_window_title") or "").casefold()
            want_proc = str(self._sv_cfg.get("target_window_process") or "").casefold()
            for lbl, desc in targets:
                if desc["target_kind"] != "window":
                    continue
                t_low = str(desc["target_window_title"]).casefold()
                p_low = str(desc["target_window_process"]).casefold()
                if (want_title and want_title == t_low) or (want_proc and want_proc == p_low and (not want_title or want_title in t_low)):
                    selected_lbl = lbl
                    break
        else:
            want_idx = int(self._sv_cfg.get("target_monitor_index") or 0)
            for lbl, desc in targets:
                if desc["target_kind"] == "monitor" and int(desc["target_monitor_index"]) == want_idx:
                    selected_lbl = lbl
                    break

        if hasattr(self, "cmb_sv_target") and self.cmb_sv_target is not None:
            try:
                self.cmb_sv_target.configure(values=labels)
            except Exception:
                pass
        if self._sv_target_var is not None:
            self._sv_target_var.set(selected_lbl)
        if not silent:
            self.log(f"🔄 [화면 공유] 캡처 대상 목록을 새로고침했습니다 ({len(monitors)} 모니터 · {len(windows)} 창).")

    def _on_sv_target_selected(self, _event: Any = None) -> None:
        if not self._sv_available or self._sv_target_var is None:
            return
        chosen = self._sv_target_var.get()
        desc = next((d for lbl, d in self._sv_targets if lbl == chosen), None)
        if desc is None:
            return
        self._sv_cfg.update(desc)
        if self._screen_watcher is not None:
            self._screen_watcher.update_config(self._sv_cfg)
        try:
            from src.screen_vision.config import save_screen_vision_config

            save_screen_vision_config(self._sv_cfg)
        except Exception:
            pass
        self._refresh_screen_vision_bar_ui()
        self.log(f"🖥️ [화면 공유 대상 변경] {chosen}")

    def _on_sv_toggle_clicked(self) -> None:
        if not self._sv_available or self._screen_watcher is None:
            return
        if self._get_ai_provider() != "gemini":
            self.log("✨ [화면 공유] 화면 공유는 제미나이 모드 전용입니다.")
            self._refresh_screen_vision_bar_ui()
            return
        want = not self._screen_watcher.enabled
        self._set_screen_share_enabled(want, silent=False)

    def _set_screen_share_enabled(self, enabled: bool, *, silent: bool = False) -> None:
        if not self._sv_available or self._screen_watcher is None:
            return
        want = bool(enabled)
        if want and self._get_ai_provider() != "gemini":
            if not silent:
                self.log("✨ [화면 공유] 화면 공유는 제미나이 모드 전용입니다.")
            want = False
        was_enabled = bool(self._screen_watcher.enabled)
        if want:
            if not self._sv_targets:
                self._refresh_screen_vision_targets(silent=True)
            self._screen_watcher.update_config(self._sv_cfg)
            self._screen_watcher.set_enabled(True)
            if not silent and not was_enabled:
                mode_lbl = "📚 공부" if self._screen_watcher.mode == "econ_study" else "🎮 적극적 대화"
                self.log(f"🟢 [화면 공유 ON] {mode_lbl} 모드로 실시간 화면 공유를 시작했습니다 (100% RAM 캡처).")
        else:
            self._screen_watcher.set_enabled(False)
            if not silent and was_enabled:
                self.log("🖥️ [화면 공유 OFF] 실시간 화면 공유를 중지했습니다.")
        self._refresh_screen_vision_bar_ui()

    def _set_screen_vision_mode(self, mode: str, *, persist: bool = True) -> None:
        if not self._sv_available:
            return
        norm = "econ_study" if str(mode or "").strip().lower() == "econ_study" else "active_chat"
        self._sv_cfg["mode"] = norm
        if self._screen_watcher is not None:
            self._screen_watcher.set_mode(norm)
        if persist:
            try:
                from src.screen_vision.config import save_screen_vision_config

                save_screen_vision_config(self._sv_cfg)
            except Exception:
                pass
        self._refresh_screen_vision_bar_ui()
        mode_lbl = "📚 공부 모드" if norm == "econ_study" else "🎮 적극적 대화 모드"
        self.log(f"🎯 [화면 공유 모드] {mode_lbl}로 전환했습니다.")

    def _on_screen_hotkey_toggle_share(self) -> None:
        if not self._sv_available or self._screen_watcher is None or self._closing:
            return
        if self._get_ai_provider() != "gemini":
            self.log("✨ [화면 공유 단축키] 화면 공유는 제미나이 모드 전용입니다.")
            return
        if not self._screen_watcher.enabled:
            if not self.companion_running or self._call_ui_state != "connected":
                self.log("🖥️ [화면 공유 단축키] 통화가 연결된 상태에서 화면 공유를 켤 수 있습니다.")
                return
            self._set_screen_share_enabled(True, silent=False)
            return
        paused_now = self._screen_watcher.toggle_pause()
        self._refresh_screen_vision_bar_ui()
        if paused_now:
            self.log("⏸️ [화면 공유 일시정지] 단축키(Ctrl+Shift+S)로 화면 공유를 일시정지했습니다.")
        else:
            self.log("▶️ [화면 공유 재개] 화면 공유 감시를 재개했습니다.")

    def _on_screen_instant_look(self) -> None:
        if not self._sv_available or self._screen_watcher is None or self._closing:
            return
        if self._get_ai_provider() != "gemini":
            self.log("✨ [지금 봐!] 화면 공유는 제미나이 모드 전용입니다.")
            return
        if not self.companion_running or not self._companion_session_ready or self._call_ui_state != "connected":
            self.log("👀 [지금 봐!] 먼저 Gemini 통화를 연결한 뒤 사용해 주세요.")
            return
        if self._sv_instant_look_busy:
            return
        self._sv_instant_look_busy = True

        def _worker() -> None:
            try:
                if self._closing or self._screen_watcher is None:
                    return
                frame = self._screen_watcher.capture_for_instant_look()
                if frame is None:
                    self.log("⚠️ [지금 봐!] 현재 화면을 캡처하지 못했습니다. 대상 창/모니터를 확인해 주세요.")
                    return
                if frame.blocked_by_privacy:
                    self.log(
                        f"🔒 [프라이버시 보호] 민감한 창({frame.privacy_reason})이 감지되어 '지금 봐!' 전송을 차단했습니다."
                    )
                    return
                if (
                    self._closing
                    or (not self.companion_running)
                    or (not self._companion_session_ready)
                    or self._get_ai_provider() != "gemini"
                ):
                    return
                mode = str(self._screen_watcher.mode)
                prompt_hint = (
                    "지금 화면에 보이는 경제학 개념·문제·그래프를 함께 보고 핵심을 이해하기 쉽게 설명해 줘."
                    if mode == "econ_study"
                    else "지금 내가 보고 있는 화면을 같이 보고 자연스럽게 반응해 줘!"
                )
                now = time.monotonic()
                with self.companion_sm._lock:
                    cur_state = self.companion_sm.state
                    pre_state = self.companion_sm._pre_listen_state
                pb_busy = now < (self._active_audio_playing_until + 0.25)
                if (
                    cur_state in (CompanionState.SPEAKING, CompanionState.THINKING)
                    or pre_state in (CompanionState.SPEAKING, CompanionState.THINKING)
                    or pb_busy
                ):
                    with self._turn_interrupt_lock:
                        self._active_turn_interrupt.set()
                        self.abort_current_playback()
                        self._active_audio_playing_until = 0.0
                        self._barge_in_ducking = False
                    self._abort_active_browser_prompt()

                with self._turn_interrupt_lock:
                    confirmed = self.companion_sm.on_user_speech_confirmed(now)
                    if confirmed:
                        turn_seq = self.companion_sm.current_turn_seq
                        self._drain_companion_turn_queue()
                        enqueued = self._enqueue_companion_turn(
                            "instant_look",
                            {"frame": frame, "prompt_hint": prompt_hint},
                            revert_turn_seq=turn_seq,
                        )
                    else:
                        enqueued = False
                if confirmed and enqueued:
                    self.log(f"👀 [지금 봐!] 현재 화면({frame.target_label})을 캡처해 캐릭터에게 전달합니다...")
            except Exception as exc:
                self.log(f"⚠️ [지금 봐!] 처리 중 오류: {exc}")
            finally:
                self._sv_instant_look_busy = False

        threading.Thread(target=_worker, daemon=True, name="screen-vision-instant-look").start()

    def open_economics_study_board(self) -> None:
        if not self._sv_available or self._study_board is None:
            return
        try:
            self._study_board.open()
        except Exception as exc:
            self.log(f"⚠️ [학습 보드] 열기 실패: {exc}")

    def _toggle_mini_overlay(self) -> None:
        if not self._sv_available or self._mini_overlay is None or self._closing:
            return
        try:
            if self._mini_overlay.is_visible():
                self._mini_overlay.hide()
                self._sv_cfg["mini_overlay_enabled"] = False
                self.log("📌 [미니 자막 바] 숨김")
            else:
                self._mini_overlay.show()
                self._sv_cfg["mini_overlay_enabled"] = True
                self._sync_mini_overlay_status()
                if self._subtitle_entries:
                    self._mirror_subtitle_to_mini_overlay(self._subtitle_entries[-1])
                self.log("📌 [미니 자막 바] 항상 위 표시 (화면 캡처에서 자동 제외됨)")
            try:
                from src.screen_vision.config import save_screen_vision_config

                save_screen_vision_config(self._sv_cfg)
            except Exception:
                pass
            self._refresh_screen_vision_bar_ui()
        except Exception as exc:
            self.log(f"⚠️ [미니 자막 바] 토글 오류: {exc}")

    def _on_mini_overlay_closed(self) -> None:
        if not self._sv_available:
            return
        self._sv_cfg["mini_overlay_enabled"] = False
        try:
            from src.screen_vision.config import save_screen_vision_config

            save_screen_vision_config(self._sv_cfg)
        except Exception:
            pass
        self._refresh_screen_vision_bar_ui()

    def _on_mini_overlay_position_changed(self, x: int, y: int) -> None:
        if not self._sv_available:
            return
        self._sv_cfg["mini_overlay_x"] = int(x)
        self._sv_cfg["mini_overlay_y"] = int(y)
        try:
            from src.screen_vision.config import save_screen_vision_config

            save_screen_vision_config(self._sv_cfg)
        except Exception:
            pass

    def _sync_screen_vision_hotkeys(self) -> None:
        if not self._sv_available or self._global_hotkeys is None or self._closing:
            return
        try:
            if bool(self._sv_cfg.get("hotkeys_enabled", True)):
                self._global_hotkeys.start(
                    {
                        "toggle_share": lambda: self._schedule_ui(self._on_screen_hotkey_toggle_share),
                        "instant_look": lambda: self._schedule_ui(self._on_screen_instant_look),
                        "toggle_overlay": lambda: self._schedule_ui(self._toggle_mini_overlay),
                    }
                )
            else:
                self._global_hotkeys.stop()
        except Exception as exc:
            self.log(f"⚠️ [전역 단축키] 동기화 오류: {exc}")

    def apply_screen_vision_config(self, new_cfg: dict[str, Any]) -> None:
        if not self._sv_available:
            return
        try:
            from src.screen_vision.config import sanitize_screen_vision_config

            self._sv_cfg = sanitize_screen_vision_config(new_cfg)
            if self._screen_watcher is not None:
                self._screen_watcher.update_config(self._sv_cfg)
            if self._mini_overlay is not None:
                self._mini_overlay.set_alpha(float(self._sv_cfg.get("mini_overlay_alpha", 0.90)))
            self._sync_screen_vision_hotkeys()
            self._refresh_screen_vision_bar_ui()
            self.log("🖥️ [화면 공유 설정 적용] screen_vision_config.json 저장 및 실시간 반영 완료.")
        except Exception as exc:
            self.log(f"⚠️ [화면 공유 설정 반영 오류] {exc}")

    def _on_ai_provider_changed_for_screen_vision(self, new_provider: str) -> None:
        if not self._sv_available:
            return
        norm_p = normalize_ai_provider(new_provider)
        if norm_p != "gemini" and self._screen_watcher is not None and self._screen_watcher.enabled:
            self._set_screen_share_enabled(False, silent=True)
            short = AI_PROVIDER_SHORT_NAMES.get(norm_p, norm_p)
            self.log(f"🖥️ [화면 공유 자동 종료] 화면 공유는 제미나이 모드 전용입니다 ({short} 전환으로 꺼짐).")
        self._refresh_screen_vision_bar_ui()

    def _is_screen_vision_busy(self) -> bool:
        if self._closing or (not self.companion_running) or (not self._companion_session_ready):
            return True
        if self._call_ui_state != "connected":
            return True
        if self._get_ai_provider() != "gemini":
            return True
        if not self._companion_turn_queue.empty():
            return True
        if time.monotonic() < (self._active_audio_playing_until + 0.35):
            return True
        try:
            with self.companion_sm._lock:
                if self.companion_sm.state != CompanionState.IDLE:
                    return True
        except Exception:
            return True
        return False

    def _on_screen_proactive_trigger(self, trigger_kind: str, frame: Any) -> None:
        if self._closing or (not self._sv_available) or self._is_screen_vision_busy():
            return
        if frame is None or getattr(frame, "blocked_by_privacy", False):
            return
        now = time.monotonic()
        pause_notice = False
        with self._turn_interrupt_lock:
            with self.companion_sm._lock:
                is_idle = self.companion_sm.state == CompanionState.IDLE
            if not is_idle:
                return
            trigger_screen = getattr(self.companion_sm, "trigger_screen_proactive", None)
            triggered = (
                trigger_screen(now)
                if callable(trigger_screen)
                else self.companion_sm.trigger_manual_ping(now)
            )
            if not triggered:
                if getattr(self.companion_sm, "screen_reacts_paused", False) and not getattr(
                    self, "_screen_react_pause_logged", False
                ):
                    self._screen_react_pause_logged = True
                    pause_notice = True
            else:
                self._screen_react_pause_logged = False
                turn_seq = self.companion_sm.current_turn_seq
                hint = (
                    "[STUDY_STUCK_CHECKIN]"
                    if trigger_kind == "study_checkin"
                    else "[SCREEN_CHANGE_REACT]"
                )
                enqueued = self._enqueue_companion_turn(
                    trigger_kind,
                    {"frame": frame, "prompt_hint": hint},
                    revert_turn_seq=turn_seq,
                )
        if pause_notice:
            self.log("⏸️ [화면 자동 반응 일시중지] 연속 무응답 상한에 도달해 선생님이 말씀하실 때까지 화면 자동 반응을 잠시 멈춥니다.")
            return
        if not triggered:
            return
        if enqueued:
            if trigger_kind == "study_checkin":
                self.log("📚 [공부 체크인] 같은 화면 유지 감지 → 캐릭터가 가볍게 안부를 묻습니다...")
            else:
                self.log("👀 [화면 변화 감지] 새 장면 포착 → 캐릭터가 자연스럽게 반응합니다...")

    def _on_screen_watcher_status_changed(self, status: dict[str, Any]) -> None:
        if self._closing or not self._sv_available:
            return
        snap = dict(status) if isinstance(status, dict) else {}
        self._schedule_ui(lambda s=snap: self._refresh_screen_vision_bar_ui(status_override=s))

    def _sync_mini_overlay_status(self, status: dict[str, Any] | None = None) -> None:
        if self._mini_overlay is None:
            return
        st = status
        if st is None and self._screen_watcher is not None:
            try:
                st = self._screen_watcher.get_status()
            except Exception:
                st = {}
        st = st or {}
        try:
            self._mini_overlay.update_status(
                enabled=bool(st.get("enabled", False)),
                paused=bool(st.get("paused", False)),
                mode=str(st.get("mode") or self._sv_cfg.get("mode") or "active_chat"),
                target_label=str(st.get("target_label") or ""),
                privacy_blocked=bool(st.get("privacy_blocked", False)),
                privacy_reason=str(st.get("privacy_reason") or ""),
            )
        except Exception:
            pass

    def _refresh_screen_vision_bar_ui(self, status_override: dict[str, Any] | None = None) -> None:
        if not self._sv_available:
            return
        st = status_override
        if st is None and self._screen_watcher is not None:
            try:
                st = self._screen_watcher.get_status()
            except Exception:
                st = {}
        st = st or {}
        is_gemini = self._get_ai_provider() == "gemini"
        enabled = bool(st.get("enabled", False))
        paused = bool(st.get("paused", False))
        priv_blocked = bool(st.get("privacy_blocked", False))
        priv_reason = str(st.get("privacy_reason") or "").strip()
        mode = str(st.get("mode") or self._sv_cfg.get("mode") or "active_chat")
        tgt = str(st.get("target_label") or (self._sv_target_var.get() if self._sv_target_var is not None else "")).strip()

        if hasattr(self, "btn_sv_toggle") and self.btn_sv_toggle is not None:
            try:
                if not is_gemini:
                    self.btn_sv_toggle.configure(
                        text="🖥️ 화면 공유 OFF",
                        bg="#334155",
                        fg="#94A3B8",
                        state="disabled",
                    )
                elif enabled and priv_blocked:
                    self.btn_sv_toggle.configure(
                        text="🔒 자동 일시정지",
                        bg="#D97706",
                        fg="#FFFFFF",
                        state="normal",
                    )
                elif enabled and paused:
                    self.btn_sv_toggle.configure(
                        text="⏸️ 일시정지",
                        bg="#B45309",
                        fg="#FFFFFF",
                        state="normal",
                    )
                elif enabled:
                    self.btn_sv_toggle.configure(
                        text="🟢 화면 공유 ON",
                        bg="#15803D",
                        fg="#FFFFFF",
                        state="normal",
                    )
                else:
                    self.btn_sv_toggle.configure(
                        text="🖥️ 화면 공유 OFF",
                        bg="#334155",
                        fg="#E2E8F0",
                        state="normal",
                    )
            except Exception:
                pass

        if hasattr(self, "btn_sv_instant_look") and self.btn_sv_instant_look is not None:
            try:
                self.btn_sv_instant_look.configure(
                    state="normal" if is_gemini else "disabled",
                    bg="#0284C7" if is_gemini else "#334155",
                    fg="#FFFFFF" if is_gemini else "#94A3B8",
                )
            except Exception:
                pass

        if hasattr(self, "btn_sv_mode_chat") and hasattr(self, "btn_sv_mode_study"):
            try:
                is_study = mode == "econ_study"
                self.btn_sv_mode_chat.configure(
                    bg="#334155" if is_study else "#2563EB",
                    fg="#CBD5E1" if is_study else "#FFFFFF",
                )
                self.btn_sv_mode_study.configure(
                    bg="#0F766E" if is_study else "#334155",
                    fg="#FFFFFF" if is_study else "#CBD5E1",
                )
            except Exception:
                pass

        if hasattr(self, "btn_sv_overlay") and self.btn_sv_overlay is not None:
            try:
                ov_on = bool(self._mini_overlay is not None and self._mini_overlay.is_visible())
                self.btn_sv_overlay.configure(
                    bg="#7C3AED" if ov_on else "#334155",
                    fg="#FFFFFF" if ov_on else "#E2E8F0",
                )
            except Exception:
                pass

        if self._sv_status_var is not None:
            if not is_gemini:
                status_txt = "✨ Gemini 전용 (화면 공유는 제미나이 모드에서만 사용할 수 있습니다)"
                status_fg = "#FBBF24"
            elif enabled and priv_blocked:
                reason_part = f" ({priv_reason})" if priv_reason else ""
                status_txt = f"🔒 민감 창 보호 중{reason_part} — 일반 창으로 전환하면 자동 재개됩니다"
                status_fg = "#FDE68A"
            elif enabled and paused:
                status_txt = f"⏸️ 일시정지됨 ({tgt}) · Ctrl+Shift+S로 재개"
                status_fg = "#FDE68A"
            elif enabled:
                m_lbl = "📚 공부" if mode == "econ_study" else "🎮 적극적 대화"
                status_txt = f"감시 중 ({tgt} · {m_lbl})"
                status_fg = "#86EFAC"
            else:
                status_txt = "대기 중 (화면 공유 꺼짐 · 단축키 Ctrl+Shift+S / 지금 봐! Ctrl+Shift+V)"
                status_fg = "#94A3B8"
            self._sv_status_var.set(status_txt)
            if hasattr(self, "lbl_sv_status") and self.lbl_sv_status is not None:
                try:
                    self.lbl_sv_status.configure(fg=status_fg)
                except Exception:
                    pass

        self._sync_mini_overlay_status(st)

    def _on_study_visual_received(
        self,
        spec: dict[str, Any],
        *,
        turn_char: dict[str, Any] | None = None,
        source_image_bytes: bytes | None = None,
        source_image_mime: str = "image/jpeg",
        source_meta: dict[str, Any] | None = None,
        auto_open_override: bool | None = None,
    ) -> None:
        if not self._sv_available or self._study_board is None or not isinstance(spec, dict):
            return
        try:
            ch = turn_char if isinstance(turn_char, dict) else (self.current_char if isinstance(self.current_char, dict) else {})
            char_name = str(ch.get("name_kr") or self.current_char_id or "").strip()
            auto_open = (
                bool(auto_open_override)
                if auto_open_override is not None
                else bool(self._sv_cfg.get("study_board_auto_open", True))
            )
            eff_img = source_image_bytes if source_image_bytes is not None else spec.get("source_image_bytes")
            eff_mime = (
                source_image_mime
                if source_image_bytes is not None
                else str(spec.get("source_image_mime") or source_image_mime or "image/jpeg")
            )
            eff_meta = source_meta if source_meta is not None else spec.get("source_meta")
            push_kwargs: dict[str, Any] = {
                "character_name": char_name,
                "auto_open": auto_open,
            }
            if eff_img is not None:
                push_kwargs["source_image_bytes"] = eff_img
                push_kwargs["source_image_mime"] = eff_mime
            if isinstance(eff_meta, dict) and eff_meta:
                push_kwargs["source_meta"] = eff_meta
            self._study_board.push_visual(spec, **push_kwargs)
            if eff_img is not None:
                self.log("📊 [학습 보드] 원본 페이지 연동 해설 카드 업데이트")
            else:
                self.log("📊 [학습 보드] 새 그래프/수식 카드 업데이트")
        except Exception as exc:
            self.log(f"⚠️ [학습 보드] 카드 업데이트 오류: {exc}")

    def _mirror_subtitle_to_mini_overlay(self, entry: SubtitleEntry) -> None:
        if self._mini_overlay is None or entry is None:
            return
        try:
            mode = str(self.subtitle_mode_var.get() or "jp_kr")
            if mode not in SUBTITLE_MODES:
                mode = "jp_kr"
            speaker = str(entry.char_name_kr or entry.char_name_jp or entry.char_id or "")
            self._mini_overlay.update_subtitle(
                speaker=speaker,
                jp_text=str(entry.jp_text or ""),
                kr_text=str(entry.kr_text or ""),
                subtitle_mode=mode,
            )
        except Exception:
            pass

    def _cleanup_screen_vision(self) -> None:
        if getattr(self, "_sv_cleaned_up", False):
            return
        self._sv_cleaned_up = True
        hk = getattr(self, "_global_hotkeys", None)
        if hk is not None:
            try:
                hk.stop()
            except Exception:
                pass
        watcher = getattr(self, "_screen_watcher", None)
        if watcher is not None:
            try:
                watcher.close()
            except Exception:
                pass
        board = getattr(self, "_study_board", None)
        if board is not None:
            try:
                board.close()
            except Exception:
                pass
        overlay = getattr(self, "_mini_overlay", None)
        if overlay is not None and threading.current_thread() is threading.main_thread():
            try:
                overlay.destroy()
            except Exception:
                pass
        self._cleanup_study_library_ui()

    # ------------------------------------------------------------------ Local Study Library & Live Book Reading Bar
    def _is_study_library_ui_available(self) -> bool:
        if hasattr(self, "_sl_available"):
            return bool(getattr(self, "_sl_available", False))
        try:
            init_py = (ROOT_DIR / "src" / "study_library" / "__init__.py").resolve()
            return init_py.is_file() and (not init_py.is_symlink()) and init_py.is_relative_to(ROOT_DIR.resolve())
        except Exception:
            return False

    @staticmethod
    def _format_sl_compact_text(text: str, max_chars: int = 44) -> str:
        clean = " ".join(str(text or "").split())
        if len(clean) <= max_chars:
            return clean
        return clean[: max(8, max_chars - 1)].rstrip() + "…"

    @staticmethod
    def _strip_sl_book_ext(title: str) -> str:
        s = str(title or "").strip()
        for ext in (".pdf", ".docx", ".txt", ".md"):
            if s.lower().endswith(ext):
                return s[: -len(ext)].strip()
        return s

    def _build_study_library_bar(self, parent: tk.Misc) -> None:
        self._sl_context_var = tk.StringVar(master=self.root, value="폴더 미설정")
        self._sl_status_var = tk.StringVar(master=self.root, value="공부 서재 대기 중")
        self._sl_last_ui_state: dict[str, Any] = {}

        outer = tk.Frame(parent, bg="#1E293B")
        outer.pack(fill="x")
        self._momo_study_lib_bar = outer

        # Subtle slate separator so Study Library bar reads distinctly below Screen Vision bar
        tk.Frame(outer, bg="#334155", height=1).pack(fill="x")

        bar = tk.Frame(outer, bg="#1E293B", padx=12, pady=4)
        bar.pack(fill="x")

        # Row 1: Toggle button (left) + Settings button (right, packed FIRST) + Context pill (expands cleanly)
        row1 = tk.Frame(bar, bg="#1E293B")
        row1.pack(fill="x")

        self.btn_sl_toggle = tk.Button(
            row1,
            text="📚 공부 서재 OFF",
            command=self._on_sl_toggle_clicked,
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            disabledforeground="#94A3B8",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=2,
            cursor="hand2",
        )
        self.btn_sl_toggle.pack(side="left", padx=(0, 6))
        _attach_hover_tooltip(self.btn_sl_toggle, self._get_sl_toggle_tooltip)

        self.btn_sl_settings = tk.Button(
            row1,
            text="⚙️ 서재",
            command=self._on_sl_open_dialog_clicked,
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
        )
        self.btn_sl_settings.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(
            self.btn_sl_settings,
            "공부 서재 설정 & 책꽂이 관리 열기 (교재 폴더 · 과목 체크 · 책갈피 · 색인 새로고침)",
        )

        self._sl_context_pill = tk.Frame(
            row1,
            bg="#0F172A",
            highlightbackground="#334155",
            highlightthickness=1,
            padx=8,
            pady=2,
        )
        self._sl_context_pill.pack(side="left", fill="x", expand=True)

        self.lbl_sl_context = tk.Label(
            self._sl_context_pill,
            textvariable=self._sl_context_var,
            bg="#0F172A",
            fg="#CBD5E1",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            width=1,
            cursor="hand2",
        )
        self.lbl_sl_context.pack(fill="x", expand=True)
        self.lbl_sl_context.bind("<Button-1>", lambda _e: self._on_sl_open_dialog_clicked())
        self._sl_context_pill.bind("<Button-1>", lambda _e: self._on_sl_open_dialog_clicked())
        _attach_hover_tooltip(self.lbl_sl_context, self._get_sl_context_tooltip)
        _attach_hover_tooltip(self._sl_context_pill, self._get_sl_context_tooltip)

        # Row 2: Live playback/page controls (packed RIGHT FIRST so never clipped) + live status on left
        row2 = tk.Frame(bar, bg="#1E293B")
        row2.pack(fill="x", pady=(4, 0))

        self.btn_sl_next = tk.Button(
            row2,
            text="다음 ▶",
            command=lambda: self._on_sl_step_page_clicked(1),
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            disabledforeground="#64748B",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_sl_next.pack(side="right", padx=(3, 0))
        _attach_hover_tooltip(
            self.btn_sl_next,
            "다음 페이지로 이동 (통화 중 음성 명령: '다음 페이지', '다음 쪽')",
        )

        self.btn_sl_play_pause = tk.Button(
            row2,
            text="▶ 읽기",
            command=self._on_sl_play_pause_clicked,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            disabledforeground="#64748B",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=9,
            pady=2,
            cursor="hand2",
        )
        self.btn_sl_play_pause.pack(side="right", padx=(3, 0))
        _attach_hover_tooltip(self.btn_sl_play_pause, self._get_sl_play_pause_tooltip)

        self.btn_sl_prev = tk.Button(
            row2,
            text="◀ 이전",
            command=lambda: self._on_sl_step_page_clicked(-1),
            bg="#334155",
            fg="#E2E8F0",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            disabledforeground="#64748B",
            font=("Malgun Gothic", 8, "bold"),
            relief="flat",
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.btn_sl_prev.pack(side="right", padx=(6, 0))
        _attach_hover_tooltip(
            self.btn_sl_prev,
            "이전 페이지로 이동 (통화 중 음성 명령: '이전 페이지', '앞 페이지')",
        )

        self.lbl_sl_status = tk.Label(
            row2,
            textvariable=self._sl_status_var,
            bg="#1E293B",
            fg="#94A3B8",
            font=("Malgun Gothic", 8),
            anchor="w",
            width=1,
        )
        self.lbl_sl_status.pack(side="left", fill="x", expand=True)
        _attach_hover_tooltip(self.lbl_sl_status, self._get_sl_status_tooltip)

        outer.bind(
            "<Destroy>",
            lambda ev: self._cleanup_study_library_ui() if getattr(ev, "widget", None) is outer else None,
            add="+",
        )
        self._refresh_study_library_bar()

    def _get_sl_ui_state_snapshot(self) -> dict[str, Any]:
        getter = getattr(self, "get_study_library_ui_state", None)
        if callable(getter):
            try:
                snap = getter()
                if isinstance(snap, dict):
                    return dict(snap)
            except Exception:
                pass
        cached = getattr(self, "_sl_last_ui_state", None)
        return dict(cached) if isinstance(cached, dict) else {}

    def _get_sl_toggle_tooltip(self) -> str:
        st = self._get_sl_ui_state_snapshot()
        enabled = bool(st.get("enabled", False))
        fitz_ok = bool(st.get("fitz_available", True))
        extra = (
            ""
            if fitz_ok
            else "\n⚠️ PyMuPDF 미설치: .txt/.md/.docx는 바로 지원되며 PDF는 `pip install pymupdf` 설치 후 읽을 수 있습니다."
        )
        if enabled:
            return (
                "공부 서재 끄기 — 통화 중 교재 검색·실시간 책 낭독 기능을 잠시 끕니다.\n"
                "음성 예시: '81페이지 읽어줘' · '쉽게 설명하면서 읽어줘' · '해설편 70쪽 봐줘'" + extra
            )
        return (
            "공부 서재 켜기 — 로컬 교재(PDF/TXT/MD/DOCX)를 캐릭터와 함께 보고 실시간으로 읽습니다.\n"
            "음성 예시: '트리니티 거시 p.81 읽어줘' · '잠깐 멈춰' · '이어서 읽어줘'" + extra
        )

    def _get_sl_context_tooltip(self) -> str:
        st = self._get_sl_ui_state_snapshot()
        root_dir = str(st.get("root_dir") or "").strip()
        nb_name = str(st.get("notebook_name") or "").strip()
        nb_attached = bool(st.get("notebook_attached", False))
        if (not root_dir) and (not nb_name):
            return "교재 폴더와 Gemini 노트북이 설정되지 않았습니다. 클릭하거나 [⚙️ 서재] 버튼을 눌러 설정하세요."
        shelf = str(st.get("shelf_name") or "").strip()
        title = str(st.get("book_title") or "").strip()
        pdf_p = int(st.get("pdf_page") or 0)
        printed_p = st.get("printed_page")
        total_p = int(st.get("total_pages") or 0)
        book_cnt = int(st.get("book_count") or 0)
        active_cnt = int(st.get("active_book_count") or 0)

        lines: list[str] = []
        if nb_name:
            nb_state = "대화 연결됨" if nb_attached else "대화 시작 시 자동 첨부"
            lines.append(f"📓 Gemini 노트북: {nb_name} ({nb_state})")
        if root_dir:
            lines.append(f"📁 서재 폴더: {root_dir}")
            lines.append(f"📚 활성 교재: {active_cnt}권 / 전체 {book_cnt}권")
        if title:
            book_line = f"📖 현재 책: {shelf + ' · ' if shelf else ''}{title}"
            lines.append(book_line)
            page_bits: list[str] = []
            if printed_p is not None and int(printed_p) > 0:
                page_bits.append(f"인쇄 p.{int(printed_p)}")
            if pdf_p > 0:
                page_bits.append(f"PDF {pdf_p}/{total_p}p" if total_p > 0 else f"PDF {pdf_p}p")
            if page_bits:
                lines.append("🔖 현재 위치: " + " · ".join(page_bits))
        lines.append("클릭하면 [공부 서재 설정 & 책꽂이 관리] 창을 엽니다.")
        return "\n".join(lines)

    def _get_sl_play_pause_tooltip(self) -> str:
        st = self._get_sl_ui_state_snapshot()
        rstate = str(st.get("reader_state") or "idle").strip().lower()
        has_bm = bool(st.get("has_bookmark", False))
        if rstate in ("reading_faithful", "reading_explain"):
            return "현재 페이지 낭독을 즉시 일시정지하고 책갈피를 저장합니다 (음성: '잠깐 멈춰' 또는 말 걸기)"
        if rstate == "paused":
            return "저장된 책갈피 위치부터 이어서 낭독합니다 (음성: '이어서 읽어줘')"
        if has_bm:
            return "마지막으로 저장된 책갈피 위치부터 이어서 읽기를 시작합니다 (음성: '이어서 읽어줘')"
        return "선택한 책의 현재 페이지부터 실시간 읽기를 시작합니다 (음성: '원문 읽어줘' / '설명하면서 읽어줘')"

    def _get_sl_status_tooltip(self) -> str:
        st = self._get_sl_ui_state_snapshot()
        if not bool(st.get("fitz_available", True)):
            return (
                "PyMuPDF(fitz)가 설치되어 있지 않아 PDF 열기가 비활성화되었습니다.\n"
                "• .txt / .md / .docx 문서는 지금 바로 사용할 수 있습니다.\n"
                "• PDF 교재를 읽으려면 가상환경에서 `pip install pymupdf`를 실행해 주세요."
            )
        return (
            "실시간 책 읽기 음성 명령:\n"
            "• '81페이지 원문 읽어줘' / '쉽게 설명하면서 읽어줘'\n"
            "• '다음 페이지' / '이전 페이지' / '잠깐 멈춰' / '이어서 읽어줘'\n"
            "• 읽는 도중 질문하면 즉시 멈추고 현재 페이지 기준으로 설명해 줍니다."
        )

    def _on_sl_toggle_clicked(self) -> None:
        if getattr(self, "_closing", False):
            return
        fn = getattr(self, "toggle_study_library", None)
        if callable(fn):
            try:
                fn()
            except Exception as exc:
                try:
                    self.log(f"⚠️ [공부 서재] 토글 오류: {exc}")
                except Exception:
                    pass
        self._refresh_study_library_bar()

    def _on_sl_open_dialog_clicked(self) -> None:
        if getattr(self, "_closing", False):
            return
        fn = getattr(self, "open_study_library_dialog", None)
        if callable(fn):
            try:
                fn()
                return
            except Exception as exc:
                try:
                    self.log(f"⚠️ [공부 서재] 설정 창 열기 오류: {exc}")
                except Exception:
                    pass
                return
        try:
            from src.study_library.ui_dialog import open_study_library_dialog

            dlg = open_study_library_dialog(self.root, app=self)
            self._sl_dialog = dlg
        except Exception as exc:
            try:
                self.log(f"⚠️ [공부 서재] 설정 창을 열 수 없습니다: {exc}")
            except Exception:
                pass

    def _on_sl_play_pause_clicked(self) -> None:
        if getattr(self, "_closing", False):
            return
        st = self._get_sl_ui_state_snapshot()
        rstate = str(st.get("reader_state") or "idle").strip().lower()
        try:
            if rstate in ("reading_faithful", "reading_explain", "paused"):
                fn = getattr(self, "study_library_toggle_pause", None)
                if callable(fn):
                    fn()
            else:
                start_fn = getattr(self, "study_library_start_reading", None)
                if callable(start_fn):
                    start_fn()
                else:
                    toggle_fn = getattr(self, "study_library_toggle_pause", None)
                    if callable(toggle_fn):
                        toggle_fn()
        except Exception as exc:
            try:
                self.log(f"⚠️ [공부 서재] 읽기/일시정지 오류: {exc}")
            except Exception:
                pass
        self._refresh_study_library_bar()

    def _on_sl_step_page_clicked(self, delta: int) -> None:
        if getattr(self, "_closing", False):
            return
        fn = getattr(self, "study_library_step_page", None)
        if callable(fn):
            try:
                fn(int(delta))
            except Exception as exc:
                try:
                    self.log(f"⚠️ [공부 서재] 페이지 이동 오류: {exc}")
                except Exception:
                    pass
        self._refresh_study_library_bar()

    def _refresh_study_library_bar(self, state_override: dict[str, Any] | None = None) -> None:
        """Main-thread-safe refresh helper for the mini Study Library bar."""
        if getattr(self, "_closing", False):
            return
        if threading.current_thread() is not threading.main_thread():
            snap = dict(state_override) if isinstance(state_override, dict) else None
            sched = getattr(self, "_schedule_ui", None)
            if callable(sched):
                try:
                    sched(lambda s=snap: self._refresh_study_library_bar(state_override=s))
                except Exception:
                    pass
            return

        bar = getattr(self, "_momo_study_lib_bar", None)
        if bar is None:
            return
        try:
            if not bar.winfo_exists():
                return
        except Exception:
            return

        st = dict(state_override) if isinstance(state_override, dict) else self._get_sl_ui_state_snapshot()
        self._sl_last_ui_state = dict(st)

        enabled = bool(st.get("enabled", False))
        fitz_ok = bool(st.get("fitz_available", True))
        root_dir = str(st.get("root_dir") or "").strip()
        indexing = bool(st.get("indexing", False))
        index_progress = str(st.get("index_progress") or "").strip()
        shelf_name = str(st.get("shelf_name") or "").strip()
        book_id = str(st.get("book_id") or "").strip()
        book_title = str(st.get("book_title") or "").strip()
        pdf_page = int(st.get("pdf_page") or 0)
        printed_page = st.get("printed_page")
        rstate = str(st.get("reader_state") or "idle").strip().lower()
        has_bookmark = bool(st.get("has_bookmark", False))
        book_count = int(st.get("book_count") or 0)
        active_book_count = int(st.get("active_book_count") or 0)
        is_gemini = bool(st.get("is_gemini", True))
        is_gemini_browser = bool(st.get("is_gemini_browser", is_gemini))
        notebook_name = str(st.get("notebook_name") or "").strip()
        notebook_attached = bool(st.get("notebook_attached", False))

        # 1. Toggle button
        btn_toggle = getattr(self, "btn_sl_toggle", None)
        if btn_toggle is not None:
            try:
                if enabled:
                    btn_toggle.configure(
                        text="📚 공부 서재 ON",
                        bg="#0F766E",
                        fg="#FFFFFF",
                        activebackground="#0D9488",
                        activeforeground="#FFFFFF",
                    )
                else:
                    btn_toggle.configure(
                        text="📚 공부 서재 OFF",
                        bg="#334155",
                        fg="#E2E8F0",
                        activebackground="#475569",
                        activeforeground="#FFFFFF",
                    )
            except Exception:
                pass

        # 2. Current context pill
        ctx_fg = "#F8FAFC"
        nb_prefix = f"📓 {self._format_sl_compact_text(notebook_name, max_chars=16)} · " if notebook_name else ""
        if indexing:
            ctx_text = f"🔄 {index_progress or '교재 색인 중...'}"
            ctx_fg = "#93C5FD"
        elif (not root_dir) and notebook_name:
            nb_tag = "연결됨" if notebook_attached else "노트북 연동"
            ctx_text = self._format_sl_compact_text(f"📓 {notebook_name} ({nb_tag})", max_chars=46)
            ctx_fg = ("#86EFAC" if notebook_attached else "#C4B5FD") if enabled else "#94A3B8"
        elif not root_dir:
            ctx_text = "폴더 미설정 (⚙️ 서재에서 폴더·노트북 설정)"
            ctx_fg = "#94A3B8"
        elif book_title:
            short_title = self._strip_sl_book_ext(book_title)
            page_tag = ""
            if printed_page is not None:
                try:
                    p_int = int(printed_page)
                    if p_int > 0:
                        page_tag = f"p.{p_int}"
                except (TypeError, ValueError):
                    page_tag = ""
            if not page_tag and pdf_page > 0:
                page_tag = f"p.{pdf_page}"
            prefix = f"{shelf_name} · " if shelf_name else ""
            raw_ctx = f"{nb_prefix}{prefix}{short_title} {page_tag}".strip()
            ctx_text = self._format_sl_compact_text(raw_ctx, max_chars=50)
            ctx_fg = "#F8FAFC" if enabled else "#94A3B8"
        elif book_count > 0:
            raw_ready = f"{nb_prefix}서재 준비됨 ({active_book_count}/{book_count}권)"
            ctx_text = self._format_sl_compact_text(raw_ready, max_chars=50)
            ctx_fg = "#CBD5E1" if enabled else "#94A3B8"
        elif not fitz_ok:
            ctx_text = f"{nb_prefix}PyMuPDF 미설치 (.txt/.md/.docx 지원)"
            ctx_fg = "#FDE68A"
        else:
            ctx_text = f"{nb_prefix}색인된 교재 없음 (⚙️ 서재에서 새로고침)"
            ctx_fg = "#CBD5E1"

        ctx_var = getattr(self, "_sl_context_var", None)
        if ctx_var is not None:
            try:
                ctx_var.set(ctx_text)
            except Exception:
                pass
        lbl_ctx = getattr(self, "lbl_sl_context", None)
        if lbl_ctx is not None:
            try:
                lbl_ctx.configure(fg=ctx_fg)
            except Exception:
                pass
        pill = getattr(self, "_sl_context_pill", None)
        if pill is not None:
            try:
                pill.configure(highlightbackground="#14B8A6" if enabled else "#334155")
            except Exception:
                pass

        # 3. Playback & page buttons
        is_reading = rstate in ("reading_faithful", "reading_explain")
        is_paused = rstate == "paused"
        can_control = enabled and bool(root_dir) and (bool(book_id) or active_book_count > 0 or has_bookmark) and (not indexing)
        can_step = enabled and bool(root_dir) and (bool(book_id) or active_book_count > 0) and (not indexing)

        btn_pp = getattr(self, "btn_sl_play_pause", None)
        if btn_pp is not None:
            try:
                if is_reading:
                    btn_pp.configure(
                        text="⏸ 일시정지",
                        bg="#D97706",
                        fg="#FFFFFF",
                        activebackground="#B45309",
                        state="normal",
                    )
                elif is_paused:
                    btn_pp.configure(
                        text="▶ 이어읽기",
                        bg="#059669",
                        fg="#FFFFFF",
                        activebackground="#047857",
                        state="normal",
                    )
                elif has_bookmark:
                    btn_pp.configure(
                        text="▶ 이어읽기",
                        bg="#2563EB" if can_control else "#334155",
                        fg="#FFFFFF" if can_control else "#64748B",
                        activebackground="#1D4ED8",
                        state="normal" if can_control else "disabled",
                    )
                else:
                    btn_pp.configure(
                        text="▶ 읽기",
                        bg="#2563EB" if can_control else "#334155",
                        fg="#FFFFFF" if can_control else "#64748B",
                        activebackground="#1D4ED8",
                        state="normal" if can_control else "disabled",
                    )
            except Exception:
                pass

        for btn_name in ("btn_sl_prev", "btn_sl_next"):
            btn = getattr(self, btn_name, None)
            if btn is not None:
                try:
                    btn.configure(
                        state="normal" if can_step else "disabled",
                        bg="#334155" if can_step else "#1E293B",
                        fg="#E2E8F0" if can_step else "#64748B",
                    )
                except Exception:
                    pass

        # 4. Compact status line
        if indexing:
            st_text = f"🔄 {index_progress or '교재 색인 중...'}"
            st_fg = "#93C5FD"
        elif rstate == "reading_faithful":
            st_text = "📖 원문 낭독 중 · 말 걸면 즉시 일시정지 & 책갈피 저장"
            st_fg = "#86EFAC"
        elif rstate == "reading_explain":
            st_text = "💡 해설 낭독 중 · 수식·그래프는 스터디 보드 자동 연동"
            st_fg = "#5EEAD4"
        elif rstate == "paused":
            st_text = "⏸ 일시정지됨 · '이어서 읽어줘' 또는 [▶ 이어읽기]"
            st_fg = "#FDE68A"
        elif not fitz_ok:
            st_text = "⚠️ PyMuPDF 미설치 (.txt/.md/.docx 지원 · PDF: pip install pymupdf)"
            st_fg = "#FBBF24"
        elif not enabled:
            st_text = "공부 서재 꺼짐 · ON 후 '81페이지 읽어줘' 또는 노트북 통합 질문 가능"
            st_fg = "#94A3B8"
        elif notebook_name and not is_gemini_browser:
            st_text = f"⚠️ 📓 '{notebook_name}' 자동 첨부는 Gemini 전용 브라우저 모드 전용"
            st_fg = "#FBBF24"
        elif notebook_name and notebook_attached:
            st_text = f"🟢 📓 '{notebook_name}' 연결됨 · 전체 교재 통합 질문 + 로컬 페이지 낭독 가능"
            st_fg = "#86EFAC"
        elif notebook_name:
            st_text = f"📓 '{notebook_name}' 대기 중 · 대화 시작 시 자동 첨부됩니다"
            st_fg = "#C4B5FD"
        elif not root_dir:
            st_text = "⚙️ 서재에서 교재 폴더 또는 Gemini 노트북을 선택해 주세요"
            st_fg = "#FDE68A"
        elif not is_gemini:
            st_text = "📝 텍스트 참고 모드 (PDF 페이지 이미지는 Gemini 전용)"
            st_fg = "#FBBF24"
        else:
            st_text = "🟢 대기 중 · 음성으로 'OO p.81 읽어줘' · '설명해줘' 가능"
            st_fg = "#86EFAC"

        st_var = getattr(self, "_sl_status_var", None)
        if st_var is not None:
            try:
                st_var.set(st_text)
            except Exception:
                pass
        lbl_st = getattr(self, "lbl_sl_status", None)
        if lbl_st is not None:
            try:
                lbl_st.configure(fg=st_fg)
            except Exception:
                pass

    def _cleanup_study_library_ui(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        dlg = getattr(self, "_sl_dialog", None)
        self._sl_dialog = None
        if dlg is not None:
            try:
                if dlg.winfo_exists():
                    dlg.destroy()
            except Exception:
                pass
        for var_attr in ("_sl_context_var", "_sl_status_var"):
            var = getattr(self, var_attr, None)
            if isinstance(var, tk.Variable):
                try:
                    for mode, cb_name in list(var.trace_info()):
                        try:
                            if isinstance(mode, tuple):
                                for m in mode:
                                    var.trace_remove(m, cb_name)
                            else:
                                var.trace_remove(mode, cb_name)
                        except Exception:
                            pass
                except Exception:
                    pass
