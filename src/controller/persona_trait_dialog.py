"""
MomoTalk-Styled Unified Persona, Language & Personality Trait Weights Dialog (`PersonaTraitWeightsDialog`)
----------------------------------------------------------------------------------------------------------
Single-screen, responsive, overflow-safe modal opened directly from MomoTalk's `🎭` button
(next to `🧠` memory) and header persona/trait badges — no need to enter Settings to adjust:
  - Prompt Interpretation Variant (Official Canon vs 4 Fanon variants) + Proactive lead + Copy/Inspect tools
  - Student Reply Language (Japanese / Korean) & Beginner Japanese Care Mode
  - Character Persona Mode (196-character Blue Archive DB vs Custom Persona Prompt)
  - Per-Character Layer-3 Personality Trait Weights (5 presets, 8 sliders 0..3, 1-line nuance note)

Saves ONLY to `%LOCALAPPDATA%\\VoiceCompanionData\\config.json` (never touches `config/characters/*.json`).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, ttk
from typing import Any, Callable, Mapping

from src.controller.persona_trait_weights import (
    LEVEL_LABELS_KR,
    MAX_CUSTOM_NOTE_LEN,
    TRAIT_PRESETS,
    TRAIT_SPECS,
    empty_trait_profile,
    format_trait_badge_text,
    needs_layer2_anti_yandere_yield,
    normalize_trait_profile,
    sanitize_trait_custom_note,
)
from src.controller.settings_tabs_mixin import (
    PERSONA_LABEL_TO_CODE,
    PERSONA_VARIANT_LABELS,
)
from src.utils.ui_scroll import (
    ScrollableFrame,
    bind_responsive_wrap,
    detach_tk_var_traces,
    fit_window_to_screen,
    make_pinned_footer,
)

_TWO_COL_BREAKPOINT_PX = 800


def _normalize_persona_settings_dict(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, Mapping) else {}
    pvar = str(src.get("persona_prompt_variant", "official") or "official").strip()
    if pvar not in PERSONA_VARIANT_LABELS:
        pvar = "official"
    rlang = "ko" if str(src.get("reply_language", "ja") or "ja").strip().lower() == "ko" else "ja"
    jp_coach = False if rlang == "ko" else bool(src.get("jp_beginner_lover_mode", False))
    return {
        "persona_prompt_variant": pvar,
        "proactive_prompt_append": bool(src.get("proactive_prompt_append", True)),
        "reply_language": rlang,
        "jp_beginner_lover_mode": jp_coach,
        "use_custom_persona": bool(src.get("use_custom_persona", False)),
        "custom_persona_prompt": str(src.get("custom_persona_prompt", "") or ""),
    }


class PersonaTraitWeightsDialog(tk.Toplevel):
    """Unified MomoTalk modal editor for Persona/Prompt/Language settings + per-character Layer-3 trait weights."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        char_id: str,
        char_name: str,
        initial_profile: Mapping[str, Any] | None,
        on_save: Callable[[str, dict[str, Any]], None],
        initial_persona_settings: Mapping[str, Any] | None = None,
        on_save_all: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
        app: Any = None,
        traits_only: bool = False,
    ) -> None:
        super().__init__(parent)
        self.char_id = str(char_id or "").strip()
        self.char_name = str(char_name or self.char_id or "캐릭터").strip()
        self.app = app
        self._traits_only: bool = bool(traits_only)
        self._on_save = on_save
        self._on_save_all = on_save_all
        self._saved_profile: dict[str, Any] | None = None
        self._saved_persona_settings: dict[str, Any] | None = None
        self._layout_mode: str = ""

        # Layer-3 Trait Weight Tk variables
        norm_traits = normalize_trait_profile(initial_profile)
        self.trait_vars: dict[str, tk.IntVar] = {
            spec.key: tk.IntVar(master=self, value=int(norm_traits["weights"][spec.key]))
            for spec in TRAIT_SPECS
        }
        self._level_labels: dict[str, tk.Label] = {}
        self.custom_note_var = tk.StringVar(master=self, value=str(norm_traits["custom_note"]))

        # Persona / Prompt / Language Tk variables (formerly in Settings Tab 0)
        norm_ps = _normalize_persona_settings_dict(initial_persona_settings)
        self._initial_custom_persona_prompt: str = norm_ps["custom_persona_prompt"]
        self.persona_variant_var = tk.StringVar(
            master=self,
            value=PERSONA_VARIANT_LABELS.get(norm_ps["persona_prompt_variant"], PERSONA_VARIANT_LABELS["official"]),
        )
        self.proactive_prompt_var = tk.BooleanVar(master=self, value=bool(norm_ps["proactive_prompt_append"]))
        self.reply_language_var = tk.StringVar(master=self, value=norm_ps["reply_language"])
        self.jp_beginner_coach_var = tk.BooleanVar(master=self, value=bool(norm_ps["jp_beginner_lover_mode"]))
        self.use_custom_persona_var = tk.BooleanVar(master=self, value=bool(norm_ps["use_custom_persona"]))

        self.title(
            f"🎭 성격 가중치 설정 — {self.char_name}"
            if self._traits_only
            else f"🎭 페르소나 · 언어 · 성격 가중치 — {self.char_name}"
        )
        self.configure(bg="#F6F8FB")
        try:
            self.transient(parent)
        except Exception:
            pass
        self.resizable(True, True)
        self.minsize(480, 420) if self._traits_only else self.minsize(520, 440)

        self._build_ui()
        self._refresh_preview()

        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<Control-s>", lambda _e: self._save_and_close())

        try:
            if self._traits_only:
                fit_window_to_screen(
                    self,
                    preferred_w=620,
                    preferred_h=680,
                    min_w=480,
                    min_h=420,
                    center_on=parent,
                )
            else:
                fit_window_to_screen(
                    self,
                    preferred_w=1040,
                    preferred_h=720,
                    min_w=520,
                    min_h=440,
                    center_on=parent,
                )
        except Exception:
            self.geometry("600x640" if self._traits_only else "1020x700")

        # Apply initial responsive column mode right after geometry is computed
        if not self._traits_only:
            try:
                self.update_idletasks()
                self._apply_responsive_layout(max(self.winfo_width(), self.winfo_reqwidth()))
            except Exception:
                pass

        try:
            self.grab_set()
        except Exception:
            pass
        try:
            self.focus_set()
        except Exception:
            pass

    def _make_card(self, parent: tk.Misc, *, pady: tuple[int, int] = (0, 10), pad: tuple[int, int] = (12, 9)) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg="#FFFFFF",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
            padx=pad[0],
            pady=pad[1],
        )
        card.pack(fill="x", pady=pady)
        return card

    def _build_ui(self) -> None:
        # 1. Coral-Pink MomoTalk Header
        banner = tk.Frame(self, bg="#FB7390", padx=14, pady=10)
        banner.pack(side="top", fill="x")

        tk.Label(
            banner,
            text=(
                f"🎭 {self.char_name} — 성격 가중치 (Layer 3 · 대본 낭독·모모톡 공용)"
                if self._traits_only
                else f"🎭 {self.char_name} — 페르소나 · 언어 · 성격 가중치 통합 설정"
            ),
            bg="#FB7390",
            fg="#FFFFFF",
            font=("Malgun Gothic", 11, "bold"),
            anchor="w",
        ).pack(fill="x")
        lbl_sub = tk.Label(
            banner,
            text=(
                "캐릭터 고유의 1인칭·호칭·어미(DNA)는 100% 그대로 유지한 채 원하는 성향만 0~3단계로 덧입힙니다. "
                "(모모톡 메인 화면과 자동 공유되며 원본 캐릭터 JSON은 변경하지 않습니다)"
                if self._traits_only
                else (
                    "설정 창에 들어가지 않고 프롬프트 해석 버전·답변 언어·일본어 눈높이 모드·커스텀 페르소나와 "
                    "이 캐릭터 전용 성격 가중치(Layer 3)를 한 화면에서 바로 설정합니다. (원본 캐릭터 JSON은 변경하지 않습니다)"
                )
            ),
            bg="#FB7390",
            fg="#FFF1F4",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        lbl_sub.pack(fill="x", pady=(2, 0))
        bind_responsive_wrap(lbl_sub, pad=28, min_wrap=260, container=banner)

        # 2. Pinned Bottom Footer (packed BEFORE body so it NEVER clips on compact screens!)
        footer = make_pinned_footer(self, bg="#FFFFFF", border_color="#E2E8F0", padx=14, pady=10)
        self._footer = footer

        self.btn_reset_char = tk.Button(
            footer,
            text="🔄 이 캐릭터 성격 초기화",
            command=self._reset_all_clicked,
            bg="#F1F5F9",
            fg="#475569",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.btn_reset_char.pack(side="left")

        self.btn_save = tk.Button(
            footer,
            text="💾 저장 및 즉시 반영",
            command=self._save_and_close,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        )
        self.btn_save.pack(side="right")

        self.btn_cancel = tk.Button(
            footer,
            text="취소",
            command=self.destroy,
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            activeforeground="#0F172A",
            font=("Malgun Gothic", 9),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_cancel.pack(side="right", padx=(0, 8))

        # 3. Scrollable Main Body with responsive 2-column grid (side-by-side wide / stacked narrow)
        self.scroll_frame = ScrollableFrame(
            self,
            bg="#F6F8FB",
            padx=12,
            pady=10,
            bottom_pad=16,
            autohide_scrollbar=True,
        )
        self.scroll_frame.pack(side="top", fill="both", expand=True)
        body = self.scroll_frame.inner

        if self._traits_only:
            self._columns_host = body
            self._left_col = None  # type: ignore[assignment]
            self._right_col = body
            self._layout_mode = "traits_only"
            self._build_trait_weights_column(body)
        else:
            self._columns_host = tk.Frame(body, bg="#F6F8FB")
            self._columns_host.pack(fill="both", expand=True)

            self._left_col = tk.Frame(self._columns_host, bg="#F6F8FB")
            self._right_col = tk.Frame(self._columns_host, bg="#F6F8FB")

            self._build_persona_language_column(self._left_col)
            self._build_trait_weights_column(self._right_col)

            # Default to 2-column side-by-side; <Configure> smoothly stacks to 1-column if resized narrow
            self._apply_responsive_layout(1040)
            self.scroll_frame.canvas.bind("<Configure>", self._on_viewport_configure, add="+")

    def _apply_responsive_layout(self, viewport_w: int) -> None:
        want_mode = "two_col" if int(viewport_w or 0) >= _TWO_COL_BREAKPOINT_PX else "one_col"
        if want_mode == self._layout_mode:
            return
        self._layout_mode = want_mode
        if want_mode == "two_col":
            self._columns_host.columnconfigure(0, weight=1, uniform="persona_cols")
            self._columns_host.columnconfigure(1, weight=1, uniform="persona_cols")
            self._left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=0)
            self._right_col.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=0)
        else:
            self._columns_host.columnconfigure(0, weight=1, uniform="")
            self._columns_host.columnconfigure(1, weight=0, uniform="", minsize=0)
            self._left_col.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 8))
            self._right_col.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        try:
            self.scroll_frame.refresh_scrollregion(defer=True)
        except Exception:
            pass

    def _on_viewport_configure(self, event: Any) -> None:
        w = int(getattr(event, "width", 0) or 0)
        if w > 60:
            self._apply_responsive_layout(w)

    # ------------------------------------------------------------------ Left Column: Persona · Prompt · Language
    def _build_persona_language_column(self, parent: tk.Frame) -> None:
        # Section Header
        tk.Label(
            parent,
            text="📌 프롬프트 · 언어 · 페르소나 방식 (공통 설정)",
            bg="#F6F8FB",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        # L1. Prompt Interpretation Variant + Quick Tools
        c_interp = self._make_card(parent)
        hdr_row = tk.Frame(c_interp, bg="#FFFFFF")
        hdr_row.pack(fill="x", pady=(0, 6))
        tk.Label(
            hdr_row,
            text="🎭 프롬프트 해석 버전",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(side="left")
        self.lbl_char_chip = tk.Label(
            hdr_row,
            text=f"선택 학생: {self.char_name}",
            bg="#FFF1F4",
            fg="#D94B6A",
            font=("Malgun Gothic", 8, "bold"),
            padx=7,
            pady=2,
        )
        self.lbl_char_chip.pack(side="right")

        self.cmb_persona_variant = ttk.Combobox(
            c_interp,
            textvariable=self.persona_variant_var,
            values=list(PERSONA_VARIANT_LABELS.values()),
            state="readonly",
        )
        self.cmb_persona_variant.pack(fill="x", pady=(0, 6))
        self.cmb_persona_variant.bind("<<ComboboxSelected>>", lambda _e: self._refresh_preview())

        self.chk_proactive_prompt = tk.Checkbutton(
            c_interp,
            text="💬 선톡 유도 지시문(선생님 침묵 시 먼저 말걸기) 프롬프트에 자동 포함",
            variable=self.proactive_prompt_var,
            bg="#FFFFFF",
            fg="#334155",
            activebackground="#FFFFFF",
            font=("Malgun Gothic", 8),
            justify="left",
            anchor="w",
            cursor="hand2",
        )
        self.chk_proactive_prompt.pack(anchor="w", fill="x", pady=(0, 6))
        bind_responsive_wrap(self.chk_proactive_prompt, pad=36, min_wrap=220, container=c_interp)

        r_btns = tk.Frame(c_interp, bg="#FFFFFF")
        r_btns.pack(fill="x")
        for col in range(3):
            r_btns.columnconfigure(col, weight=1)
        btn_state = "normal" if self.app is not None else "disabled"

        self.btn_copy_jp_prompt = tk.Button(
            r_btns,
            text="① 통화 프롬프트 복사",
            command=lambda: self._run_prompt_action("copy_jp_prompt"),
            bg="#374254",
            fg="#FFFFFF",
            activebackground="#1E293B",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=6,
            pady=5,
            cursor="hand2",
            state=btn_state,
        )
        self.btn_copy_jp_prompt.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_copy_rp_prompt = tk.Button(
            r_btns,
            text="② 공식 심층 RP 복사",
            command=lambda: self._run_prompt_action("copy_rp_chat_prompt"),
            bg="#EFF6FF",
            fg="#1D4ED8",
            activebackground="#DBEAFE",
            activeforeground="#1E40AF",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=6,
            pady=5,
            cursor="hand2",
            state=btn_state,
        )
        self.btn_copy_rp_prompt.grid(row=0, column=1, sticky="ew", padx=(0, 4))

        self.btn_open_inspector = tk.Button(
            r_btns,
            text="③ 5종 상세보기",
            command=lambda: self._run_prompt_action("open_persona_inspector", release_grab=True),
            bg="#FFF1F4",
            fg="#D94B6A",
            activebackground="#FECDD3",
            activeforeground="#BE185D",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=6,
            pady=5,
            cursor="hand2",
            state=btn_state,
        )
        self.btn_open_inspector.grid(row=0, column=2, sticky="ew")

        # L2. Student Reply Language + Beginner Japanese Care Mode
        c_lang = self._make_card(parent)
        tk.Label(
            c_lang,
            text="🌐 학생 답변 언어 & 🌸 서툰 일본어 눈높이 배려 모드",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        lang_row = tk.Frame(c_lang, bg="#FFFFFF")
        lang_row.pack(fill="x")
        self.rb_lang_ja = tk.Radiobutton(
            lang_row,
            text="🇯🇵 일본어 답변 (원음 · 기본)",
            variable=self.reply_language_var,
            value="ja",
            command=self._on_reply_language_changed,
            bg="#FFFFFF",
            activebackground="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            cursor="hand2",
        )
        self.rb_lang_ja.pack(anchor="w", fill="x")
        self.rb_lang_ko = tk.Radiobutton(
            lang_row,
            text="🇰🇷 한국어 답변 (한국어 대화 · 더빙 보이스)",
            variable=self.reply_language_var,
            value="ko",
            command=self._on_reply_language_changed,
            bg="#FFFFFF",
            activebackground="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            cursor="hand2",
        )
        self.rb_lang_ko.pack(anchor="w", fill="x", pady=(2, 0))

        tk.Frame(c_lang, bg="#E2E8F0", height=1).pack(fill="x", pady=7)

        self.chk_jp_coach = tk.Checkbutton(
            c_lang,
            text="🌸 서툰 일본어 눈높이 배려 모드 (과도한 선생·교정 말투 없이 쉬운 일상 일본어로 대화)",
            variable=self.jp_beginner_coach_var,
            command=self._on_jp_coach_changed,
            bg="#FFFFFF",
            activebackground="#FFFFFF",
            fg="#BE185D",
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            cursor="hand2",
        )
        self.chk_jp_coach.pack(anchor="w", fill="x")
        bind_responsive_wrap(self.chk_jp_coach, pad=36, min_wrap=220, container=c_lang)

        lbl_coach_desc = tk.Label(
            c_lang,
            text=(
                "• 캐릭터 고유 말투·해석 버전은 100% 유지하면서 쉬운 어휘와 편한 문장으로 맞춰 줍니다. "
                "(켜면 일본어 답변으로 자동 전환, 한국어 선택 시 자동 해제)"
            ),
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            justify="left",
            anchor="w",
        )
        lbl_coach_desc.pack(anchor="w", fill="x", padx=(20, 0), pady=(2, 0))
        bind_responsive_wrap(lbl_coach_desc, pad=44, min_wrap=210, container=c_lang)

        # L3. Character Persona Source Mode (196-Char DB vs Custom Prompt)
        c_per = self._make_card(parent, pady=(0, 0))
        tk.Label(
            c_per,
            text="✍️ 캐릭터 페르소나 사용 방식 (196인 DB vs 직접 작성 커스텀)",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        self.rb_persona_db = tk.Radiobutton(
            c_per,
            text="🎓 블루 아카이브 196인 캐릭터 DB + 감정 디렉팅 사용 (권장)",
            variable=self.use_custom_persona_var,
            value=False,
            command=self._refresh_preview,
            bg="#FFFFFF",
            activebackground="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            cursor="hand2",
        )
        self.rb_persona_db.pack(anchor="w", fill="x")
        bind_responsive_wrap(self.rb_persona_db, pad=36, min_wrap=220, container=c_per)

        self.rb_persona_custom = tk.Radiobutton(
            c_per,
            text="✍️ 아래에 직접 입력한 커스텀 캐릭터 페르소나 지시문 사용 (자유 캐릭터/한국어 대화용)",
            variable=self.use_custom_persona_var,
            value=True,
            command=self._refresh_preview,
            bg="#FFFFFF",
            activebackground="#FFFFFF",
            fg="#7C2D12",
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            cursor="hand2",
        )
        self.rb_persona_custom.pack(anchor="w", fill="x", pady=(2, 6))
        bind_responsive_wrap(self.rb_persona_custom, pad=36, min_wrap=220, container=c_per)

        self.txt_custom_persona = scrolledtext.ScrolledText(
            c_per,
            height=6,
            font=("Malgun Gothic", 9),
            wrap="word",
            bg="#F8FAFC",
            fg="#0F172A",
            insertbackground="#0F172A",
            relief="solid",
            bd=1,
        )
        self.txt_custom_persona.pack(fill="x", expand=False)
        if self._initial_custom_persona_prompt:
            self.txt_custom_persona.insert("1.0", self._initial_custom_persona_prompt)

    # ------------------------------------------------------------------ Right Column: Layer-3 Trait Weights
    def _build_trait_weights_column(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text=f"🎚️ {self.char_name} 전용 성격 가중치 (Layer 3 · DNA 100% 보존)",
            bg="#F6F8FB",
            fg="#BE185D",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        # R1. Live Status Preview Card
        preview_card = self._make_card(parent)
        self.lbl_preview_badge = tk.Label(
            preview_card,
            text="",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            justify="left",
        )
        self.lbl_preview_badge.pack(fill="x")
        bind_responsive_wrap(self.lbl_preview_badge, pad=24, min_wrap=220, container=preview_card)
        self.lbl_preview_guard = tk.Label(
            preview_card,
            text="",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        self.lbl_preview_guard.pack(fill="x", pady=(2, 0))
        bind_responsive_wrap(self.lbl_preview_guard, pad=24, min_wrap=220, container=preview_card)

        # R2. 1-Click Presets Card
        preset_card = self._make_card(parent)
        tk.Label(
            preset_card,
            text="⚡ 원클릭 프리셋",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 5))

        preset_row = tk.Frame(preset_card, bg="#FFFFFF")
        preset_row.pack(fill="x")
        self._preset_buttons: dict[str, tk.Button] = {}
        for idx, (pid, plabel, pweights) in enumerate(TRAIT_PRESETS):
            btn_bg = "#F1F5F9" if pid == "reset" else "#FFF1F4"
            btn_fg = "#475569" if pid == "reset" else "#BE185D"
            b = tk.Button(
                preset_row,
                text=plabel,
                command=lambda w=dict(pweights), is_rst=(pid == "reset"): self._apply_preset(w, clear_note=is_rst),
                bg=btn_bg,
                fg=btn_fg,
                activebackground="#FECDD3" if pid != "reset" else "#E2E8F0",
                activeforeground="#9D174D" if pid != "reset" else "#0F172A",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                padx=6,
                pady=4,
                cursor="hand2",
            )
            b.grid(row=idx // 3, column=idx % 3, sticky="ew", padx=(0, 5), pady=(0, 4))
            self._preset_buttons[pid] = b
        for col in range(3):
            preset_row.columnconfigure(col, weight=1)

        # R3. 8 Trait Sliders Card (compact spacing so all 8 traits are easy to view alongside left column)
        sliders_card = self._make_card(parent, pad=(12, 8))
        tk.Label(
            sliders_card,
            text="🎚️ 성향별 강도 조절 (0 꺼짐 · 1 살짝 · 2 보통 · 3 진하게)",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        self._scales: dict[str, tk.Scale] = {}
        for idx, spec in enumerate(TRAIT_SPECS):
            if idx > 0:
                tk.Frame(sliders_card, bg="#F1F5F9", height=1).pack(fill="x", pady=3)
            row = tk.Frame(sliders_card, bg="#FFFFFF")
            row.pack(fill="x")

            top_row = tk.Frame(row, bg="#FFFFFF")
            top_row.pack(fill="x")
            tk.Label(
                top_row,
                text=f"{spec.emoji} {spec.label_kr}",
                bg="#FFFFFF",
                fg="#0F172A",
                font=("Malgun Gothic", 8, "bold"),
                anchor="w",
            ).pack(side="left")

            lvl_lbl = tk.Label(
                top_row,
                text="꺼짐 (0)",
                bg="#F1F5F9",
                fg="#64748B",
                font=("Malgun Gothic", 7, "bold"),
                padx=6,
                pady=1,
            )
            lvl_lbl.pack(side="right")
            self._level_labels[spec.key] = lvl_lbl

            ctrl_row = tk.Frame(row, bg="#FFFFFF")
            ctrl_row.pack(fill="x", pady=(1, 0))
            desc_lbl = tk.Label(
                ctrl_row,
                text=spec.short_desc_kr,
                bg="#FFFFFF",
                fg="#64748B",
                font=("Malgun Gothic", 7),
                anchor="w",
                justify="left",
            )
            desc_lbl.pack(side="left", fill="x", expand=True, padx=(0, 8))

            sc = tk.Scale(
                ctrl_row,
                from_=0,
                to=3,
                resolution=1,
                orient="horizontal",
                showvalue=False,
                length=132,
                sliderlength=16,
                bg="#FFFFFF",
                troughcolor="#FFE4EC",
                activebackground="#FB7390",
                highlightthickness=0,
                bd=0,
                variable=self.trait_vars[spec.key],
                command=lambda _val, k=spec.key: self._on_slider_changed(k),
            )
            sc.pack(side="right")
            self._scales[spec.key] = sc

        # R4. Optional 1-Line Nuance Note Card
        note_card = self._make_card(parent, pady=(0, 0), pad=(12, 8))
        note_hdr = tk.Frame(note_card, bg="#FFFFFF")
        note_hdr.pack(fill="x", pady=(0, 4))
        tk.Label(
            note_hdr,
            text="📝 한 줄 추가 메모 (선택)",
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(side="left")
        self.lbl_note_count = tk.Label(
            note_hdr,
            text=f"0 / {MAX_CUSTOM_NOTE_LEN}",
            bg="#FFFFFF",
            fg="#94A3B8",
            font=("Malgun Gothic", 8),
        )
        self.lbl_note_count.pack(side="right")

        self.ent_custom_note = tk.Entry(
            note_card,
            textvariable=self.custom_note_var,
            bg="#F8FAFC",
            fg="#0F172A",
            insertbackground="#0F172A",
            relief="solid",
            bd=1,
            highlightthickness=0,
            font=("Malgun Gothic", 9),
        )
        self.ent_custom_note.pack(fill="x", ipady=3)
        self.custom_note_var.trace_add("write", lambda *_a: self._refresh_preview())

        lbl_note_hint = tk.Label(
            note_card,
            text="예: '선생님이 다른 학생 얘기하면 조용히 삐져서 더 가까이 다가옴' (최대 160자, 말투 DNA 안에서 반영)",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        lbl_note_hint.pack(fill="x", pady=(4, 0))
        bind_responsive_wrap(lbl_note_hint, pad=24, min_wrap=220, container=note_card)

    # ------------------------------------------------------------------ Interactive Sync & Actions
    def _on_reply_language_changed(self) -> None:
        if self.reply_language_var.get() == "ko" and bool(self.jp_beginner_coach_var.get()):
            self.jp_beginner_coach_var.set(False)
        self._refresh_preview()

    def _on_jp_coach_changed(self) -> None:
        if bool(self.jp_beginner_coach_var.get()) and self.reply_language_var.get() != "ja":
            self.reply_language_var.set("ja")
        self._refresh_preview()

    def _run_prompt_action(self, method_name: str, *, release_grab: bool = False) -> None:
        if self.app is None or not hasattr(self.app, method_name):
            return
        if release_grab:
            try:
                self.grab_release()
            except Exception:
                pass
            getattr(self.app, method_name)()
            return

        # Temporarily mirror dialog selections onto `app` so copied prompts reflect current
        # unsaved choices without mutating `app` if the user later clicks Cancel.
        ps = self._collect_persona_settings()
        prof = self._collect_profile()
        saved_state: list[tuple[Any, str, Any]] = []
        app_cfg = getattr(self.app, "cfg", None)
        saved_cfg_keys: dict[str, tuple[bool, Any]] = {}
        try:
            for attr, val in (
                ("persona_variant_var", PERSONA_VARIANT_LABELS.get(ps["persona_prompt_variant"], PERSONA_VARIANT_LABELS["official"])),
                ("proactive_prompt_var", bool(ps["proactive_prompt_append"])),
                ("reply_language_var", ps["reply_language"]),
                ("jp_beginner_coach_var", bool(ps["jp_beginner_lover_mode"])),
            ):
                var = getattr(self.app, attr, None)
                if var is not None and hasattr(var, "get") and hasattr(var, "set"):
                    saved_state.append((var, attr, var.get()))
                    var.set(val)
            if isinstance(app_cfg, dict):
                for k in (
                    "persona_prompt_variant",
                    "proactive_prompt_append",
                    "reply_language",
                    "jp_beginner_lover_mode",
                    "use_custom_persona",
                    "custom_persona_prompt",
                ):
                    saved_cfg_keys[k] = (k in app_cfg, app_cfg.get(k))
                    app_cfg[k] = ps[k]
                saved_cfg_keys["persona_trait_weights"] = (
                    "persona_trait_weights" in app_cfg,
                    app_cfg.get("persona_trait_weights"),
                )
                tmp_tw = dict(app_cfg.get("persona_trait_weights") or {}) if isinstance(app_cfg.get("persona_trait_weights"), dict) else {}
                if self.char_id:
                    tmp_tw[self.char_id] = prof
                app_cfg["persona_trait_weights"] = tmp_tw
            getattr(self.app, method_name)()
        finally:
            for var, _attr, old_val in saved_state:
                try:
                    var.set(old_val)
                except Exception:
                    pass
            if isinstance(app_cfg, dict):
                for k, (existed, old_val) in saved_cfg_keys.items():
                    if existed:
                        app_cfg[k] = old_val
                    else:
                        app_cfg.pop(k, None)

    def _collect_profile(self) -> dict[str, Any]:
        return normalize_trait_profile(
            {
                "weights": {k: int(v.get()) for k, v in self.trait_vars.items()},
                "custom_note": sanitize_trait_custom_note(self.custom_note_var.get()),
            }
        )

    def _collect_persona_settings(self) -> dict[str, Any]:
        rlang = "ko" if str(self.reply_language_var.get() or "ja").strip().lower() == "ko" else "ja"
        pvar = PERSONA_LABEL_TO_CODE.get(str(self.persona_variant_var.get() or "").strip(), "official")
        jp_coach = False if rlang == "ko" else bool(self.jp_beginner_coach_var.get())
        custom_txt = ""
        if hasattr(self, "txt_custom_persona"):
            try:
                custom_txt = self.txt_custom_persona.get("1.0", "end").strip()
            except Exception:
                custom_txt = self._initial_custom_persona_prompt
        return {
            "persona_prompt_variant": pvar,
            "proactive_prompt_append": bool(self.proactive_prompt_var.get()),
            "reply_language": rlang,
            "jp_beginner_lover_mode": jp_coach,
            "use_custom_persona": bool(self.use_custom_persona_var.get()),
            "custom_persona_prompt": custom_txt,
        }

    def _on_slider_changed(self, _key: str) -> None:
        self._refresh_preview()

    def _apply_preset(self, weights: dict[str, int], *, clear_note: bool = False) -> None:
        for spec in TRAIT_SPECS:
            self.trait_vars[spec.key].set(int(weights.get(spec.key, 0)))
        if clear_note:
            self.custom_note_var.set("")
        self._refresh_preview()

    def _reset_all_clicked(self) -> None:
        self._apply_preset({}, clear_note=True)

    def _refresh_preview(self) -> None:
        raw_note = str(self.custom_note_var.get() or "")
        if len(raw_note) > MAX_CUSTOM_NOTE_LEN:
            trimmed = raw_note[:MAX_CUSTOM_NOTE_LEN]
            if trimmed != raw_note:
                self.custom_note_var.set(trimmed)
                raw_note = trimmed
        try:
            self.lbl_note_count.configure(text=f"{len(raw_note)} / {MAX_CUSTOM_NOTE_LEN}")
        except Exception:
            pass

        level_styles = {
            0: ("#F1F5F9", "#64748B"),
            1: ("#EFF6FF", "#1D4ED8"),
            2: ("#FFF1F4", "#BE185D"),
            3: ("#FFE4E6", "#9F1239"),
        }
        for spec in TRAIT_SPECS:
            lvl = max(0, min(3, int(self.trait_vars[spec.key].get())))
            bg, fg = level_styles[lvl]
            lbl = self._level_labels.get(spec.key)
            if lbl is not None:
                lbl.configure(text=f"{LEVEL_LABELS_KR[lvl]} ({lvl})", bg=bg, fg=fg)

        prof = self._collect_profile()
        badge = format_trait_badge_text(prof, max_chips=8)
        use_custom = False if self._traits_only else bool(self.use_custom_persona_var.get())
        rlang = "ko" if str(self.reply_language_var.get() or "ja").strip().lower() == "ko" else "ja"
        lang_tag = (
            ""
            if self._traits_only
            else ("🇰🇷 한국어" if rlang == "ko" else ("🇯🇵 일본어·🌸눈높이" if bool(self.jp_beginner_coach_var.get()) else "🇯🇵 일본어"))
        )
        lang_prefix = f" ({lang_tag})" if lang_tag else ""

        if use_custom:
            self.lbl_preview_badge.configure(
                text=f"적용 모드: ✍️ 커스텀 페르소나{lang_prefix}",
                fg="#7C2D12",
            )
            self.lbl_preview_guard.configure(
                text="✍️ 직접 작성한 커스텀 페르소나 지시문이 우선 적용됩니다. (성격 가중치는 196인 캐릭터 DB 모드에서 활성화됩니다)",
                fg="#9A3412",
            )
        elif not badge:
            self.lbl_preview_badge.configure(
                text=(
                    "현재 상태: 꺼짐 (원본 프롬프트 100% 그대로 사용)"
                    if self._traits_only
                    else f"현재 상태: 성격 가중치 꺼짐 ({lang_tag} · 원본 프롬프트 그대로)"
                ),
                fg="#475569",
            )
            self.lbl_preview_guard.configure(
                text="원하는 슬라이더를 올리거나 프리셋을 누르면 이 캐릭터 전용 보정이 즉시 적용됩니다.",
                fg="#64748B",
            )
        else:
            self.lbl_preview_badge.configure(text=f"적용 미리보기{lang_prefix}: {badge}", fg="#BE185D")
            if needs_layer2_anti_yandere_yield(prof):
                self.lbl_preview_guard.configure(
                    text="⚡ 얀데레/고습도/멘헤라 활성: 원작 방어막(Layer 2)이 자동 양보하며 캐릭터 고유 말투 DNA는 100% 유지됩니다.",
                    fg="#9F1239",
                )
            else:
                self.lbl_preview_guard.configure(
                    text="✅ 문맥 반응형 갭모에 적용: 평상시 말투는 자연스럽게 유지되고 감정 순간에만 TTS·대사에 반영됩니다.",
                    fg="#0F766E",
                )

    def _save_and_close(self) -> None:
        prof = self._collect_profile()
        self._saved_profile = prof
        ps = None if self._traits_only else self._collect_persona_settings()
        self._saved_persona_settings = ps
        try:
            if (not self._traits_only) and callable(self._on_save_all) and ps is not None:
                self._on_save_all(self.char_id, prof, ps)
            else:
                self._on_save(self.char_id, prof)
        finally:
            try:
                self.destroy()
            except Exception:
                pass

    def destroy(self) -> None:
        detach_tk_var_traces(self)
        try:
            super().destroy()
        except Exception:
            pass
        detach_tk_var_traces(self, collect_on_main_thread=True)

    @property
    def saved_profile(self) -> dict[str, Any] | None:
        return self._saved_profile

    @property
    def saved_persona_settings(self) -> dict[str, Any] | None:
        return self._saved_persona_settings


def open_persona_trait_weights_dialog(
    parent: tk.Misc,
    *,
    char_id: str,
    char_name: str,
    initial_profile: Mapping[str, Any] | None = None,
    on_save: Callable[[str, dict[str, Any]], None],
    initial_persona_settings: Mapping[str, Any] | None = None,
    on_save_all: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    app: Any = None,
    traits_only: bool = False,
) -> PersonaTraitWeightsDialog:
    return PersonaTraitWeightsDialog(
        parent,
        char_id=char_id,
        char_name=char_name,
        initial_profile=initial_profile or empty_trait_profile(),
        on_save=on_save,
        initial_persona_settings=initial_persona_settings,
        on_save_all=on_save_all,
        app=app,
        traits_only=traits_only,
    )
