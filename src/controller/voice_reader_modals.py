"""
Voice Reader Studio Dialog Modals & Tooltips (Local Pro Extension)
------------------------------------------------------------------
Extracted from `voice_reader_studio.py` (Phase 3 modularization). Contains
`_StudioTooltip`, `_ColabRecoveryModal`, `_Drama3PasteBundleModal`,
`_ScriptVerificationReportModal`, and `_detect_drama3_availability`.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from src.utils.app_paths import is_public_release_mode
from src.controller.voice_reader_engine import (
    ScrollableFrame,
    _redact_text,
    _spoken_length,
    bind_responsive_wrap,
    fit_window_to_screen,
    make_pinned_footer,
)

class _StudioTooltip:
    """Lightweight leak-free hover tooltip for studio status badges."""

    def __init__(self, widget: tk.Widget, text: str = "") -> None:
        self._widget = widget
        self._text = str(text or "")
        self._tip_win: tk.Toplevel | None = None
        self._after_id: str | None = None
        try:
            widget.bind("<Enter>", self._on_enter, add="+")
            widget.bind("<Leave>", self._on_leave, add="+")
            widget.bind("<Destroy>", self._on_destroy, add="+")
        except Exception:
            pass

    def set_text(self, text: str) -> None:
        self._text = str(text or "")
        if self._tip_win is not None:
            try:
                if self._tip_win.winfo_exists():
                    for child in self._tip_win.winfo_children():
                        if isinstance(child, tk.Label):
                            child.configure(text=self._text)
                            break
            except Exception:
                self.hide()

    def _on_enter(self, _event: Any = None) -> None:
        self._cancel_timer()
        if not self._text:
            return
        try:
            self._after_id = self._widget.after(320, self._show)
        except Exception:
            self._after_id = None

    def _on_leave(self, _event: Any = None) -> None:
        self._cancel_timer()
        self.hide()

    def _on_destroy(self, _event: Any = None) -> None:
        self._cancel_timer()
        self.hide()

    def _cancel_timer(self) -> None:
        if self._after_id is not None:
            try:
                self._widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if not self._text:
            return
        try:
            if not self._widget.winfo_exists():
                return
            self.hide()
            x = self._widget.winfo_rootx() + 8
            y = self._widget.winfo_rooty() + self._widget.winfo_height() + 4
            tip = tk.Toplevel(self._widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x}+{y}")
            lbl = tk.Label(
                tip,
                text=self._text,
                justify="left",
                bg="#0F172A",
                fg="#F8FAFC",
                font=("Malgun Gothic", 8),
                padx=8,
                pady=6,
                relief="solid",
                bd=1,
            )
            lbl.pack()
            self._tip_win = tip
        except Exception:
            self._tip_win = None

    def hide(self) -> None:
        if self._tip_win is not None:
            try:
                if self._tip_win.winfo_exists():
                    self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None


class _ColabRecoveryModal(tk.Toplevel):
    """
    Beginner-friendly Korean modal shown when Colab S2-Pro is offline before synthesis
    or disconnects mid-generation, preventing silent engine mixing.
    """

    def __init__(
        self,
        parent: tk.Misc,
        *,
        stage: str,
        reason: str,
        failed_chunk: int = 0,
        total_chunks: int = 0,
        completed_chunks: int = 0,
    ) -> None:
        super().__init__(parent)
        self.choice: str = "abort"

        is_midrun = stage == "midrun"
        saved_chunks = max(0, int(completed_chunks or 0))
        has_checkpoint = saved_chunks > 0 and total_chunks > 0
        next_chunk = min(total_chunks, saved_chunks + 1) if has_checkpoint else max(1, failed_chunk)

        self.title("Colab S2-Pro 연결 끊김 안내" if is_midrun else "Colab S2-Pro 연결 확인 필요")
        self.configure(bg="#FFFFFF")
        self.resizable(False, False)
        try:
            self.transient(parent)
        except Exception:
            pass

        # Header banner
        hdr_bg = "#DC2626" if is_midrun else "#D97706"
        hdr = tk.Frame(self, bg=hdr_bg, padx=16, pady=10)
        hdr.pack(side="top", fill="x")
        tk.Label(
            hdr,
            text=(
                "⚠️ 생성 중 Colab 서버 연결이 끊어졌습니다"
                if is_midrun
                else "⚠️ Colab 서버에 연결할 수 없습니다"
            ),
            bg=hdr_bg,
            fg="#FFFFFF",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="top", fill="x")

        body = tk.Frame(self, bg="#FFFFFF", padx=16, pady=12)
        body.pack(side="top", fill="both", expand=True)

        if is_midrun and total_chunks > 0:
            if has_checkpoint:
                summary_txt = (
                    f"{failed_chunk}/{total_chunks}번째 문장을 생성하던 중 Colab S2-Pro 연결이 끊어졌습니다.\n"
                    f"이미 완료된 {saved_chunks}/{total_chunks} 구간은 안전하게 임시 저장되었으며, "
                    "음성 엔진이 중간에 섞이지 않도록 생성을 잠시 멈췄습니다."
                )
            else:
                summary_txt = (
                    f"{failed_chunk}/{total_chunks}번째 문장을 생성하던 중 Colab S2-Pro 연결이 끊어졌습니다.\n"
                    "음성 엔진이 중간에 섞이지 않도록 생성을 안전하게 중단했습니다."
                )
        else:
            if has_checkpoint:
                summary_txt = (
                    f"현재 Colab S2-Pro 서버가 응답하지 않습니다 ({saved_chunks}/{total_chunks} 구간 임시 저장됨).\n"
                    "코랩을 다시 연결하면 저장된 구간 다음부터 바로 이어서 생성할 수 있습니다."
                )
            else:
                summary_txt = (
                    "현재 Colab S2-Pro 서버가 응답하지 않아 녹음을 시작하지 않았습니다.\n"
                    "아래에서 원하는 진행 방식을 선택해 주세요."
                )
        tk.Label(
            body,
            text=summary_txt,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9),
            justify="left",
            anchor="w",
            wraplength=420,
        ).pack(side="top", fill="x", pady=(0, 8))

        if has_checkpoint:
            ckpt_box = tk.Frame(body, bg="#ECFEFF", highlightbackground="#99F6E4", highlightthickness=1, padx=10, pady=7)
            ckpt_box.pack(side="top", fill="x", pady=(0, 8))
            tk.Label(
                ckpt_box,
                text=(
                    f"💾 {saved_chunks}/{total_chunks} 구간까지 임시 저장됨 — "
                    f"코랩 재연결 시 {next_chunk}번째 구간부터 이어서 생성합니다."
                ),
                bg="#ECFEFF",
                fg="#0F766E",
                font=("Malgun Gothic", 8, "bold"),
                justify="left",
                anchor="w",
                wraplength=400,
            ).pack(side="top", fill="x")

        reason_box = tk.Frame(body, bg="#FEF2F2", highlightbackground="#FECACA", highlightthickness=1, padx=10, pady=8)
        reason_box.pack(side="top", fill="x", pady=(0, 12))
        tk.Label(
            reason_box,
            text=f"원인: {reason}",
            bg="#FEF2F2",
            fg="#991B1B",
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            wraplength=400,
        ).pack(side="top", fill="x")

        retry_btn_label = (
            f"🚀 코랩 연결 후 이어서 생성 ({next_chunk}/{total_chunks}부터)"
            if has_checkpoint
            else "🚀 코랩 연결 후 다시 시도"
        )
        abort_btn_label = "⏹️ 생성 중단 (임시 저장 유지)" if has_checkpoint else "⏹️ 생성 중단"
        btn_specs = [
            ("reconnect_retry", retry_btn_label, "#0F766E", "#115E59", "#FFFFFF"),
            ("switch_fish", "🐟 Fish S3 Free로 전환해서 생성", "#2563EB", "#1D4ED8", "#FFFFFF"),
            ("abort", abort_btn_label, "#F1F5F9", "#E2E8F0", "#334155"),
        ]
        for code, text, bg, abg, fg in btn_specs:
            tk.Button(
                body,
                text=text,
                command=lambda c=code: self._choose(c),
                bg=bg,
                fg=fg,
                activebackground=abg,
                activeforeground=fg,
                font=("Malgun Gothic", 9, "bold"),
                relief="flat",
                padx=12,
                pady=8,
                cursor="hand2",
            ).pack(side="top", fill="x", pady=(0, 6))

        self.bind("<Escape>", lambda _e=None: self._choose("abort"))
        self.protocol("WM_DELETE_WINDOW", lambda: self._choose("abort"))

        # Center cleanly over parent
        try:
            self.update_idletasks()
            pw = max(1, parent.winfo_width())
            ph = max(1, parent.winfo_height())
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            w = max(460, self.winfo_reqwidth())
            h = max(260, self.winfo_reqheight())
            x = px + max(0, (pw - w) // 2)
            y = py + max(0, (ph - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass
        try:
            self.grab_set()
        except Exception:
            pass

    def _choose(self, code: str) -> None:
        self.choice = code
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass


def _detect_colab_s2pro_availability(app: Any) -> bool:
    """Safely check whether the local-only Colab S2-Pro backend is available."""
    if is_public_release_mode():
        return False
    checker = getattr(app, "is_colab_s2pro_available", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    return True


def _detect_drama3_availability(app: Any) -> bool:
    """Safely check whether the private local-only Drama 3 backend is available."""
    if is_public_release_mode():
        return False
    checker = getattr(app, "is_drama3_available", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    return False


class _Drama3PasteBundleModal(tk.Toplevel):
    """Compact modal for pasting a Colab Drama 3 1-line JSON bundle or URL+Key."""

    def __init__(self, parent: tk.Misc, *, initial_text: str = "") -> None:
        super().__init__(parent)
        self.result_text: str | None = None
        self.title("Colab Drama 3 연결 정보 붙여넣기")
        self.configure(bg="#FFFFFF")
        self.resizable(False, False)
        try:
            self.transient(parent)
        except Exception:
            pass

        hdr = tk.Frame(self, bg="#6D28D9", padx=14, pady=9)
        hdr.pack(side="top", fill="x")
        tk.Label(
            hdr,
            text="📋 Colab Drama 3 연결 정보 붙여넣기",
            bg="#6D28D9",
            fg="#FFFFFF",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="top", fill="x")

        body = tk.Frame(self, bg="#FFFFFF", padx=14, pady=12)
        body.pack(side="top", fill="both", expand=True)
        tk.Label(
            body,
            text=(
                "Colab Drama 3 노트북에서 출력된 1줄 JSON 연결 번들 또는 서버 주소/토큰을 붙여넣어 주세요.\n"
                "(S2-Pro 서버 주소는 자동으로 차단되며, A100 80GB / H100 Drama 3 전용 서버만 연결됩니다.)"
            ),
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 8),
            justify="left",
            anchor="w",
            wraplength=440,
        ).pack(side="top", fill="x", pady=(0, 8))

        box_frame = tk.Frame(body, bg="#CBD5E1", bd=1)
        box_frame.pack(side="top", fill="both", expand=True, pady=(0, 10))
        self.txt_bundle = tk.Text(
            box_frame,
            height=4,
            width=56,
            wrap="word",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Consolas", 9),
            relief="flat",
            padx=6,
            pady=6,
        )
        self.txt_bundle.pack(side="left", fill="both", expand=True)
        if initial_text:
            self.txt_bundle.insert("1.0", initial_text)

        btn_row = tk.Frame(body, bg="#FFFFFF")
        btn_row.pack(side="top", fill="x")
        tk.Button(
            btn_row,
            text="취소",
            command=self._cancel,
            bg="#F1F5F9",
            fg="#334155",
            activebackground="#E2E8F0",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            btn_row,
            text="✅ Drama 3 연결 확인 및 저장",
            command=self._submit,
            bg="#6D28D9",
            fg="#FFFFFF",
            activebackground="#5B21B6",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        self.bind("<Escape>", lambda _e=None: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        try:
            self.update_idletasks()
            pw = max(1, parent.winfo_width())
            ph = max(1, parent.winfo_height())
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            w = max(470, self.winfo_reqwidth())
            h = max(220, self.winfo_reqheight())
            self.geometry(f"{w}x{h}+{px + max(0, (pw - w) // 2)}+{py + max(0, (ph - h) // 2)}")
        except Exception:
            pass
        try:
            self.grab_set()
        except Exception:
            pass

    def _submit(self) -> None:
        raw = self.txt_bundle.get("1.0", "end-1c").strip()
        self.result_text = raw if raw else None
        self._close()

    def _cancel(self) -> None:
        self.result_text = None
        self._close()

    def _close(self) -> None:
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass


class _ScriptVerificationReportModal(tk.Toplevel):
    """Scrollable detail report dialog showing detected issues, AI fixes, and remaining checks."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        result: Any,
        before_text: str = "",
        after_text: str = "",
        on_undo: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_undo = on_undo
        self.title("🔍 대본 검증·교정 상세 리포트")
        self.configure(bg="#FFFFFF")
        self.resizable(True, True)
        try:
            self.transient(parent)
        except Exception:
            pass

        hdr = tk.Frame(self, bg="#0F766E", padx=14, pady=9)
        hdr.pack(side="top", fill="x")
        tk.Label(
            hdr,
            text="🔍 AI 대본 검증·오류 교정 상세 리포트",
            bg="#0F766E",
            fg="#FFFFFF",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        ).pack(side="top", fill="x")

        body = tk.Frame(self, bg="#FFFFFF", padx=14, pady=10)
        body.pack(side="top", fill="both", expand=True)

        summary_str = str(getattr(result, "summary", "") or "대본 검증을 완료했습니다.").strip()
        used_orig = bool(getattr(result, "used_original_reference", False))
        sections_n = int(getattr(result, "sections_checked", 1) or 1)
        local_issues = list(getattr(result, "local_issues", []) or [])
        ai_fixes = list(getattr(result, "ai_fixes", []) or [])
        remaining_issues = list(getattr(result, "remaining_issues", []) or [])
        before_len = _spoken_length(before_text) if before_text else 0
        after_len = _spoken_length(after_text) if after_text else 0

        sum_card = tk.Frame(body, bg="#F0FDFA", highlightbackground="#99F6E4", highlightthickness=1, padx=10, pady=8)
        sum_card.pack(side="top", fill="x", pady=(0, 8))
        tk.Label(
            sum_card,
            text=summary_str,
            bg="#F0FDFA",
            fg="#115E59",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(side="top", fill="x")
        meta_bits = [
            "원문 1:1 대조 포함" if used_orig else "대본 단독 검수",
            f"검수 구간 {sections_n}개",
            f"사전 진단 {len(local_issues)}건",
            f"AI 교정 {len(ai_fixes)}건",
            f"잔여 확인 {len(remaining_issues)}건",
        ]
        if before_len > 0 and after_len > 0:
            meta_bits.append(f"발화 글자수 {before_len:,}자 → {after_len:,}자")
        tk.Label(
            sum_card,
            text=" · ".join(meta_bits),
            bg="#F0FDFA",
            fg="#0F766E",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(side="top", fill="x", pady=(3, 0))

        box_wrap = tk.Frame(body, bg="#CBD5E1", bd=1)
        box_wrap.pack(side="top", fill="both", expand=True, pady=(0, 10))
        txt_rep = tk.Text(
            box_wrap,
            height=15,
            width=66,
            wrap="word",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9),
            relief="flat",
            padx=10,
            pady=8,
        )
        scr = ttk.Scrollbar(box_wrap, orient="vertical", command=txt_rep.yview)
        txt_rep.configure(yscrollcommand=scr.set)
        scr.pack(side="right", fill="y")
        txt_rep.pack(side="left", fill="both", expand=True)

        txt_rep.tag_configure("sec_hdr", foreground="#0F766E", font=("Malgun Gothic", 9, "bold"))
        txt_rep.tag_configure("err_item", foreground="#B91C1C")
        txt_rep.tag_configure("warn_item", foreground="#B45309")
        txt_rep.tag_configure("ok_item", foreground="#15803D", font=("Malgun Gothic", 9, "bold"))
        txt_rep.tag_configure("muted", foreground="#64748B")

        def _append_section(title: str, lines_with_tags: list[tuple[str, str]]) -> None:
            txt_rep.insert(tk.END, f"{title}\n", "sec_hdr")
            for ln_txt, tag_nm in lines_with_tags:
                if tag_nm:
                    txt_rep.insert(tk.END, f"  {ln_txt}\n", tag_nm)
                else:
                    txt_rep.insert(tk.END, f"  {ln_txt}\n")
            txt_rep.insert(tk.END, "\n")

        if ai_fixes:
            _append_section("■ AI 정밀 교정 내역 (바로잡은 항목)", [(f"• {fx}", "") for fx in ai_fixes])
        else:
            _append_section("■ AI 정밀 교정 내역", [("• 별도 대폭 수정 없이 원문·화법·태그 무결성을 확인했습니다.", "muted")])

        if local_issues:
            loc_rows: list[tuple[str, str]] = []
            for iss in local_issues:
                sev = str(getattr(iss, "severity", "warning") or "warning")
                msg = str(getattr(iss, "message", "") or "").strip()
                prefix = "[오류]" if sev == "error" else "[주의]"
                loc_rows.append((f"{prefix} {msg}", "err_item" if sev == "error" else "warn_item"))
            _append_section("■ 자동 사전 진단 감지 항목", loc_rows)
        else:
            _append_section("■ 자동 사전 진단 감지 항목", [("• 기계적 형식·태그·화자 오류가 감지되지 않았습니다.", "ok_item")])

        if remaining_issues:
            rem_rows: list[tuple[str, str]] = []
            for iss in remaining_issues:
                sev = str(getattr(iss, "severity", "warning") or "warning")
                msg = str(getattr(iss, "message", "") or "").strip()
                prefix = "[오류]" if sev == "error" else "[확인]"
                rem_rows.append((f"{prefix} {msg}", "err_item" if sev == "error" else "warn_item"))
            _append_section("■ 교정 후 잔여 확인 사항 (필요 시 직접 수정 또는 재검증)", rem_rows)
        else:
            _append_section("■ 교정 후 최종 상태", [("✅ 잔여 오류 없음 — 바로 음성 생성을 진행하셔도 좋습니다!", "ok_item")])

        txt_rep.configure(state="disabled")

        btn_row = tk.Frame(body, bg="#FFFFFF")
        btn_row.pack(side="top", fill="x")
        if callable(on_undo):
            tk.Button(
                btn_row,
                text="↩️ 교정 전으로 되돌리기",
                command=self._trigger_undo,
                bg="#FEF3C7",
                fg="#92400E",
                activebackground="#FDE68A",
                activeforeground="#78350F",
                font=("Malgun Gothic", 9, "bold"),
                relief="flat",
                padx=12,
                pady=6,
                cursor="hand2",
            ).pack(side="left")

        tk.Button(
            btn_row,
            text="확인",
            command=self._close,
            bg="#0F766E",
            fg="#FFFFFF",
            activebackground="#115E59",
            activeforeground="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            relief="flat",
            padx=18,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        self.bind("<Escape>", lambda _e=None: self._close())
        self.protocol("WM_DELETE_WINDOW", self._close)
        try:
            self.update_idletasks()
            pw = max(1, parent.winfo_width())
            ph = max(1, parent.winfo_height())
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            w = max(560, min(720, self.winfo_reqwidth()))
            h = max(420, min(620, self.winfo_reqheight()))
            self.geometry(f"{w}x{h}+{px + max(0, (pw - w) // 2)}+{py + max(0, (ph - h) // 2)}")
        except Exception:
            pass
        try:
            self.grab_set()
        except Exception:
            pass

    def _trigger_undo(self) -> None:
        cb = self._on_undo
        self._close()
        if callable(cb):
            cb()

    def _close(self) -> None:
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

