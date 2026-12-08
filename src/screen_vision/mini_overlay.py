"""
Always-on-Top Translucent Mini Subtitle & Screen Vision Status Overlay
----------------------------------------------------------------------
- Frameless, translucent, draggable `tk.Toplevel` floating HUD bar.
- Calls `WDA_EXCLUDEFROMCAPTURE` (`SetWindowDisplayAffinity(hwnd, 0x11)`) so the
  overlay NEVER appears inside screenshots captured and sent to Gemini!
- Provides quick controls (pause/resume, "지금 봐!", open Study Board, close),
  live Screen Vision / Privacy Guard status indicator, and mirrored JP/KR subtitles.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import math
import os
import queue
import threading
import tkinter as tk
from typing import Any, Callable

from src.utils.ui_scroll import (
    ScrollableFrame,
    bind_responsive_wrap,
    clamp_window_position,
    get_work_area,
)

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2
_MONITOR_DEFAULTTONEAREST = 2
_MONITOR_DEFAULTTONULL = 0

_MODE_SHORT_LABELS: dict[str, str] = {
    "active_chat": "🎮 적극적 대화",
    "econ_study": "📚 공부",
}

_WIDTH_PRESETS: tuple[tuple[str, int], ...] = (
    ("보통", 560),
    ("넓게", 700),
    ("컴팩트", 440),
)

_USER32_LOCK = threading.Lock()
_PRIVATE_USER32: Any = None


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.wintypes.LONG), ("y", ctypes.wintypes.LONG)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("rcMonitor", ctypes.wintypes.RECT),
        ("rcWork", ctypes.wintypes.RECT),
        ("dwFlags", ctypes.wintypes.DWORD),
    ]


def _get_private_user32() -> Any:
    global _PRIVATE_USER32
    if _PRIVATE_USER32 is not None:
        return _PRIVATE_USER32
    with _USER32_LOCK:
        if _PRIVATE_USER32 is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            u32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            u32.SetWindowDisplayAffinity.restype = ctypes.c_int
            u32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            u32.GetAncestor.restype = ctypes.c_void_p
            try:
                u32.MonitorFromPoint.argtypes = [_POINT, ctypes.wintypes.DWORD]
                u32.MonitorFromPoint.restype = ctypes.wintypes.HMONITOR
                u32.GetMonitorInfoW.argtypes = [ctypes.wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
                u32.GetMonitorInfoW.restype = ctypes.wintypes.BOOL
            except Exception:
                pass
            _PRIVATE_USER32 = u32
    return _PRIVATE_USER32


def _get_work_area_for_point(
    win: tk.Misc,
    x: int | None = None,
    y: int | None = None,
    *,
    strict_hit: bool = False,
) -> tuple[int, int, int, int]:
    """Return usable work area `(left, top, width, height)` for the monitor containing `(x, y)`.

    When `strict_hit=True` and `(x, y)` lies outside all connected monitors (e.g., saved position
    from a disconnected external display), falls back safely to the primary work area via
    `get_work_area(win)` instead of clamping onto a stale edge.
    """
    if os.name == "nt" and x is not None and y is not None:
        try:
            u32 = _get_private_user32()
            flags = _MONITOR_DEFAULTTONULL if strict_hit else _MONITOR_DEFAULTTONEAREST
            hmon = u32.MonitorFromPoint(_POINT(int(x), int(y)), flags)
            if hmon:
                mi = _MONITORINFO()
                mi.cbSize = ctypes.sizeof(_MONITORINFO)
                if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    work_w = int(mi.rcWork.right - mi.rcWork.left)
                    work_h = int(mi.rcWork.bottom - mi.rcWork.top)
                    if work_w >= 320 and work_h >= 240:
                        # Guard against mocked Tk screen dimensions or DPI-space mismatch:
                        # verify primary monitor matches Tk's screen size before trusting Win32 pixels.
                        tk_sw = int(win.winfo_screenwidth() or 0)
                        tk_sh = int(win.winfo_screenheight() or 0)
                        mon_w = int(mi.rcMonitor.right - mi.rcMonitor.left)
                        mon_h = int(mi.rcMonitor.bottom - mi.rcMonitor.top)
                        is_multi = (int(mi.rcMonitor.left) != 0 or int(mi.rcMonitor.top) != 0)
                        if not is_multi:
                            if mon_w == tk_sw and mon_h == tk_sh:
                                return (int(mi.rcWork.left), int(mi.rcWork.top), work_w, work_h)
                        else:
                            dpi_ok = True
                            try:
                                hmon_pri = u32.MonitorFromPoint(_POINT(0, 0), _MONITOR_DEFAULTTONEAREST)
                                if hmon_pri:
                                    mi_pri = _MONITORINFO()
                                    mi_pri.cbSize = ctypes.sizeof(_MONITORINFO)
                                    if u32.GetMonitorInfoW(hmon_pri, ctypes.byref(mi_pri)):
                                        pri_w = int(mi_pri.rcMonitor.right - mi_pri.rcMonitor.left)
                                        pri_h = int(mi_pri.rcMonitor.bottom - mi_pri.rcMonitor.top)
                                        if (
                                            (int(mi_pri.dwFlags) & 1)
                                            and int(mi_pri.rcMonitor.left) == 0
                                            and int(mi_pri.rcMonitor.top) == 0
                                            and (pri_w != tk_sw or pri_h != tk_sh)
                                        ):
                                            dpi_ok = False
                            except Exception:
                                pass
                            if dpi_ok:
                                return (int(mi.rcWork.left), int(mi.rcWork.top), work_w, work_h)
        except Exception:
            pass
    return get_work_area(win)


def _exclude_hwnd_from_capture(hwnd: int) -> bool:
    """Exclude `hwnd` (and its root top-level HWND) from Windows screen capture."""
    if os.name != "nt" or not hwnd:
        return False
    # Prefer shared helper from `src.screen_vision.win_capture` when available
    try:
        from src.screen_vision.win_capture import set_window_exclude_from_capture

        if set_window_exclude_from_capture(int(hwnd), True):
            return True
    except Exception:
        pass

    try:
        u32 = _get_private_user32()
        root_hwnd = u32.GetAncestor(ctypes.c_void_p(int(hwnd)), GA_ROOT) or int(hwnd)
        ok = bool(u32.SetWindowDisplayAffinity(ctypes.c_void_p(int(root_hwnd)), WDA_EXCLUDEFROMCAPTURE))
        if not ok and int(root_hwnd) != int(hwnd):
            ok = bool(u32.SetWindowDisplayAffinity(ctypes.c_void_p(int(hwnd)), WDA_EXCLUDEFROMCAPTURE))
        return ok
    except Exception:
        return False


def _clamp_alpha(alpha: float) -> float:
    if isinstance(alpha, bool):
        return 0.90
    try:
        val = float(alpha)
    except (TypeError, ValueError):
        return 0.90
    if not math.isfinite(val):
        return 0.90
    return max(0.45, min(1.0, val))


def _trim_subtitle_text(text: str, max_chars: int = 260) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= max_chars:
        return s
    return "…" + s[-(max_chars - 1) :].lstrip()


class MiniSubtitleOverlay:
    """
    Frameless always-on-top translucent subtitle & screen-vision control bar.
    Automatically excluded from Windows screen capture (`WDA_EXCLUDEFROMCAPTURE`).
    """

    _DEFAULT_WIDTH = 560
    _MIN_WIDTH = 360
    _MIN_HEIGHT = 92
    _MAX_HEIGHT = 280
    _EDGE_MARGIN = 8
    _MAX_HISTORY = 25

    def __init__(
        self,
        root: tk.Misc,
        *,
        on_toggle_pause: Callable[[], None] | None = None,
        on_instant_look: Callable[[], None] | None = None,
        on_open_board: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
        on_position_changed: Callable[[int, int], None] | None = None,
        alpha: float = 0.90,
        init_x: int | None = None,
        init_y: int | None = None,
    ) -> None:
        self._root = root
        self._on_toggle_pause = on_toggle_pause
        self._on_instant_look = on_instant_look
        self._on_open_board = on_open_board
        self._on_close = on_close
        self._on_position_changed = on_position_changed

        self._alpha: float = _clamp_alpha(alpha)
        self._visible: bool = False
        self._destroyed: bool = False
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_pump_after_id: str | None = None
        self._drag_offset_x: int = 0
        self._drag_offset_y: int = 0
        self._is_paused: bool = False

        self._width_preset_idx: int = 0
        self._width: int = self._DEFAULT_WIDTH
        self._height: int = 112
        self._pos_x: int = 20
        self._pos_y: int = 40

        self._history: list[tuple[str, str, str]] = []  # (speaker, line1, line2)
        self._history_idx: int = -1

        self._win = tk.Toplevel(root)
        self._win.overrideredirect(True)
        self._win.configure(bg="#1E293B")
        try:
            self._win.attributes("-topmost", True)
            self._win.attributes("-alpha", self._alpha)
        except Exception:
            pass

        self._build_ui()
        self._apply_initial_geometry(init_x, init_y)

        # Apply capture exclusion early and start hidden until `show()` is called
        try:
            self._win.update_idletasks()
            _exclude_hwnd_from_capture(self._win.winfo_id())
        except Exception:
            pass
        self._win.bind("<Destroy>", self._on_win_destroy, add="+")
        self._win.withdraw()
        self._schedule_ui_pump()

    def _build_ui(self) -> None:
        outer = tk.Frame(
            self._win,
            bg="#0F172A",
            bd=1,
            relief="solid",
            highlightbackground="#334155",
            highlightthickness=1,
        )
        outer.pack(fill="both", expand=True)
        self._outer = outer

        # --- Draggable Top Status & Control Header ---
        header = tk.Frame(outer, bg="#162036", cursor="fleur")
        header.pack(fill="x")
        self._header = header

        btn_frame = tk.Frame(header, bg="#162036")
        btn_frame.pack(side="right", padx=(6, 6), pady=3)

        self._status_dot = tk.Label(
            header,
            text="●",
            bg="#162036",
            fg="#64748B",
            font=("Segoe UI", 9, "bold"),
            cursor="fleur",
        )
        self._status_dot.pack(side="left", padx=(10, 4), pady=5)

        self._status_lbl = tk.Label(
            header,
            text="화면 공유 대기 중",
            bg="#162036",
            fg="#CBD5E1",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            cursor="fleur",
        )
        self._status_lbl.pack(side="left", fill="x", expand=True, pady=5)

        def _mk_btn(
            text: str,
            cmd: Callable[[], None],
            bg: str = "#24324D",
            fg: str = "#E2E8F0",
            hover_bg: str = "#334155",
        ) -> tk.Button:
            btn = tk.Button(
                btn_frame,
                text=text,
                command=cmd,
                bg=bg,
                fg=fg,
                activebackground=hover_bg,
                activeforeground="#FFFFFF",
                relief="flat",
                bd=0,
                padx=7,
                pady=2,
                font=("Malgun Gothic", 8, "bold"),
                cursor="hand2",
            )
            btn.bind("<Enter>", lambda _e, b=btn, h=hover_bg: b.configure(bg=h), add="+")
            btn.bind("<Leave>", lambda _e, b=btn, orig=bg: b.configure(bg=orig), add="+")
            return btn

        self._btn_pause = _mk_btn("⏸", self._handle_toggle_pause)
        self._btn_pause.pack(side="left", padx=2)

        self._btn_look = _mk_btn("👁 지금 봐!", self._handle_instant_look, bg="#1D4ED8", fg="#FFFFFF", hover_bg="#2563EB")
        self._btn_look.pack(side="left", padx=2)

        self._btn_board = _mk_btn("📊 보드", self._handle_open_board)
        self._btn_board.pack(side="left", padx=2)

        self._btn_size = _mk_btn("↔", self._cycle_width_preset)
        self._btn_size.pack(side="left", padx=2)

        self._btn_close = _mk_btn("✕", self._handle_close, bg="#334155", fg="#FCA5A5", hover_bg="#7F1D1D")
        self._btn_close.pack(side="left", padx=(4, 0))

        # --- Subtitle Display Area ---
        body = tk.Frame(outer, bg="#0B1120", padx=12, pady=7)
        body.pack(fill="both", expand=True)
        self._body = body

        top_row = tk.Frame(body, bg="#0B1120", cursor="fleur")
        top_row.pack(fill="x")
        self._top_row = top_row

        self._speaker_lbl = tk.Label(
            top_row,
            text="미니 자막 바",
            bg="#0B1120",
            fg="#7DD3FC",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            cursor="fleur",
        )
        self._speaker_lbl.pack(side="left", fill="x", expand=True)

        # Compact subtitle history navigator (‹ 1/1 ›)
        nav_frame = tk.Frame(top_row, bg="#0B1120")
        nav_frame.pack(side="right")

        self._btn_hist_prev = tk.Button(
            nav_frame,
            text="‹",
            command=lambda: self._step_history(-1),
            bg="#0B1120",
            fg="#64748B",
            activebackground="#1E293B",
            activeforeground="#E2E8F0",
            relief="flat",
            bd=0,
            padx=4,
            pady=0,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            state="disabled",
        )
        self._btn_hist_prev.pack(side="left")

        self._hist_lbl = tk.Label(
            nav_frame,
            text="",
            bg="#0B1120",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            padx=2,
        )
        self._hist_lbl.pack(side="left")

        self._btn_hist_next = tk.Button(
            nav_frame,
            text="›",
            command=lambda: self._step_history(1),
            bg="#0B1120",
            fg="#64748B",
            activebackground="#1E293B",
            activeforeground="#E2E8F0",
            relief="flat",
            bd=0,
            padx=4,
            pady=0,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            state="disabled",
        )
        self._btn_hist_next.pack(side="left")

        # Overflow-safe scrollable subtitle container (scrollbar hidden unless text exceeds max height)
        self._sub_sf = ScrollableFrame(
            body,
            bg="#0B1120",
            padx=0,
            pady=2,
            bottom_pad=4,
            autohide_scrollbar=True,
            yscrollincrement=18,
            wheel_units=2,
            enable_keyboard=False,
        )
        self._sub_sf.canvas.configure(height=42)
        self._sub_sf.pack(fill="both", expand=True, pady=(3, 0))

        self._line1_lbl = tk.Label(
            self._sub_sf.inner,
            text="실시간 대화가 여기에 표시됩니다. (드래그 이동 · 우클릭 메뉴 · 더블클릭 숨김)",
            bg="#0B1120",
            fg="#F8FAFC",
            font=("Malgun Gothic", 11, "bold"),
            anchor="w",
            justify="left",
            wraplength=self._DEFAULT_WIDTH - 36,
        )
        self._line1_lbl.pack(fill="x")

        self._line2_lbl = tk.Label(
            self._sub_sf.inner,
            text="",
            bg="#0B1120",
            fg="#BAE6FD",
            font=("Malgun Gothic", 10),
            anchor="w",
            justify="left",
            wraplength=self._DEFAULT_WIDTH - 36,
        )
        # Packed dynamically only when bilingual secondary line is active

        bind_responsive_wrap(self._line1_lbl, pad=12, min_wrap=260, container=self._sub_sf.canvas)
        bind_responsive_wrap(self._line2_lbl, pad=12, min_wrap=260, container=self._sub_sf.canvas)

        # Right-click context menu for ergonomic HUD control
        self._ctx_menu = tk.Menu(self._win, tearoff=0)
        self._ctx_menu.add_command(label="↔ 너비 전환 (보통 / 넓게 / 컴팩트)", command=self._cycle_width_preset)
        alpha_sub = tk.Menu(self._ctx_menu, tearoff=0)
        for pct in (100, 90, 75, 60):
            alpha_sub.add_command(label=f"불투명도 {pct}%", command=lambda p=pct: self.set_alpha(p / 100.0))
        self._ctx_menu.add_cascade(label="◐ 투명도 조절", menu=alpha_sub)
        self._ctx_menu.add_command(label="🎯 화면 하단 중앙으로 위치 초기화", command=self._reset_position_to_default)
        self._ctx_menu.add_separator()
        self._ctx_menu.add_command(label="✕ 오버레이 숨기기 (Esc)", command=self._handle_close)

        # Bind drag, double-click hide, and right-click context menu cleanly
        drag_widgets = (
            header,
            self._status_dot,
            self._status_lbl,
            top_row,
            self._speaker_lbl,
            body,
            self._sub_sf.canvas,
            self._sub_sf.inner,
            self._line1_lbl,
            self._line2_lbl,
        )
        for drag_w in drag_widgets:
            drag_w.bind("<ButtonPress-1>", self._on_drag_start, add="+")
            drag_w.bind("<B1-Motion>", self._on_drag_motion, add="+")
            drag_w.bind("<ButtonRelease-1>", self._on_drag_end, add="+")
            drag_w.bind("<Button-3>", self._show_context_menu, add="+")

        for dbl_w in (header, self._status_dot, self._status_lbl):
            dbl_w.bind("<Double-Button-1>", lambda _ev: self._handle_close(), add="+")

        self._win.bind("<Escape>", lambda _ev: self._handle_close(), add="+")

    def _compute_clamped_width(self, requested_w: int, work_w: int) -> int:
        max_w = max(self._MIN_WIDTH, int(work_w) - self._EDGE_MARGIN * 2)
        return max(self._MIN_WIDTH, min(int(requested_w), max_w))

    def _clamp_geometry_to_work_area(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        *,
        work_area: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, int, int, int]:
        wa = work_area if work_area is not None else _get_work_area_for_point(self._win, x + width // 2, y + height // 2)
        wl, wt, ww, wh = wa
        eff_w = self._compute_clamped_width(width, ww)
        max_h = max(self._MIN_HEIGHT, min(self._MAX_HEIGHT, int(wh * 0.40)))
        eff_h = max(self._MIN_HEIGHT, min(int(height), max_h))
        cx, cy = clamp_window_position(
            self._win,
            int(x),
            int(y),
            width=eff_w,
            height=eff_h,
            margin=self._EDGE_MARGIN,
            work_area=wa,
        )
        return (eff_w, eff_h, cx, cy)

    def _sync_wraplengths(self, width: int) -> None:
        wrap_px = max(260, int(width) - 42)
        try:
            self._line1_lbl.configure(wraplength=wrap_px)
            self._line2_lbl.configure(wraplength=wrap_px)
        except Exception:
            pass

    def _apply_initial_geometry(self, init_x: int | None, init_y: int | None) -> None:
        primary_wa = get_work_area(self._win)
        wl, wt, ww, wh = primary_wa
        width = self._compute_clamped_width(self._DEFAULT_WIDTH, ww)
        height = 112

        if init_x is not None and init_y is not None:
            try:
                raw_x = int(init_x)
                raw_y = int(init_y)
                target_wa = _get_work_area_for_point(self._win, raw_x + width // 2, raw_y + height // 2, strict_hit=True)
                width, height, x, y = self._clamp_geometry_to_work_area(raw_x, raw_y, width, height, work_area=target_wa)
            except (TypeError, ValueError):
                x = wl + max(self._EDGE_MARGIN, (ww - width) // 2)
                y = wt + max(self._EDGE_MARGIN, wh - height - 24)
                width, height, x, y = self._clamp_geometry_to_work_area(x, y, width, height, work_area=primary_wa)
        else:
            x = wl + max(self._EDGE_MARGIN, (ww - width) // 2)
            y = wt + max(self._EDGE_MARGIN, wh - height - 24)
            width, height, x, y = self._clamp_geometry_to_work_area(x, y, width, height, work_area=primary_wa)

        self._width = width
        self._height = height
        self._pos_x = x
        self._pos_y = y
        self._sync_wraplengths(width)
        try:
            self._win.geometry(f"{width}x{height}+{x}+{y}")
            self._win.minsize(self._MIN_WIDTH, 88)
        except Exception:
            pass

    def _show_context_menu(self, event: tk.Event[Any]) -> None:
        if self._destroyed:
            return
        try:
            self._ctx_menu.tk_popup(int(event.x_root), int(event.y_root))
        except Exception:
            pass
        finally:
            try:
                self._ctx_menu.grab_release()
            except Exception:
                pass

    def _cycle_width_preset(self) -> None:
        if self._destroyed:
            return
        self._width_preset_idx = (self._width_preset_idx + 1) % len(_WIDTH_PRESETS)
        _name, target_w = _WIDTH_PRESETS[self._width_preset_idx]
        wa = _get_work_area_for_point(self._win, self._pos_x + self._width // 2, self._pos_y + self._height // 2)
        self._width = self._compute_clamped_width(target_w, wa[2])
        self._sync_wraplengths(self._width)
        self._fit_height()

    def _reset_position_to_default(self) -> None:
        if self._destroyed:
            return
        wl, wt, ww, wh = get_work_area(self._win)
        x = wl + max(self._EDGE_MARGIN, (ww - self._width) // 2)
        y = wt + max(self._EDGE_MARGIN, wh - self._height - 24)
        self._width, self._height, self._pos_x, self._pos_y = self._clamp_geometry_to_work_area(
            x, y, self._width, self._height, work_area=(wl, wt, ww, wh)
        )
        try:
            self._win.geometry(f"{self._width}x{self._height}+{self._pos_x}+{self._pos_y}")
        except Exception:
            pass
        if callable(self._on_position_changed):
            try:
                self._on_position_changed(self._pos_x, self._pos_y)
            except Exception:
                pass

    def _on_drag_start(self, event: tk.Event[Any]) -> None:
        if self._destroyed:
            return
        try:
            cur_x = int(self._win.winfo_x())
            cur_y = int(self._win.winfo_y())
        except Exception:
            cur_x, cur_y = self._pos_x, self._pos_y
        self._drag_offset_x = int(event.x_root) - cur_x
        self._drag_offset_y = int(event.y_root) - cur_y

    def _on_drag_motion(self, event: tk.Event[Any]) -> None:
        if self._destroyed:
            return
        raw_x = int(event.x_root) - self._drag_offset_x
        raw_y = int(event.y_root) - self._drag_offset_y
        # Clamp cleanly inside the monitor under the pointer so the bar is never lost off-screen or behind taskbar
        wa = _get_work_area_for_point(self._win, int(event.x_root), int(event.y_root), strict_hit=False)
        prev_w, prev_h = self._width, self._height
        eff_w, eff_h, nx, ny = self._clamp_geometry_to_work_area(
            raw_x, raw_y, self._width, self._height, work_area=wa
        )
        self._width = eff_w
        self._height = eff_h
        self._pos_x = nx
        self._pos_y = ny
        try:
            if (eff_w, eff_h) != (prev_w, prev_h):
                self._sync_wraplengths(eff_w)
                self._win.geometry(f"{eff_w}x{eff_h}+{nx}+{ny}")
            else:
                self._win.geometry(f"+{nx}+{ny}")
        except Exception:
            pass

    def _on_drag_end(self, _event: tk.Event[Any]) -> None:
        if self._destroyed:
            return
        try:
            cur_x = int(self._win.winfo_x())
            cur_y = int(self._win.winfo_y())
            _, _, nx, ny = self._clamp_geometry_to_work_area(cur_x, cur_y, self._width, self._height)
            self._pos_x = nx
            self._pos_y = ny
            if (nx, ny) != (cur_x, cur_y):
                self._win.geometry(f"+{nx}+{ny}")
        except Exception:
            pass
        if callable(self._on_position_changed):
            try:
                self._on_position_changed(self._pos_x, self._pos_y)
            except Exception:
                pass

    def _handle_toggle_pause(self) -> None:
        if callable(self._on_toggle_pause):
            try:
                self._on_toggle_pause()
            except Exception:
                pass

    def _handle_instant_look(self) -> None:
        if callable(self._on_instant_look):
            try:
                self._on_instant_look()
            except Exception:
                pass

    def _handle_open_board(self) -> None:
        if callable(self._on_open_board):
            try:
                self._on_open_board()
            except Exception:
                pass

    def _handle_close(self) -> None:
        self.hide()
        if callable(self._on_close):
            try:
                self._on_close()
            except Exception:
                pass

    def _on_win_destroy(self, event: tk.Event[Any]) -> None:
        if getattr(event, "widget", None) is not self._win:
            return
        self._destroyed = True
        self._visible = False
        aid = self._ui_pump_after_id
        self._ui_pump_after_id = None
        if aid is not None:
            try:
                self._win.after_cancel(aid)
            except Exception:
                pass
        self._drain_pending_queue()

    def _drain_pending_queue(self) -> None:
        while True:
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                break

    def _schedule_ui_pump(self) -> None:
        if self._destroyed or self._ui_pump_after_id is not None:
            return
        try:
            if self._win is not None and self._win.winfo_exists():
                self._ui_pump_after_id = self._win.after(30, self._drain_ui_queue)
        except Exception:
            self._ui_pump_after_id = None

    def _drain_ui_queue(self) -> None:
        old_aid = self._ui_pump_after_id
        self._ui_pump_after_id = None
        if old_aid is not None:
            try:
                if self._win is not None and self._win.winfo_exists():
                    self._win.after_cancel(old_aid)
            except Exception:
                pass
        if self._destroyed:
            self._drain_pending_queue()
            return
        try:
            if self._win is None or not self._win.winfo_exists():
                self._destroyed = True
                self._visible = False
                self._drain_pending_queue()
                return
        except Exception:
            self._destroyed = True
            self._visible = False
            self._drain_pending_queue()
            return

        for _ in range(64):
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if self._destroyed:
                self._drain_pending_queue()
                return
            try:
                if self._win.winfo_exists():
                    fn()
            except Exception:
                pass
        if not self._destroyed:
            self._schedule_ui_pump()

    def _run_on_ui(self, fn: Callable[[], None]) -> None:
        if self._destroyed:
            return
        if threading.current_thread() is threading.main_thread():
            try:
                if not self._destroyed and self._win.winfo_exists():
                    fn()
            except Exception:
                pass
        else:
            # Never call Tk `.after()` from a background thread (Tcl/Tk cross-thread safety).
            self._ui_queue.put(fn)

    def _fit_height(self) -> None:
        """Auto-adjust window height to wrap multi-line subtitles cleanly and keep inside monitor work area."""
        if self._destroyed:
            return
        try:
            cur_x = self._pos_x
            cur_y = self._pos_y
            wa = _get_work_area_for_point(self._win, cur_x + self._width // 2, cur_y + self._height // 2)
            wl, wt, ww, wh = wa

            cur_w = self._compute_clamped_width(self._width, ww)
            self._width = cur_w
            self._sync_wraplengths(cur_w)
            self._win.update_idletasks()

            header_h = max(28, int(self._header.winfo_reqheight() or 30))
            top_row_h = max(18, int(self._top_row.winfo_reqheight() or 20))
            content_h = max(26, int(self._sub_sf.inner.winfo_reqheight() or 30)) + 8

            max_total_h = max(self._MIN_HEIGHT, min(self._MAX_HEIGHT, int(wh * 0.38)))
            chrome_h = header_h + top_row_h + 22
            max_sub_h = max(44, max_total_h - chrome_h)
            sub_h = max(36, min(max_sub_h, content_h))

            self._sub_sf.canvas.configure(height=sub_h)
            req_h = max(self._MIN_HEIGHT, min(max_total_h, chrome_h + sub_h))

            # Anchor bottom upward if growing height would dip below work area / taskbar!
            eff_w, eff_h, nx, ny = self._clamp_geometry_to_work_area(
                cur_x, cur_y, cur_w, req_h, work_area=wa
            )
            self._width = eff_w
            self._height = eff_h
            self._pos_x = nx
            self._pos_y = ny
            self._win.geometry(f"{eff_w}x{eff_h}+{nx}+{ny}")
            self._win.update_idletasks()
            self._sub_sf.refresh_scrollregion(defer=False)
        except Exception:
            pass

    def _update_history_nav_ui(self) -> None:
        n = len(self._history)
        try:
            if n <= 1:
                self._hist_lbl.configure(text="")
                self._btn_hist_prev.configure(state="disabled", fg="#334155")
                self._btn_hist_next.configure(state="disabled", fg="#334155")
                return
            idx = max(0, min(n - 1, self._history_idx))
            self._hist_lbl.configure(text=f"{idx + 1}/{n}")
            has_prev = idx > 0
            has_next = idx < n - 1
            self._btn_hist_prev.configure(state="normal" if has_prev else "disabled", fg="#94A3B8" if has_prev else "#334155")
            self._btn_hist_next.configure(state="normal" if has_next else "disabled", fg="#94A3B8" if has_next else "#334155")
        except Exception:
            pass

    def _render_subtitle_entry(self, speaker: str, line1: str, line2: str) -> None:
        self._speaker_lbl.configure(text=speaker)
        if line1:
            self._line1_lbl.configure(text=line1)
        if line2:
            self._line2_lbl.configure(text=line2)
            if not self._line2_lbl.winfo_manager():
                self._line2_lbl.pack(fill="x", pady=(3, 0))
        else:
            if self._line2_lbl.winfo_manager():
                self._line2_lbl.pack_forget()
        self._fit_height()
        self._sub_sf.scroll_to_top()

    def _step_history(self, delta: int) -> None:
        if self._destroyed or not self._history:
            return
        next_idx = max(0, min(len(self._history) - 1, self._history_idx + int(delta)))
        if next_idx == self._history_idx:
            return
        self._history_idx = next_idx
        spk, l1, l2 = self._history[next_idx]
        self._render_subtitle_entry(spk, l1, l2)
        self._update_history_nav_ui()

    def show(self) -> None:
        """Show the translucent always-on-top overlay and enforce capture exclusion."""
        def _do() -> None:
            # Re-clamp to screen work area in case display scaling/monitors changed while hidden
            wa = _get_work_area_for_point(self._win, self._pos_x + self._width // 2, self._pos_y + self._height // 2, strict_hit=True)
            eff_w, eff_h, nx, ny = self._clamp_geometry_to_work_area(
                self._pos_x, self._pos_y, self._width, self._height, work_area=wa
            )
            self._width, self._height, self._pos_x, self._pos_y = eff_w, eff_h, nx, ny
            self._sync_wraplengths(eff_w)
            try:
                self._win.geometry(f"{eff_w}x{eff_h}+{nx}+{ny}")
            except Exception:
                pass
            self._win.deiconify()
            self._win.lift()
            try:
                self._win.attributes("-topmost", True)
                self._win.attributes("-alpha", self._alpha)
            except Exception:
                pass
            self._win.update_idletasks()
            _exclude_hwnd_from_capture(self._win.winfo_id())
            self._visible = True
            self._fit_height()

        self._run_on_ui(_do)

    def hide(self) -> None:
        """Hide the overlay without destroying it."""
        def _do() -> None:
            self._win.withdraw()
            self._visible = False

        self._run_on_ui(_do)

    def is_visible(self) -> bool:
        if self._destroyed or not self._visible:
            return False
        try:
            return bool(self._win.winfo_exists())
        except Exception:
            return False

    def update_status(
        self,
        *,
        enabled: bool,
        paused: bool,
        mode: str,
        target_label: str = "",
        privacy_blocked: bool = False,
        privacy_reason: str = "",
    ) -> None:
        """Update the Screen Vision status badge and pause toggle icon."""
        def _do() -> None:
            self._is_paused = bool(paused)
            mode_txt = _MODE_SHORT_LABELS.get(str(mode or "").strip().lower(), "🎮 적극적 대화")
            tgt = str(target_label or "").strip()
            if len(tgt) > 28:
                tgt = tgt[:25].rstrip() + "..."
            reason = str(privacy_reason or "").strip()
            if len(reason) > 24:
                reason = reason[:21].rstrip() + "..."

            if privacy_blocked:
                self._status_dot.configure(fg="#F59E0B")
                suffix = f" ({reason})" if reason else ""
                self._status_lbl.configure(text=f"🔒 민감 창 보호 중{suffix}", fg="#FDE68A")
            elif not enabled:
                self._status_dot.configure(fg="#64748B")
                self._status_lbl.configure(text=f"화면 공유 꺼짐 · {mode_txt}", fg="#94A3B8")
            elif paused:
                self._status_dot.configure(fg="#F59E0B")
                self._status_lbl.configure(text=f"⏸ 일시정지 · {mode_txt}", fg="#FDE68A")
            else:
                self._status_dot.configure(fg="#10B981")
                tgt_part = f" · {tgt}" if tgt else ""
                self._status_lbl.configure(text=f"감시 중 · {mode_txt}{tgt_part}", fg="#D1FAE5")

            self._btn_pause.configure(text="▶" if paused else "⏸")

        self._run_on_ui(_do)

    def update_subtitle(
        self,
        speaker: str,
        jp_text: str = "",
        kr_text: str = "",
        subtitle_mode: str = "jp_kr",
    ) -> None:
        """Mirror the latest spoken/translated subtitle into the mini overlay."""
        def _do() -> None:
            spk = str(speaker or "").strip() or "AI 컴패니언"
            jp = _trim_subtitle_text(jp_text)
            kr = _trim_subtitle_text(kr_text)
            mode = str(subtitle_mode or "jp_kr").strip().lower()

            line1 = ""
            line2 = ""
            if mode == "jp_only":
                line1 = jp or kr
            elif mode == "kr_only":
                line1 = kr or jp
            else:  # jp_kr
                if jp and kr and jp != kr:
                    line1 = jp
                    line2 = kr
                else:
                    line1 = kr or jp

            if line1 or line2:
                entry = (spk, line1, line2)
                if not self._history or self._history[-1] != entry:
                    self._history.append(entry)
                    if len(self._history) > self._MAX_HISTORY:
                        self._history = self._history[-self._MAX_HISTORY :]
                self._history_idx = len(self._history) - 1

            self._render_subtitle_entry(spk, line1, line2)
            self._update_history_nav_ui()

        self._run_on_ui(_do)

    def set_alpha(self, alpha: float) -> None:
        """Update overlay opacity (clamped to 0.45..1.0)."""
        self._alpha = _clamp_alpha(alpha)

        def _do() -> None:
            try:
                self._win.attributes("-alpha", self._alpha)
            except Exception:
                pass

        self._run_on_ui(_do)

    def destroy(self) -> None:
        """Permanently destroy the overlay window cleanly."""
        if self._destroyed:
            return
        self._destroyed = True
        self._visible = False
        self._drain_pending_queue()
        if threading.current_thread() is not threading.main_thread():
            return
        aid = self._ui_pump_after_id
        self._ui_pump_after_id = None
        if aid is not None:
            try:
                if self._win is not None and self._win.winfo_exists():
                    self._win.after_cancel(aid)
            except Exception:
                pass
        try:
            if self._win is not None and self._win.winfo_exists():
                self._win.destroy()
        except Exception:
            pass
