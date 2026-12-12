"""
Native-Style In-Game Dialogue Cover Overlay with Japanese Yomigana & Korean Subtitles
-------------------------------------------------------------------------------------
Overlays directly onto Blue Archive's bottom dialogue box so authentic Japanese text
(with furigana above kanji) + optional Korean translation blends seamlessly into the game:

  - Uses Windows dual layered transparency (`LWA_COLORKEY | LWA_ALPHA`) so:
      * Unused areas (right of speaker plate, rounded outer corners, game's `Space ▼`
        indicator, and character art above the box) stay 100% transparent!
      * The speaker badge (`アル 便利屋68`) and rounded dialogue card cleanly cover
        the original Korean text with zero ghosting (`alpha ≈ 0.94`).
  - Applies `WDA_EXCLUDEFROMCAPTURE` (0x11) so OCR screen capture sees straight through
    the opaque cover to the underlying Steam Korean text!
  - Uses `WS_EX_NOACTIVATE` + `ShowWindow(SW_SHOWNOACTIVATE)` + `HWND_TOPMOST` so showing
    or updating the overlay NEVER steals game focus or raises MomoTalk above the game.
  - Supports 3 display modes:
      1. `jp_ruby_ko`: Yomigana + Japanese original + Korean translation (default)
      2. `jp_ruby`: Yomigana + Japanese original only
      3. `ko_only`: Hidden overlay (native Korean game text + Japanese voice dubbing only)
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import queue
import re
import threading
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass, field
from typing import Any, Callable

_RE_PLAIN_TOKENS = re.compile(r"[A-Za-z0-9_'\-./:]+|\s+|.")
_RE_WS_SPLIT = re.compile(r"(\s+)")

from src.story_dub.furigana_engine import RubySegment
from src.story_dub.screen_sync import GameRect

DISPLAY_MODE_JP_RUBY_KO = "jp_ruby_ko"
DISPLAY_MODE_JP_RUBY = "jp_ruby"
DISPLAY_MODE_JP_BELOW_NATIVE = "jp_below_native"
DISPLAY_MODE_KO_ONLY = "ko_only"

VALID_DISPLAY_MODES: tuple[str, ...] = (
    DISPLAY_MODE_JP_RUBY_KO,
    DISPLAY_MODE_JP_RUBY,
    DISPLAY_MODE_JP_BELOW_NATIVE,
    DISPLAY_MODE_KO_ONLY,
)

# Dark crisp outline color for box-free transparent subtitle mode (strictly != chromakey #010203)
_OUTLINE_COLOR_HEX = "#050A14"
_OUTLINE_OFFSETS_STD: tuple[tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
    (0, 2),   (1, 2),
)
_OUTLINE_OFFSETS_THICK: tuple[tuple[int, int], ...] = (
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
    (0, 2),   (1, 2),
)

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GA_ROOT = 2
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
SW_SHOWNOACTIVATE = 4
HWND_TOPMOST = ctypes.c_void_p(-1)

LWA_COLORKEY = 0x00000001
LWA_ALPHA = 0x00000002

# Chromakey transparent background (#010203 -> Windows COLORREF BGR = 0x00030201)
_TRANSPARENT_KEY_HEX = "#010203"
_TRANSPARENT_KEY_COLORREF = 0x00030201

_USER32_LOCK = threading.Lock()
_USER32: Any = None


def _get_user32() -> Any:
    global _USER32
    if _USER32 is not None:
        return _USER32
    with _USER32_LOCK:
        if _USER32 is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            u32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            u32.SetWindowDisplayAffinity.restype = ctypes.c_int
            u32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            u32.GetAncestor.restype = ctypes.c_void_p
            if ctypes.sizeof(ctypes.c_void_p) == 8:
                u32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
                u32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
                u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
                u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
            else:
                u32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
                u32.GetWindowLongW.restype = ctypes.c_long
                u32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
                u32.SetWindowLongW.restype = ctypes.c_long
            u32.SetWindowPos.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_uint,
            ]
            u32.SetWindowPos.restype = ctypes.wintypes.BOOL
            u32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u32.ShowWindow.restype = ctypes.wintypes.BOOL
            u32.SetLayeredWindowAttributes.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_ubyte,
                ctypes.c_uint32,
            ]
            u32.SetLayeredWindowAttributes.restype = ctypes.wintypes.BOOL
            _USER32 = u32
    return _USER32


def _pick_jp_font_family(root: tk.Misc) -> str:
    try:
        avail = {f.lower(): f for f in tkfont.families(root)}
    except Exception:
        avail = {}
    for cand in ("Yu Gothic UI", "Meiryo UI", "Meiryo", "Noto Sans JP", "Yu Gothic", "MS PGothic"):
        hit = avail.get(cand.lower())
        if hit:
            return hit
    return "Yu Gothic UI"


def _pick_kr_font_family(root: tk.Misc) -> str:
    try:
        avail = {f.lower(): f for f in tkfont.families(root)}
    except Exception:
        avail = {}
    for cand in ("Malgun Gothic", "Pretendard", "Noto Sans KR", "NanumGothic"):
        hit = avail.get(cand.lower())
        if hit:
            return hit
    return "Malgun Gothic"


def _draw_rounded_rect(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    r: float,
    *,
    fill: str,
    outline: str = "",
    width: int = 1,
) -> int:
    """Draw a smooth rounded rectangle polygon on a Tkinter Canvas."""
    r = max(2.0, min(r, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    pts = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(
        pts,
        smooth=True,
        splinesteps=16,
        fill=fill,
        outline=outline,
        width=width if outline else 0,
    )


@dataclass
class OverlayContent:
    kind: str  # 'dialogue' | 'narration' | 'selection' | 'memorial'
    speaker_segments: list[RubySegment]
    body_segments: list[RubySegment]
    choice_rows: list[tuple[str, list[RubySegment]]]
    speaker_club_segments: list[RubySegment] = field(default_factory=list)
    body_kr: str = ""
    choice_kr_rows: list[str] = field(default_factory=list)
    badge_text: str = ""
    badge_color: str = "#38BDF8"


class StoryRubyOverlay:
    """
    Native-style Blue Archive in-game dialogue cover HUD overlay.
    Covers the Steam Korean dialogue box seamlessly while preserving `Space ▼`,
    character art above the box, and underlying OCR capture via `WDA_EXCLUDEFROMCAPTURE`.
    """

    def __init__(
        self,
        root: tk.Misc,
        *,
        display_mode: str = DISPLAY_MODE_JP_RUBY_KO,
        font_size: int = 22,
        alpha: float = 0.97,
        click_through: bool = True,
        offset_x: float = 0.0,   # fine offset in viewport ratio (0.0 = exact in-game box alignment)
        offset_y: float = 0.0,
        on_position_changed: Callable[[float, float], None] | None = None,
    ) -> None:
        self._root = root
        self._display_mode = display_mode if display_mode in VALID_DISPLAY_MODES else DISPLAY_MODE_JP_RUBY_KO
        self._font_size = max(13, min(32, int(font_size)))
        self._alpha = max(0.50, min(1.0, float(alpha)))
        self._click_through = bool(click_through)
        self._offset_x = max(-0.25, min(0.25, float(offset_x)))
        self._offset_y = max(-0.45, min(0.15, float(offset_y)))
        self._on_position_changed = on_position_changed

        self._q: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._after_id: str | None = None
        self._destroyed = False
        self._visible = False
        self._hidden_for_ko_only = False
        self._game_rect: GameRect | None = None
        self._content: OverlayContent | None = None
        self._status_text: str = ""
        self._status_color: str = ""
        self._jp_font_family = _pick_jp_font_family(root)
        self._kr_font_family = _pick_kr_font_family(root)
        self._drag_origin: tuple[int, int, int, int] | None = None
        self._last_size: tuple[int, int] = (1460, 295)
        self._last_expand_dy: int = 0
        self._last_scale_key: tuple[int, int, str] = (0, 0, "")
        self._font_cache: dict[tuple[str, int, str], tkfont.Font] = {}
        self._measure_cache: dict[tuple[int, str], int] = {}

        self._base_font: tkfont.Font | None = None
        self._ruby_font: tkfont.Font | None = None
        self._kr_font: tkfont.Font | None = None
        self._speaker_font: tkfont.Font | None = None
        self._speaker_ruby_font: tkfont.Font | None = None
        self._club_font: tkfont.Font | None = None
        self._club_ruby_font: tkfont.Font | None = None
        self._status_font: tkfont.Font | None = None

        self._ensure_window()
        self._schedule_pump()

    # ------------------------------------------------------------------ Thread-safe public API

    def show_content(
        self,
        content: OverlayContent,
        game_rect: GameRect | None = None,
        *,
        preserve_status: bool = False,
    ) -> None:
        if not self._destroyed:
            self._q.put(("show", (content, game_rect, bool(preserve_status))))

    def update_status(self, text: str, color: str = "#38BDF8") -> None:
        if not self._destroyed:
            self._q.put(("status", (str(text), str(color))))

    def update_game_rect(self, game_rect: GameRect | None) -> None:
        if not self._destroyed:
            self._q.put(("rect", game_rect))

    def hide(self, *, clear_content: bool = False) -> None:
        if not self._destroyed:
            self._q.put(("hide", bool(clear_content)))

    def set_appearance(
        self,
        *,
        display_mode: str | None = None,
        font_size: int | None = None,
        alpha: float | None = None,
        click_through: bool | None = None,
        offset_x: float | None = None,
        offset_y: float | None = None,
    ) -> None:
        if not self._destroyed:
            self._q.put(
                (
                    "style",
                    {
                        "display_mode": display_mode,
                        "font_size": font_size,
                        "alpha": alpha,
                        "click_through": click_through,
                        "offset_x": offset_x,
                        "offset_y": offset_y,
                    },
                )
            )

    def destroy(self) -> None:
        self._destroyed = True
        if threading.current_thread() is threading.main_thread():
            self._destroy_on_main()
            return
        try:
            self._q.put(("destroy", None))
        except Exception:
            pass

    # ------------------------------------------------------------------ Tk main-thread internals

    def _root_exists(self) -> bool:
        try:
            return bool(self._root is not None and self._root.winfo_exists())
        except Exception:
            return False

    def _schedule_pump(self) -> None:
        if self._destroyed or not self._root_exists():
            return
        try:
            self._after_id = self._root.after(35, self._pump_queue)
        except Exception:
            self._after_id = None

    def _pump_queue(self) -> None:
        self._after_id = None
        if self._destroyed or not self._root_exists():
            self._destroy_on_main()
            return
        try:
            for _ in range(32):
                try:
                    cmd, payload = self._q.get_nowait()
                except queue.Empty:
                    break
                if cmd == "destroy":
                    self._destroy_on_main()
                    return
                elif cmd == "show":
                    content, rect, preserve_status = payload
                    if rect is not None:
                        self._game_rect = rect
                    self._content = content
                    if not preserve_status:
                        self._status_text = ""
                        self._status_color = ""
                    if self._display_mode == DISPLAY_MODE_KO_ONLY:
                        self._hidden_for_ko_only = True
                        self._hide_on_main()
                    else:
                        self._hidden_for_ko_only = False
                        self._render_and_show()
                elif cmd == "status":
                    st_txt, st_col = payload
                    self._status_text = st_txt
                    self._status_color = st_col
                    if self._visible and self._content is not None and self._display_mode != DISPLAY_MODE_KO_ONLY:
                        self._redraw_canvas()
                elif cmd == "rect":
                    self._game_rect = payload
                    if payload is None:
                        self._hide_on_main()
                    elif self._visible and self._content is not None:
                        self._redraw_canvas()
                elif cmd == "hide":
                    self._hidden_for_ko_only = False
                    if bool(payload):
                        self._content = None
                        self._status_text = ""
                        self._status_color = ""
                    self._hide_on_main()
                elif cmd == "style":
                    self._apply_style_on_main(payload)
        except Exception:
            pass
        if not self._destroyed and self._root_exists():
            self._schedule_pump()

    def _destroy_on_main(self) -> None:
        self._destroyed = True
        self._visible = False
        self._hidden_for_ko_only = False
        if self._after_id is not None:
            try:
                if self._root_exists():
                    self._root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        win = self._win
        self._win = None
        self._canvas = None
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass
        # Release tkfont.Font handles on the Tk main thread BEFORE dropping `self._root`
        self._font_cache.clear()
        self._measure_cache.clear()
        self._base_font = None
        self._ruby_font = None
        self._kr_font = None
        self._speaker_font = None
        self._speaker_ruby_font = None
        self._club_font = None
        self._club_ruby_font = None
        self._status_font = None
        self._content = None
        self._on_position_changed = None
        self._root = None  # type: ignore[assignment]

    def _viewport_dims(self) -> tuple[int, int, int, int]:
        rect = self._game_rect
        if rect is not None and rect.ui_width >= 320 and rect.ui_height >= 200:
            return rect.ui_left, rect.ui_top, rect.ui_width, rect.ui_height
        sw = int(self._root.winfo_screenwidth() or 1920)
        sh = int(self._root.winfo_screenheight() or 1080)
        return 0, 0, sw, sh

    def _get_font(self, family: str, size: int, weight: str = "bold") -> tkfont.Font:
        key = (family, max(7, int(size)), weight)
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached
        if len(self._font_cache) > 256:
            self._font_cache.clear()
            self._measure_cache.clear()
        f = tkfont.Font(root=self._root, family=family, size=key[1], weight=weight)
        self._font_cache[key] = f
        return f

    def _measure_text(self, font: tkfont.Font, text: str) -> int:
        if not text:
            return 0
        if len(text) <= 12:
            mkey = (id(font), text)
            hit = self._measure_cache.get(mkey)
            if hit is not None:
                return hit
            w = int(font.measure(text))
            if len(self._measure_cache) > 8192:
                self._measure_cache.clear()
            self._measure_cache[mkey] = w
            return w
        return int(font.measure(text))

    def _get_scaled_body_fonts(self, body_scale: float) -> tuple[tkfont.Font, tkfont.Font, tkfont.Font]:
        _vl, _vt, _vw, vh = self._viewport_dims()
        vh_scale = max(0.62, min(1.45, vh / 1080.0))
        eff_base = max(11, int(round(self._font_size * vh_scale)))
        if self._display_mode == DISPLAY_MODE_JP_RUBY:
            eff_base = max(12, int(round(eff_base * 1.12)))
        b_fs = max(9, int(round(eff_base * body_scale)))
        r_fs = max(7, int(round(b_fs * 0.46)))
        k_fs = max(9, int(round(b_fs * 0.77)))
        return (
            self._get_font(self._jp_font_family, b_fs, "bold"),
            self._get_font(self._jp_font_family, r_fs, "bold"),
            self._get_font(self._kr_font_family, k_fs, "bold"),
        )

    def _ensure_fonts_for_scale(self) -> None:
        _vl, _vt, _vw, vh = self._viewport_dims()
        # Scale smoothly with game viewport height relative to 1080p reference
        scale = max(0.62, min(1.45, vh / 1080.0))
        eff_base = max(11, int(round(self._font_size * scale)))
        if self._display_mode == DISPLAY_MODE_JP_RUBY:
            eff_base = max(12, int(round(eff_base * 1.12)))
        key = (eff_base, int(round(scale * 100)), self._display_mode)
        if key == self._last_scale_key and self._base_font is not None:
            return
        self._last_scale_key = key

        jp = self._jp_font_family
        kr = self._kr_font_family
        ruby_fs = max(8, int(round(eff_base * 0.46)))
        kr_fs = max(10, int(round(eff_base * 0.77)))
        spk_fs = max(14, int(round(24 * scale)))
        spk_ruby_fs = max(8, int(round(spk_fs * 0.44)))
        club_fs = max(11, int(round(16 * scale)))
        club_ruby_fs = max(7, int(round(club_fs * 0.46)))
        stat_fs = max(8, int(round(10 * scale)))

        self._base_font = self._get_font(jp, eff_base, "bold")
        self._ruby_font = self._get_font(jp, ruby_fs, "bold")
        self._kr_font = self._get_font(kr, kr_fs, "bold")
        self._speaker_font = self._get_font(jp, spk_fs, "bold")
        self._speaker_ruby_font = self._get_font(jp, spk_ruby_fs, "bold")
        self._club_font = self._get_font(jp, club_fs, "bold")
        self._club_ruby_font = self._get_font(jp, club_ruby_fs, "bold")
        self._status_font = self._get_font(jp, stat_fs, "normal")

    def _ensure_window(self) -> None:
        if self._win is not None:
            return
        win = tk.Toplevel(self._root)
        win.withdraw()
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=_TRANSPARENT_KEY_HEX)
        if os.name == "nt":
            try:
                win.attributes("-transparentcolor", _TRANSPARENT_KEY_HEX)
            except Exception:
                pass
        try:
            win.attributes("-alpha", self._alpha)
        except Exception:
            pass

        canvas = tk.Canvas(
            win,
            bg=_TRANSPARENT_KEY_HEX,
            highlightthickness=0,
            bd=0,
            cursor="fleur",
        )
        canvas.pack(fill="both", expand=True)

        canvas.bind("<ButtonPress-1>", self._on_drag_start)
        canvas.bind("<B1-Motion>", self._on_drag_move)
        canvas.bind("<ButtonRelease-1>", self._on_drag_end)

        self._win = win
        self._canvas = canvas
        self._ensure_fonts_for_scale()
        win.update_idletasks()
        self._apply_win32_flags()

    def _get_top_hwnd(self) -> int:
        if self._win is None or os.name != "nt":
            return 0
        try:
            raw_hwnd = int(self._win.winfo_id())
            u32 = _get_user32()
            root_hwnd = u32.GetAncestor(ctypes.c_void_p(raw_hwnd), GA_ROOT)
            return int(root_hwnd or raw_hwnd)
        except Exception:
            return 0

    def _apply_win32_flags(self) -> None:
        if os.name != "nt" or self._win is None:
            return
        hwnd = self._get_top_hwnd()
        if not hwnd:
            return
        try:
            u32 = _get_user32()
            # 1. Exclude from screen capture so OCR sees straight through to Steam Korean text!
            u32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), WDA_EXCLUDEFROMCAPTURE)

            # 2. Apply WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | optional click-through
            is64 = ctypes.sizeof(ctypes.c_void_p) == 8
            get_long = u32.GetWindowLongPtrW if is64 else u32.GetWindowLongW
            set_long = u32.SetWindowLongPtrW if is64 else u32.SetWindowLongW
            style = int(get_long(ctypes.c_void_p(hwnd), GWL_EXSTYLE))
            style |= WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            if self._click_through:
                style |= WS_EX_TRANSPARENT
            else:
                style &= ~WS_EX_TRANSPARENT
            set_long(ctypes.c_void_p(hwnd), GWL_EXSTYLE, style)

            # 3. Combine chromakey transparency (#010203) AND global alpha cleanly.
            #    In box-free transparent mode (`jp_below_native`), keep outlined text 100% opaque (alpha=255)
            #    while `#010203` stays 100% transparent so zero cover box touches character art or L2D!
            if self._display_mode == DISPLAY_MODE_JP_BELOW_NATIVE:
                alpha_byte = 255
            else:
                alpha_byte = max(120, min(255, int(round(self._alpha * 255))))
            u32.SetLayeredWindowAttributes(
                ctypes.c_void_p(hwnd),
                _TRANSPARENT_KEY_COLORREF,
                alpha_byte,
                LWA_COLORKEY | LWA_ALPHA,
            )
            u32.SetWindowPos(
                ctypes.c_void_p(hwnd),
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        except Exception:
            pass

    def _apply_style_on_main(self, opts: dict[str, Any]) -> None:
        need_redraw = False
        mode_changed = False
        prev_mode = self._display_mode
        if opts.get("display_mode") in VALID_DISPLAY_MODES:
            new_m = str(opts["display_mode"])
            if new_m != self._display_mode:
                self._display_mode = new_m
                mode_changed = True
                need_redraw = True
                self._last_scale_key = (0, 0, "")
                if prev_mode == DISPLAY_MODE_JP_BELOW_NATIVE or new_m == DISPLAY_MODE_JP_BELOW_NATIVE:
                    self._apply_win32_flags()
        if opts.get("font_size") is not None:
            new_fs = max(13, min(32, int(opts["font_size"])))
            if new_fs != self._font_size:
                self._font_size = new_fs
                self._last_scale_key = (0, 0, "")
                need_redraw = True
        if opts.get("alpha") is not None:
            self._alpha = max(0.50, min(1.0, float(opts["alpha"])))
            self._apply_win32_flags()
        if opts.get("click_through") is not None:
            self._click_through = bool(opts["click_through"])
            self._apply_win32_flags()
            need_redraw = True
        if opts.get("offset_x") is not None:
            self._offset_x = max(-0.25, min(0.25, float(opts["offset_x"])))
            need_redraw = True
        if opts.get("offset_y") is not None:
            self._offset_y = max(-0.45, min(0.15, float(opts["offset_y"])))
            need_redraw = True

        if self._display_mode == DISPLAY_MODE_KO_ONLY:
            if self._visible or self._hidden_for_ko_only:
                self._hidden_for_ko_only = True
            self._hide_on_main()
            return
        if mode_changed and prev_mode == DISPLAY_MODE_KO_ONLY and self._hidden_for_ko_only and self._content is not None:
            self._hidden_for_ko_only = False
            self._render_and_show()
            return
        if self._visible and self._content is not None and need_redraw:
            self._redraw_canvas()

    def _clamp_drag_coords(self, nx: int, ny: int) -> tuple[int, int]:
        _vl, _vt, vw, vh = self._viewport_dims()
        base_x, base_y, _w, _h = self._compute_base_box()
        min_x = base_x - int(round(vw * 0.25))
        max_x = base_x + int(round(vw * 0.25))
        min_y = base_y - int(round(vh * 0.45)) - self._last_expand_dy
        max_y = base_y + int(round(vh * 0.15)) - self._last_expand_dy
        return max(min_x, min(max_x, int(nx))), max(min_y, min(max_y, int(ny)))

    def _on_drag_start(self, event: tk.Event[Any]) -> None:
        if self._click_through or self._win is None:
            return
        self._drag_origin = (
            int(event.x_root),
            int(event.y_root),
            int(self._win.winfo_x()),
            int(self._win.winfo_y()),
        )

    def _on_drag_move(self, event: tk.Event[Any]) -> None:
        if self._click_through or self._win is None or self._drag_origin is None:
            return
        sx, sy, wx, wy = self._drag_origin
        nx, ny = self._clamp_drag_coords(
            wx + (int(event.x_root) - sx),
            wy + (int(event.y_root) - sy),
        )
        w, h = self._last_size
        self._win.geometry(f"{w}x{h}+{nx}+{ny}")

    def _on_drag_end(self, _event: tk.Event[Any]) -> None:
        if self._drag_origin is None or self._win is None:
            return
        self._drag_origin = None
        _vl, _vt, vw, vh = self._viewport_dims()
        if vw > 0 and vh > 0:
            base_x, base_y, _w, _h = self._compute_base_box()
            cur_x, cur_y = self._clamp_drag_coords(int(self._win.winfo_x()), int(self._win.winfo_y()))
            self._offset_x = max(-0.25, min(0.25, (cur_x - base_x) / float(vw)))
            self._offset_y = max(-0.45, min(0.15, (cur_y + self._last_expand_dy - base_y) / float(vh)))
            snap_x = base_x + int(round(vw * self._offset_x))
            snap_y = base_y + int(round(vh * self._offset_y)) - self._last_expand_dy
            w, h = self._last_size
            try:
                self._win.geometry(f"{w}x{h}+{snap_x}+{snap_y}")
            except Exception:
                pass
            if self._on_position_changed is not None:
                try:
                    self._on_position_changed(self._offset_x, self._offset_y)
                except Exception:
                    pass

    def _compute_base_box(self) -> tuple[int, int, int, int]:
        """
        Compute exact Blue Archive Steam 16:9 dialogue-box overlay region `(x, y, w, h)`:
          - Box-free transparent mode (`jp_below_native`):
              * Left:   9.5% of viewport (aligns cleanly under native Korean dialogue text at 9.8%)
              * Right:  88.5% of viewport (leaves game's `Space ▼` at 89.5%~95.5% 100% uncovered!)
              * Top:    89.8% of viewport (sits strictly BELOW 2-line native Korean `80.8%..89.5%`!)
              * Bottom: 99.6% of viewport (9.8% tall lower strip; zero box over character art / L2D!)
          - Card cover modes (`jp_ruby_ko`, `jp_ruby`):
              * Left:   8.5% .. 88.8% of viewport (leaves `Space ▼` 100% uncovered!)
              * Top:    70.2% .. 98.8% of viewport (covers original speaker + Korean dialogue cleanly)
        """
        vl, vt, vw, vh = self._viewport_dims()
        if self._display_mode == DISPLAY_MODE_JP_BELOW_NATIVE:
            bx = vl + int(round(vw * 0.095))
            bw = max(min(440, max(260, vw - 16)), int(round(vw * 0.790)))
            bh = max(min(58, max(44, vh - 16)), int(round(vh * 0.098)))
            bot = vt + int(round(vh * 0.996))
            by = max(vt, bot - bh)
            return bx, by, bw, bh
        bx = vl + int(round(vw * 0.085))
        by = vt + int(round(vh * 0.702))
        bw = max(min(460, max(280, vw - 16)), int(round(vw * 0.803)))
        bh = max(min(175, max(120, vh - 16)), int(round(vh * 0.286)))
        return bx, by, bw, bh

    def _hide_on_main(self) -> None:
        self._visible = False
        if self._win is not None:
            try:
                self._win.withdraw()
            except Exception:
                pass

    def _render_and_show(self) -> None:
        self._ensure_window()
        if self._win is None or self._content is None:
            return
        self._redraw_canvas()
        if not self._visible:
            if os.name == "nt":
                self._win.update_idletasks()
                hwnd = self._get_top_hwnd()
                if hwnd:
                    self._apply_win32_flags()
                    u32 = _get_user32()
                    u32.ShowWindow(ctypes.c_void_p(hwnd), SW_SHOWNOACTIVATE)
                    u32.SetWindowPos(
                        ctypes.c_void_p(hwnd),
                        HWND_TOPMOST,
                        0,
                        0,
                        0,
                        0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    )
                else:
                    self._win.deiconify()
                    self._apply_win32_flags()
            else:
                self._win.deiconify()
                self._win.attributes("-topmost", True)
            self._visible = True

    def _measure_segment(
        self,
        seg: RubySegment,
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
    ) -> tuple[int, int, int]:
        bw = self._measure_text(base_font, seg.surface)
        rw = self._measure_text(ruby_font, seg.reading) if seg.reading else 0
        slot_w = max(bw, rw) + (2 if seg.reading else 0)
        return slot_w, bw, rw

    def _measure_ruby_line_height(
        self,
        line_items: list[tuple[RubySegment, int, int, int]],
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
        *,
        line_gap: int = 3,
        force_ruby_space: bool = False,
    ) -> float:
        ruby_h = int(ruby_font.metrics("linespace"))
        base_h = int(base_font.metrics("linespace"))
        has_any_ruby = force_ruby_space or any(seg.reading for seg, _, _, _ in line_items)
        top_offset = (ruby_h + 1) if has_any_ruby else 1
        return float(top_offset + base_h + line_gap)

    def _wrap_segments(
        self,
        segments: list[RubySegment],
        max_width: int,
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
        *,
        collapse_newlines: bool = False,
    ) -> list[list[tuple[RubySegment, int, int, int]]]:
        lim = max(40, int(max_width))
        lines: list[list[tuple[RubySegment, int, int, int]]] = [[]]
        cur_w = 0

        def _push_item(item_seg: RubySegment, sw: int, bw: int, rw: int) -> None:
            nonlocal cur_w
            if cur_w > 0 and cur_w + sw > lim:
                lines.append([])
                cur_w = 0
                if not item_seg.reading and item_seg.surface.isspace():
                    return
            lines[-1].append((item_seg, sw, bw, rw))
            cur_w += sw

        for seg in segments:
            if seg.is_newline:
                if collapse_newlines:
                    if cur_w > 0:
                        sp = RubySegment(" ", "")
                        sw, bw, rw = self._measure_segment(sp, base_font, ruby_font)
                        if cur_w + sw <= lim:
                            lines[-1].append((sp, sw, bw, rw))
                            cur_w += sw
                        else:
                            lines.append([])
                            cur_w = 0
                else:
                    lines.append([])
                    cur_w = 0
                continue

            if not seg.reading and len(seg.surface) > 1:
                for tok in _RE_PLAIN_TOKENS.findall(seg.surface):
                    if tok.isspace():
                        if cur_w == 0:
                            continue
                        tseg = RubySegment(" ", "")
                        sw, bw, rw = self._measure_segment(tseg, base_font, ruby_font)
                        _push_item(tseg, sw, bw, rw)
                        continue
                    tseg = RubySegment(tok, "")
                    sw, bw, rw = self._measure_segment(tseg, base_font, ruby_font)
                    if len(tok) > 1 and sw > lim:
                        # Long unspaced ASCII/URL token -> break char-by-char so it never overflows
                        for ch in tok:
                            cseg = RubySegment(ch, "")
                            csw, cbw, crw = self._measure_segment(cseg, base_font, ruby_font)
                            _push_item(cseg, csw, cbw, crw)
                    else:
                        _push_item(tseg, sw, bw, rw)
            else:
                sw, bw, rw = self._measure_segment(seg, base_font, ruby_font)
                _push_item(seg, sw, bw, rw)

        return [ln for ln in lines if ln] or [[]]

    def _wrap_plain_text(
        self,
        text: str,
        max_width: int,
        font: tkfont.Font,
        *,
        collapse_newlines: bool = True,
    ) -> list[str]:
        """Pixel-accurate word/char wrapper for Korean/plain text (zero overflow on unspaced tokens)."""
        raw = str(text or "").strip()
        if not raw:
            return []
        lim = max(40, int(max_width))
        paragraphs = [re.sub(r"\s+", " ", raw)] if collapse_newlines else [
            re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines() if ln.strip()
        ]
        out: list[str] = []
        for para in paragraphs:
            if not para:
                continue
            cur = ""
            for tok in _RE_WS_SPLIT.split(para):
                if not tok:
                    continue
                if tok.isspace():
                    if not cur:
                        continue
                    cand = cur + " "
                    if int(font.measure(cand)) <= lim:
                        cur = cand
                    else:
                        out.append(cur.rstrip())
                        cur = ""
                    continue
                cand = cur + tok
                if int(font.measure(cand)) <= lim:
                    cur = cand
                    continue
                if cur.strip():
                    out.append(cur.rstrip())
                    cur = ""
                if int(font.measure(tok)) <= lim:
                    cur = tok
                else:
                    # Single unspaced word wider than `lim` -> char-by-char split using cached char widths
                    part = ""
                    part_w = 0
                    for ch in tok:
                        cw_ch = self._measure_text(font, ch)
                        if part and part_w + cw_ch > lim:
                            out.append(part)
                            part = ch
                            part_w = cw_ch
                        else:
                            part += ch
                            part_w += cw_ch
                    cur = part
            if cur.strip():
                out.append(cur.rstrip())
        return out

    def _ellipsize_plain_line(self, text: str, max_width: int, font: tkfont.Font) -> str:
        s = str(text or "").rstrip()
        lim = max(24, int(max_width))
        ell = "…"
        if int(font.measure(s + ell)) <= lim:
            return s + ell
        while s and int(font.measure(s + ell)) > lim:
            s = s[:-1]
        return (s.rstrip() + ell) if s else ell

    def _ellipsize_ruby_line(
        self,
        line_items: list[tuple[RubySegment, int, int, int]],
        max_width: int,
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
    ) -> list[tuple[RubySegment, int, int, int]]:
        lim = max(24, int(max_width))
        ell_seg = RubySegment("…", "")
        ell_m = self._measure_segment(ell_seg, base_font, ruby_font)
        items = list(line_items)
        while items and (sum(x[1] for x in items) + ell_m[0]) > lim:
            items.pop()
        items.append((ell_seg, ell_m[0], ell_m[1], ell_m[2]))
        return items

    def _truncate_ruby_single_line(
        self,
        segments: list[RubySegment],
        max_width: int,
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
    ) -> tuple[list[tuple[RubySegment, int, int, int]], int]:
        """Flatten segments onto 1 line strictly <= `max_width`, ellipsizing only if overflowing."""
        lim = max(24, int(max_width))
        wrapped = self._wrap_segments(segments, lim, base_font, ruby_font, collapse_newlines=True)
        first = wrapped[0]
        if len(wrapped) > 1 or sum(sw for _, sw, _, _ in first) > lim:
            first = self._ellipsize_ruby_line(first, lim, base_font, ruby_font)
        return first, sum(sw for _, sw, _, _ in first)

    def _draw_outlined_text(
        self,
        canvas: tk.Canvas,
        x: float,
        y: float,
        *,
        text: str,
        font: tkfont.Font,
        fill: str,
        anchor: str = "nw",
        thick: bool = False,
    ) -> None:
        offsets = _OUTLINE_OFFSETS_THICK if thick else _OUTLINE_OFFSETS_STD
        for dx, dy in offsets:
            canvas.create_text(x + dx, y + dy, text=text, font=font, fill=_OUTLINE_COLOR_HEX, anchor=anchor)
        canvas.create_text(x, y, text=text, font=font, fill=fill, anchor=anchor)

    def _draw_ruby_line(
        self,
        canvas: tk.Canvas,
        line_items: list[tuple[RubySegment, int, int, int]],
        *,
        x0: float,
        y_top: float,
        base_font: tkfont.Font,
        ruby_font: tkfont.Font,
        base_color: str = "#FFFFFF",
        ruby_color: str = "#93C5FD",
        line_gap: int = 3,
        force_ruby_space: bool = False,
        outline_mode: bool = False,
        thick_outline: bool = False,
    ) -> tuple[float, float]:
        """Draw one line of ruby text; returns `(height_used, total_width_used)`."""
        ruby_h = int(ruby_font.metrics("linespace"))
        base_h = int(base_font.metrics("linespace"))
        has_any_ruby = force_ruby_space or any(seg.reading for seg, _, _, _ in line_items)
        top_offset = (ruby_h + 1) if has_any_ruby else 1

        x = float(x0)
        if outline_mode:
            # Coalesce adjacent plain runs for natural kerning, seamless outlines, and fast rendering
            idx = 0
            n = len(line_items)
            while idx < n:
                seg, slot_w, _bw, _rw = line_items[idx]
                if not seg.reading:
                    run_chars = [seg.surface]
                    run_w = slot_w
                    idx += 1
                    while idx < n and not line_items[idx][0].reading:
                        run_chars.append(line_items[idx][0].surface)
                        run_w += line_items[idx][1]
                        idx += 1
                    run_text = "".join(run_chars)
                    self._draw_outlined_text(
                        canvas,
                        x,
                        y_top + top_offset,
                        text=run_text,
                        font=base_font,
                        fill=base_color,
                        anchor="nw",
                        thick=thick_outline,
                    )
                    x += run_w
                else:
                    cx = x + slot_w / 2.0
                    self._draw_outlined_text(
                        canvas,
                        cx,
                        y_top,
                        text=seg.reading,
                        font=ruby_font,
                        fill=ruby_color,
                        anchor="n",
                        thick=False,
                    )
                    self._draw_outlined_text(
                        canvas,
                        cx,
                        y_top + top_offset,
                        text=seg.surface,
                        font=base_font,
                        fill=base_color,
                        anchor="n",
                        thick=thick_outline,
                    )
                    x += slot_w
                    idx += 1
        else:
            for seg, slot_w, _bw, _rw in line_items:
                cx = x + slot_w / 2.0
                if seg.reading:
                    canvas.create_text(cx + 1, y_top + 1, text=seg.reading, font=ruby_font, fill="#050812", anchor="n")
                    canvas.create_text(cx, y_top, text=seg.reading, font=ruby_font, fill=ruby_color, anchor="n")
                canvas.create_text(cx + 1, y_top + top_offset + 1, text=seg.surface, font=base_font, fill="#050812", anchor="n")
                canvas.create_text(cx, y_top + top_offset, text=seg.surface, font=base_font, fill=base_color, anchor="n")
                x += slot_w

        return float(top_offset + base_h + line_gap), float(x - x0)

    def _fit_text_block_layout(
        self,
        *,
        body_segments: list[RubySegment],
        body_kr: str,
        inner_w: int,
        normal_avail_h: int,
        max_avail_h: int,
        scale: float,
    ) -> dict[str, Any]:
        """Measure and select optimal font scale & wrapping so JP+ruby+KR NEVER overflows."""
        show_kr = (self._display_mode == DISPLAY_MODE_JP_RUBY_KO) and bool(str(body_kr or "").strip())
        kr_text = str(body_kr or "").strip()

        def _measure(body_scale: float, collapse_nl: bool) -> dict[str, Any]:
            bf, rf, kf = self._get_scaled_body_fonts(body_scale)
            lg = max(1, int(round(3 * scale * body_scale)))
            w_jp = self._wrap_segments(body_segments, inner_w, bf, rf, collapse_newlines=collapse_nl)
            jp_hs = [self._measure_ruby_line_height(ln, bf, rf, line_gap=lg) for ln in w_jp]
            jp_h = sum(jp_hs)
            if show_kr:
                kr_gap = max(3, int(round(8 * scale * body_scale)))
                w_kr = self._wrap_plain_text(kr_text, inner_w, kf, collapse_newlines=True)
                kr_ls = int(kf.metrics("linespace"))
                kr_h = len(w_kr) * kr_ls
            else:
                kr_gap = 0
                w_kr = []
                kr_ls = 0
                kr_h = 0
            total_h = jp_h + (kr_gap + kr_h if w_kr else 0)
            return {
                "bf": bf,
                "rf": rf,
                "kf": kf,
                "lg": lg,
                "w_jp": w_jp,
                "jp_hs": jp_hs,
                "w_kr": w_kr,
                "kr_gap": kr_gap,
                "kr_ls": kr_ls,
                "total_h": total_h,
            }

        # Pass 1: native configured size inside standard box height (zero expansion)
        m0 = _measure(1.0, False)
        if m0["total_h"] <= normal_avail_h:
            return m0

        # Pass 2: gentle shrink / newline reflow inside standard box height (no vertical shift!)
        for sc, cnl in ((0.92, False), (0.84, False), (0.84, True), (0.76, True)):
            mc = _measure(sc, cnl)
            if mc["total_h"] <= normal_avail_h:
                return mc

        # Pass 3: allow smooth upward card expansion up to `max_avail_h` (no truncation!)
        last_m = m0
        for sc, cnl in ((0.84, False), (0.78, True), (0.70, True), (0.62, True), (0.56, True)):
            mc = _measure(sc, cnl)
            last_m = mc
            if mc["total_h"] <= max_avail_h:
                return mc

        # Pass 4: extreme pathological text (e.g. 200+ chars) -> strictly clamp & ellipsize inside `max_avail_h`
        bf, rf, kf = last_m["bf"], last_m["rf"], last_m["kf"]
        w_jp = list(last_m["w_jp"])
        jp_hs = list(last_m["jp_hs"])
        w_kr = list(last_m["w_kr"])
        kr_gap = int(last_m["kr_gap"])
        kr_ls = int(last_m["kr_ls"])

        if show_kr and w_kr:
            # Reserve at least 1-2 lines for KR while giving JP ~62% of max_avail_h
            min_kr_lines = min(len(w_kr), max(1, min(2, int((max_avail_h * 0.35) // max(1, kr_ls)))))
            jp_budget = max(jp_hs[0] if jp_hs else 20, max_avail_h - kr_gap - min_kr_lines * kr_ls)
        else:
            jp_budget = max_avail_h

        kept_jp: list[list[tuple[RubySegment, int, int, int]]] = []
        kept_jp_hs: list[float] = []
        used_jp = 0.0
        jp_clipped = False
        for ln, lh in zip(w_jp, jp_hs):
            if kept_jp and used_jp + lh > jp_budget:
                jp_clipped = True
                break
            kept_jp.append(ln)
            kept_jp_hs.append(lh)
            used_jp += lh
        if jp_clipped and kept_jp:
            kept_jp[-1] = self._ellipsize_ruby_line(kept_jp[-1], inner_w, bf, rf)

        kept_kr: list[str] = []
        if show_kr and w_kr:
            kr_rem = max_avail_h - used_jp - kr_gap
            max_kr_n = max(1, int(kr_rem // max(1, kr_ls))) if kr_rem >= kr_ls else 0
            if max_kr_n > 0:
                kept_kr = w_kr[:max_kr_n]
                if len(w_kr) > max_kr_n:
                    kept_kr[-1] = self._ellipsize_plain_line(kept_kr[-1], inner_w, kf)

        total_h = used_jp + ((kr_gap + len(kept_kr) * kr_ls) if kept_kr else 0)
        return {
            "bf": bf,
            "rf": rf,
            "kf": kf,
            "lg": last_m["lg"],
            "w_jp": kept_jp,
            "jp_hs": kept_jp_hs,
            "w_kr": kept_kr,
            "kr_gap": kr_gap if kept_kr else 0,
            "kr_ls": kr_ls,
            "total_h": min(float(max_avail_h), total_h),
        }

    def _fit_selection_layout(
        self,
        *,
        choice_rows: list[tuple[str, list[RubySegment]]],
        choice_kr_rows: list[str],
        inner_w: int,
        num_w: int,
        normal_avail_h: int,
        max_avail_h: int,
        scale: float,
    ) -> dict[str, Any]:
        """Measure and fit 1..4+ choice rows with exact multi-line KR heights (zero overlap/overflow)."""
        show_kr = self._display_mode == DISPLAY_MODE_JP_RUBY_KO
        text_w = max(160, inner_w - num_w - int(round(8 * scale)))

        def _measure(body_scale: float) -> dict[str, Any]:
            bf, rf, kf = self._get_scaled_body_fonts(body_scale)
            lg = max(1, int(round(2 * scale * body_scale)))
            row_gap = max(3, int(round(6 * scale * body_scale)))
            kr_ls = int(kf.metrics("linespace"))
            rows: list[dict[str, Any]] = []
            total_h = 0.0
            for idx, (_tag, segs) in enumerate(choice_rows):
                w_jp = self._wrap_segments(segs, text_w, bf, rf, collapse_newlines=True)
                jp_hs = [self._measure_ruby_line_height(ln, bf, rf, line_gap=lg) for ln in w_jp]
                jp_h = sum(jp_hs)
                kr_lines: list[str] = []
                if show_kr and idx < len(choice_kr_rows) and str(choice_kr_rows[idx] or "").strip():
                    kr_lines = self._wrap_plain_text(choice_kr_rows[idx], text_w, kf, collapse_newlines=True)
                kr_h = len(kr_lines) * kr_ls
                row_h = jp_h + kr_h
                rows.append({"idx": idx, "w_jp": w_jp, "jp_hs": jp_hs, "jp_h": jp_h, "kr_lines": kr_lines, "kr_h": kr_h, "row_h": row_h})
                total_h += row_h + (row_gap if idx < len(choice_rows) - 1 else 0)
            return {"bf": bf, "rf": rf, "kf": kf, "lg": lg, "row_gap": row_gap, "kr_ls": kr_ls, "rows": rows, "total_h": total_h}

        for sc in (1.0, 0.90, 0.82):
            m = _measure(sc)
            if m["total_h"] <= normal_avail_h:
                return m

        last_m = _measure(0.86)
        for sc in (0.86, 0.78, 0.70, 0.62, 0.56):
            m = _measure(sc)
            last_m = m
            if m["total_h"] <= max_avail_h:
                return m

        # Pathological 4+ mega-long choices: trim per-choice lines cleanly inside `max_avail_h`
        bf, rf, kf = last_m["bf"], last_m["rf"], last_m["kf"]
        row_gap = int(last_m["row_gap"])
        kr_ls = int(last_m["kr_ls"])
        n_rows = max(1, len(last_m["rows"]))
        per_row_budget = max(24.0, (max_avail_h - row_gap * (n_rows - 1)) / float(n_rows))

        trimmed_rows: list[dict[str, Any]] = []
        total_h = 0.0
        for r_i, row in enumerate(last_m["rows"]):
            w_jp = list(row["w_jp"])
            jp_hs = list(row["jp_hs"])
            kr_lines = list(row["kr_lines"])
            reserve_kr = kr_ls if kr_lines else 0
            jp_lim = max(jp_hs[0] if jp_hs else 18.0, per_row_budget - reserve_kr)
            k_jp: list[list[tuple[RubySegment, int, int, int]]] = []
            k_jphs: list[float] = []
            u_jp = 0.0
            clipped_jp = False
            for ln, lh in zip(w_jp, jp_hs):
                if k_jp and u_jp + lh > jp_lim:
                    clipped_jp = True
                    break
                k_jp.append(ln)
                k_jphs.append(lh)
                u_jp += lh
            if clipped_jp and k_jp:
                k_jp[-1] = self._ellipsize_ruby_line(k_jp[-1], text_w, bf, rf)

            k_kr: list[str] = []
            if kr_lines:
                rem_kr = per_row_budget - u_jp
                max_kn = max(1, int(rem_kr // max(1, kr_ls))) if rem_kr >= kr_ls * 0.8 else 0
                if max_kn > 0:
                    k_kr = kr_lines[:max_kn]
                    if len(kr_lines) > max_kn:
                        k_kr[-1] = self._ellipsize_plain_line(k_kr[-1], text_w, kf)

            r_h = u_jp + len(k_kr) * kr_ls
            trimmed_rows.append({"idx": row["idx"], "w_jp": k_jp, "jp_hs": k_jphs, "jp_h": u_jp, "kr_lines": k_kr, "kr_h": len(k_kr) * kr_ls, "row_h": r_h})
            total_h += r_h + (row_gap if r_i < n_rows - 1 else 0)

        last_m["rows"] = trimmed_rows
        last_m["total_h"] = min(float(max_avail_h), total_h)
        return last_m

    def _draw_status_pill(
        self,
        canvas: tk.Canvas,
        *,
        status_str: str,
        status_col: str,
        width: int,
        st_y2: int,
        scale: float,
    ) -> int:
        """Draw top-right status pill; returns total pill width (0 if empty)."""
        assert self._status_font is not None
        if not status_str:
            return 0
        max_pill_w = int(width * 0.48)
        pad_inner = int(round(20 * scale))
        disp_str = status_str
        if int(self._status_font.measure(disp_str)) + pad_inner > max_pill_w:
            disp_str = self._ellipsize_plain_line(disp_str, max(60, max_pill_w - pad_inner), self._status_font)
        st_w = min(max_pill_w, int(self._status_font.measure(disp_str)) + pad_inner)
        st_h = int(self._status_font.metrics("linespace")) + int(round(8 * scale))
        st_x2 = width - 4
        st_x1 = max(2, st_x2 - st_w)
        st_y1 = max(4, st_y2 - st_h)
        _draw_rounded_rect(canvas, st_x1, st_y1, st_x2, st_y2, 8 * scale, fill="#162030", outline="#324663", width=1)
        canvas.create_text(
            (st_x1 + st_x2) / 2.0,
            (st_y1 + st_y2) / 2.0,
            text=disp_str,
            font=self._status_font,
            fill=status_col,
            anchor="center",
        )
        return st_w

    def _redraw_transparent_below_native(
        self,
        *,
        canvas: tk.Canvas,
        content: OverlayContent,
        vw: int,
        vh: int,
        base_x: int,
        base_y: int,
        width: int,
        base_h: int,
        scale: float,
    ) -> None:
        """
        Box-free pure-transparent chromakey layout (`DISPLAY_MODE_JP_BELOW_NATIVE`):
          - ZERO opaque or translucent cover boxes over character art or Memorial Lobby L2D!
          - Crisp 8-direction dark-outlined Japanese + yomigana floating directly below
            Steam Blue Archive's native Korean text (`y=88.5%..99.0%`, `x=9.5%..88.5%`).
          - Never displays Korean translation; keeps `Space ▼` (`x=89.5%..95.5%`) 100% unobstructed.
        """
        pad_x = max(5, int(round(8 * scale)))
        pad_top = max(3, int(round(4 * scale)))
        pad_bot = max(3, int(round(4 * scale)))
        inner_w = max(200, width - pad_x * 2)
        thick = scale >= 1.15

        normal_avail_h = max(36, base_h - pad_top - pad_bot)

        if content.kind == "selection" and content.choice_rows:
            # Compact bottom-strip choices (max 22% vh = strictly below game's center choice buttons!)
            max_final_h = max(base_h, int(round(vh * 0.22)))
            max_avail_h = max(normal_avail_h, max_final_h - pad_top - pad_bot)
            num_w = int(round(24 * scale))
            sel_layout = self._fit_selection_layout(
                choice_rows=content.choice_rows,
                choice_kr_rows=[],
                inner_w=inner_w,
                num_w=num_w,
                normal_avail_h=normal_avail_h,
                max_avail_h=max_avail_h,
                scale=scale,
            )
            needed_h = int(round(sel_layout["total_h"]))
            final_h = max(base_h, min(max_final_h, pad_top + needed_h + pad_bot))

            # Vertically center choices when they fit neatly inside `final_h`, otherwise start at `pad_top`
            cur_y = float(pad_top + max(0, (final_h - pad_top - pad_bot - needed_h) // 2))
            row_gap = int(sel_layout["row_gap"])
            for r_i, row in enumerate(sel_layout["rows"]):
                row_start_y = cur_y
                for wln in row["w_jp"]:
                    lh, _lw = self._draw_ruby_line(
                        canvas,
                        wln,
                        x0=pad_x + num_w,
                        y_top=cur_y,
                        base_font=sel_layout["bf"],
                        ruby_font=sel_layout["rf"],
                        base_color="#FEF3C7",
                        ruby_color="#FDE68A",
                        line_gap=sel_layout["lg"],
                        outline_mode=True,
                        thick_outline=thick,
                    )
                    cur_y += lh
                self._draw_outlined_text(
                    canvas,
                    pad_x + num_w * 0.38,
                    (row_start_y + cur_y) / 2.0,
                    text=f"{row['idx'] + 1}.",
                    font=sel_layout["kf"],
                    fill="#FBBF24",
                    anchor="center",
                    thick=False,
                )
                if r_i < len(sel_layout["rows"]) - 1:
                    cur_y += row_gap
        else:
            # Dialogue, Narration, or Memorial Lobby:
            # Keep strictly below 2-line native Korean (`<= 89.5% vh`):
            # base box is `89.8%..99.6%`, cap upward expansion at `10.2% vh` (`win_y >= 89.4%`, ink_y >= `89.6%` -> 0px overlap!)
            max_final_h = max(base_h, int(round(vh * 0.102)))
            max_avail_h = max(normal_avail_h, max_final_h - pad_top - pad_bot)
            text_layout = self._fit_text_block_layout(
                body_segments=content.body_segments,
                body_kr="",
                inner_w=inner_w,
                normal_avail_h=normal_avail_h,
                max_avail_h=max_avail_h,
                scale=scale,
            )
            needed_h = int(round(text_layout["total_h"]))
            final_h = max(base_h, min(max_final_h, pad_top + needed_h + pad_bot))

            if content.kind == "memorial":
                base_col, ruby_col = "#FFFFFF", "#FBCFE8"
            elif content.kind == "narration":
                base_col, ruby_col = "#F1F5F9", "#BAE6FD"
            else:
                base_col, ruby_col = "#FFFFFF", "#7DD3FC"

            cur_y = float(pad_top + max(0, (final_h - pad_top - pad_bot - needed_h) // 2))
            for wln in text_layout["w_jp"]:
                line_w = sum(sw for _, sw, _, _ in wln)
                # Center Memorial Lobby lines under game's centered `#st;` text; left-align dialogue/narration under KR
                if content.kind == "memorial":
                    x_line = float(max(pad_x, int((width - line_w) // 2)))
                else:
                    x_line = float(pad_x)
                lh, _lw = self._draw_ruby_line(
                    canvas,
                    wln,
                    x0=x_line,
                    y_top=cur_y,
                    base_font=text_layout["bf"],
                    ruby_font=text_layout["rf"],
                    base_color=base_col,
                    ruby_color=ruby_col,
                    line_gap=text_layout["lg"],
                    outline_mode=True,
                    thick_outline=thick,
                )
                cur_y += lh

        # Only when click-through is explicitly unlocked for dragging, draw a 0-fill dashed guide (still ZERO cover box!)
        if not self._click_through:
            canvas.create_rectangle(
                1,
                1,
                width - 2,
                final_h - 2,
                fill="",
                outline="#F59E0B",
                width=1,
                dash=(4, 4),
            )
            assert self._status_font is not None
            self._draw_outlined_text(
                canvas,
                width - pad_x,
                3,
                text="🔓 ドラッグ移動可",
                font=self._status_font,
                fill="#FBBF24",
                anchor="ne",
                thick=False,
            )

        expand_dy = max(0, final_h - base_h)
        self._last_expand_dy = expand_dy
        x = base_x + int(round(vw * self._offset_x))
        y = base_y + int(round(vh * self._offset_y)) - expand_dy

        prev_size = self._last_size
        canvas.configure(width=width, height=final_h)
        self._last_size = (width, final_h)
        assert self._win is not None
        self._win.geometry(f"{width}x{final_h}+{x}+{y}")
        if self._visible and (width, final_h) != prev_size:
            self._win.update_idletasks()
            self._apply_win32_flags()

    def _redraw_canvas(self) -> None:
        if self._win is None or self._canvas is None or self._content is None:
            return
        self._ensure_fonts_for_scale()
        assert self._base_font is not None and self._ruby_font is not None
        assert self._kr_font is not None and self._speaker_font is not None
        assert self._speaker_ruby_font is not None and self._club_font is not None
        assert self._club_ruby_font is not None and self._status_font is not None

        canvas = self._canvas
        content = self._content
        _vl, _vt, vw, vh = self._viewport_dims()
        base_x, base_y, width, base_h = self._compute_base_box()

        scale = max(0.62, min(1.45, vh / 1080.0))
        canvas.delete("all")

        if self._display_mode == DISPLAY_MODE_JP_BELOW_NATIVE:
            self._redraw_transparent_below_native(
                canvas=canvas,
                content=content,
                vw=vw,
                vh=vh,
                base_x=base_x,
                base_y=base_y,
                width=width,
                base_h=base_h,
                scale=scale,
            )
            return

        pad_x = int(round(22 * scale))
        inner_w = max(220, width - pad_x * 2)
        border_col = "#F59E0B" if not self._click_through else "#4A5E7D"
        card_fill = "#182233"

        # Status badge text & color
        lock_icon = "" if self._click_through else "🔓 ドラッグ可 · "
        use_override = bool(self._status_text)
        status_str = f"{lock_icon}{self._status_text if use_override else content.badge_text}".strip()
        status_col = (self._status_color if (use_override and self._status_color) else content.badge_color) or "#38BDF8"
        st_h_est = int(self._status_font.metrics("linespace")) + int(round(8 * scale))

        card_pad_top = int(round(12 * scale))
        card_pad_bot = int(round(12 * scale))
        bot_margin = int(round(4 * scale))

        if content.kind == "memorial":
            # Place status pill cleanly ABOVE the memorial card so JP text gets full width with zero collision!
            mem_top = max(st_h_est + int(round(8 * scale)), int(round(base_h * 0.20)))
            normal_avail_h = max(44, (base_h - bot_margin) - mem_top - card_pad_top - card_pad_bot)
            max_final_h = max(base_h, int(round(vh * 0.44)))
            max_avail_h = max(normal_avail_h, (max_final_h - bot_margin) - mem_top - card_pad_top - card_pad_bot)

            layout = self._fit_text_block_layout(
                body_segments=content.body_segments,
                body_kr=content.body_kr,
                inner_w=inner_w,
                normal_avail_h=normal_avail_h,
                max_avail_h=max_avail_h,
                scale=scale,
            )
            needed_h = int(round(layout["total_h"]))
            final_h = max(base_h, min(max_final_h, mem_top + card_pad_top + needed_h + card_pad_bot + bot_margin))
            card_bottom = final_h - bot_margin

            if status_str:
                self._draw_status_pill(
                    canvas,
                    status_str=status_str,
                    status_col=status_col,
                    width=width,
                    st_y2=mem_top - int(round(4 * scale)),
                    scale=scale,
                )

            _draw_rounded_rect(
                canvas,
                2,
                mem_top,
                width - 2,
                card_bottom,
                14 * scale,
                fill="#131B2A",
                outline="#6B4C7A" if self._click_through else "#F59E0B",
                width=1,
            )

            cur_y = float(mem_top + card_pad_top)
            for wln in layout["w_jp"]:
                lh, _lw = self._draw_ruby_line(
                    canvas,
                    wln,
                    x0=pad_x,
                    y_top=cur_y,
                    base_font=layout["bf"],
                    ruby_font=layout["rf"],
                    base_color="#FFFFFF",
                    ruby_color="#FBCFE8",
                    line_gap=layout["lg"],
                )
                cur_y += lh
            if layout["w_kr"]:
                cur_y += layout["kr_gap"]
                kr_ls = int(layout["kr_ls"])
                for kln in layout["w_kr"]:
                    canvas.create_text(pad_x + 1, cur_y + 1, text=kln, font=layout["kf"], fill="#050812", anchor="nw")
                    canvas.create_text(pad_x, cur_y, text=kln, font=layout["kf"], fill="#CBD5E1", anchor="nw")
                    cur_y += kr_ls
        else:
            # Divider Y aligns cleanly with Blue Archive's real horizontal divider (`y=78.3%` -> ~28.5% of base box height)
            divider_y = int(round(base_h * 0.285))
            card_top = divider_y + int(round(4 * scale))
            normal_avail_h = max(44, (base_h - bot_margin) - card_top - card_pad_top - card_pad_bot)

            # 1. Measure body/selection FIRST so card height is finalized BEFORE drawing the rounded card!
            if content.kind == "selection" and content.choice_rows:
                max_final_h = max(base_h, int(round(vh * 0.48)))
                max_avail_h = max(normal_avail_h, (max_final_h - bot_margin) - card_top - card_pad_top - card_pad_bot)
                num_w = int(round(28 * scale))
                sel_layout = self._fit_selection_layout(
                    choice_rows=content.choice_rows,
                    choice_kr_rows=content.choice_kr_rows,
                    inner_w=inner_w,
                    num_w=num_w,
                    normal_avail_h=normal_avail_h,
                    max_avail_h=max_avail_h,
                    scale=scale,
                )
                needed_h = int(round(sel_layout["total_h"]))
                final_h = max(base_h, min(max_final_h, card_top + card_pad_top + needed_h + card_pad_bot + bot_margin))
                text_layout = None
            else:
                max_final_h = max(base_h, int(round(vh * 0.44)))
                max_avail_h = max(normal_avail_h, (max_final_h - bot_margin) - card_top - card_pad_top - card_pad_bot)
                text_layout = self._fit_text_block_layout(
                    body_segments=content.body_segments,
                    body_kr=content.body_kr,
                    inner_w=inner_w,
                    normal_avail_h=normal_avail_h,
                    max_avail_h=max_avail_h,
                    scale=scale,
                )
                needed_h = int(round(text_layout["total_h"]))
                final_h = max(base_h, min(max_final_h, card_top + card_pad_top + needed_h + card_pad_bot + bot_margin))
                sel_layout = None

            card_bottom = final_h - bot_margin

            # 2. Draw Status Pill first so we know its exact width and NEVER collide with Speaker Plate!
            st_w = self._draw_status_pill(
                canvas,
                status_str=status_str,
                status_col=status_col,
                width=width,
                st_y2=divider_y - int(round(4 * scale)),
                scale=scale,
            )

            # 3. Draw Top Speaker Plate (dialogue/selection only; narration leaves top transparent)
            if content.kind in ("dialogue", "selection"):
                spk_segs = content.speaker_segments or [RubySegment("選択肢", "")]
                max_plate_w = max(int(width * 0.34), width - (st_w + int(round(16 * scale)) if st_w else int(round(16 * scale))))
                max_plate_inner = max(120, max_plate_w - pad_x * 2)
                club_gap = int(round(14 * scale))

                # Auto-shrink speaker/club font gently if an ultra-long speaker + club overflows
                spk_f, spk_rf = self._speaker_font, self._speaker_ruby_font
                club_f, club_rf = self._club_font, self._club_ruby_font
                spk_base_sz = int(spk_f.cget("size"))
                club_base_sz = int(club_f.cget("size"))

                spk_line: list[tuple[RubySegment, int, int, int]] = []
                club_line: list[tuple[RubySegment, int, int, int]] = []
                spk_w = 0
                club_w = 0
                for hdr_sc in (1.0, 0.86, 0.74):
                    sf = self._get_font(self._jp_font_family, max(10, int(round(spk_base_sz * hdr_sc))), "bold")
                    srf = self._get_font(self._jp_font_family, max(7, int(round(spk_base_sz * hdr_sc * 0.44))), "bold")
                    cf = self._get_font(self._jp_font_family, max(9, int(round(club_base_sz * hdr_sc))), "bold")
                    crf = self._get_font(self._jp_font_family, max(7, int(round(club_base_sz * hdr_sc * 0.46))), "bold")
                    raw_spk = self._wrap_segments(spk_segs, 10000, sf, srf, collapse_newlines=True)[0]
                    raw_spk_w = sum(sw for _, sw, _, _ in raw_spk)
                    raw_club = (
                        self._wrap_segments(content.speaker_club_segments, 10000, cf, crf, collapse_newlines=True)[0]
                        if content.speaker_club_segments
                        else []
                    )
                    raw_club_w = sum(sw for _, sw, _, _ in raw_club)
                    tot_w = raw_spk_w + (club_gap + raw_club_w if raw_club else 0)
                    spk_f, spk_rf, club_f, club_rf = sf, srf, cf, crf
                    if tot_w <= max_plate_inner:
                        spk_line, spk_w = raw_spk, raw_spk_w
                        club_line, club_w = raw_club, raw_club_w
                        break
                else:
                    # Still exceeds `max_plate_inner` -> cleanly ellipsize within `max_plate_inner`
                    spk_budget = int(max_plate_inner * 0.65) if content.speaker_club_segments else max_plate_inner
                    spk_line, spk_w = self._truncate_ruby_single_line(spk_segs, spk_budget, spk_f, spk_rf)
                    rem_club = max_plate_inner - spk_w - club_gap
                    if content.speaker_club_segments and rem_club >= 48:
                        club_line, club_w = self._truncate_ruby_single_line(
                            content.speaker_club_segments, rem_club, club_f, club_rf
                        )
                    else:
                        club_line, club_w = [], 0

                plate_w = max(
                    min(int(width * 0.36), max_plate_w),
                    pad_x + spk_w + (club_gap + club_w if club_w else 0) + pad_x,
                )
                plate_w = min(plate_w, max_plate_w)
                plate_top = int(round(6 * scale))
                plate_bot = divider_y - int(round(2 * scale))
                _draw_rounded_rect(
                    canvas,
                    2,
                    plate_top,
                    plate_w,
                    plate_bot,
                    11 * scale,
                    fill="#1A2538",
                    outline=border_col if not self._click_through else "#334766",
                    width=1,
                )
                spk_has_ruby = any(s.reading for s, _, _, _ in spk_line)
                spk_ruby_h = int(spk_rf.metrics("linespace")) + 1 if spk_has_ruby else 1
                spk_base_h = int(spk_f.metrics("linespace"))
                baseline_y = plate_bot - int(round(10 * scale))
                spk_y = max(plate_top + 2, baseline_y - spk_base_h - spk_ruby_h)
                _sh, actual_sw = self._draw_ruby_line(
                    canvas,
                    spk_line,
                    x0=pad_x,
                    y_top=spk_y,
                    base_font=spk_f,
                    ruby_font=spk_rf,
                    base_color="#FFFFFF" if content.kind == "dialogue" else "#FBBF24",
                    ruby_color="#BAE6FD",
                )
                if club_line:
                    club_has_ruby = any(s.reading for s, _, _, _ in club_line)
                    club_ruby_h = int(club_rf.metrics("linespace")) + 1 if club_has_ruby else 1
                    club_base_h = int(club_f.metrics("linespace"))
                    club_y = max(plate_top + 2, baseline_y - club_base_h - club_ruby_h - int(round(2 * scale)))
                    self._draw_ruby_line(
                        canvas,
                        club_line,
                        x0=pad_x + actual_sw + club_gap,
                        y_top=club_y,
                        base_font=club_f,
                        ruby_font=club_rf,
                        base_color="#67B4E6",
                        ruby_color="#BAE6FD",
                    )

            # 4. Main Native-Style Rounded Dialogue Box Card (sized strictly to enclose ALL content!)
            _draw_rounded_rect(
                canvas,
                2,
                card_top,
                width - 2,
                card_bottom,
                14 * scale,
                fill=card_fill,
                outline=border_col,
                width=1,
            )

            cur_y = float(card_top + card_pad_top)

            if sel_layout is not None:
                num_w = int(round(28 * scale))
                row_gap = int(sel_layout["row_gap"])
                kr_ls = int(sel_layout["kr_ls"])
                for r_i, row in enumerate(sel_layout["rows"]):
                    row_start_y = cur_y
                    for wln in row["w_jp"]:
                        lh, _lw = self._draw_ruby_line(
                            canvas,
                            wln,
                            x0=pad_x + num_w,
                            y_top=cur_y,
                            base_font=sel_layout["bf"],
                            ruby_font=sel_layout["rf"],
                            base_color="#FEF3C7",
                            ruby_color="#FDE68A",
                            line_gap=sel_layout["lg"],
                        )
                        cur_y += lh
                    canvas.create_text(
                        pad_x + num_w * 0.38,
                        (row_start_y + cur_y) / 2.0,
                        text=f"{row['idx'] + 1}.",
                        font=sel_layout["kf"],
                        fill="#FBBF24",
                        anchor="center",
                    )
                    for kln in row["kr_lines"]:
                        canvas.create_text(pad_x + num_w + 1, cur_y + 1, text=kln, font=sel_layout["kf"], fill="#050812", anchor="nw")
                        canvas.create_text(pad_x + num_w, cur_y, text=kln, font=sel_layout["kf"], fill="#94A3B8", anchor="nw")
                        cur_y += kr_ls
                    if r_i < len(sel_layout["rows"]) - 1:
                        cur_y += row_gap
            elif text_layout is not None:
                body_col = "#FFFFFF" if content.kind == "dialogue" else "#E2E8F0"
                for wln in text_layout["w_jp"]:
                    lh, _lw = self._draw_ruby_line(
                        canvas,
                        wln,
                        x0=pad_x,
                        y_top=cur_y,
                        base_font=text_layout["bf"],
                        ruby_font=text_layout["rf"],
                        base_color=body_col,
                        ruby_color="#93C5FD",
                        line_gap=text_layout["lg"],
                    )
                    cur_y += lh
                if text_layout["w_kr"]:
                    cur_y += text_layout["kr_gap"]
                    kr_ls = int(text_layout["kr_ls"])
                    for kln in text_layout["w_kr"]:
                        canvas.create_text(pad_x + 1, cur_y + 1, text=kln, font=text_layout["kf"], fill="#050812", anchor="nw")
                        canvas.create_text(pad_x, cur_y, text=kln, font=text_layout["kf"], fill="#CBD5E1", anchor="nw")
                        cur_y += kr_ls

        # Anchor bottom cleanly so upward card expansion never shifts the bottom edge off the dialogue box!
        expand_dy = max(0, final_h - base_h)
        self._last_expand_dy = expand_dy
        x = base_x + int(round(vw * self._offset_x))
        y = base_y + int(round(vh * self._offset_y)) - expand_dy

        prev_size = self._last_size
        canvas.configure(width=width, height=final_h)
        self._last_size = (width, final_h)
        self._win.geometry(f"{width}x{final_h}+{x}+{y}")
        if self._visible and (width, final_h) != prev_size:
            self._win.update_idletasks()
            self._apply_win32_flags()
