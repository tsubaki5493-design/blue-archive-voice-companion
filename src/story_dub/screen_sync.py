"""
Automatic Blue Archive (Steam) Window Tracker & Persistent Windows.Media.Ocr Sync
---------------------------------------------------------------------------------
100% read-only & anti-cheat safe:
  - Never reads process memory, injects DLLs, or touches Steam files.
  - Detects `BlueArchive.exe` client area via Win32 APIs and captures ONLY the
    dialogue-box ROI into RAM (`BitBlt` from screen DC, automatically excluding our
    own `WDA_EXCLUDEFROMCAPTURE` Ruby overlay).
  - Runs a single hidden persistent PowerShell WinRT `Windows.Media.Ocr` worker
    (Korean language pack) returning line texts + bounding boxes in ~20-50ms per call.
  - Supports early-prefix matching during typewriter text reveal, automatic choice-menu
    detection, and graceful auto-hide when leaving story screens.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import queue
import re
import struct
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from src.story_dub.scenario_db import (
    MatchResult,
    SCOPE_FAVOR,
    ScenarioDatabase,
    ScenarioLine,
    normalize_kr_for_match,
)

# Win32 constants
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_CREATE_NO_WINDOW = 0x08000000

_BLUE_ARCHIVE_PROC_NAMES = frozenset({"bluearchive.exe"})
_BLUE_ARCHIVE_EXACT_TITLES = frozenset({"blue archive", "블루 아카이브", "ブルーアーカイブ"})

# Persistent PowerShell WinRT OCR worker script (reads base64 PNG lines, outputs JSON lines with bounding boxes)
_WINRT_OCR_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation.UniversalApiContract, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function AwaitOp($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$lang = [Windows.Globalization.Language]::new('ko')
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    [Console]::Out.WriteLine('ERROR:NO_OCR_ENGINE')
    [Console]::Out.Flush()
    exit 1
}

[Console]::Out.WriteLine('READY')
[Console]::Out.Flush()

while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line -eq 'EXIT') { break }
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $bytes = [Convert]::FromBase64String($line)
        $stream = $null
        $writer = $null
        $bitmap = $null
        try {
            $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
            $writer = [Windows.Storage.Streams.DataWriter]::new($stream)
            $writer.WriteBytes($bytes)
            $storeOp = $writer.StoreAsync()
            while ($storeOp.Status -eq 0) { Start-Sleep -Milliseconds 1 }
            $writer.DetachStream() | Out-Null
            $writer.Dispose()
            $writer = $null
            $stream.Seek(0)
            $decoder = AwaitOp ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = AwaitOp ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $h = [double]([Math]::Max(1, $bitmap.PixelHeight))
            $w = [double]([Math]::Max(1, $bitmap.PixelWidth))
            $ocrRes = AwaitOp ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $linesOut = @()
            foreach ($ln in $ocrRes.Lines) {
                $minY = 999999.0; $maxY = 0.0; $minX = 999999.0; $maxX = 0.0
                foreach ($wd in $ln.Words) {
                    $r = $wd.BoundingRect
                    if ($r.Y -lt $minY) { $minY = $r.Y }
                    if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
                    if ($r.X -lt $minX) { $minX = $r.X }
                    if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
                }
                if ($minY -gt 900000.0) { $minY = 0.0; $minX = 0.0 }
                $linesOut += @{
                    text = $ln.Text
                    top = [Math]::Round($minY / $h, 4)
                    bottom = [Math]::Round($maxY / $h, 4)
                    left = [Math]::Round($minX / $w, 4)
                    right = [Math]::Round($maxX / $w, 4)
                }
            }
            $payload = ConvertTo-Json -Compress -Depth 4 -InputObject @{
                text = $ocrRes.Text
                lines = $linesOut
            }
            [Console]::Out.WriteLine($payload)
            [Console]::Out.Flush()
        } finally {
            if ($null -ne $writer) { try { $writer.Dispose() } catch {} }
            if ($null -ne $bitmap) { try { $bitmap.Dispose() } catch {} }
            if ($null -ne $stream) { try { $stream.Dispose() } catch {} }
        }
    } catch {
        $errMsg = $_.Exception.Message
        $payload = ConvertTo-Json -Compress -InputObject @{ error = $errMsg; text = ''; lines = @() }
        [Console]::Out.WriteLine($payload)
        [Console]::Out.Flush()
    }
}
"""


@dataclass(frozen=True)
class GameRect:
    hwnd: int
    left: int
    top: int
    width: int
    height: int
    # Inner 16:9 content box (handles ultrawide letterbox / pillarbox cleanly)
    ui_left: int
    ui_top: int
    ui_width: int
    ui_height: int
    is_foreground: bool = True


@dataclass(frozen=True)
class OcrLineBox:
    text: str
    top: float
    bottom: float
    left: float
    right: float


@dataclass(frozen=True)
class OcrResult:
    full_text: str
    lines: tuple[OcrLineBox, ...]


# ---------------------------------------------------------------------------
# Pure-ctypes Win32 window finder & fast ROI RGB capture
# ---------------------------------------------------------------------------

if os.name == "nt":
    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.wintypes.LONG), ("y", ctypes.wintypes.LONG)]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.wintypes.DWORD),
            ("biWidth", ctypes.wintypes.LONG),
            ("biHeight", ctypes.wintypes.LONG),
            ("biPlanes", ctypes.wintypes.WORD),
            ("biBitCount", ctypes.wintypes.WORD),
            ("biCompression", ctypes.wintypes.DWORD),
            ("biSizeImage", ctypes.wintypes.DWORD),
            ("biXPelsPerMeter", ctypes.wintypes.LONG),
            ("biYPelsPerMeter", ctypes.wintypes.LONG),
            ("biClrUsed", ctypes.wintypes.DWORD),
            ("biClrImportant", ctypes.wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", _BITMAPINFOHEADER),
            ("bmiColors", ctypes.wintypes.DWORD * 3),
        ]


_WIN32_LOCK = threading.Lock()
_WIN32_HANDLES: tuple[Any, Any, Any] | None = None


def _get_win32() -> tuple[Any, Any, Any]:
    global _WIN32_HANDLES
    if _WIN32_HANDLES is not None:
        return _WIN32_HANDLES
    with _WIN32_LOCK:
        if _WIN32_HANDLES is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            g32 = ctypes.WinDLL("gdi32", use_last_error=True)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)

            u32.IsWindow.argtypes = [ctypes.c_void_p]
            u32.IsWindow.restype = ctypes.wintypes.BOOL
            u32.IsWindowVisible.argtypes = [ctypes.c_void_p]
            u32.IsWindowVisible.restype = ctypes.wintypes.BOOL
            u32.IsIconic.argtypes = [ctypes.c_void_p]
            u32.IsIconic.restype = ctypes.wintypes.BOOL
            u32.EnumWindows.argtypes = [ctypes.c_void_p, ctypes.wintypes.LPARAM]
            u32.EnumWindows.restype = ctypes.wintypes.BOOL
            u32.GetForegroundWindow.argtypes = []
            u32.GetForegroundWindow.restype = ctypes.c_void_p
            u32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.wintypes.RECT)]
            u32.GetWindowRect.restype = ctypes.wintypes.BOOL
            u32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
            u32.GetWindowTextLengthW.restype = ctypes.c_int
            u32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
            u32.GetWindowTextW.restype = ctypes.c_int
            u32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.wintypes.DWORD)]
            u32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD
            u32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.wintypes.RECT)]
            u32.GetClientRect.restype = ctypes.wintypes.BOOL
            u32.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.POINTER(_POINT)]
            u32.ClientToScreen.restype = ctypes.wintypes.BOOL
            u32.GetDC.argtypes = [ctypes.c_void_p]
            u32.GetDC.restype = ctypes.c_void_p
            u32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            u32.ReleaseDC.restype = ctypes.c_int

            k32.OpenProcess.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.wintypes.BOOL
            k32.QueryFullProcessImageNameW.argtypes = [
                ctypes.c_void_p,
                ctypes.wintypes.DWORD,
                ctypes.c_wchar_p,
                ctypes.POINTER(ctypes.wintypes.DWORD),
            ]
            k32.QueryFullProcessImageNameW.restype = ctypes.wintypes.BOOL

            g32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
            g32.CreateCompatibleDC.restype = ctypes.c_void_p
            g32.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            g32.CreateCompatibleBitmap.restype = ctypes.c_void_p
            g32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            g32.SelectObject.restype = ctypes.c_void_p
            g32.BitBlt.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.wintypes.DWORD,
            ]
            g32.BitBlt.restype = ctypes.wintypes.BOOL
            g32.GetDIBits.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.c_uint,
            ]
            g32.GetDIBits.restype = ctypes.c_int
            g32.CreateDIBSection.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.wintypes.DWORD,
            ]
            g32.CreateDIBSection.restype = ctypes.c_void_p
            g32.CreateFontW.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
                ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
                ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, ctypes.c_wchar_p,
            ]
            g32.CreateFontW.restype = ctypes.c_void_p
            g32.SetTextColor.argtypes = [ctypes.c_void_p, ctypes.wintypes.DWORD]
            g32.SetTextColor.restype = ctypes.wintypes.DWORD
            g32.SetBkMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            g32.SetBkMode.restype = ctypes.c_int
            g32.TextOutW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p, ctypes.c_int]
            g32.TextOutW.restype = ctypes.wintypes.BOOL
            g32.DeleteObject.argtypes = [ctypes.c_void_p]
            g32.DeleteObject.restype = ctypes.wintypes.BOOL
            g32.DeleteDC.argtypes = [ctypes.c_void_p]
            g32.DeleteDC.restype = ctypes.wintypes.BOOL

            _WIN32_HANDLES = (u32, g32, k32)
    return _WIN32_HANDLES


def _compute_16_9_ui_box(left: int, top: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Compute the inner 16:9 UI box inside a potentially ultrawide/tall game client area."""
    if width <= 0 or height <= 0:
        return left, top, width, height
    aspect = width / float(height)
    target = 16.0 / 9.0
    if aspect > target + 0.04:
        ui_w = max(1, int(round(height * target)))
        ui_l = left + (width - ui_w) // 2
        return ui_l, top, ui_w, height
    if aspect < target - 0.04:
        ui_h = max(1, int(round(width / target)))
        ui_t = top + (height - ui_h) // 2
        return left, ui_t, width, ui_h
    return left, top, width, height


def find_blue_archive_window() -> GameRect | None:
    """Locate the live visible `BlueArchive.exe` client rectangle on Windows."""
    if os.name != "nt":
        return None
    u32, _g32, k32 = _get_win32()
    fg_hwnd = int(u32.GetForegroundWindow() or 0)
    # List of `(priority_tuple, GameRect)` so `BlueArchive.exe` always beats title-only fallbacks
    found: list[tuple[tuple[int, int, int], GameRect]] = []

    enum_proc_t = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.c_void_p, ctypes.wintypes.LPARAM)

    def _cb(hwnd: Any, _lparam: Any) -> bool:
        try:
            if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
                return True
            pid = ctypes.wintypes.DWORD(0)
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc_name = ""
            if pid.value:
                hproc = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
                if hproc:
                    try:
                        buf = ctypes.create_unicode_buffer(512)
                        sz = ctypes.wintypes.DWORD(512)
                        if k32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(sz)):
                            proc_name = os.path.basename(buf.value).lower()
                    finally:
                        k32.CloseHandle(hproc)

            by_proc = proc_name in _BLUE_ARCHIVE_PROC_NAMES
            is_ba = by_proc
            # Only fall back to exact title match when process image could NOT be queried
            # (e.g. elevated game process), so Explorer/browser windows titled "Blue Archive" never hijack!
            if not is_ba and not proc_name:
                tlen = u32.GetWindowTextLengthW(hwnd)
                if 3 <= tlen <= 64:
                    tbuf = ctypes.create_unicode_buffer(tlen + 1)
                    u32.GetWindowTextW(hwnd, tbuf, tlen + 1)
                    tl = tbuf.value.strip().lower()
                    if tl in _BLUE_ARCHIVE_EXACT_TITLES:
                        is_ba = True
            if not is_ba:
                return True

            rc = ctypes.wintypes.RECT()
            if not u32.GetClientRect(hwnd, ctypes.byref(rc)):
                return True
            w = int(rc.right - rc.left)
            h = int(rc.bottom - rc.top)
            if w < 320 or h < 200:
                return True
            pt = _POINT(0, 0)
            if not u32.ClientToScreen(hwnd, ctypes.byref(pt)):
                return True
            ui_l, ui_t, ui_w, ui_h = _compute_16_9_ui_box(int(pt.x), int(pt.y), w, h)
            is_fg = int(hwnd) == fg_hwnd
            found.append(
                (
                    (1 if by_proc else 0, 1 if is_fg else 0, w * h),
                    GameRect(
                        hwnd=int(hwnd),
                        left=int(pt.x),
                        top=int(pt.y),
                        width=w,
                        height=h,
                        ui_left=ui_l,
                        ui_top=ui_t,
                        ui_width=ui_w,
                        ui_height=ui_h,
                        is_foreground=is_fg,
                    ),
                )
            )
            return True
        except Exception:
            return True

    cb_ref = enum_proc_t(_cb)
    u32.EnumWindows(cb_ref, 0)
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    return found[0][1]


def _is_roi_occluded_by_other_window(
    game_rect: GameRect,
    roi_l: int,
    roi_t: int,
    roi_w: int,
    roi_h: int,
) -> bool:
    """
    Strictly read-only check whether an unrelated foreground window (e.g. Alt-Tabbed
    Chrome/Discord) is covering >=70% of the game's dialogue ROI.
    Ignores our own process windows (overlay / MomoTalk control dialog).
    """
    if os.name != "nt" or roi_w <= 0 or roi_h <= 0:
        return False
    try:
        u32, _g32, _k32 = _get_win32()
        fg = u32.GetForegroundWindow()
        if not fg or int(fg) == int(game_rect.hwnd):
            return False
        if not u32.IsWindowVisible(fg) or u32.IsIconic(fg):
            return False
        pid = ctypes.wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
        if pid.value == os.getpid():
            return False
        rc = ctypes.wintypes.RECT()
        if not u32.GetWindowRect(fg, ctypes.byref(rc)):
            return False
        inter_l = max(roi_l, int(rc.left))
        inter_t = max(roi_t, int(rc.top))
        inter_r = min(roi_l + roi_w, int(rc.right))
        inter_b = min(roi_t + roi_h, int(rc.bottom))
        if inter_r <= inter_l or inter_b <= inter_t:
            return False
        inter_area = (inter_r - inter_l) * (inter_b - inter_t)
        return (inter_area / float(roi_w * roi_h)) >= 0.70
    except Exception:
        return False


def capture_screen_roi_bgr(left: int, top: int, width: int, height: int) -> np.ndarray | None:
    """Capture a screen rectangle into a `(H, W, 3)` uint8 BGR numpy array strictly in RAM."""
    if os.name != "nt" or width <= 4 or height <= 4:
        return None
    u32, g32, _k32 = _get_win32()
    hdc_screen = u32.GetDC(None)
    if not hdc_screen:
        return None
    hdc_mem = None
    hbm = None
    old_obj = None
    hgdi_err = ctypes.c_void_p(-1).value
    try:
        hdc_mem = g32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            return None
        hbm = g32.CreateCompatibleBitmap(hdc_screen, int(width), int(height))
        if not hbm:
            return None
        old_obj = g32.SelectObject(hdc_mem, hbm)
        if not old_obj or old_obj == hgdi_err:
            old_obj = None
            return None
        ok = g32.BitBlt(
            hdc_mem,
            0,
            0,
            int(width),
            int(height),
            hdc_screen,
            int(left),
            int(top),
            _SRCCOPY,
        )
        # Per Microsoft Win32 docs, `hbm` must NOT be selected into a DC when calling `GetDIBits`.
        g32.SelectObject(hdc_mem, old_obj)
        old_obj = None
        if not ok:
            return None

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = int(width)
        bmi.bmiHeader.biHeight = -int(height)  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        buf = np.empty((int(height), int(width), 4), dtype=np.uint8)
        got = g32.GetDIBits(
            hdc_mem,
            hbm,
            0,
            int(height),
            buf.ctypes.data,
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
        )
        if got <= 0:
            return None
        return np.ascontiguousarray(buf[:, :, :3])
    finally:
        if old_obj and hdc_mem:
            try:
                g32.SelectObject(hdc_mem, old_obj)
            except Exception:
                pass
        if hbm:
            try:
                g32.DeleteObject(hbm)
            except Exception:
                pass
        if hdc_mem:
            try:
                g32.DeleteDC(hdc_mem)
            except Exception:
                pass
        try:
            u32.ReleaseDC(None, hdc_screen)
        except Exception:
            pass


def encode_gray_png(gray_u8: np.ndarray) -> bytes:
    """Fast zero-dependency 8-bit grayscale PNG encoder from a 2D `uint8` numpy array."""
    arr = np.ascontiguousarray(gray_u8, dtype=np.uint8)
    h, w = arr.shape
    # Prepend filter byte 0x00 to every scanline
    rows = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr])
    idat = zlib.compress(rows.tobytes(), level=1)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def preprocess_dialogue_roi_for_ocr(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Enhance Blue Archive's dark translucent dialogue box with crisp white text for OCR:
      - Inverts bright white text to dark ink on clean white paper.
      - Upscales small windows (<960px wide) 2x via fast nearest-neighbor/block repeat.
    Also returns `looks_like_dialogue_box` heuristic (dark lower backdrop + crisp bright pixels).
    """
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r

    # Heuristic: BA dialogue box has dark backdrop (median < 115) and crisp bright text (> 180).
    # Keep bright_ratio floor low (0.0004) so ultra-short 1-char replies like "음?" / "냠." always pass,
    # and upper bound generous (0.46) so bright snow/sky scenes behind the translucent box still pass!
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    sat = max_ch - min_ch
    text_luma = np.maximum(luma, 0.85 * max_ch)

    dark_ratio = float(np.mean(luma < 115.0))
    bright_ratio = float(np.mean(text_luma > 180.0))
    looks_like_box = (dark_ratio >= 0.40) and (0.0004 <= bright_ratio <= 0.46)

    # Smooth contrast map: bright white AND colored dialogue glyphs (`[FF6666]` red, `[56cd7b]` green,
    # cyan speaker labels) become crisp dark ink, while dark backdrop -> 255 (white paper).
    text_strength = np.clip((text_luma - 135.0) * 2.4, 0.0, 255.0)
    color_penalty = np.clip((sat - 115.0) * 0.75, 0.0, 95.0)
    ink = np.clip(text_strength - color_penalty, 0.0, 255.0)
    inverted = (255.0 - ink).astype(np.uint8)

    # Upscale small captures for crisp Korean character recognition
    h, w = inverted.shape
    if w < 850 and h < 300:
        inverted = np.repeat(np.repeat(inverted, 2, axis=0), 2, axis=1)
    return inverted, looks_like_box


def preprocess_choice_roi_for_ocr(bgr: np.ndarray) -> np.ndarray:
    """Enhance Blue Archive's light-gray/white choice buttons with dark text for OCR."""
    luma = (
        0.114 * bgr[:, :, 0].astype(np.float32)
        + 0.587 * bgr[:, :, 1].astype(np.float32)
        + 0.299 * bgr[:, :, 2].astype(np.float32)
    )
    gray = np.clip((luma - 40.0) * 1.35, 0.0, 255.0).astype(np.uint8)
    h, w = gray.shape
    if w < 700:
        gray = np.repeat(np.repeat(gray, 2, axis=0), 2, axis=1)
    return gray


def preprocess_memorial_roi_for_ocr(bgr: np.ndarray) -> np.ndarray:
    """
    Extract crisp white `#st;` / `#stm;` / `#str;` subtitles rendered directly over
    bright or pastel Memorial Lobby L2D art using a smooth anti-aliased contrast ramp
    (avoiding harsh binary erosion of thin Korean strokes).
    """
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    sat = max_ch - min_ch
    # Smooth white-text ramp: crisp white/off-white glyphs (`luma >= 195`, low saturation) -> dark ink;
    # colored pastel/warm L2D art (`sat > 42` or darker pixels) -> clean white paper.
    white_strength = np.clip((luma - 195.0) * 4.5, 0.0, 255.0)
    sat_penalty = np.clip((sat - 34.0) * 6.0, 0.0, 255.0)
    ink = np.clip(white_strength - sat_penalty, 0.0, 255.0)
    out = (255.0 - ink).astype(np.uint8)
    h, w = out.shape
    if w < 850 and h < 300:
        out = np.repeat(np.repeat(out, 2, axis=0), 2, axis=1)
    return out


_ANCHOR_CACHE_LOCK = threading.Lock()
_ANCHOR_CACHE: dict[tuple[int, str], np.ndarray] = {}
_SHORT_ANCHOR_TEXT = "아카이브"


def _render_kr_anchor_gray(fsize: int, text: str = _SHORT_ANCHOR_TEXT) -> np.ndarray | None:
    """Render and cache a crisp dark-ink-on-white Korean anchor word via pure Win32 GDI (zero leaks)."""
    if os.name != "nt":
        return None
    fsize = max(20, min(52, int(fsize)))
    key = (fsize, text)
    with _ANCHOR_CACHE_LOCK:
        cached = _ANCHOR_CACHE.get(key)
        if cached is not None:
            return cached
    _u32, g32, _k32 = _get_win32()
    w = max(120, int(fsize * len(text) * 1.3))
    h = fsize + 24
    hdc = g32.CreateCompatibleDC(None)
    if not hdc:
        return None
    hbm = None
    old_bm = None
    hf = None
    old_f = None
    try:
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB
        bits = ctypes.c_void_p()
        hbm = g32.CreateDIBSection(hdc, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
        if not hbm or not bits.value:
            return None
        old_bm = g32.SelectObject(hdc, hbm)
        buf = np.ctypeslib.as_array((ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)).reshape(h, w, 4)
        buf[:, :, :] = 255
        g32.SetBkMode(hdc, 1)  # TRANSPARENT
        hf = g32.CreateFontW(-fsize, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 4, 0, "Malgun Gothic")
        if not hf:
            return None
        old_f = g32.SelectObject(hdc, hf)
        g32.SetTextColor(hdc, 0x000A0A0A)  # dark ink
        g32.TextOutW(hdc, 6, 6, text, len(text))
        gray = buf[:, :, 0].copy()
    except Exception:
        return None
    finally:
        if old_f and hdc:
            try:
                g32.SelectObject(hdc, old_f)
            except Exception:
                pass
        if hf:
            try:
                g32.DeleteObject(hf)
            except Exception:
                pass
        if old_bm and hdc:
            try:
                g32.SelectObject(hdc, old_bm)
            except Exception:
                pass
        if hbm:
            try:
                g32.DeleteObject(hbm)
            except Exception:
                pass
        try:
            g32.DeleteDC(hdc)
        except Exception:
            pass

    ys, xs = np.where(gray < 220)
    if ys.size == 0:
        return None
    strip = np.ascontiguousarray(gray[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1])
    with _ANCHOR_CACHE_LOCK:
        if len(_ANCHOR_CACHE) >= 32:
            _ANCHOR_CACHE.clear()
        _ANCHOR_CACHE[key] = strip
    return strip


def build_short_body_rescue_gray(bgr: np.ndarray) -> tuple[np.ndarray | None, int]:
    """
    Build an anchored tight-cropped grayscale image for 1-4 character Korean dialogue lines
    that `Windows.Media.Ocr` otherwise drops on wide 16:9 ROIs (`뭘요.`, `후우…….`, `음?`,
    `냠.`, `어?`, `앗!`, `응!`, `후훗.`, `예?`, `……어.`).

    Returns `(anchored_gray_u8_or_None, body_ink_width_px)`:
      - `body_ink_width_px == 0` means the body band (`y >= 28%`) has no visible text ink.
      - Prepends a height-matched Korean anchor word (`아카이브`) to the left of the body
        glyph crop (after skipping leading low-height ellipsis dots like `……` so the
        Hangul glyph sits immediately adjacent to the anchor for WinRT line detection).
    """
    h, w = bgr.shape[:2]
    if h < 20 or w < 40:
        return (None, 0)
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    sat = max_ch - min_ch
    text_luma = np.maximum(luma, 0.85 * max_ch)
    # Align with `preprocess_dialogue_roi_for_ocr` while lifting the white-paper floor so bright
    # translucent daytime/snow/beach patches (`luma <= 162` or saturated art) map cleanly to 255
    # while keeping smooth anti-aliased strokes for real white & colored dialogue text.
    text_strength = np.clip((text_luma - 162.0) * 3.0, 0.0, 255.0)
    color_penalty = np.clip((sat - 75.0) * 0.70, 0.0, 105.0)
    ink = np.clip(text_strength - color_penalty, 0.0, 255.0)
    soft_inv = (255.0 - ink).astype(np.uint8)
    # Snap faint background glare (`>= 230`) to pure white so pasted crops have zero gray seam on the anchor canvas
    soft_inv[soft_inv >= 230] = 255

    y0_band = int(h * 0.31)
    body = soft_inv[y0_band:, :].copy()
    bh, bw = body.shape
    # Mask out bottom-right corner (`Space ▼` / bouncing arrow) so it never inflates crop width
    body[int(bh * 0.72) :, int(bw * 0.88) :] = 255
    # Mask out any wide thin horizontal UI divider bar under the speaker name in the top 22% of the band
    top_rule_h = max(1, int(bh * 0.22))
    rule_rows = (body[:top_rule_h] < 210).mean(axis=1) > 0.42
    if rule_rows.any():
        body[:top_rule_h][rule_rows, :] = 255

    ys, xs = np.where(body < 145)
    if ys.size < 8:
        return (None, 0)
    y_min = max(0, int(ys.min()) - 3)
    y_max = min(bh, int(ys.max()) + 4)
    x_min = max(0, int(xs.min()) - 3)
    x_max = min(bw, int(xs.max()) + 4)
    crop = body[y_min:y_max, x_min:x_max]
    ch, cw = crop.shape
    # Only run short-line anchored rescue on single-line narrow text crops
    if ch > max(110, int(bh * 0.62)) or cw > max(560, int(bw * 0.45)):
        return (None, cw)

    # Skip leading low-height ellipsis dot columns (`……` before `어.`/`응?`/`흑.`) so the tall
    # Hangul glyph sits right next to the Korean anchor word and activates WinRT OCR cleanly!
    ink_mask = crop < 145
    col_has = ink_mask.any(axis=0)
    if col_has.any():
        tall_start = None
        min_tall = max(8, int(ch * 0.42))
        for cx in range(cw):
            if col_has[cx]:
                cys = np.flatnonzero(ink_mask[:, cx])
                if int(cys[-1] - cys[0] + 1) >= min_tall:
                    tall_start = cx
                    break
        if tall_start is not None and tall_start > 12:
            crop = crop[:, max(0, tall_start - 3) :]
            ch, cw = crop.shape

    fsize = max(28, min(48, int(round(ch * 1.28))))
    pre = _render_kr_anchor_gray(fsize, _SHORT_ANCHOR_TEXT)
    if pre is None:
        return (None, cw)
    gap = max(18, fsize // 2)
    out_h = max(ch, pre.shape[0])
    pad_y, pad_x = 34, 34
    total_w = pad_x * 2 + pre.shape[1] + gap + cw
    canvas = np.full((out_h + pad_y * 2, total_w), 255, dtype=np.uint8)
    y1 = pad_y + (out_h - pre.shape[0]) // 2
    canvas[y1 : y1 + pre.shape[0], pad_x : pad_x + pre.shape[1]] = pre
    y2 = pad_y + (out_h - ch) // 2
    x2 = pad_x + pre.shape[1] + gap
    canvas[y2 : y2 + ch, x2 : x2 + cw] = crop
    return (canvas, cw)


def extract_anchored_short_body(raw_ocr_text: str) -> str:
    """Strip the prepended `_SHORT_ANCHOR_TEXT` (`아카이브`) anchor from rescued short-body OCR."""
    s = str(raw_ocr_text or "").strip()
    if not s:
        return ""
    for pfx in (_SHORT_ANCHOR_TEXT, "아카이", "카이브"):
        idx = s.find(pfx)
        if idx >= 0:
            return s[idx + len(pfx) :].strip()
    return ""


def make_fast_thumb(bgr: np.ndarray, tw: int = 48, th: int = 16) -> np.ndarray:
    """
    Build a text-aware block max-pooled brightness grid (`th x tw`, float32).
    Unlike sparse 1-pixel point sampling (which easily skips 2px Korean strokes on
    short 1-line replies), block max-pooling guarantees that even a 1-character change
    like '음?' or '냠.' creates a strong, unmissable diff signal!
    """
    h, w = bgr.shape[:2]
    luma = (
        0.114 * bgr[:, :, 0].astype(np.float32)
        + 0.587 * bgr[:, :, 1].astype(np.float32)
        + 0.299 * bgr[:, :, 2].astype(np.float32)
    )
    bh = max(1, h // th)
    bw = max(1, w // tw)
    ch = bh * th
    cw = bw * tw
    if ch <= h and cw <= w and ch > 0 and cw > 0:
        blocks = luma[:ch, :cw].reshape(th, bh, tw, bw)
        # Combine max (catches thin crisp white text strokes) and mean (catches backdrop fades)
        return (0.65 * blocks.max(axis=(1, 3)) + 0.35 * blocks.mean(axis=(1, 3))).astype(np.float32)
    ys = np.linspace(0, max(0, h - 1), th).astype(np.int32)
    xs = np.linspace(0, max(0, w - 1), tw).astype(np.int32)
    return luma[np.ix_(ys, xs)].astype(np.float32)


def compute_thumb_change(prev: np.ndarray | None, cur: np.ndarray) -> tuple[float, float]:
    """
    Return `(mean_abs_diff, peak_abs_diff)` between two fast text-aware thumbnails.
    Uses top-3 changed block average (`~99.6th` percentile on 48x16 grids) alongside p95
    so even a 1-character Korean change (`뭘요.`, `……흑.`, `음?`, `예?` — only 4-8 blocks
    out of 768!) reliably triggers frame-change detection immediately!
    """
    if prev is None or prev.shape != cur.shape:
        return (99.0, 255.0)
    ad = np.abs(cur - prev)
    flat = ad.ravel()
    p95 = float(np.percentile(flat, 95))
    top_k = max(2, min(4, flat.size // 180))
    if flat.size >= top_k:
        top_mean = float(np.mean(np.partition(flat, -top_k)[-top_k:]))
    else:
        top_mean = float(np.max(flat)) if flat.size else 0.0
    return (float(np.mean(flat)), max(p95, top_mean))


def split_speaker_and_body(ocr: OcrResult) -> tuple[str, str]:
    """
    Separate Blue Archive dialogue ROI OCR lines into `(speaker_kr, body_kr)`.
    Inside our captured ROI (`y: 67%..98%` of 16:9 viewport):
      - Speaker name + affiliation sits in the top band (`top < 0.30, bottom < 0.36`), left half (`left < 0.65`).
      - Dialogue body lines sit in the lower band (`top >= 0.30`).
    """
    if not ocr.lines:
        return ("", ocr.full_text.strip())

    speaker_boxes: list[OcrLineBox] = []
    body_parts: list[str] = []
    sorted_lines = sorted(ocr.lines, key=lambda ln: (ln.top, ln.left))

    for ln in sorted_lines:
        txt = ln.text.strip()
        if not txt:
            continue
        if ln.top < 0.30 and ln.bottom < 0.36 and ln.left < 0.65:
            speaker_boxes.append(ln)
        else:
            body_parts.append(txt)

    speaker = ""
    if speaker_boxes:
        # Sort header band strictly left-to-right so the speaker name always precedes the smaller club subtitle
        speaker_boxes.sort(key=lambda ln: (ln.left, ln.top))
        first_hdr = speaker_boxes[0].text.strip()
        tokens = first_hdr.split()
        if tokens:
            if len(tokens) >= 2 and tokens[1].startswith("("):
                speaker = f"{tokens[0]} {tokens[1]}"
            else:
                speaker = tokens[0]
    body = " ".join(body_parts).strip()
    if not body and speaker_boxes:
        # Narration sometimes appears slightly higher when centered; fallback to full text
        body = " ".join(ln.text.strip() for ln in sorted_lines if ln.text.strip())
    return (speaker, body)


class PersistentWinRtOcr:
    """Persistent hidden PowerShell WinRT `Windows.Media.Ocr` worker (~20-50ms per call)."""

    STARTUP_TIMEOUT_SEC = 15.0
    RECOGNIZE_TIMEOUT_SEC = 5.0

    def __init__(self, *, log_cb: Callable[[str], None] | None = None) -> None:
        self._lock = threading.Lock()
        self._proc_ref_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._out_queue: queue.Queue[str | None] | None = None
        self._stderr_tail: list[str] = []
        self._log_cb = log_cb
        self._closed = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _log(self, msg: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    @staticmethod
    def _stdout_reader(pipe: Any, out_q: queue.Queue[str | None]) -> None:
        try:
            for line in pipe:
                out_q.put(line)
        except Exception:
            pass
        finally:
            try:
                out_q.put(None)
            except Exception:
                pass

    @staticmethod
    def _stderr_drainer(pipe: Any, tail_buf: list[str]) -> None:
        try:
            for line in pipe:
                if len(tail_buf) >= 20:
                    del tail_buf[0]
                tail_buf.append(line.rstrip())
        except Exception:
            pass

    def reopen(self) -> None:
        """Allow restarting after `close()` (used by `StoryScreenSyncWorker.start()`)."""
        with self._lock:
            self._closed = False

    def _ensure_started(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        if self._proc is not None and self._proc.poll() is None and self._out_queue is not None:
            return self._proc, self._out_queue
        if self._closed:
            raise RuntimeError("OCR worker is closed")
        self._kill_proc_unlocked()
        creationflags = _CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINRT_OCR_PS_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        out_q: queue.Queue[str | None] = queue.Queue()
        err_tail: list[str] = []
        with self._proc_ref_lock:
            if self._closed:
                # `close()` raced with startup — terminate immediately
                self._terminate_and_reap(proc)
                raise RuntimeError("OCR worker is closed")
            self._proc = proc
            self._out_queue = out_q
            self._stderr_tail = err_tail

        assert proc.stdout is not None and proc.stderr is not None
        threading.Thread(target=self._stdout_reader, args=(proc.stdout, out_q), name="WinRtOcrOut", daemon=True).start()
        threading.Thread(target=self._stderr_drainer, args=(proc.stderr, err_tail), name="WinRtOcrErr", daemon=True).start()

        try:
            ready_raw = out_q.get(timeout=self.STARTUP_TIMEOUT_SEC)
        except queue.Empty:
            self._kill_proc_unlocked()
            raise TimeoutError("Windows OCR 워커 초기화 시간 초과")

        ready = (ready_raw or "").strip()
        if ready != "READY":
            err = " ".join(err_tail)[-300:]
            self._kill_proc_unlocked()
            raise RuntimeError(f"Windows OCR 워커 초기화 실패: {ready!r} {err}")
        return proc, out_q

    def recognize_png(self, png_bytes: bytes) -> OcrResult:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        with self._lock:
            for attempt in range(2):
                if self._closed:
                    return OcrResult(full_text="", lines=())
                try:
                    proc, out_q = self._ensure_started()
                    assert proc.stdin is not None
                    proc.stdin.write(b64 + "\n")
                    proc.stdin.flush()
                    try:
                        raw_line = out_q.get(timeout=self.RECOGNIZE_TIMEOUT_SEC)
                    except queue.Empty:
                        raise TimeoutError("OCR worker timed out")
                    if raw_line is None or not raw_line:
                        raise EOFError("OCR worker EOF")
                    data = json.loads(raw_line)
                    raw_lines = data.get("lines") or []
                    if isinstance(raw_lines, dict):
                        raw_lines = [raw_lines]
                    boxes = tuple(
                        OcrLineBox(
                            text=str(item.get("text") or ""),
                            top=float(item.get("top") or 0.0),
                            bottom=float(item.get("bottom") or 0.0),
                            left=float(item.get("left") or 0.0),
                            right=float(item.get("right") or 0.0),
                        )
                        for item in raw_lines
                        if isinstance(item, dict) and str(item.get("text") or "").strip()
                    )
                    return OcrResult(full_text=str(data.get("text") or ""), lines=boxes)
                except Exception as exc:
                    self._kill_proc_unlocked()
                    if self._closed:
                        return OcrResult(full_text="", lines=())
                    if attempt == 1:
                        self._log(f"⚠️ [OCR 워커 오류] {exc}")
                        return OcrResult(full_text="", lines=())
        return OcrResult(full_text="", lines=())

    @staticmethod
    def _terminate_and_reap(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdin and proc.poll() is None:
                try:
                    proc.stdin.write("EXIT\n")
                    proc.stdin.flush()
                except Exception:
                    pass
            try:
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _kill_proc_unlocked(self) -> None:
        with self._proc_ref_lock:
            proc = self._proc
            out_q = self._out_queue
            self._proc = None
            self._out_queue = None
        if proc is not None:
            self._terminate_and_reap(proc)
        if out_q is not None:
            try:
                out_q.put_nowait(None)
            except Exception:
                pass

    def close(self) -> None:
        # Mark closed and wake/kill any running child BEFORE taking `self._lock` so `close()` can NEVER deadlock
        # even if `recognize_png()` is currently waiting on a hung PowerShell child!
        with self._proc_ref_lock:
            self._closed = True
            proc = self._proc
            out_q = self._out_queue
            self._proc = None
            self._out_queue = None
        if proc is not None:
            self._terminate_and_reap(proc)
        if out_q is not None:
            try:
                out_q.put_nowait(None)
            except Exception:
                pass
        with self._lock:
            self._closed = True
            self._kill_proc_unlocked()


class StoryScreenSyncWorker:
    """
    Background loop that watches `BlueArchive.exe`, detects story dialogue/choices
    automatically via WinRT OCR, locks on to the active episode, and emits events.
    """

    def __init__(
        self,
        *,
        scenario_db: ScenarioDatabase,
        scope_getter: Callable[[], str],
        on_line_matched: Callable[[MatchResult, GameRect], None],
        on_story_exited: Callable[[], None],
        on_memorial_transition: Callable[[], None] | None = None,
        on_game_rect_changed: Callable[[GameRect | None], None] | None = None,
        on_state_changed: Callable[[str, str], None] | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self._db = scenario_db
        self._scope_getter = scope_getter
        self._on_line_matched = on_line_matched
        self._on_story_exited = on_story_exited
        self._on_memorial_transition = on_memorial_transition
        self._on_game_rect_changed = on_game_rect_changed
        self._on_state_changed = on_state_changed
        self._log_cb = log_cb

        self._ocr = PersistentWinRtOcr(log_cb=log_cb)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

        # Live episode tracking state
        self.active_group_id: int | None = None
        self.active_line_idx: int | None = None
        self.active_line_id: int | None = None
        self.active_line_kind: str = ""
        self._last_game_rect: GameRect | None = None
        self._last_thumb: np.ndarray | None = None
        self._last_center_thumb: np.ndarray | None = None
        self._last_change_ts: float = 0.0
        self._last_ocr_ts: float = 0.0
        self._last_choice_check_ts: float = 0.0
        self._post_choice_until: float = 0.0
        self._pending_early_ocr: bool = False
        self._pending_stable_ocr: bool = False
        self._non_story_since: float = 0.0
        self._last_box_seen_ts: float = 0.0
        self._last_ocr_norm: str = ""
        self._last_ocr_speaker_norm: str = ""
        self._memorial_transition_notified: bool = False
        self._state_code: str = "stopped"

    def _set_state(self, code: str, detail: str) -> None:
        if code != self._state_code:
            self._state_code = code
        if self._on_state_changed is not None:
            try:
                self._on_state_changed(code, detail)
            except Exception:
                pass

    def _log(self, msg: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._ocr.reopen()
            self._last_game_rect = None
            self._last_thumb = None
            self._last_center_thumb = None
            self._memorial_transition_notified = False
            self._thread = threading.Thread(
                target=self._run_loop,
                name="StoryScreenSync",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        # Close OCR worker immediately so any in-flight `recognize_png` unblocks in milliseconds
        self._ocr.close()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=2.5)
        self._ocr.close()
        self._reset_session(emit_exit=False)
        self._set_state("stopped", "중지됨")

    def reset_lock(self) -> None:
        """Manually clear current episode lock so the next OCR scan re-locks cleanly."""
        self._reset_session(emit_exit=True)

    def _reset_session(self, *, emit_exit: bool) -> None:
        with self._lock:
            had_active = self.active_group_id is not None
            self.active_group_id = None
            self.active_line_idx = None
            self.active_line_id = None
            self.active_line_kind = ""
            self._last_ocr_norm = ""
            self._last_ocr_speaker_norm = ""
            self._non_story_since = 0.0
            self._last_box_seen_ts = 0.0
            self._post_choice_until = 0.0
            self._last_ocr_ts = 0.0
            self._pending_early_ocr = False
            self._pending_stable_ocr = False
            self._memorial_transition_notified = False
        if emit_exit and had_active:
            try:
                self._on_story_exited()
            except Exception:
                pass

    def step_line(self, delta: int) -> MatchResult | None:
        """Manual nudge (prev/next dialogue line inside locked-on episode) for emergency hotkeys."""
        with self._lock:
            gid = self.active_group_id
            idx = self.active_line_idx
            rect = self._last_game_rect
        if gid is None or idx is None or rect is None:
            return None
        lines = self._db.get_episode_lines(gid)
        if not lines:
            return None
        target_pos = None
        for i, ln in enumerate(lines):
            if ln.line_idx == idx:
                target_pos = i
                break
        if target_pos is None:
            return None
        step = 1 if delta >= 0 else -1
        pos = target_pos + step
        while 0 <= pos < len(lines):
            cand = lines[pos]
            if cand.kind in ("dialogue", "narration", "selection", "memorial"):
                with self._lock:
                    self.active_line_idx = cand.line_idx
                    self.active_line_id = cand.line_id
                    self.active_line_kind = cand.kind
                    self._last_ocr_norm = "" if cand.kind == "selection" else cand.text_kr_norm
                    self._last_ocr_speaker_norm = "" if cand.kind == "selection" else normalize_kr_for_match(cand.speaker_kr)
                    self._non_story_since = 0.0
                    self._post_choice_until = 0.0
                    self._memorial_transition_notified = (cand.kind == "memorial")
                mr = MatchResult(line=cand, score=1.0, method="manual_step")
                self._on_line_matched(mr, rect)
                return mr
            pos += step
        return None

    def _upcoming_window_lines(self, span: int, *, include_branch_entries: bool = False) -> list[ScenarioLine]:
        with self._lock:
            gid = self.active_group_id
            idx = self.active_line_idx
        if gid is None or idx is None:
            return []
        lines = self._db.get_episode_lines(gid)
        if not lines:
            return []
        out: list[ScenarioLine] = []
        seen_ids: set[int] = set()
        seen_sgs: set[int] = set()
        for ln in lines:
            if idx <= ln.line_idx <= idx + span:
                out.append(ln)
                seen_ids.add(ln.line_id)
            elif include_branch_entries and idx < ln.line_idx <= idx + 150:
                sg = int(ln.selection_group or 0)
                if sg > 0 and sg not in seen_sgs:
                    seen_sgs.add(sg)
                    if ln.line_id not in seen_ids:
                        out.append(ln)
                        seen_ids.add(ln.line_id)
                elif sg == 0 and seen_sgs:
                    if ln.line_id not in seen_ids:
                        out.append(ln)
                        seen_ids.add(ln.line_id)
                    break
        return out

    def _has_upcoming_memorial(self) -> bool:
        inc_br = self.active_line_kind == "selection" or time.monotonic() < self._post_choice_until
        return any(ln.kind == "memorial" for ln in self._upcoming_window_lines(12, include_branch_entries=inc_br))

    def _has_upcoming_selection(self) -> bool:
        inc_br = self.active_line_kind == "selection" or time.monotonic() < self._post_choice_until
        return any(ln.kind == "selection" for ln in self._upcoming_window_lines(10, include_branch_entries=inc_br))

    def _has_upcoming_place(self) -> bool:
        inc_br = self.active_line_kind == "selection" or time.monotonic() < self._post_choice_until
        return any(ln.kind == "place" for ln in self._upcoming_window_lines(6, include_branch_entries=inc_br))

    def _run_loop(self) -> None:
        self._set_state("waiting_game", "블루 아카이브 창 대기 중...")
        next_window_scan = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()

            # 1. Refresh game window location every 0.7s (or immediately if not yet found)
            if self._last_game_rect is None or now >= next_window_scan:
                rect = find_blue_archive_window()
                next_window_scan = now + (0.8 if rect is None else 0.7)
                if rect != self._last_game_rect:
                    self._last_game_rect = rect
                    if self._on_game_rect_changed is not None:
                        try:
                            self._on_game_rect_changed(rect)
                        except Exception:
                            pass
                if rect is None:
                    self._reset_session(emit_exit=True)
                    self._last_thumb = None
                    self._last_center_thumb = None
                    self._set_state("waiting_game", "블루 아카이브 창 대기 중...")
                    self._stop_event.wait(0.6)
                    continue
                elif self.active_group_id is None:
                    self._set_state("scanning", "스토리 진입 자동 감지 중...")

            rect = self._last_game_rect
            assert rect is not None

            # 2. Capture dialogue & memorial ROI (`x: 2.5%..94.0%`, `y: 67%..98%` of 16:9 UI box).
            # Starting at `x=2.5%` and extending to `y=98%` captures 100% of Memorial Lobby
            # `#st;[-1200,-530]` (`x=3.1%`) and `#st;[-1200,-630]` (`y=93.8%..97.5%`) subtitles
            # while stopping cleanly left of the `Space ▼` button at `x=94.5%..98.5%`!
            roi_l = rect.ui_left + int(rect.ui_width * 0.025)
            roi_t = rect.ui_top + int(rect.ui_height * 0.67)
            roi_w = max(64, int(rect.ui_width * 0.915))
            roi_h = max(32, int(rect.ui_height * 0.31))

            # If an unrelated foreground window (e.g. Alt-Tabbed browser/Discord) covers the dialogue box,
            # pause OCR and freeze auto-hide timer so returning to the game keeps episode lock intact!
            if _is_roi_occluded_by_other_window(rect, roi_l, roi_t, roi_w, roi_h):
                if self._non_story_since > 0.0:
                    self._non_story_since = now
                self._stop_event.wait(0.35)
                continue

            bgr = capture_screen_roi_bgr(roi_l, roi_t, roi_w, roi_h)
            if bgr is None:
                self._stop_event.wait(0.35)
                continue

            thumb = make_fast_thumb(bgr)
            # Mask the tiny bottom-right blinking `▼` continue indicator (`y>=92%, x>=86%` of UI)
            # so its idle pulse never causes spurious `frame_changed=True` triggers!
            if thumb.shape == (16, 48):
                thumb[13:, 44:] = 0.0
            mean_diff, peak_diff = compute_thumb_change(self._last_thumb, thumb)
            self._last_thumb = thumb

            # Frame changed (either overall shift or crisp localized 1-char text-stroke change) -> schedule OCR.
            # Also enforce an anti-starvation ceiling so continuous animations (L2D Memorial Lobby,
            # rain/snow particles, screen shake) can NEVER starve OCR!
            since_last_ocr = now - self._last_ocr_ts
            if mean_diff >= 1.2 or peak_diff >= 20.0:
                self._last_change_ts = now
                self._pending_early_ocr = (self.active_group_id is not None)
                self._pending_stable_ocr = True
                max_starve_sec = 0.40 if self.active_group_id is not None else 0.58
                if since_last_ocr >= max_starve_sec:
                    # Pass `frame_changed=False` during continuous background animation so new text or
                    # speaker changes match immediately, while identical consecutive lines never auto-march!
                    self._process_dialogue_frame(
                        bgr,
                        rect,
                        allow_early_prefix=False,
                        frame_changed=False,
                        now=now,
                    )
            else:
                # Frame is quiet; check early OCR, stable OCR, or periodic locked-on heartbeat OCR
                elapsed_quiet = now - self._last_change_ts
                urgent_watch = (
                    self.active_line_kind == "selection"
                    or now < self._post_choice_until
                    or self._non_story_since > 0.0
                )
                heartbeat_interval = 0.32 if urgent_watch else 0.65

                should_run_ocr = False
                early_mode = False
                is_changed_trigger = False
                if self._pending_early_ocr and elapsed_quiet >= 0.14:
                    self._pending_early_ocr = False
                    should_run_ocr = True
                    early_mode = True
                    is_changed_trigger = True
                elif self._pending_stable_ocr and elapsed_quiet >= 0.22:
                    self._pending_stable_ocr = False
                    should_run_ocr = True
                    early_mode = False
                    is_changed_trigger = True
                elif self.active_group_id is not None and since_last_ocr >= heartbeat_interval:
                    should_run_ocr = True
                    early_mode = False
                    is_changed_trigger = False

                if should_run_ocr:
                    self._process_dialogue_frame(
                        bgr,
                        rect,
                        allow_early_prefix=early_mode,
                        frame_changed=is_changed_trigger,
                        now=now,
                    )

            # 3. Choice menu check when locked on and a selection block is current or immediately ahead
            if (
                not self._stop_event.is_set()
                and self.active_group_id is not None
                and (self.active_line_kind == "selection" or self._has_upcoming_selection())
            ):
                c_l = rect.ui_left + int(rect.ui_width * 0.18)
                c_t = rect.ui_top + int(rect.ui_height * 0.22)
                c_w = max(64, int(rect.ui_width * 0.64))
                c_h = max(48, int(rect.ui_height * 0.54))
                cbgr = capture_screen_roi_bgr(c_l, c_t, c_w, c_h)
                if cbgr is not None:
                    cthumb = make_fast_thumb(cbgr, 40, 20)
                    c_mean, c_peak = compute_thumb_change(self._last_center_thumb, cthumb)
                    self._last_center_thumb = cthumb
                    since_choice_ocr = now - self._last_choice_check_ts
                    choice_poll_gap = 0.55 if self.active_line_kind == "selection" else 0.90
                    if since_choice_ocr >= 0.25 and (
                        c_mean >= 1.4 or c_peak >= 22.0 or since_choice_ocr >= choice_poll_gap
                    ):
                        self._last_choice_check_ts = now
                        self._process_choice_frame(cbgr, rect)

            # 4. Auto-hide if story screen clearly ended (generous grace during Memorial Lobby L2D intros
            #    up to 30s `#wait;29670`, scene `#place;` fades, dramatic `#wait;2500` pauses, and
            #    while a dark dialogue box is visibly still on screen!)
            if not self._stop_event.is_set() and self.active_group_id is not None and self._non_story_since > 0.0:
                if self.active_line_kind == "memorial" or self._has_upcoming_memorial():
                    grace_sec = 38.0
                elif (now - self._last_box_seen_ts) <= 1.8:
                    # Dark dialogue box is literally still visible on screen (e.g. player paused on `…….`!)
                    grace_sec = 18.0
                elif now < self._post_choice_until or self._has_upcoming_place():
                    grace_sec = 12.0
                else:
                    grace_sec = 7.5
                if (now - self._non_story_since) >= grace_sec:
                    self._log("📘 [스토리 종료 감지] 대기 상태로 전환합니다.")
                    self._reset_session(emit_exit=True)
                    self._set_state("scanning", "스토리 진입 자동 감지 중...")

            poll_sec = 0.12 if self.active_group_id is not None else 0.22
            self._stop_event.wait(poll_sec)

    def _try_short_visual_advance(
        self,
        *,
        cur_gid: int,
        cur_idx: int,
        cur_kind: str,
        speaker_kr: str,
        body_ink_w: int,
        roi_w: int,
    ) -> MatchResult | None:
        """
        Last-resort sequential advance for ultra-short / punctuation-only lines (`……흑.`, `…….`,
        `……?`, `……!`) when `looks_like_box` is True, the frame visually changed, narrow body
        ink (`<= 28%` width) is present, speaker matches, and WinRT OCR still returned empty body.
        """
        if cur_kind == "selection" or body_ink_w <= 0 or body_ink_w > int(roi_w * 0.28):
            return None
        ep_lines = self._db.get_episode_lines(cur_gid)
        if not ep_lines:
            return None
        cur_pos = -1
        for i, ln in enumerate(ep_lines):
            if ln.line_idx == cur_idx:
                cur_pos = i
                break
        if cur_pos < 0 or cur_pos + 1 >= len(ep_lines):
            return None
        cur_sel = int(ep_lines[cur_pos].selection_group or 0)
        # Look at the immediate next playable line (allowing at most 1 non-dialogue tag like `#place;`)
        for p in range(cur_pos + 1, min(len(ep_lines), cur_pos + 3)):
            cand = ep_lines[p]
            if cand.kind in ("place", "title"):
                continue
            if cand.kind not in ("dialogue", "narration"):
                return None
            sg = int(cand.selection_group or 0)
            if cur_sel > 0 and sg > 0 and sg != cur_sel:
                return None
            if len(cand.text_kr_norm) > 1:
                return None
            if cand.speaker_kr:
                if not speaker_kr:
                    return None
                if ScenarioDatabase._speaker_similarity(speaker_kr, cand.speaker_kr) < 0.80:
                    return None
            elif speaker_kr:
                return None
            return MatchResult(line=cand, score=0.84, method="seq_short_visual")
        return None

    def _process_dialogue_frame(
        self,
        bgr: np.ndarray,
        rect: GameRect,
        *,
        allow_early_prefix: bool,
        now: float,
        frame_changed: bool = True,
    ) -> None:
        gray, looks_like_box = preprocess_dialogue_roi_for_ocr(bgr)
        near_memorial = self._has_upcoming_memorial() or self.active_line_kind == "memorial"
        using_memorial_filter = False
        if looks_like_box:
            self._last_box_seen_ts = now
        else:
            # CRITICAL Memorial Lobby + Choice fix:
            # When `active_line_kind == "selection"` AND a Memorial Lobby `#st;` line is upcoming,
            # there is NO dark dialogue box after the user clicks the choice — we MUST still run
            # `preprocess_memorial_roi_for_ocr` instead of returning early!
            if not near_memorial:
                if self.active_line_kind == "selection":
                    return
                if self.active_group_id is not None and self._non_story_since == 0.0:
                    self._non_story_since = now
                return
            if self._on_memorial_transition is not None and not self._memorial_transition_notified:
                self._memorial_transition_notified = True
                try:
                    self._on_memorial_transition()
                except Exception:
                    pass
            # Use smooth white-over-L2D filter for Memorial Lobby `#st;` / `#stm;` / `#str;` subtitles
            gray = preprocess_memorial_roi_for_ocr(bgr)
            using_memorial_filter = True

        self._last_ocr_ts = now
        png_bytes = encode_gray_png(gray)
        ocr = self._ocr.recognize_png(png_bytes)
        if self._stop_event.is_set():
            return

        has_body_box = any(
            ln.text.strip() and not (ln.top < 0.30 and ln.bottom < 0.36 and ln.left < 0.65)
            for ln in ocr.lines
        )
        speaker_kr, body_kr = split_speaker_and_body(ocr)

        # Short-line OCR rescue: on wide 16:9 dark dialogue boxes, Windows.Media.Ocr frequently
        # drops 1-3 char Korean body lines (`뭘요.`, `후우…….`, `음?`, `냠.`, `어?`, `앗!`, `응!`,
        # `후훗.`, `……어.`) leaving only the speaker header (`has_body_box == False`).
        body_ink_w = 0
        rescued_tried = False
        if looks_like_box and not using_memorial_filter and not has_body_box:
            rescue_gray, body_ink_w = build_short_body_rescue_gray(bgr)
            if body_ink_w > 0:
                rescued_tried = True
                if rescue_gray is not None:
                    rescue_ocr = self._ocr.recognize_png(encode_gray_png(rescue_gray))
                    if self._stop_event.is_set():
                        return
                    rescued_txt = extract_anchored_short_body(rescue_ocr.full_text)
                    body_kr = rescued_txt  # Keep "" if still empty so speaker name never masquerades as body!
                else:
                    body_kr = ""

        norm = normalize_kr_for_match(body_kr)
        spk_norm = normalize_kr_for_match(speaker_kr)

        with self._lock:
            cur_gid = self.active_group_id
            cur_idx = self.active_line_idx
            cur_kind = self.active_line_kind

        scope = SCOPE_FAVOR
        try:
            scope = str(self._scope_getter() or SCOPE_FAVOR)
        except Exception:
            pass

        min_norm_len = 1 if cur_gid is not None else 2
        if len(norm) < min_norm_len:
            # Layer 3: if dialogue box visibly changed to a narrow punctuation/1-char line (`……흑.`, `…….`, `……?`)
            # and speaker matches immediate next line, advance cleanly instead of dropping lock!
            if (
                looks_like_box
                and frame_changed
                and not allow_early_prefix
                and cur_gid is not None
                and cur_idx is not None
                and body_ink_w > 0
            ):
                vis_match = self._try_short_visual_advance(
                    cur_gid=cur_gid,
                    cur_idx=cur_idx,
                    cur_kind=cur_kind,
                    speaker_kr=speaker_kr,
                    body_ink_w=body_ink_w,
                    roi_w=bgr.shape[1],
                )
                if vis_match is not None:
                    self._commit_matched_line(vis_match, rect, norm=vis_match.line.text_kr_norm, spk_norm=spk_norm)
                    return
            if (
                cur_gid is not None
                and cur_kind != "selection"
                and not allow_early_prefix
                and self._non_story_since == 0.0
            ):
                self._non_story_since = now
            return

        # Skip redundant match on quiet heartbeats when BOTH body AND speaker are unchanged.
        # When `frame_changed` is True (user clicked to advance) or speaker changed, still allow
        # matching so identical consecutive lines (e.g. `……어.` -> `……어.`) advance cleanly!
        if (
            not frame_changed
            and norm == self._last_ocr_norm
            and spk_norm == self._last_ocr_speaker_norm
            and self.active_line_id is not None
            and cur_kind != "selection"
        ):
            self._non_story_since = 0.0
            return

        match: MatchResult | None = None

        def _match_stacked_memorial(*, skip_header_band: bool) -> tuple[MatchResult | None, str]:
            sorted_mem_lines = sorted(ocr.lines, key=lambda ln: (ln.top, ln.left))
            stay_mem_match: MatchResult | None = None
            stay_mem_norm = ""
            for cand_box in reversed(sorted_mem_lines):
                if (
                    skip_header_band
                    and cand_box.top < 0.30
                    and cand_box.bottom < 0.36
                    and cand_box.left < 0.65
                ):
                    continue
                sub_txt = cand_box.text.strip()
                sub_norm = normalize_kr_for_match(sub_txt)
                if not sub_norm:
                    continue
                is_1char = len(sub_norm) == 1
                sub_m = self._db.match_ocr_text(
                    sub_txt,
                    ocr_speaker_kr="",
                    active_group_id=cur_gid,
                    active_line_idx=cur_idx,
                    scope=scope,
                    allow_early_prefix=(False if is_1char else allow_early_prefix),
                    after_selection=(cur_kind == "selection"),
                    prefer_stay=(not frame_changed and cur_kind != "selection") if is_1char else False,
                )
                if sub_m is not None and sub_m.line.kind == "memorial":
                    if is_1char:
                        # Strict 1-char guard on stacked `-630` memorial lines (e.g. `― ……나?`, `― 읏……?`):
                        # accept ONLY exact match on immediate next memorial line (`cur_idx + 1`) or steady stay!
                        if sub_m.line.text_kr_norm != sub_norm:
                            continue
                        if cur_idx is not None and sub_m.line.line_idx == cur_idx + 1:
                            return (sub_m, sub_norm)
                        if cur_idx is not None and sub_m.line.line_idx == cur_idx and stay_mem_match is None:
                            stay_mem_match = sub_m
                            stay_mem_norm = sub_norm
                        continue
                    if cur_idx is None or sub_m.line.line_idx > cur_idx:
                        return (sub_m, sub_norm)
                    if sub_m.line.line_idx == cur_idx and stay_mem_match is None:
                        stay_mem_match = sub_m
                        stay_mem_norm = sub_norm
            return (stay_mem_match, stay_mem_norm)

        # Stacked 2-line Memorial Lobby subtitles (`#st;[-1200,-530]` + `#st;[-1200,-630]`):
        # Run bottom-to-top stacked matching BEFORE full-text match ONLY when genuinely in Memorial
        # filter mode (or already on a memorial line without a speaker header on dark-sky L2D).
        # On normal pre-memorial dark dialogue boxes (`looks_like_box == True`), run standard
        # dialogue matching FIRST so a speaker header (e.g. '이즈나') can NEVER hijack into a future
        # memorial line (`'― 이즈나를,'`)!
        if (
            (using_memorial_filter or (cur_kind == "memorial" and not speaker_kr))
            and cur_gid is not None
            and len(ocr.lines) >= 2
        ):
            sub_m, sub_norm = _match_stacked_memorial(skip_header_band=(not using_memorial_filter))
            if sub_m is not None:
                match = sub_m
                norm = sub_norm

        if match is None:
            match = self._db.match_ocr_text(
                body_kr,
                ocr_speaker_kr=speaker_kr,
                active_group_id=cur_gid,
                active_line_idx=cur_idx,
                scope=scope,
                allow_early_prefix=allow_early_prefix,
                after_selection=(cur_kind == "selection"),
                prefer_stay=(not frame_changed and cur_kind != "selection"),
            )

        # Dark-night Memorial L2D fallback: if `looks_like_box` was True on a dark L2D backdrop
        # and full-text match returned None while `near_memorial`, check stacked non-header lines!
        if (
            match is None
            and not using_memorial_filter
            and near_memorial
            and cur_gid is not None
            and len(ocr.lines) >= 2
        ):
            sub_m, sub_norm = _match_stacked_memorial(skip_header_band=True)
            if sub_m is not None:
                match = sub_m
                norm = sub_norm

        # Fallback anchored short-line OCR rescue if full-ROI returned a misread short body that failed to match
        if (
            match is None
            and not rescued_tried
            and looks_like_box
            and not using_memorial_filter
            and cur_gid is not None
            and len(norm) <= 4
        ):
            rescue_gray, body_ink_w = build_short_body_rescue_gray(bgr)
            if rescue_gray is not None:
                rescue_ocr = self._ocr.recognize_png(encode_gray_png(rescue_gray))
                if self._stop_event.is_set():
                    return
                rescued_txt = extract_anchored_short_body(rescue_ocr.full_text)
                rescued_norm = normalize_kr_for_match(rescued_txt)
                if rescued_norm and rescued_norm != norm:
                    match = self._db.match_ocr_text(
                        rescued_txt,
                        ocr_speaker_kr=speaker_kr,
                        active_group_id=cur_gid,
                        active_line_idx=cur_idx,
                        scope=scope,
                        allow_early_prefix=False,
                        after_selection=(cur_kind == "selection"),
                        prefer_stay=(not frame_changed and cur_kind != "selection"),
                    )
                    if match is not None:
                        norm = rescued_norm

        if self._stop_event.is_set():
            return
        if match is None:
            # While deciding on a choice menu, the pre-choice line stays at the bottom and is intentionally skipped;
            # never start the auto-hide timer from that! Only start auto-hide when not on an active choice.
            if not allow_early_prefix and cur_gid is not None and cur_kind != "selection":
                if self._non_story_since == 0.0:
                    self._non_story_since = now
            return

        self._commit_matched_line(match, rect, norm=norm, spk_norm=spk_norm)

    def _commit_matched_line(
        self,
        match: MatchResult,
        rect: GameRect,
        *,
        norm: str,
        spk_norm: str,
    ) -> None:
        # Valid story line matched! Reset auto-hide and post-choice transition timers
        with self._lock:
            self._non_story_since = 0.0
            self._post_choice_until = 0.0
            self._last_ocr_norm = norm
            self._last_ocr_speaker_norm = spk_norm

            # Avoid re-firing identical line twice, and while on a choice menu never bounce backwards
            # to the dialogue line right before the choice (since Blue Archive keeps that line visible).
            if match.line.line_id == self.active_line_id:
                return
            if (
                self.active_line_kind == "selection"
                and self.active_group_id == match.line.group_id
                and self.active_line_idx is not None
                and match.line.line_idx < self.active_line_idx
            ):
                return

            is_new_ep = match.line.group_id != self.active_group_id
            self.active_group_id = match.line.group_id
            self.active_line_idx = match.line.line_idx
            self.active_line_id = match.line.line_id
            self.active_line_kind = match.line.kind
            if match.line.kind != "memorial":
                self._memorial_transition_notified = False

        if is_new_ep:
            ep_title = match.line.episode_title_kr or f"그룹 #{match.line.group_id}"
            self._log(
                f"📖 [스토리 자동 동기화] {ep_title} ({match.line.category}) "
                f"— 첫 매칭: {match.line.speaker_kr or '지문'} ({match.method}, {match.score:.2f})"
            )
            self._set_state("locked", f"동기화됨 · {ep_title}")
        elif match.line.is_memorial_scene:
            self._log(f"🎙️ [메모리얼 로비 감지] 공식 성우 음성 유지 · 일본어 원문 자막만 표시 ({match.line.text_jp_clean[:28]})")
        elif match.line.kind == "dialogue":
            self._log(f"💬 [대사 동기화] {match.line.speaker_kr} ({match.method}, {match.score:.2f}) → {match.line.text_jp_clean[:28]}")

        try:
            self._on_line_matched(match, rect)
        except Exception as exc:
            self._log(f"⚠️ [라인 콜백 오류] {exc}")

    def _process_choice_frame(self, cbgr: np.ndarray, rect: GameRect) -> None:
        with self._lock:
            cur_gid = self.active_group_id
            cur_idx = self.active_line_idx
        if cur_gid is None or cur_idx is None:
            return
        gray = preprocess_choice_roi_for_ocr(cbgr)
        ocr = self._ocr.recognize_png(encode_gray_png(gray))
        if self._stop_event.is_set():
            return
        # IMPORTANT: Do NOT return early when `ocr.full_text` is empty!
        # When the player clicks a choice button (or exits the story from a choice screen),
        # the center buttons vanish leaving empty text — that MUST trigger the transition handler below.
        if ocr.full_text.strip():
            match = self._db.match_selection_ocr(
                ocr.full_text,
                active_group_id=cur_gid,
                active_line_idx=cur_idx,
            )
        else:
            match = None

        if match is None:
            # Choice buttons just disappeared (user clicked a choice or exited story):
            # Immediately trigger bottom dialogue/memorial OCR and allow generous transition grace!
            with self._lock:
                if self.active_line_kind == "selection":
                    now_c = time.monotonic()
                    self._last_ocr_norm = ""
                    self._last_ocr_speaker_norm = ""
                    self._pending_stable_ocr = True
                    # Nudge `_last_change_ts` so `_pending_stable_ocr` fires on the very next poll (~120ms)
                    if (now_c - self._last_change_ts) < 0.12:
                        self._last_change_ts = now_c - 0.12
                    if self._post_choice_until < now_c + 10.0:
                        self._post_choice_until = now_c + 10.0
                    if self._non_story_since == 0.0:
                        self._non_story_since = now_c
            return

        # Choice menu is actively visible on screen -> keep episode alive indefinitely while player decides!
        with self._lock:
            self._non_story_since = 0.0
            if match.line.line_id == self.active_line_id:
                return
            self.active_line_idx = match.line.line_idx
            self.active_line_id = match.line.line_id
            self.active_line_kind = "selection"
            self._last_ocr_norm = ""
            self._last_ocr_speaker_norm = ""
        self._log(f"🔘 [선택지 감지] 선택지 {len(match.line.choices)}개 일본어 원문 표시")
        try:
            self._on_line_matched(match, rect)
        except Exception as exc:
            self._log(f"⚠️ [선택지 콜백 오류] {exc}")
