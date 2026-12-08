"""
100% RAM-only Windows screen & window capture via Win32 GDI + GDI+ (ctypes).
----------------------------------------------------------------------------
Zero extra pip dependencies (stdlib + numpy + Windows built-in DLLs only).
NEVER writes any screenshot or temporary image file to disk.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.screen_vision.config import DEFAULT_SENSITIVE_PATTERNS

if os.name == "nt":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]


THUMB_WIDTH = 64
THUMB_HEIGHT = 36

_MODE_CAPTURE_PROFILES: dict[str, tuple[int, int]] = {
    "active_chat": (1280, 78),
    "econ_study": (1600, 90),
}

_IGNORED_WINDOW_TITLES = frozenset(
    {
        "program manager",
        "windows input experience",
        "default ime",
        "msctfime ui",
        "microsoft text input application",
    }
)


@dataclass
class MonitorInfo:
    index: int
    name: str
    left: int
    top: int
    width: int
    height: int
    is_primary: bool

    @property
    def label(self) -> str:
        if self.is_primary:
            return f"🖥️ 모니터 {self.index + 1} (주 · {self.width}×{self.height})"
        return f"🖥️ 모니터 {self.index + 1} ({self.width}×{self.height})"


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    process_name: str
    left: int
    top: int
    width: int
    height: int

    @property
    def label(self) -> str:
        short_title = self.title.strip()
        if len(short_title) > 48:
            short_title = short_title[:47].rstrip() + "…"
        proc = self.process_name.strip()
        if proc:
            return f"🪟 {proc} — {short_title}"
        return f"🪟 {short_title}"


@dataclass
class CaptureFrame:
    jpeg_bytes: bytes
    width: int
    height: int
    thumb_gray: np.ndarray | None
    active_title: str
    active_process: str
    target_label: str
    captured_at: float
    blocked_by_privacy: bool = False
    privacy_reason: str = ""
    deduplicated: bool = False


# ---------------------------------------------------------------------------
# Win32 & GDI+ ctypes bindings (isolated private WinDLL handles, 64-bit safe)
# ---------------------------------------------------------------------------

if os.name == "nt":
    _SRCCOPY = 0x00CC0020
    _CAPTUREBLT = 0x40000000
    _DIB_RGB_COLORS = 0
    _BI_RGB = 0
    _MONITORINFOF_PRIMARY = 0x00000001
    _DWMWA_EXTENDED_FRAME_BOUNDS = 9
    _DWMWA_CLOAKED = 14
    _GWL_EXSTYLE = -20
    _WS_EX_TOOLWINDOW = 0x00000080
    _WS_EX_APPWINDOW = 0x00040000
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _PW_RENDERFULLCONTENT = 0x00000002
    _SM_CXSCREEN = 0
    _SM_CYSCREEN = 1
    _SM_XVIRTUALSCREEN = 76
    _SM_YVIRTUALSCREEN = 77
    _SM_CXVIRTUALSCREEN = 78
    _SM_CYVIRTUALSCREEN = 79
    _MAX_CAPTURE_DIM = 16384
    _MAX_CAPTURE_PIXELS = 64_000_000
    _HGDI_ERROR = ctypes.c_void_p(-1).value
    _WDA_NONE = 0x00000000
    _WDA_EXCLUDEFROMCAPTURE = 0x00000011

    _PIXEL_FORMAT_24BPP_RGB = 0x00021808
    _PIXEL_FORMAT_32BPP_RGB = 0x00022009
    _INTERPOLATION_HIGH_QUALITY_BICUBIC = 7
    _PIXEL_OFFSET_HALF = 4
    _SMOOTHING_HIGH_QUALITY = 2
    _ENCODER_PARAM_TYPE_LONG = 4
    _STREAM_SEEK_END = 2

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", _BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    class _GdiplusStartupInput(ctypes.Structure):
        _fields_ = [
            ("GdiplusVersion", ctypes.c_uint32),
            ("DebugEventCallback", ctypes.c_void_p),
            ("SuppressBackgroundThread", wintypes.BOOL),
            ("SuppressExternalCodecs", wintypes.BOOL),
        ]

    class _ImageCodecInfo(ctypes.Structure):
        _fields_ = [
            ("Clsid", _GUID),
            ("FormatID", _GUID),
            ("CodecName", ctypes.c_wchar_p),
            ("DllName", ctypes.c_wchar_p),
            ("FormatDescription", ctypes.c_wchar_p),
            ("FilenameExtension", ctypes.c_wchar_p),
            ("MimeType", ctypes.c_wchar_p),
            ("Flags", wintypes.DWORD),
            ("Version", wintypes.DWORD),
            ("SigCount", wintypes.DWORD),
            ("SigSize", wintypes.DWORD),
            ("SigPattern", ctypes.c_void_p),
            ("SigMask", ctypes.c_void_p),
        ]

    class _EncoderParameter(ctypes.Structure):
        _fields_ = [
            ("Guid", _GUID),
            ("NumberOfValues", ctypes.c_ulong),
            ("Type", ctypes.c_ulong),
            ("Value", ctypes.c_void_p),
        ]

    class _EncoderParameters(ctypes.Structure):
        _fields_ = [
            ("Count", ctypes.c_uint),
            ("Parameter", _EncoderParameter * 1),
        ]

    # EncoderQuality GUID: {1D5BE4B5-FA4A-452D-9CDD-5DB35105E7EB}
    _ENCODER_QUALITY_GUID = _GUID(
        0x1D5BE4B5,
        0xFA4A,
        0x452D,
        (ctypes.c_ubyte * 8)(0x9C, 0xDD, 0x5D, 0xB3, 0x51, 0x05, 0xE7, 0xEB),
    )

    # Fallback JPEG encoder CLSID: {557CF401-1A04-11D3-9A73-0000F81EF32E}
    _FALLBACK_JPEG_CLSID = _GUID(
        0x557CF401,
        0x1A04,
        0x11D3,
        (ctypes.c_ubyte * 8)(0x9A, 0x73, 0x00, 0x00, 0xF8, 0x1E, 0xF3, 0x2E),
    )

    _MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )
    _WNDENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HWND,
        wintypes.LPARAM,
    )
    _IUNKNOWN_RELEASE_FN = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
    _ISTREAM_SEEK_FN = ctypes.WINFUNCTYPE(
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_int64,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_uint64),
    )

    _WIN32_INIT_LOCK = threading.Lock()
    _WIN32_APIS: dict[str, Any] | None = None
    _DPI_AWARE_LOCK = threading.Lock()
    _DPI_AWARE_DONE = False
    _GDIPLUS_LOCK = threading.Lock()
    _GDIPLUS_TOKEN: ctypes.c_size_t | None = None
    _JPEG_ENCODER_CLSID: _GUID | None = None


def _get_win32() -> dict[str, Any]:
    """Lazily initialize private Win32/GDI+ DLL wrappers with explicit 64-bit safe prototypes."""
    if os.name != "nt":
        raise RuntimeError("Windows 환경에서만 화면 캡처를 지원합니다.")

    global _WIN32_APIS
    if _WIN32_APIS is not None:
        return _WIN32_APIS

    with _WIN32_INIT_LOCK:
        if _WIN32_APIS is not None:
            return _WIN32_APIS

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        gdiplus = ctypes.WinDLL("gdiplus", use_last_error=True)
        ole32 = ctypes.WinDLL("ole32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        try:
            dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        except OSError:
            dwmapi = None

        # user32 prototypes
        user32.GetDC.argtypes = [wintypes.HWND]
        user32.GetDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        user32.EnumDisplayMonitors.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            _MONITORENUMPROC,
            wintypes.LPARAM,
        ]
        user32.EnumDisplayMonitors.restype = wintypes.BOOL
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongW.restype = wintypes.LONG
        user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
        user32.PrintWindow.restype = wintypes.BOOL
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware.argtypes = []
            user32.SetProcessDPIAware.restype = wintypes.BOOL

        # dwmapi prototypes
        if dwmapi is not None:
            dwmapi.DwmGetWindowAttribute.argtypes = [
                wintypes.HWND,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

        # gdi32 prototypes
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(_BITMAPINFO),
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.BitBlt.argtypes = [
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HDC,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
        ]
        gdi32.BitBlt.restype = wintypes.BOOL

        # kernel32 prototypes
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.c_wchar_p,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalSize.restype = ctypes.c_size_t

        # ole32 prototypes
        ole32.CreateStreamOnHGlobal.argtypes = [
            wintypes.HGLOBAL,
            wintypes.BOOL,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ole32.CreateStreamOnHGlobal.restype = ctypes.c_long
        ole32.GetHGlobalFromStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.HGLOBAL),
        ]
        ole32.GetHGlobalFromStream.restype = ctypes.c_long

        # gdiplus prototypes
        gdiplus.GdiplusStartup.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_GdiplusStartupInput),
            ctypes.c_void_p,
        ]
        gdiplus.GdiplusStartup.restype = ctypes.c_int
        gdiplus.GdiplusShutdown.argtypes = [ctypes.c_size_t]
        gdiplus.GdiplusShutdown.restype = None
        gdiplus.GdipGetImageEncodersSize.argtypes = [
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        ]
        gdiplus.GdipGetImageEncodersSize.restype = ctypes.c_int
        gdiplus.GdipGetImageEncoders.argtypes = [
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
        ]
        gdiplus.GdipGetImageEncoders.restype = ctypes.c_int
        gdiplus.GdipCreateBitmapFromScan0.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        gdiplus.GdipCreateBitmapFromScan0.restype = ctypes.c_int
        gdiplus.GdipGetImageGraphicsContext.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        gdiplus.GdipGetImageGraphicsContext.restype = ctypes.c_int
        gdiplus.GdipSetInterpolationMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        gdiplus.GdipSetInterpolationMode.restype = ctypes.c_int
        gdiplus.GdipSetPixelOffsetMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        gdiplus.GdipSetPixelOffsetMode.restype = ctypes.c_int
        gdiplus.GdipSetSmoothingMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        gdiplus.GdipSetSmoothingMode.restype = ctypes.c_int
        gdiplus.GdipDrawImageRectI.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        gdiplus.GdipDrawImageRectI.restype = ctypes.c_int
        gdiplus.GdipSaveImageToStream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(_EncoderParameters),
        ]
        gdiplus.GdipSaveImageToStream.restype = ctypes.c_int
        gdiplus.GdipDeleteGraphics.argtypes = [ctypes.c_void_p]
        gdiplus.GdipDeleteGraphics.restype = ctypes.c_int
        gdiplus.GdipDisposeImage.argtypes = [ctypes.c_void_p]
        gdiplus.GdipDisposeImage.restype = ctypes.c_int

        _WIN32_APIS = {
            "user32": user32,
            "gdi32": gdi32,
            "gdiplus": gdiplus,
            "ole32": ole32,
            "kernel32": kernel32,
            "dwmapi": dwmapi,
        }
        return _WIN32_APIS


def _ensure_dpi_aware() -> None:
    if os.name != "nt":
        return
    global _DPI_AWARE_DONE
    if _DPI_AWARE_DONE:
        return
    with _DPI_AWARE_LOCK:
        if _DPI_AWARE_DONE:
            return
        try:
            api = _get_win32()
            user32 = api["user32"]
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
            if hasattr(user32, "SetProcessDpiAwarenessContext"):
                if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                    return
            try:
                shcore = ctypes.WinDLL("shcore")
                shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
                shcore.SetProcessDpiAwareness.restype = ctypes.c_long
                if shcore.SetProcessDpiAwareness(2) == 0:
                    return
            except Exception:
                pass
            if hasattr(user32, "SetProcessDPIAware"):
                user32.SetProcessDPIAware()
        except Exception:
            pass
        finally:
            _DPI_AWARE_DONE = True


def _shutdown_gdiplus() -> None:
    global _GDIPLUS_TOKEN
    if os.name != "nt":
        return
    with _GDIPLUS_LOCK:
        tok = _GDIPLUS_TOKEN
        _GDIPLUS_TOKEN = None
    if tok is not None:
        try:
            api = _get_win32()
            api["gdiplus"].GdiplusShutdown(tok)
        except Exception:
            pass


def _ensure_gdiplus() -> tuple[Any, _GUID]:
    """Ensure GDI+ is initialized and return `(gdiplus_dll, jpeg_encoder_clsid)`."""
    api = _get_win32()
    gdiplus = api["gdiplus"]

    global _GDIPLUS_TOKEN, _JPEG_ENCODER_CLSID
    if _GDIPLUS_TOKEN is not None and _JPEG_ENCODER_CLSID is not None:
        return gdiplus, _JPEG_ENCODER_CLSID

    with _GDIPLUS_LOCK:
        if _GDIPLUS_TOKEN is None:
            token = ctypes.c_size_t(0)
            startup = _GdiplusStartupInput(1, None, False, False)
            status = gdiplus.GdiplusStartup(ctypes.byref(token), ctypes.byref(startup), None)
            if status != 0:
                raise RuntimeError(f"GDI+ 초기화 실패 (status={status})")
            _GDIPLUS_TOKEN = token
            atexit.register(_shutdown_gdiplus)

        if _JPEG_ENCODER_CLSID is None:
            clsid = _FALLBACK_JPEG_CLSID
            try:
                num = ctypes.c_uint(0)
                size = ctypes.c_uint(0)
                if gdiplus.GdipGetImageEncodersSize(ctypes.byref(num), ctypes.byref(size)) == 0 and size.value > 0:
                    raw_buf = ctypes.create_string_buffer(size.value)
                    if gdiplus.GdipGetImageEncoders(num.value, size.value, raw_buf) == 0:
                        arr = ctypes.cast(raw_buf, ctypes.POINTER(_ImageCodecInfo))
                        for i in range(num.value):
                            mime = arr[i].MimeType or ""
                            if mime.lower() == "image/jpeg":
                                found = _GUID()
                                ctypes.memmove(ctypes.byref(found), ctypes.byref(arr[i].Clsid), ctypes.sizeof(_GUID))
                                clsid = found
                                break
            except Exception:
                clsid = _FALLBACK_JPEG_CLSID
            _JPEG_ENCODER_CLSID = clsid

    return gdiplus, _JPEG_ENCODER_CLSID


def _istream_release(p_stream: ctypes.c_void_p) -> None:
    if not p_stream or not p_stream.value:
        return
    try:
        vtbl_ptr = ctypes.cast(p_stream, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        release_fn = _IUNKNOWN_RELEASE_FN(vtbl_ptr[2])
        release_fn(p_stream)
    except Exception:
        pass


def _istream_exact_size(p_stream: ctypes.c_void_p) -> int:
    """Query exact stream length via `IStream::Seek(0, STREAM_SEEK_END)`."""
    vtbl_ptr = ctypes.cast(p_stream, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    seek_fn = _ISTREAM_SEEK_FN(vtbl_ptr[5])
    new_pos = ctypes.c_uint64(0)
    hr = seek_fn(p_stream, 0, _STREAM_SEEK_END, ctypes.byref(new_pos))
    if hr != 0:
        return -1
    return int(new_pos.value)


def _compute_thumb_gray_from_bgra(bgra: np.ndarray) -> np.ndarray:
    """
    Downsample an `(H, W, 4)` uint8 BGRA image to a `(36, 64)` float32 grayscale thumbnail (0..255)
    using pure NumPy block/nearest-grid sampling.
    """
    h, w = int(bgra.shape[0]), int(bgra.shape[1])
    if h <= 0 or w <= 0:
        return np.zeros((THUMB_HEIGHT, THUMB_WIDTH), dtype=np.float32)

    # Sample up to 4x supersampled grid when source is large, then box-average to (36, 64)
    sy = min(4, max(1, h // THUMB_HEIGHT))
    sx = min(4, max(1, w // THUMB_WIDTH))
    sh = THUMB_HEIGHT * sy
    sw = THUMB_WIDTH * sx

    ys = np.linspace(0, h - 1, sh, dtype=np.int32)
    xs = np.linspace(0, w - 1, sw, dtype=np.int32)
    sample = bgra[np.ix_(ys, xs)]  # (sh, sw, 4), BGRX

    # ITU-R BT.601 luma from BGR channels
    gray = (
        sample[..., 2].astype(np.float32) * 0.299
        + sample[..., 1].astype(np.float32) * 0.587
        + sample[..., 0].astype(np.float32) * 0.114
    )
    if sy > 1 or sx > 1:
        gray = gray.reshape(THUMB_HEIGHT, sy, THUMB_WIDTH, sx).mean(axis=(1, 3))
    return np.ascontiguousarray(gray, dtype=np.float32)


def _encode_dib_to_jpeg(
    bits_ptr: int,
    src_w: int,
    src_h: int,
    *,
    max_width: int = 1280,
    quality: int = 78,
) -> tuple[bytes, int, int]:
    """Resize (if wider than `max_width`) and JPEG-encode a top-down 32-bit BGRX DIB strictly in RAM."""
    api = _get_win32()
    gdiplus, jpeg_clsid = _ensure_gdiplus()
    ole32 = api["ole32"]
    kernel32 = api["kernel32"]

    max_w = max(64, int(max_width))
    qual = max(10, min(100, int(quality)))
    stride = src_w * 4

    gp_src = ctypes.c_void_p(0)
    gp_dst = ctypes.c_void_p(0)
    gp_gfx = ctypes.c_void_p(0)
    p_stream = ctypes.c_void_p(0)

    try:
        st = gdiplus.GdipCreateBitmapFromScan0(
            src_w,
            src_h,
            stride,
            _PIXEL_FORMAT_32BPP_RGB,
            ctypes.c_void_p(bits_ptr),
            ctypes.byref(gp_src),
        )
        if st != 0 or not gp_src.value:
            raise RuntimeError(f"GDI+ 비트맵 생성 실패 (status={st})")

        if src_w > max_w:
            out_w = max_w
            out_h = max(1, int(round(src_h * (max_w / float(src_w)))))
            st = gdiplus.GdipCreateBitmapFromScan0(
                out_w,
                out_h,
                0,
                _PIXEL_FORMAT_24BPP_RGB,
                None,
                ctypes.byref(gp_dst),
            )
            if st != 0 or not gp_dst.value:
                raise RuntimeError(f"GDI+ 리사이즈 비트맵 생성 실패 (status={st})")
            st = gdiplus.GdipGetImageGraphicsContext(gp_dst, ctypes.byref(gp_gfx))
            if st != 0 or not gp_gfx.value:
                raise RuntimeError(f"GDI+ 그래픽 컨텍스트 생성 실패 (status={st})")
            gdiplus.GdipSetInterpolationMode(gp_gfx, _INTERPOLATION_HIGH_QUALITY_BICUBIC)
            gdiplus.GdipSetPixelOffsetMode(gp_gfx, _PIXEL_OFFSET_HALF)
            gdiplus.GdipSetSmoothingMode(gp_gfx, _SMOOTHING_HIGH_QUALITY)
            st = gdiplus.GdipDrawImageRectI(gp_gfx, gp_src, 0, 0, out_w, out_h)
            if st != 0:
                raise RuntimeError(f"GDI+ 이미지 축소 실패 (status={st})")
            target_img = gp_dst
        else:
            out_w, out_h = src_w, src_h
            target_img = gp_src

        hr = ole32.CreateStreamOnHGlobal(None, True, ctypes.byref(p_stream))
        if hr != 0 or not p_stream.value:
            raise RuntimeError(f"메모리 IStream 생성 실패 (hr=0x{hr & 0xFFFFFFFF:08X})")

        q_val = ctypes.c_ulong(qual)
        enc_params = _EncoderParameters()
        enc_params.Count = 1
        enc_params.Parameter[0].Guid = _ENCODER_QUALITY_GUID
        enc_params.Parameter[0].NumberOfValues = 1
        enc_params.Parameter[0].Type = _ENCODER_PARAM_TYPE_LONG
        enc_params.Parameter[0].Value = ctypes.cast(ctypes.byref(q_val), ctypes.c_void_p)

        st = gdiplus.GdipSaveImageToStream(
            target_img,
            p_stream,
            ctypes.byref(jpeg_clsid),
            ctypes.byref(enc_params),
        )
        if st != 0:
            raise RuntimeError(f"GDI+ JPEG 메모리 인코딩 실패 (status={st})")

        exact_len = _istream_exact_size(p_stream)
        hglobal = wintypes.HGLOBAL(0)
        hr = ole32.GetHGlobalFromStream(p_stream, ctypes.byref(hglobal))
        if hr != 0 or not hglobal:
            raise RuntimeError("메모리 스트림 HGLOBAL 조회 실패")

        alloc_size = int(kernel32.GlobalSize(hglobal))
        byte_len = exact_len if 0 < exact_len <= alloc_size else alloc_size
        if byte_len <= 4:
            raise RuntimeError("JPEG 인코딩 결과가 비어 있습니다.")

        locked = kernel32.GlobalLock(hglobal)
        if not locked:
            raise RuntimeError("메모리 버퍼 잠금(GlobalLock) 실패")
        try:
            raw_jpeg = ctypes.string_at(locked, byte_len)
        finally:
            kernel32.GlobalUnlock(hglobal)

        # Safety trim if GlobalSize fallback included trailing zero padding past EOI
        if not raw_jpeg.endswith(b"\xff\xd9"):
            eoi = raw_jpeg.rfind(b"\xff\xd9")
            if eoi != -1:
                raw_jpeg = raw_jpeg[: eoi + 2]
        if not raw_jpeg.startswith(b"\xff\xd8") or not raw_jpeg.endswith(b"\xff\xd9"):
            raise RuntimeError("유효한 JPEG 바이트 시그니처가 생성되지 않았습니다.")

        return raw_jpeg, out_w, out_h
    finally:
        if p_stream.value:
            _istream_release(p_stream)
        if gp_gfx.value:
            gdiplus.GdipDeleteGraphics(gp_gfx)
        if gp_dst.value:
            gdiplus.GdipDisposeImage(gp_dst)
        if gp_src.value:
            gdiplus.GdipDisposeImage(gp_src)


def _create_topdown_dib(hdc_ref: Any, width: int, height: int) -> tuple[Any, int]:
    """Create a 32-bit top-down BGRX DIBSection and return `(hbitmap, bits_ptr_int)`."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0 or w > _MAX_CAPTURE_DIM or h > _MAX_CAPTURE_DIM or (w * h) > _MAX_CAPTURE_PIXELS:
        raise RuntimeError(f"화면 캡처 영역 크기가 허용 범위를 초과했습니다 ({w}×{h}).")
    api = _get_win32()
    gdi32 = api["gdi32"]
    bmi = _BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h  # negative height => top-down scanlines
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = _BI_RGB
    bmi.bmiHeader.biSizeImage = 0

    bits = ctypes.c_void_p(0)
    hbmp = gdi32.CreateDIBSection(
        hdc_ref,
        ctypes.byref(bmi),
        _DIB_RGB_COLORS,
        ctypes.byref(bits),
        None,
        0,
    )
    if not hbmp or not bits.value:
        if hbmp:
            gdi32.DeleteObject(hbmp)
        raise RuntimeError("화면 캡처용 DIB 비트맵 생성에 실패했습니다.")
    return hbmp, int(bits.value)


def _dib_to_bgra_array(bits_ptr: int, width: int, height: int) -> np.ndarray:
    """Create a zero-copy NumPy `(H, W, 4)` uint8 view over a 32-bit top-down DIB buffer."""
    total_bytes = width * height * 4
    buf_type = ctypes.c_ubyte * total_bytes
    raw = buf_type.from_address(bits_ptr)
    return np.ctypeslib.as_array(raw).reshape((height, width, 4))


def _is_frame_black_or_uniform(bgra: np.ndarray) -> bool:
    """Quickly detect whether a captured BGRA frame is completely black or uniform (e.g. HW-accelerated PrintWindow fail)."""
    h, w = int(bgra.shape[0]), int(bgra.shape[1])
    if h <= 0 or w <= 0:
        return True
    step_y = max(1, h // 48)
    step_x = max(1, w // 48)
    rgb = bgra[::step_y, ::step_x, :3]
    if rgb.size == 0:
        return True
    if int(rgb.max()) <= 1:
        return True
    spread = int(rgb.max()) - int(rgb.min())
    return spread <= 1


def _capture_screen_rect_jpeg(
    left: int,
    top: int,
    width: int,
    height: int,
    *,
    max_width: int = 1280,
    quality: int = 78,
) -> tuple[bytes, int, int, np.ndarray]:
    if width <= 0 or height <= 0:
        raise RuntimeError("캡처 영역 크기가 유효하지 않습니다.")
    _ensure_dpi_aware()
    api = _get_win32()
    user32 = api["user32"]
    gdi32 = api["gdi32"]

    hdc_screen = None
    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_screen = user32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("화면 DC를 열지 못했습니다.")
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            raise RuntimeError("메모리 DC 생성에 실패했습니다.")

        hbmp, bits_ptr = _create_topdown_dib(hdc_screen, width, height)
        old_raw = gdi32.SelectObject(hdc_mem, hbmp)
        if not old_raw or old_raw == _HGDI_ERROR:
            raise RuntimeError("캡처 비트맵을 메모리 DC에 선택하지 못했습니다.")
        old_obj = old_raw
        ok = gdi32.BitBlt(
            hdc_mem,
            0,
            0,
            width,
            height,
            hdc_screen,
            int(left),
            int(top),
            _SRCCOPY | _CAPTUREBLT,
        )
        if not ok:
            ok = gdi32.BitBlt(
                hdc_mem,
                0,
                0,
                width,
                height,
                hdc_screen,
                int(left),
                int(top),
                _SRCCOPY,
            )
        if not ok:
            err = ctypes.get_last_error()
            if err in (5, 6):
                raise RuntimeError(
                    f"화면 비트맵 복사(BitBlt)에 실패했습니다 (Win32 오류 {err}: 화면 잠금 또는 비활성 데스크톱 상태일 수 있습니다)."
                )
            raise RuntimeError(f"화면 비트맵 복사(BitBlt)에 실패했습니다 (Win32 오류 {err}).")

        bgra = _dib_to_bgra_array(bits_ptr, width, height)
        thumb = _compute_thumb_gray_from_bgra(bgra)
        jpeg_bytes, out_w, out_h = _encode_dib_to_jpeg(
            bits_ptr,
            width,
            height,
            max_width=max_width,
            quality=quality,
        )
        return jpeg_bytes, out_w, out_h, thumb
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        if hdc_screen:
            user32.ReleaseDC(None, hdc_screen)


def _get_process_name(pid: int) -> str:
    if os.name != "nt" or not pid:
        return ""
    api = _get_win32()
    kernel32 = api["kernel32"]
    h_proc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h_proc:
        return ""
    try:
        buf_len = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if kernel32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(h_proc)


def _get_window_title(hwnd: int) -> str:
    if os.name != "nt" or not hwnd:
        return ""
    api = _get_win32()
    user32 = api["user32"]
    length = int(user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 2)
    copied = int(user32.GetWindowTextW(hwnd, buf, length + 2))
    if copied <= 0:
        return ""
    return buf.value.strip()


def _get_window_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    api = _get_win32()
    user32 = api["user32"]
    dwmapi = api["dwmapi"]
    win_rect = wintypes.RECT()
    has_win_rect = bool(user32.GetWindowRect(hwnd, ctypes.byref(win_rect)))

    dwm_rect = wintypes.RECT()
    has_dwm_rect = False
    if dwmapi is not None:
        hr = dwmapi.DwmGetWindowAttribute(
            hwnd,
            _DWMWA_EXTENDED_FRAME_BOUNDS,
            ctypes.byref(dwm_rect),
            ctypes.sizeof(dwm_rect),
        )
        if hr == 0:
            has_dwm_rect = True

    if has_dwm_rect and has_win_rect:
        dw = int(dwm_rect.right - dwm_rect.left)
        dh = int(dwm_rect.bottom - dwm_rect.top)
        ww = int(win_rect.right - win_rect.left)
        wh = int(win_rect.bottom - win_rect.top)
        # Only use DWM extended bounds when they share the same coordinate space as GetWindowRect
        # (DWMWA_EXTENDED_FRAME_BOUNDS returns physical px while DPI-unaware GetWindowRect/BitBlt uses logical px).
        overlap_x = min(int(dwm_rect.right), int(win_rect.right)) - max(int(dwm_rect.left), int(win_rect.left))
        overlap_y = min(int(dwm_rect.bottom), int(win_rect.bottom)) - max(int(dwm_rect.top), int(win_rect.top))
        if (
            dw > 0
            and dh > 0
            and overlap_x > 0
            and overlap_y > 0
            and dw <= ww + 24
            and dh <= wh + 24
            and abs(int(dwm_rect.left) - int(win_rect.left)) <= 64
            and abs(int(dwm_rect.top) - int(win_rect.top)) <= 64
        ):
            return int(dwm_rect.left), int(dwm_rect.top), dw, dh
        return int(win_rect.left), int(win_rect.top), ww, wh
    if has_dwm_rect:
        return (
            int(dwm_rect.left),
            int(dwm_rect.top),
            int(dwm_rect.right - dwm_rect.left),
            int(dwm_rect.bottom - dwm_rect.top),
        )
    if has_win_rect:
        return (
            int(win_rect.left),
            int(win_rect.top),
            int(win_rect.right - win_rect.left),
            int(win_rect.bottom - win_rect.top),
        )
    return None


def _is_window_cloaked(hwnd: int) -> bool:
    api = _get_win32()
    dwmapi = api["dwmapi"]
    if dwmapi is None:
        return False
    cloaked = wintypes.DWORD(0)
    hr = dwmapi.DwmGetWindowAttribute(
        hwnd,
        _DWMWA_CLOAKED,
        ctypes.byref(cloaked),
        ctypes.sizeof(cloaked),
    )
    return hr == 0 and cloaked.value != 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_monitors() -> list[MonitorInfo]:
    """Enumerate active DPI-aware display monitors, sorted with the primary monitor first at index 0."""
    if os.name != "nt":
        return []
    _ensure_dpi_aware()
    api = _get_win32()
    user32 = api["user32"]

    found: list[MonitorInfo] = []

    def _cb(h_mon: Any, _hdc: Any, _rect: Any, _lparam: Any) -> bool:
        mi = _MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if user32.GetMonitorInfoW(h_mon, ctypes.byref(mi)):
            r = mi.rcMonitor
            w = int(r.right - r.left)
            h = int(r.bottom - r.top)
            if w > 0 and h > 0:
                found.append(
                    MonitorInfo(
                        index=len(found),
                        name=(mi.szDevice or "").strip() or f"DISPLAY{len(found) + 1}",
                        left=int(r.left),
                        top=int(r.top),
                        width=w,
                        height=h,
                        is_primary=bool(mi.dwFlags & _MONITORINFOF_PRIMARY),
                    )
                )
        return True

    cb = _MONITORENUMPROC(_cb)
    user32.EnumDisplayMonitors(None, None, cb, 0)

    if not found:
        sw = int(user32.GetSystemMetrics(_SM_CXSCREEN))
        sh = int(user32.GetSystemMetrics(_SM_CYSCREEN))
        if sw > 0 and sh > 0:
            found.append(MonitorInfo(0, "DISPLAY1", 0, 0, sw, sh, True))

    found.sort(key=lambda m: (not m.is_primary, m.left, m.top))
    return [
        MonitorInfo(
            index=idx,
            name=m.name,
            left=m.left,
            top=m.top,
            width=m.width,
            height=m.height,
            is_primary=m.is_primary,
        )
        for idx, m in enumerate(found)
    ]


def list_capturable_windows(exclude_pids: set[int] | None = None) -> list[WindowInfo]:
    """Enumerate visible, uncloaked, non-minimized, non-tiny top-level windows."""
    if os.name != "nt":
        return []
    _ensure_dpi_aware()
    api = _get_win32()
    user32 = api["user32"]
    excluded = set(exclude_pids or ())

    results: list[WindowInfo] = []

    def _cb(hwnd: Any, _lparam: Any) -> bool:
        try:
            h_int = int(hwnd)
            if not h_int or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            if _is_window_cloaked(hwnd):
                return True

            ex_style = int(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE))
            if (ex_style & _WS_EX_TOOLWINDOW) and not (ex_style & _WS_EX_APPWINDOW):
                return True

            title = _get_window_title(h_int)
            if not title or title.lower() in _IGNORED_WINDOW_TITLES:
                return True

            pid_dw = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dw))
            pid = int(pid_dw.value)
            if pid and pid in excluded:
                return True

            bounds = _get_window_bounds(h_int)
            if bounds is None:
                return True
            left, top, width, height = bounds
            if width < 120 or height < 80:
                return True

            proc_name = _get_process_name(pid)
            results.append(
                WindowInfo(
                    hwnd=h_int,
                    title=title,
                    process_name=proc_name,
                    left=left,
                    top=top,
                    width=width,
                    height=height,
                )
            )
        except Exception:
            pass
        return True

    cb = _WNDENUMPROC(_cb)
    user32.EnumWindows(cb, 0)
    return results


def get_foreground_window_info() -> tuple[int, str, str, int]:
    """Return `(hwnd, title, process_name, pid)` for the current foreground window."""
    if os.name != "nt":
        return (0, "", "", 0)
    api = _get_win32()
    user32 = api["user32"]
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return (0, "", "", 0)
    h_int = int(hwnd)
    pid_dw = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dw))
    pid = int(pid_dw.value)
    title = _get_window_title(h_int)
    proc_name = _get_process_name(pid)
    return (h_int, title, proc_name, pid)


def is_sensitive_window(
    title: str,
    process_name: str,
    extra_denylist: list[str] | None = None,
    *,
    pid: int = 0,
    own_pids: set[int] | None = None,
    exclude_self: bool = False,
) -> tuple[bool, str]:
    """
    Check whether a window matches built-in privacy patterns or user denylist rules.
    Returns `(True, reason)` when capture should pause, else `(False, "")`.
    Clicking the companion app itself (`pid in own_pids`) is NOT treated as sensitive
    unless `exclude_self=True` is explicitly requested.
    """
    if pid and own_pids and pid in own_pids:
        if exclude_self:
            return (True, "자체 앱 창 제외")
        return (False, "")

    title_s = (title or "").strip()
    proc_s = (process_name or "").strip()
    haystack = f"{title_s}\n{proc_s}".casefold()
    if not haystack.strip():
        return (False, "")

    for raw_rule in extra_denylist or ():
        rule = str(raw_rule or "").strip()
        if not rule:
            continue
        if rule.casefold() in haystack:
            return (True, f"제외 목록 일치 ({rule})")

    for pat in DEFAULT_SENSITIVE_PATTERNS:
        if pat.casefold() in haystack:
            return (True, f"민감 창 감지 ({pat})")

    return (False, "")


def is_privacy_sensitive(
    title: str,
    process_name: str,
    extra_denylist: list[str] | None = None,
    *,
    pid: int = 0,
    own_pids: set[int] | None = None,
    exclude_self: bool = False,
) -> tuple[bool, str]:
    """Alias for `is_sensitive_window`."""
    return is_sensitive_window(
        title,
        process_name,
        extra_denylist,
        pid=pid,
        own_pids=own_pids,
        exclude_self=exclude_self,
    )


def capture_monitor_jpeg(
    monitor_index: int = 0,
    max_width: int = 1280,
    quality: int = 78,
) -> tuple[bytes, int, int, np.ndarray]:
    """Capture the selected monitor purely in RAM and return `(jpeg_bytes, width, height, thumb_gray)`."""
    monitors = list_monitors()
    if not monitors:
        raise RuntimeError("캡처 가능한 모니터를 찾을 수 없습니다.")
    idx = int(monitor_index) if isinstance(monitor_index, int) and not isinstance(monitor_index, bool) else 0
    if idx < 0 or idx >= len(monitors):
        idx = 0
    mon = monitors[idx]
    return _capture_screen_rect_jpeg(
        mon.left,
        mon.top,
        mon.width,
        mon.height,
        max_width=max_width,
        quality=quality,
    )


def capture_window_jpeg(
    hwnd: int,
    max_width: int = 1280,
    quality: int = 78,
) -> tuple[bytes, int, int, np.ndarray]:
    """
    Capture a specific window purely in RAM using `PrintWindow(PW_RENDERFULLCONTENT)`.
    Falls back to screen-rect `BitBlt` if `PrintWindow` produces a black/uniform frame
    while the window is visible and not minimized.
    """
    if os.name != "nt":
        raise RuntimeError("Windows 환경에서만 창 캡처를 지원합니다.")
    _ensure_dpi_aware()
    api = _get_win32()
    user32 = api["user32"]
    gdi32 = api["gdi32"]

    h_int = int(hwnd or 0)
    if not h_int or not user32.IsWindow(h_int):
        raise RuntimeError("선택한 창이 닫혔거나 유효하지 않습니다.")
    if user32.IsIconic(h_int):
        raise RuntimeError("선택한 창이 최소화되어 있어 캡처할 수 없습니다. 창을 복원해 주세요.")
    if not user32.IsWindowVisible(h_int):
        raise RuntimeError("선택한 창이 숨겨져 있어 캡처할 수 없습니다.")
    if _is_window_cloaked(h_int):
        raise RuntimeError("선택한 창이 다른 가상 데스크톱에 있거나 숨겨져 있어 캡처할 수 없습니다.")

    win_rect = wintypes.RECT()
    if not user32.GetWindowRect(h_int, ctypes.byref(win_rect)):
        raise RuntimeError("선택한 창의 영역 정보를 가져오지 못했습니다.")
    width = int(win_rect.right - win_rect.left)
    height = int(win_rect.bottom - win_rect.top)
    if width <= 0 or height <= 0:
        raise RuntimeError("선택한 창의 크기가 0이어서 캡처할 수 없습니다.")

    hdc_screen = None
    hdc_mem = None
    hbmp = None
    old_obj = None
    need_fallback = False
    try:
        hdc_screen = user32.GetDC(None)
        if not hdc_screen:
            raise RuntimeError("화면 DC를 열지 못했습니다.")
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            raise RuntimeError("메모리 DC 생성에 실패했습니다.")

        hbmp, bits_ptr = _create_topdown_dib(hdc_screen, width, height)
        old_raw = gdi32.SelectObject(hdc_mem, hbmp)
        if not old_raw or old_raw == _HGDI_ERROR:
            raise RuntimeError("캡처 비트맵을 메모리 DC에 선택하지 못했습니다.")
        old_obj = old_raw

        ok = bool(user32.PrintWindow(h_int, hdc_mem, _PW_RENDERFULLCONTENT))
        bgra = _dib_to_bgra_array(bits_ptr, width, height)
        if not ok or _is_frame_black_or_uniform(bgra):
            need_fallback = True
        else:
            thumb = _compute_thumb_gray_from_bgra(bgra)
            jpeg_bytes, out_w, out_h = _encode_dib_to_jpeg(
                bits_ptr,
                width,
                height,
                max_width=max_width,
                quality=quality,
            )
            return jpeg_bytes, out_w, out_h, thumb
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        if hdc_screen:
            user32.ReleaseDC(None, hdc_screen)

    if need_fallback:
        if (
            not user32.IsWindow(h_int)
            or user32.IsIconic(h_int)
            or not user32.IsWindowVisible(h_int)
            or _is_window_cloaked(h_int)
        ):
            raise RuntimeError("선택한 창이 최소화·숨김 또는 다른 가상 데스크톱으로 이동해 캡처할 수 없습니다.")
        bounds = _get_window_bounds(h_int)
        if bounds is not None and bounds[2] > 0 and bounds[3] > 0:
            left, top, bw, bh = bounds
        else:
            left, top, bw, bh = int(win_rect.left), int(win_rect.top), width, height
        v_left = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
        v_top = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        v_w = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        v_h = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        if v_w > 0 and v_h > 0:
            c_left = max(left, v_left)
            c_top = max(top, v_top)
            c_right = min(left + bw, v_left + v_w)
            c_bottom = min(top + bh, v_top + v_h)
            if c_right <= c_left or c_bottom <= c_top:
                raise RuntimeError("선택한 창이 현재 화면 영역 밖에 있어 캡처할 수 없습니다.")
            left, top, bw, bh = c_left, c_top, c_right - c_left, c_bottom - c_top
        return _capture_screen_rect_jpeg(
            left,
            top,
            bw,
            bh,
            max_width=max_width,
            quality=quality,
        )
    raise RuntimeError("선택한 창 캡처에 실패했습니다.")


def find_window_by_hint(
    title_hint: str,
    process_hint: str = "",
    exclude_pids: set[int] | None = None,
) -> WindowInfo | None:
    """Find the best matching capturable window by title and/or process name."""
    t_hint = (title_hint or "").strip().casefold()
    p_hint = (process_hint or "").strip().casefold()
    if not t_hint and not p_hint:
        return None

    windows = list_capturable_windows(exclude_pids=exclude_pids)
    best: WindowInfo | None = None
    best_score = 0

    for win in windows:
        wt = win.title.strip().casefold()
        wp = win.process_name.strip().casefold()
        score = 0
        proc_exact = bool(p_hint and wp == p_hint)
        proc_sub = bool(p_hint and p_hint in wp)
        title_exact = bool(t_hint and wt == t_hint)
        title_sub = bool(t_hint and (t_hint in wt or (len(wt) >= 3 and wt in t_hint)))

        if proc_exact and title_exact:
            score = 100
        elif proc_exact and title_sub:
            score = 85
        elif title_exact:
            score = 75
        elif proc_sub and title_sub:
            score = 65
        elif title_sub:
            score = 50
        elif proc_exact:
            score = 40
        elif proc_sub and not t_hint:
            score = 30

        if score > best_score:
            best_score = score
            best = win

    return best


def capture_target(
    cfg: dict[str, Any],
    *,
    max_width: int | None = None,
    quality: int | None = None,
    check_privacy: bool = True,
    own_pids: set[int] | None = None,
) -> CaptureFrame:
    """
    Capture the configured target (monitor or specific window) into a RAM-only `CaptureFrame`,
    enforcing privacy auto-pause checks before reading any pixels.
    """
    mode = str(cfg.get("mode") or "active_chat").strip().lower()
    prof_w, prof_q = _MODE_CAPTURE_PROFILES.get(mode, (1280, 78))
    eff_w = prof_w if max_width is None else int(max_width)
    eff_q = prof_q if quality is None else int(quality)

    privacy_enabled = bool(check_privacy and cfg.get("privacy_auto_pause", True))
    denylist = cfg.get("privacy_denylist") if isinstance(cfg.get("privacy_denylist"), list) else []
    own_pid_set = set(own_pids) if own_pids is not None else {os.getpid()}

    _fg_hwnd, fg_title, fg_proc, fg_pid = get_foreground_window_info()
    target_kind = str(cfg.get("target_kind") or "monitor").strip().lower()
    now_ts = time.time()

    if target_kind == "window":
        win = find_window_by_hint(
            str(cfg.get("target_window_title") or ""),
            str(cfg.get("target_window_process") or ""),
            exclude_pids=own_pid_set,
        )
        if win is None:
            raise RuntimeError("공유 대상으로 지정한 창을 찾을 수 없습니다. 창이 열려 있는지 확인해 주세요.")

        active_title = win.title
        active_proc = win.process_name
        target_label = win.label

        if privacy_enabled:
            blocked, reason = is_sensitive_window(win.title, win.process_name, denylist)
            if not blocked:
                blocked, reason = is_sensitive_window(
                    fg_title,
                    fg_proc,
                    denylist,
                    pid=fg_pid,
                    own_pids=own_pid_set,
                )
            if blocked:
                return CaptureFrame(
                    jpeg_bytes=b"",
                    width=0,
                    height=0,
                    thumb_gray=None,
                    active_title=active_title,
                    active_process=active_proc,
                    target_label=target_label,
                    captured_at=now_ts,
                    blocked_by_privacy=True,
                    privacy_reason=reason,
                    deduplicated=False,
                )

        jpeg_bytes, out_w, out_h, thumb = capture_window_jpeg(
            win.hwnd,
            max_width=eff_w,
            quality=eff_q,
        )
        return CaptureFrame(
            jpeg_bytes=jpeg_bytes,
            width=out_w,
            height=out_h,
            thumb_gray=thumb,
            active_title=active_title,
            active_process=active_proc,
            target_label=target_label,
            captured_at=time.time(),
            blocked_by_privacy=False,
            privacy_reason="",
            deduplicated=False,
        )

    # Default: monitor capture
    monitors = list_monitors()
    raw_mon = cfg.get("target_monitor_index")
    if isinstance(raw_mon, bool) or raw_mon is None:
        mon_idx = 0
    else:
        try:
            mon_f = float(raw_mon)
            mon_idx = int(mon_f) if math.isfinite(mon_f) else 0
        except (TypeError, ValueError):
            mon_idx = 0
    if monitors:
        if mon_idx < 0 or mon_idx >= len(monitors):
            mon_idx = 0
        mon = monitors[mon_idx]
        target_label = mon.label
    else:
        target_label = f"🖥️ 모니터 {mon_idx + 1}"

    if privacy_enabled:
        blocked, reason = is_sensitive_window(
            fg_title,
            fg_proc,
            denylist,
            pid=fg_pid,
            own_pids=own_pid_set,
        )
        if blocked:
            return CaptureFrame(
                jpeg_bytes=b"",
                width=0,
                height=0,
                thumb_gray=None,
                active_title=fg_title,
                active_process=fg_proc,
                target_label=target_label,
                captured_at=now_ts,
                blocked_by_privacy=True,
                privacy_reason=reason,
                deduplicated=False,
            )

    jpeg_bytes, out_w, out_h, thumb = capture_monitor_jpeg(
        monitor_index=mon_idx,
        max_width=eff_w,
        quality=eff_q,
    )
    return CaptureFrame(
        jpeg_bytes=jpeg_bytes,
        width=out_w,
        height=out_h,
        thumb_gray=thumb,
        active_title=fg_title,
        active_process=fg_proc,
        target_label=target_label,
        captured_at=time.time(),
        blocked_by_privacy=False,
        privacy_reason="",
        deduplicated=False,
    )


def compute_frame_diff(thumb_a: np.ndarray | None, thumb_b: np.ndarray | None) -> float:
    """Compute mean absolute pixel difference (0.0..255.0) between two grayscale thumbnails."""
    if thumb_a is None or thumb_b is None:
        return 255.0
    try:
        arr_a = np.asarray(thumb_a, dtype=np.float32)
        arr_b = np.asarray(thumb_b, dtype=np.float32)
        if arr_a.size == 0 or arr_b.size == 0 or arr_a.shape != arr_b.shape:
            return 255.0
        diff = float(np.mean(np.abs(arr_a - arr_b)))
        if not math.isfinite(diff):
            return 255.0
        return max(0.0, min(255.0, diff))
    except Exception:
        return 255.0


def set_window_exclude_from_capture(hwnd: int, exclude: bool = True) -> bool:
    """Apply or remove `WDA_EXCLUDEFROMCAPTURE` (0x11) so an overlay window is invisible in captures."""
    if os.name != "nt":
        return False
    try:
        h_int = int(hwnd or 0)
        if h_int <= 0:
            return False
        api = _get_win32()
        user32 = api["user32"]
        if not user32.IsWindow(h_int):
            return False
        affinity = _WDA_EXCLUDEFROMCAPTURE if exclude else _WDA_NONE
        if user32.SetWindowDisplayAffinity(h_int, affinity):
            return True
        # Fallback for callers passing a child widget HWND (e.g. decorated Tk winfo_id): resolve GA_ROOT (2)
        root_hwnd = int(user32.GetAncestor(h_int, 2) or 0)
        if root_hwnd and root_hwnd != h_int and user32.IsWindow(root_hwnd):
            return bool(user32.SetWindowDisplayAffinity(root_hwnd, affinity))
        return False
    except Exception:
        return False
