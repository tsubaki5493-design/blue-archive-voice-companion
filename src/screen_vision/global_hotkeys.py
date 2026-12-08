"""
Official Windows global hotkey manager via `user32.RegisterHotKey`.
-------------------------------------------------------------------
Uses ONLY official Win32 `RegisterHotKey` / `UnregisterHotKey` + a clean
daemon thread `GetMessageW` loop. Never installs low-level keyboard hooks.
"""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Callable

if os.name == "nt":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]


DEFAULT_HOTKEYS: dict[str, str] = {
    "toggle_share": "Ctrl+Shift+S",
    "instant_look": "Ctrl+Shift+V",
    "toggle_overlay": "Ctrl+Shift+B",
}

_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_WIN = 0x0008
_MOD_NOREPEAT = 0x4000

_WM_QUIT = 0x0012
_WM_HOTKEY = 0x0312
_PM_NOREMOVE = 0x0000

_NAMED_VKS: dict[str, int] = {
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "pause": 0x13,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
}


def _parse_hotkey_spec(spec: str) -> tuple[int, int] | None:
    """Parse a human hotkey string like `'Ctrl+Shift+S'` into `(modifiers, vk_code)`."""
    if not isinstance(spec, str) or not spec.strip():
        return None
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    if not parts:
        return None

    mods = _MOD_NOREPEAT
    vk: int | None = None

    for token in parts:
        low = token.lower()
        if low in ("ctrl", "control"):
            mods |= _MOD_CONTROL
        elif low == "shift":
            mods |= _MOD_SHIFT
        elif low == "alt":
            mods |= _MOD_ALT
        elif low in ("win", "super", "meta"):
            mods |= _MOD_WIN
        else:
            if vk is not None:
                return None
            if len(token) == 1 and token.isascii() and token.isalnum():
                vk = ord(token.upper())
            elif low in _NAMED_VKS:
                vk = _NAMED_VKS[low]
            else:
                return None

    if vk is None:
        return None
    return (mods, vk)


if os.name == "nt":
    _DLL_LOCK = threading.Lock()
    _USER32 = None
    _KERNEL32 = None

    def _get_hk_dlls():
        global _USER32, _KERNEL32
        if _USER32 is not None and _KERNEL32 is not None:
            return _USER32, _KERNEL32
        with _DLL_LOCK:
            if _USER32 is None:
                u32 = ctypes.WinDLL("user32", use_last_error=True)
                u32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
                u32.RegisterHotKey.restype = wintypes.BOOL
                u32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
                u32.UnregisterHotKey.restype = wintypes.BOOL
                u32.GetMessageW.argtypes = [
                    ctypes.POINTER(wintypes.MSG),
                    wintypes.HWND,
                    wintypes.UINT,
                    wintypes.UINT,
                ]
                u32.GetMessageW.restype = wintypes.BOOL
                u32.PeekMessageW.argtypes = [
                    ctypes.POINTER(wintypes.MSG),
                    wintypes.HWND,
                    wintypes.UINT,
                    wintypes.UINT,
                    wintypes.UINT,
                ]
                u32.PeekMessageW.restype = wintypes.BOOL
                u32.PostThreadMessageW.argtypes = [
                    wintypes.DWORD,
                    wintypes.UINT,
                    wintypes.WPARAM,
                    wintypes.LPARAM,
                ]
                u32.PostThreadMessageW.restype = wintypes.BOOL
                _USER32 = u32
            if _KERNEL32 is None:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.GetCurrentThreadId.argtypes = []
                k32.GetCurrentThreadId.restype = wintypes.DWORD
                _KERNEL32 = k32
        return _USER32, _KERNEL32


class GlobalHotkeyManager:
    """Manages official Windows global hotkeys on a dedicated daemon message-loop thread."""

    def __init__(
        self,
        on_log: Callable[[str], None] | None = None,
        hotkeys: dict[str, str] | None = None,
    ) -> None:
        self._on_log = on_log
        self._hotkeys = dict(DEFAULT_HOTKEYS)
        if isinstance(hotkeys, dict):
            for k, v in hotkeys.items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    self._hotkeys[k.strip()] = v.strip()

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._running: bool = False
        self._stop_event: threading.Event | None = None
        self._queue_ready_evt: threading.Event | None = None

    def _log(self, msg: str) -> None:
        cb = self._on_log
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._running and self._thread is not None and self._thread.is_alive())

    def start(self, callbacks: dict[str, Callable[[], None]]) -> dict[str, bool]:
        """
        Start the Win32 message-loop thread and register all requested hotkeys.
        Returns `{action_name: registered_ok}` for each key in `callbacks`.
        """
        if not isinstance(callbacks, dict):
            callbacks = {}
        self.stop()

        if os.name != "nt":
            return {name: False for name in callbacks}

        ready_evt = threading.Event()
        queue_ready_evt = threading.Event()
        stop_ev = threading.Event()
        reg_results: dict[str, bool] = {name: False for name in callbacks}
        cb_copy = {str(k): v for k, v in callbacks.items() if callable(v)}

        with self._lock:
            self._stop_event = stop_ev
            self._queue_ready_evt = queue_ready_evt
            self._thread_id = 0
            self._running = True
            t = threading.Thread(
                target=self._run_loop,
                args=(cb_copy, reg_results, ready_evt, queue_ready_evt, stop_ev),
                name="ScreenVisionGlobalHotkeys",
                daemon=True,
            )
            self._thread = t
            t.start()

        ready_evt.wait(timeout=2.5)
        with self._lock:
            return dict(reg_results)

    def _run_loop(
        self,
        callbacks: dict[str, Callable[[], None]],
        reg_results: dict[str, bool],
        ready_evt: threading.Event,
        queue_ready_evt: threading.Event,
        stop_ev: threading.Event,
    ) -> None:
        user32, kernel32 = _get_hk_dlls()
        tid = int(kernel32.GetCurrentThreadId())
        registered_ids: dict[int, tuple[str, Callable[[], None]]] = {}
        cur_thread = threading.current_thread()

        # Force Windows to allocate a message queue for this thread before signaling readiness
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_NOREMOVE)

        with self._lock:
            if self._thread is cur_thread:
                self._thread_id = tid
        queue_ready_evt.set()

        try:
            next_id = 1
            for name, cb in callbacks.items():
                if stop_ev.is_set():
                    break
                spec = self._hotkeys.get(name, name)
                parsed = _parse_hotkey_spec(spec)
                if parsed is None:
                    with self._lock:
                        reg_results[name] = False
                    self._log(f"⚠️ [단축키] 잘못된 단축키 형식: {name}={spec}")
                    continue
                mods, vk = parsed
                hk_id = next_id
                next_id += 1
                ok = bool(user32.RegisterHotKey(None, hk_id, mods, vk))
                with self._lock:
                    reg_results[name] = ok
                if ok:
                    registered_ids[hk_id] = (name, cb)
                else:
                    err = ctypes.get_last_error()
                    self._log(f"⚠️ [단축키] {spec} 등록 실패 (다른 앱이 사용 중일 수 있음, err={err})")

            ready_evt.set()

            while not stop_ev.is_set():
                ret = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                if ret <= 0 or stop_ev.is_set():
                    break
                if msg.message == _WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    entry = registered_ids.get(hk_id)
                    if entry is not None:
                        action_name, action_cb = entry
                        try:
                            action_cb()
                        except Exception as exc:
                            self._log(f"⚠️ [단축키] '{action_name}' 콜백 오류: {exc}")
        finally:
            for hk_id in list(registered_ids.keys()):
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
            with self._lock:
                if self._thread is cur_thread:
                    self._running = False
                    self._thread_id = 0
                    self._thread = None
                    if self._stop_event is stop_ev:
                        self._stop_event = None
                    if self._queue_ready_evt is queue_ready_evt:
                        self._queue_ready_evt = None
            queue_ready_evt.set()
            ready_evt.set()

    def stop(self) -> None:
        """Stop the global hotkey loop cleanly and unregister all hotkeys."""
        with self._lock:
            t = self._thread
            tid = self._thread_id
            stop_ev = self._stop_event
            q_ready = self._queue_ready_evt
            if stop_ev is not None:
                stop_ev.set()

        if t is None:
            with self._lock:
                self._running = False
                self._thread_id = 0
            return

        if os.name == "nt" and not tid and q_ready is not None and t.is_alive() and t is not threading.current_thread():
            q_ready.wait(timeout=0.5)
            with self._lock:
                if self._thread is t:
                    tid = self._thread_id

        if os.name == "nt" and tid:
            try:
                user32, _ = _get_hk_dlls()
                user32.PostThreadMessageW(tid, _WM_QUIT, 0, 0)
            except Exception:
                pass

        if t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.5)
            # Retry WM_QUIT once if thread was still entering GetMessageW
            if t.is_alive() and os.name == "nt":
                with self._lock:
                    tid2 = self._thread_id if self._thread is t else tid
                if tid2:
                    try:
                        user32, _ = _get_hk_dlls()
                        user32.PostThreadMessageW(tid2, _WM_QUIT, 0, 0)
                    except Exception:
                        pass
                    t.join(timeout=1.5)

        with self._lock:
            if self._thread is t:
                self._thread = None
                self._running = False
                self._thread_id = 0
                if self._stop_event is stop_ev:
                    self._stop_event = None
                if self._queue_ready_evt is q_ready:
                    self._queue_ready_evt = None
