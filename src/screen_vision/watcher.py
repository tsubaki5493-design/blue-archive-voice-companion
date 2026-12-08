"""
Background Screen Vision watcher, turn deduplicator, and proactive trigger engine.
----------------------------------------------------------------------------------
Always initializes with `enabled = False` and `paused = False`.
Supports two modes:
  - `active_chat`: reacts proactively to significant screen/title changes (with cooldown)
  - `econ_study`: detects prolonged inactivity/stuckness on the same problem and offers gentle check-ins
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable

import numpy as np

from src.screen_vision.config import sanitize_screen_vision_config
from src.screen_vision.win_capture import (
    CaptureFrame,
    capture_target,
    compute_frame_diff,
)

_MODE_PROFILES: dict[str, tuple[int, int]] = {
    "active_chat": (1280, 78),
    "econ_study": (1600, 90),
}
_POLL_INTERVAL_SEC = 1.5
_DEDUP_DIFF_THRESHOLD = 2.2
_STUCK_MOTION_THRESHOLD = 3.5


class ScreenWatcher:
    """Coordinates RAM-only screen capture, privacy guarding, turn dedup, and proactive triggers."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        is_busy_cb: Callable[[], bool] | None = None,
        on_proactive_trigger: Callable[[str, CaptureFrame], None] | None = None,
        on_status_change: Callable[[dict[str, Any]], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cfg: dict[str, Any] = sanitize_screen_vision_config(cfg)
        self._is_busy_cb = is_busy_cb
        self._on_proactive_trigger = on_proactive_trigger
        self._on_status_change = on_status_change
        self._on_log = on_log
        self._own_pids: set[int] = {os.getpid()}

        # CRITICAL PRIVACY INVARIANT: always starts OFF
        self._enabled: bool = False
        self._paused: bool = False

        self._target_label: str = self._initial_target_label(self._cfg)
        self._privacy_blocked: bool = False
        self._privacy_reason: str = ""
        self._last_diff: float = 0.0

        now = time.monotonic()
        self._stuck_since: float = now
        self._last_activity_at: float = now
        self._last_proactive_at: float | None = None
        self._last_error_log_at: float = 0.0

        self._last_poll_thumb: np.ndarray | None = None
        self._last_poll_title: str = ""
        self._last_sent_thumb: np.ndarray | None = None
        self._last_sent_title: str = ""
        self._last_sent_mode: str = ""

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_interval_sec: float = _POLL_INTERVAL_SEC

    @staticmethod
    def _initial_target_label(cfg: dict[str, Any]) -> str:
        if cfg.get("target_kind") == "window":
            proc = str(cfg.get("target_window_process") or "").strip()
            title = str(cfg.get("target_window_title") or "").strip()
            if proc and title:
                return f"🪟 {proc} — {title[:40]}"
            if title:
                return f"🪟 {title[:48]}"
            if proc:
                return f"🪟 {proc}"
            return "🪟 선택된 창"
        idx = int(cfg.get("target_monitor_index") or 0)
        return f"🖥️ 모니터 {idx + 1}"

    @staticmethod
    def _profile_for_mode(mode: str) -> tuple[int, int]:
        return _MODE_PROFILES.get(mode, (1280, 78))

    def _log(self, msg: str) -> None:
        cb = self._on_log
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def _emit_status(self) -> None:
        cb = self._on_status_change
        if cb is not None:
            try:
                cb(self.get_status())
            except Exception:
                pass

    def _is_busy(self) -> bool:
        cb = self._is_busy_cb
        if cb is None:
            return False
        try:
            return bool(cb())
        except Exception:
            return False

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def mode(self) -> str:
        with self._lock:
            return str(self._cfg.get("mode") or "active_chat")

    def _reset_tracking_locked(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        self._last_poll_thumb = None
        self._last_poll_title = ""
        self._last_sent_thumb = None
        self._last_sent_title = ""
        self._last_sent_mode = ""
        self._last_diff = 0.0
        self._stuck_since = ts
        self._last_activity_at = ts
        self._last_proactive_at = None
        self._privacy_blocked = False
        self._privacy_reason = ""

    def set_enabled(self, enabled: bool) -> None:
        want = bool(enabled)
        thread_to_join: threading.Thread | None = None
        changed = False

        with self._lock:
            if want == self._enabled:
                return
            changed = True
            self._enabled = want
            self._reset_tracking_locked()
            if want:
                self._paused = False
                self._stop_event = threading.Event()
                t = threading.Thread(
                    target=self._poll_loop,
                    name="ScreenVisionWatcher",
                    daemon=True,
                )
                self._thread = t
                t.start()
            else:
                self._paused = False
                self._stop_event.set()
                thread_to_join = self._thread
                self._thread = None

        if thread_to_join is not None and thread_to_join.is_alive() and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=3.0)

        if changed:
            self._emit_status()

    def set_paused(self, paused: bool) -> None:
        want = bool(paused)
        changed = False
        with self._lock:
            if self._paused != want:
                self._paused = want
                changed = True
                if not want:
                    self._stuck_since = time.monotonic()
        if changed:
            self._emit_status()

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            new_state = self._paused
            if not new_state:
                self._stuck_since = time.monotonic()
        self._emit_status()
        return new_state

    def set_mode(self, mode: str) -> None:
        norm = "econ_study" if str(mode or "").strip().lower() == "econ_study" else "active_chat"
        changed = False
        with self._lock:
            if self._cfg.get("mode") != norm:
                self._cfg["mode"] = norm
                self._stuck_since = time.monotonic()
                changed = True
        if changed:
            self._emit_status()

    def update_config(self, cfg: dict[str, Any]) -> None:
        clean = sanitize_screen_vision_config(cfg)
        with self._lock:
            old_target = (
                self._cfg.get("target_kind"),
                self._cfg.get("target_monitor_index"),
                self._cfg.get("target_window_title"),
                self._cfg.get("target_window_process"),
            )
            new_target = (
                clean.get("target_kind"),
                clean.get("target_monitor_index"),
                clean.get("target_window_title"),
                clean.get("target_window_process"),
            )
            self._cfg = clean
            if old_target != new_target:
                self._target_label = self._initial_target_label(clean)
                self._last_poll_thumb = None
                self._last_poll_title = ""
                self._last_sent_thumb = None
                self._last_sent_title = ""
                self._stuck_since = time.monotonic()
        self._emit_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            stuck_elapsed = 0.0
            if (
                self._enabled
                and not self._paused
                and not self._privacy_blocked
                and self._cfg.get("mode") == "econ_study"
            ):
                stuck_elapsed = max(0.0, round(now - self._stuck_since, 2))
            return {
                "enabled": self._enabled,
                "paused": self._paused,
                "mode": str(self._cfg.get("mode") or "active_chat"),
                "target_label": self._target_label,
                "privacy_blocked": self._privacy_blocked,
                "privacy_reason": self._privacy_reason,
                "last_diff": round(float(self._last_diff), 2),
                "stuck_elapsed_sec": stuck_elapsed,
            }

    def mark_turn_activity(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._last_activity_at = now
            self._stuck_since = now

    def _update_privacy_state(
        self,
        blocked: bool,
        reason: str,
        target_label: str = "",
    ) -> bool:
        changed = False
        with self._lock:
            if target_label and target_label != self._target_label:
                self._target_label = target_label
                changed = True
            if self._privacy_blocked != blocked or self._privacy_reason != reason:
                self._privacy_blocked = blocked
                self._privacy_reason = reason
                changed = True
        if changed:
            self._emit_status()
        return changed

    def capture_for_user_turn(self, *, force_attach: bool = False) -> CaptureFrame | None:
        """
        Capture a frame for an active user/ping turn.
        Returns `None` when disabled or paused.
        Returns a privacy-blocked frame (`jpeg_bytes=b""`, `blocked_by_privacy=True`) when a sensitive window is active.
        Returns a deduplicated frame (`jpeg_bytes=b""`, `deduplicated=True`) when identical to the last sent frame.
        """
        with self._lock:
            if not self._enabled or self._paused:
                return None
            cfg = dict(self._cfg)
            own_pids = set(self._own_pids)

        mode = str(cfg.get("mode") or "active_chat")
        max_w, qual = self._profile_for_mode(mode)

        try:
            frame = capture_target(
                cfg,
                max_width=max_w,
                quality=qual,
                check_privacy=True,
                own_pids=own_pids,
            )
        except Exception as exc:
            self._log(f"⚠️ [화면 공유] 캡처 실패: {exc}")
            return None

        if frame.blocked_by_privacy:
            self._update_privacy_state(True, frame.privacy_reason, frame.target_label)
            return frame

        self._update_privacy_state(False, "", frame.target_label)

        now = time.monotonic()
        with self._lock:
            if (
                bool(cfg.get("dedup_identical_turns", True))
                and not force_attach
                and self._last_sent_thumb is not None
            ):
                diff = compute_frame_diff(self._last_sent_thumb, frame.thumb_gray)
                self._last_diff = diff
                if (
                    diff < _DEDUP_DIFF_THRESHOLD
                    and frame.active_title == self._last_sent_title
                    and mode == self._last_sent_mode
                ):
                    self._stuck_since = now
                    self._last_activity_at = now
                    return CaptureFrame(
                        jpeg_bytes=b"",
                        width=frame.width,
                        height=frame.height,
                        thumb_gray=frame.thumb_gray,
                        active_title=frame.active_title,
                        active_process=frame.active_process,
                        target_label=frame.target_label,
                        captured_at=frame.captured_at,
                        blocked_by_privacy=False,
                        privacy_reason="",
                        deduplicated=True,
                    )

            self._last_sent_thumb = frame.thumb_gray
            self._last_sent_title = frame.active_title
            self._last_sent_mode = mode
            self._last_poll_thumb = frame.thumb_gray
            self._last_poll_title = frame.active_title
            self._stuck_since = now
            self._last_activity_at = now

        return frame

    def capture_for_instant_look(self) -> CaptureFrame | None:
        """
        Explicit one-shot capture ("👀 지금 봐!").
        Works even when watcher is disabled or paused, bypasses dedup,
        and still enforces privacy guard.
        """
        with self._lock:
            cfg = dict(self._cfg)
            own_pids = set(self._own_pids)

        mode = str(cfg.get("mode") or "active_chat")
        max_w, qual = self._profile_for_mode(mode)

        try:
            frame = capture_target(
                cfg,
                max_width=max_w,
                quality=qual,
                check_privacy=True,
                own_pids=own_pids,
            )
        except Exception as exc:
            self._log(f"⚠️ [지금 봐!] 화면 캡처 실패: {exc}")
            return None

        if frame.blocked_by_privacy:
            self._update_privacy_state(True, frame.privacy_reason, frame.target_label)
            return frame

        self._update_privacy_state(False, "", frame.target_label)

        now = time.monotonic()
        with self._lock:
            self._last_sent_thumb = frame.thumb_gray
            self._last_sent_title = frame.active_title
            self._last_sent_mode = mode
            self._last_poll_thumb = frame.thumb_gray
            self._last_poll_title = frame.active_title
            self._stuck_since = now
            self._last_activity_at = now

        return frame

    def _poll_loop(self) -> None:
        with self._lock:
            stop_ev = self._stop_event
        while not stop_ev.is_set():
            try:
                self._poll_once()
            except Exception as exc:
                now = time.monotonic()
                should_log = False
                with self._lock:
                    if now - self._last_error_log_at >= 15.0:
                        self._last_error_log_at = now
                        should_log = True
                if should_log:
                    self._log(f"⚠️ [화면 감시] 폴링 오류: {exc}")
            stop_ev.wait(timeout=self._poll_interval_sec)

    def _poll_once(self, now: float | None = None) -> str | None:
        """Execute a single background watcher check tick (safe for direct unit testing)."""
        ts = time.monotonic() if now is None else float(now)

        with self._lock:
            if not self._enabled or self._paused:
                return None
            cfg = dict(self._cfg)
            own_pids = set(self._own_pids)

        if self._is_busy():
            with self._lock:
                self._stuck_since = ts
            return None

        try:
            probe = capture_target(
                cfg,
                max_width=640,
                quality=60,
                check_privacy=True,
                own_pids=own_pids,
            )
        except Exception as exc:
            should_log = False
            with self._lock:
                if ts - self._last_error_log_at >= 15.0:
                    self._last_error_log_at = ts
                    should_log = True
            if should_log:
                self._log(f"⚠️ [화면 감시] 대상 캡처 실패: {exc}")
            return None

        if probe.blocked_by_privacy:
            with self._lock:
                self._stuck_since = ts
            self._update_privacy_state(True, probe.privacy_reason, probe.target_label)
            return "privacy_blocked"

        self._update_privacy_state(False, "", probe.target_label)

        mode = str(cfg.get("mode") or "active_chat")

        with self._lock:
            if self._last_poll_thumb is None:
                self._last_poll_thumb = probe.thumb_gray
                self._last_poll_title = probe.active_title
                self._last_diff = 0.0
                self._stuck_since = ts
                return "baseline"

            if mode == "active_chat":
                ref_thumb = self._last_sent_thumb if self._last_sent_thumb is not None else self._last_poll_thumb
                ref_title = self._last_sent_title if self._last_sent_thumb is not None else self._last_poll_title
                diff = compute_frame_diff(ref_thumb, probe.thumb_gray)
                title_changed = bool(probe.active_title and ref_title and probe.active_title != ref_title)
                self._last_diff = diff
                self._last_poll_thumb = probe.thumb_gray
                self._last_poll_title = probe.active_title

                if not bool(cfg.get("active_chat_auto_react", True)):
                    return None
                threshold = float(cfg.get("active_chat_change_threshold", 12.0))
                cooldown = float(cfg.get("active_chat_cooldown_sec", 14.0))
                cooldown_ok = self._last_proactive_at is None or (ts - self._last_proactive_at) >= cooldown
                if not ((diff >= threshold or title_changed) and cooldown_ok):
                    return None
                trigger_kind = "screen_react"
            else:
                # econ_study mode: track prolonged inactivity on the same screen/title
                diff = compute_frame_diff(self._last_poll_thumb, probe.thumb_gray)
                title_changed = probe.active_title != self._last_poll_title
                self._last_diff = diff
                self._last_poll_thumb = probe.thumb_gray
                self._last_poll_title = probe.active_title

                if diff >= _STUCK_MOTION_THRESHOLD or title_changed:
                    self._stuck_since = ts
                    return None
                if not bool(cfg.get("study_stuck_enabled", True)):
                    return None
                stuck_sec = float(cfg.get("study_stuck_sec", 210.0))
                cooldown = float(cfg.get("study_stuck_cooldown_sec", 180.0))
                elapsed = ts - self._stuck_since
                cooldown_ok = self._last_proactive_at is None or (ts - self._last_proactive_at) >= cooldown
                if not (elapsed >= stuck_sec and cooldown_ok):
                    return None
                trigger_kind = "study_checkin"

        # Re-check busy & enabled state before capturing full-resolution frame
        if self._is_busy():
            with self._lock:
                self._stuck_since = ts
            return None
        with self._lock:
            if not self._enabled or self._paused:
                return None

        max_w, qual = self._profile_for_mode(mode)
        try:
            full_frame = capture_target(
                cfg,
                max_width=max_w,
                quality=qual,
                check_privacy=True,
                own_pids=own_pids,
            )
        except Exception as exc:
            self._log(f"⚠️ [화면 감시] 고화질 캡처 실패: {exc}")
            return None

        if full_frame.blocked_by_privacy:
            with self._lock:
                self._stuck_since = ts
            self._update_privacy_state(True, full_frame.privacy_reason, full_frame.target_label)
            return "privacy_blocked"

        with self._lock:
            if not self._enabled or self._paused:
                return None
            self._last_sent_thumb = full_frame.thumb_gray
            self._last_sent_title = full_frame.active_title
            self._last_sent_mode = mode
            self._last_poll_thumb = full_frame.thumb_gray
            self._last_poll_title = full_frame.active_title
            self._last_proactive_at = ts
            self._stuck_since = ts

        cb = self._on_proactive_trigger
        if cb is not None:
            try:
                cb(trigger_kind, full_frame)
            except Exception as exc:
                self._log(f"⚠️ [화면 감시] 트리거 콜백 오류 ({trigger_kind}): {exc}")

        return trigger_kind

    def close(self) -> None:
        """Cleanly stop the background polling thread."""
        self.set_enabled(False)
