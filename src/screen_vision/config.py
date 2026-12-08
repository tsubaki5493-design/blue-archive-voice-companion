"""
Local-only persistent configuration for Screen Vision & Economics Study Mode.
----------------------------------------------------------------------------
Stores settings strictly in `%LOCALAPPDATA%\\VoiceCompanionData\\screen_vision_config.json`
using atomic temp-file replacement and user-only ACL hardening.
Never mutates `config.json`.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.utils.app_paths import get_user_data_dir, harden_user_data_acl

SCREEN_VISION_CFG_FILENAME = "screen_vision_config.json"
MAX_SCREEN_VISION_CFG_BYTES = 512 * 1024
_CFG_IO_LOCK = threading.RLock()

# Built-in privacy guard patterns (matched case-insensitively against window title & process name).
DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    # Password managers & OS security dialogs
    "1password",
    "bitwarden",
    "keepass",
    "keepassxc",
    "lastpass",
    "dashlane",
    "enpass",
    "credential manager",
    "windows security",
    "user account control",
    "자격 증명 관리자",
    "사용자 계정 컨트롤",
    "windows 보안",
    "consent.exe",
    "credentialuibroker.exe",
    # Korean & global banking, certificates, payments, and login screens
    "공동인증서",
    "금융인증서",
    "공인인증서",
    "은행",
    "bank",
    "뱅킹",
    "결제",
    "checkout",
    "카드결제",
    "토스뱅크",
    "국민은행",
    "신한은행",
    "우리은행",
    "하나은행",
    "농협",
    "카카오뱅크",
    "케이뱅크",
    "증권",
    "비밀번호",
    "password",
    "sign in",
    "로그인",
)

DEFAULT_SCREEN_VISION_CONFIG: dict[str, Any] = {
    "mode": "active_chat",  # "active_chat" | "econ_study"
    "target_kind": "monitor",  # "monitor" | "window"
    "target_monitor_index": 0,
    "target_window_title": "",
    "target_window_process": "",
    "active_chat_auto_react": True,
    "active_chat_change_threshold": 12.0,
    "active_chat_cooldown_sec": 14.0,
    "study_stuck_enabled": True,
    "study_stuck_sec": 210.0,
    "study_stuck_cooldown_sec": 180.0,
    "study_board_auto_open": True,
    "dedup_identical_turns": True,
    "hotkeys_enabled": True,
    "privacy_auto_pause": True,
    "privacy_denylist": [],
    "mini_overlay_enabled": False,
    "mini_overlay_x": None,
    "mini_overlay_y": None,
    "mini_overlay_alpha": 0.90,
}

_VALID_MODES = frozenset({"active_chat", "econ_study"})
_VALID_TARGET_KINDS = frozenset({"monitor", "window"})


def get_screen_vision_config_path() -> Path:
    """Return `%LOCALAPPDATA%\\VoiceCompanionData\\screen_vision_config.json`."""
    return get_user_data_dir() / SCREEN_VISION_CFG_FILENAME


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isfinite(float(val)):
            return bool(val)
        return default
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "y", "on"):
            return True
        if low in ("0", "false", "no", "n", "off"):
            return False
    return default


def _coerce_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    iv = int(round(num))
    return max(lo, min(hi, iv))


def _coerce_opt_int(val: Any, lo: int, hi: int) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    iv = int(round(num))
    return max(lo, min(hi, iv))


def _coerce_float(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


def _coerce_str(val: Any, default: str = "", max_len: int = 512) -> str:
    if not isinstance(val, str):
        return default
    cleaned = "".join(ch for ch in val if ord(ch) >= 32 or ch == "\t").strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
    return cleaned


def _coerce_denylist(val: Any) -> list[str]:
    if not isinstance(val, (list, tuple, set)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        if not isinstance(item, str):
            continue
        cleaned = _coerce_str(item, max_len=128)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= 200:
            break
    return out


def sanitize_screen_vision_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate, coerce, and clamp a Screen Vision configuration dict."""
    src = raw if isinstance(raw, dict) else {}
    out = deepcopy(DEFAULT_SCREEN_VISION_CONFIG)

    mode = str(src.get("mode", out["mode"]) or "").strip().lower()
    out["mode"] = mode if mode in _VALID_MODES else "active_chat"

    tkind = str(src.get("target_kind", out["target_kind"]) or "").strip().lower()
    out["target_kind"] = tkind if tkind in _VALID_TARGET_KINDS else "monitor"

    out["target_monitor_index"] = _coerce_int(
        src.get("target_monitor_index"),
        DEFAULT_SCREEN_VISION_CONFIG["target_monitor_index"],
        0,
        31,
    )
    out["target_window_title"] = _coerce_str(src.get("target_window_title"), "", max_len=512)
    out["target_window_process"] = _coerce_str(src.get("target_window_process"), "", max_len=256)

    out["active_chat_auto_react"] = _coerce_bool(
        src.get("active_chat_auto_react"),
        DEFAULT_SCREEN_VISION_CONFIG["active_chat_auto_react"],
    )
    out["active_chat_change_threshold"] = round(
        _coerce_float(
            src.get("active_chat_change_threshold"),
            DEFAULT_SCREEN_VISION_CONFIG["active_chat_change_threshold"],
            3.0,
            45.0,
        ),
        2,
    )
    out["active_chat_cooldown_sec"] = round(
        _coerce_float(
            src.get("active_chat_cooldown_sec"),
            DEFAULT_SCREEN_VISION_CONFIG["active_chat_cooldown_sec"],
            5.0,
            120.0,
        ),
        2,
    )

    out["study_stuck_enabled"] = _coerce_bool(
        src.get("study_stuck_enabled"),
        DEFAULT_SCREEN_VISION_CONFIG["study_stuck_enabled"],
    )
    out["study_stuck_sec"] = round(
        _coerce_float(
            src.get("study_stuck_sec"),
            DEFAULT_SCREEN_VISION_CONFIG["study_stuck_sec"],
            45.0,
            900.0,
        ),
        2,
    )
    out["study_stuck_cooldown_sec"] = round(
        _coerce_float(
            src.get("study_stuck_cooldown_sec"),
            DEFAULT_SCREEN_VISION_CONFIG["study_stuck_cooldown_sec"],
            60.0,
            900.0,
        ),
        2,
    )
    out["study_board_auto_open"] = _coerce_bool(
        src.get("study_board_auto_open"),
        DEFAULT_SCREEN_VISION_CONFIG["study_board_auto_open"],
    )

    out["dedup_identical_turns"] = _coerce_bool(
        src.get("dedup_identical_turns"),
        DEFAULT_SCREEN_VISION_CONFIG["dedup_identical_turns"],
    )
    out["hotkeys_enabled"] = _coerce_bool(
        src.get("hotkeys_enabled"),
        DEFAULT_SCREEN_VISION_CONFIG["hotkeys_enabled"],
    )
    out["privacy_auto_pause"] = _coerce_bool(
        src.get("privacy_auto_pause"),
        DEFAULT_SCREEN_VISION_CONFIG["privacy_auto_pause"],
    )
    out["privacy_denylist"] = _coerce_denylist(src.get("privacy_denylist"))

    out["mini_overlay_enabled"] = _coerce_bool(
        src.get("mini_overlay_enabled"),
        DEFAULT_SCREEN_VISION_CONFIG["mini_overlay_enabled"],
    )
    out["mini_overlay_x"] = _coerce_opt_int(src.get("mini_overlay_x"), -16000, 16000)
    out["mini_overlay_y"] = _coerce_opt_int(src.get("mini_overlay_y"), -16000, 16000)
    out["mini_overlay_alpha"] = round(
        _coerce_float(
            src.get("mini_overlay_alpha"),
            DEFAULT_SCREEN_VISION_CONFIG["mini_overlay_alpha"],
            0.45,
            1.0,
        ),
        3,
    )
    return out


def load_screen_vision_config() -> dict[str, Any]:
    """Load and sanitize Screen Vision config from user data dir (returns defaults if missing/corrupt)."""
    with _CFG_IO_LOCK:
        path = get_screen_vision_config_path()
        try:
            if path.is_symlink() or not path.is_file():
                return sanitize_screen_vision_config(None)
            if path.stat().st_size > MAX_SCREEN_VISION_CFG_BYTES:
                return sanitize_screen_vision_config(None)
            with open(path, "rb") as fh:
                raw_bytes = fh.read(MAX_SCREEN_VISION_CFG_BYTES + 1)
            if len(raw_bytes) > MAX_SCREEN_VISION_CFG_BYTES:
                return sanitize_screen_vision_config(None)
            parsed = json.loads(raw_bytes.decode("utf-8-sig"))
            if not isinstance(parsed, dict):
                return sanitize_screen_vision_config(None)
            return sanitize_screen_vision_config(parsed)
        except Exception:
            return sanitize_screen_vision_config(None)


def save_screen_vision_config(cfg: dict[str, Any]) -> bool:
    """
    Atomically persist Screen Vision config to `%LOCALAPPDATA%\\VoiceCompanionData\\screen_vision_config.json`.
    Uses a temporary file + `os.replace()` + `harden_user_data_acl()`. Never touches `config.json`.
    """
    with _CFG_IO_LOCK:
        tmp_name: str | None = None
        fd: int | None = None
        fd_closed = False
        try:
            clean = sanitize_screen_vision_config(cfg)
            target = get_screen_vision_config_path()
            if "\x00" in str(target) or target.is_symlink():
                return False

            target.parent.mkdir(parents=True, exist_ok=True)
            harden_user_data_acl(target.parent)

            payload = json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            fd, tmp_name = tempfile.mkstemp(prefix=".sv_cfg_", suffix=".tmp", dir=str(target.parent))
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd_closed = True
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

            last_perm_err: Exception | None = None
            for attempt in range(6):
                try:
                    os.replace(tmp_name, target)
                    last_perm_err = None
                    break
                except PermissionError as exc:
                    last_perm_err = exc
                    time.sleep(0.04 * (attempt + 1))
            if last_perm_err is not None:
                raise last_perm_err

            harden_user_data_acl(target)
            return True
        except Exception:
            if fd is not None and not fd_closed:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return False
        finally:
            if tmp_name and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
