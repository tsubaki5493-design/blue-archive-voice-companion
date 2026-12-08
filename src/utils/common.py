"""
Shared Safe I/O, Security, Numeric Coercion & Label Normalization Utilities
---------------------------------------------------------------------------
Single source of truth for utilities previously duplicated across controller,
extractor, and tool modules:
  - `atomic_write_json` / `atomic_write_bytes` (symlink & NUL-byte safe, Windows retry)
  - `validate_fish_api_url` (strict HTTPS-only `api.fish.audio` SSRF guard)
  - `redact_secrets_safe` (delegates to `app_paths.redact_secrets` with compact fallback)
  - `safe_float` / `safe_int` / `as_dict`
  - `normalize_quant_label` / `normalize_drama3_gpu_choice`
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote, urlparse

_FALLBACK_REDACT_PATS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"ba_drama3_[A-Za-z0-9_-]{8,}"), "[REDACTED]"),
    (re.compile(r"(?i)(Bearer\s+)[^\s\"',;}\]]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:x-goog-api-key|x-api-key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',;}\]]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)([?&](?:api_)?key=)[^&\s\"']+"), r"\1[REDACTED]"),
    (
        re.compile(
            r'("(?:fish_api_key|gemini_api_key|claude_api_key|openai_api_key|fish_mcp_oauth_data|'
            r'colab_s2pro_api_key|colab_drama3_api_key|access_token|refresh_token|client_secret|id_token)"\s*:\s*")[^"]*(")'
        ),
        r"\1[REDACTED]\2",
    ),
    (re.compile(r"dpapi:[A-Za-z0-9+/=]{16,}"), "dpapi:[REDACTED]"),
)

VALID_DRAMA3_GPU_CHOICES: tuple[str, ...] = ("G4", "A100", "H100")


def redact_secrets_safe(text: Any, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, Bearer tokens, and DPAPI blobs using `app_paths.redact_secrets` with safe fallback."""
    s = str(text or "")
    if not s:
        return s
    try:
        from src.utils import app_paths as _ap

        fn = getattr(_ap, "redact_secrets", None)
        if callable(fn):
            return str(fn(s, extra_secrets=extra_secrets))
    except Exception:
        pass
    out = s
    for sec in extra_secrets:
        tok = str(sec or "").strip()
        if len(tok) >= 8:
            out = out.replace(tok, "[REDACTED]")
    for pat, repl in _FALLBACK_REDACT_PATS:
        out = pat.sub(repl, out)
    return out


def validate_fish_api_url(url: str) -> str:
    """Enforce HTTPS-only requests strictly pinned to `api.fish.audio` (blocks SSRF / scheme downgrade / traversal)."""
    raw = str(url or "").strip()
    if not raw or "\\" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Blocked malformed or control-char URL: {url!r}")
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    decoded_path = unquote(parsed.path)
    if (
        parsed.scheme != "https"
        or host != "api.fish.audio"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
        or "\\" in decoded_path
        or ".." in decoded_path.split("/")
    ):
        raise ValueError(f"Blocked non-Fish-Audio or insecure URL: {url!r}")
    return raw


def atomic_write_json(
    target: Path,
    data: Any,
    *,
    prefix: str = ".tmp_",
    suffix: str = ".tmp",
    harden_parent: bool = False,
    chmod_600: bool = False,
    fsync: bool = True,
    retries: int = 6,
    retry_base_sec: float = 0.04,
    allow_nan: bool = True,
    sort_keys: bool = False,
) -> Path:
    """Atomically write UTF-8 JSON via temp file + `os.replace()` with symlink/NUL-byte guards and Windows retries."""
    if "\x00" in str(target):
        raise ValueError("Path contains NUL byte")
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if harden_parent:
        from src.utils.app_paths import harden_user_data_acl

        harden_user_data_acl(target.parent)

    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=allow_nan, sort_keys=sort_keys)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(target.parent))
    fd_closed = False
    try:
        if chmod_600:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd_closed = True
            fh.write(payload)
            fh.flush()
            if fsync:
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        last_err: Exception | None = None
        for attempt in range(max(1, int(retries))):
            try:
                os.replace(tmp_name, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(retry_base_sec * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def atomic_write_bytes(
    target: Path,
    payload: bytes,
    *,
    prefix: str = ".tmp_",
    suffix: str = ".tmp",
    chmod_600: bool = False,
    retries: int = 6,
    retry_base_sec: float = 0.03,
) -> Path:
    """Atomically write binary bytes via temp file + `os.replace()` with symlink/NUL-byte guards and Windows retries."""
    if "\x00" in str(target):
        raise ValueError("Invalid target path containing NUL byte")
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(target.parent))
    fd_closed = False
    try:
        if chmod_600:
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "wb") as fh:
            fd_closed = True
            fh.write(payload)
            fh.flush()
        last_err: Exception | None = None
        for attempt in range(max(1, int(retries))):
            try:
                os.replace(tmp_name, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(retry_base_sec * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def safe_float(
    val: Any,
    default: float = 0.0,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    """Coerce `val` to a finite float (rejecting bool/None/NaN/Inf), optionally clamping to `[min_val, max_val]`."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    if min_val is not None:
        f = max(min_val, f)
    if max_val is not None:
        f = min(max_val, f)
    return f


def safe_int(
    val: Any,
    default: int = 0,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """Coerce `val` to an int (rejecting bool/None/non-finite floats), optionally clamping to `[min_val, max_val]`."""
    if isinstance(val, bool) or val is None:
        return default
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return default
        n = int(val)
    except (TypeError, ValueError):
        return default
    if min_val is not None:
        n = max(min_val, n)
    if max_val is not None:
        n = min(max_val, n)
    return n


def as_dict(val: Any) -> dict[str, Any]:
    """Return `val` if it is a `dict`, otherwise an empty dict."""
    return val if isinstance(val, dict) else {}


def normalize_quant_label(raw_quant: Any, *, max_len: int = 16) -> str:
    """Normalize a Colab / TTS quantization string (`bf16`, `fp8`, `fp16`, `none`, etc.) into a concise badge."""
    raw = str(raw_quant or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if low in ("none", "bf16", "bfloat16", "pure_bf16"):
        return "BF16"
    if "fp8" in low or "w8a8" in low or low == "float8":
        return "FP8"
    if "fp16" in low:
        return "FP16"
    cleaned = "".join(ch for ch in raw if ord(ch) >= 32 and ord(ch) != 127).strip()
    return cleaned.upper()[:max_len]


def normalize_drama3_gpu_choice(
    raw: Any,
    *,
    default: str = "G4",
    choices: Sequence[tuple[str, str]] = (),
) -> str:
    """Normalize a Drama 3 GPU choice strictly into `("G4", "A100", "H100")` (default `"G4"`)."""
    fb = str(default or "G4").strip().upper()
    if fb not in VALID_DRAMA3_GPU_CHOICES:
        fb = "G4"
    txt = str(raw or "").strip()
    if not txt:
        return fb
    up = txt.upper()
    for code, label in choices:
        if up == code or txt == label or up == label.upper():
            return code
    if re.search(r"\bG4\b", up) or "PRO 6000" in up or "BLACKWELL" in up:
        return "G4"
    if "H100" in up:
        return "H100"
    if "A100" in up:
        return "A100"
    return fb


def soft_limit_pcm_f32(
    audio_f32: Any,
    *,
    knee: float = 0.82,
    ceiling: float = 0.95,
) -> Any:
    """
    Transparent soft-knee peak limiter for float32 audio.
    Leaves signals with `|x| <= knee` bit-identical while smoothly compressing loud peaks
    toward `ceiling` via `tanh` so loud exclamations or >1.0x volume never hard-clip.
    """
    import numpy as np

    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.size == 0:
        return arr
    k = float(max(0.5, min(0.92, knee)))
    c = float(max(k + 0.02, min(0.985, ceiling)))
    abs_x = np.abs(arr)
    if float(np.max(abs_x)) <= k:
        return arr
    out = arr.copy()
    mask = abs_x > k
    headroom = c - k
    over = (abs_x[mask] - k) / headroom
    out[mask] = np.sign(arr[mask]) * (k + headroom * np.tanh(over))
    return out

