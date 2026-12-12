"""
Colab S2-Pro, Colab Drama 3 & Voice Reader Studio Bridge Mixin (`BridgeColabMixin`)
-----------------------------------------------------------------------------------
Extracted from `aru_fish_bridge.py` (Phase 3 modularization). Public Core safe: resolves
optional Local Pro backends (`colab_s2pro_backend`, `colab_drama3_backend`,
`script_persona_adapter`) dynamically via `_br_attr(...)` with zero direct Local Pro imports.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Sequence

from src.controller.bridge_directing import (
    FISH_PCM_SR,
    ROOT_DIR,
    _br_attr,
    _is_voice_reader_available,
)
from src.controller.persona_trait_weights import get_character_trait_profile
from src.controller.gemini_connector import (
    GEMINI_API_MODELS,
    GEMINI_BROWSER_MODELS,
    GEMINI_THINKING_LEVEL_LABELS,
    GEMINI_THINKING_LEVELS,
)
from src.utils.app_paths import (
    load_user_config,
    save_user_config,
)
from src.utils.common import (
    normalize_quant_label as _shared_normalize_quant_label,
    redact_secrets_safe as _redact_secrets,
)
from src.utils.settings_recovery import extract_google_drive_id


def _fallback_norm_variant(raw: Any) -> str:
    return str(raw or "official").strip() or "official"


def _safe_snapshot_cfg(app: Any) -> dict[str, Any]:
    """Thread-safe shallow snapshot of `app.cfg` compatible with lightweight `SimpleNamespace` stubs."""
    fn = getattr(app, "_snapshot_cfg_dict_safe", None)
    if callable(fn):
        try:
            snap = fn()
            if isinstance(snap, dict):
                return snap
        except Exception:
            pass
    lock = getattr(app, "_cfg_persist_lock", None)
    if lock is not None:
        try:
            with lock:
                cfg = getattr(app, "cfg", None)
                return dict(cfg) if isinstance(cfg, dict) else {}
        except Exception:
            pass
    cfg = getattr(app, "cfg", None)
    return dict(cfg) if isinstance(cfg, dict) else {}


_PRESERVED_GPU_FIELDS_EMPTY: dict[str, Any] = {
    "session_preserved": False,
    "preserved_session_id": "",
    "preserved_endpoint": "",
    "preserved_gpu_type": "",
    "preserved_vram_gb": 0.0,
    "preserved_reason": "",
    "has_live_gpu": False,
}


def _normalize_preserved_gpu_short(raw_gpu: Any) -> str:
    raw = "".join(ch for ch in str(raw_gpu or "").replace("\x00", "") if ord(ch) >= 32 and ord(ch) != 127).strip()
    if not raw:
        return ""
    for mod_name in ("colab_drama3_backend", "colab_s2pro_backend"):
        mod = _br_attr(mod_name)
        fmt_fn = getattr(mod, "format_short_gpu_label", None)
        if callable(fmt_fn):
            try:
                lbl = str(fmt_fn(raw) or "").strip()
                if lbl:
                    return lbl
            except Exception:
                pass
    low = raw.lower()
    if "a100" in low:
        return "A100"
    if "h100" in low:
        return "H100"
    if "g4" in low or "rtx pro 6000" in low or "blackwell" in low:
        return "G4"
    if re.search(r"\bl4\b", low):
        return "L4"
    if re.search(r"\bt4\b", low):
        return "T4"
    return raw[:24]


def _build_preserved_gpu_fields(
    *,
    online: bool = False,
    session_preserved: bool = False,
    preserved_session_id: str = "",
    preserved_endpoint: str = "",
    preserved_gpu_type: str = "",
    preserved_vram_gb: float = 0.0,
    preserved_reason: str = "",
) -> dict[str, Any]:
    """Build the canonical 7-key Preserved-GPU contract shared with Voice Reader Studio."""
    if online:
        return {
            "session_preserved": False,
            "preserved_session_id": "",
            "preserved_endpoint": "",
            "preserved_gpu_type": "",
            "preserved_vram_gb": 0.0,
            "preserved_reason": "",
            "has_live_gpu": True,
        }
    pres = bool(session_preserved)
    if not pres:
        return dict(_PRESERVED_GPU_FIELDS_EMPTY)
    try:
        v_f = float(preserved_vram_gb or 0.0)
        v_clean = round(v_f, 1) if math.isfinite(v_f) and v_f > 0.0 else 0.0
    except (TypeError, ValueError):
        v_clean = 0.0
    return {
        "session_preserved": True,
        "preserved_session_id": str(preserved_session_id or "").strip()[:64],
        "preserved_endpoint": str(preserved_endpoint or "").strip()[:160],
        "preserved_gpu_type": _normalize_preserved_gpu_short(preserved_gpu_type),
        "preserved_vram_gb": v_clean,
        "preserved_reason": str(preserved_reason or "").strip()[:180],
        "has_live_gpu": True,
    }


def _preserved_status_kwargs(fields: dict[str, Any] | None) -> dict[str, Any]:
    """Extract the 6 preserved-GPU kwargs accepted by `_build_drama3_status_dict`."""
    d = fields if isinstance(fields, dict) else _PRESERVED_GPU_FIELDS_EMPTY
    return {
        "session_preserved": bool(d.get("session_preserved", False)),
        "preserved_session_id": str(d.get("preserved_session_id") or ""),
        "preserved_endpoint": str(d.get("preserved_endpoint") or ""),
        "preserved_gpu_type": str(d.get("preserved_gpu_type") or ""),
        "preserved_vram_gb": float(d.get("preserved_vram_gb", 0.0) or 0.0),
        "preserved_reason": str(d.get("preserved_reason") or ""),
    }


def _get_drama3_preserved_session(app: Any) -> dict[str, Any] | None:
    """Read preserved Drama 3 GPU session metadata (in-memory first, then non-secret config)."""
    raw = getattr(app, "_drama3_preserved_session", None)
    if not isinstance(raw, dict):
        cfg_snap = _safe_snapshot_cfg(app)
        cand = cfg_snap.get("colab_drama3_preserved_session")
        raw = cand if isinstance(cand, dict) else None
    if not isinstance(raw, dict):
        return None
    sess_id = str(raw.get("session_id") or "").strip()
    ep = str(raw.get("endpoint") or "").strip()
    gpu_t = _normalize_preserved_gpu_short(raw.get("gpu_type") or raw.get("gpu") or "")
    if not (sess_id or ep or gpu_t):
        return None
    try:
        vram = float(raw.get("vram_gb", 0.0) or 0.0)
        if not math.isfinite(vram) or vram < 0.0:
            vram = 0.0
    except (TypeError, ValueError):
        vram = 0.0
    return {
        "session_id": sess_id or "ba-drama3",
        "endpoint": ep,
        "gpu_type": gpu_t,
        "vram_gb": round(vram, 1),
        "reason": str(raw.get("reason") or "").strip()[:180],
    }


def _set_drama3_preserved_session(
    app: Any,
    *,
    session_id: str,
    endpoint: str = "",
    gpu_type: str = "",
    vram_gb: float = 0.0,
    reason: str = "",
    api_key: str = "",
    remote_port: int = 0,
) -> dict[str, Any]:
    """Persist non-secret preserved Drama 3 GPU metadata (and sync non-empty API key) without killing the VM."""
    extra_sec_fn = getattr(app, "_active_secret_values", None)
    extra_secs = extra_sec_fn() if callable(extra_sec_fn) else ()
    clean_reason = _redact_secrets(str(reason or "").strip(), extra_secrets=extra_secs)[:180]
    clean_sess = str(session_id or "ba-drama3").strip() or "ba-drama3"
    clean_ep = str(endpoint or "").strip()[:160]
    clean_gpu = _normalize_preserved_gpu_short(gpu_type) or str(gpu_type or "").strip()[:32]
    try:
        v_f = float(vram_gb or 0.0)
        clean_vram = round(v_f, 1) if math.isfinite(v_f) and v_f > 0.0 else 0.0
    except (TypeError, ValueError):
        clean_vram = 0.0

    meta = {
        "session_id": clean_sess,
        "endpoint": clean_ep,
        "gpu_type": clean_gpu,
        "vram_gb": clean_vram,
        "reason": clean_reason,
        "updated_at": round(time.time(), 1),
    }
    try:
        app._drama3_preserved_session = dict(meta)
    except Exception:
        pass

    cfg = getattr(app, "cfg", None)
    if isinstance(cfg, dict):
        lock = getattr(app, "_cfg_persist_lock", None)
        clean_key = str(api_key or "").strip()

        def _apply() -> None:
            cfg["colab_drama3_preserved_session"] = dict(meta)
            cfg["colab_drama3_session_active"] = True
            if clean_key:
                cfg["colab_drama3_api_key"] = clean_key
            if clean_gpu and not str(cfg.get("colab_drama3_gpu_name") or "").strip():
                cfg["colab_drama3_gpu_name"] = clean_gpu
            if remote_port and 1 <= int(remote_port) <= 65535:
                cfg["colab_drama3_remote_port"] = int(remote_port)
            _br_attr("save_user_config", save_user_config)(cfg)

        try:
            if lock is not None:
                with lock:
                    _apply()
            else:
                _apply()
        except Exception:
            pass

    mark_fn = getattr(app, "_mark_colab_drama3_session_active", None)
    if callable(mark_fn):
        try:
            mark_fn(True, persist=False)
        except Exception:
            pass

    return _build_preserved_gpu_fields(
        online=False,
        session_preserved=True,
        preserved_session_id=clean_sess,
        preserved_endpoint=clean_ep,
        preserved_gpu_type=clean_gpu,
        preserved_vram_gb=clean_vram,
        preserved_reason=clean_reason,
    )


def _clear_drama3_preserved_session(app: Any, *, persist: bool = True) -> None:
    """Clear preserved Drama 3 GPU metadata once connected or explicitly released."""
    try:
        app._drama3_preserved_session = None
    except Exception:
        pass
    if not persist:
        return
    cfg = getattr(app, "cfg", None)
    if isinstance(cfg, dict) and "colab_drama3_preserved_session" in cfg:
        lock = getattr(app, "_cfg_persist_lock", None)
        try:
            if lock is not None:
                with lock:
                    cfg.pop("colab_drama3_preserved_session", None)
                    _br_attr("save_user_config", save_user_config)(cfg)
            else:
                cfg.pop("colab_drama3_preserved_session", None)
                _br_attr("save_user_config", save_user_config)(cfg)
        except Exception:
            pass


def _detect_drama3_preserved_fields(app: Any, *, online: bool = False) -> dict[str, Any]:
    """Detect whether a preserved or locally tracked `ba-drama3` GPU session exists."""
    if online:
        return _build_preserved_gpu_fields(online=True)
    meta = _get_drama3_preserved_session(app)
    s2_mod = _br_attr("colab_s2pro_backend")
    d3_mod = _br_attr("colab_drama3_backend")
    get_ep_fn = getattr(s2_mod, "get_local_colab_cli_session_endpoint", None)
    if isinstance(meta, dict):
        ep = str(meta.get("endpoint") or "").strip()
        sess_id = str(meta.get("session_id") or "ba-drama3").strip() or "ba-drama3"
        if not ep and callable(get_ep_fn):
            try:
                ep = str(get_ep_fn(sess_id) or "").strip()
            except Exception:
                ep = ""
        return _build_preserved_gpu_fields(
            online=False,
            session_preserved=True,
            preserved_session_id=sess_id,
            preserved_endpoint=ep,
            preserved_gpu_type=str(meta.get("gpu_type") or ""),
            preserved_vram_gb=float(meta.get("vram_gb", 0.0) or 0.0),
            preserved_reason=str(meta.get("reason") or ""),
        )
    has_cli_fn = getattr(d3_mod, "has_local_drama3_cli_session", None)
    sess_name = str(getattr(d3_mod, "DRAMA3_COLAB_CLI_SESSION_NAME", "ba-drama3") or "ba-drama3").strip()
    if callable(has_cli_fn):
        try:
            if bool(has_cli_fn(sess_name)):
                ep = ""
                if callable(get_ep_fn):
                    try:
                        ep = str(get_ep_fn(sess_name) or "").strip()
                    except Exception:
                        ep = ""
                cfg_snap = _safe_snapshot_cfg(app)
                cfg_gpu = str(cfg_snap.get("colab_drama3_gpu_name") or cfg_snap.get("colab_drama3_preferred_gpu") or "").strip()
                return _build_preserved_gpu_fields(
                    online=False,
                    session_preserved=True,
                    preserved_session_id=sess_name,
                    preserved_endpoint=ep,
                    preserved_gpu_type=cfg_gpu,
                    preserved_vram_gb=0.0,
                    preserved_reason="기존 Colab Drama 3 GPU 세션이 유지 중입니다.",
                )
        except Exception:
            pass
    return dict(_PRESERVED_GPU_FIELDS_EMPTY)


def _detect_s2pro_preserved_fields(app: Any, *, online: bool = False) -> dict[str, Any]:
    """Detect whether a preserved or locally tracked `ba-s2pro` GPU session exists."""
    if online:
        return _build_preserved_gpu_fields(online=True)
    raw = getattr(app, "_s2pro_preserved_session", None)
    if not isinstance(raw, dict):
        cfg_snap = _safe_snapshot_cfg(app)
        cand = cfg_snap.get("colab_s2pro_preserved_session")
        raw = cand if isinstance(cand, dict) else None
    s2_mod = _br_attr("colab_s2pro_backend")
    get_ep_fn = getattr(s2_mod, "get_local_colab_cli_session_endpoint", None)
    sess_name = str(getattr(s2_mod, "COLAB_CLI_SESSION_NAME", "ba-s2pro") or "ba-s2pro").strip()
    if isinstance(raw, dict):
        sess_id = str(raw.get("session_id") or sess_name).strip() or sess_name
        ep = str(raw.get("endpoint") or "").strip()
        gpu_t = str(raw.get("gpu_type") or raw.get("gpu") or "").strip()
        if sess_id or ep or gpu_t:
            if not ep and callable(get_ep_fn):
                try:
                    ep = str(get_ep_fn(sess_id) or "").strip()
                except Exception:
                    ep = ""
            return _build_preserved_gpu_fields(
                online=False,
                session_preserved=True,
                preserved_session_id=sess_id,
                preserved_endpoint=ep,
                preserved_gpu_type=gpu_t,
                preserved_vram_gb=float(raw.get("vram_gb", 0.0) or 0.0),
                preserved_reason=str(raw.get("reason") or ""),
            )
    has_cli_fn = getattr(s2_mod, "_has_local_colab_cli_session", None)
    if callable(has_cli_fn):
        try:
            if bool(has_cli_fn(sess_name)):
                ep = ""
                if callable(get_ep_fn):
                    try:
                        ep = str(get_ep_fn(sess_name) or "").strip()
                    except Exception:
                        ep = ""
                cfg_snap = _safe_snapshot_cfg(app)
                cfg_gpu = str(cfg_snap.get("colab_s2pro_gpu_name") or "").strip()
                return _build_preserved_gpu_fields(
                    online=False,
                    session_preserved=True,
                    preserved_session_id=sess_name,
                    preserved_endpoint=ep,
                    preserved_gpu_type=cfg_gpu,
                    preserved_vram_gb=0.0,
                    preserved_reason="기존 Colab S2-Pro GPU 세션이 유지 중입니다.",
                )
        except Exception:
            pass
    return dict(_PRESERVED_GPU_FIELDS_EMPTY)


def _clear_s2pro_preserved_session(app: Any, *, persist: bool = True) -> None:
    try:
        app._s2pro_preserved_session = None
    except Exception:
        pass
    if not persist:
        return
    cfg = getattr(app, "cfg", None)
    if isinstance(cfg, dict) and "colab_s2pro_preserved_session" in cfg:
        lock = getattr(app, "_cfg_persist_lock", None)
        try:
            if lock is not None:
                with lock:
                    cfg.pop("colab_s2pro_preserved_session", None)
                    _br_attr("save_user_config", save_user_config)(cfg)
            else:
                cfg.pop("colab_s2pro_preserved_session", None)
                _br_attr("save_user_config", save_user_config)(cfg)
        except Exception:
            pass


class BridgeColabMixin:
    """Colab S2-Pro/Drama 3 lifecycle, SSH/Drive/CLI discovery, and Studio script helpers."""

    def is_colab_s2pro_available(self) -> bool:
        """Return True iff the Local Pro `colab_s2pro_backend` extension is installed."""
        return _br_attr("colab_s2pro_backend") is not None and _br_attr("ColabS2ProBackend") is not None

    def is_voice_reader_available(self) -> bool:
        """Return True iff the Local Pro `voice_reader_studio` extension is installed."""
        return _br_attr("_is_voice_reader_available", _is_voice_reader_available)(ROOT_DIR)

    def _is_colab_s2pro_enabled(self, overrides: dict[str, Any] | None = None) -> bool:
        if not self.is_colab_s2pro_available():
            return False
        if isinstance(overrides, dict) and "colab_s2pro_enabled" in overrides:
            if not bool(overrides.get("colab_s2pro_enabled")):
                return False
            url = str(overrides.get("colab_s2pro_url", "") or "").strip()
            if not url:
                return False
            try:
                _br_attr("validate_colab_server_url")(url, resolve_dns=False)
                return True
            except ValueError:
                return False
        if not bool(self.cfg.get("colab_s2pro_enabled", False)):
            return False
        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is None:
            return False
        try:
            return bool(backend.is_configured())
        except Exception:
            return False

    @staticmethod
    def _normalize_colab_quant_label(raw_quant: Any) -> str:
        return _shared_normalize_quant_label(raw_quant, max_len=16)

    @staticmethod
    def _normalize_colab_lora_label(raw_lora: Any) -> str:
        raw = str(raw_lora or "").strip()
        if not raw:
            return ""
        low = raw.lower()
        if low in ("none", "off", "false", "null", "0", "disabled"):
            return ""
        name = Path(raw).name.strip()
        cleaned = "".join(ch for ch in name if ord(ch) >= 32 and ord(ch) != 127).strip()
        return cleaned[:64]

    @staticmethod
    def _call_colab_ping_health(
        backend: Any,
        *,
        keepalive: bool = False,
        timeout: float = 8.0,
        override_url: str | None = None,
        override_key: str | None = None,
    ) -> tuple[bool, float]:
        """Call `backend.ping_health(...)` cleanly, passing `keepalive=True` only when supported."""
        ping_fn = getattr(backend, "ping_health", None)
        if not callable(ping_fn):
            return False, 0.0
        kwargs: dict[str, Any] = {"timeout": float(timeout)}
        if override_url is not None:
            kwargs["override_url"] = override_url
        if override_key is not None:
            kwargs["override_key"] = override_key
        supports_keepalive = False
        try:
            sig = inspect.signature(ping_fn)
            params = sig.parameters
            if "keepalive" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                supports_keepalive = True
            # Filter kwargs to accepted names if no **kwargs (protects lightweight test stubs)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                kwargs = {k: v for k, v in kwargs.items() if k in params}
        except (TypeError, ValueError):
            supports_keepalive = bool(keepalive)
        if keepalive and supports_keepalive:
            kwargs["keepalive"] = True
        try:
            res = ping_fn(**kwargs)
        except TypeError:
            kwargs.pop("keepalive", None)
            try:
                res = ping_fn(**kwargs)
            except TypeError:
                res = ping_fn()
        if isinstance(res, tuple) and len(res) >= 2:
            return bool(res[0]), float(res[1] or 0.0)
        return bool(res), 0.0

    def _get_colab_health_info_snapshot(self, backend: Any | None = None) -> dict[str, Any]:
        """Return a safe copy of `backend.last_health_info` when present on the active Colab backend."""
        b = backend if backend is not None else self._get_colab_s2pro_backend()
        raw = getattr(b, "last_health_info", None) if b is not None else None
        if isinstance(raw, dict) and raw:
            return dict(raw)
        alt = getattr(self, "colab_s2pro_backend", None)
        if alt is not None and alt is not b:
            raw2 = getattr(alt, "last_health_info", None)
            if isinstance(raw2, dict) and raw2:
                return dict(raw2)
        return {}

    def _notify_studio_colab_status_changed(self, status_info: dict[str, Any] | None = None) -> None:
        """Thread-safely notify an open Voice Reader Studio dialog when Colab connection status changes."""
        dlg = getattr(self, "_voice_reader_studio_dlg", None)
        if dlg is None:
            return
        notify_fn = getattr(dlg, "notify_colab_status_changed", None)
        if not callable(notify_fn):
            return
        try:
            payload = dict(status_info) if isinstance(status_info, dict) else self.get_colab_live_status(force_check=False)
            notify_fn(payload)
        except Exception:
            pass

    def _ensure_colab_s2pro_ssh_tunnel_if_needed(
        self,
        *,
        url: str = "",
        endpoint: dict[str, Any] | None = None,
        colab_bin: str | None = None,
        timeout_sec: float = 18.0,
        cancel_event: threading.Event | None = None,
        force_restart: bool = False,
    ) -> tuple[bool, str, str]:
        """
        Ensure an official `colab ssh --proxy-mode` local port-forward tunnel is running for `ba-s2pro`
        whenever the target endpoint uses local loopback SSH transport and a local CLI session exists.
        Returns `(ok, effective_url, message)`. Non-SSH endpoints pass through unchanged.
        """
        cfg = getattr(self, "cfg", None)
        target_url = str(url or (endpoint.get("url") if isinstance(endpoint, dict) else "") or (cfg.get("colab_s2pro_url", "") if isinstance(cfg, dict) else "") or "").strip()
        is_ssh_fn = getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_endpoint", None)
        if not callable(is_ssh_fn) or not bool(is_ssh_fn(endpoint, url=target_url)):
            return True, target_url, ""
        has_local_fn = getattr(_br_attr("colab_s2pro_backend"), "_has_local_colab_cli_session", None)
        if not callable(has_local_fn):
            return True, target_url, ""
        try:
            if not bool(has_local_fn()):
                return True, target_url, ""
        except Exception:
            return True, target_url, ""
        ensure_fn = getattr(_br_attr("colab_s2pro_backend"), "ensure_colab_ssh_tunnel", None)
        port_fn = getattr(_br_attr("colab_s2pro_backend"), "extract_colab_ssh_remote_port", None)
        if not callable(ensure_fn):
            return True, target_url, ""
        # M3 fix: Prefer persisted remote_port when `endpoint is None` so a shifted local bind port
        # never mis-forwards to the wrong remote port!
        saved_rport = 0
        if isinstance(cfg, dict):
            try:
                p_val = int(cfg.get("colab_s2pro_remote_port") or 0)
                if 1 <= p_val <= 65535:
                    saved_rport = p_val
            except (TypeError, ValueError):
                saved_rport = 0
        if isinstance(endpoint, dict):
            rport = int(port_fn(endpoint, url=target_url, default_port=(saved_rport or 18080))) if callable(port_fn) else (saved_rport or 18080)
        elif saved_rport:
            rport = saved_rport
        else:
            rport = int(port_fn(None, url=target_url, default_port=18080)) if callable(port_fn) else 18080
        ok_tun, local_url, tun_msg = ensure_fn(
            remote_port=rport,
            colab_bin=colab_bin,
            timeout_sec=float(timeout_sec),
            stop_event=cancel_event,
            force_restart=bool(force_restart),
        )
        if ok_tun and local_url:
            if isinstance(cfg, dict):
                cur_saved = str(cfg.get("colab_s2pro_url", "") or "").strip().rstrip("/")
                need_url_upd = bool(cur_saved and cur_saved != local_url.rstrip("/") and bool(is_ssh_fn(url=cur_saved)))
                need_port_upd = int(cfg.get("colab_s2pro_remote_port") or 0) != rport
                if need_url_upd or need_port_upd:
                    cfg_lock = getattr(self, "_cfg_persist_lock", None)
                    if cfg_lock is not None:
                        with cfg_lock:
                            if need_url_upd:
                                cfg["colab_s2pro_url"] = local_url
                            cfg["colab_s2pro_remote_port"] = rport
                    else:
                        if need_url_upd:
                            cfg["colab_s2pro_url"] = local_url
                        cfg["colab_s2pro_remote_port"] = rport
            return True, local_url, tun_msg
        return False, target_url, tun_msg

    def _ensure_colab_drama3_ssh_tunnel_if_needed(
        self,
        *,
        url: str = "",
        endpoint: dict[str, Any] | None = None,
        session_name: str | None = None,
        colab_bin: str | None = None,
        timeout_sec: float = 18.0,
        cancel_event: threading.Event | None = None,
        force_restart: bool = False,
    ) -> tuple[bool, str, str]:
        """
        Ensure an official `colab ssh --proxy-mode` local port-forward tunnel is running for `ba-drama3`
        whenever the target Drama 3 endpoint uses local loopback SSH transport and a local CLI session exists.
        """
        cfg = getattr(self, "cfg", None)
        target_url = str(url or (endpoint.get("url") if isinstance(endpoint, dict) else "") or (cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        is_ssh_fn = getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_endpoint", None)
        if not callable(is_ssh_fn) or not bool(is_ssh_fn(endpoint, url=target_url)):
            return True, target_url, ""
        if not self.is_drama3_available():
            return True, target_url, ""
        sess = str(session_name or getattr(_br_attr("colab_drama3_backend"), "DRAMA3_COLAB_CLI_SESSION_NAME", "ba-drama3") or "ba-drama3").strip()
        has_d3_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
        if not callable(has_d3_fn):
            return True, target_url, ""
        try:
            if not bool(has_d3_fn(sess)):
                return True, target_url, ""
        except Exception:
            return True, target_url, ""
        ensure_fn = getattr(_br_attr("colab_drama3_backend"), "ensure_drama3_colab_ssh_tunnel", None)
        port_fn = getattr(_br_attr("colab_s2pro_backend"), "extract_colab_ssh_remote_port", None)
        if not callable(ensure_fn):
            return True, target_url, ""
        # M3 fix: Prefer persisted remote_port when `endpoint is None` so a shifted local bind port
        # never mis-forwards to the wrong remote port!
        saved_rport = 0
        if isinstance(cfg, dict):
            try:
                p_val = int(cfg.get("colab_drama3_remote_port") or 0)
                if 1 <= p_val <= 65535:
                    saved_rport = p_val
            except (TypeError, ValueError):
                saved_rport = 0
        if isinstance(endpoint, dict):
            rport = int(port_fn(endpoint, url=target_url, default_port=(saved_rport or 18090))) if callable(port_fn) else (saved_rport or 18090)
        elif saved_rport:
            rport = saved_rport
        else:
            rport = int(port_fn(None, url=target_url, default_port=18090)) if callable(port_fn) else 18090
        ok_tun, local_url, tun_msg = ensure_fn(
            session_name=sess,
            remote_port=rport,
            colab_bin=colab_bin,
            timeout_sec=float(timeout_sec),
            stop_event=cancel_event,
            force_restart=bool(force_restart),
        )
        if ok_tun and local_url:
            if isinstance(cfg, dict):
                cur_saved = str(cfg.get("colab_drama3_url", "") or "").strip().rstrip("/")
                need_url_upd = bool(cur_saved and cur_saved != local_url.rstrip("/") and bool(is_ssh_fn(url=cur_saved)))
                need_port_upd = int(cfg.get("colab_drama3_remote_port") or 0) != rport
                if need_url_upd or need_port_upd:
                    cfg_lock = getattr(self, "_cfg_persist_lock", None)
                    if cfg_lock is not None:
                        with cfg_lock:
                            if need_url_upd:
                                cfg["colab_drama3_url"] = local_url
                            cfg["colab_drama3_remote_port"] = rport
                    else:
                        if need_url_upd:
                            cfg["colab_drama3_url"] = local_url
                        cfg["colab_drama3_remote_port"] = rport
            return True, local_url, tun_msg
        return False, target_url, tun_msg

    def get_colab_live_status(self, force_check: bool = False) -> dict[str, Any]:
        """
        Return live Colab S2-Pro connection telemetry for Voice Reader Studio and UI badges:
          `{"state": "connected"|"offline"|"unconfigured", "gpu": str, "quantization": str,
            "lora": str, "lora_scale": float, "rtt_ms": float, "message": str,
            "error_kind": str, "url": str}`
        """
        cfg = getattr(self, "cfg", None)
        raw_url = str((cfg.get("colab_s2pro_url", "") if isinstance(cfg, dict) else "") or "").strip()
        backend = self._get_colab_s2pro_backend()
        configured = bool(raw_url) and backend is not None and bool(getattr(backend, "is_configured", lambda: bool(raw_url))())

        if not configured:
            pres_s2 = _detect_s2pro_preserved_fields(self, online=False)
            if pres_s2["session_preserved"]:
                gpu_lbl = pres_s2["preserved_gpu_type"] or pres_s2["preserved_session_id"]
                return {
                    "state": "offline",
                    "gpu": pres_s2["preserved_gpu_type"],
                    "quantization": "",
                    "lora": "",
                    "lora_scale": 0.0,
                    "rtt_ms": 0.0,
                    "message": f"할당된 Colab S2-Pro GPU 세션({gpu_lbl})이 보존되어 있습니다. [코랩 연결]로 재연결하거나 [GPU 반납]으로 종료해 주세요.",
                    "error_kind": "session_preserved",
                    "url": raw_url,
                    **pres_s2,
                }
            return {
                "state": "unconfigured",
                "gpu": "",
                "quantization": "",
                "lora": "",
                "lora_scale": 0.0,
                "rtt_ms": 0.0,
                "message": "Colab S2-Pro 서버가 설정되어 있지 않습니다.",
                "error_kind": "unconfigured",
                "url": raw_url,
                **pres_s2,
            }

        probed_ok: bool | None = None
        probed_rtt = 0.0
        if force_check:
            try:
                _ok_ssh, eff_url, _ssh_msg = self._ensure_colab_s2pro_ssh_tunnel_if_needed(
                    url=raw_url,
                    timeout_sec=16.0,
                )
                if eff_url:
                    raw_url = eff_url
                probed_ok, probed_rtt = self._call_colab_ping_health(backend, keepalive=True, timeout=6.0)
            except Exception:
                probed_ok, probed_rtt = False, 0.0
            if probed_ok:
                self.last_http_activity = time.time()
                self._colab_last_heartbeat_mono = time.monotonic()
                self._colab_keepalive_busy_fail_streak = 0
                self._colab_s2pro_offline_warned = False
                self._sync_detected_colab_gpu_name_from_backend(backend)
            else:
                self._colab_s2pro_offline_warned = True
            try:
                self._schedule_ui(self._refresh_companion_badges)
            except Exception:
                pass

        info = self._get_colab_health_info_snapshot(backend)
        raw_gpu = str(info.get("gpu") or self._resolve_active_colab_gpu_name() or "").strip()
        gpu_short = self._format_short_gpu_label(raw_gpu)
        quant = self._normalize_colab_quant_label(info.get("quantization"))
        lora = self._normalize_colab_lora_label(info.get("lora"))
        try:
            lora_scale = round(float(info.get("lora_scale", 0.0) or 0.0), 3) if lora else 0.0
            if not math.isfinite(lora_scale):
                lora_scale = 0.0
        except (TypeError, ValueError):
            lora_scale = 0.0
        try:
            rtt_ms = round(float(probed_rtt if (force_check and probed_rtt > 0.0) else (info.get("rtt_ms", 0.0) or 0.0)), 1)
            if not math.isfinite(rtt_ms):
                rtt_ms = 0.0
        except (TypeError, ValueError):
            rtt_ms = 0.0

        error_kind = str(info.get("error_kind") or "").strip()
        raw_err = str(info.get("error") or "").strip()
        enabled = bool(cfg.get("colab_s2pro_enabled", False)) if isinstance(cfg, dict) else False

        if probed_ok is True:
            state = "connected"
        elif probed_ok is False:
            state = "offline"
        elif bool(getattr(self, "_colab_s2pro_offline_warned", False)):
            state = "offline"
        elif "ok" in info:
            state = "connected" if bool(info.get("ok")) else "offline"
        elif enabled:
            state = "connected"
        else:
            state = "offline"

        if state == "connected":
            _clear_s2pro_preserved_session(self)
            pres_s2 = _build_preserved_gpu_fields(online=True)
            meta_bits = [x for x in (gpu_short, quant, (f"LoRA: {Path(lora).stem}" if lora else "")) if x]
            meta_suffix = f" ({' · '.join(meta_bits)})" if meta_bits else ""
            rtt_suffix = f" · {rtt_ms:.0f}ms" if rtt_ms > 0 else ""
            message = f"Colab 연결됨{meta_suffix}{rtt_suffix}"
            error_kind = ""
        else:
            pres_s2 = _detect_s2pro_preserved_fields(self, online=False)
            if not error_kind:
                error_kind = "offline"
            if raw_err and "<html" not in raw_err.lower() and "<!doctype" not in raw_err.lower():
                message = _redact_secrets(raw_err[:180], extra_secrets=self._active_secret_values())
            elif error_kind in ("auth", "unauthorized", "401", "403"):
                message = "Colab 인증 토큰이 일치하지 않습니다. 설정에서 인증 토큰을 확인해 주세요."
            else:
                message = "Colab 서버가 꺼져 있거나 터널이 만료되었습니다. [코랩 연결]로 다시 연결해 주세요."

        return {
            "state": state,
            "gpu": gpu_short or raw_gpu or pres_s2["preserved_gpu_type"],
            "quantization": quant,
            "lora": lora,
            "lora_scale": lora_scale,
            "rtt_ms": rtt_ms,
            "message": message,
            "error_kind": error_kind,
            "url": raw_url,
            **pres_s2,
        }

    def get_colab_unified_engine_state(self) -> dict[str, Any]:
        """Return cached single-session `S2-Pro <-> Drama 3` hot-swap capability and active engine."""
        st = self.get_colab_live_status(force_check=False)
        backend = self._get_colab_s2pro_backend()
        info = self._get_colab_health_info_snapshot(backend) if backend is not None else {}
        return {
            "connected": st.get("state") == "connected",
            "gpu": str(st.get("gpu") or info.get("gpu") or ""),
            "gpu_vram_gb": float(info.get("gpu_vram_gb", 0.0) or 0.0),
            "active_model_family": str(info.get("active_model_family") or "s2-pro"),
            "supported_model_families": list(info.get("supported_model_families") or ["s2-pro"]),
            "supports_engine_hotswap": bool(info.get("supports_engine_hotswap", False)),
            "hotswap_tier": str(info.get("hotswap_tier") or "low_vram_s2pro_only"),
            "switching_engine": bool(info.get("switching_engine", False)),
        }

    def switch_colab_unified_engine(
        self,
        target_engine: str,
        *,
        char_id: str = "",
        reply_lang: str = "ko",
        wait_ready: bool = True,
        timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        """Switch `s2-pro` <-> `drama-3` inside a single high-VRAM Colab session without reconnecting."""
        backend = self._get_colab_s2pro_backend()
        if backend is None or not hasattr(backend, "switch_remote_engine"):
            return {
                "ok": False,
                "supported": False,
                "switched": False,
                "detail": "Colab S2-Pro 로컬 확장 백엔드가 활성화되어 있지 않습니다.",
            }
        eff_char = str(char_id or getattr(self, "current_char_id", "") or "").strip()
        res = backend.switch_remote_engine(
            target_engine,
            char_id=eff_char,
            reply_lang=reply_lang,
            wait_ready=wait_ready,
            timeout_sec=timeout_sec,
        )
        try:
            self._notify_studio_colab_status_changed()
            self._schedule_ui(self._refresh_companion_badges)
        except Exception:
            pass
        return res

    def _invalidate_colab_backend_state(
        self,
        backend: Any | None = None,
        *,
        recycle_client: bool = True,
    ) -> None:
        """Invalidate stale Colab HTTP pool, DNS cache, and registered reference IDs cleanly."""
        b = backend if backend is not None else self._get_colab_s2pro_backend()
        if b is None:
            return
        inv_fn = getattr(b, "invalidate_endpoint_state", None)
        if callable(inv_fn):
            try:
                inv_fn(recycle_client=bool(recycle_client))
                return
            except Exception:
                pass
        reset_fn = getattr(b, "reset_cache", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass

    def _apply_live_colab_endpoint(
        self,
        new_url: str,
        new_key: str = "",
        *,
        gpu_name: str = "",
        persist: bool = True,
        log_message: str = "",
    ) -> bool:
        """Atomically apply a verified live Colab endpoint to `self.cfg`, invalidate stale caches, and notify UI/Studio."""
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return False
        try:
            clean_url = _br_attr("validate_colab_server_url")(str(new_url or "").strip(), resolve_dns=False)
        except ValueError:
            return False
        clean_key = str(new_key or "").strip()
        clean_gpu = "".join(ch for ch in str(gpu_name or "").replace("\x00", "") if ord(ch) >= 32 and ord(ch) != 127).strip()[:64]

        lock = getattr(self, "_cfg_persist_lock", None)
        try:
            if lock is not None:
                with lock:
                    cfg["colab_s2pro_url"] = clean_url
                    if clean_key:
                        cfg["colab_s2pro_api_key"] = clean_key
                    if clean_gpu:
                        cfg["colab_s2pro_gpu_name"] = clean_gpu
                    cfg["colab_s2pro_enabled"] = True
                    if persist:
                        _br_attr("save_user_config", save_user_config)(cfg)
            else:
                cfg["colab_s2pro_url"] = clean_url
                if clean_key:
                    cfg["colab_s2pro_api_key"] = clean_key
                if clean_gpu:
                    cfg["colab_s2pro_gpu_name"] = clean_gpu
                cfg["colab_s2pro_enabled"] = True
                if persist:
                    _br_attr("save_user_config", save_user_config)(cfg)
        except Exception:
            pass

        backend = self._get_colab_s2pro_backend()
        self._invalidate_colab_backend_state(backend, recycle_client=True)
        self._colab_s2pro_offline_warned = False
        self._colab_keepalive_busy_fail_streak = 0
        self._colab_session_started_in_app = True
        self._colab_exit_release_done = False
        self.last_http_activity = time.time()
        self._colab_last_heartbeat_mono = time.monotonic()
        self._sync_detected_colab_gpu_name_from_backend(backend)
        if log_message:
            try:
                self.log(log_message)
            except Exception:
                pass
        try:
            self._schedule_ui(self._refresh_companion_badges)
        except Exception:
            pass
        self._notify_studio_colab_status_changed()
        return True

    def _try_reload_colab_endpoint_from_config(
        self,
        *,
        timeout_sec: float = 6.0,
        require_change: bool = True,
    ) -> tuple[bool, str]:
        """Reload persisted `config.json` and switch transparently if another process saved a live Colab endpoint."""
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return False, ""
        try:
            reloaded = _br_attr("load_user_config", load_user_config)(ROOT_DIR)
        except Exception:
            return False, ""
        if not isinstance(reloaded, dict):
            return False, ""

        disk_url = str(reloaded.get("colab_s2pro_url", "") or "").strip()
        disk_key = str(reloaded.get("colab_s2pro_api_key", "") or "").strip()
        cur_url = str(cfg.get("colab_s2pro_url", "") or "").strip()
        cur_key = str(cfg.get("colab_s2pro_api_key", "") or "").strip()
        if not disk_url:
            return False, ""
        try:
            norm_disk_url = _br_attr("validate_colab_server_url")(disk_url, resolve_dns=False)
        except ValueError:
            return False, ""
        norm_cur_url = cur_url.rstrip("/")
        if require_change and (norm_disk_url.rstrip("/") == norm_cur_url) and (disk_key == cur_key):
            return False, ""

        backend = self._get_colab_s2pro_backend()
        if backend is None:
            return False, ""
        eff_key = disk_key or cur_key
        ok, _rtt = self._call_colab_ping_health(
            backend,
            keepalive=True,
            timeout=min(6.0, max(2.0, float(timeout_sec))),
            override_url=norm_disk_url,
            override_key=eff_key,
        )
        if not ok:
            return False, ""

        disk_gpu = str(reloaded.get("colab_s2pro_gpu_name", "") or "").strip()
        self._apply_live_colab_endpoint(
            norm_disk_url,
            eff_key,
            gpu_name=disk_gpu,
            persist=False,
            log_message="🔄 [Colab S2-Pro] 저장된 최신 설정 파일에서 활성 서버 주소를 감지해 자동 재연결했습니다.",
        )
        return True, "저장된 최신 Colab 서버 설정으로 자동 재연결했습니다!"

    def _try_refresh_colab_endpoint_from_cli(
        self,
        *,
        force: bool = False,
        timeout_sec: float = 14.0,
        cancel_event: threading.Event | None = None,
        require_new_or_offline: bool = False,
    ) -> tuple[bool, str]:
        """
        Poll an already-tracked local `google-colab-cli` session (`ba-s2pro`) to discover a
        watchdog-rotated Cloudflare Tunnel URL without rebooting the GPU VM or opening launcher UI.
        """
        now_m = time.monotonic()
        last_m = float(getattr(self, "_colab_last_cli_refresh_mono", 0.0) or 0.0)
        if not force and (now_m - last_m) < 30.0:
            return False, ""

        has_local_fn = getattr(_br_attr("colab_s2pro_backend"), "_has_local_colab_cli_session", None)
        if not callable(has_local_fn):
            return False, ""
        try:
            if not bool(has_local_fn()):
                return False, ""
        except Exception:
            return False, ""

        resolve_cli_fn = getattr(_br_attr("colab_s2pro_backend"), "resolve_colab_cli_bin", None)
        poll_cli_fn = getattr(_br_attr("colab_s2pro_backend"), "poll_colab_cli_s2pro_state", None)
        if not callable(resolve_cli_fn) or not callable(poll_cli_fn):
            return False, ""
        cli_bin = resolve_cli_fn()
        if not cli_bin:
            return False, ""

        backend = self._get_colab_s2pro_backend()
        if backend is None:
            return False, ""

        cfg = getattr(self, "cfg", None)
        cur_url = str((cfg.get("colab_s2pro_url", "") if isinstance(cfg, dict) else "") or "").strip().rstrip("/")
        cur_key = str((cfg.get("colab_s2pro_api_key", "") if isinstance(cfg, dict) else "") or "").strip()

        self._colab_last_cli_refresh_mono = now_m
        deadline = now_m + max(4.0, float(timeout_sec))
        max_polls = 4 if force else 1

        for poll_idx in range(max_polls):
            if getattr(self, "_closing", False) or (cancel_event is not None and cancel_event.is_set()):
                return False, "Colab 재연결이 취소되었습니다."
            rem = deadline - time.monotonic()
            if rem <= 0.5 and poll_idx > 0:
                break
            try:
                st = poll_cli_fn(colab_bin=cli_bin, timeout_sec=min(12.0, max(4.0, rem)))
            except Exception:
                return False, ""
            if not isinstance(st, dict):
                return False, ""
            if st.get("session_gone"):
                return False, "Colab CLI GPU 세션이 종료되었습니다."
            if not st.get("ok"):
                return False, ""

            ep = st.get("endpoint")
            status_obj = st.get("status")
            pid_alive = bool(st.get("pid_alive", False))
            phase = str((status_obj or {}).get("phase") or "").strip().lower() if isinstance(status_obj, dict) else ""

            if (
                isinstance(ep, dict)
                and str(ep.get("status") or "").strip().lower() == "ready"
                and str(ep.get("url") or "").strip()
            ):
                raw_ep_url = str(ep.get("url") or "").strip()
                ep_key = str(ep.get("api_key") or ep.get("key") or cur_key).strip()
                ep_gpu = str(ep.get("gpu") or (status_obj or {}).get("gpu") or "").strip()
                try:
                    norm_url = _br_attr("validate_colab_server_url")(raw_ep_url, resolve_dns=False)
                except ValueError:
                    norm_url = ""
                if norm_url:
                    is_ssh_ep = bool(getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_endpoint", lambda *_a, **_kw: False)(ep, url=norm_url))
                    same_url = norm_url.rstrip("/") == cur_url
                    if (not is_ssh_ep) and require_new_or_offline and same_url and (not bool(getattr(self, "_colab_s2pro_offline_warned", False))):
                        return False, ""
                    probe_url = norm_url
                    if is_ssh_ep:
                        ok_tun, local_tun_url, _tun_msg = self._ensure_colab_s2pro_ssh_tunnel_if_needed(
                            url=norm_url,
                            endpoint=ep,
                            colab_bin=cli_bin,
                            timeout_sec=min(18.0, max(6.0, deadline - time.monotonic())),
                            cancel_event=cancel_event,
                            force_restart=bool(force),
                        )
                        if not ok_tun or not local_tun_url:
                            # Seamless SSH -> Cloudflare Quick Tunnel recovery on a live S2-Pro VM
                            # when `/colab/ssh` is rejected (e.g. HTTP 403/404) without losing GPU!
                            s2_mod_cf = _br_attr("colab_s2pro_backend")
                            is_rej_s2 = getattr(s2_mod_cf, "is_colab_ssh_proxy_rejected_error", None)
                            cf_s2_fn = getattr(s2_mod_cf, "activate_cloudflared_fallback_on_colab_cli", None)
                            port_s2_fn = getattr(s2_mod_cf, "extract_colab_ssh_remote_port", None)
                            rem_cf_s2 = deadline - time.monotonic()
                            if (
                                force
                                and pid_alive
                                and rem_cf_s2 >= 8.0
                                and callable(cf_s2_fn)
                                and callable(is_rej_s2)
                                and bool(is_rej_s2(_tun_msg))
                            ):
                                rport_s2 = int(port_s2_fn(ep, url=norm_url, default_port=18080)) if callable(port_s2_fn) else 18080
                                cf_kw_s2 = self._filter_supported_kwargs(
                                    cf_s2_fn,
                                    {
                                        "remote_port": rport_s2,
                                        "colab_bin": cli_bin,
                                        "timeout_sec": min(75.0, max(15.0, rem_cf_s2 - 2.0)),
                                        "force_restart": True,
                                        "cancel_event": cancel_event,
                                    },
                                )
                                try:
                                    ok_cf_s2, cf_url_s2, _cf_msg_s2 = cf_s2_fn(**cf_kw_s2)
                                except Exception:
                                    ok_cf_s2, cf_url_s2 = False, ""
                                if ok_cf_s2 and cf_url_s2:
                                    probe_url = cf_url_s2
                                    is_ssh_ep = False
                                else:
                                    break
                            else:
                                break
                        else:
                            probe_url = local_tun_url
                    ping_to = min(6.0, max(2.0, deadline - time.monotonic()))
                    ok, _rtt = self._call_colab_ping_health(
                        backend,
                        keepalive=True,
                        timeout=ping_to,
                        override_url=probe_url,
                        override_key=ep_key,
                    )
                    if ok:
                        self._colab_last_cli_touch_mono = time.monotonic()
                        self._apply_live_colab_endpoint(
                            probe_url,
                            ep_key,
                            gpu_name=ep_gpu,
                            persist=True,
                            log_message=(
                                "🔒 [Colab S2-Pro] 공식 Colab SSH 로컬 포트 포워딩으로 자동 재연결했습니다."
                                if is_ssh_ep
                                else "🔄 [Colab S2-Pro] 활성 Colab CLI 세션에서 최신 서버 주소를 감지해 자동 재연결했습니다."
                            ),
                        )
                        return True, (
                            "공식 Colab SSH 로컬 포트 포워딩으로 자동 재연결했습니다!"
                            if is_ssh_ep
                            else "Colab 세션에서 복구된 최신 서버 주소로 자동 재연결했습니다!"
                        )

            # Server watchdog may be mid-rotation (`starting_tunnel` / `ready`) on a live VM: wait briefly and re-poll
            if pid_alive and phase in ("starting_tunnel", "starting_sglang_omni", "starting_sglang", "starting_server", "ready"):
                wait_rem = deadline - time.monotonic()
                if wait_rem > 2.5 and (poll_idx + 1 < max_polls):
                    wait_s = min(2.0, wait_rem - 1.5)
                    if cancel_event is not None:
                        if cancel_event.wait(wait_s):
                            return False, "Colab 재연결이 취소되었습니다."
                    else:
                        time.sleep(wait_s)
                    continue
            break

        return False, ""

    def _try_refresh_colab_endpoint_from_drive(
        self,
        *,
        force: bool = False,
        timeout_sec: float = 8.0,
    ) -> tuple[bool, str]:
        """Attempt a throttled 1-shot Colab endpoint refresh from Google Drive / configured endpoint file."""
        now_m = time.monotonic()
        last_m = float(getattr(self, "_colab_last_drive_refresh_mono", 0.0) or 0.0)
        if not force and (now_m - last_m) < 60.0:
            return False, ""

        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return False, ""
        folder_id = str(cfg.get("colab_s2pro_drive_folder_id", "") or os.environ.get("BA_COLAB_S2PRO_DRIVE_FOLDER_ID", "") or "").strip()
        endpoint_file = str(cfg.get("colab_s2pro_endpoint_file", "") or os.environ.get("BA_COLAB_S2PRO_ENDPOINT_FILE", "") or "").strip()
        if not folder_id and not endpoint_file:
            return False, ""

        discover_fn = getattr(_br_attr("colab_s2pro_backend"), "discover_endpoint_from_drive", None)
        if not callable(discover_fn):
            return False, ""

        self._colab_last_drive_refresh_mono = now_m
        disc_kw: dict[str, Any] = {
            "timeout_sec": max(3.0, float(timeout_sec)),
            "endpoint_file": endpoint_file or None,
            "drive_folder_id": folder_id or None,
        }
        if force:
            disc_kw.update(self._filter_supported_kwargs(discover_fn, {"force_refresh": True}))
        try:
            disc = discover_fn(**disc_kw)
        except Exception:
            return False, ""
        if not isinstance(disc, dict):
            return False, ""

        new_url = str(disc.get("url") or "").strip()
        new_key = str(disc.get("api_key") or disc.get("key") or cfg.get("colab_s2pro_api_key", "") or "").strip()
        new_gpu = str(disc.get("gpu") or "").strip()
        if not new_url:
            return False, ""
        try:
            new_url = _br_attr("validate_colab_server_url")(new_url, resolve_dns=False)
        except ValueError:
            return False, ""

        backend = self._get_colab_s2pro_backend()
        if backend is None:
            return False, ""
        ok, _rtt = self._call_colab_ping_health(
            backend,
            keepalive=True,
            timeout=min(6.0, max(2.5, float(timeout_sec))),
            override_url=new_url,
            override_key=new_key,
        )
        if not ok:
            return False, ""

        self._apply_live_colab_endpoint(
            new_url,
            new_key,
            gpu_name=new_gpu,
            persist=True,
            log_message="🔄 [Colab S2-Pro] Google Drive에서 최신 서버 주소를 감지해 자동 재연결했습니다.",
        )
        return True, "Google Drive에서 활성 Colab 서버를 찾아 자동 연결했습니다!"

    def reconnect_colab_s2pro(
        self,
        *,
        timeout_sec: float = 25.0,
        cancel_event: threading.Event | None = None,
        allow_interactive_launcher: bool = False,
    ) -> tuple[bool, str]:
        """
        Silent, cancelable, bounded mid-job Colab reconnect & live endpoint refresh hook
        (designed for Voice Reader Studio auto-resume on tunnel drops without restarting from chunk 0).

        Order of silent recovery (never opens UI windows unless `allow_interactive_launcher=True`):
          1. Recycle stale `httpx.Client` sockets & probe the current Colab endpoint (`/v1/health?keepalive=1`
             with non-blocking `/v1/heartbeat` fallback if GPU is busy).
          2. Reload persisted `config.json` in case another launcher/settings window updated the URL/token.
          3. Poll an active local Colab CLI session (`ba-s2pro`) to pick up watchdog-rotated tunnel URLs.
          4. Force-refresh `live_endpoint.json` from configured Google Drive folder / endpoint file.
        Returns `(ok, korean_status_message)`.
        """
        def _cancelled() -> bool:
            return bool(getattr(self, "_closing", False) or (cancel_event is not None and cancel_event.is_set()))

        if _cancelled():
            return False, "Colab 재연결이 취소되었습니다."

        backend = self._get_colab_s2pro_backend()
        if backend is None:
            return False, "Colab S2-Pro 백엔드가 초기화되지 않았습니다."

        budget = max(3.0, float(timeout_sec))
        deadline = time.monotonic() + budget
        reconnect_lock = getattr(self, "_colab_reconnect_lock", None)

        def _run_reconnect() -> tuple[bool, str]:
            if _cancelled():
                return False, "Colab 재연결이 취소되었습니다."

            # 1) Ensure local SSH port-forward (if configured), recycle stale sockets, & verify current endpoint
            self._ensure_colab_s2pro_ssh_tunnel_if_needed(
                timeout_sec=min(16.0, max(4.0, deadline - time.monotonic())),
                cancel_event=cancel_event,
            )
            recycle_fn = getattr(backend, "recycle_http_client", None)
            if callable(recycle_fn):
                try:
                    recycle_fn(force=False)
                except Exception:
                    pass
            cur_rem = max(2.0, min(6.0, deadline - time.monotonic()))
            ok_cur, _rtt_cur = self._call_colab_ping_health(backend, keepalive=True, timeout=cur_rem)
            if ok_cur:
                self._colab_s2pro_offline_warned = False
                self._colab_keepalive_busy_fail_streak = 0
                self.last_http_activity = time.time()
                self._colab_last_heartbeat_mono = time.monotonic()
                self._sync_detected_colab_gpu_name_from_backend(backend)
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass
                self._notify_studio_colab_status_changed()
                return True, "기존 Colab 서버 연결이 복구되었습니다."

            if _cancelled():
                return False, "Colab 재연결이 취소되었습니다."

            # 2) Check persisted `config.json` in case user/launcher saved a newer URL or token
            rem = deadline - time.monotonic()
            if rem > 1.5:
                ok_cfg, msg_cfg = self._try_reload_colab_endpoint_from_config(
                    timeout_sec=min(6.0, rem),
                    require_change=True,
                )
                if ok_cfg:
                    return True, msg_cfg

            if _cancelled():
                return False, "Colab 재연결이 취소되었습니다."

            # 3) Check live Colab CLI session (`ba-s2pro`) for a watchdog-rotated tunnel URL
            rem = deadline - time.monotonic()
            cli_msg = ""
            if rem > 2.0:
                ok_cli, cli_msg = self._try_refresh_colab_endpoint_from_cli(
                    force=True,
                    timeout_sec=min(14.0, rem),
                    cancel_event=cancel_event,
                    require_new_or_offline=False,
                )
                if ok_cli:
                    return True, cli_msg

            if _cancelled():
                return False, "Colab 재연결이 취소되었습니다."

            # 4) Force-refresh Google Drive / configured endpoint JSON file
            rem = deadline - time.monotonic()
            if rem > 2.0:
                ok_drv, msg_drv = self._try_refresh_colab_endpoint_from_drive(
                    force=True,
                    timeout_sec=min(8.0, rem),
                )
                if ok_drv:
                    return True, msg_drv

            if _cancelled():
                return False, "Colab 재연결이 취소되었습니다."

            # 5) Optional interactive launcher fallback (explicitly opt-in; disabled during silent mid-job resume)
            if allow_interactive_launcher:
                done_ev = threading.Event()
                res_box: list[tuple[bool, str]] = []

                def _cb(ok_l: bool, msg_l: str) -> None:
                    res_box.append((bool(ok_l), str(msg_l)))
                    done_ev.set()

                if self.launch_colab_connector_async(on_done=_cb):
                    while not done_ev.wait(0.25):
                        if _cancelled():
                            return False, "Colab 재연결이 취소되었습니다."
                    if res_box:
                        return res_box[0]

            self._colab_s2pro_offline_warned = True
            try:
                self._schedule_ui(self._refresh_companion_badges)
            except Exception:
                pass
            self._notify_studio_colab_status_changed()
            info = self._get_colab_health_info_snapshot(backend)
            err_detail = str(info.get("error") or cli_msg or "").strip()
            if err_detail:
                return False, err_detail
            return False, "Colab 서버에 자동 재연결하지 못했습니다. 서버를 다시 연결한 뒤 이어서 생성해 주세요."

        if reconnect_lock is not None:
            acquired = reconnect_lock.acquire(timeout=min(5.0, budget))
            if not acquired:
                return False, "이미 다른 Colab 재연결 작업이 진행 중입니다."
            try:
                return _run_reconnect()
            finally:
                reconnect_lock.release()
        return _run_reconnect()

    def launch_colab_connector_async(
        self,
        on_done: Callable[[bool, str], None] | None = None,
    ) -> bool:
        """
        Reconnect to an active Colab S2-Pro server via Google Drive / active Colab CLI session
        or launch `tools/colab_s2pro_launcher.py --no-launch` in a background thread, then
        reload config, invalidate stale HTTP/ref caches, verify health, update badges/Studio,
        and invoke `on_done(ok, msg)`.
        """
        if getattr(self, "_closing", False):
            return False
        lock = getattr(self, "_colab_connector_lock", None)
        if lock is not None:
            with lock:
                if getattr(self, "_colab_connector_inflight", False):
                    if callable(on_done):
                        try:
                            on_done(False, "Colab 연결 런처가 이미 실행 중입니다. 잠시만 기다려 주세요.")
                        except Exception:
                            pass
                    return False
                self._colab_connector_inflight = True

        def _finish(ok: bool, msg: str) -> None:
            if lock is not None:
                with lock:
                    self._colab_connector_inflight = False
            if callable(on_done):
                try:
                    on_done(bool(ok), str(msg))
                except Exception:
                    pass

        def _worker() -> None:
            try:
                # 1) Fast Drive / live Colab CLI rediscovery check before opening launcher UI
                refreshed, ref_msg = self._try_refresh_colab_endpoint_from_drive(force=True, timeout_sec=8.0)
                if refreshed:
                    _finish(True, ref_msg)
                    return

                if bool(getattr(self, "_colab_s2pro_offline_warned", False)):
                    cli_refreshed, cli_msg = self._try_refresh_colab_endpoint_from_cli(
                        force=True,
                        timeout_sec=8.0,
                        require_new_or_offline=True,
                    )
                    if cli_refreshed:
                        _finish(True, cli_msg)
                        return

                # 2) Spawn Colab S2-Pro launcher without launching a second MomoTalk instance
                launcher_path = ROOT_DIR / "tools" / "colab_s2pro_launcher.py"
                if not launcher_path.exists():
                    _finish(False, "Colab 자동 연결 런처(tools/colab_s2pro_launcher.py)를 찾을 수 없습니다.")
                    return

                # Release any old local SSH tunnel owned by this app before spawning the launcher
                # so the launcher can cleanly verify via temporary SSH port-forward without slot conflicts.
                stop_ssh_fn = getattr(_br_attr("colab_s2pro_backend"), "stop_colab_ssh_tunnel", None)
                if callable(stop_ssh_fn):
                    try:
                        stop_ssh_fn()
                    except Exception:
                        pass

                try:
                    self.log("🚀 [Colab S2-Pro] 자동 연결 런처를 실행합니다...")
                except Exception:
                    pass
                cmd = [sys.executable, str(launcher_path), "--no-launch"]
                proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR))
                self._colab_launcher_proc = proc
                try:
                    proc.wait()
                finally:
                    if getattr(self, "_colab_launcher_proc", None) is proc:
                        self._colab_launcher_proc = None

                if getattr(self, "_closing", False):
                    _finish(False, "앱이 종료되어 Colab 연결을 중단했습니다.")
                    return

                # 3) Reload updated Colab endpoint credentials from persisted user config
                try:
                    reloaded = _br_attr("load_user_config", load_user_config)(ROOT_DIR)
                except Exception:
                    reloaded = {}
                if isinstance(reloaded, dict) and isinstance(getattr(self, "cfg", None), dict):
                    cfg_lock = getattr(self, "_cfg_persist_lock", None)
                    colab_keys = (
                        "colab_s2pro_enabled",
                        "colab_s2pro_url",
                        "colab_s2pro_api_key",
                        "colab_s2pro_gpu_name",
                        "colab_s2pro_drive_folder_id",
                        "colab_s2pro_notebook_id",
                        "colab_s2pro_quant_mode",
                        "colab_s2pro_lora_mode",
                        "colab_s2pro_lora_scale",
                        "colab_s2pro_preserved_session",
                    )
                    if cfg_lock is not None:
                        with cfg_lock:
                            for k in colab_keys:
                                if k in reloaded:
                                    self.cfg[k] = reloaded[k]
                                elif k == "colab_s2pro_preserved_session":
                                    self.cfg.pop(k, None)
                    else:
                        for k in colab_keys:
                            if k in reloaded:
                                self.cfg[k] = reloaded[k]
                            elif k == "colab_s2pro_preserved_session":
                                self.cfg.pop(k, None)

                # Invalidate stale httpx.Client pool, DNS cache, and reference IDs before probing new endpoint
                self._invalidate_colab_backend_state(recycle_client=True)
                self._colab_last_cli_touch_mono = time.monotonic()

                status = self.get_colab_live_status(force_check=True)
                self._notify_studio_colab_status_changed(status)
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass
                if hasattr(self, "_refresh_colab_gpu_release_button"):
                    try:
                        self._schedule_ui(self._refresh_colab_gpu_release_button)
                    except Exception:
                        pass
                if status.get("state") == "connected":
                    self._colab_last_heartbeat_mono = time.monotonic()
                    self._colab_keepalive_busy_fail_streak = 0
                    self._colab_session_started_in_app = True
                    self._colab_exit_release_done = False
                    _finish(True, str(status.get("message") or "Colab S2-Pro 서버에 연결되었습니다!"))
                else:
                    _finish(False, str(status.get("message") or "Colab 서버 연결이 완료되지 않았습니다."))
            except Exception as exc:
                safe_err = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                _finish(False, f"Colab 연결 실행 중 오류가 발생했습니다: {safe_err}")

        th = threading.Thread(target=_worker, daemon=True, name="colab-connector-launch")
        th.start()
        return True

    def get_available_gemini_models_for_studio(self) -> dict[str, Any]:
        """
        Return the active Gemini backend mode, model choices, thinking level choices,
        and default persona variant for `VoiceReaderStudioDialog`.
        """
        cfg_dict = _safe_snapshot_cfg(self)
        raw_backend = str(cfg_dict.get("gemini_backend", "browser") or "browser").strip().lower()
        backend = "api" if raw_backend == "api" else "browser"

        if backend == "api":
            models: list[tuple[str, str]] = list(GEMINI_API_MODELS)
            seen = {c for c, _ in models}
            extra_fn = getattr(self, "_get_active_extra_api_models", None)
            extra_list = extra_fn("gemini") if callable(extra_fn) else []
            for extra in extra_list or ():
                ec = str(extra or "").strip()
                if ec and ec not in seen:
                    models.append((ec, ec))
                    seen.add(ec)
            get_api_fn = getattr(self, "_get_active_api_model", None)
            cfg_api_model = str(
                (get_api_fn("gemini") if callable(get_api_fn) else cfg_dict.get("gemini_api_model", ""))
                or "gemini-4-neon"
            ).strip()
            if cfg_api_model and cfg_api_model not in seen:
                models.insert(0, (cfg_api_model, cfg_api_model))
                seen.add(cfg_api_model)
            # Voice Reader Studio default model: Neon (`gemini-4-neon`), independent of live-call speed model
            default_model = (
                "gemini-4-neon"
                if "gemini-4-neon" in seen
                else (cfg_api_model if cfg_api_model in seen else models[0][0])
            )
        else:
            active_web_fn = getattr(self, "_active_web_models", None)
            models = list(active_web_fn("gemini")) if callable(active_web_fn) else list(GEMINI_BROWSER_MODELS)
            if not models:
                models = list(GEMINI_BROWSER_MODELS)
            seen = {c for c, _ in models}
            # Voice Reader Studio default model: Neon (`neon_4`), independent of live-call speed model
            default_model = (
                "neon_4"
                if "neon_4" in seen
                else ("hydrogen" if "hydrogen" in seen else models[0][0])
            )

        # Voice Reader Studio defaults: XHigh deep reasoning + Pure-Love persona (keep live-call defaults separate)
        default_thinking = "xhigh" if "xhigh" in GEMINI_THINKING_LEVEL_LABELS else "high"
        default_persona_variant = _br_attr("normalize_studio_persona_variant", _fallback_norm_variant)("fanon_pure_love")

        return {
            "backend": backend,
            "models": models,
            "default_model": default_model,
            "thinking_levels": list(GEMINI_THINKING_LEVELS),
            "default_thinking_level": default_thinking,
            "default_persona_variant": default_persona_variant,
        }

    def get_voice_reader_adaptation_prefs(self) -> dict[str, Any]:
        """Return persisted studio defaults (`info_retention`, `dialogue_style`, `explanation_depth`, `apply_trait_weights`, `batch_auto_mode`)."""
        cfg_dict = _safe_snapshot_cfg(self)
        adapter_mod = _br_attr("_script_persona_adapter_mod")
        norm_ret_fn = getattr(adapter_mod, "normalize_info_retention", None)
        norm_sty_fn = getattr(adapter_mod, "normalize_dialogue_style", None)
        norm_exp_fn = getattr(adapter_mod, "normalize_explanation_depth", None)
        default_exp = str(getattr(adapter_mod, "DEFAULT_EXPLANATION_DEPTH", "active") or "active").strip()
        raw_ret = str(cfg_dict.get("voice_reader_info_retention") or "keep_core").strip()
        raw_sty = str(cfg_dict.get("voice_reader_dialogue_style") or "tutor_1on1").strip()
        raw_exp = str(cfg_dict.get("voice_reader_explanation_depth") or default_exp).strip()
        raw_bam = str(cfg_dict.get("voice_reader_batch_auto_mode") or "adapt_verify_synth").strip().lower()
        info_retention = (
            norm_ret_fn(raw_ret)
            if callable(norm_ret_fn)
            else ("preserve_all" if raw_ret == "preserve_all" else "keep_core")
        )
        dialogue_style = (
            norm_sty_fn(raw_sty)
            if callable(norm_sty_fn)
            else (raw_sty if raw_sty in ("tutor_1on1", "lecture", "conversational", "immersive") else "tutor_1on1")
        )
        explanation_depth = (
            norm_exp_fn(raw_exp)
            if callable(norm_exp_fn)
            else (raw_exp if raw_exp in ("active", "moderate", "minimal") else default_exp)
        )
        batch_auto_mode = "adapt_verify" if raw_bam == "adapt_verify" else "adapt_verify_synth"
        return {
            "info_retention": info_retention,
            "dialogue_style": dialogue_style,
            "explanation_depth": explanation_depth,
            "apply_trait_weights": bool(cfg_dict.get("voice_reader_apply_trait_weights", True)),
            "batch_auto_mode": batch_auto_mode,
        }

    def save_voice_reader_adaptation_prefs(
        self,
        info_retention: str | None = None,
        dialogue_style: str | None = None,
        explanation_depth: str | None = None,
        apply_trait_weights: bool | None = None,
        batch_auto_mode: str | None = None,
    ) -> None:
        """Persist Voice Reader Studio's last selected adaptation/batch preferences to user config."""
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return
        adapter_mod = _br_attr("_script_persona_adapter_mod")
        norm_ret_fn = getattr(adapter_mod, "normalize_info_retention", None)
        norm_sty_fn = getattr(adapter_mod, "normalize_dialogue_style", None)
        norm_exp_fn = getattr(adapter_mod, "normalize_explanation_depth", None)
        default_exp = str(getattr(adapter_mod, "DEFAULT_EXPLANATION_DEPTH", "active") or "active").strip()
        changed = False
        def _apply_cfg_mutations() -> bool:
            nonlocal changed
            if info_retention is not None and str(info_retention).strip():
                clean_ret = norm_ret_fn(info_retention) if callable(norm_ret_fn) else str(info_retention).strip().lower()
                if cfg.get("voice_reader_info_retention") != clean_ret:
                    cfg["voice_reader_info_retention"] = clean_ret
                    changed = True
            if dialogue_style is not None and str(dialogue_style).strip():
                clean_sty = norm_sty_fn(dialogue_style) if callable(norm_sty_fn) else str(dialogue_style).strip().lower()
                if cfg.get("voice_reader_dialogue_style") != clean_sty:
                    cfg["voice_reader_dialogue_style"] = clean_sty
                    changed = True
            if explanation_depth is not None and str(explanation_depth).strip():
                if callable(norm_exp_fn):
                    clean_exp = norm_exp_fn(explanation_depth)
                else:
                    cand_exp = str(explanation_depth).strip().lower()
                    clean_exp = cand_exp if cand_exp in ("active", "moderate", "minimal") else default_exp
                if cfg.get("voice_reader_explanation_depth") != clean_exp:
                    cfg["voice_reader_explanation_depth"] = clean_exp
                    changed = True
            if apply_trait_weights is not None:
                clean_apply = bool(apply_trait_weights)
                if bool(cfg.get("voice_reader_apply_trait_weights", True)) != clean_apply:
                    cfg["voice_reader_apply_trait_weights"] = clean_apply
                    changed = True
            if batch_auto_mode is not None and str(batch_auto_mode).strip():
                raw_bam = str(batch_auto_mode).strip().lower()
                clean_bam = "adapt_verify" if raw_bam in ("adapt_verify", "adapt+verify", "각색+검증") else "adapt_verify_synth"
                if cfg.get("voice_reader_batch_auto_mode") != clean_bam:
                    cfg["voice_reader_batch_auto_mode"] = clean_bam
                    changed = True
            return changed

        lock = getattr(self, "_cfg_persist_lock", None)
        if lock is not None:
            with lock:
                _apply_cfg_mutations()
        else:
            _apply_cfg_mutations()
        if changed:
            persist_fn = getattr(self, "_persist_cfg_locked", None)
            if callable(persist_fn):
                try:
                    persist_fn()
                except Exception:
                    pass

    def _snapshot_cfg_dict_safe(self) -> dict[str, Any]:
        """Return a thread-safe shallow snapshot of `self.cfg` under `_cfg_persist_lock` when present."""
        lock = getattr(self, "_cfg_persist_lock", None)
        if lock is not None:
            try:
                with lock:
                    cfg = getattr(self, "cfg", None)
                    return dict(cfg) if isinstance(cfg, dict) else {}
            except Exception:
                pass
        cfg = getattr(self, "cfg", None)
        return dict(cfg) if isinstance(cfg, dict) else {}

    def get_studio_parallel_workers(self, *, backend_mode: str | None = None) -> int:
        """
        Return safe concurrent worker count (`1..3`) for Voice Reader Studio batch adapt/verify:
          - Gemini Official API (with non-empty key): up to 3 concurrent requests (honoring `studio_parallel_workers`)
          - Gemini Dedicated Browser: delegates to `browser.get_background_pool_concurrency()` (syncing explicit `studio_parallel_workers` if set, restoring default `2` when unset)
          - Claude / ChatGPT or unconfigured API: strictly 1
        """
        cfg_dict = _safe_snapshot_cfg(self)
        raw_pref = cfg_dict.get("studio_parallel_workers", None)
        parsed_pref: int | None = None
        if raw_pref is not None and not isinstance(raw_pref, bool) and str(raw_pref).strip() != "":
            try:
                pref_int = int(raw_pref)
                if pref_int > 0:
                    parsed_pref = max(1, min(3, pref_int))
            except Exception:
                parsed_pref = None

        eff_backend = (
            str(backend_mode).strip().lower()
            if backend_mode is not None and str(backend_mode).strip()
            else str(cfg_dict.get("gemini_backend", "browser") or "browser").strip().lower()
        )
        api_key = str(cfg_dict.get("gemini_api_key", "") or "").strip()
        if eff_backend == "api":
            if not api_key:
                return 1
            return parsed_pref if parsed_pref is not None else 3

        mgr = getattr(self, "gemini_mgr", None)
        browser = getattr(mgr, "browser", None) if mgr is not None else None
        if browser is not None:
            set_fn = getattr(browser, "set_background_pool_max_workers", None)
            if callable(set_fn):
                try:
                    set_fn(parsed_pref if parsed_pref is not None else 2)
                except Exception:
                    pass
        conc_fn = getattr(browser, "get_background_pool_concurrency", None) if browser is not None else None
        if callable(conc_fn):
            try:
                conc_val = max(1, min(3, int(conc_fn())))
                return min(conc_val, parsed_pref) if parsed_pref is not None else conc_val
            except Exception:
                return 1
        return 1

    def snapshot_character_trait_profile(self, char_id: str) -> dict[str, Any]:
        """Thread-safely snapshot a single character's Layer-3 trait profile for worker threads."""
        cid = str(char_id or "").strip()
        lock = getattr(self, "_cfg_persist_lock", None)
        if lock is not None:
            try:
                with lock:
                    cfg = getattr(self, "cfg", None)
                    return get_character_trait_profile(cfg if isinstance(cfg, dict) else {}, cid)
            except Exception:
                pass
        cfg = getattr(self, "cfg", None)
        return get_character_trait_profile(cfg if isinstance(cfg, dict) else {}, cid)

    def snapshot_multichar_trait_profiles(self, cast_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Thread-safely snapshot Layer-3 trait profiles for a multi-character cast."""
        ids = [str(c or "").strip() for c in (cast_ids or ()) if str(c or "").strip()]
        if not ids:
            return {}
        lock = getattr(self, "_cfg_persist_lock", None)
        if lock is not None:
            try:
                with lock:
                    cfg = getattr(self, "cfg", None)
                    cfg_d = cfg if isinstance(cfg, dict) else {}
                    return {cid: get_character_trait_profile(cfg_d, cid) for cid in ids}
            except Exception:
                pass
        cfg = getattr(self, "cfg", None)
        cfg_d = cfg if isinstance(cfg, dict) else {}
        return {cid: get_character_trait_profile(cfg_d, cid) for cid in ids}

    def adapt_reading_script(
        self,
        text: str,
        *,
        char_data: dict[str, Any],
        reply_lang: str = "ko",
        model_code: str = "",
        thinking_level: str = "medium",
        persona_variant: str = "official",
        adaptation_intensity: str = "preserve_info",
        info_retention: str | None = None,
        dialogue_style: str | None = None,
        explanation_depth: str | None = None,
        custom_instruction: str = "",
        target_engine: str = "auto",
        apply_trait_weights: bool | None = None,
        trait_profile: dict[str, Any] | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """
        Adapt raw text into an in-character spoken script with editable Korean inline acting
        tags via the active Gemini Browser or Official Gemini API backend without disrupting
        live call threads or mutating `self.current_char`.
        """
        cfg_dict = _safe_snapshot_cfg(self)
        target_char = dict(char_data) if isinstance(char_data, dict) and char_data else dict(self.current_char)
        eff_lang = self._resolve_reading_language(text, reply_lang)

        raw_backend = str(cfg_dict.get("gemini_backend", "browser") or "browser").strip().lower()
        api_key = str(cfg_dict.get("gemini_api_key", "") or "").strip()
        clean_model = str(model_code or "").strip()
        if clean_model.lower().startswith("gemini-") and api_key:
            backend_mode = "api"
        elif raw_backend == "api":
            backend_mode = "api"
        else:
            backend_mode = "browser"

        if not clean_model:
            info = self.get_available_gemini_models_for_studio()
            clean_model = str(info.get("default_model") or ("gemini-4-neon" if backend_mode == "api" else "neon_4"))

        mgr = getattr(self, "gemini_mgr", None)
        browser_backend = getattr(mgr, "browser", None) if mgr is not None else None
        api_backend = getattr(mgr, "api", None) if mgr is not None else None

        use_traits = (
            bool(apply_trait_weights)
            if apply_trait_weights is not None
            else bool(cfg_dict.get("voice_reader_apply_trait_weights", True))
        )
        if not use_traits:
            trait_prof = None
        elif isinstance(trait_profile, dict):
            trait_prof = dict(trait_profile)
        else:
            cid_t = str(target_char.get("id") or "")
            snap_fn = getattr(self, "snapshot_character_trait_profile", None)
            trait_prof = snap_fn(cid_t) if callable(snap_fn) else BridgeColabMixin.snapshot_character_trait_profile(self, cid_t)

        extra_kw = self._filter_supported_kwargs(
            _br_attr("adapt_script_for_character"),
            {
                "target_engine": target_engine,
                "info_retention": info_retention,
                "dialogue_style": dialogue_style,
                "explanation_depth": explanation_depth,
                "custom_instruction": custom_instruction,
                "trait_profile": trait_prof,
            },
        )
        return _br_attr("adapt_script_for_character")(
            text,
            char_data=target_char,
            reply_lang=eff_lang,
            backend_mode=backend_mode,
            model_code=clean_model,
            thinking_level=thinking_level,
            persona_variant=persona_variant,
            adaptation_intensity=adaptation_intensity,
            browser_backend=browser_backend,
            api_backend=api_backend,
            api_key=api_key,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            **extra_kw,
        )

    def adapt_multicharacter_reading_script(
        self,
        raw_text: str,
        cast: Sequence[dict[str, Any]],
        *,
        reply_lang: str = "ko",
        persona_variant: str = "official",
        intensity: str = "preserve_info",
        info_retention: str | None = None,
        dialogue_style: str | None = None,
        explanation_depth: str | None = None,
        custom_instruction: str = "",
        target_engine: str = "auto",
        model_code: str | None = None,
        thinking_level: str = "medium",
        apply_trait_weights: bool | None = None,
        trait_profiles_by_char: dict[str, dict[str, Any]] | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[..., None] | None = None,
    ) -> str:
        """
        Adapt raw text into a multi-character (`2..4` cast) audio drama script via the active
        Gemini Browser or Official Gemini API backend without disrupting live calls.
        """
        adapt_multi_fn = getattr(_br_attr("_script_persona_adapter_mod"), "adapt_multicharacter_script_with_gemini", None)
        if not callable(adapt_multi_fn):
            raise RuntimeError("다중 캐릭터 대본 각색 모듈(adapt_multicharacter_script_with_gemini)을 찾을 수 없습니다.")

        cfg_dict = _safe_snapshot_cfg(self)
        eff_lang = self._resolve_reading_language(raw_text, reply_lang)

        raw_backend = str(cfg_dict.get("gemini_backend", "browser") or "browser").strip().lower()
        api_key = str(cfg_dict.get("gemini_api_key", "") or "").strip()
        clean_model = str(model_code or "").strip()
        if clean_model.lower().startswith("gemini-") and api_key:
            backend_mode = "api"
        elif raw_backend == "api":
            backend_mode = "api"
        else:
            backend_mode = "browser"

        if not clean_model:
            info = self.get_available_gemini_models_for_studio()
            clean_model = str(info.get("default_model") or ("gemini-4-neon" if backend_mode == "api" else "neon_4"))

        mgr = getattr(self, "gemini_mgr", None)
        browser_backend = getattr(mgr, "browser", None) if mgr is not None else None
        api_backend = getattr(mgr, "api", None) if mgr is not None else None

        cast_list = [dict(c) for c in (cast or ()) if isinstance(c, dict)]
        use_traits = (
            bool(apply_trait_weights)
            if apply_trait_weights is not None
            else bool(cfg_dict.get("voice_reader_apply_trait_weights", True))
        )
        resolved_trait_map: dict[str, dict[str, Any]] | None = None
        if use_traits:
            if isinstance(trait_profiles_by_char, dict):
                resolved_trait_map = {
                    str(k).strip(): dict(v)
                    for k, v in trait_profiles_by_char.items()
                    if str(k).strip() and isinstance(v, dict)
                }
            else:
                cast_cids = [str(c.get("id") or "").strip() for c in cast_list if str(c.get("id") or "").strip()]
                snap_multi_fn = getattr(self, "snapshot_multichar_trait_profiles", None)
                resolved_trait_map = (
                    snap_multi_fn(cast_cids)
                    if callable(snap_multi_fn)
                    else BridgeColabMixin.snapshot_multichar_trait_profiles(self, cast_cids)
                )
        call_kw = self._filter_supported_kwargs(
            adapt_multi_fn,
            {
                "reply_lang": eff_lang,
                "persona_variant": persona_variant,
                "intensity": intensity,
                "adaptation_intensity": intensity,
                "info_retention": info_retention,
                "dialogue_style": dialogue_style,
                "explanation_depth": explanation_depth,
                "custom_instruction": custom_instruction,
                "target_engine": target_engine,
                "trait_profiles_by_char": resolved_trait_map,
                "backend_mode": backend_mode,
                "model_code": clean_model,
                "thinking_level": thinking_level,
                "browser_backend": browser_backend,
                "api_backend": api_backend,
                "api_key": api_key,
                "cancel_event": cancel_event,
                "progress_cb": progress_cb,
            },
        )
        return str(adapt_multi_fn(raw_text, cast_list, **call_kw) or "")

    def verify_and_fix_reading_script(
        self,
        adapted_text: str,
        *,
        original_text: str = "",
        script_mode: str = "single",
        char_data: dict[str, Any] | None = None,
        cast: Sequence[dict[str, Any]] | None = None,
        reply_lang: str = "ko",
        persona_variant: str = "official",
        info_retention: str | None = None,
        dialogue_style: str | None = None,
        explanation_depth: str | None = None,
        custom_instruction: str = "",
        target_engine: str = "auto",
        model_code: str | None = None,
        thinking_level: str = "medium",
        apply_trait_weights: bool | None = None,
        trait_profile: dict[str, Any] | None = None,
        trait_profiles_by_char: dict[str, dict[str, Any]] | None = None,
        max_workers: int | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[..., None] | None = None,
    ) -> Any:
        """
        Verify an adapted reading script (single-char or 2-4 multi-char) against character
        persona/register rules, Layer-3 trait weights, TTS tag syntax, and optional original backup,
        returning a `ScriptVerificationResult` with surgical corrections without disrupting live calls.
        """
        verify_fn = getattr(_br_attr("_script_persona_adapter_mod"), "verify_and_fix_adapted_script", None)
        if not callable(verify_fn):
            raise RuntimeError("대본 검증 모듈(verify_and_fix_adapted_script)을 찾을 수 없습니다.")

        cfg_dict = _safe_snapshot_cfg(self)
        mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
        eff_lang = self._resolve_reading_language(adapted_text or original_text, reply_lang)

        raw_backend = str(cfg_dict.get("gemini_backend", "browser") or "browser").strip().lower()
        api_key = str(cfg_dict.get("gemini_api_key", "") or "").strip()
        clean_model = str(model_code or "").strip()
        if clean_model.lower().startswith("gemini-") and api_key:
            backend_mode = "api"
        elif raw_backend == "api":
            backend_mode = "api"
        else:
            backend_mode = "browser"

        if not clean_model:
            info = self.get_available_gemini_models_for_studio()
            clean_model = str(info.get("default_model") or ("gemini-4-neon" if backend_mode == "api" else "neon_4"))

        mgr = getattr(self, "gemini_mgr", None)
        browser_backend = getattr(mgr, "browser", None) if mgr is not None else None
        api_backend = getattr(mgr, "api", None) if mgr is not None else None

        target_char = (
            dict(char_data)
            if isinstance(char_data, dict) and char_data
            else (None if mode == "multi" else dict(self.current_char))
        )
        cast_list = [dict(c) for c in (cast or ()) if isinstance(c, dict)] if mode == "multi" else None

        use_traits = (
            bool(apply_trait_weights)
            if apply_trait_weights is not None
            else bool(cfg_dict.get("voice_reader_apply_trait_weights", True))
        )
        resolved_trait_prof: dict[str, Any] | None = None
        resolved_trait_map: dict[str, dict[str, Any]] | None = None
        if use_traits:
            if mode == "multi":
                if isinstance(trait_profiles_by_char, dict):
                    resolved_trait_map = {
                        str(k).strip(): dict(v)
                        for k, v in trait_profiles_by_char.items()
                        if str(k).strip() and isinstance(v, dict)
                    }
                elif cast_list:
                    cast_cids = [str(c.get("id") or "").strip() for c in cast_list if str(c.get("id") or "").strip()]
                    snap_multi_fn = getattr(self, "snapshot_multichar_trait_profiles", None)
                    resolved_trait_map = (
                        snap_multi_fn(cast_cids)
                        if callable(snap_multi_fn)
                        else BridgeColabMixin.snapshot_multichar_trait_profiles(self, cast_cids)
                    )
            else:
                if isinstance(trait_profile, dict):
                    resolved_trait_prof = dict(trait_profile)
                elif isinstance(target_char, dict):
                    cid_t = str(target_char.get("id") or "")
                    snap_fn = getattr(self, "snapshot_character_trait_profile", None)
                    resolved_trait_prof = (
                        snap_fn(cid_t)
                        if callable(snap_fn)
                        else BridgeColabMixin.snapshot_character_trait_profile(self, cid_t)
                    )

        eff_info_retention = (
            str(info_retention or "").strip()
            or str(cfg_dict.get("voice_reader_info_retention") or "").strip()
            or getattr(_br_attr("_script_persona_adapter_mod"), "DEFAULT_INFO_RETENTION", "keep_core")
        )
        eff_dialogue_style = (
            str(dialogue_style or "").strip()
            or str(cfg_dict.get("voice_reader_dialogue_style") or "").strip()
            or getattr(_br_attr("_script_persona_adapter_mod"), "DEFAULT_DIALOGUE_STYLE", "tutor_1on1")
        )
        eff_explanation_depth = (
            str(explanation_depth or "").strip()
            or str(cfg_dict.get("voice_reader_explanation_depth") or "").strip()
            or getattr(_br_attr("_script_persona_adapter_mod"), "DEFAULT_EXPLANATION_DEPTH", "active")
        )

        eff_max_workers = max_workers
        if eff_max_workers is None:
            try:
                pw_fn = getattr(self, "get_studio_parallel_workers", None)
                if callable(pw_fn):
                    try:
                        eff_max_workers = pw_fn(backend_mode=backend_mode)
                    except TypeError:
                        eff_max_workers = pw_fn()
                else:
                    eff_max_workers = BridgeColabMixin.get_studio_parallel_workers(
                        self, backend_mode=backend_mode
                    )
            except Exception:
                eff_max_workers = None

        call_kw = self._filter_supported_kwargs(
            verify_fn,
            {
                "original_text": str(original_text or ""),
                "script_mode": mode,
                "char_data": target_char,
                "cast": cast_list,
                "characters": getattr(self, "characters", None),
                "reply_lang": eff_lang,
                "persona_variant": persona_variant,
                "info_retention": eff_info_retention,
                "dialogue_style": eff_dialogue_style,
                "explanation_depth": eff_explanation_depth,
                "custom_instruction": custom_instruction,
                "target_engine": target_engine,
                "trait_profile": resolved_trait_prof,
                "trait_profiles_by_char": resolved_trait_map,
                "max_workers": eff_max_workers,
                "backend_mode": backend_mode,
                "model_code": clean_model,
                "thinking_level": thinking_level,
                "browser_backend": browser_backend,
                "api_backend": api_backend,
                "api_key": api_key,
                "cancel_event": cancel_event,
                "progress_cb": progress_cb,
            },
        )
        return verify_fn(adapted_text, **call_kw)

    def colab_s2pro_check_health(
        self,
        *,
        override_url: str | None = None,
        override_key: str | None = None,
    ) -> tuple[bool, str, float, list[str]]:
        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is None:
            return False, "Colab S2-Pro 백엔드가 초기화되지 않았습니다.", 0.0, []
        ok, msg, rtt_ms, refs = backend.check_health(override_url=override_url, override_key=override_key)
        if override_url is None:
            if ok:
                self.last_http_activity = time.time()
                self._colab_last_heartbeat_mono = time.monotonic()
                self._colab_keepalive_busy_fail_streak = 0
                self._colab_s2pro_offline_warned = False
                self._sync_detected_colab_gpu_name_from_backend(backend)
            elif self._is_colab_s2pro_enabled():
                self._colab_s2pro_offline_warned = True
            try:
                self._schedule_ui(self._refresh_companion_badges)
            except Exception:
                pass
            self._notify_studio_colab_status_changed()
        return ok, msg, rtt_ms, refs

    def colab_s2pro_shutdown_gpu(
        self,
        *,
        unassign: bool = True,
        override_url: str | None = None,
        override_key: str | None = None,
        timeout: float = 10.0,
    ) -> tuple[bool, str]:
        """Request remote shutdown (and optional Colab GPU runtime unassign + CLI session teardown) on the S2-Pro server."""
        backend = getattr(self, "colab_s2pro_backend", None)
        if backend is None:
            return False, "Colab S2-Pro 백엔드가 초기화되지 않았습니다."
        ok, msg = backend.request_remote_shutdown(
            unassign=unassign,
            override_url=override_url,
            override_key=override_key,
            timeout=timeout,
        )
        # If HTTP remote shutdown failed (e.g. tunnel rotated/530/ConnectError or missing API key)
        # while a local `google-colab-cli` (`ba-s2pro`) GPU VM session exists, stop it directly!
        if (not ok) and unassign and override_url is None:
            stop_cli_fn = getattr(backend, "stop_local_cli_session_if_present", None)
            if callable(stop_cli_fn):
                try:
                    ok_cli, msg_cli = stop_cli_fn(timeout_sec=min(12.0, max(5.0, float(timeout))))
                except Exception:
                    ok_cli, msg_cli = False, ""
                if ok_cli:
                    ok = True
                    msg = msg_cli or "Colab CLI GPU 세션을 종료하고 반납했습니다."
            if not ok:
                pres_s2_sd = _detect_s2pro_preserved_fields(self, online=False)
                pres_ep_s2 = str(pres_s2_sd.get("preserved_endpoint") or "").strip()
                unassign_s2_fn = getattr(_br_attr("colab_s2pro_backend"), "unassign_colab_cli_endpoint", None)
                if pres_ep_s2 and callable(unassign_s2_fn):
                    try:
                        ok_un_s2, msg_un_s2 = unassign_s2_fn(pres_ep_s2, timeout_sec=min(18.0, max(6.0, float(timeout))))
                    except Exception:
                        ok_un_s2, msg_un_s2 = False, ""
                    if ok_un_s2:
                        ok = True
                        msg = msg_un_s2 or "보존된 Colab S2-Pro GPU 런타임을 직접 반납했습니다."
        if ok:
            _clear_s2pro_preserved_session(self)
            stop_ssh_fn = getattr(_br_attr("colab_s2pro_backend"), "stop_colab_ssh_tunnel", None)
            if callable(stop_ssh_fn) and override_url is None:
                try:
                    stop_ssh_fn()
                except Exception:
                    pass
            self._colab_s2pro_offline_warned = True
            cfg = getattr(self, "cfg", None)
            if isinstance(cfg, dict) and (
                override_url is None
                or str(override_url).strip().rstrip("/") == str(cfg.get("colab_s2pro_url", "") or "").strip().rstrip("/")
            ):
                self._colab_session_started_in_app = False
                lock = getattr(self, "_cfg_persist_lock", None)
                try:
                    if lock is not None:
                        with lock:
                            cfg["colab_s2pro_enabled"] = False
                            _br_attr("save_user_config", save_user_config)(cfg)
                    else:
                        cfg["colab_s2pro_enabled"] = False
                        _br_attr("save_user_config", save_user_config)(cfg)
                except Exception:
                    pass
            try:
                self.log(f"🛑 [Colab S2-Pro] {msg}")
            except Exception:
                pass
            try:
                self._schedule_ui(self._refresh_companion_badges)
            except Exception:
                pass
            self._notify_studio_colab_status_changed()
        return ok, msg

    # ------------------------------------------------------------------
    # Private Local-Only Colab Drama 3 Studio Bridge (Strictly Isolated
    # from Live Calls & S2-Pro — Voice Reader Studio ONLY)
    # ------------------------------------------------------------------

    def is_drama3_available(self) -> bool:
        """Return True iff the private local-only `colab_drama3_backend` extension is available."""
        return _br_attr("colab_drama3_backend") is not None

    def is_colab_drama3_native_multi_speaker_supported(self) -> bool:
        """
        Return True iff the connected Colab Drama 3 server supports native multi-speaker
        `<|speaker:N|>` synthesis in a single upstream call.
        Safely delegates to `self.colab_drama3_backend.supports_native_multi_speaker()`,
        returning `False` when unavailable, unconfigured, or unchecked.
        """
        if not self.is_drama3_available():
            return False
        backend = self._get_colab_drama3_backend()
        if backend is None:
            return False
        sup_fn = getattr(backend, "supports_native_multi_speaker", None)
        if callable(sup_fn):
            try:
                return bool(sup_fn())
            except Exception:
                return False
        last_info = getattr(backend, "last_health_info", None)
        if isinstance(last_info, dict) and "native_multi_speaker" in last_info:
            return bool(last_info.get("native_multi_speaker"))
        cached = self._get_drama3_status_cache()
        if isinstance(cached, dict) and "native_multi_speaker" in cached:
            return bool(cached.get("native_multi_speaker"))
        return False

    def _get_colab_drama3_backend(self) -> Any:
        if not self.is_drama3_available():
            return None
        return getattr(self, "colab_drama3_backend", None)

    @staticmethod
    def _clean_drama3_meta_str(val: Any, max_len: int = 120) -> str:
        s = "".join(ch for ch in str(val or "").replace("\x00", "") if ord(ch) >= 32 and ord(ch) != 127).strip()
        return s[:max_len]

    def _build_drama3_status_dict(
        self,
        *,
        configured: bool,
        online: bool,
        state: str,
        url: str = "",
        gpu: str = "",
        vram_gb: float = 0.0,
        model: str = "",
        quantization: str = "",
        custom_model: str = "",
        multi_speaker: bool = False,
        native_multi_speaker: bool | None = None,
        message: str = "",
        auth_error: bool = False,
        error_kind: str = "",
        ok: bool | None = None,
        session_preserved: bool = False,
        preserved_session_id: str = "",
        preserved_endpoint: str = "",
        preserved_gpu_type: str = "",
        preserved_vram_gb: float = 0.0,
        preserved_reason: str = "",
    ) -> dict[str, Any]:
        try:
            vram_f = float(vram_gb or 0.0)
            vram_clean = round(vram_f, 1) if math.isfinite(vram_f) and vram_f > 0.0 else 0.0
        except (TypeError, ValueError):
            vram_clean = 0.0
        safe_msg = _redact_secrets(str(message or "").strip(), extra_secrets=self._active_secret_values())
        eff_native_ms = bool(native_multi_speaker) if native_multi_speaker is not None else False
        is_auth = bool(auth_error)
        clean_err_kind = str(error_kind or "").strip()
        if is_auth and not clean_err_kind:
            clean_err_kind = "auth"
        pres_fields = _build_preserved_gpu_fields(
            online=bool(online),
            session_preserved=bool(session_preserved),
            preserved_session_id=preserved_session_id,
            preserved_endpoint=preserved_endpoint,
            preserved_gpu_type=preserved_gpu_type or gpu,
            preserved_vram_gb=preserved_vram_gb or vram_clean,
            preserved_reason=preserved_reason,
        )
        return {
            "ok": bool(online if ok is None else ok),
            "configured": bool(configured),
            "online": bool(online),
            "state": str(state or "offline"),
            "gpu": self._clean_drama3_meta_str(gpu, 80),
            "vram_gb": vram_clean,
            "model": self._clean_drama3_meta_str(model, 160),
            "quantization": self._clean_drama3_meta_str(quantization, 32),
            "custom_model": self._clean_drama3_meta_str(custom_model, 160),
            "multi_speaker": bool(multi_speaker),
            "native_multi_speaker": eff_native_ms,
            "url": str(url or "").strip(),
            "message": safe_msg,
            "auth_error": is_auth,
            "error_kind": clean_err_kind,
            **pres_fields,
        }

    def _drama3_status_from_health_info(self, info: dict[str, Any], *, url: str) -> dict[str, Any]:
        cfg = getattr(self, "cfg", None)
        cfg_gpu = str(cfg.get("colab_drama3_gpu_name", "") or "").strip() if isinstance(cfg, dict) else ""
        raw_gpu = self._clean_drama3_meta_str(info.get("gpu") or cfg_gpu, 80)
        gpu_short = self._format_short_gpu_label(raw_gpu) or raw_gpu
        try:
            vram_gb = float(info.get("vram_gb", 0.0) or 0.0)
            if not math.isfinite(vram_gb) or vram_gb < 0.0:
                vram_gb = 0.0
        except (TypeError, ValueError):
            vram_gb = 0.0
        model = self._clean_drama3_meta_str(info.get("model") or "fishaudio/drama-3", 160)
        quant_raw = self._clean_drama3_meta_str(info.get("quantization") or "fp8", 32)
        quant_lbl = quant_raw.upper() if quant_raw else "FP8"
        custom_model = self._clean_drama3_meta_str(info.get("custom_model") or "", 160)
        multi_speaker = bool(info.get("multi_speaker", True))
        if "native_multi_speaker" in info:
            native_multi_speaker = bool(info.get("native_multi_speaker"))
        else:
            native_multi_speaker = bool(info.get("multi_speaker", False))

        gpu_display = gpu_short
        if vram_gb >= 1.0 and gpu_display and "GB" not in gpu_display.upper():
            gpu_display = f"{gpu_display} {int(round(vram_gb))}GB"
        meta_bits = [x for x in (gpu_display, quant_lbl) if x]
        if custom_model:
            meta_bits.append(f"커스텀: {Path(custom_model).name}")
        meta_suffix = f" ({' · '.join(meta_bits)})" if meta_bits else ""
        msg = f"Drama 3 연결됨{meta_suffix}"

        return self._build_drama3_status_dict(
            configured=True,
            online=True,
            state="connected",
            url=url,
            gpu=raw_gpu or gpu_short,
            vram_gb=vram_gb,
            model=model,
            quantization=quant_raw or "fp8",
            custom_model=custom_model,
            multi_speaker=multi_speaker,
            native_multi_speaker=native_multi_speaker,
            message=msg,
            auth_error=False,
            ok=True,
        )

    def _set_drama3_status_cache(self, status: dict[str, Any] | None) -> None:
        lock = getattr(self, "_colab_drama3_status_lock", None)
        if lock is not None:
            with lock:
                self._colab_drama3_status_cache = dict(status) if isinstance(status, dict) else None
        else:
            self._colab_drama3_status_cache = dict(status) if isinstance(status, dict) else None

    def _get_drama3_status_cache(self) -> dict[str, Any] | None:
        lock = getattr(self, "_colab_drama3_status_lock", None)
        if lock is not None:
            with lock:
                c = getattr(self, "_colab_drama3_status_cache", None)
                return dict(c) if isinstance(c, dict) else None
        c = getattr(self, "_colab_drama3_status_cache", None)
        return dict(c) if isinstance(c, dict) else None

    def _mark_colab_drama3_session_active(self, active: bool, *, persist: bool = True) -> None:
        """Track whether a live Colab Drama 3 GPU session needs automatic release on app close."""
        flag = bool(active)
        self._colab_drama3_session_active = flag
        if flag:
            rel_lock = getattr(self, "_colab_exit_release_lock", None)
            if rel_lock is not None:
                with rel_lock:
                    self._colab_exit_release_done = False
            else:
                self._colab_exit_release_done = False
        else:
            self._colab_drama3_last_heartbeat_mono = 0.0

        if not persist:
            return
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return
        if bool(cfg.get("colab_drama3_session_active", False)) == flag:
            return
        lock = getattr(self, "_cfg_persist_lock", None)
        try:
            if lock is not None:
                with lock:
                    cfg["colab_drama3_session_active"] = flag
                    _br_attr("save_user_config", save_user_config)(cfg)
            else:
                cfg["colab_drama3_session_active"] = flag
                _br_attr("save_user_config", save_user_config)(cfg)
        except Exception:
            pass

    def _persist_drama3_config(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        gpu_name: str | None = None,
        drive_folder_id: str | None = None,
        notebook_id: str | None = None,
        remote_port: int | None = None,
        session_active: bool | None = None,
        invalidate_backend: bool = False,
    ) -> None:
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return
        lock = getattr(self, "_cfg_persist_lock", None)

        def _apply() -> None:
            if url is not None:
                clean_u = str(url).strip()
                cfg["colab_drama3_url"] = clean_u
                if remote_port is None and clean_u.lower().startswith("https://"):
                    cfg.pop("colab_drama3_remote_port", None)
            if remote_port is not None:
                try:
                    rp_i = int(remote_port)
                    if 1 <= rp_i <= 65535:
                        cfg["colab_drama3_remote_port"] = rp_i
                    else:
                        cfg.pop("colab_drama3_remote_port", None)
                except (TypeError, ValueError):
                    pass
            if api_key is not None:
                cfg["colab_drama3_api_key"] = str(api_key).strip()
            if gpu_name is not None:
                cfg["colab_drama3_gpu_name"] = self._clean_drama3_meta_str(gpu_name, 64)
            if drive_folder_id is not None:
                cfg["colab_drama3_drive_folder_id"] = str(drive_folder_id).strip()
            if notebook_id is not None:
                cfg["colab_drama3_notebook_id"] = str(notebook_id).strip()
            if session_active is not None:
                cfg["colab_drama3_session_active"] = bool(session_active)
            _br_attr("save_user_config", save_user_config)(cfg)

        try:
            if lock is not None:
                with lock:
                    _apply()
            else:
                _apply()
        except Exception:
            pass

        if session_active is not None:
            self._mark_colab_drama3_session_active(bool(session_active), persist=False)

        if invalidate_backend:
            backend = self._get_colab_drama3_backend()
            if backend is not None:
                inv_fn = getattr(backend, "invalidate_endpoint_state", None)
                if callable(inv_fn):
                    try:
                        inv_fn(recycle_client=True)
                        return
                    except Exception:
                        pass
                reset_fn = getattr(backend, "reset_cache", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:
                        pass

    def _probe_drama3_endpoint_health(
        self,
        *,
        url: str,
        api_key: str,
        timeout: float = 8.0,
        use_live_backend: bool = False,
    ) -> dict[str, Any]:
        """
        Verify a Drama 3 server endpoint via `health_check()` without mutating `self.cfg`.
        Strictly rejects S2-Pro servers.
        """
        if not self.is_drama3_available():
            raise RuntimeError("Drama 3 전용 확장 모듈을 사용할 수 없습니다.")
        backend = self._get_colab_drama3_backend()
        d3_err_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3Error", RuntimeError)

        def _verify_payload(info: Any) -> dict[str, Any]:
            if not isinstance(info, dict):
                raise d3_err_cls("Colab Drama 3 상태 응답 형식이 올바르지 않습니다.")
            fam = str(info.get("model_family") or "").strip().lower()
            mdl = str(info.get("model") or "").strip().lower()
            if (fam and fam != "drama-3") or ("s2-pro" in mdl or "s2_pro" in mdl or "s2pro" in mdl):
                err = d3_err_cls("이 주소는 S2-Pro 서버입니다. Drama 3 전용 노트북의 주소를 입력해 주세요.")
                try:
                    setattr(err, "error_kind", "wrong_model_family")
                except Exception:
                    pass
                raise err
            return info

        if use_live_backend and backend is not None:
            hc_fn = getattr(backend, "health_check", None)
            if callable(hc_fn):
                # A3-1 fix: Pass caller-supplied `url`/`api_key` whenever supported so shifted
                # SSH loopback ports or freshly synced keys never hit stale `_validated_url_cache`.
                want_kw: dict[str, Any] = {"timeout": timeout}
                if str(url or "").strip():
                    want_kw["override_url"] = str(url).strip()
                if str(api_key or "").strip():
                    want_kw["override_key"] = str(api_key).strip()
                sup = self._filter_supported_kwargs(hc_fn, want_kw)
                return _verify_payload(hc_fn(**sup))
            return _verify_payload(backend.health_check(timeout=timeout))

        if backend is not None:
            hc_fn = getattr(backend, "health_check", None)
            if callable(hc_fn):
                sup = self._filter_supported_kwargs(
                    hc_fn,
                    {"timeout": timeout, "override_url": url, "override_key": api_key},
                )
                if "override_url" in sup:
                    return _verify_payload(hc_fn(**sup))

        d3_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3Backend", None)
        if not callable(d3_cls):
            raise RuntimeError("ColabDrama3Backend 클래스를 찾을 수 없습니다.")
        tmp_kw = self._filter_supported_kwargs(
            d3_cls,
            {
                "url_getter": lambda: url,
                "api_key_getter": lambda: api_key,
                "log_cb": self.log,
            },
        )
        tmp_backend = d3_cls(**tmp_kw)
        try:
            return _verify_payload(tmp_backend.health_check(timeout=timeout))
        finally:
            try:
                tmp_backend.close()
            except Exception:
                pass

    def _is_drama3_auth_exception(self, exc: Exception) -> bool:
        if _br_attr("colab_drama3_backend") is not None:
            auth_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3AuthError", None)
            if isinstance(auth_cls, type) and isinstance(exc, auth_cls):
                return True
        if str(getattr(exc, "error_kind", "") or "").strip().lower() in ("auth", "unauthorized", "401", "403"):
            return True
        return getattr(exc, "status_code", None) in (401, 403)

    def get_colab_drama3_status(self, force_refresh: bool = False) -> dict[str, Any]:
        """
        Return normalized Colab Drama 3 telemetry for Voice Reader Studio:
          `configured`, `online`, `state`, `gpu`, `vram_gb`, `model`, `quantization`,
          `custom_model`, `multi_speaker`, `url`, `message`, `auth_error` (+ `ok`).
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
            )

        cfg = getattr(self, "cfg", None)
        raw_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        raw_key = str((cfg.get("colab_drama3_api_key", "") if isinstance(cfg, dict) else "") or "").strip()
        cfg_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()
        backend = self._get_colab_drama3_backend()

        pres_fields = _detect_drama3_preserved_fields(self, online=False)
        pres_kw = _preserved_status_kwargs(pres_fields)

        if not raw_url or backend is None:
            if pres_fields["session_preserved"]:
                gpu_disp = pres_fields["preserved_gpu_type"] or cfg_gpu or pres_fields["preserved_session_id"]
                reason_note = (
                    f" ({pres_fields['preserved_reason']})" if pres_fields["preserved_reason"] else ""
                )
                return self._build_drama3_status_dict(
                    configured=bool(raw_url),
                    online=False,
                    state="offline",
                    url=raw_url,
                    gpu=pres_fields["preserved_gpu_type"] or cfg_gpu,
                    vram_gb=pres_fields["preserved_vram_gb"],
                    message=(
                        f"🛡️ 보존된 Drama 3 GPU 세션({gpu_disp})이 살아 있습니다{reason_note}. "
                        "[⚡ 자동 연결]로 바로 이어서 연결하거나 [🛑 GPU 반납]으로 종료해 주세요."
                    ),
                    error_kind="session_preserved",
                    **pres_kw,
                )
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unconfigured",
                url=raw_url,
                message="Colab Drama 3 서버가 설정되어 있지 않습니다.",
            )

        if not force_refresh:
            cached = self._get_drama3_status_cache()
            if cached is not None and str(cached.get("url") or "").strip().rstrip("/") == raw_url.rstrip("/"):
                if (not cached.get("online")) and pres_fields["session_preserved"] and (not cached.get("session_preserved")):
                    merged = dict(cached)
                    merged.update(pres_fields)
                    return merged
                return cached
            last_info = getattr(backend, "last_health_info", None)
            if isinstance(last_info, dict) and float(last_info.get("checked_at", 0.0) or 0.0) > 0.0:
                if bool(last_info.get("ok")) and not bool(getattr(self, "_colab_drama3_offline_warned", False)):
                    return self._drama3_status_from_health_info(last_info, url=raw_url)
                err_kind = str(last_info.get("error_kind") or "").strip().lower()
                is_auth = err_kind in ("auth", "unauthorized", "401", "403")
                err_msg = str(last_info.get("error") or "Colab Drama 3 서버가 오프라인입니다.")
                return self._build_drama3_status_dict(
                    configured=True,
                    online=False,
                    state="offline",
                    url=raw_url,
                    gpu=str(last_info.get("gpu") or cfg_gpu or pres_fields["preserved_gpu_type"]),
                    vram_gb=float(last_info.get("vram_gb", 0.0) or pres_fields["preserved_vram_gb"] or 0.0),
                    model=str(last_info.get("model") or ""),
                    quantization=str(last_info.get("quantization") or ""),
                    custom_model=str(last_info.get("custom_model") or ""),
                    multi_speaker=bool(last_info.get("multi_speaker", False)),
                    native_multi_speaker=bool(
                        last_info.get("native_multi_speaker", last_info.get("multi_speaker", False))
                    ),
                    message=err_msg,
                    auth_error=is_auth,
                    error_kind=("auth" if is_auth else (err_kind or "offline")),
                    **pres_kw,
                )
            return self._build_drama3_status_dict(
                configured=True,
                online=False,
                state="offline",
                url=raw_url,
                gpu=cfg_gpu or pres_fields["preserved_gpu_type"],
                vram_gb=pres_fields["preserved_vram_gb"],
                message="Drama 3 서버 연결 확인 전입니다.",
                **pres_kw,
            )

        try:
            info = self._probe_drama3_endpoint_health(
                url=raw_url,
                api_key=raw_key,
                timeout=8.0,
                use_live_backend=True,
            )
        except Exception as exc:
            is_auth = self._is_drama3_auth_exception(exc)
            exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
            self._colab_drama3_offline_warned = True
            status = self._build_drama3_status_dict(
                configured=True,
                online=False,
                state="offline",
                url=raw_url,
                gpu=cfg_gpu or pres_fields["preserved_gpu_type"],
                vram_gb=pres_fields["preserved_vram_gb"],
                message=str(exc) or "Colab Drama 3 서버에 연결할 수 없습니다.",
                auth_error=is_auth,
                error_kind=("auth" if is_auth else (exc_kind or "offline")),
                **pres_kw,
            )
            self._set_drama3_status_cache(status)
            return status

        self._colab_drama3_offline_warned = False
        _clear_drama3_preserved_session(self)
        self._mark_colab_drama3_session_active(True)
        det_gpu = self._clean_drama3_meta_str(info.get("gpu") or "", 64)
        if det_gpu and isinstance(cfg, dict) and det_gpu != cfg_gpu:
            cfg["colab_drama3_gpu_name"] = det_gpu
        status = self._drama3_status_from_health_info(info, url=raw_url)
        self._set_drama3_status_cache(status)
        return status

    def wait_colab_drama3_server_idle(
        self,
        *,
        max_wait_sec: float = 25.0,
        cancel_event: threading.Event | None = None,
        poll_interval_sec: float = 1.5,
    ) -> dict[str, Any]:
        """
        Poll `colab_drama3_backend.health_check(timeout=10.0)` with short cancelable sleeps
        until `active_tts == 0` and `not busy` (or `max_wait_sec` expires, cancelled, or server
        becomes unreachable). Prevents Voice Reader Studio from piling duplicate retries onto a
        busy Drama 3 GPU after a Cloudflare 524/timeout.
        """
        def _cancelled() -> bool:
            return bool(getattr(self, "_closing", False) or (cancel_event is not None and cancel_event.is_set()))

        if not self.is_drama3_available():
            return {
                "idle": False,
                "ok": False,
                "online": False,
                "busy": False,
                "active_tts": 0,
                "cancelled": False,
                "timed_out": False,
                "waited_sec": 0.0,
                "status": None,
                "message": "Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
                "auth_error": False,
            }

        cfg = getattr(self, "cfg", None)
        raw_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        backend = self._get_colab_drama3_backend()
        if backend is None or not raw_url:
            return {
                "idle": False,
                "ok": False,
                "online": False,
                "busy": False,
                "active_tts": 0,
                "cancelled": False,
                "timed_out": False,
                "waited_sec": 0.0,
                "status": None,
                "message": "Colab Drama 3 서버가 설정되어 있지 않습니다.",
                "auth_error": False,
            }

        try:
            budget = float(max_wait_sec)
            if not math.isfinite(budget) or budget < 0.0:
                budget = 25.0
        except (TypeError, ValueError):
            budget = 25.0
        try:
            interval = float(poll_interval_sec)
            if not math.isfinite(interval) or interval <= 0.0:
                interval = 1.5
        except (TypeError, ValueError):
            interval = 1.5
        interval = max(0.05, min(5.0, interval))

        t0 = time.monotonic()
        deadline = t0 + budget
        last_online = False
        last_busy = False
        last_active = 0
        last_status: dict[str, Any] | None = None

        while True:
            if _cancelled():
                return {
                    "idle": False,
                    "ok": False,
                    "online": last_online,
                    "busy": last_busy,
                    "active_tts": last_active,
                    "cancelled": True,
                    "timed_out": False,
                    "waited_sec": round(time.monotonic() - t0, 2),
                    "status": last_status,
                    "message": "Drama 3 서버 대기 중 작업이 취소되었습니다.",
                    "auth_error": False,
                }

            rem_before = deadline - time.monotonic()
            probe_timeout = 10.0 if budget <= 0.0 else max(2.0, min(10.0, rem_before if rem_before > 0.0 else 2.0))
            try:
                info = backend.health_check(timeout=probe_timeout)
            except Exception as exc:
                is_auth = self._is_drama3_auth_exception(exc)
                exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
                if (not is_auth) and exc_kind == "auth":
                    exc_kind = ""
                is_timeout = exc_kind == "timeout"
                safe_err = _redact_secrets(
                    str(exc) or "Colab Drama 3 서버 상태를 확인할 수 없습니다.",
                    extra_secrets=self._active_secret_values(),
                )
                if not is_timeout:
                    self._colab_drama3_offline_warned = True
                    cfg_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()
                    self._set_drama3_status_cache(
                        self._build_drama3_status_dict(
                            configured=True,
                            online=False,
                            state="offline",
                            url=raw_url,
                            gpu=cfg_gpu,
                            message=safe_err,
                            auth_error=is_auth,
                            error_kind=("auth" if is_auth else (exc_kind or "offline")),
                        )
                    )
                return {
                    "idle": False,
                    "ok": False,
                    "online": False,
                    "busy": False,
                    "active_tts": 0,
                    "cancelled": False,
                    "timed_out": is_timeout,
                    "waited_sec": round(time.monotonic() - t0, 2),
                    "status": last_status,
                    "message": safe_err,
                    "auth_error": is_auth,
                }

            info_dict = info if isinstance(info, dict) else {}
            try:
                active_tts = max(0, int(info_dict.get("active_tts", 0) or 0))
            except (TypeError, ValueError):
                active_tts = 0
            busy = bool(info_dict.get("busy", False)) or (active_tts > 0)

            self._colab_drama3_offline_warned = False
            self._mark_colab_drama3_session_active(True)
            last_online = True
            last_busy = busy
            last_active = active_tts
            last_status = self._drama3_status_from_health_info(info_dict, url=raw_url)
            self._set_drama3_status_cache(last_status)

            if active_tts == 0 and not busy:
                return {
                    "idle": True,
                    "ok": True,
                    "online": True,
                    "busy": False,
                    "active_tts": 0,
                    "cancelled": False,
                    "timed_out": False,
                    "waited_sec": round(time.monotonic() - t0, 2),
                    "status": last_status,
                    "message": "Colab Drama 3 서버가 유휴 상태입니다.",
                    "auth_error": False,
                }

            rem_after = deadline - time.monotonic()
            if rem_after <= 0.0:
                return {
                    "idle": False,
                    "ok": False,
                    "online": True,
                    "busy": True,
                    "active_tts": active_tts,
                    "cancelled": False,
                    "timed_out": True,
                    "waited_sec": round(time.monotonic() - t0, 2),
                    "status": last_status,
                    "message": f"Colab Drama 3 서버가 아직 이전 합성 작업({max(1, active_tts)}건)을 처리 중입니다.",
                    "auth_error": False,
                }

            sleep_s = min(interval, rem_after)
            if cancel_event is not None:
                if cancel_event.wait(sleep_s):
                    return {
                        "idle": False,
                        "ok": False,
                        "online": last_online,
                        "busy": last_busy,
                        "active_tts": last_active,
                        "cancelled": True,
                        "timed_out": False,
                        "waited_sec": round(time.monotonic() - t0, 2),
                        "status": last_status,
                        "message": "Drama 3 서버 대기 중 작업이 취소되었습니다.",
                        "auth_error": False,
                    }
            else:
                time.sleep(sleep_s)

    def apply_colab_drama3_connection(self, raw_bundle: str) -> dict[str, Any]:
        """
        Parse a Drama 3 connection bundle via `parse_drama3_connection_bundle`, verify live
        Drama 3 health check (strictly rejecting S2-Pro servers!), and persist into `self.cfg`.
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
            )

        parse_fn = getattr(_br_attr("colab_drama3_backend"), "parse_drama3_connection_bundle", None)
        if not callable(parse_fn):
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 연결 번들 파서를 찾을 수 없습니다.",
            )

        cfg = getattr(self, "cfg", None)
        existing_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        existing_key = str((cfg.get("colab_drama3_api_key", "") if isinstance(cfg, dict) else "") or "").strip()

        try:
            parsed_url, parsed_key = parse_fn(str(raw_bundle or ""))
        except Exception as exc:
            return self._build_drama3_status_dict(
                configured=bool(existing_url),
                online=False,
                state="offline" if existing_url else "unconfigured",
                url=existing_url,
                message=str(exc) or "Drama 3 연결 정보를 해석하지 못했습니다.",
                auth_error=False,
            )

        eff_key = str(parsed_key or "").strip() or existing_key
        try:
            info = self._probe_drama3_endpoint_health(
                url=parsed_url,
                api_key=eff_key,
                timeout=10.0,
                use_live_backend=False,
            )
        except Exception as exc:
            is_auth = self._is_drama3_auth_exception(exc)
            exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
            if (not is_auth) and exc_kind == "auth":
                exc_kind = ""
            return self._build_drama3_status_dict(
                configured=bool(existing_url),
                online=False,
                state="offline" if existing_url else "unconfigured",
                url=parsed_url,
                message=str(exc) or "Colab Drama 3 서버 연결 확인에 실패했습니다.",
                auth_error=is_auth,
                error_kind=("auth" if is_auth else (exc_kind or "offline")),
            )

        det_gpu = self._clean_drama3_meta_str(info.get("gpu") or "", 64)
        self._persist_drama3_config(
            url=parsed_url,
            api_key=eff_key,
            gpu_name=det_gpu if det_gpu else None,
            session_active=True,
            invalidate_backend=True,
        )
        self._colab_drama3_offline_warned = False
        status = self._drama3_status_from_health_info(info, url=parsed_url)
        self._set_drama3_status_cache(status)
        try:
            self.log(f"✅ [Colab Drama 3] 서버 연결 및 검증 완료: {status['message']}")
        except Exception:
            pass
        return status

    def discover_colab_drama3_from_drive(self) -> dict[str, Any]:
        """
        Discover the active Colab Drama 3 endpoint from Google Drive (`drama3_server/live_endpoint.json`),
        verify live Drama 3 health check (never touching S2-Pro), and persist into `self.cfg`.
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
            )

        discover_fn = getattr(_br_attr("colab_drama3_backend"), "discover_colab_drama3_endpoint_from_drive", None)
        if not callable(discover_fn):
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 Drive 자동 탐색 기능을 찾을 수 없습니다.",
            )

        cfg = getattr(self, "cfg", None)
        folder_id = str((cfg.get("colab_drama3_drive_folder_id", "") if isinstance(cfg, dict) else "") or "").strip()
        existing_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        existing_key = str((cfg.get("colab_drama3_api_key", "") if isinstance(cfg, dict) else "") or "").strip()

        try:
            disc_kw = self._filter_supported_kwargs(
                discover_fn,
                {"drive_folder_id": folder_id, "timeout_sec": 12.0},
            )
            disc = discover_fn(**disc_kw)
        except Exception as exc:
            return self._build_drama3_status_dict(
                configured=bool(existing_url),
                online=False,
                state="offline" if existing_url else "unconfigured",
                url=existing_url,
                message=f"Google Drive Drama 3 조회 오류: {exc}",
            )

        if not isinstance(disc, dict) or not str(disc.get("url") or "").strip():
            return self._build_drama3_status_dict(
                configured=bool(existing_url),
                online=False,
                state="offline" if existing_url else "unconfigured",
                url=existing_url,
                message="Google Drive에서 실행 중인 Drama 3 서버 주소를 찾지 못했습니다. 노트북 실행 상태를 확인해 주세요.",
            )

        new_url = str(disc.get("url") or "").strip()
        new_key = str(disc.get("api_key") or disc.get("key") or "").strip() or existing_key
        disc_folder_raw = str(disc.get("drive_folder_id") or "").strip()
        clean_disc_folder = extract_google_drive_id(disc_folder_raw, kind="folder") if disc_folder_raw else ""

        try:
            info = self._probe_drama3_endpoint_health(
                url=new_url,
                api_key=new_key,
                timeout=10.0,
                use_live_backend=False,
            )
        except Exception as exc:
            is_auth = self._is_drama3_auth_exception(exc)
            exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
            if (not is_auth) and exc_kind == "auth":
                exc_kind = ""
            return self._build_drama3_status_dict(
                configured=bool(existing_url),
                online=False,
                state="offline" if existing_url else "unconfigured",
                url=new_url,
                message=str(exc) or "Drive에서 찾은 Drama 3 서버에 연결할 수 없습니다.",
                auth_error=is_auth,
                error_kind=("auth" if is_auth else (exc_kind or "offline")),
            )

        det_gpu = self._clean_drama3_meta_str(info.get("gpu") or disc.get("gpu") or "", 64)
        self._persist_drama3_config(
            url=new_url,
            api_key=new_key,
            gpu_name=det_gpu if det_gpu else None,
            drive_folder_id=clean_disc_folder if (clean_disc_folder and not folder_id) else None,
            session_active=True,
            invalidate_backend=True,
        )
        self._colab_drama3_offline_warned = False
        status = self._drama3_status_from_health_info(info, url=new_url)
        self._set_drama3_status_cache(status)
        try:
            self.log(f"🔄 [Colab Drama 3] Google Drive 자동 연결 완료: {status['message']}")
        except Exception:
            pass
        return status

    def open_colab_drama3_notebook(self) -> tuple[bool, str]:
        """
        Open the validated Google Colab URL for `BlueArchive_FishDrama3_Server_Colab.ipynb`,
        auto-discovering and persisting `colab_drama3_notebook_id` from Drive if blank.
        """
        if not self.is_drama3_available():
            return False, "Drama 3 전용 확장 모듈을 사용할 수 없습니다."

        cfg = getattr(self, "cfg", None)
        nb_id = str((cfg.get("colab_drama3_notebook_id", "") if isinstance(cfg, dict) else "") or "").strip()
        if nb_id:
            nb_id = extract_google_drive_id(nb_id, kind="notebook")

        if not nb_id:
            disc_nb_fn = getattr(_br_attr("colab_drama3_backend"), "discover_colab_drama3_notebook_id_from_drive", None)
            if callable(disc_nb_fn):
                try:
                    found_raw = str(disc_nb_fn() or "").strip()
                except Exception:
                    found_raw = ""
                found_id = extract_google_drive_id(found_raw, kind="notebook") if found_raw else ""
                if found_id:
                    nb_id = found_id
                    self._persist_drama3_config(notebook_id=found_id, invalidate_backend=False)

        build_url_fn = getattr(_br_attr("colab_drama3_backend"), "build_drama3_notebook_url", None)
        if callable(build_url_fn):
            raw_url = str(build_url_fn(nb_id or None) or "").strip()
        else:
            raw_url = (
                f"https://colab.research.google.com/drive/{nb_id}"
                if nb_id
                else "https://colab.research.google.com/"
            )

        try:
            safe_url = _br_attr("validate_colab_notebook_url")(raw_url)
        except ValueError as exc:
            return False, _redact_secrets(str(exc), extra_secrets=self._active_secret_values())

        try:
            opened = bool(webbrowser.open(safe_url))
        except Exception as exc:
            return False, f"브라우저를 열지 못했습니다: {_redact_secrets(str(exc), extra_secrets=self._active_secret_values())}"

        if not opened:
            return False, f"브라우저 자동 실행에 실패했습니다. 직접 열어 주세요: {safe_url}"
        return True, f"Colab Drama 3 노트북을 열었습니다: {safe_url}"

    def get_colab_drama3_gpu_choices(self) -> tuple[tuple[str, str], ...]:
        """Return Drama 3 GPU choices `(code, label)` (`G4` default, `A100` 80GB, `H100` 80GB)."""
        if self.is_drama3_available():
            choices = getattr(_br_attr("colab_drama3_backend"), "DRAMA3_COLAB_GPU_CHOICES", None)
            if isinstance(choices, (tuple, list)) and choices:
                return tuple((str(c), str(lbl)) for c, lbl in choices)
        return (
            ("G4", "G4 96GB (추천)"),
            ("A100", "A100 80GB"),
            ("H100", "H100 80GB"),
        )

    def get_colab_drama3_preferred_gpu(self) -> str:
        """Return persisted Drama 3 GPU choice (`G4` / `A100` / `H100`, default `'G4'`)."""
        cfg = getattr(self, "cfg", None)
        raw = str((cfg.get("colab_drama3_preferred_gpu", "") if isinstance(cfg, dict) else "") or "").strip()
        if self.is_drama3_available():
            norm_fn = getattr(_br_attr("colab_drama3_backend"), "normalize_drama3_gpu_choice", None)
            if callable(norm_fn):
                return str(norm_fn(raw))
        up = raw.upper()
        return up if up in ("G4", "A100", "H100") else "G4"

    def set_colab_drama3_preferred_gpu(self, gpu_choice: str) -> str:
        """Normalize and persist Drama 3 preferred GPU (`G4` / `A100` / `H100`, default `'G4'`)."""
        if self.is_drama3_available():
            norm_fn = getattr(_br_attr("colab_drama3_backend"), "normalize_drama3_gpu_choice", None)
            norm = str(norm_fn(gpu_choice)) if callable(norm_fn) else "G4"
        else:
            up = str(gpu_choice or "").strip().upper()
            norm = up if up in ("G4", "A100", "H100") else "G4"
        cfg = getattr(self, "cfg", None)
        if isinstance(cfg, dict):
            lock = getattr(self, "_cfg_persist_lock", None)
            try:
                if lock is not None:
                    with lock:
                        cfg["colab_drama3_preferred_gpu"] = norm
                        _br_attr("save_user_config", save_user_config)(cfg)
                else:
                    cfg["colab_drama3_preferred_gpu"] = norm
                    _br_attr("save_user_config", save_user_config)(cfg)
            except Exception:
                pass
        return norm

    def is_colab_drama3_cli_available(self) -> bool:
        """Return True when private Drama 3 backend AND official `google-colab-cli` are both available."""
        if not self.is_drama3_available():
            return False
        resolve_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
        if not callable(resolve_fn):
            return False
        try:
            return bool(resolve_fn())
        except Exception:
            return False

    @staticmethod
    def _drama3_gpu_matches_target(actual_gpu: str, target_gpu: str) -> bool:
        """Return True if an actual GPU model string matches the user's selected Drama 3 tier (`G4`/`A100`/`H100`)."""
        tgt = str(target_gpu or "").strip().upper()
        raw = str(actual_gpu or "").strip().upper()
        if not tgt or not raw:
            return False
        if tgt == "G4":
            return bool(re.search(r"\bG4\b", raw) or "PRO 6000" in raw or "BLACKWELL" in raw)
        if tgt == "A100":
            return "A100" in raw
        if tgt == "H100":
            return "H100" in raw
        return tgt in raw

    def auto_connect_colab_drama3(
        self,
        *,
        gpu_type: str | None = None,
        progress_cb: Callable[[str, float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        boot_timeout_sec: float = 900.0,
        max_low_vram_rejects: int = 5,
    ) -> dict[str, Any]:
        """
        1-click headless Google Colab CLI auto-connect for Fish Audio Drama 3 (no browser notebook!):
          - Supports `G4` (default, 96GB), `A100` (80GB ONLY — strictly rejects & immediately stops 40GB),
            and `H100` (80GB).
          - Completely isolated from S2-Pro (`ba-drama3` session, `/content/drama3_state`, dedicated API token).
          - Automatically stops any newly provisioned VM if cancelled or if boot fails so zero CU is wasted.
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
                ok=False,
            )

        app_cancel_ev = getattr(self, "_colab_drama3_auto_connect_cancel_ev", None)
        if app_cancel_ev is not None:
            if getattr(self, "_closing", False) or getattr(self, "_colab_exit_release_done", False):
                app_cancel_ev.set()
            else:
                app_cancel_ev.clear()

        def _cancelled() -> bool:
            return bool(
                getattr(self, "_closing", False)
                or (cancel_event is not None and cancel_event.is_set())
                or (app_cancel_ev is not None and app_cancel_ev.is_set())
            )

        def _report(msg: str, pct: float, phase: str = "") -> None:
            if callable(progress_cb):
                try:
                    progress_cb(str(msg), max(0.0, min(100.0, float(pct))), str(phase or ""))
                except Exception:
                    pass

        def _wait_cancelable(sec: float) -> bool:
            """Sleep up to `sec` seconds in short increments; return True if cancelled."""
            rem = max(0.0, float(sec))
            if rem <= 0.0:
                return _cancelled()
            if cancel_event is not None:
                steps = max(1, int(math.ceil(rem / 0.25)))
                step_s = rem / float(steps)
                for _ in range(steps):
                    if _cancelled():
                        return True
                    if cancel_event.wait(timeout=step_s):
                        return True
                return _cancelled()
            steps = max(1, int(math.ceil(rem / 0.25)))
            step_s = rem / float(steps)
            for _ in range(steps):
                if _cancelled():
                    return True
                time.sleep(step_s)
            return _cancelled()

        cfg = getattr(self, "cfg", None)
        cur_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        cur_key = str((cfg.get("colab_drama3_api_key", "") if isinstance(cfg, dict) else "") or "").strip()
        cur_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()

        lock = getattr(self, "_colab_drama3_auto_connect_lock", None)
        if lock is not None:
            if not lock.acquire(blocking=False):
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="checking",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="이미 Drama 3 자동 연결이 진행 중입니다.",
                    ok=False,
                )

        started_new_session = False
        need_provision = True
        need_bootstrap = True
        connected = False
        session_name = str(getattr(_br_attr("colab_drama3_backend"), "DRAMA3_COLAB_CLI_SESSION_NAME", "ba-drama3") or "ba-drama3")
        colab_bin: str | None = None
        pre_existing_orphan_endpoints: set[str] = set()
        preserved_prev = _get_drama3_preserved_session(self)
        known_session_endpoint = str((preserved_prev or {}).get("endpoint") or "").strip()
        allocated_gpu = str((preserved_prev or {}).get("gpu_type") or "").strip()
        allocated_vram_gb = float((preserved_prev or {}).get("vram_gb") or 0.0)
        vm_explicitly_handled = False
        self._colab_drama3_auto_connect_inflight = True

        def _cleanup_owned_vm() -> bool:
            nonlocal vm_explicitly_handled
            if not started_new_session or connected:
                return False
            d3_mod_c = _br_attr("colab_drama3_backend")
            stop_fn = getattr(d3_mod_c, "stop_colab_cli_drama3_session", None)
            unassign_fn = getattr(d3_mod_c, "unassign_drama3_colab_cli_endpoint", None)
            if not callable(unassign_fn):
                unassign_fn = getattr(_br_attr("colab_s2pro_backend"), "unassign_colab_cli_endpoint", None)
            ok_s = False
            if callable(stop_fn):
                try:
                    ok_s, _msg_s = stop_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                except Exception:
                    ok_s = False
            # N2 fix: If `colab stop` couldn't find the session (e.g. colab-cli pruned sessions.json),
            # fall back to direct endpoint unassign when we know our exact VM endpoint!
            if (not ok_s) and known_session_endpoint and callable(unassign_fn):
                try:
                    ok_un, _msg_un = unassign_fn(known_session_endpoint, colab_bin=colab_bin, timeout_sec=18.0)
                    if ok_un:
                        ok_s = True
                except Exception:
                    pass
            if ok_s:
                vm_explicitly_handled = True
                self._colab_drama3_offline_warned = True
                _clear_drama3_preserved_session(self)
                try:
                    self._mark_colab_drama3_session_active(False)
                except Exception:
                    pass
            return bool(ok_s)

        def _preserve_owned_vm(
            reason: str,
            *,
            gpu_label: str = "",
            vram_gb: float = 0.0,
            api_key: str = "",
            remote_port: int = 0,
            force: bool = False,
        ) -> dict[str, Any]:
            nonlocal vm_explicitly_handled, known_session_endpoint
            has_live_vm = bool(force or started_new_session or (not need_provision))
            if (not has_live_vm) or connected:
                return _preserved_status_kwargs(_PRESERVED_GPU_FIELDS_EMPTY)
            s2_mod_p = _br_attr("colab_s2pro_backend")
            get_ep_p = getattr(s2_mod_p, "get_local_colab_cli_session_endpoint", None)
            if (not known_session_endpoint) and callable(get_ep_p):
                try:
                    ep_loc = str(get_ep_p(session_name) or "").strip()
                    if ep_loc:
                        known_session_endpoint = ep_loc
                except Exception:
                    pass
            eff_gpu = str(gpu_label or allocated_gpu or cur_gpu or "").strip()
            eff_vram = float(vram_gb or allocated_vram_gb or 0.0)
            pres_fields = _set_drama3_preserved_session(
                self,
                session_id=session_name,
                endpoint=known_session_endpoint,
                gpu_type=eff_gpu,
                vram_gb=eff_vram,
                reason=reason,
                api_key=api_key,
                remote_port=remote_port,
            )
            vm_explicitly_handled = True
            self._colab_drama3_offline_warned = True
            try:
                self.log(
                    f"🛡️ [Colab Drama 3] 할당된 GPU({pres_fields['preserved_gpu_type'] or session_name})를 "
                    f"반납하지 않고 보존했습니다 ({pres_fields['preserved_reason'] or reason}). "
                    "[⚡ 자동 연결] 재시도 시 동일 세션에 즉시 재연결합니다."
                )
            except Exception:
                pass
            return _preserved_status_kwargs(pres_fields)

        def _preserved_note(pres_kw: dict[str, Any]) -> str:
            if pres_kw.get("session_preserved"):
                return " (할당된 GPU 보존됨 — [⚡ 자동 연결]으로 재시도하거나 [🛑 GPU 반납]으로 종료)"
            return ""

        def _build_preserved_fail_status(
            *,
            reason: str,
            message: str,
            gpu_label: str = "",
            vram_gb: float = 0.0,
            api_key: str = "",
            remote_port: int = 0,
            auth_error: bool = False,
            error_kind: str = "",
            force_preserve: bool = False,
        ) -> dict[str, Any]:
            pres_kw = _preserve_owned_vm(
                reason,
                gpu_label=gpu_label,
                vram_gb=vram_gb,
                api_key=api_key,
                remote_port=remote_port,
                force=force_preserve,
            )
            st_p = self._build_drama3_status_dict(
                configured=bool(cur_url),
                online=False,
                state="offline" if (cur_url or pres_kw["session_preserved"]) else "unconfigured",
                url=cur_url,
                gpu=str(gpu_label or pres_kw["preserved_gpu_type"] or cur_gpu),
                vram_gb=float(vram_gb or pres_kw["preserved_vram_gb"] or 0.0),
                message=message,
                auth_error=auth_error,
                error_kind=error_kind,
                ok=False,
                **pres_kw,
            )
            self._set_drama3_status_cache(st_p)
            return st_p

        def _vm_ret_note(cleaned: bool) -> str:
            if cleaned:
                return " (할당된 GPU 즉시 반납됨)"
            if started_new_session:
                return " (GPU 반납 확인 필요)"
            return ""

        def _cancel_msg(cleaned: bool) -> str:
            if cleaned:
                return "⏹ Drama 3 자동 연결을 취소하고 할당된 GPU를 즉시 반납했습니다."
            if started_new_session:
                return "⏹ Drama 3 자동 연결을 취소했습니다 (GPU 반납 상태를 확인해 주세요)."
            return "⏹ Drama 3 자동 연결을 취소했습니다."

        try:
            target_gpu = self.set_colab_drama3_preferred_gpu(
                gpu_type if (gpu_type is not None and str(gpu_type).strip()) else self.get_colab_drama3_preferred_gpu()
            )
            gpu_label_fn = getattr(_br_attr("colab_drama3_backend"), "format_drama3_gpu_label", None)
            target_label = str(gpu_label_fn(target_gpu)) if callable(gpu_label_fn) else target_gpu

            # 1) Fast reuse check on saved endpoint (~1-4s)
            if cur_url and not _cancelled():
                _report("🔍 기존 Drama 3 서버 연결 상태를 확인하는 중...", 5.0, "probe_existing")
                try:
                    ok_d3_ssh, eff_d3_url, _d3_ssh_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                        url=cur_url,
                        session_name=session_name,
                        timeout_sec=14.0,
                        cancel_event=cancel_event,
                    )
                    probe_cur_url = eff_d3_url if (ok_d3_ssh and eff_d3_url) else cur_url
                    info = self._probe_drama3_endpoint_health(
                        url=probe_cur_url,
                        api_key=cur_key,
                        timeout=4.0,
                        use_live_backend=True,
                    )
                    cur_url = probe_cur_url
                    det_gpu = self._clean_drama3_meta_str(info.get("gpu") or cur_gpu, 64)
                    if det_gpu and isinstance(cfg, dict) and det_gpu != cur_gpu:
                        self._persist_drama3_config(gpu_name=det_gpu, session_active=True, invalidate_backend=False)
                    else:
                        self._mark_colab_drama3_session_active(True)
                    self._colab_drama3_offline_warned = False
                    _clear_drama3_preserved_session(self)
                    st_live = self._drama3_status_from_health_info(info, url=cur_url)
                    if det_gpu and not self._drama3_gpu_matches_target(det_gpu, target_gpu):
                        st_live["message"] = (
                            f"✅ 이미 {det_gpu}로 Drama 3 서버가 연결되어 있습니다 "
                            f"({target_label}로 변경하려면 [🛑 GPU 반납] 후 다시 연결해 주세요)."
                        )
                    self._set_drama3_status_cache(st_live)
                    connected = True
                    _report(str(st_live.get("message") or f"✅ 기존 Drama 3 서버에 바로 연결되었습니다! ({st_live.get('gpu') or target_label})"), 100.0, "ready")
                    return st_live
                except Exception:
                    pass

            if _cancelled():
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="Drama 3 자동 연결이 취소되었습니다.",
                    ok=False,
                )

            # 2) Verify `google-colab-cli` binary & OAuth login
            resolve_cli_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
            colab_bin = resolve_cli_fn() if callable(resolve_cli_fn) else None
            if not colab_bin:
                msg = (
                    "Google Colab CLI(`google-colab-cli`)가 설치되어 있지 않습니다. "
                    "`pip install google-colab-cli` 설치 후 다시 시도하거나 [🚀 노트북] 버튼을 사용해 주세요."
                )
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message=msg,
                    ok=False,
                )

            has_oauth_fn = getattr(_br_attr("colab_drama3_backend"), "has_drama3_colab_cli_oauth_token", None)
            ensure_oauth_fn = getattr(_br_attr("colab_drama3_backend"), "ensure_drama3_colab_cli_oauth_login", None)
            if callable(has_oauth_fn) and callable(ensure_oauth_fn) and not bool(has_oauth_fn()):
                _report("🔐 Google Colab 계정에 로그인하는 중... 열린 브라우저에서 '허용'을 눌러 주세요.", 6.0, "oauth")
                ok_auth, auth_msg = ensure_oauth_fn(
                    force_reauth=False,
                    stop_event=cancel_event,
                    timeout_sec=180.0,
                    open_browser=True,
                )
                if _cancelled():
                    return self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if cur_url else "unconfigured",
                        url=cur_url,
                        gpu=cur_gpu,
                        message="Drama 3 자동 연결이 취소되었습니다.",
                        ok=False,
                    )
                if not ok_auth:
                    return self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if cur_url else "unconfigured",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=str(auth_msg or "Google Colab OAuth 로그인에 실패했습니다."),
                        auth_error=True,
                        ok=False,
                    )

            list_sess_fn = getattr(_br_attr("colab_drama3_backend"), "list_drama3_colab_cli_sessions", None)
            probe_gpu_fn = getattr(_br_attr("colab_drama3_backend"), "probe_colab_cli_drama3_gpu", None)
            prov_fn = getattr(_br_attr("colab_drama3_backend"), "provision_colab_cli_drama3_gpu", None)
            boot_fn = getattr(_br_attr("colab_drama3_backend"), "bootstrap_drama3_on_colab_cli", None)
            poll_fn = getattr(_br_attr("colab_drama3_backend"), "poll_colab_cli_drama3_state", None)
            stop_fn = getattr(_br_attr("colab_drama3_backend"), "stop_colab_cli_drama3_session", None)
            fmt_phase_fn = getattr(_br_attr("colab_drama3_backend"), "format_drama3_boot_phase_korean", None)
            _d3_mod_helpers = _br_attr("colab_drama3_backend")
            _s2_mod_helpers = _br_attr("colab_s2pro_backend")
            _refresh_tok_fn = getattr(_d3_mod_helpers, "refresh_drama3_colab_cli_session_token", None)
            if not callable(_refresh_tok_fn):
                _refresh_tok_fn = getattr(_s2_mod_helpers, "refresh_colab_cli_session_token", None)
            _restart_kernel_fn = getattr(_d3_mod_helpers, "restart_drama3_colab_cli_kernel", None)
            if not callable(_restart_kernel_fn):
                _restart_kernel_fn = getattr(_s2_mod_helpers, "restart_colab_cli_kernel", None)
            _classify_sess_fn = getattr(_d3_mod_helpers, "classify_drama3_colab_cli_session_presence", None)
            if not callable(_classify_sess_fn):
                _classify_sess_fn = getattr(_s2_mod_helpers, "classify_colab_cli_session_presence", None)
            _reattach_orphan_fn = getattr(_d3_mod_helpers, "reattach_drama3_colab_cli_orphan_session", None)
            if not callable(_reattach_orphan_fn):
                _reattach_orphan_fn = getattr(_s2_mod_helpers, "reattach_colab_cli_orphan_session", None)
            _unassign_ep_fn = getattr(_d3_mod_helpers, "unassign_drama3_colab_cli_endpoint", None)
            if not callable(_unassign_ep_fn):
                _unassign_ep_fn = getattr(_s2_mod_helpers, "unassign_colab_cli_endpoint", None)
            _get_local_ep_fn = getattr(_s2_mod_helpers, "get_local_colab_cli_session_endpoint", None)

            def _capture_local_endpoint() -> None:
                nonlocal known_session_endpoint
                if callable(_get_local_ep_fn):
                    try:
                        ep_loc = str(_get_local_ep_fn(session_name) or "").strip()
                        if ep_loc:
                            known_session_endpoint = ep_loc
                    except Exception:
                        pass

            def _check_session_status(*, expected_gpu: str = "") -> tuple[str, dict[str, Any] | None]:
                """Tri-state + orphan-aware server check (`N2`/`N3`): `'alive' | 'orphan' | 'gone' | 'unknown'`."""
                nonlocal known_session_endpoint
                if not callable(list_sess_fn):
                    return "unknown", None
                try:
                    ok_chk, sess_chk, _ = list_sess_fn(colab_bin=colab_bin, timeout_sec=18.0)
                except Exception:
                    return "unknown", None
                if not ok_chk or not isinstance(sess_chk, list):
                    return "unknown", None
                if callable(_classify_sess_fn):
                    st_kind, matched = _classify_sess_fn(
                        sess_chk,
                        session_name,
                        expected_endpoint=known_session_endpoint,
                        expected_gpu=(expected_gpu or target_gpu),
                        ignore_orphan_endpoints=pre_existing_orphan_endpoints,
                    )
                else:
                    matched = next(
                        (
                            s
                            for s in sess_chk
                            if isinstance(s, dict)
                            and str(s.get("name") or "").strip() == session_name
                            and str(s.get("status") or "").strip().lower() not in ("stopped", "dead", "terminated", "deleted")
                        ),
                        None,
                    )
                    st_kind = "alive" if matched is not None else "gone"
                if st_kind == "alive" and isinstance(matched, dict):
                    ep_m = str(matched.get("endpoint") or "").strip()
                    if ep_m:
                        known_session_endpoint = ep_m
                    return "alive", matched
                if st_kind == "orphan" and isinstance(matched, dict):
                    ep_o = str(matched.get("endpoint") or "").strip()
                    if ep_o:
                        known_session_endpoint = ep_o
                        if callable(_reattach_orphan_fn):
                            try:
                                ok_ra, _msg_ra = _reattach_orphan_fn(ep_o, session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                                if ok_ra:
                                    try:
                                        self.log(f"♻️ [Colab Drama 3] 로컬 기록이 누락된 서버 세션({ep_o})을 '{session_name}'으로 자동 복구했습니다.")
                                    except Exception:
                                        pass
                                    return "alive", matched
                            except Exception:
                                pass
                    return "orphan", matched
                return "gone", None
            if not (callable(prov_fn) and callable(boot_fn) and callable(poll_fn)):
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="unavailable",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="Drama 3 Colab CLI 백엔드 함수를 찾지 못했습니다.",
                    ok=False,
                )

            # 3) Check if an existing `ba-drama3` CLI session can be safely reused (never reuse <70GB / wrong GPU!)
            need_provision = True
            need_bootstrap = True
            allocated_gpu = target_gpu
            reauth_attempted = False

            if callable(list_sess_fn):
                _report(f"🔎 기존 Drama 3 Colab 세션('{session_name}')을 확인하는 중...", 8.0, "list_sessions")
                ok_ls, sessions, ls_err = list_sess_fn(colab_bin=colab_bin, timeout_sec=20.0)
                if not ok_ls and ls_err and callable(ensure_oauth_fn) and not reauth_attempted:
                    low_ls = ls_err.lower()
                    is_proxy_only = ("runtime-proxy" in low_ls or "/colab/ssh" in low_ls or "oauth 정상" in low_ls)
                    if (not is_proxy_only) and any(
                        tok in low_ls for tok in ("oauth", "로그인", "인증", "만료", "401", "403", "unauthorized")
                    ):
                        reauth_attempted = True
                        _report("🔐 Colab 로그인 만료 감지 — 브라우저에서 Google 재인증을 진행합니다...", 8.0, "oauth")
                        ok_re, re_msg = ensure_oauth_fn(
                            force_reauth=True,
                            stop_event=cancel_event,
                            timeout_sec=180.0,
                            open_browser=True,
                        )
                        if not ok_re:
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message=str(re_msg or ls_err),
                                auth_error=True,
                                ok=False,
                            )
                        ok_ls, sessions, _ls_err2 = list_sess_fn(colab_bin=colab_bin, timeout_sec=20.0)

                if ok_ls and isinstance(sessions, list):
                    # Snapshot any pre-existing `[?]` browser Colab assignments so we NEVER touch unrelated user VMs (`N2`).
                    # Exclude our own preserved `known_session_endpoint` so it can be seamlessly reattached!
                    for _s_pre in sessions:
                        if not isinstance(_s_pre, dict):
                            continue
                        if str(_s_pre.get("name") or "").strip() in ("?", ""):
                            _ep_pre = str(_s_pre.get("endpoint") or "").strip()
                            if _ep_pre and _ep_pre != known_session_endpoint:
                                pre_existing_orphan_endpoints.add(_ep_pre)
                    existing = next(
                        (s for s in sessions if isinstance(s, dict) and str(s.get("name") or "").strip() == session_name),
                        None,
                    )
                    if existing is None and known_session_endpoint:
                        matched_own_orphan = next(
                            (
                                s
                                for s in sessions
                                if isinstance(s, dict)
                                and str(s.get("endpoint") or "").strip() == known_session_endpoint
                                and str(s.get("status") or "").strip().lower() not in ("stopped", "dead", "terminated", "deleted")
                            ),
                            None,
                        )
                        if matched_own_orphan is not None and callable(_reattach_orphan_fn):
                            try:
                                ok_ra_pre, _msg_ra_pre = _reattach_orphan_fn(
                                    known_session_endpoint,
                                    session_name=session_name,
                                    colab_bin=colab_bin,
                                    timeout_sec=18.0,
                                )
                                if ok_ra_pre:
                                    existing = matched_own_orphan
                                    try:
                                        self.log(
                                            f"♻️ [Colab Drama 3] 보존된 서버 세션({known_session_endpoint})을 '{session_name}'으로 자동 재연결했습니다."
                                        )
                                    except Exception:
                                        pass
                            except Exception:
                                pass
                    if existing is not None:
                        _ep_ex = str(existing.get("endpoint") or "").strip()
                        if _ep_ex:
                            known_session_endpoint = _ep_ex
                    if existing is not None and callable(probe_gpu_fn):
                        _report(f"🔎 기존 '{session_name}' 세션의 GPU·VRAM 사양을 검증하는 중...", 12.0, "probe_gpu")
                        gprobe: dict[str, Any] = {}
                        _pg_kw = self._filter_supported_kwargs(
                            probe_gpu_fn,
                            {"session_name": session_name, "colab_bin": colab_bin, "timeout_sec": 35.0, "cancel_event": cancel_event},
                        )
                        for _gp_try in range(2):
                            gprobe = probe_gpu_fn(**_pg_kw)
                            if gprobe.get("ok") or gprobe.get("session_gone") or gprobe.get("auth_error") or _cancelled():
                                break
                            if _gp_try == 0:
                                _wait_cancelable(2.0)

                        # N9 + A2-3 fix: Before falling into H2 "hold" on a wedged existing kernel, check if
                        # Drama 3 server is alive (verifying GPU matches `target_gpu` when known!), else try 1 gentle
                        # token refresh + `colab restart-kernel` (NEVER stops/drops the GPU VM!) and re-probe once.
                        if (
                            (not _cancelled())
                            and (not gprobe.get("ok"))
                            and (not gprobe.get("session_gone"))
                            and (not gprobe.get("auth_error"))
                        ):
                            st_pre_fb = poll_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=20.0)
                            if st_pre_fb.get("ok") and bool(st_pre_fb.get("pid_alive")):
                                ep_fb = st_pre_fb.get("endpoint") if isinstance(st_pre_fb.get("endpoint"), dict) else {}
                                st_fb = st_pre_fb.get("status") if isinstance(st_pre_fb.get("status"), dict) else {}
                                inferred_gpu = str(
                                    ep_fb.get("gpu")
                                    or st_fb.get("gpu")
                                    or existing.get("hardware")
                                    or ""
                                ).strip()
                                if (not inferred_gpu) or self._drama3_gpu_matches_target(inferred_gpu, target_gpu):
                                    allocated_gpu = inferred_gpu or target_gpu
                                    need_provision = False
                                    need_bootstrap = False
                                    _report(f"♻️ 기존 '{session_name}' 세션에서 서버 실행 중을 확인해 GPU를 유지합니다...", 28.0, "booting")
                            if need_provision:
                                if callable(_refresh_tok_fn):
                                    try:
                                        _refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                                    except Exception:
                                        pass
                                if callable(_restart_kernel_fn) and not _cancelled():
                                    _rk_kw = self._filter_supported_kwargs(
                                        _restart_kernel_fn,
                                        {"session_name": session_name, "colab_bin": colab_bin, "timeout_sec": 30.0, "cancel_event": cancel_event},
                                    )
                                    try:
                                        ok_rk, _rk_msg = _restart_kernel_fn(**_rk_kw)
                                    except Exception:
                                        ok_rk = False
                                    if ok_rk and not _cancelled():
                                        _report(f"🔄 기존 '{session_name}' 커널 응답 지연 복구 중 (GPU 유지)...", 13.0, "probe_gpu")
                                        _wait_cancelable(2.0)
                                        if not _cancelled():
                                            gprobe = probe_gpu_fn(**_pg_kw)

                        if need_provision and gprobe.get("ok") and gprobe.get("meets_vram") and self._drama3_gpu_matches_target(
                            str(gprobe.get("gpu") or ""), target_gpu
                        ):
                            allocated_gpu = str(gprobe.get("gpu") or target_gpu).strip()
                            allocated_vram_gb = float(gprobe.get("vram_gb") or allocated_vram_gb or 0.0)
                            need_provision = False
                            st_pre = poll_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=20.0)
                            if st_pre.get("ok"):
                                ep_pre = st_pre.get("endpoint")
                                if (
                                    isinstance(ep_pre, dict)
                                    and str(ep_pre.get("status") or "").strip().lower() == "ready"
                                    and str(ep_pre.get("url") or "").strip()
                                ):
                                    ep_url = str(ep_pre.get("url") or "").strip()
                                    ep_key = str(ep_pre.get("api_key") or ep_pre.get("key") or cur_key).strip()
                                    port_fn_pre = getattr(_br_attr("colab_s2pro_backend"), "extract_colab_ssh_remote_port", None)
                                    pre_rport = int(port_fn_pre(ep_pre, url=ep_url, default_port=18090)) if callable(port_fn_pre) else 18090
                                    ok_pre_ssh, eff_pre_url, _pre_ssh_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                                        url=ep_url,
                                        endpoint=ep_pre,
                                        session_name=session_name,
                                        colab_bin=colab_bin,
                                        timeout_sec=18.0,
                                        cancel_event=cancel_event,
                                    )
                                    info_pre: dict[str, Any] | None = None
                                    if ok_pre_ssh and eff_pre_url:
                                        ep_url = eff_pre_url
                                        try:
                                            info_pre = self._probe_drama3_endpoint_health(
                                                url=ep_url,
                                                api_key=ep_key,
                                                timeout=6.0,
                                                use_live_backend=False,
                                            )
                                        except Exception:
                                            info_pre = None
                                    if info_pre is not None:
                                        det_g = self._clean_drama3_meta_str(info_pre.get("gpu") or allocated_gpu, 64)
                                        self._persist_drama3_config(
                                            url=ep_url,
                                            api_key=ep_key,
                                            gpu_name=det_g or None,
                                            remote_port=(pre_rport if ep_url.lower().startswith("http://127.0.0.1") else None),
                                            session_active=True,
                                            invalidate_backend=True,
                                        )
                                        self._colab_drama3_offline_warned = False
                                        self._colab_drama3_last_cli_touch_mono = time.monotonic()
                                        _clear_drama3_preserved_session(self)
                                        st_ok = self._drama3_status_from_health_info(info_pre, url=ep_url)
                                        self._set_drama3_status_cache(st_ok)
                                        connected = True
                                        _report(f"✅ 기존 {det_g or target_label} Drama 3 서버에 바로 연결되었습니다!", 100.0, "ready")
                                        return st_ok
                                if bool(st_pre.get("pid_alive")):
                                    need_bootstrap = False
                        elif need_provision and (gprobe.get("ok") or gprobe.get("session_gone")):
                            # Confirmed spec mismatch / under-spec (40GB/L4/T4) or dead session -> stop cleanly
                            if callable(stop_fn):
                                _report(
                                    f"🧹 기존 '{session_name}' 세션(사양 불일치/종료됨)을 정리하고 {target_label}를 새로 요청합니다...",
                                    10.0,
                                    "cleanup_stale",
                                )
                                ok_st, st_msg = stop_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                                if not ok_st:
                                    _wait_cancelable(1.5)
                                    ok_st, st_msg = stop_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                                if not ok_st:
                                    return _build_preserved_fail_status(
                                        reason="기존 세션 종료 응답 지연",
                                        message=(
                                            f"⚠️ 기존 '{session_name}' 세션 종료에 실패해 중복 GPU 생성을 방지했습니다. "
                                            f"잠시 후 다시 시도해 주세요. ({st_msg[:120]})"
                                        ),
                                        gpu_label=str(gprobe.get("gpu") or existing.get("hardware") or cur_gpu),
                                        vram_gb=float(gprobe.get("vram_gb") or 0.0),
                                        force_preserve=True,
                                    )
                                _clear_drama3_preserved_session(self)
                        elif need_provision:
                            # H2 fix: Transient probe failure on an existing live session -> NEVER forcibly kill it!
                            gp_err = str(gprobe.get("error") or "커널 응답 지연").strip()[:120]
                            return _build_preserved_fail_status(
                                reason=f"기존 세션 사양 확인 지연 ({gp_err})",
                                message=(
                                    f"⚠️ 기존 '{session_name}' 세션 사양 확인이 일시 지연되어 GPU를 강제 반납하지 않고 보류했습니다 "
                                    f"({gp_err}). 잠시 후 다시 시도하거나 [🛑 GPU 반납] 후 새로 연결해 주세요."
                                ),
                                gpu_label=str(existing.get("hardware") or cur_gpu or target_gpu),
                                force_preserve=True,
                            )
                elif not ok_ls:
                    has_local_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
                    if callable(has_local_fn) and bool(has_local_fn(session_name)):
                        return _build_preserved_fail_status(
                            reason=f"기존 세션 목록 조회 실패 ({str(ls_err or '')[:80]})",
                            message=(
                                f"⚠️ 기존 로컬 '{session_name}' 세션 상태를 조회하지 못해 중복 GPU 할당을 방지했습니다. "
                                f"네트워크 확인 후 다시 시도하거나 [🛑 GPU 반납]을 눌러 주세요. ({ls_err[:120]})"
                            ),
                            gpu_label=str(cur_gpu or target_gpu),
                            force_preserve=True,
                        )

            server_script = ROOT_DIR / "tools" / "run_colab_drama3_server.py"
            if need_provision and need_bootstrap and not server_script.is_file():
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="Drama 3 서버 스크립트(tools/run_colab_drama3_server.py)를 찾을 수 없습니다.",
                    ok=False,
                )

            # 4) Provision target GPU with strict anti-40GB guard & cancelable retry loop
            if need_provision:
                attempt = 0
                low_vram_rejects = 0
                backoff_seq = (15, 18, 20)
                low_vram_backoff_seq = (12, 15, 18)
                backoff_idx = 0
                max_lv = max(1, int(max_low_vram_rejects))

                while not _cancelled():
                    attempt += 1
                    extra_guard = " (40GB 배정 시 자동 차단)" if target_gpu == "A100" else ""
                    _report(
                        f"🎮 Colab {target_label} GPU 할당 요청 중... (시도 #{attempt}){extra_guard}",
                        14.0,
                        "provisioning",
                    )
                    prov_kw = self._filter_supported_kwargs(
                        prov_fn,
                        {
                            "session_name": session_name,
                            "colab_bin": colab_bin,
                            "timeout_sec": 120.0,
                            "verify_vram": True,
                            "cancel_event": cancel_event,
                        },
                    )
                    prov_res = prov_fn(target_gpu, **prov_kw)
                    if prov_res.get("cancelled") or _cancelled():
                        cleaned_c = bool(prov_res.get("stopped_session", False))
                        if prov_res.get("ok"):
                            started_new_session = True
                            _capture_local_endpoint()
                            cleaned_c = _cleanup_owned_vm() or cleaned_c
                        return self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if cur_url else "unconfigured",
                            url=cur_url,
                            gpu=cur_gpu,
                            message=_cancel_msg(cleaned_c),
                            ok=False,
                        )

                    if prov_res.get("ok"):
                        started_new_session = True
                        _capture_local_endpoint()
                        allocated_gpu = str(prov_res.get("gpu") or target_gpu).strip()
                        allocated_vram_gb = float(prov_res.get("vram_gb") or 0.0)
                        vram_note = f" ({allocated_vram_gb:.1f}GB VRAM)" if allocated_vram_gb >= 1.0 else ""
                        _report(f"✅ {allocated_gpu}{vram_note} GPU 할당 및 검증 완료!", 22.0, "gpu_ok")
                        break

                    # M1 + N2 + N4 fix: If `colab new` timed out locally, check `colab sessions` (including
                    # newly created `[?]` orphan assignments!) AND verify VRAM via `probe_gpu_fn` BEFORE adopting!
                    low_pm = str(prov_res.get("message") or "").lower()
                    if (
                        callable(list_sess_fn)
                        and any(tok in low_pm for tok in ("시간이 초과", "timeout", "timed out"))
                    ):
                        st_to, found_to = _check_session_status(expected_gpu=target_gpu)
                        if st_to == "unknown" and not _cancelled():
                            _wait_cancelable(1.5)
                            if not _cancelled():
                                st_to, found_to = _check_session_status(expected_gpu=target_gpu)
                        if st_to == "orphan" and isinstance(found_to, dict):
                            # Server assigned a new VM before `store.add()` finished and reattach failed ->
                            # unassign the orphan immediately so we NEVER double-provision!
                            ep_o_to = str(found_to.get("endpoint") or "").strip()
                            ok_un_to = False
                            if ep_o_to and callable(_unassign_ep_fn):
                                try:
                                    ok_un_to, _ = _unassign_ep_fn(ep_o_to, colab_bin=colab_bin, timeout_sec=18.0)
                                except Exception:
                                    ok_un_to = False
                            if not ok_un_to:
                                return self._build_drama3_status_dict(
                                    configured=bool(cur_url),
                                    online=False,
                                    state="offline" if cur_url else "unconfigured",
                                    url=cur_url,
                                    gpu=cur_gpu,
                                    message=(
                                        f"⚠️ 할당 타임아웃 후 로컬 기록 없는 서버 GPU({ep_o_to or target_gpu})가 감지되었으나 "
                                        "자동 정리/재연결에 실패해 중복 과금 방지를 위해 중단했습니다. Colab에서 세션을 확인해 주세요."
                                    ),
                                    ok=False,
                                )
                        elif st_to == "alive" and isinstance(found_to, dict):
                            to_vram_ok = True
                            to_det_gpu = str(found_to.get("hardware") or target_gpu).strip()
                            to_det_vram = 0.0
                            to_rejected_low = False
                            if callable(probe_gpu_fn):
                                _report(
                                    f"🔎 타임아웃 후 발견된 {to_det_gpu} 세션의 실제 VRAM을 검증하는 중...",
                                    20.0,
                                    "probe_gpu",
                                )
                                to_probe: dict[str, Any] = {}
                                _tp_kw = self._filter_supported_kwargs(
                                    probe_gpu_fn,
                                    {
                                        "session_name": session_name,
                                        "colab_bin": colab_bin,
                                        "timeout_sec": 35.0,
                                        "cancel_event": cancel_event,
                                    },
                                )
                                for _tp_i in range(3):
                                    if _cancelled():
                                        break
                                    if _tp_i >= 1 and callable(_refresh_tok_fn):
                                        try:
                                            _refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                                        except Exception:
                                            pass
                                    to_probe = probe_gpu_fn(**_tp_kw)
                                    if to_probe.get("ok") or to_probe.get("session_gone") or to_probe.get("auth_error") or to_probe.get("cancelled"):
                                        break
                                    if _tp_i < 2:
                                        _wait_cancelable(2.0)
                                if _cancelled():
                                    started_new_session = True
                                    cleaned_ct = _cleanup_owned_vm()
                                    return self._build_drama3_status_dict(
                                        configured=bool(cur_url),
                                        online=False,
                                        state="offline" if cur_url else "unconfigured",
                                        url=cur_url,
                                        gpu=cur_gpu,
                                        message=_cancel_msg(cleaned_ct),
                                        ok=False,
                                    )
                                if to_probe.get("ok") and to_probe.get("meets_vram"):
                                    to_det_gpu = str(to_probe.get("gpu") or to_det_gpu).strip()
                                    to_det_vram = float(to_probe.get("vram_gb") or 0.0)
                                elif to_probe.get("ok") and not to_probe.get("meets_vram"):
                                    to_vram_ok = False
                                    to_rejected_low = True
                                    to_det_gpu = str(to_probe.get("gpu") or to_det_gpu).strip()
                                    to_det_vram = float(to_probe.get("vram_gb") or 0.0)
                                elif "cuda gpu not available" in str(to_probe.get("error") or "").lower():
                                    to_vram_ok = False
                            if to_vram_ok:
                                started_new_session = True
                                allocated_gpu = to_det_gpu
                                allocated_vram_gb = float(to_det_vram or 0.0)
                                v_note_to = f" ({to_det_vram:.1f}GB VRAM)" if to_det_vram >= 1.0 else ""
                                _report(
                                    f"✅ 타임아웃 이후 서버 확인으로 할당된 {allocated_gpu}{v_note_to} 세션을 검증·복구했습니다! (중복 생성 방지)",
                                    22.0,
                                    "gpu_ok",
                                )
                                break
                            # Rejected under-spec (e.g. A100 40GB) or unverified A100 -> stop immediately before retrying!
                            ok_st_to = False
                            if callable(stop_fn):
                                ok_st_to, _ = stop_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                                if not ok_st_to:
                                    _wait_cancelable(1.5)
                                    ok_st_to, _ = stop_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=18.0)
                            if (not ok_st_to) and known_session_endpoint and callable(_unassign_ep_fn):
                                try:
                                    ok_st_to, _ = _unassign_ep_fn(known_session_endpoint, colab_bin=colab_bin, timeout_sec=18.0)
                                except Exception:
                                    ok_st_to = False
                            if not ok_st_to:
                                return self._build_drama3_status_dict(
                                    configured=bool(cur_url),
                                    online=False,
                                    state="offline" if cur_url else "unconfigured",
                                    url=cur_url,
                                    gpu=cur_gpu,
                                    message=(
                                        f"⚠️ 타임아웃 후 감지된 저용량/미검증 GPU({to_det_gpu}, {to_det_vram:.1f}GB) 반납에 실패해 "
                                        "중복 과금 방지를 위해 중단했습니다. [🛑 GPU 반납] 후 다시 시도해 주세요."
                                    ),
                                    ok=False,
                                )
                            if to_rejected_low:
                                prov_res = {
                                    "ok": False,
                                    "retryable": True,
                                    "rejected_low_vram": True,
                                    "auth_error": False,
                                    "gpu": to_det_gpu,
                                    "vram_gb": to_det_vram,
                                    "message": f"⚠️ 타임아웃 후 확인된 {to_det_gpu}({to_det_vram:.1f}GB)가 80GB 미만이어서 즉시 반납했습니다.",
                                }

                    # Handle OAuth expiry once cleanly
                    if prov_res.get("auth_error") and not reauth_attempted and callable(ensure_oauth_fn):
                        reauth_attempted = True
                        _report("🔐 Google Colab 재인증이 필요합니다! 열린 브라우저에서 허용을 눌러 주세요...", 10.0, "oauth")
                        ok_re2, re_msg2 = ensure_oauth_fn(
                            force_reauth=True,
                            stop_event=cancel_event,
                            timeout_sec=180.0,
                            open_browser=True,
                        )
                        if _cancelled():
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message="Drama 3 자동 연결이 취소되었습니다.",
                                ok=False,
                            )
                        if not ok_re2:
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message=str(re_msg2 or prov_res.get("message") or "Colab 재인증에 실패했습니다."),
                                auth_error=True,
                                ok=False,
                            )
                        continue

                    # Strict A100 40GB / low-VRAM rejection handling
                    if prov_res.get("rejected_low_vram"):
                        low_vram_rejects += 1
                        rej_gpu = str(prov_res.get("gpu") or target_gpu).strip()
                        rej_vram = float(prov_res.get("vram_gb") or 0.0)
                        try:
                            self.log(
                                f"⚠️ [Colab Drama 3] VRAM 부족 GPU({rej_gpu}, {rej_vram:.1f}GB) 감지 → 즉시 반납 "
                                f"({low_vram_rejects}/{max_lv})"
                            )
                        except Exception:
                            pass
                        if low_vram_rejects >= max_lv:
                            alt_hint = (
                                "GPU를 G4(96GB) 또는 H100(80GB)으로 변경하거나 잠시 후 다시 시도해 주세요."
                                if target_gpu == "A100"
                                else "다른 GPU(G4 96GB / A100 80GB / H100)를 선택해 다시 시도해 주세요."
                            )
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message=(
                                    f"⚠️ {target_label} 요청 시 40GB/저용량 GPU({rej_gpu}, {rej_vram:.1f}GB)만 "
                                    f"{low_vram_rejects}회 연속 배정되어 모두 즉시 반납했습니다. {alt_hint}"
                                ),
                                ok=False,
                            )
                        wait_s = low_vram_backoff_seq[min(low_vram_rejects - 1, len(low_vram_backoff_seq) - 1)]
                        rej_tag = (
                            "A100 40GB"
                            if (target_gpu == "A100" or "a100" in rej_gpu.lower())
                            else (rej_gpu or "저용량 GPU")
                        )
                        for rem_s in range(wait_s, 0, -1):
                            if _cancelled():
                                break
                            _report(
                                f"⚠️ {rej_tag}({rej_vram:.1f}GB) 차단·즉시 반납 ({low_vram_rejects}/{max_lv}) · "
                                f"{rem_s}초 후 {target_label} 재요청...",
                                12.0,
                                "retry_40gb",
                            )
                            if _wait_cancelable(1.0):
                                break
                        continue

                    if not prov_res.get("retryable"):
                        err_msg = str(prov_res.get("message") or f"{target_label} GPU 할당이 거부되었습니다.")
                        return self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if cur_url else "unconfigured",
                            url=cur_url,
                            gpu=cur_gpu,
                            message=err_msg,
                            auth_error=bool(prov_res.get("auth_error")),
                            ok=False,
                        )

                    wait_s = backoff_seq[min(backoff_idx, len(backoff_seq) - 1)]
                    backoff_idx += 1
                    reason = str(prov_res.get("message") or "").strip()[:100]
                    for rem_s in range(wait_s, 0, -1):
                        if _cancelled():
                            break
                        _report(
                            f"⏳ {target_label} 혼잡 (시도 #{attempt}) · {rem_s}초 후 자동 재시도... ({reason})",
                            12.0,
                            "retry_busy",
                        )
                        if _wait_cancelable(1.0):
                            break

            if _cancelled():
                cleaned_p = _cleanup_owned_vm()
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message=_cancel_msg(cleaned_p),
                    ok=False,
                )

            def _confirm_session_truly_gone() -> bool:
                """H3 + N2 + N3 fix: Tri-state + orphan-aware verification before trusting `session_gone`.

                Returns True ONLY when the server definitively reports neither `session_name`
                nor a matching `[?]` orphan assignment (`state == 'gone'`).
                """
                if not callable(list_sess_fn):
                    return True
                st_chk, item_chk = _check_session_status(expected_gpu=allocated_gpu or target_gpu)
                if st_chk == "gone":
                    return True
                if st_chk == "orphan" and isinstance(item_chk, dict):
                    ep_o = str(item_chk.get("endpoint") or "").strip()
                    try:
                        self.log(
                            f"⚠️ [Colab Drama 3] 로컬 기록에서 세션이 사라졌으나 서버에 고아 GPU({ep_o})가 살아 있어 종료로 오판하지 않았습니다."
                        )
                    except Exception:
                        pass
                return False

            # 5) Upload & launch `tools/run_colab_drama3_server.py` (with resilient retries so
            # a single cold-kernel / WebSocket hiccup like `execution.py:235` NEVER drops a live GPU!)
            server_script = ROOT_DIR / "tools" / "run_colab_drama3_server.py"

            def _is_fatal_boot_auth_err(msg_text: str) -> bool:
                low_m = str(msg_text or "").lower()
                if "runtime-proxy" in low_m or "/colab/ssh" in low_m:
                    return False
                return any(
                    tok in low_m
                    for tok in (
                        "oauth",
                        "인증이 거부",
                        "인증이 만료",
                        "invalid_grant",
                        "access_denied",
                        "no valid default credentials",
                    )
                )

            def _run_resilient_bootstrap(
                *,
                max_attempts: int = 4,
                label_prefix: str = "부팅",
            ) -> tuple[bool, str, bool]:
                """Return `(ok, last_msg, session_gone)` without discarding a healthy GPU on transient glitches."""
                boot_kw = self._filter_supported_kwargs(
                    boot_fn,
                    {
                        "session_name": session_name,
                        "colab_bin": colab_bin,
                        "idle_min": 0,
                        "tunnel_mode": "colab_ssh",
                        "timeout_sec": 90.0,
                    },
                )
                last_msg = ""
                for attempt in range(1, max(1, int(max_attempts)) + 1):
                    if _cancelled():
                        return False, "cancelled", False
                    if attempt == 1:
                        _report(
                            f"📤 {allocated_gpu}에 Drama 3 서버 스크립트를 업로드하고 {label_prefix}하는 중...",
                            25.0,
                            "bootstrap",
                        )
                    else:
                        _report(
                            f"🔄 원격 커널 준비 지연 감지 → 할당된 {allocated_gpu} 유지한 채 {label_prefix} 재시도 ({attempt}/{max_attempts})...",
                            25.0,
                            "bootstrap_retry",
                        )
                        if callable(_refresh_tok_fn):
                            try:
                                _refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                            except Exception:
                                pass
                    ok_b, msg_b = boot_fn(server_script, **boot_kw)
                    last_msg = str(msg_b or "").strip()
                    if _cancelled():
                        return False, "cancelled", False
                    if ok_b:
                        return True, last_msg, False
                    if _is_fatal_boot_auth_err(last_msg):
                        return False, last_msg, False

                    # Check whether the remote process actually started before the CLI WebSocket dropped!
                    try:
                        chk = poll_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=25.0)
                    except Exception:
                        chk = None
                    if _cancelled():
                        return False, "cancelled", False
                    if isinstance(chk, dict):
                        if chk.get("session_gone") and _confirm_session_truly_gone():
                            return False, "Colab Drama 3 GPU 세션이 종료되었습니다.", True
                        chk_st = chk.get("status")
                        chk_phase = (
                            str(chk_st.get("phase") or "").strip().lower()
                            if isinstance(chk_st, dict)
                            else ""
                        )
                        # L2 fix: Require live PID (never mistake stale stopped/remote_shutdown status for running!)
                        if chk.get("ok") and bool(chk.get("pid_alive")) and chk_phase not in (
                            "error",
                            "stopped",
                            "remote_shutdown",
                            "idle_shutdown",
                        ):
                            try:
                                self.log(
                                    f"⚡ [Colab Drama 3] 부팅 CLI 응답 지연({last_msg[:120]}) 발생했으나 원격 서버 실행 확인됨 — GPU 유지하고 대기 계속!"
                                )
                            except Exception:
                                pass
                            return True, "원격 Drama 3 서버 부팅 실행 확인됨", False

                    if attempt < max_attempts:
                        try:
                            self.log(
                                f"🔄 [Colab Drama 3] {label_prefix} 일시 오류 ({attempt}/{max_attempts}) → GPU 유지 후 재시도: {last_msg[:180]}"
                            )
                        except Exception:
                            pass
                        _wait_cancelable(min(6.0, 2.5 + 1.5 * (attempt - 1)))
                return False, last_msg, False

            if need_bootstrap:
                if not server_script.is_file():
                    return _build_preserved_fail_status(
                        reason="서버 스크립트 파일 누락",
                        message="Drama 3 서버 스크립트(tools/run_colab_drama3_server.py)를 찾을 수 없습니다.",
                        gpu_label=allocated_gpu,
                    )
                ok_boot, boot_msg, boot_sess_gone = _run_resilient_bootstrap(max_attempts=4, label_prefix="부팅")
                if _cancelled():
                    cleaned_b = _cleanup_owned_vm()
                    return self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if cur_url else "unconfigured",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=_cancel_msg(cleaned_b),
                        ok=False,
                    )
                if boot_sess_gone:
                    _clear_drama3_preserved_session(self)
                    vm_explicitly_handled = True
                    return self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if cur_url else "unconfigured",
                        url=cur_url,
                        gpu=cur_gpu,
                        message="❌ Colab Drama 3 GPU 세션이 부팅 도중 종료되었습니다. 다시 시도해 주세요.",
                        ok=False,
                    )
                if not ok_boot:
                    pres_kw_bf = _preserve_owned_vm("원격 서버 부팅 CLI 응답 지연", gpu_label=allocated_gpu)
                    st_bf = self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if (cur_url or pres_kw_bf["session_preserved"]) else "unconfigured",
                        url=cur_url,
                        gpu=str(allocated_gpu or cur_gpu),
                        vram_gb=allocated_vram_gb,
                        message=f"Drama 3 서버 자동 부팅 지연 (4회 재시도{_preserved_note(pres_kw_bf)}): {boot_msg}",
                        error_kind="bootstrap",
                        ok=False,
                        **pres_kw_bf,
                    )
                    self._set_drama3_status_cache(st_bf)
                    return st_bf

            # 6) Poll remote boot progress until SSH tunnel / Cloudflare fallback & `/v1/health` are live
            boot_start_mono = time.monotonic()
            base_boot_timeout = max(60.0, float(boot_timeout_sec))
            boot_deadline = boot_start_mono + base_boot_timeout
            max_boot_deadline = boot_start_mono + min(1800.0, base_boot_timeout * 2.0)
            allow_progress_extend = float(boot_timeout_sec) >= 120.0
            last_progress_sig: tuple[str, str] = ("", "")
            progress_phases = frozenset({
                "download_weights",
                "install_sglang_omni",
                "starting_sglang_omni",
                "starting_sglang",
                "starting_server",
                "starting_tunnel",
            })
            consecutive_poll_errs = 0
            dead_pid_streak = 0
            rebootstrap_attempts = 0
            ready_probe_failures = 0
            last_ready_probe_url = ""
            ssh_token_refreshed = False
            ssh_proxy_permanently_rejected = False
            last_ssh_reject_msg = ""
            cf_fallback_attempts = 0
            max_cf_fallback_attempts = 3
            cf_fallback_url = ""
            fast_phases = frozenset({"starting_sglang_omni", "starting_sglang", "starting_server", "starting_tunnel", "ready"})

            while not _cancelled() and time.monotonic() < boot_deadline:
                st_res = poll_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=25.0)
                if _cancelled():
                    cleaned_c2 = _cleanup_owned_vm()
                    return self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if cur_url else "unconfigured",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=_cancel_msg(cleaned_c2),
                        error_kind="cancelled",
                        ok=False,
                    )

                if st_res.get("session_gone"):
                    if _confirm_session_truly_gone():
                        _clear_drama3_preserved_session(self)
                        vm_explicitly_handled = True
                        return self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if cur_url else "unconfigured",
                            url=cur_url,
                            gpu=cur_gpu,
                            message="❌ Colab Drama 3 GPU 세션이 부팅 도중 종료되었습니다. 다시 시도해 주세요.",
                            error_kind="session_gone",
                            ok=False,
                        )
                    # Session still alive server-side -> treat as transient poll error!
                    st_res = dict(st_res)
                    st_res["ok"] = False

                if not st_res.get("ok"):
                    consecutive_poll_errs += 1
                    if consecutive_poll_errs in (3, 6) and callable(_refresh_tok_fn):
                        try:
                            _refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                        except Exception:
                            pass
                    if consecutive_poll_errs >= 10:
                        pres_kw_pe = _preserve_owned_vm("원격 상태 조회 일시 지연", gpu_label=allocated_gpu)
                        st_pe = self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if (cur_url or pres_kw_pe["session_preserved"]) else "unconfigured",
                            url=cur_url,
                            gpu=str(allocated_gpu or cur_gpu),
                            vram_gb=allocated_vram_gb,
                            message=f"❌ Drama 3 상태 조회 지연 반복 (10회 연속{_preserved_note(pres_kw_pe)}): {st_res.get('error') or '상태 조회 오류'}",
                            error_kind="poll_error",
                            ok=False,
                            **pres_kw_pe,
                        )
                        self._set_drama3_status_cache(st_pe)
                        return st_pe
                    _wait_cancelable(3.0)
                    continue

                consecutive_poll_errs = 0
                status_obj = st_res.get("status")
                endpoint_obj = st_res.get("endpoint")
                pid_alive = bool(st_res.get("pid_alive"))
                log_tail = str(st_res.get("log_tail") or "").strip()

                actual_gpu_raw = (
                    str((endpoint_obj or {}).get("gpu") if isinstance(endpoint_obj, dict) else "").strip()
                    or str((status_obj or {}).get("gpu") if isinstance(status_obj, dict) else "").strip()
                    or allocated_gpu
                )

                # Ready endpoint -> verify live Drama 3 `/v1/health` (via official colab ssh --proxy-mode)
                if (
                    isinstance(endpoint_obj, dict)
                    and str(endpoint_obj.get("status") or "").strip().lower() == "ready"
                    and str(endpoint_obj.get("url") or "").strip()
                ):
                    ep_url = str(endpoint_obj.get("url") or "").strip()
                    ep_key = str(endpoint_obj.get("api_key") or endpoint_obj.get("key") or cur_key).strip()
                    is_d3_ssh = bool(
                        getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_endpoint", lambda *_a, **_kw: False)(
                            endpoint_obj, url=ep_url
                        )
                    )
                    _report(
                        (
                            f"🔒 Drama 3 준비 완료! 공식 SSH 로컬 포트 포워딩을 확인하는 중... ({actual_gpu_raw})"
                            if is_d3_ssh and not ssh_proxy_permanently_rejected
                            else f"✅ Drama 3 준비 완료! 터널 연결을 최종 확인하는 중... ({actual_gpu_raw})"
                        ),
                        96.0,
                        "verifying",
                    )
                    ep_remote_port = 0
                    port_fn_ep = getattr(_br_attr("colab_s2pro_backend"), "extract_colab_ssh_remote_port", None)
                    if is_d3_ssh and callable(port_fn_ep):
                        try:
                            ep_remote_port = int(port_fn_ep(endpoint_obj, url=ep_url, default_port=18090))
                        except Exception:
                            ep_remote_port = 18090
                    if cf_fallback_url:
                        ep_url = cf_fallback_url
                        is_d3_ssh = False
                        ep_remote_port = 0
                    if is_d3_ssh:
                        is_proxy_rej_fn = getattr(
                            _br_attr("colab_s2pro_backend"), "is_colab_ssh_proxy_rejected_error", None
                        )
                        if ssh_proxy_permanently_rejected:
                            ok_d3_tun = False
                            local_d3_url = ""
                            d3_tun_msg = last_ssh_reject_msg or "Colab SSH 런타임 프록시 거부(HTTP 403)"
                        else:
                            ok_d3_tun, local_d3_url, d3_tun_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                                url=ep_url,
                                endpoint=endpoint_obj,
                                session_name=session_name,
                                colab_bin=colab_bin,
                                timeout_sec=20.0,
                                cancel_event=cancel_event,
                            )
                        if _cancelled():
                            cleaned_s = _cleanup_owned_vm()
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message=_cancel_msg(cleaned_s),
                                error_kind="cancelled",
                                ok=False,
                            )
                        # Recovery 1: Refresh Colab runtime-proxy token (`colab sessions`) + 1 clean SSH retry
                        if (not ok_d3_tun or not local_d3_url) and (not ssh_token_refreshed):
                            ssh_token_refreshed = True
                            refresh_tok_fn = getattr(
                                _br_attr("colab_drama3_backend"), "refresh_drama3_colab_cli_session_token", None
                            )
                            if callable(refresh_tok_fn):
                                _report(
                                    f"🔄 공식 SSH 토큰 재동기화 후 재연결 시도 중 (할당된 {actual_gpu_raw} GPU 유지)...",
                                    96.5,
                                    "verifying",
                                )
                                try:
                                    refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                                except Exception:
                                    pass
                                if not _cancelled():
                                    ok_d3_tun, local_d3_url, d3_tun_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                                        url=ep_url,
                                        endpoint=endpoint_obj,
                                        session_name=session_name,
                                        colab_bin=colab_bin,
                                        timeout_sec=20.0,
                                        cancel_event=cancel_event,
                                        force_restart=True,
                                    )
                        if (
                            (not ok_d3_tun or not local_d3_url)
                            and ssh_token_refreshed
                            and callable(is_proxy_rej_fn)
                            and bool(is_proxy_rej_fn(d3_tun_msg))
                        ):
                            ssh_proxy_permanently_rejected = True
                            last_ssh_reject_msg = str(d3_tun_msg or "")
                        # Recovery 2 (M5 fix): NEVER discard an already-booted GPU on SSH 403/401/404/429/502 —
                        # retry in-place `cloudflared` tunnel up to 3 times on the running VM!
                        if (not ok_d3_tun or not local_d3_url) and (cf_fallback_attempts < max_cf_fallback_attempts):
                            should_fallback_cf = (
                                bool(is_proxy_rej_fn(d3_tun_msg))
                                if callable(is_proxy_rej_fn)
                                else (ready_probe_failures >= 1)
                            )
                            if should_fallback_cf or ready_probe_failures >= 2:
                                cf_fallback_attempts += 1
                                cf_fn = getattr(
                                    _br_attr("colab_drama3_backend"),
                                    "activate_drama3_cloudflared_fallback_on_colab_cli",
                                    None,
                                )
                                rport = ep_remote_port or 18090
                                if callable(cf_fn):
                                    if cf_fallback_attempts >= 2 and callable(_refresh_tok_fn):
                                        try:
                                            _refresh_tok_fn(session_name=session_name, colab_bin=colab_bin, timeout_sec=15.0)
                                        except Exception:
                                            pass
                                    _report(
                                        f"🔄 공식 SSH 거부 감지 → 할당된 GPU({actual_gpu_raw})를 유지한 채 Cloudflare 터널로 자동 전환 중 ({cf_fallback_attempts}/{max_cf_fallback_attempts})...",
                                        97.0,
                                        "verifying",
                                    )
                                    try:
                                        self.log(
                                            f"🔄 [Colab Drama 3] 공식 SSH 실패({d3_tun_msg[:120]}) → "
                                            f"할당된 GPU를 반납하지 않고 Cloudflare 터널 전환 시도 ({cf_fallback_attempts}/{max_cf_fallback_attempts})..."
                                        )
                                    except Exception:
                                        pass
                                    cf_kw = self._filter_supported_kwargs(
                                        cf_fn,
                                        {
                                            "session_name": session_name,
                                            "remote_port": rport,
                                            "colab_bin": colab_bin,
                                            "timeout_sec": 95.0,
                                            "force_restart": (cf_fallback_attempts >= 2),
                                            "cancel_event": cancel_event,
                                        },
                                    )
                                    ok_cf, new_cf_url, cf_msg = cf_fn(**cf_kw)
                                    if _cancelled():
                                        cleaned_cf_c = _cleanup_owned_vm()
                                        return self._build_drama3_status_dict(
                                            configured=bool(cur_url),
                                            online=False,
                                            state="offline" if cur_url else "unconfigured",
                                            url=cur_url,
                                            gpu=cur_gpu,
                                            message=_cancel_msg(cleaned_cf_c),
                                            error_kind="cancelled",
                                            ok=False,
                                        )
                                    if ok_cf and new_cf_url:
                                        cf_fallback_url = new_cf_url
                                        ep_url = new_cf_url
                                        is_d3_ssh = False
                                        ep_remote_port = 0
                                        ok_d3_tun = True
                                        local_d3_url = new_cf_url
                                        ready_probe_failures = 0
                                        try:
                                            self.log(f"✅ [Colab Drama 3] Cloudflare 터널 자동 전환 성공 ({new_cf_url}) — 할당 GPU 유지!")
                                        except Exception:
                                            pass
                                    else:
                                        d3_tun_msg = f"{d3_tun_msg} | {cf_msg}"
                        if is_d3_ssh and (not ok_d3_tun or not local_d3_url):
                            ready_probe_failures += 1
                            hard_ssh_fail = bool(is_proxy_rej_fn(d3_tun_msg)) if callable(is_proxy_rej_fn) else False
                            cf_exhausted = cf_fallback_attempts >= max_cf_fallback_attempts
                            if ready_probe_failures >= 6 or (cf_exhausted and hard_ssh_fail):
                                # Zero-Waste GPU Preservation (`A1-1`): NEVER destroy an already-booted GPU on
                                # recoverable SSH/Cloudflare transport errors! Preserve & sync key for instant retry.
                                low_fail = str(d3_tun_msg or "").lower()
                                err_k = (
                                    "ssh_proxy_403"
                                    if ("403" in low_fail or "런타임 프록시 거부" in low_fail)
                                    else "tunnel"
                                )
                                pres_kw_ssh = _preserve_owned_vm(
                                    "SSH 및 Cloudflare 터널 연결 지연",
                                    gpu_label=actual_gpu_raw,
                                    vram_gb=allocated_vram_gb,
                                    api_key=ep_key,
                                    remote_port=ep_remote_port,
                                )
                                st_ssh_fail = self._build_drama3_status_dict(
                                    configured=bool(cur_url),
                                    online=False,
                                    state="offline" if (cur_url or pres_kw_ssh["session_preserved"]) else "unconfigured",
                                    url=cur_url,
                                    gpu=str(actual_gpu_raw or cur_gpu),
                                    vram_gb=allocated_vram_gb,
                                    message=f"❌ Drama 3 공식 SSH 및 Cloudflare 대체 연결 실패{_preserved_note(pres_kw_ssh)}: {d3_tun_msg[:320]}",
                                    auth_error=False,
                                    error_kind=err_k,
                                    ok=False,
                                    **pres_kw_ssh,
                                )
                                self._set_drama3_status_cache(st_ssh_fail)
                                return st_ssh_fail
                            _wait_cancelable(3.0 if cf_fallback_attempts > 0 else 1.8)
                            continue
                        if is_d3_ssh:
                            ep_url = local_d3_url
                    if ep_url != last_ready_probe_url:
                        last_ready_probe_url = ep_url
                        ready_probe_failures = 0

                    # Inner warmup probe loop (`Live-3`): freshly minted `*.trycloudflare.com` subdomains can take
                    # 5-20s for Windows DNS/edge propagation; avoid hammering `colab exec` on every retry!
                    info_live: dict[str, Any] | None = None
                    last_probe_exc: Exception | None = None
                    is_https_tunnel = ep_url.lower().startswith("https://")
                    inner_probes = 10 if (is_https_tunnel and ready_probe_failures == 0) else 1
                    for _ip_idx in range(inner_probes):
                        if _cancelled():
                            break
                        try:
                            info_live = self._probe_drama3_endpoint_health(
                                url=ep_url,
                                api_key=ep_key,
                                timeout=8.0,
                                use_live_backend=False,
                            )
                            last_probe_exc = None
                            break
                        except Exception as probe_exc:
                            last_probe_exc = probe_exc
                            is_fatal_inner = self._is_drama3_auth_exception(probe_exc) or (
                                str(getattr(probe_exc, "error_kind", "") or "").strip().lower()
                                in ("wrong_model_family", "wrong_server")
                            )
                            if is_fatal_inner:
                                break
                            # If an ALREADY-EXISTING reused trycloudflare URL immediately returns HTTP 530 twice,
                            # break early so the in-place 530 rotation rotates it quickly (~4s instead of 20s)!
                            if (
                                (not cf_fallback_url)
                                and getattr(probe_exc, "status_code", None) == 530
                                and _ip_idx >= 1
                            ):
                                break
                            if _ip_idx + 1 < inner_probes:
                                _wait_cancelable(2.0)

                    if _cancelled():
                        cleaned_pr_c = _cleanup_owned_vm()
                        return self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if cur_url else "unconfigured",
                            url=cur_url,
                            gpu=cur_gpu,
                            message=_cancel_msg(cleaned_pr_c),
                            error_kind="cancelled",
                            ok=False,
                        )

                    if info_live is None and last_probe_exc is not None:
                        probe_exc = last_probe_exc
                        probe_err_s = str(probe_exc or "")
                        probe_err_kind = str(getattr(probe_exc, "error_kind", "") or "").strip().lower()
                        is_auth_probe = self._is_drama3_auth_exception(probe_exc)
                        # M6 fix: Check explicit `error_kind` instead of fragile substring matching
                        is_fatal_probe = is_auth_probe or (
                            probe_err_kind in ("wrong_model_family", "wrong_server")
                        )
                        ready_probe_failures += 1
                        # A2-1 fix: Rotate ANY `trycloudflare.com` / `cloudflared` HTTPS tunnel on HTTP 530
                        # or repeated failures — including reused VMs where `cf_fallback_url` was not set yet!
                        probe_status_code = getattr(probe_exc, "status_code", None)
                        is_rotatable_cf_tunnel = is_https_tunnel and (
                            bool(cf_fallback_url)
                            or ("trycloudflare.com" in ep_url.lower())
                            or (str(endpoint_obj.get("transport") or "").strip().lower() == "cloudflared")
                        )
                        if (
                            (not is_fatal_probe)
                            and is_rotatable_cf_tunnel
                            and cf_fallback_attempts < max_cf_fallback_attempts
                            and (probe_status_code == 530 or ready_probe_failures >= 3)
                        ):
                            cf_fn_rot = getattr(
                                _br_attr("colab_drama3_backend"),
                                "activate_drama3_cloudflared_fallback_on_colab_cli",
                                None,
                            )
                            if callable(cf_fn_rot):
                                cf_fallback_attempts += 1
                                rport_rot = (
                                    int(port_fn_ep(endpoint_obj, url="", default_port=18090))
                                    if callable(port_fn_ep)
                                    else 18090
                                )
                                _report(
                                    f"🔄 Cloudflare 터널 응답 지연 감지 → 할당 GPU({actual_gpu_raw}) 유지하며 새 터널 발급 중 ({cf_fallback_attempts}/{max_cf_fallback_attempts})...",
                                    97.5,
                                    "verifying",
                                )
                                cf_rot_kw = self._filter_supported_kwargs(
                                    cf_fn_rot,
                                    {
                                        "session_name": session_name,
                                        "remote_port": rport_rot,
                                        "colab_bin": colab_bin,
                                        "timeout_sec": 95.0,
                                        "force_restart": True,
                                        "cancel_event": cancel_event,
                                    },
                                )
                                ok_rot, rot_url, _rot_msg = cf_fn_rot(**cf_rot_kw)
                                if ok_rot and rot_url:
                                    cf_fallback_url = rot_url
                                    last_ready_probe_url = ""
                                    ready_probe_failures = 0
                                    _wait_cancelable(1.5)
                                    continue
                        if is_fatal_probe or ready_probe_failures >= 30:
                            # Zero-Waste GPU Preservation (`A1-1`): NEVER kill a live GPU on tunnel/auth
                            # verification mismatch — preserve GPU + sync key so retry succeeds immediately!
                            pres_kw_pr = _preserve_owned_vm(
                                "인증 토큰 확인 필요" if is_auth_probe else "터널 최종 검증 실패",
                                gpu_label=actual_gpu_raw,
                                vram_gb=allocated_vram_gb,
                                api_key=ep_key,
                                remote_port=ep_remote_port,
                            )
                            st_pr_fail = self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if (cur_url or pres_kw_pr["session_preserved"]) else "unconfigured",
                                url=cur_url,
                                gpu=str(actual_gpu_raw or cur_gpu),
                                vram_gb=allocated_vram_gb,
                                message=(
                                    f"❌ Drama 3 터널 최종 검증 실패{_preserved_note(pres_kw_pr)}: "
                                    f"{_redact_secrets(probe_err_s, extra_secrets=self._active_secret_values())[:240]}"
                                ),
                                auth_error=is_auth_probe,
                                error_kind=(
                                    "auth"
                                    if is_auth_probe
                                    else (probe_err_kind or "tunnel")
                                ),
                                ok=False,
                                **pres_kw_pr,
                            )
                            self._set_drama3_status_cache(st_pr_fail)
                            return st_pr_fail
                        # Tunnel DNS may need a few seconds to propagate
                        _wait_cancelable(1.8)
                        continue
                    assert info_live is not None
                    det_gpu = self._clean_drama3_meta_str(info_live.get("gpu") or actual_gpu_raw, 64)
                    self._persist_drama3_config(
                        url=ep_url,
                        api_key=ep_key,
                        gpu_name=det_gpu or None,
                        remote_port=(ep_remote_port if ep_remote_port > 0 else None),
                        session_active=True,
                        invalidate_backend=True,
                    )
                    self._colab_drama3_offline_warned = False
                    self._colab_drama3_last_cli_touch_mono = time.monotonic()
                    _clear_drama3_preserved_session(self)
                    st_ready = self._drama3_status_from_health_info(info_live, url=ep_url)
                    self._set_drama3_status_cache(st_ready)
                    connected = True
                    _report(f"✅ Drama 3 자동 연결 완료! ({st_ready.get('gpu') or det_gpu})", 100.0, "ready")
                    try:
                        self.log(f"⚡ [Colab Drama 3] CLI 원클릭 자동 연결 완료: {st_ready['message']}")
                    except Exception:
                        pass
                    return st_ready

                phase = str((status_obj or {}).get("phase") or "").strip().lower() if isinstance(status_obj, dict) else ""
                if phase == "error":
                    raw_err_text = str((status_obj or {}).get("error") or "").strip()
                    low_re = raw_err_text.lower()
                    is_hard_hw_err = any(
                        tok in low_re for tok in ("vram 부족", "insufficient vram", "40gb", "cuda gpu not available")
                    )
                    # M4 + M7 fix: Retry once on the SAME GPU for transient download/pip/boot errors before pausing!
                    if (not is_hard_hw_err) and rebootstrap_attempts < 1 and server_script.is_file():
                        rebootstrap_attempts += 1
                        dead_pid_streak = 0
                        try:
                            self.log(
                                f"🔄 [Colab Drama 3] 서버 부팅 일시 오류 감지({raw_err_text[:120]}) → "
                                "할당된 GPU를 유지한 채 1회 자동 재기동을 시도합니다..."
                            )
                        except Exception:
                            pass
                        ok_rbe, rbe_msg, rbe_gone = _run_resilient_bootstrap(
                            max_attempts=2, label_prefix="오류 복구 재기동"
                        )
                        if _cancelled():
                            cleaned_ce = _cleanup_owned_vm()
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message=_cancel_msg(cleaned_ce),
                                ok=False,
                            )
                        if rbe_gone:
                            _clear_drama3_preserved_session(self)
                            vm_explicitly_handled = True
                            return self._build_drama3_status_dict(
                                configured=bool(cur_url),
                                online=False,
                                state="offline" if cur_url else "unconfigured",
                                url=cur_url,
                                gpu=cur_gpu,
                                message="❌ Colab Drama 3 GPU 세션이 종료되었습니다. 다시 시도해 주세요.",
                                ok=False,
                            )
                        if ok_rbe:
                            boot_deadline = max(
                                boot_deadline,
                                time.monotonic() + min(600.0, max(180.0, float(boot_timeout_sec) * 0.6)),
                            )
                            _wait_cancelable(2.5)
                            continue
                        log_tail = rbe_msg or log_tail
                    err_kr = (
                        fmt_phase_fn(status_obj)[0]
                        if callable(fmt_phase_fn)
                        else str((status_obj or {}).get("error") or "Drama 3 부팅 오류")
                    )
                    if log_tail and log_tail[-180:] not in err_kr:
                        err_kr = f"{err_kr} ({log_tail[-180:]})"
                    if is_hard_hw_err:
                        # Confirmed hardware mismatch (<70GB / 40GB / CPU-only) -> release immediately!
                        cleaned_err = _cleanup_owned_vm()
                        return self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if cur_url else "unconfigured",
                            url=cur_url,
                            gpu=cur_gpu,
                            message=f"{err_kr}{_vm_ret_note(cleaned_err)}",
                            error_kind="hardware",
                            ok=False,
                        )
                    # Non-hardware server boot error -> preserve GPU so user can retry or inspect without losing G4!
                    pres_kw_err = _preserve_owned_vm(
                        f"서버 부팅 오류 ({raw_err_text[:60] or '재시도 필요'})",
                        gpu_label=actual_gpu_raw,
                        vram_gb=allocated_vram_gb,
                    )
                    st_err_p = self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline" if (cur_url or pres_kw_err["session_preserved"]) else "unconfigured",
                        url=cur_url,
                        gpu=str(actual_gpu_raw or cur_gpu),
                        vram_gb=allocated_vram_gb,
                        message=f"{err_kr}{_preserved_note(pres_kw_err)}",
                        error_kind="boot_error",
                        ok=False,
                        **pres_kw_err,
                    )
                    self._set_drama3_status_cache(st_err_p)
                    return st_err_p

                if not pid_alive and phase != "ready":
                    dead_pid_streak += 1
                    if dead_pid_streak >= 3:
                        if rebootstrap_attempts < 1 and server_script.is_file():
                            rebootstrap_attempts += 1
                            dead_pid_streak = 0
                            ok_rb, rb_msg, rb_gone = _run_resilient_bootstrap(
                                max_attempts=2, label_prefix="서버 재기동"
                            )
                            if _cancelled():
                                cleaned_crb = _cleanup_owned_vm()
                                return self._build_drama3_status_dict(
                                    configured=bool(cur_url),
                                    online=False,
                                    state="offline" if cur_url else "unconfigured",
                                    url=cur_url,
                                    gpu=cur_gpu,
                                    message=_cancel_msg(cleaned_crb),
                                    ok=False,
                                )
                            if rb_gone:
                                _clear_drama3_preserved_session(self)
                                vm_explicitly_handled = True
                                return self._build_drama3_status_dict(
                                    configured=bool(cur_url),
                                    online=False,
                                    state="offline" if cur_url else "unconfigured",
                                    url=cur_url,
                                    gpu=cur_gpu,
                                    message="❌ Colab Drama 3 GPU 세션이 종료되었습니다. 다시 시도해 주세요.",
                                    ok=False,
                                )
                            if ok_rb:
                                boot_deadline = max(
                                    boot_deadline,
                                    time.monotonic() + min(600.0, max(180.0, float(boot_timeout_sec) * 0.6)),
                                )
                                _wait_cancelable(2.5)
                                continue
                            log_tail = rb_msg or log_tail
                        pres_kw_dp = _preserve_owned_vm(
                            "서버 프로세스 종료 (GPU 보존됨)",
                            gpu_label=actual_gpu_raw,
                            vram_gb=allocated_vram_gb,
                        )
                        tail_note = f" ({log_tail[-180:]})" if log_tail else ""
                        st_dp_p = self._build_drama3_status_dict(
                            configured=bool(cur_url),
                            online=False,
                            state="offline" if (cur_url or pres_kw_dp["session_preserved"]) else "unconfigured",
                            url=cur_url,
                            gpu=str(actual_gpu_raw or cur_gpu),
                            vram_gb=allocated_vram_gb,
                            message=f"❌ Colab Drama 3 서버 프로세스가 종료되었습니다{_preserved_note(pres_kw_dp)}.{tail_note}",
                            error_kind="process_exited",
                            ok=False,
                            **pres_kw_dp,
                        )
                        self._set_drama3_status_cache(st_dp_p)
                        return st_dp_p
                else:
                    dead_pid_streak = 0
                    # A5-1 fix: Progress-aware boot timeout extension while model weights / SGLang are actively progressing!
                    if allow_progress_extend and pid_alive and phase in progress_phases:
                        cur_prog_sig = (phase, log_tail[-160:])
                        if cur_prog_sig != last_progress_sig:
                            last_progress_sig = cur_prog_sig
                            boot_deadline = min(
                                max_boot_deadline,
                                max(boot_deadline, time.monotonic() + 240.0),
                            )

                if isinstance(status_obj, dict) and status_obj and callable(fmt_phase_fn):
                    st_copy = dict(status_obj)
                    if not str(st_copy.get("gpu") or "").strip() and actual_gpu_raw:
                        st_copy["gpu"] = actual_gpu_raw
                    msg_kr, pct_i, ph_code = fmt_phase_fn(st_copy)
                    _report(msg_kr, max(25.0, float(pct_i)), ph_code)
                else:
                    _report(f"🚀 {actual_gpu_raw} Drama 3 서버 초기화 및 모델 준비 중...", 28.0, "booting")

                _wait_cancelable(1.8 if phase in fast_phases else 3.0)

            if _cancelled():
                cleaned_end = _cleanup_owned_vm()
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message=_cancel_msg(cleaned_end),
                    error_kind="cancelled",
                    ok=False,
                )
            # Zero-Waste GPU Preservation (`A1-1` / `A5-1`): On boot timeout, NEVER destroy a still-loading GPU!
            # Preserving it lets a single retry immediately attach once weights/SGLang finish loading.
            pres_kw_to = _preserve_owned_vm(
                "모델 로딩/부팅 대기 시간 초과 (백그라운드 로딩 계속 가능)",
                gpu_label=allocated_gpu,
                vram_gb=allocated_vram_gb,
            )
            st_to_p = self._build_drama3_status_dict(
                configured=bool(cur_url),
                online=False,
                state="offline" if (cur_url or pres_kw_to["session_preserved"]) else "unconfigured",
                url=cur_url,
                gpu=str(allocated_gpu or cur_gpu),
                vram_gb=allocated_vram_gb,
                message=f"⏰ Drama 3 서버 부팅 대기 시간을 초과했습니다{_preserved_note(pres_kw_to)}. 잠시 후 [⚡ 자동 연결]로 바로 이어서 연결할 수 있습니다.",
                error_kind="boot_timeout",
                ok=False,
                **pres_kw_to,
            )
            self._set_drama3_status_cache(st_to_p)
            return st_to_p
        finally:
            self._colab_drama3_auto_connect_inflight = False
            if not connected and started_new_session and _cancelled() and not vm_explicitly_handled:
                _cleanup_owned_vm()
            elif (not connected) and (started_new_session or (not need_provision)) and (not vm_explicitly_handled):
                try:
                    _preserve_owned_vm("예기치 않은 내부 오류 (GPU 보존됨)", gpu_label=allocated_gpu, vram_gb=allocated_vram_gb)
                except Exception:
                    pass
            if lock is not None:
                try:
                    lock.release()
                except Exception:
                    pass

    # -----------------------------------------------------------------------
    # H4: App-Owned Background Drama 3 Auto-Connect Controller (Survives Studio Close!)
    # -----------------------------------------------------------------------

    def _ensure_drama3_bg_state(self) -> None:
        if not hasattr(self, "_drama3_bg_lock"):
            self._drama3_bg_lock = threading.Lock()
        if not hasattr(self, "_drama3_bg_listeners"):
            self._drama3_bg_listeners = []
        if not hasattr(self, "_drama3_bg_cancel_event"):
            self._drama3_bg_cancel_event = threading.Event()
        if not hasattr(self, "_drama3_bg_run_id"):
            self._drama3_bg_run_id = 0
        if not hasattr(self, "_drama3_bg_state"):
            self._drama3_bg_state = {
                "run_id": int(getattr(self, "_drama3_bg_run_id", 0) or 0),
                "running": False,
                "gpu_type": "",
                "message": "",
                "percent": 0.0,
                "phase": "",
                "gpu_allocated": False,
                "last_result": None,
                **_PRESERVED_GPU_FIELDS_EMPTY,
            }

    def get_drama3_auto_connect_state(self) -> dict[str, Any]:
        """Return snapshot of app-owned background Drama 3 auto-connect state."""
        self._ensure_drama3_bg_state()
        with self._drama3_bg_lock:
            snap = dict(self._drama3_bg_state)
        if not snap.get("running"):
            pres = _detect_drama3_preserved_fields(self, online=False)
            if pres["session_preserved"] and not snap.get("session_preserved"):
                snap.update(pres)
                snap["gpu_allocated"] = True
        return snap

    def register_drama3_connect_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._ensure_drama3_bg_state()
        with self._drama3_bg_lock:
            if callback not in self._drama3_bg_listeners:
                self._drama3_bg_listeners.append(callback)

    def unregister_drama3_connect_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._ensure_drama3_bg_state()
        with self._drama3_bg_lock:
            self._drama3_bg_listeners = [cb for cb in self._drama3_bg_listeners if cb is not callback]

    def _emit_drama3_bg_event(self, payload: dict[str, Any]) -> None:
        self._ensure_drama3_bg_state()
        with self._drama3_bg_lock:
            listeners = list(self._drama3_bg_listeners)
        for cb in listeners:
            try:
                cb(dict(payload))
            except Exception:
                pass

    def cancel_drama3_auto_connect_background(self) -> bool:
        """Cancel the app-owned background Drama 3 auto-connect (releases any newly allocated GPU)."""
        self._ensure_drama3_bg_state()
        with self._drama3_bg_lock:
            if not self._drama3_bg_state.get("running"):
                return False
            self._drama3_bg_cancel_event.set()
            self._drama3_bg_state["message"] = "⏹ Drama 3 자동 연결 취소 중... (할당된 GPU가 있으면 즉시 반납합니다)"
            self._drama3_bg_state["phase"] = "cancelling"
            snap = dict(self._drama3_bg_state)
        self._emit_drama3_bg_event({"event": "progress", **snap})
        return True

    def start_drama3_auto_connect_background(self, *, gpu_type: str | None = None) -> bool:
        """Launch Drama 3 auto-connect owned by the main app so closing Studio NEVER interrupts it."""
        if not self.is_drama3_available():
            return False
        self._ensure_drama3_bg_state()
        target_gpu = self.set_colab_drama3_preferred_gpu(
            gpu_type if (gpu_type is not None and str(gpu_type).strip()) else self.get_colab_drama3_preferred_gpu()
        )
        with self._drama3_bg_lock:
            if self._drama3_bg_state.get("running"):
                return False
            self._drama3_bg_cancel_event.clear()
            my_run_id = int(getattr(self, "_drama3_bg_run_id", 0) or 0) + 1
            self._drama3_bg_run_id = my_run_id
            prev_pres = _detect_drama3_preserved_fields(self, online=False)
            self._drama3_bg_state = {
                "run_id": my_run_id,
                "running": True,
                "gpu_type": target_gpu,
                "message": f"⚡ Colab Drama 3 ({target_gpu}) 원클릭 자동 연결을 시작합니다...",
                "percent": 5.0,
                "phase": "starting",
                "gpu_allocated": bool(prev_pres["session_preserved"]),
                "last_result": None,
                **prev_pres,
            }
            snap_start = dict(self._drama3_bg_state)
        self._emit_drama3_bg_event({"event": "progress", **snap_start})

        _alloc_phases = frozenset({
            "gpu_ok",
            "bootstrap",
            "bootstrap_retry",
            "booting",
            "download_weights",
            "install_sglang_omni",
            "starting_sglang_omni",
            "starting_sglang",
            "starting_server",
            "starting_tunnel",
            "verifying",
            "ready",
        })

        def _on_prog(msg: str, pct: float, phase: str) -> None:
            should_refresh_badges = False
            with self._drama3_bg_lock:
                if int(getattr(self, "_drama3_bg_run_id", my_run_id) or 0) != my_run_id:
                    return
                prev_phase = str(self._drama3_bg_state.get("phase") or "")
                prev_alloc = bool(self._drama3_bg_state.get("gpu_allocated", False))
                self._drama3_bg_state["run_id"] = my_run_id
                self._drama3_bg_state["message"] = str(msg)
                self._drama3_bg_state["percent"] = max(0.0, min(100.0, float(pct)))
                self._drama3_bg_state["phase"] = str(phase or "")
                if str(phase or "").strip().lower() in _alloc_phases:
                    self._drama3_bg_state["gpu_allocated"] = True
                if (
                    prev_alloc != bool(self._drama3_bg_state["gpu_allocated"])
                    or (prev_phase != str(phase or "") and str(phase or "") in ("gpu_ok", "ready", "starting"))
                ):
                    should_refresh_badges = True
                snap = dict(self._drama3_bg_state)
            self._emit_drama3_bg_event({"event": "progress", **snap})
            if should_refresh_badges and hasattr(self, "_schedule_ui") and hasattr(self, "_refresh_companion_badges"):
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass

        def _bg_worker() -> None:
            status_dict: dict[str, Any] | None = None
            err_msg = ""
            try:
                status_dict = self.auto_connect_colab_drama3(
                    gpu_type=target_gpu,
                    progress_cb=_on_prog,
                    cancel_event=self._drama3_bg_cancel_event,
                )
            except Exception as exc:
                is_auth = self._is_drama3_auth_exception(exc)
                exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
                if (not is_auth) and exc_kind == "auth":
                    exc_kind = ""
                err_msg = _redact_secrets(str(exc), extra_secrets=self._active_secret_values())
                pres_exc = _detect_drama3_preserved_fields(self, online=False)
                status_dict = self._build_drama3_status_dict(
                    configured=False,
                    online=False,
                    state="offline",
                    message=err_msg,
                    auth_error=is_auth,
                    error_kind=("auth" if is_auth else (exc_kind or "error")),
                    ok=False,
                    **_preserved_status_kwargs(pres_exc),
                )
            was_cancelled = self._drama3_bg_cancel_event.is_set()
            is_online_done = bool(isinstance(status_dict, dict) and status_dict.get("online"))
            is_preserved_done = bool(isinstance(status_dict, dict) and status_dict.get("session_preserved"))
            with self._drama3_bg_lock:
                was_gpu_alloc = bool(self._drama3_bg_state.get("gpu_allocated", False))
                self._drama3_bg_state["run_id"] = my_run_id
                self._drama3_bg_state["running"] = False
                self._drama3_bg_state["last_result"] = status_dict
                if isinstance(status_dict, dict):
                    self._drama3_bg_state["message"] = str(status_dict.get("message") or "")
                    self._drama3_bg_state["percent"] = 100.0 if is_online_done else 0.0
                    self._drama3_bg_state["phase"] = (
                        "ready"
                        if is_online_done
                        else ("cancelled" if was_cancelled else ("preserved" if is_preserved_done else "error"))
                    )
                    if is_online_done:
                        self._drama3_bg_state["gpu_allocated"] = True
                        self._drama3_bg_state.update(_build_preserved_gpu_fields(online=True))
                    elif is_preserved_done:
                        self._drama3_bg_state["gpu_allocated"] = True
                        self._drama3_bg_state.update(
                            _build_preserved_gpu_fields(
                                online=False,
                                session_preserved=True,
                                preserved_session_id=str(status_dict.get("preserved_session_id") or ""),
                                preserved_endpoint=str(status_dict.get("preserved_endpoint") or ""),
                                preserved_gpu_type=str(status_dict.get("preserved_gpu_type") or ""),
                                preserved_vram_gb=float(status_dict.get("preserved_vram_gb", 0.0) or 0.0),
                                preserved_reason=str(status_dict.get("preserved_reason") or ""),
                            )
                        )
                    else:
                        self._drama3_bg_state["gpu_allocated"] = False
                        self._drama3_bg_state.update(_PRESERVED_GPU_FIELDS_EMPTY)
                snap_done = dict(self._drama3_bg_state)
            # N7 fix: Always log completion/failure/cancel & refresh main MomoTalk badges even if Studio was closed!
            res_msg = str((status_dict or {}).get("message") or err_msg or "").strip()
            try:
                if is_online_done:
                    gpu_done = str((status_dict or {}).get("gpu") or target_gpu).strip()
                    self.log(f"✅ [Colab Drama 3] 백그라운드 자동 연결 완료 ({gpu_done}): {res_msg or '준비 완료'}")
                elif was_cancelled:
                    self.log(f"⏹ [Colab Drama 3] {res_msg or '백그라운드 자동 연결이 취소되었습니다.'}")
                elif is_preserved_done:
                    gpu_pres = str((status_dict or {}).get("preserved_gpu_type") or target_gpu).strip()
                    self.log(
                        f"🛡️ [Colab Drama 3] 백그라운드 연결 실패 — 할당된 GPU({gpu_pres}) 보존됨 "
                        f"([⚡ 자동 연결] 재시도 가능): {res_msg or '연결 보류'}"
                    )
                else:
                    alloc_warn = (
                        " (⚠️ GPU 할당 상태 확인 필요)"
                        if (was_gpu_alloc and "반납됨" not in res_msg and "반납했습니다" not in res_msg)
                        else ""
                    )
                    self.log(f"⚠️ [Colab Drama 3] 백그라운드 자동 연결 실패{alloc_warn}: {res_msg or '연결 실패'}")
            except Exception:
                pass
            if hasattr(self, "_schedule_ui") and hasattr(self, "_refresh_companion_badges"):
                try:
                    self._schedule_ui(self._refresh_companion_badges)
                except Exception:
                    pass
            self._emit_drama3_bg_event(
                {
                    "event": "done",
                    "status": status_dict,
                    "error": err_msg,
                    "was_cancelled": was_cancelled,
                    **snap_done,
                }
            )

        t = threading.Thread(target=_bg_worker, name="BridgeDrama3AutoConnect", daemon=True)
        self._drama3_bg_thread = t
        t.start()
        if hasattr(self, "_schedule_ui") and hasattr(self, "_refresh_companion_badges"):
            try:
                self._schedule_ui(self._refresh_companion_badges)
            except Exception:
                pass
        return True

    def _audit_startup_colab_sessions_async(self) -> None:
        """Non-destructive startup audit (`N2`): warn in log if orphan `[?]` Colab GPUs are still billing."""
        s2_mod = _br_attr("colab_s2pro_backend")
        if s2_mod is None:
            return
        is_test_fn = getattr(s2_mod, "_is_unit_test_runtime", None)
        if callable(is_test_fn) and bool(is_test_fn()):
            return
        resolve_fn = getattr(s2_mod, "resolve_colab_cli_bin", None)
        has_tok_fn = getattr(s2_mod, "has_colab_cli_oauth_token", None)
        list_fn = getattr(s2_mod, "list_colab_cli_sessions", None)
        if not (callable(resolve_fn) and callable(has_tok_fn) and callable(list_fn)):
            return

        def _worker() -> None:
            try:
                if getattr(self, "_closing", False):
                    return
                cbin = resolve_fn()
                if not cbin or not bool(has_tok_fn()):
                    return
                ok_ls, sessions, _err = list_fn(colab_bin=cbin, timeout_sec=12.0)
                if not ok_ls or not isinstance(sessions, list) or not sessions:
                    return
                orphans = [
                    s
                    for s in sessions
                    if isinstance(s, dict)
                    and str(s.get("name") or "").strip() in ("?", "")
                    and str(s.get("status") or "").strip().lower() not in ("stopped", "dead", "terminated", "deleted")
                ]
                if orphans:
                    desc = ", ".join(
                        f"{str(s.get('hardware') or '?')}({str(s.get('endpoint') or '?')[:18]})"
                        for s in orphans[:3]
                    )
                    self.log(
                        f"⚠️ [Colab 고아 GPU 점검] 내 PC 기록이 없는 활성 Colab 런타임 {len(orphans)}개가 감지되었습니다: "
                        f"{desc}. 직접 연 브라우저 노트북이 아니라면 불필요한 CU 과금을 막기 위해 Colab에서 종료해 주세요."
                    )
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="startup-colab-orphan-audit").start()

    def reconnect_colab_drama3(
        self,
        timeout_sec: float = 25.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """
        Bounded mid-recording reconnect for Colab Drama 3:
          1. Check current live endpoint via Drama 3 `health_check()`.
          2. Reload persisted `config.json` in case another window updated `colab_drama3_*`.
          3. Discover fresh `live_endpoint.json` from Google Drive within remaining timeout.
        NEVER falls back to S2-Pro or Fish Audio!
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
            )

        def _cancelled() -> bool:
            return bool(getattr(self, "_closing", False) or (cancel_event is not None and cancel_event.is_set()))

        cfg = getattr(self, "cfg", None)
        cur_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        cur_key = str((cfg.get("colab_drama3_api_key", "") if isinstance(cfg, dict) else "") or "").strip()
        cur_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()

        if _cancelled():
            return self._build_drama3_status_dict(
                configured=bool(cur_url),
                online=False,
                state="offline" if cur_url else "unconfigured",
                url=cur_url,
                gpu=cur_gpu,
                message="Drama 3 재연결이 취소되었습니다.",
            )

        budget = max(3.0, float(timeout_sec))
        deadline = time.monotonic() + budget
        lock = getattr(self, "_colab_drama3_reconnect_lock", None)

        def _run() -> dict[str, Any]:
            last_err = ""
            last_auth = False

            # 1) Ensure local SSH port-forward (if configured), recycle stale sockets, & probe current endpoint
            backend = self._get_colab_drama3_backend()
            if backend is not None and cur_url:
                ok_d3_ssh, eff_d3_url, _d3_ssh_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                    url=cur_url,
                    timeout_sec=min(16.0, max(4.0, deadline - time.monotonic())),
                    cancel_event=cancel_event,
                )
                probe_url = eff_d3_url if (ok_d3_ssh and eff_d3_url) else cur_url
                recycle_fn = getattr(backend, "recycle_http_client", None)
                if callable(recycle_fn):
                    try:
                        recycle_fn(force=False)
                    except Exception:
                        pass
                try:
                    info = self._probe_drama3_endpoint_health(
                        url=probe_url,
                        api_key=cur_key,
                        timeout=max(2.0, min(6.0, deadline - time.monotonic())),
                        use_live_backend=True,
                    )
                    self._colab_drama3_offline_warned = False
                    _clear_drama3_preserved_session(self)
                    self._mark_colab_drama3_session_active(True)
                    det_gpu = self._clean_drama3_meta_str(info.get("gpu") or "", 64)
                    if det_gpu and isinstance(cfg, dict) and det_gpu != cur_gpu:
                        cfg["colab_drama3_gpu_name"] = det_gpu
                    st = self._drama3_status_from_health_info(info, url=probe_url)
                    self._set_drama3_status_cache(st)
                    return st
                except Exception as exc:
                    last_err = str(exc)
                    last_auth = self._is_drama3_auth_exception(exc)

            if _cancelled():
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="Drama 3 재연결이 취소되었습니다.",
                )

            # 2) Reload config.json from disk in case URL/key was updated externally
            rem = deadline - time.monotonic()
            if rem > 1.5:
                try:
                    reloaded = _br_attr("load_user_config", load_user_config)(ROOT_DIR)
                except Exception:
                    reloaded = None
                if isinstance(reloaded, dict):
                    disk_url = str(reloaded.get("colab_drama3_url", "") or "").strip()
                    disk_key = str(reloaded.get("colab_drama3_api_key", "") or "").strip() or cur_key
                    if disk_url and (disk_url.rstrip("/") != cur_url.rstrip("/") or disk_key != cur_key):
                        try:
                            info = self._probe_drama3_endpoint_health(
                                url=disk_url,
                                api_key=disk_key,
                                timeout=max(2.0, min(6.0, deadline - time.monotonic())),
                                use_live_backend=False,
                            )
                            det_gpu = self._clean_drama3_meta_str(
                                info.get("gpu") or reloaded.get("colab_drama3_gpu_name") or "", 64
                            )
                            self._persist_drama3_config(
                                url=disk_url,
                                api_key=disk_key,
                                gpu_name=det_gpu if det_gpu else None,
                                session_active=True,
                                invalidate_backend=True,
                            )
                            self._colab_drama3_offline_warned = False
                            _clear_drama3_preserved_session(self)
                            st = self._drama3_status_from_health_info(info, url=disk_url)
                            self._set_drama3_status_cache(st)
                            return st
                        except Exception as exc:
                            last_err = str(exc)
                            last_auth = self._is_drama3_auth_exception(exc)

            if _cancelled():
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="Drama 3 재연결이 취소되었습니다.",
                )

            # 2b) Try active local Colab CLI `ba-drama3` session (recovers rotated Cloudflare tunnels without Drive!)
            rem = deadline - time.monotonic()
            has_cli_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
            poll_cli_fn = getattr(_br_attr("colab_drama3_backend"), "poll_colab_cli_drama3_state", None)
            resolve_cli_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
            if rem > 3.0 and callable(has_cli_fn) and callable(poll_cli_fn) and bool(has_cli_fn()):
                cbin = resolve_cli_fn() if callable(resolve_cli_fn) else None
                if cbin:
                    try:
                        cli_state = poll_cli_fn(colab_bin=cbin, timeout_sec=min(12.0, max(3.0, rem - 1.5)))
                    except Exception:
                        cli_state = {}
                    ep_cli = cli_state.get("endpoint") if isinstance(cli_state, dict) else None
                    if (
                        isinstance(ep_cli, dict)
                        and str(ep_cli.get("status") or "").strip().lower() == "ready"
                        and str(ep_cli.get("url") or "").strip()
                        and not _cancelled()
                    ):
                        cli_url = str(ep_cli.get("url") or "").strip()
                        cli_key = str(ep_cli.get("api_key") or ep_cli.get("key") or "").strip() or cur_key
                        pid_alive_cli = bool(cli_state.get("pid_alive", False)) if isinstance(cli_state, dict) else False
                        is_ssh_cli_fn = getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_endpoint", None)
                        is_ssh_cli = bool(is_ssh_cli_fn(ep_cli, url=cli_url)) if callable(is_ssh_cli_fn) else False
                        ok_d3_tun, eff_cli_url, d3_tun_msg = self._ensure_colab_drama3_ssh_tunnel_if_needed(
                            url=cli_url,
                            endpoint=ep_cli,
                            colab_bin=cbin,
                            timeout_sec=min(16.0, max(4.0, deadline - time.monotonic())),
                            cancel_event=cancel_event,
                            force_restart=True,
                        )
                        if ok_d3_tun and eff_cli_url:
                            cli_url = eff_cli_url

                        def _try_rotate_drama3_cf_on_live_vm() -> str:
                            rem_cf = deadline - time.monotonic()
                            if rem_cf < 8.0 or _cancelled():
                                return ""
                            cf_fn_r = getattr(
                                _br_attr("colab_drama3_backend"),
                                "activate_drama3_cloudflared_fallback_on_colab_cli",
                                None,
                            )
                            if not callable(cf_fn_r):
                                return ""
                            port_fn_r = getattr(_br_attr("colab_s2pro_backend"), "extract_colab_ssh_remote_port", None)
                            rport_r = int(port_fn_r(ep_cli, url=cli_url, default_port=18090)) if callable(port_fn_r) else 18090
                            cf_r_kw = self._filter_supported_kwargs(
                                cf_fn_r,
                                {
                                    "remote_port": rport_r,
                                    "colab_bin": cbin,
                                    "timeout_sec": min(85.0, max(15.0, rem_cf - 2.0)),
                                    "force_restart": True,
                                    "cancel_event": cancel_event,
                                },
                            )
                            try:
                                ok_r, new_u, _msg_r = cf_fn_r(**cf_r_kw)
                                return str(new_u or "").strip() if (ok_r and new_u) else ""
                            except Exception:
                                return ""

                        # If SSH failed with proxy rejection (403/404/429/502) on an alive VM, rotate to cloudflared in-place!
                        if (not ok_d3_tun) and is_ssh_cli and pid_alive_cli:
                            is_rej_fn = getattr(_br_attr("colab_s2pro_backend"), "is_colab_ssh_proxy_rejected_error", None)
                            if (callable(is_rej_fn) and bool(is_rej_fn(d3_tun_msg))) or (not callable(is_rej_fn)):
                                rot_u = _try_rotate_drama3_cf_on_live_vm()
                                if rot_u:
                                    cli_url = rot_u
                                    ok_d3_tun = True

                        rem_ping = deadline - time.monotonic()
                        if ok_d3_tun and rem_ping > 1.0:
                            info = None
                            try:
                                info = self._probe_drama3_endpoint_health(
                                    url=cli_url,
                                    api_key=cli_key,
                                    timeout=max(2.0, min(6.0, rem_ping)),
                                    use_live_backend=False,
                                )
                            except Exception as exc:
                                last_err = str(exc)
                                last_auth = self._is_drama3_auth_exception(exc)
                                # If an HTTPS fallback tunnel died mid-recording (HTTP 530/network) while
                                # the VM server PID is still alive, rotate cloudflared in-place without GPU loss!
                                if (not last_auth) and pid_alive_cli and cli_url.lower().startswith("https://"):
                                    rot_u2 = _try_rotate_drama3_cf_on_live_vm()
                                    rem_ping2 = deadline - time.monotonic()
                                    if rot_u2 and rem_ping2 > 1.5 and not _cancelled():
                                        try:
                                            info = self._probe_drama3_endpoint_health(
                                                url=rot_u2,
                                                api_key=cli_key,
                                                timeout=max(2.0, min(6.0, rem_ping2)),
                                                use_live_backend=False,
                                            )
                                            cli_url = rot_u2
                                        except Exception as exc2:
                                            last_err = str(exc2)
                                            last_auth = self._is_drama3_auth_exception(exc2)
                            if info is not None:
                                det_gpu = self._clean_drama3_meta_str(info.get("gpu") or ep_cli.get("gpu") or "", 64)
                                self._persist_drama3_config(
                                    url=cli_url,
                                    api_key=cli_key,
                                    gpu_name=det_gpu if det_gpu else None,
                                    session_active=True,
                                    invalidate_backend=True,
                                )
                                self._colab_drama3_offline_warned = False
                                self._colab_drama3_last_cli_touch_mono = time.monotonic()
                                _clear_drama3_preserved_session(self)
                                st = self._drama3_status_from_health_info(info, url=cli_url)
                                self._set_drama3_status_cache(st)
                                return st

            # 3) Try Google Drive live_endpoint.json discovery within remaining timeout
            rem = deadline - time.monotonic()
            discover_fn = getattr(_br_attr("colab_drama3_backend"), "discover_colab_drama3_endpoint_from_drive", None)
            if rem > 2.0 and callable(discover_fn):
                folder_id = str((cfg.get("colab_drama3_drive_folder_id", "") if isinstance(cfg, dict) else "") or "").strip()
                try:
                    disc_kw = self._filter_supported_kwargs(
                        discover_fn,
                        {"drive_folder_id": folder_id, "timeout_sec": min(12.0, max(2.0, rem - 1.5))},
                    )
                    disc = discover_fn(**disc_kw)
                except Exception as exc:
                    disc = {}
                    last_err = last_err or str(exc)
                if isinstance(disc, dict) and str(disc.get("url") or "").strip() and not _cancelled():
                    drv_url = str(disc.get("url") or "").strip()
                    drv_key = str(disc.get("api_key") or disc.get("key") or "").strip() or cur_key
                    rem_ping = deadline - time.monotonic()
                    if rem_ping > 1.0:
                        try:
                            info = self._probe_drama3_endpoint_health(
                                url=drv_url,
                                api_key=drv_key,
                                timeout=max(2.0, min(6.0, rem_ping)),
                                use_live_backend=False,
                            )
                            det_gpu = self._clean_drama3_meta_str(info.get("gpu") or disc.get("gpu") or "", 64)
                            disc_folder_raw = str(disc.get("drive_folder_id") or "").strip()
                            clean_disc_folder = (
                                extract_google_drive_id(disc_folder_raw, kind="folder") if disc_folder_raw else ""
                            )
                            self._persist_drama3_config(
                                url=drv_url,
                                api_key=drv_key,
                                gpu_name=det_gpu if det_gpu else None,
                                drive_folder_id=clean_disc_folder if (clean_disc_folder and not folder_id) else None,
                                session_active=True,
                                invalidate_backend=True,
                            )
                            self._colab_drama3_offline_warned = False
                            _clear_drama3_preserved_session(self)
                            st = self._drama3_status_from_health_info(info, url=drv_url)
                            self._set_drama3_status_cache(st)
                            return st
                        except Exception as exc:
                            last_err = str(exc)
                            last_auth = self._is_drama3_auth_exception(exc)

            self._colab_drama3_offline_warned = True
            pres_rc_fail = _detect_drama3_preserved_fields(self, online=False)
            fail_msg = last_err or "Colab Drama 3 서버에 자동 재연결하지 못했습니다. 서버를 다시 연결한 뒤 이어서 생성해 주세요."
            st_fail = self._build_drama3_status_dict(
                configured=bool(cur_url),
                online=False,
                state="offline" if (cur_url or pres_rc_fail["session_preserved"]) else "unconfigured",
                url=cur_url,
                gpu=cur_gpu or pres_rc_fail["preserved_gpu_type"],
                vram_gb=pres_rc_fail["preserved_vram_gb"],
                message=fail_msg,
                auth_error=last_auth,
                error_kind=("auth" if last_auth else "tunnel"),
                **_preserved_status_kwargs(pres_rc_fail),
            )
            self._set_drama3_status_cache(st_fail)
            return st_fail

        if lock is not None:
            acquired = lock.acquire(timeout=min(5.0, budget))
            if not acquired:
                return self._build_drama3_status_dict(
                    configured=bool(cur_url),
                    online=False,
                    state="offline" if cur_url else "unconfigured",
                    url=cur_url,
                    gpu=cur_gpu,
                    message="다른 Drama 3 재연결 요청이 진행 중입니다.",
                )
            try:
                return _run()
            finally:
                lock.release()
        return _run()

    def shutdown_colab_drama3(self, *, unassign: bool = True, timeout: float = 15.0) -> dict[str, Any]:
        """
        Explicit user/post-recording/app-close remote shutdown for Colab Drama 3 (`POST /v1/admin/shutdown`).
        Updates cached offline state cleanly and NEVER affects S2-Pro.
        """
        if not self.is_drama3_available():
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unavailable",
                message="Drama 3 전용 확장 모듈을 사용할 수 없습니다.",
                ok=False,
            )
        backend = self._get_colab_drama3_backend()
        cfg = getattr(self, "cfg", None)
        cur_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
        cur_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()
        pres_meta = _get_drama3_preserved_session(self)
        pres_ep = str((pres_meta or {}).get("endpoint") or "").strip()
        pres_sess_id = str(
            (pres_meta or {}).get("session_id")
            or getattr(_br_attr("colab_drama3_backend"), "DRAMA3_COLAB_CLI_SESSION_NAME", "ba-drama3")
            or "ba-drama3"
        ).strip()

        def _clear_bg_preserved_state() -> None:
            _clear_drama3_preserved_session(self)
            bg_lock = getattr(self, "_drama3_bg_lock", None)
            bg_state = getattr(self, "_drama3_bg_state", None)
            if isinstance(bg_state, dict):
                try:
                    if bg_lock is not None:
                        with bg_lock:
                            if not bg_state.get("running"):
                                bg_state["gpu_allocated"] = False
                                bg_state.update(_PRESERVED_GPU_FIELDS_EMPTY)
                    elif not bg_state.get("running"):
                        bg_state["gpu_allocated"] = False
                        bg_state.update(_PRESERVED_GPU_FIELDS_EMPTY)
                except Exception:
                    pass

        def _try_direct_endpoint_unassign(cbin_arg: str | None, timeout_arg: float) -> tuple[bool, str]:
            if not pres_ep:
                return False, ""
            unassign_fn = getattr(_br_attr("colab_drama3_backend"), "unassign_drama3_colab_cli_endpoint", None)
            if not callable(unassign_fn):
                unassign_fn = getattr(_br_attr("colab_s2pro_backend"), "unassign_colab_cli_endpoint", None)
            if not callable(unassign_fn):
                return False, ""
            try:
                return unassign_fn(pres_ep, colab_bin=cbin_arg, timeout_sec=max(4.0, float(timeout_arg)))
            except Exception:
                return False, ""

        if backend is None or not cur_url:
            if unassign:
                has_cli_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
                stop_cli_fn = getattr(_br_attr("colab_drama3_backend"), "stop_colab_cli_drama3_session", None)
                resolve_cli_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
                has_local_cli = bool(callable(has_cli_fn) and has_cli_fn())
                cbin = resolve_cli_fn() if callable(resolve_cli_fn) else None
                ok_cli = False
                msg_cli = ""
                if (has_local_cli or pres_meta is not None) and callable(stop_cli_fn):
                    try:
                        stop_kw = self._filter_supported_kwargs(
                            stop_cli_fn,
                            {"session_name": pres_sess_id, "colab_bin": cbin, "timeout_sec": max(4.0, float(timeout))},
                        )
                        ok_cli, msg_cli = stop_cli_fn(**stop_kw)
                    except Exception:
                        ok_cli, msg_cli = False, ""
                if (not ok_cli) and pres_ep:
                    ok_cli, msg_cli = _try_direct_endpoint_unassign(cbin, float(timeout))
                if ok_cli:
                    stop_d3_ssh_0 = getattr(_br_attr("colab_drama3_backend"), "stop_drama3_colab_ssh_tunnel", None)
                    if callable(stop_d3_ssh_0):
                        try:
                            stop_d3_ssh_0()
                        except Exception:
                            pass
                    self._colab_drama3_offline_warned = True
                    _clear_bg_preserved_state()
                    self._mark_colab_drama3_session_active(False)
                    st_cli = self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=msg_cli or "Colab Drama 3 CLI 세션을 종료하고 GPU를 반납했습니다.",
                        ok=True,
                    )
                    st_cli["unassign"] = True
                    self._set_drama3_status_cache(st_cli)
                    return st_cli
                if pres_meta is not None:
                    pres_rem = _detect_drama3_preserved_fields(self, online=False)
                    st_pres_err = self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline",
                        url=cur_url,
                        gpu=cur_gpu or pres_rem["preserved_gpu_type"],
                        vram_gb=pres_rem["preserved_vram_gb"],
                        message=msg_cli or "보존된 Colab Drama 3 GPU 반납에 실패했습니다. 잠시 후 다시 시도해 주세요.",
                        error_kind="shutdown_failed",
                        ok=False,
                        **_preserved_status_kwargs(pres_rem),
                    )
                    self._set_drama3_status_cache(st_pres_err)
                    return st_pres_err
            return self._build_drama3_status_dict(
                configured=False,
                online=False,
                state="unconfigured",
                url=cur_url,
                message="종료할 Colab Drama 3 서버가 설정되어 있지 않습니다.",
                ok=False,
            )

        req_timeout = max(2.0, float(timeout))
        http_err: Exception | None = None
        resp: Any = None
        try:
            sd_fn = getattr(backend, "remote_shutdown", None)
            if not callable(sd_fn):
                raise RuntimeError("Colab Drama 3 원격 종료 인터페이스를 찾을 수 없습니다.")
            sd_kw = self._filter_supported_kwargs(sd_fn, {"unassign": bool(unassign), "timeout": req_timeout})
            resp = sd_fn(**sd_kw)
        except Exception as exc:
            http_err = exc

        # Always stop local `ba-drama3` CLI session (or direct preserved endpoint) when unassign=True
        # so Colab GPU is 100% released even if the HTTP tunnel died or `sessions.json` was pruned.
        cli_stopped = False
        cli_msg = ""
        if unassign:
            resolve_cli_fn = getattr(_br_attr("colab_drama3_backend"), "resolve_drama3_colab_cli_bin", None)
            cbin_sd = resolve_cli_fn() if callable(resolve_cli_fn) else None
            stop_local_fn = getattr(backend, "stop_local_cli_session_if_present", None)
            try:
                if callable(stop_local_fn):
                    cli_stopped, cli_msg = stop_local_fn(timeout_sec=max(4.0, req_timeout))
                else:
                    has_cli_fn = getattr(_br_attr("colab_drama3_backend"), "has_local_drama3_cli_session", None)
                    stop_cli_fn = getattr(_br_attr("colab_drama3_backend"), "stop_colab_cli_drama3_session", None)
                    if callable(stop_cli_fn) and ((callable(has_cli_fn) and bool(has_cli_fn())) or pres_meta is not None):
                        stop_kw2 = self._filter_supported_kwargs(
                            stop_cli_fn,
                            {"session_name": pres_sess_id, "colab_bin": cbin_sd, "timeout_sec": max(4.0, req_timeout)},
                        )
                        cli_stopped, cli_msg = stop_cli_fn(**stop_kw2)
            except Exception:
                cli_stopped = False
            if (not cli_stopped) and pres_ep:
                cli_stopped, cli_msg = _try_direct_endpoint_unassign(cbin_sd, req_timeout)

        if http_err is not None and not cli_stopped:
            is_auth = self._is_drama3_auth_exception(http_err)
            err_kind = str(getattr(http_err, "error_kind", "") or "").strip().lower()
            if (not is_auth) and err_kind == "auth":
                err_kind = ""
            if unassign and (not is_auth) and err_kind in ("tunnel_offline", "dns_error", "connect_error") and pres_meta is None:
                self._colab_drama3_offline_warned = True
                self._mark_colab_drama3_session_active(False)
            pres_sd_err = _detect_drama3_preserved_fields(self, online=False)
            st_err = self._build_drama3_status_dict(
                configured=True,
                online=False,
                state="offline",
                url=cur_url,
                gpu=cur_gpu or pres_sd_err["preserved_gpu_type"],
                vram_gb=pres_sd_err["preserved_vram_gb"],
                message=str(http_err) or "Colab Drama 3 원격 GPU 반납 요청에 실패했습니다.",
                auth_error=is_auth,
                error_kind=("auth" if is_auth else (err_kind or "offline")),
                ok=False,
                **_preserved_status_kwargs(pres_sd_err),
            )
            self._set_drama3_status_cache(st_err)
            return st_err

        stop_d3_ssh = getattr(_br_attr("colab_drama3_backend"), "stop_drama3_colab_ssh_tunnel", None)
        if callable(stop_d3_ssh):
            try:
                stop_d3_ssh()
            except Exception:
                pass
        self._colab_drama3_offline_warned = True
        _clear_bg_preserved_state()
        self._mark_colab_drama3_session_active(False)
        msg = (
            str(resp.get("message") or "").strip()
            if isinstance(resp, dict)
            else ""
        ) or (
            cli_msg
            if cli_stopped and cli_msg
            else ("Colab Drama 3 서버 종료 및 GPU 반납을 완료했습니다." if unassign else "Colab Drama 3 서버를 종료했습니다.")
        )
        st_off = self._build_drama3_status_dict(
            configured=True,
            online=False,
            state="offline",
            url=cur_url,
            gpu=cur_gpu,
            message=msg,
            auth_error=False,
            ok=True,
        )
        st_off["unassign"] = bool(unassign)
        self._set_drama3_status_cache(st_off)
        try:
            self.log(f"🛑 [Colab Drama 3] {st_off['message']}")
        except Exception:
            pass
        return st_off

    @staticmethod
    def _resolve_drama3_sampling_params(
        reading_style: str = "auto",
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
    ) -> tuple[float, float, float]:
        style = str(reading_style or "auto").strip().lower()
        defaults_by_style: dict[str, tuple[float, float, float]] = {
            "auto": (0.75, 0.80, 1.0),
            "calm": (0.70, 0.76, 1.0),
            "bright": (0.78, 0.83, 1.0),
            "gentle": (0.69, 0.75, 1.0),
        }
        d_temp, d_top_p, d_rep = defaults_by_style.get(style, (0.75, 0.80, 1.0))

        def _pick(val: float | None, fallback: float, lo: float, hi: float) -> float:
            if val is None:
                return fallback
            try:
                f = float(val)
                if not math.isfinite(f):
                    return fallback
                return round(max(lo, min(hi, f)), 3)
            except (TypeError, ValueError):
                return fallback

        # Drama 3 on SGLang-Omni strictly enforces repetition_penalty == 1.0.
        _ = repetition_penalty
        return (
            _pick(temperature, d_temp, 0.1, 1.2),
            _pick(top_p, d_top_p, 0.1, 1.0),
            d_rep,
        )

    _DRAMA3_REF_BUNDLE_CACHE_MAX = 16

    def _clear_drama3_ref_bundle_cache(self) -> None:
        lock = getattr(self, "_drama3_ref_bundle_cache_lock", None)
        cache = getattr(self, "_drama3_ref_bundle_cache", None)
        meta_cache = getattr(self, "_drama3_ref_meta_by_id", None)
        if not isinstance(cache, dict):
            return
        if lock is not None:
            with lock:
                cache.clear()
                if isinstance(meta_cache, dict):
                    meta_cache.clear()
        else:
            cache.clear()
            if isinstance(meta_cache, dict):
                meta_cache.clear()

    def _build_drama3_char_ref_entry(
        self,
        char_data: dict[str, Any],
        *,
        reply_lang: str,
        speaker_count: int,
    ) -> tuple[str, list[tuple[bytes, str]]]:
        target_char = dict(char_data) if isinstance(char_data, dict) and char_data else dict(self.current_char)
        cid = str(target_char.get("id") or self.current_char_id or "").strip()
        if not cid:
            d3_err_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3Error", RuntimeError)
            raise d3_err_cls("Drama 3 합성에 필요한 캐릭터 ID를 확인할 수 없습니다.")
        cfg = getattr(self, "cfg", None)
        steam_dir = str((cfg.get("steam_game_dir", "") if isinstance(cfg, dict) else "") or "").strip()
        norm_lang = "ko" if str(reply_lang or "ja").strip().lower() in ("ko", "kr", "korean") else "ja"
        norm_spk = int(max(1, speaker_count))
        cache_key = (cid, norm_lang, norm_spk, steam_dir)

        cache = getattr(self, "_drama3_ref_bundle_cache", None)
        lock = getattr(self, "_drama3_ref_bundle_cache_lock", None)
        if isinstance(cache, dict):
            if lock is not None:
                with lock:
                    cached = cache.pop(cache_key, None)
                    if cached is not None:
                        cache[cache_key] = cached
                        return cached[0], list(cached[1])
            else:
                cached = cache.pop(cache_key, None)
                if cached is not None:
                    cache[cache_key] = cached
                    return cached[0], list(cached[1])

        bundle_fn = getattr(_br_attr("colab_drama3_backend"), "build_drama3_reference_bundle", None)
        if not callable(bundle_fn):
            raise RuntimeError("build_drama3_reference_bundle 함수를 찾을 수 없습니다.")
        bundle_kw = self._filter_supported_kwargs(
            bundle_fn,
            {
                "char_data": target_char,
                "steam_game_dir": steam_dir,
                "speaker_count": norm_spk,
            },
        )
        res = bundle_fn(cid, reply_lang, **bundle_kw)
        if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], dict):
            clips, meta = res[0], res[1]
        else:
            clips, meta = res, {}

        ref_id = str((meta or {}).get("reference_id") or "").strip()
        if not ref_id:
            make_id_fn = getattr(_br_attr("colab_drama3_backend"), "make_drama3_reference_id", None)
            eff_meta_lang = str((meta or {}).get("lang") or reply_lang)
            if callable(make_id_fn):
                ref_id = str(make_id_fn(cid, eff_meta_lang, speaker_count=norm_spk))
            else:
                norm_l = "KR" if str(eff_meta_lang).lower() in ("ko", "kr") else "JP"
                ref_id = f"ba_d3_{cid}_{norm_l}" + ("_solo" if norm_spk <= 1 else f"_m{norm_spk}")

        clips_list = list(clips or [])
        meta_cache = getattr(self, "_drama3_ref_meta_by_id", None)
        if clips_list and isinstance(cache, dict):
            max_entries = max(1, int(getattr(self, "_DRAMA3_REF_BUNDLE_CACHE_MAX", 16)))
            if lock is not None:
                with lock:
                    cache.pop(cache_key, None)
                    while len(cache) >= max_entries:
                        cache.pop(next(iter(cache)), None)
                    cache[cache_key] = (ref_id, clips_list)
                    if isinstance(meta_cache, dict) and isinstance(meta, dict) and meta:
                        meta_cache[ref_id] = dict(meta)
            else:
                cache.pop(cache_key, None)
                while len(cache) >= max_entries:
                    cache.pop(next(iter(cache)), None)
                cache[cache_key] = (ref_id, clips_list)
                if isinstance(meta_cache, dict) and isinstance(meta, dict) and meta:
                    meta_cache[ref_id] = dict(meta)
        elif isinstance(meta_cache, dict) and isinstance(meta, dict) and meta:
            meta_cache[ref_id] = dict(meta)

        return ref_id, list(clips_list)

    def synthesize_drama3_chunk_pcm(
        self,
        text: str,
        *,
        char_data: dict[str, Any],
        reply_lang: str = "ko",
        reading_style: str = "auto",
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bytes, int]:
        """
        Studio-only single-speaker Colab Drama 3 synthesis returning `(pcm16_mono_bytes, sample_rate)`.
        Builds & caches a Drama 3 solo reference bundle (`speaker_count=1`), preserves rich Drama 3
        stage directions and paired word tags via `prepare_drama3_tts_text`, defaults to `streaming=True`
        (Cloudflare anti-524 protection), and NEVER falls back to S2-Pro or Fish Audio!
        """
        if not self.is_drama3_available():
            raise RuntimeError("Drama 3 전용 확장 모듈을 사용할 수 없습니다.")
        backend = self._get_colab_drama3_backend()
        unavail_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3UnavailableError", RuntimeError)
        if backend is None or not bool(getattr(backend, "is_configured", lambda: False)()):
            raise unavail_cls("Colab Drama 3 서버가 설정되어 있지 않습니다. 스튜디오 상단 Drama 3 바에서 서버를 연결해 주세요.")

        if cancel_event is not None and cancel_event.is_set():
            return b"", FISH_PCM_SR

        prep_fn = getattr(_br_attr("colab_drama3_backend"), "prepare_drama3_tts_text", None)
        if callable(prep_fn):
            prep_kw = self._filter_supported_kwargs(prep_fn, {"multi_speaker": False})
            prepared_text = str(prep_fn(str(text or ""), **prep_kw) or "").strip()
        else:
            prepared_text = str(text or "").strip()
        if not prepared_text:
            return b"", FISH_PCM_SR

        strip_fn = getattr(_br_attr("colab_drama3_backend"), "strip_drama3_markup", None)
        spoken_probe = str(strip_fn(prepared_text) if callable(strip_fn) else prepared_text).strip()
        eff_lang = self._resolve_reading_language(spoken_probe or prepared_text, reply_lang)

        target_char = dict(char_data) if isinstance(char_data, dict) and char_data else dict(self.current_char)
        ref_id, clips = self._build_drama3_char_ref_entry(
            target_char,
            reply_lang=eff_lang,
            speaker_count=1,
        )

        if cancel_event is not None and cancel_event.is_set():
            return b"", FISH_PCM_SR

        eff_temp, eff_top_p, eff_rep = self._resolve_drama3_sampling_params(
            reading_style,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        synth_fn = getattr(backend, "synthesize_single_pcm", None)
        if not callable(synth_fn):
            raise unavail_cls("Colab Drama 3 단일 화자 합성 인터페이스를 찾을 수 없습니다.")

        meta_cache = getattr(self, "_drama3_ref_meta_by_id", None)
        ref_meta = dict(meta_cache.get(ref_id) or {}) if isinstance(meta_cache, dict) else {}
        synth_kw = self._filter_supported_kwargs(
            synth_fn,
            {
                "reference_id": ref_id,
                "clips": clips,
                "ref_meta": ref_meta or None,
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "repetition_penalty": eff_rep,
                "streaming": bool(streaming),
                "cancel_event": cancel_event,
                "prepare_text": False,
            },
        )
        self._mark_colab_drama3_session_active(True)
        try:
            pcm_bytes, sr = synth_fn(prepared_text, **synth_kw)
        except Exception as exc:
            is_auth = self._is_drama3_auth_exception(exc)
            exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
            if (not is_auth) and exc_kind == "auth":
                exc_kind = ""
            is_timeout = exc_kind == "timeout"
            unavail_types = tuple(
                t
                for t in (
                    getattr(_br_attr("colab_drama3_backend"), "ColabDrama3UnavailableError", None),
                    getattr(_br_attr("colab_drama3_backend"), "ColabDrama3AuthError", None),
                )
                if isinstance(t, type)
            )
            if (not is_timeout) and (is_auth or (unavail_types and isinstance(exc, unavail_types))):
                self._colab_drama3_offline_warned = True
                cfg = getattr(self, "cfg", None)
                cur_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
                cur_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()
                self._set_drama3_status_cache(
                    self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=str(exc),
                        auth_error=is_auth,
                        error_kind=("auth" if is_auth else (exc_kind or "offline")),
                    )
                )
            raise

        self._colab_drama3_offline_warned = False
        return bytes(pcm_bytes or b""), int(sr or FISH_PCM_SR)

    def synthesize_drama3_multispk_scene_pcm(
        self,
        scene_text: str,
        *,
        speaker_chars: Sequence[dict[str, Any]],
        reply_lang: str = "ko",
        reading_style: str = "auto",
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bytes, int]:
        """
        Studio-only native multi-speaker Colab Drama 3 scene synthesis (`<|speaker:0|>...<|speaker:1|>...`)
        returning `(pcm16_mono_bytes, sample_rate)`.
        Builds per-speaker reference bundles (`speaker_count=len(speaker_chars)`), prepares scene text
        via `prepare_drama3_tts_text`, defaults to `streaming=True`, and NEVER falls back to S2-Pro or Fish Audio!
        """
        if not self.is_drama3_available():
            raise RuntimeError("Drama 3 전용 확장 모듈을 사용할 수 없습니다.")
        backend = self._get_colab_drama3_backend()
        unavail_cls = getattr(_br_attr("colab_drama3_backend"), "ColabDrama3UnavailableError", RuntimeError)
        if backend is None or not bool(getattr(backend, "is_configured", lambda: False)()):
            raise unavail_cls("Colab Drama 3 서버가 설정되어 있지 않습니다. 스튜디오 상단 Drama 3 바에서 서버를 연결해 주세요.")

        if cancel_event is not None and cancel_event.is_set():
            return b"", FISH_PCM_SR

        chars_list = [dict(c) for c in (speaker_chars or ()) if isinstance(c, dict)]
        if not chars_list:
            raise ValueError("다중 화자 Drama 3 장면에 필요한 speaker_chars가 비어 있습니다.")

        prep_fn = getattr(_br_attr("colab_drama3_backend"), "prepare_drama3_tts_text", None)
        if callable(prep_fn):
            prep_kw = self._filter_supported_kwargs(prep_fn, {"multi_speaker": True})
            prepared_scene = str(prep_fn(str(scene_text or ""), **prep_kw) or "").strip()
        else:
            prepared_scene = str(scene_text or "").strip()
        if not prepared_scene:
            return b"", FISH_PCM_SR

        strip_fn = getattr(_br_attr("colab_drama3_backend"), "strip_drama3_markup", None)
        spoken_probe = str(strip_fn(prepared_scene) if callable(strip_fn) else prepared_scene).strip()
        eff_lang = self._resolve_reading_language(spoken_probe or prepared_scene, reply_lang)

        speaker_count = len(chars_list)
        speaker_refs: list[dict[str, Any]] = []
        for idx, char_item in enumerate(chars_list):
            if cancel_event is not None and cancel_event.is_set():
                return b"", FISH_PCM_SR
            ref_id, clips = self._build_drama3_char_ref_entry(
                char_item,
                reply_lang=eff_lang,
                speaker_count=speaker_count,
            )
            meta_cache = getattr(self, "_drama3_ref_meta_by_id", None)
            ref_meta = dict(meta_cache.get(ref_id) or {}) if isinstance(meta_cache, dict) else {}
            entry_obj: dict[str, Any] = {
                "speaker_id": idx,
                "reference_id": ref_id,
                "clips": clips,
            }
            if ref_meta:
                entry_obj["ref_meta"] = ref_meta
            speaker_refs.append(entry_obj)

        if cancel_event is not None and cancel_event.is_set():
            return b"", FISH_PCM_SR

        eff_temp, eff_top_p, eff_rep = self._resolve_drama3_sampling_params(
            reading_style,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        synth_fn = getattr(backend, "synthesize_multispk_scene_pcm", None)
        if not callable(synth_fn):
            raise unavail_cls("Colab Drama 3 다중 화자 합성 인터페이스를 찾을 수 없습니다.")

        synth_kw = self._filter_supported_kwargs(
            synth_fn,
            {
                "speaker_refs": speaker_refs,
                "temperature": eff_temp,
                "top_p": eff_top_p,
                "repetition_penalty": eff_rep,
                "streaming": bool(streaming),
                "cancel_event": cancel_event,
                "prepare_text": False,
            },
        )
        self._mark_colab_drama3_session_active(True)
        try:
            pcm_bytes, sr = synth_fn(prepared_scene, **synth_kw)
        except Exception as exc:
            is_auth = self._is_drama3_auth_exception(exc)
            exc_kind = str(getattr(exc, "error_kind", "") or "").strip().lower()
            if (not is_auth) and exc_kind == "auth":
                exc_kind = ""
            is_timeout = exc_kind == "timeout"
            unavail_types = tuple(
                t
                for t in (
                    getattr(_br_attr("colab_drama3_backend"), "ColabDrama3UnavailableError", None),
                    getattr(_br_attr("colab_drama3_backend"), "ColabDrama3AuthError", None),
                )
                if isinstance(t, type)
            )
            if (not is_timeout) and (is_auth or (unavail_types and isinstance(exc, unavail_types))):
                self._colab_drama3_offline_warned = True
                cfg = getattr(self, "cfg", None)
                cur_url = str((cfg.get("colab_drama3_url", "") if isinstance(cfg, dict) else "") or "").strip()
                cur_gpu = str((cfg.get("colab_drama3_gpu_name", "") if isinstance(cfg, dict) else "") or "").strip()
                self._set_drama3_status_cache(
                    self._build_drama3_status_dict(
                        configured=bool(cur_url),
                        online=False,
                        state="offline",
                        url=cur_url,
                        gpu=cur_gpu,
                        message=str(exc),
                        auth_error=is_auth,
                        error_kind=("auth" if is_auth else (exc_kind or "offline")),
                    )
                )
            raise

        self._colab_drama3_offline_warned = False
        return bytes(pcm_bytes or b""), int(sr or FISH_PCM_SR)

