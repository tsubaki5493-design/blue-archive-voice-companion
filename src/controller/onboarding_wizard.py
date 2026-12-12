"""
Public Release Mandatory 2-Step Onboarding Wizard
-------------------------------------------------
Activated ONLY in public release builds (`is_public_release_mode() == True`) for
first-time users who have not yet completed both required account setups:
  Step 1 / 2: AI Account Setup (Gemini Chrome web login by default, with optional
              Claude/ChatGPT or Official API key switcher)
  Step 2 / 2: Fish Audio API Key Issuance & Live Verification (`GET /model?self=true`)

Original developer workspaces (`colab_s2pro_backend.py` / `colab_drama3_backend.py`
present) never trigger this wizard. Existing public-release users upgrading with an
already configured AI session/key and Fish API key also bypass the wizard smoothly.
"""

from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
import urllib.error
import urllib.request
import webbrowser
from copy import deepcopy
from pathlib import Path
from tkinter import messagebox
from typing import Any, Callable

from src.utils.app_paths import (
    get_browser_profile_dir,
    redact_secrets,
    save_user_config,
)

FISH_API_KEYS_URL = "https://fish.audio/app/api-keys/"
FISH_AUTH_CHECK_URL = "https://api.fish.audio/model?self=true&page_size=1"

_AI_PROVIDER_API_KEY_FIELDS: dict[str, str] = {
    "gemini": "gemini_api_key",
    "claude": "claude_api_key",
    "chatgpt": "openai_api_key",
}
_AI_PROVIDER_WEB_MODELS_FIELDS: dict[str, str] = {
    "gemini": "web_models",
    "claude": "claude_web_models",
    "chatgpt": "chatgpt_web_models",
}
_AI_PROVIDER_DISPLAY: dict[str, str] = {
    "gemini": "Gemini (Google)",
    "claude": "Claude (Anthropic)",
    "chatgpt": "ChatGPT (OpenAI)",
}
_AI_PROVIDER_API_KEY_URLS: dict[str, str] = {
    "gemini": "https://aistudio.google.com/apikey",
    "claude": "https://console.anthropic.com/settings/keys",
    "chatgpt": "https://platform.openai.com/api-keys",
}
_SAFE_ASCII_KEY_RE = re.compile(r"^[\x21-\x7e]{8,512}$")


def _norm_provider(raw: Any) -> str:
    s = str(raw or "gemini").strip().lower()
    if s in ("claude", "anthropic"):
        return "claude"
    if s in ("chatgpt", "openai", "gpt"):
        return "chatgpt"
    return "gemini"


def is_ai_step_ready(
    cfg: dict[str, Any],
    *,
    browser_profile_dir: Path | None = None,
    allow_legacy_profile_cookie: bool = False,
) -> bool:
    """
    Return True if Step 1 (AI account or official API key) is already ready.

    `allow_legacy_profile_cookie=True` is used ONLY when checking whether an
    existing public-release user upgrading from an earlier version (who already
    has a Fish Audio API key) also already has a populated BrowserProfile.
    For brand-new users without a Fish key, merely opening Chrome creates an
    anonymous `Cookies` file before login finishes, so we require either
    `onboarding_ai_verified=True` or synced account `web_models`.
    """
    if not isinstance(cfg, dict):
        return False
    provider = _norm_provider(cfg.get("ai_provider", "gemini"))
    backend = str(cfg.get("gemini_backend", "browser") or "browser").strip().lower()
    if backend == "api":
        key_field = _AI_PROVIDER_API_KEY_FIELDS.get(provider, "gemini_api_key")
        return bool(str(cfg.get(key_field, "") or "").strip())

    if bool(cfg.get("onboarding_ai_verified", False)):
        return True

    wm_field = _AI_PROVIDER_WEB_MODELS_FIELDS.get(provider, "web_models")
    wm = cfg.get(wm_field)
    if isinstance(wm, list) and len(wm) > 0:
        return True

    if allow_legacy_profile_cookie:
        prof_dir = browser_profile_dir
        if prof_dir is None:
            try:
                prof_dir = get_browser_profile_dir()
            except Exception:
                prof_dir = None

        if prof_dir is not None:
            default_dir = prof_dir / "Default"
            if default_dir.is_dir():
                if (default_dir / "Network" / "Cookies").is_file() or (default_dir / "Cookies").is_file():
                    return True
    return False


def is_fish_step_ready(cfg: dict[str, Any]) -> bool:
    """Return True if Step 2 (Fish Audio API key or OAuth credentials) is configured."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("fish_api_key", "") or "").strip():
        return True
    if bool(cfg.get("fish_mcp_oauth_data")):
        return True
    return False


def resolve_public_onboarding_step(
    cfg: dict[str, Any],
    *,
    is_public_release: bool,
    browser_profile_dir: Path | None = None,
) -> int:
    """
    Determine which onboarding step to show on startup:
      - `0`: No onboarding required (either not public release, or both steps are already ready).
      - `1`: Start at Step 1 (AI account / API key setup).
      - `2`: Resume at Step 2 (AI step is ready, Fish Audio API key still missing).
    """
    if not is_public_release:
        return 0

    fish_ok = is_fish_step_ready(cfg)
    ai_ok = is_ai_step_ready(
        cfg,
        browser_profile_dir=browser_profile_dir,
        allow_legacy_profile_cookie=fish_ok,
    )

    if bool(cfg.get("onboarding_completed", False)) and fish_ok:
        return 0
    if ai_ok and fish_ok:
        return 0
    if ai_ok and not fish_ok:
        return 2
    return 1


def verify_fish_api_key_live(api_key: str, *, timeout: float = 12.0) -> tuple[bool, str]:
    """
    Validate a Fish Audio API key against `GET https://api.fish.audio/model?self=true&page_size=1`.
    Returns `(True, "OK")` when accepted (`HTTP 200`), or `(False, korean_reason)` otherwise.
    Never logs or returns the raw API key.
    """
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return False, "Fish Audio API 키를 입력해 주세요."
    if not _SAFE_ASCII_KEY_RE.fullmatch(clean_key):
        return False, "API 키 형식이 올바르지 않습니다. 영문·숫자·기호만 포함된 키를 공백 없이 붙여넣어 주세요."

    req = urllib.request.Request(
        FISH_AUTH_CHECK_URL,
        headers={
            "Authorization": f"Bearer {clean_key}",
            "User-Agent": "VoiceCompanionOnboarding/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(3.0, float(timeout))) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            if status == 200:
                return True, "OK"
            return False, f"Fish Audio 인증 확인 실패 (HTTP {status})"
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 0) or 0)
        if code in (401, 403):
            return False, "유효하지 않거나 만료된 Fish Audio API 키입니다. 키 발급 페이지에서 새 키를 복사해 붙여넣어 주세요."
        if code == 429:
            return False, "요청이 너무 많습니다(HTTP 429). 잠시 후 다시 시도해 주세요."
        return False, f"Fish Audio 서버 응답 오류 (HTTP {code})"
    except urllib.error.URLError as exc:
        reason = redact_secrets(str(getattr(exc, "reason", exc)), extra_secrets=(clean_key,))
        return False, f"네트워크 연결에 실패했습니다. 인터넷 연결을 확인해 주세요. ({reason[:120]})"
    except Exception as exc:
        safe_err = redact_secrets(str(exc), extra_secrets=(clean_key,))
        return False, f"API 키 검증 중 오류가 발생했습니다: {safe_err[:120]}"


def verify_ai_api_key_live(provider: str, api_key: str, *, timeout: float = 12.0) -> tuple[bool, str, list[str]]:
    """
    Verify an official Gemini / Claude / OpenAI API key using existing backend model-list APIs.
    Returns `(ok, message, models)`.
    """
    prov = _norm_provider(provider)
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return False, f"{_AI_PROVIDER_DISPLAY[prov]} API 키를 입력해 주세요.", []
    if not _SAFE_ASCII_KEY_RE.fullmatch(clean_key):
        return False, "API 키 형식이 올바르지 않습니다. 공백이나 줄바꿈 없이 키만 붙여넣어 주세요.", []

    try:
        from src.controller.llm_api_backends import (
            OfficialClaudeApiBackend,
            OfficialGeminiApiBackend,
            OfficialOpenAIApiBackend,
        )

        if prov == "claude":
            backend_obj: Any = OfficialClaudeApiBackend()
        elif prov == "chatgpt":
            backend_obj = OfficialOpenAIApiBackend()
        else:
            backend_obj = OfficialGeminiApiBackend()
        try:
            models = backend_obj.list_generate_models(clean_key, timeout_sec=max(3.0, float(timeout)))
        finally:
            close_fn = getattr(backend_obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if isinstance(models, list) and len(models) > 0:
            return True, f"확인 완료 ({len(models)}개 모델 사용 가능)", models
        return False, "API 키는 응답했지만 사용 가능한 모델 목록을 찾지 못했습니다.", []
    except Exception as exc:
        status = getattr(exc, "http_status", None)
        is_auth = bool(getattr(exc, "is_auth_error", False))
        if is_auth or status in (401, 403):
            return False, f"유효하지 않은 {_AI_PROVIDER_DISPLAY[prov]} API 키입니다. 다시 확인해 주세요.", []
        safe_err = redact_secrets(str(exc), extra_secrets=(clean_key,))
        return False, f"API 키 검증 실패: {safe_err[:150]}", []


class PublicOnboardingWizard(tk.Toplevel):
    """
    Modal 2-step first-run onboarding wizard for public release builds:
      Step 1: AI account login (Gemini Chrome web login by default, or Claude/ChatGPT/API)
      Step 2: Fish Audio API key issuance & live validation
    """

    def __init__(
        self,
        parent: tk.Misc,
        cfg: dict[str, Any],
        *,
        app: Any = None,
        start_step: int = 1,
        on_completed: Callable[[dict[str, Any]], None] | None = None,
        on_abort_exit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.app = app
        self.cfg: dict[str, Any] = deepcopy(dict(cfg)) if isinstance(cfg, dict) else {}
        self.on_completed = on_completed
        self.on_abort_exit = on_abort_exit

        self._destroyed = False
        self._completed = False
        self._busy = False
        self._step = 2 if int(start_step) == 2 else 1
        self._step1_verified = bool(self._step == 2 or is_ai_step_ready(self.cfg))
        self._browser_login_opened = False
        self._alt_expanded = False
        self._fish_key_visible = False
        self._ai_key_visible = False

        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._ui_pump_after_id: str | None = None

        self._provider_var = tk.StringVar(value=_norm_provider(self.cfg.get("ai_provider", "gemini")))
        self._backend_var = tk.StringVar(
            value="api" if str(self.cfg.get("gemini_backend", "browser")).strip().lower() == "api" else "browser"
        )
        self._ai_key_var = tk.StringVar(value=self._read_cfg_ai_key(self._provider_var.get()))
        self._fish_key_var = tk.StringVar(value=str(self.cfg.get("fish_api_key", "") or "").strip())

        self.title("🚀 MomoTalk Live 초기 설정 마법사 (필수 2단계)")
        self.configure(bg="#F8FAFC")
        self.resizable(True, True)
        self.minsize(600, 520)
        self.transient(parent)

        self._start_ui_pump()
        self._build_ui()
        if self._step1_verified:
            self._set_s1_status(
                "✅ 1단계 AI 연동이 이미 완료되어 있습니다. 다른 계정으로 바꾸려면 아래 버튼을 눌러 다시 연동하세요.",
                "#DCFCE7",
                "#166534",
            )
        self._center_window(640, 580)
        self.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        self._render_step()
        try:
            self.grab_set()
            self.focus_force()
            self.lift()
        except Exception:
            pass

    # ------------------------------------------------------------------ UI pump
    def _start_ui_pump(self) -> None:
        def _pump() -> None:
            if self._destroyed:
                return
            try:
                while True:
                    fn = self._ui_queue.get_nowait()
                    if self._destroyed:
                        return
                    try:
                        fn()
                    except Exception:
                        pass
            except queue.Empty:
                pass
            if not self._destroyed:
                try:
                    self._ui_pump_after_id = self.after(40, _pump)
                except Exception:
                    pass

        try:
            self._ui_pump_after_id = self.after(40, _pump)
        except Exception:
            pass

    def _dispatch_ui(self, fn: Callable[[], None]) -> None:
        if not self._destroyed:
            self._ui_queue.put(fn)

    def _center_window(self, w: int, h: int) -> None:
        try:
            self.update_idletasks()
            sw = self.winfo_screenwidth()
            sh = self.winfo_screenheight()
            x = max(20, (sw - w) // 2)
            y = max(20, (sh - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            try:
                self.geometry(f"{w}x{h}")
            except Exception:
                pass

    def _read_cfg_ai_key(self, provider: str) -> str:
        field = _AI_PROVIDER_API_KEY_FIELDS.get(_norm_provider(provider), "gemini_api_key")
        return str(self.cfg.get(field, "") or "").strip()

    def _open_url_safe(self, url: str) -> None:
        if not url.startswith("https://"):
            return
        try:
            webbrowser.open(url, new=2)
        except Exception:
            pass

    def _paste_to_var(self, target_var: tk.StringVar) -> None:
        try:
            txt = str(self.clipboard_get() or "").strip()
        except Exception:
            txt = ""
        if txt:
            target_var.set(txt)

    # ------------------------------------------------------------------ Layout
    def _build_ui(self) -> None:
        # Top pink MomoTalk header
        hdr = tk.Frame(self, bg="#FB7390", padx=20, pady=14)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="🚀 MomoTalk Live 처음 시작하기",
            bg="#FB7390",
            fg="#FFFFFF",
            font=("Malgun Gothic", 13, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            hdr,
            text="아래 2단계 계정 연동을 순서대로 마치면 바로 학생들과 음성 대화·낭독·풀더빙을 시작할 수 있습니다.",
            bg="#FB7390",
            fg="#FFF1F4",
            font=("Malgun Gothic", 9),
            anchor="w",
        ).pack(fill="x", pady=(3, 0))

        # Step indicator bar
        step_bar = tk.Frame(self, bg="#FFFFFF", padx=20, pady=10, highlightbackground="#E2E8F0", highlightthickness=1)
        step_bar.pack(fill="x")

        self.lbl_pill_1 = tk.Label(
            step_bar,
            text="1단계 · AI 계정 연동",
            font=("Malgun Gothic", 9, "bold"),
            padx=12,
            pady=5,
        )
        self.lbl_pill_1.pack(side="left")

        tk.Label(step_bar, text="  ──▶  ", bg="#FFFFFF", fg="#94A3B8", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )

        self.lbl_pill_2 = tk.Label(
            step_bar,
            text="2단계 · Fish Audio API 키",
            font=("Malgun Gothic", 9, "bold"),
            padx=12,
            pady=5,
        )
        self.lbl_pill_2.pack(side="left")

        # Bottom navigation bar (packed BEFORE expanding body_frame so high-DPI never clips footer buttons)
        ftr = tk.Frame(self, bg="#FFFFFF", padx=20, pady=12, highlightbackground="#E2E8F0", highlightthickness=1)
        ftr.pack(fill="x", side="bottom")

        self.btn_back = tk.Button(
            ftr,
            text="← 이전 단계",
            command=self._go_prev_step,
            bg="#F1F5F9",
            fg="#334155",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_back.pack(side="left")

        self.lbl_footer_note = tk.Label(
            ftr,
            text="🔒 모든 로그인·API 키는 내 PC에만 암호화 저장됩니다.",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
        )
        self.lbl_footer_note.pack(side="left", padx=(12, 0))

        self.btn_primary = tk.Button(
            ftr,
            text="다음 단계 (2/2) →",
            command=self._on_primary_action,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            disabledforeground="#F8FAFC",
            relief="flat",
            font=("Malgun Gothic", 10, "bold"),
            padx=16,
            pady=6,
            cursor="hand2",
        )
        self.btn_primary.pack(side="right")

        # Main dynamic content area
        self.body_frame = tk.Frame(self, bg="#F8FAFC", padx=22, pady=14)
        self.body_frame.pack(fill="both", expand=True)

        # Build Step 1 and Step 2 frames (toggled in _render_step)
        self.step1_frame = tk.Frame(self.body_frame, bg="#F8FAFC")
        self.step2_frame = tk.Frame(self.body_frame, bg="#F8FAFC")
        self._build_step1_frame(self.step1_frame)
        self._build_step2_frame(self.step2_frame)

    def _build_step1_frame(self, parent: tk.Frame) -> None:
        card = tk.Frame(parent, bg="#FFFFFF", padx=16, pady=14, highlightbackground="#E2E8F0", highlightthickness=1)
        card.pack(fill="x")

        self.lbl_s1_title = tk.Label(
            card,
            text="STEP 1. Gemini(Google) 계정 로그인",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 11, "bold"),
            anchor="w",
        )
        self.lbl_s1_title.pack(fill="x")

        self.lbl_s1_desc = tk.Label(
            card,
            text=(
                "① 아래 버튼을 누르면 전용 Chrome 창으로 Gemini 로그인 페이지가 열립니다.\n"
                "② Google 계정으로 로그인을 마친 뒤, [② 로그인 완료 확인] 버튼을 눌러 주세요.\n"
                "   (무료 Google 계정으로도 바로 사용할 수 있습니다.)"
            ),
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 9),
            justify="left",
            anchor="w",
            wraplength=540,
        )
        self.lbl_s1_desc.pack(fill="x", pady=(6, 12))

        # Browser login buttons container
        self.s1_browser_box = tk.Frame(card, bg="#FFFFFF")
        self.s1_browser_box.pack(fill="x")

        btn_row = tk.Frame(self.s1_browser_box, bg="#FFFFFF")
        btn_row.pack(fill="x")

        self.btn_open_login = tk.Button(
            btn_row,
            text="① 🌐 크롬으로 Gemini 로그인 열기",
            command=self._start_browser_login_async,
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=14,
            pady=8,
            cursor="hand2",
        )
        self.btn_open_login.pack(side="left", padx=(0, 8))

        self.btn_confirm_login = tk.Button(
            btn_row,
            text="② ✅ 로그인 완료 확인",
            command=self._confirm_browser_login_async,
            bg="#10B981",
            fg="#FFFFFF",
            activebackground="#059669",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=14,
            pady=8,
            cursor="hand2",
        )
        self.btn_confirm_login.pack(side="left")

        # API key entry container (shown only when user picks API mode)
        self.s1_api_box = tk.Frame(card, bg="#FFFFFF")
        api_top = tk.Frame(self.s1_api_box, bg="#FFFFFF")
        api_top.pack(fill="x", pady=(0, 6))
        self.btn_ai_key_page = tk.Button(
            api_top,
            text="🔑 API 키 발급 페이지 열기",
            command=lambda: self._open_url_safe(
                _AI_PROVIDER_API_KEY_URLS.get(self._provider_var.get(), _AI_PROVIDER_API_KEY_URLS["gemini"])
            ),
            bg="#DBEAFE",
            fg="#1E3A8A",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_ai_key_page.pack(side="left")

        api_row = tk.Frame(self.s1_api_box, bg="#FFFFFF")
        api_row.pack(fill="x")
        api_row.columnconfigure(0, weight=1)
        self.ent_ai_key = tk.Entry(api_row, textvariable=self._ai_key_var, show="*", font=("Consolas", 9))
        self.ent_ai_key.grid(row=0, column=0, sticky="ew", padx=(0, 5), ipady=4)
        tk.Button(
            api_row,
            text="👁",
            command=self._toggle_ai_eye,
            bg="#E2E8F0",
            relief="flat",
            width=3,
            cursor="hand2",
        ).grid(row=0, column=1, padx=(0, 4))
        tk.Button(
            api_row,
            text="📋 붙여넣기",
            command=lambda: self._paste_to_var(self._ai_key_var),
            bg="#DCFCE7",
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
        ).grid(row=0, column=2, padx=(0, 4))
        self.btn_verify_ai_key = tk.Button(
            api_row,
            text="✅ 키 확인",
            command=self._verify_ai_api_key_async,
            bg="#10B981",
            fg="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_verify_ai_key.grid(row=0, column=3)

        # Status badge for Step 1
        self.lbl_s1_status = tk.Label(
            card,
            text="⚪ 아직 로그인 확인 전입니다. ① 버튼을 눌러 Chrome에서 로그인해 주세요.",
            bg="#F8FAFC",
            fg="#475569",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=530,
            padx=10,
            pady=8,
        )
        self.lbl_s1_status.pack(fill="x", pady=(12, 0))

        # Collapsible alternative provider / API mode switcher
        self.btn_toggle_alt = tk.Button(
            parent,
            text="다른 AI(Claude · ChatGPT) 또는 공식 API 키로 연동하기 ▸",
            command=self._toggle_alt_options,
            bg="#F8FAFC",
            fg="#475569",
            activebackground="#F1F5F9",
            relief="flat",
            font=("Malgun Gothic", 8, "underline"),
            anchor="w",
            cursor="hand2",
        )
        self.btn_toggle_alt.pack(fill="x", pady=(10, 0))

        self.alt_box = tk.Frame(parent, bg="#FFFFFF", padx=14, pady=10, highlightbackground="#E2E8F0", highlightthickness=1)
        r_prov = tk.Frame(self.alt_box, bg="#FFFFFF")
        r_prov.pack(fill="x", pady=(0, 6))
        tk.Label(r_prov, text="AI 서비스:", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold"), width=10, anchor="w").pack(
            side="left"
        )
        for code, lbl in (("gemini", "Gemini"), ("claude", "Claude"), ("chatgpt", "ChatGPT")):
            tk.Radiobutton(
                r_prov,
                text=lbl,
                variable=self._provider_var,
                value=code,
                command=self._on_step1_option_changed,
                bg="#FFFFFF",
                font=("Malgun Gothic", 8),
            ).pack(side="left", padx=(0, 10))

        r_mode = tk.Frame(self.alt_box, bg="#FFFFFF")
        r_mode.pack(fill="x")
        tk.Label(r_mode, text="연결 방식:", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8, "bold"), width=10, anchor="w").pack(
            side="left"
        )
        tk.Radiobutton(
            r_mode,
            text="웹 브라우저 로그인 (무료 계정 권장)",
            variable=self._backend_var,
            value="browser",
            command=self._on_step1_option_changed,
            bg="#FFFFFF",
            font=("Malgun Gothic", 8),
        ).pack(side="left", padx=(0, 10))
        tk.Radiobutton(
            r_mode,
            text="공식 API 키 입력",
            variable=self._backend_var,
            value="api",
            command=self._on_step1_option_changed,
            bg="#FFFFFF",
            font=("Malgun Gothic", 8),
        ).pack(side="left")

        self._sync_step1_mode_ui()

    def _build_step2_frame(self, parent: tk.Frame) -> None:
        card = tk.Frame(parent, bg="#FFFFFF", padx=16, pady=14, highlightbackground="#E2E8F0", highlightthickness=1)
        card.pack(fill="x")

        tk.Label(
            card,
            text="STEP 2. Fish Audio API 키 발급 및 연결 (캐릭터 음성)",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 11, "bold"),
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            card,
            text=(
                "캐릭터 일본어 음성 합성에 필요한 Fish Audio 무료 API 키를 연결합니다.\n"
                "① 아래 [🔑 키 발급 페이지 열기] 클릭 → Fish Audio 회원가입/로그인\n"
                "② API Keys 화면에서 [Create API Key] 클릭 후 생성된 키 복사\n"
                "③ 아래 입력창에 붙여넣고 우측 하단 [✅ 키 확인 후 시작하기] 클릭!"
            ),
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 9),
            justify="left",
            anchor="w",
            wraplength=540,
        ).pack(fill="x", pady=(6, 12))

        tk.Button(
            card,
            text="① 🔑 Fish Audio API 키 발급 페이지 열기 (fish.audio)",
            command=lambda: self._open_url_safe(FISH_API_KEYS_URL),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=14,
            pady=8,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, 12))

        tk.Label(
            card,
            text="② 복사한 Fish Audio API 키 입력:",
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))

        row_fk = tk.Frame(card, bg="#FFFFFF")
        row_fk.pack(fill="x")
        row_fk.columnconfigure(0, weight=1)
        self.ent_fish_key = tk.Entry(row_fk, textvariable=self._fish_key_var, show="*", font=("Consolas", 10))
        self.ent_fish_key.grid(row=0, column=0, sticky="ew", padx=(0, 5), ipady=5)
        self.ent_fish_key.bind("<Return>", lambda _e: self._verify_fish_key_and_finish_async())
        tk.Button(
            row_fk,
            text="👁",
            command=self._toggle_fish_eye,
            bg="#E2E8F0",
            relief="flat",
            width=3,
            cursor="hand2",
        ).grid(row=0, column=1, padx=(0, 4))
        tk.Button(
            row_fk,
            text="📋 붙여넣기",
            command=lambda: self._paste_to_var(self._fish_key_var),
            bg="#DCFCE7",
            fg="#166534",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        ).grid(row=0, column=2)

        self.lbl_s2_status = tk.Label(
            card,
            text="💡 배포본에는 148명 캐릭터의 공개 일본어 보이스가 미리 연결되어 있어 키만 넣으면 바로 통화할 수 있습니다.",
            bg="#FFF1F4",
            fg="#9F1239",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=530,
            padx=10,
            pady=8,
        )
        self.lbl_s2_status.pack(fill="x", pady=(12, 0))

    # ------------------------------------------------------------------ Step & Mode State
    def _toggle_alt_options(self) -> None:
        self._alt_expanded = not self._alt_expanded
        if self._alt_expanded:
            self.btn_toggle_alt.configure(text="다른 AI(Claude · ChatGPT) 또는 공식 API 키로 연동하기 ▾")
            self.alt_box.pack(fill="x", pady=(6, 0))
        else:
            self.btn_toggle_alt.configure(text="다른 AI(Claude · ChatGPT) 또는 공식 API 키로 연동하기 ▸")
            self.alt_box.pack_forget()

    def _on_step1_option_changed(self) -> None:
        self._step1_verified = False
        self._browser_login_opened = False
        self._ai_key_var.set(self._read_cfg_ai_key(self._provider_var.get()))
        self._sync_step1_mode_ui()
        self._render_step()

    def _sync_step1_mode_ui(self) -> None:
        prov = _norm_provider(self._provider_var.get())
        disp = _AI_PROVIDER_DISPLAY[prov]
        mode = self._backend_var.get()
        if mode == "api":
            self.lbl_s1_title.configure(text=f"STEP 1. {disp} 공식 API 키 연동")
            self.lbl_s1_desc.configure(
                text=(
                    f"① {disp} API 키 발급 페이지에서 키를 복사해 아래에 붙여넣으세요.\n"
                    "② [✅ 키 확인]을 눌러 정상 연결을 확인한 뒤 다음 단계로 진행하세요."
                )
            )
            self.s1_browser_box.pack_forget()
            self.s1_api_box.pack(fill="x")
            if not self._step1_verified:
                self._set_s1_status(f"⚪ {disp} API 키를 입력하고 [✅ 키 확인]을 눌러 주세요.", "#F8FAFC", "#475569")
        else:
            self.lbl_s1_title.configure(text=f"STEP 1. {disp} 계정 로그인")
            self.lbl_s1_desc.configure(
                text=(
                    f"① 아래 버튼을 누르면 전용 Chrome 창으로 {disp} 로그인 페이지가 열립니다.\n"
                    "② 계정 로그인을 마친 뒤, [② 로그인 완료 확인] 버튼을 눌러 주세요.\n"
                    "   (무료 계정으로도 바로 사용할 수 있습니다.)"
                )
            )
            self.btn_open_login.configure(text=f"① 🌐 크롬으로 {prov.capitalize() if prov != 'chatgpt' else 'ChatGPT'} 로그인 열기")
            self.s1_api_box.pack_forget()
            self.s1_browser_box.pack(fill="x")
            if not self._step1_verified:
                self._set_s1_status(
                    f"⚪ 아직 로그인 확인 전입니다. ① 버튼을 눌러 Chrome에서 {disp}에 로그인해 주세요.",
                    "#F8FAFC",
                    "#475569",
                )

    def _render_step(self) -> None:
        if self._step == 1:
            self.step2_frame.pack_forget()
            self.step1_frame.pack(fill="both", expand=True)
            self.lbl_pill_1.configure(
                bg="#DCFCE7" if self._step1_verified else "#FFE4E6",
                fg="#166534" if self._step1_verified else "#BE123C",
                text="✅ 1단계 · AI 연동 완료" if self._step1_verified else "1단계 · AI 계정 연동",
            )
            self.lbl_pill_2.configure(bg="#F1F5F9", fg="#64748B", text="2단계 · Fish Audio API 키")
            self.btn_back.pack_forget()
            self.btn_primary.configure(
                text="다음 단계 (2/2) →",
                state=("normal" if (self._step1_verified and not self._busy) else "disabled"),
                bg=("#FB7390" if (self._step1_verified and not self._busy) else "#CBD5E1"),
            )
        else:
            self.step1_frame.pack_forget()
            self.step2_frame.pack(fill="both", expand=True)
            self.lbl_pill_1.configure(bg="#DCFCE7", fg="#166534", text="✅ 1단계 · AI 연동 완료")
            self.lbl_pill_2.configure(bg="#FFE4E6", fg="#BE123C", text="2단계 · Fish Audio API 키")
            self.btn_back.pack(side="left", before=self.lbl_footer_note)
            self.btn_back.configure(state=("disabled" if self._busy else "normal"))
            self.btn_primary.configure(
                text=("⏳ 검증 중..." if self._busy else "✅ 키 확인 후 시작하기"),
                state=("disabled" if self._busy else "normal"),
                bg=("#CBD5E1" if self._busy else "#FB7390"),
            )
            try:
                self.ent_fish_key.focus_set()
            except Exception:
                pass

    def _set_s1_status(self, text: str, bg: str, fg: str) -> None:
        try:
            self.lbl_s1_status.configure(text=text, bg=bg, fg=fg)
        except Exception:
            pass

    def _set_s2_status(self, text: str, bg: str, fg: str) -> None:
        try:
            self.lbl_s2_status.configure(text=text, bg=bg, fg=fg)
        except Exception:
            pass

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for btn in (self.btn_open_login, self.btn_confirm_login, self.btn_verify_ai_key):
            try:
                btn.configure(state=state)
            except Exception:
                pass
        self._render_step()

    def _toggle_ai_eye(self) -> None:
        self._ai_key_visible = not self._ai_key_visible
        self.ent_ai_key.configure(show="" if self._ai_key_visible else "*")

    def _toggle_fish_eye(self) -> None:
        self._fish_key_visible = not self._fish_key_visible
        self.ent_fish_key.configure(show="" if self._fish_key_visible else "*")

    # ------------------------------------------------------------------ Step 1 Actions
    def _persist_step1_success(
        self,
        *,
        provider: str,
        backend: str,
        api_key: str = "",
        web_models: list[tuple[str, str]] | None = None,
        web_tier: str = "",
        api_models: list[str] | None = None,
    ) -> None:
        prov = _norm_provider(provider)
        self.cfg["ai_provider"] = prov
        self.cfg["gemini_backend"] = backend
        self.cfg["onboarding_ai_verified"] = True
        if backend == "api" and api_key:
            key_field = _AI_PROVIDER_API_KEY_FIELDS[prov]
            self.cfg[key_field] = api_key
            if api_models:
                list_field = {"gemini": "api_models", "claude": "claude_api_models", "chatgpt": "openai_api_models"}[prov]
                self.cfg[list_field] = list(api_models)
        elif backend == "browser" and web_models:
            wm_field = _AI_PROVIDER_WEB_MODELS_FIELDS[prov]
            self.cfg[wm_field] = [[c, l] for c, l in web_models]
            if web_tier:
                tier_field = {
                    "gemini": "web_account_tier",
                    "claude": "claude_web_account_tier",
                    "chatgpt": "chatgpt_web_account_tier",
                }[prov]
                self.cfg[tier_field] = web_tier
        try:
            save_user_config(self.cfg)
        except Exception:
            pass

    def _start_browser_login_async(self) -> None:
        if self._busy:
            return
        if self.app is None or not hasattr(self.app, "gemini_mgr"):
            self._set_s1_status("❌ 브라우저 연동 모듈을 찾을 수 없습니다.", "#FEE2E2", "#B91C1C")
            return
        prov = _norm_provider(self._provider_var.get())
        disp = _AI_PROVIDER_DISPLAY[prov]
        self._set_busy(True)
        self._set_s1_status(f"🔄 전용 Chrome으로 {disp} 연결 상태를 확인하고 있습니다...", "#FEF9C3", "#854D0E")

        def _worker() -> None:
            try:
                mgr = self.app.gemini_mgr
                bmodel = str(
                    self.cfg.get(
                        {"gemini": "gemini_browser_model", "claude": "claude_browser_model", "chatgpt": "chatgpt_browser_model"}[prov],
                        "hydrogen" if prov == "gemini" else "default",
                    )
                    or ("hydrogen" if prov == "gemini" else "default")
                )
                mgr.set_provider(prov, browser_model=bmodel)
                ok, reason = mgr.browser.ensure_ready_and_check_login(
                    show_if_ready=False,
                    allow_interactive_login=True,
                )
                if ok:
                    models: list[tuple[str, str]] = []
                    tier = ""
                    try:
                        models, tier = mgr.browser.sync_account_web_models(allow_connect=False)
                    except Exception:
                        models, tier = [], ""

                    def _on_already_ready() -> None:
                        self._persist_step1_success(
                            provider=prov,
                            backend="browser",
                            web_models=models,
                            web_tier=tier,
                        )
                        self._step1_verified = True
                        self._set_s1_status(
                            f"✅ {disp} 계정이 이미 로그인되어 있습니다! [다음 단계 (2/2) →]를 눌러 Fish Audio 키를 등록하세요.",
                            "#DCFCE7",
                            "#166534",
                        )
                        self._set_busy(False)

                    self._dispatch_ui(_on_already_ready)
                elif reason == "NO_BROWSER_FOUND":
                    self._dispatch_ui(
                        lambda: (
                            self._set_s1_status(
                                "❌ Chrome 또는 Edge 브라우저를 찾지 못했습니다. Chrome 설치 후 다시 시도하거나 공식 API 키 방식을 선택해 주세요.",
                                "#FEE2E2",
                                "#B91C1C",
                            ),
                            self._set_busy(False),
                        )
                    )
                elif reason in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED"):
                    msg = (
                        f"🌐 Chrome 로그인 창이 열렸습니다! {disp} 보안 확인/로그인을 마친 뒤 [② ✅ 로그인 완료 확인]을 눌러 주세요."
                        if reason == "CHALLENGE_REQUIRED"
                        else f"🌐 Chrome 로그인 창이 열렸습니다! {disp} 로그인을 마친 뒤 [② ✅ 로그인 완료 확인]을 눌러 주세요."
                    )

                    def _on_opened() -> None:
                        self._browser_login_opened = True
                        self._set_s1_status(msg, "#DBEAFE", "#1E40AF")
                        self._set_busy(False)

                    self._dispatch_ui(_on_opened)
                else:
                    safe_r = redact_secrets(str(reason))[:140]
                    self._dispatch_ui(
                        lambda sr=safe_r: (
                            self._set_s1_status(f"⚠️ 브라우저 준비 중 문제가 발생했습니다: {sr}", "#FEE2E2", "#B91C1C"),
                            self._set_busy(False),
                        )
                    )
            except Exception as exc:
                safe_e = redact_secrets(str(exc))[:140]
                self._dispatch_ui(
                    lambda se=safe_e: (
                        self._set_s1_status(f"⚠️ 로그인 창 실행 오류: {se}", "#FEE2E2", "#B91C1C"),
                        self._set_busy(False),
                    )
                )

        threading.Thread(target=_worker, daemon=True, name="onboarding-open-login").start()

    def _confirm_browser_login_async(self) -> None:
        if self._busy:
            return
        if self.app is None or not hasattr(self.app, "gemini_mgr"):
            self._set_s1_status("❌ 브라우저 연동 모듈을 찾을 수 없습니다.", "#FEE2E2", "#B91C1C")
            return
        prov = _norm_provider(self._provider_var.get())
        disp = _AI_PROVIDER_DISPLAY[prov]
        self._set_busy(True)
        self._set_s1_status(f"🔄 {disp} 로그인 세션과 사용 가능 모델을 확인하고 있습니다...", "#FEF9C3", "#854D0E")

        def _worker() -> None:
            try:
                mgr = self.app.gemini_mgr
                bmodel = str(
                    self.cfg.get(
                        {"gemini": "gemini_browser_model", "claude": "claude_browser_model", "chatgpt": "chatgpt_browser_model"}[prov],
                        "hydrogen" if prov == "gemini" else "default",
                    )
                    or ("hydrogen" if prov == "gemini" else "default")
                )
                mgr.set_provider(prov, browser_model=bmodel)
                ok, reason = mgr.complete_interactive_login()
                if ok:
                    models: list[tuple[str, str]] = []
                    tier = ""
                    try:
                        models, tier = mgr.browser.sync_account_web_models(allow_connect=False)
                    except Exception:
                        models, tier = [], ""

                    def _on_ok() -> None:
                        self._persist_step1_success(
                            provider=prov,
                            backend="browser",
                            web_models=models,
                            web_tier=tier,
                        )
                        self._step1_verified = True
                        tier_hint = f" ({tier})" if tier else ""
                        self._set_s1_status(
                            f"✅ {disp}{tier_hint} 연동 완료! 이제 2단계(Fish Audio API 키)로 이동합니다.",
                            "#DCFCE7",
                            "#166534",
                        )
                        self._step = 2
                        self._set_busy(False)

                    self._dispatch_ui(_on_ok)
                else:
                    hint = (
                        f"아직 {disp} 로그인이 완료되지 않았습니다. 열린 Chrome 창에서 로그인을 끝낸 뒤 다시 눌러 주세요."
                        if reason in ("LOGIN_REQUIRED", "CHALLENGE_REQUIRED")
                        else f"로그인 확인 실패: {redact_secrets(str(reason))[:120]}"
                    )
                    self._dispatch_ui(
                        lambda h=hint: (
                            self._set_s1_status(f"⚠️ {h}", "#FEF3C7", "#92400E"),
                            self._set_busy(False),
                        )
                    )
            except Exception as exc:
                safe_e = redact_secrets(str(exc))[:140]
                self._dispatch_ui(
                    lambda se=safe_e: (
                        self._set_s1_status(f"⚠️ 로그인 검증 오류: {se}", "#FEE2E2", "#B91C1C"),
                        self._set_busy(False),
                    )
                )

        threading.Thread(target=_worker, daemon=True, name="onboarding-confirm-login").start()

    def _verify_ai_api_key_async(self) -> None:
        if self._busy:
            return
        prov = _norm_provider(self._provider_var.get())
        key = str(self._ai_key_var.get() or "").strip()
        self._set_busy(True)
        self._set_s1_status(f"🔄 {_AI_PROVIDER_DISPLAY[prov]} API 키를 검증하고 있습니다...", "#FEF9C3", "#854D0E")

        def _worker() -> None:
            ok, msg, models = verify_ai_api_key_live(prov, key)

            def _done() -> None:
                if ok:
                    self._persist_step1_success(
                        provider=prov,
                        backend="api",
                        api_key=key,
                        api_models=models,
                    )
                    self._step1_verified = True
                    self._set_s1_status(f"✅ {_AI_PROVIDER_DISPLAY[prov]} API 키 확인 완료! ({msg})", "#DCFCE7", "#166534")
                    self._step = 2
                else:
                    self._set_s1_status(f"❌ {msg}", "#FEE2E2", "#B91C1C")
                self._set_busy(False)

            self._dispatch_ui(_done)

        threading.Thread(target=_worker, daemon=True, name="onboarding-verify-ai-key").start()

    # ------------------------------------------------------------------ Step 2 Actions
    def _verify_fish_key_and_finish_async(self) -> None:
        if self._busy:
            return
        key = str(self._fish_key_var.get() or "").strip()
        self._set_busy(True)
        self._set_s2_status("🔄 Fish Audio API 키 유효성을 실시간으로 확인하고 있습니다...", "#FEF9C3", "#854D0E")

        def _worker() -> None:
            ok, msg = verify_fish_api_key_live(key)

            def _done() -> None:
                if not ok:
                    self._set_s2_status(f"❌ {msg}", "#FEE2E2", "#B91C1C")
                    self._set_busy(False)
                    return

                self.cfg["fish_api_key"] = key
                self.cfg["fish_model_header"] = "s3-pro-free"
                self.cfg["onboarding_ai_verified"] = True
                self.cfg["onboarding_completed"] = True
                try:
                    save_user_config(self.cfg)
                except Exception as exc:
                    safe_e = redact_secrets(str(exc), extra_secrets=(key,))[:140]
                    self._set_s2_status(f"❌ 설정 저장 오류: {safe_e}", "#FEE2E2", "#B91C1C")
                    self._set_busy(False)
                    return

                self._completed = True
                self._set_s2_status("✅ Fish Audio API 키 확인 및 저장 완료! MomoTalk Live를 시작합니다.", "#DCFCE7", "#166534")
                cb = self.on_completed
                final_cfg = deepcopy(self.cfg)
                self._safe_destroy()
                if callable(cb):
                    cb(final_cfg)

            self._dispatch_ui(_done)

        threading.Thread(target=_worker, daemon=True, name="onboarding-verify-fish-key").start()

    # ------------------------------------------------------------------ Navigation & Close
    def _go_prev_step(self) -> None:
        if self._busy:
            return
        self._step = 1
        self._render_step()

    def _on_primary_action(self) -> None:
        if self._busy:
            return
        if self._step == 1:
            if self._step1_verified:
                self._step = 2
                self._render_step()
        else:
            self._verify_fish_key_and_finish_async()

    def _on_close_requested(self) -> None:
        if self._completed:
            self._safe_destroy()
            return
        quit_ok = messagebox.askyesno(
            "초기 설정 미완료",
            "AI 계정 연동과 Fish Audio API 키 설정을 완료해야 프로그램을 사용할 수 있습니다.\n\n"
            "설정을 중단하고 프로그램을 종료할까요?\n"
            "(1단계까지 마친 내용은 자동 저장되어 다음 실행 시 2단계부터 이어집니다.)",
            parent=self,
        )
        if quit_ok:
            abort_cb = self.on_abort_exit
            self._safe_destroy()
            if callable(abort_cb):
                abort_cb()

    def _safe_destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        if self._ui_pump_after_id is not None:
            try:
                self.after_cancel(self._ui_pump_after_id)
            except Exception:
                pass
            self._ui_pump_after_id = None
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
