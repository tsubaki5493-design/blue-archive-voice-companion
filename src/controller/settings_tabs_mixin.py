"""
Shared Settings Constants, Security Helpers, and Tab UI Builders (`SettingsTabsMixin`)
--------------------------------------------------------------------------------------
Extracted from `settings_dialog.py` (Phase 3 modularization) so tab layouts and shared
label/validation definitions live in a dedicated, acyclic Public Core module while
`settings_dialog.py` remains 100% facade-compatible.
"""

from __future__ import annotations

import re
import sys
import tkinter as tk
import urllib.parse
import webbrowser
from copy import deepcopy
from pathlib import Path
from tkinter import scrolledtext, ttk
from typing import Any, Callable

from src.controller.gemini_connector import (
    AI_PROVIDER_LABELS,
    GEMINI_THINKING_LEVELS,
    extract_safe_api_model_id,
    normalize_ai_provider,
)
from src.utils.app_paths import (
    ensure_user_selectors_copy,
    get_user_data_dir,
    is_public_release_mode,
)
from src.utils.ui_scroll import (
    ScrollableFrame,
    make_pinned_footer,
)


def _sd_attr(name: str, fallback: Any = None) -> Any:
    """Resolve test-patched or optional module-level attributes from `settings_dialog`."""
    mod = sys.modules.get("src.controller.settings_dialog")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return fallback


# Shared label/value maps (also imported by aru_fish_bridge as single source of truth)
STT_LANG_LABELS: dict[str, str] = {
    "auto": "자동 감지 (일본어·한국어 초고속 판별)",
    "ja": "일본어 전용 (블루아카 일본어 대본용 · 최속)",
    "ko": "한국어 전용",
}
STT_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in STT_LANG_LABELS.items()}

WHISPER_MODEL_LABELS: dict[str, str] = {
    "auto": "⚡ 자동 추천 (GPU: large-v3-turbo / CPU: small · 권장)",
    "large-v3-turbo": "🌟 large-v3-turbo (최고 정확도 · 한/일 특화 · GPU 권장)",
    "medium": "🎯 medium (높은 정확도 · 중간 속도)",
    "small": "⚖️ small (가벼움 · 저사양/CPU 권장)",
    "base": "🪶 base (초경량 · 매우 빠름)",
    "tiny": "🚀 tiny (초고속 · 초저사양 CPU용)",
}
WHISPER_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in WHISPER_MODEL_LABELS.items()}

REPLY_LANG_LABELS: dict[str, str] = {
    "ja": "🇯🇵 일본어",
    "ko": "🇰🇷 한국어",
}

SPEED_MODE_LABELS: dict[str, str] = {
    "expressive": "🎭 캐릭터 감정·억양 최적화 (단어 절단 방지 · 권장)",
    "ultra": "⚡ 초저지연 스트리밍 (빠른 구절 선행 반응)",
    "full_turn": "🎬 완결 대사 통째 합성 (성우 연기·호흡 최대)",
}
SPEED_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in SPEED_MODE_LABELS.items()}

BOOST_PRESET_LABELS: dict[float, str] = {
    0.0: "표준 (캐릭터 고유 텐션 · 권장)",
    0.06: "리액션 강화 (+0.06)",
    0.12: "연기 극대화 (+0.12)",
    -0.06: "차분하게 (-0.06)",
}
BOOST_LABEL_TO_VAL: dict[str, float] = {v: k for k, v in BOOST_PRESET_LABELS.items()}

PERSONA_VARIANT_LABELS: dict[str, str] = {
    "official": "📘 프롬프트1: 공식 원작 해석 (인게임·메인/인연스토리 100% 정사)",
    "fanon_mainstream": "🎭 프롬프트2-A: 2차창작 주류 종합 (밈 티키타카 ↔ 순애 드리프트)",
    "fanon_pure_love": "💖 프롬프트2-B: 2차창작 고습도 순애 · 정실 무브 · 독점욕",
    "fanon_spicy_meme": "🔥 프롬프트2-C: 2차창작 매운맛 개그 · 음해 · 발작버튼 폭주",
    "fanon_optimal_blend": "🌟 프롬프트2-D: 캐릭터별 2차창작 최적 배합 통합본 (맞춤 황금비율 · 추천)",
}
PERSONA_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in PERSONA_VARIANT_LABELS.items()}

PROACTIVE_TIMEOUT_LABELS: dict[float, str] = {
    12.0: "12초 (적극 리드)",
    15.0: "15초",
    18.0: "18초 (권장)",
    25.0: "25초",
    35.0: "35초 (여유)",
}
PROACTIVE_TIMEOUT_VALS: dict[str, float] = {v: k for k, v in PROACTIVE_TIMEOUT_LABELS.items()}

PROACTIVE_VOL_LABELS: dict[float, str] = {
    0.50: "50% (조용함)",
    0.75: "75%",
    1.0: "100% (권장)",
    1.35: "135% (증폭)",
}
PROACTIVE_VOL_VALS: dict[str, float] = {v: k for k, v in PROACTIVE_VOL_LABELS.items()}

PUBLIC_FISH_MODEL_HEADERS: list[str] = ["s3-pro-free"]
ALL_FISH_MODEL_HEADERS: list[str] = ["s3-pro-free", "s3-pro", "s2.1-pro", "s2-pro", "s1"]
FISH_MODEL_HEADERS: list[str] = list(
    PUBLIC_FISH_MODEL_HEADERS if is_public_release_mode() else ALL_FISH_MODEL_HEADERS
)

# Feature flag: keep on-demand 1-click auto voice generation UI hidden/disabled by default
ENABLE_ON_DEMAND_VOICE_UI: bool = False

AUTO_VOICE_VISIBILITY_LABELS: dict[str, str] = {
    "private": "🔒 비공개 private (Pro 무제한 · Plus 10개 한도 · 기본)",
    "unlist": "🔗 링크공개 unlist (목록 비노출 · 링크 보유자 전용)",
    "public": "🌐 공개 public (Plus 요금제 무제한 · 초상화 자동 첨부)",
}
AUTO_VOICE_VIS_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in AUTO_VOICE_VISIBILITY_LABELS.items()}

AUTO_VOICE_PROFILE_LABELS: dict[str, str] = {
    "plus200": "👑 Plus 최고품질 200초 (210초 한도 · 최대 30클립 · 추천)",
    "pro85": "💎 고품질 85초 (무료 90초 한도 · 최대 14클립)",
    "standard45": "⚡ 표준 45초 (최대 8클립 · 빠른 생성)",
}
AUTO_VOICE_PROF_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in AUTO_VOICE_PROFILE_LABELS.items()}

VAD_PRESETS: dict[str, float] = {
    "민감 (조용한 방 · RMS 0.007)": 0.007,
    "표준 (권장 · RMS 0.010)": 0.010,
    "둔감 (스피커/주변소음 · RMS 0.022)": 0.022,
}

MIC_BARGE_IN_GUARD_LABELS: dict[str, str] = {
    "normal": "🛡️ 표준 보호 (숨소리·물 마시기·기계식 키보드 자동 차단 · 권장)",
    "strict": "🔒 강력 보호 (청축 키보드·소음 환경 · 대화 끊김 최소화)",
    "sensitive": "🎙️ 민감 반응 (조용한 방·작은 목소리 · 기본 잡음 필터 유지)",
}
MIC_BARGE_IN_GUARD_LABEL_TO_CODE: dict[str, str] = {v: k for k, v in MIC_BARGE_IN_GUARD_LABELS.items()}


_FISH_URL_RE = re.compile(r"(?:https://(?:www\.)?)?fish\.audio/(?:[a-zA-Z_-]+/)?m/([a-zA-Z0-9_-]{8,64})")
_FISH_HEX_RE = re.compile(r"\b([0-9a-fA-F]{32})\b")
_SAFE_REF_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_API_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_KEY_PASTE_LEN = 512

ALLOWED_EXTERNAL_URLS: frozenset[str] = frozenset(
    {
        "https://fish.audio/app/api-keys/",
        "https://fish.audio/discovery/",
        "https://aistudio.google.com/apikey",
        "https://platform.claude.com/settings/keys",
        "https://platform.openai.com/api-keys",
    }
)
ALLOWED_EXTERNAL_HOSTS: frozenset[str] = frozenset(
    {
        "fish.audio",
        "aistudio.google.com",
        "platform.claude.com",
        "platform.openai.com",
    }
)


def validate_external_https_url(url: str) -> str:
    """Validate `url` strictly against the allowlisted HTTPS endpoints (blocks non-HTTPS, creds, control chars)."""
    s = str(url or "").strip()
    if not s or any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
        raise ValueError("Invalid external URL")
    parsed = urllib.parse.urlsplit(s)
    if parsed.scheme != "https":
        raise ValueError(f"Only https:// URLs are permitted (got {parsed.scheme!r})")
    if parsed.username or parsed.password:
        raise ValueError("Embedded URL credentials are not permitted")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_EXTERNAL_HOSTS:
        raise ValueError(f"External URL host is not allowlisted: {host!r}")
    if s not in ALLOWED_EXTERNAL_URLS:
        raise ValueError("External URL is not in strict allowlist")
    return s


def open_safe_external_url(url: str) -> bool:
    """Open only a strictly validated, allowlisted HTTPS URL in the user's browser."""
    safe_url = validate_external_https_url(url)
    return bool(webbrowser.open(safe_url, new=2))


def _validate_user_selectors_path(candidate: Path | None = None) -> Path:
    """Ensure selectors.json resolves to a regular non-symlink file inside `%LOCALAPPDATA%\\VoiceCompanionData`."""
    user_dir = get_user_data_dir().resolve()
    raw_path = Path(candidate) if candidate is not None else ensure_user_selectors_copy()
    if "\x00" in str(raw_path):
        raise ValueError("Invalid selectors.json path")
    if raw_path.is_symlink():
        raise ValueError("Refusing to open symlinked selectors.json")
    resolved = raw_path.resolve()
    if resolved.parent != user_dir or resolved.name.lower() != "selectors.json":
        raise ValueError("selectors.json must reside directly inside user data directory")
    if not resolved.is_file():
        raise FileNotFoundError("selectors.json file does not exist")
    return resolved


def _sanitize_single_line_secret(raw: str) -> str:
    """Strip NUL/CRLF/control characters and bound length for pasted API keys."""
    s = str(raw or "").replace("\x00", "")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    cleaned = "".join(ch for ch in first if ord(ch) >= 32 and ord(ch) != 127)
    return cleaned[:_MAX_KEY_PASTE_LEN]


def _validate_api_model_name(
    raw: str,
    default: str = "gemini-3.5-flash-lite",
    provider: str = "gemini",
) -> str:
    s = str(raw or "").strip()
    if not s:
        return default
    cleaned = extract_safe_api_model_id(s, provider=provider)
    if not cleaned:
        raise ValueError("유효하지 않은 API 모델 이름입니다. 영문/숫자/점/하이픈만 사용해 주세요.")
    return cleaned


def _clean_ref_id(raw: str) -> str:
    s = _sanitize_single_line_secret(raw)
    if not s:
        return ""
    m = _FISH_URL_RE.search(s)
    if m:
        return m.group(1)
    m_hex = _FISH_HEX_RE.search(s)
    if m_hex:
        return m_hex.group(1).lower()
    cand = s.split("?")[0].split("#")[0].strip("/")
    if _SAFE_REF_ID_RE.fullmatch(cand):
        return cand
    return ""


def _build_api_warning_text(provider: str = "gemini") -> str:
    """Build a clear, beginner-friendly Korean warning for AI API mode and API key issuance."""
    p = normalize_ai_provider(provider)
    portal_name = {
        "gemini": "Google AI Studio (Gemini API)",
        "claude": "Anthropic Console (Claude API)",
        "chatgpt": "OpenAI Platform (ChatGPT API)",
    }[p]
    return (
        f"[{portal_name} 이용 · API 키 발급 전 주의사항]\n\n"
        "• 일반/무료 계정은 API 키 없이 기본값인 「🌐 전용 브라우저 연동(웹 로그인)」을 "
        "사용하는 것이 한도 초과(429)나 오류 없이 가장 안정적입니다.\n"
        "• 무료 Google AI Studio 키는 분당/일일 호출 한도(RPM·RPD) 제한으로 "
        "오래 대화하면 응답이 지연·중단될 수 있습니다.\n"
        "• 결제(Billing)가 연결된 Gemini 프로젝트나 Claude/OpenAI API 키는 "
        "사용량에 따라 실제 요금이 청구됩니다.\n"
        "• 발급받은 API 키는 외부에 절대 공유하지 마세요. "
        "(이 앱은 사용자 PC 로컬 암호화 폴더에만 저장합니다.)"
    )




class SettingsTabsMixin:
    """UI builder mixin for `SettingsDialog` (header, search bar, Tabs 0-4, and Screen Vision controls)."""

    def _build_ui(self) -> None:
        # MomoTalk coral-pink header banner (pack right buttons FIRST so they never clip)
        banner = tk.Frame(self, bg="#FB7390", padx=14, pady=9)
        banner.pack(side="top", fill="x")

        b_right = tk.Frame(banner, bg="#FB7390")
        b_right.pack(side="right", padx=(8, 0))
        tk.Button(
            b_right,
            text="📂 데이터 폴더",
            command=self._open_user_data_dir,
            bg="#374254",
            fg="#FFFFFF",
            activebackground="#2A3446",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            b_right,
            text="🧩 selectors.json",
            command=self._edit_selectors_json,
            bg="#FFFFFF",
            fg="#D94B6A",
            activebackground="#FFEAF0",
            activeforeground="#D94B6A",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=4,
            cursor="hand2",
        ).pack(side="left")

        b_left = tk.Frame(banner, bg="#FB7390")
        b_left.pack(side="left", fill="x", expand=True)
        tk.Label(
            b_left,
            text="💬 MomoTalk Live 환경 설정  ·  프롬프트 해석 & 1~3단계 통합 설정",
            fg="#FFFFFF",
            bg="#FB7390",
            font=("Malgun Gothic", 11, "bold"),
            anchor="w",
        ).pack(anchor="w", fill="x")
        lbl_sec_path = tk.Label(
            b_left,
            text=f"🔒 개인 API 키 및 로그인 세션은 로컬 격리 폴더 ({get_user_data_dir()}) 에만 저장됩니다.",
            fg="#FFF1F4",
            bg="#FB7390",
            font=("Malgun Gothic", 8, "bold"),
            anchor="w",
            justify="left",
        )
        lbl_sec_path.pack(anchor="w", fill="x", pady=(2, 0))
        self._wrap(lbl_sec_path, pad=12, min_wrap=240, container=b_left)

        # Quick settings search / jump bar
        search_bar = tk.Frame(self, bg="#F8FAFC", padx=14, pady=6)
        search_bar.pack(side="top", fill="x")
        tk.Frame(self, bg="#E2E8F0", height=1).pack(side="top", fill="x")
        tk.Label(
            search_bar,
            text="🔍 설정 빠른 찾기:",
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left", padx=(0, 6))
        self.ent_settings_search = tk.Entry(
            search_bar,
            textvariable=self.search_var,
            font=("Malgun Gothic", 9),
            bg="#FFFFFF",
            fg="#0F172A",
            relief="solid",
            bd=1,
            width=26,
        )
        self.ent_settings_search.pack(side="left", fill="x", expand=True, ipady=2, padx=(0, 4))
        self.ent_settings_search.bind("<Return>", self._next_search_match)
        try:
            self._search_trace_token = self.search_var.trace_add("write", self._on_search_query_changed)
        except Exception:
            self._search_trace_token = None
        tk.Button(
            search_bar,
            text="다음",
            command=self._next_search_match,
            bg="#FFE4EC",
            fg="#BE123C",
            activebackground="#FECDD3",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            search_bar,
            text="×",
            command=self._clear_settings_search,
            bg="#E2E8F0",
            fg="#475569",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=6,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 8))
        self.lbl_search_status = tk.Label(
            search_bar,
            text="Ctrl+F 검색 · Ctrl+S 저장 · Esc 닫기",
            bg="#F8FAFC",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            padx=6,
            pady=2,
        )
        self.lbl_search_status.pack(side="right")

        # Pack pinned footer FIRST with side="bottom" OUTSIDE the scroll area so buttons are ALWAYS reachable
        ftr = make_pinned_footer(self, bg="#FFFFFF", border_color="#DCE3EE", padx=14, pady=(8, 10), separator=True)
        self._footer_frame = ftr
        if self.on_open_logs is not None:
            tk.Button(
                ftr,
                text="📋 상태 로그",
                command=self._handle_open_logs,
                bg="#E2E8F0",
                fg="#334155",
                relief="flat",
                font=("Malgun Gothic", 9, "bold"),
                padx=10,
                pady=6,
                cursor="hand2",
            ).pack(side="left", padx=(0, 6))
        self.btn_reset_defaults = tk.Button(
            ftr,
            text="🔄 기본값 복원",
            command=self._reset_to_defaults_clicked,
            bg="#FEF3C7",
            fg="#92400E",
            activebackground="#FDE68A",
            activeforeground="#78350F",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.btn_reset_defaults.pack(side="left")
        self.btn_reset_browser = tk.Button(
            ftr,
            text="🌐 브라우저 초기화",
            command=self._reset_browser_profile_clicked,
            bg="#E0F2FE",
            fg="#0369A1",
            activebackground="#BAE6FD",
            activeforeground="#075985",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.btn_reset_browser.pack(side="left", padx=(6, 0))
        self.btn_save_close = tk.Button(
            ftr,
            text="💾 설정 저장 및 적용",
            command=self._save_and_close,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 10, "bold"),
            padx=16,
            pady=6,
            cursor="hand2",
        )
        self.btn_save_close.pack(side="right", padx=(8, 0))
        self.btn_close = tk.Button(
            ftr,
            text="닫기",
            command=self.destroy,
            bg="#E2E8F0",
            fg="#1E293B",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_close.pack(side="right")

        body = tk.Frame(self, bg="#F3F5F8")
        body.pack(side="top", fill="both", expand=True, padx=10, pady=(8, 6))

        # Style notebook tabs softly in MomoTalk palette
        style = ttk.Style(self)
        try:
            style.configure("Momo.TNotebook", background="#F3F5F8", borderwidth=0)
            style.configure("Momo.TNotebook.Tab", padding=(9, 6), font=("Malgun Gothic", 9, "bold"))
        except Exception:
            pass

        self.notebook = ttk.Notebook(body, style="Momo.TNotebook")
        self.notebook.pack(side="top", fill="both", expand=True)

        def _add_scrollable_tab(tab_idx: int, label_text: str) -> ScrollableFrame:
            sf = ScrollableFrame(
                self.notebook,
                bg="#F3F5F8",
                padx=8,
                pady=8,
                bottom_pad=28,
                auto_scroll_on_focus=True,
            )
            self.notebook.add(sf, text=label_text)
            self._tab_scrollers.append(sf)
            self._tab_scroller_by_widget[str(sf)] = sf
            return sf

        tab_prompt = _add_scrollable_tab(0, " 🎭 프롬프트·언어 ")
        tab_step1 = _add_scrollable_tab(1, " 🔑 1단계: 음성·인증 ")
        tab_step2 = _add_scrollable_tab(2, " 🎤 2단계: 보이스·디렉팅 ")
        tab_step3 = _add_scrollable_tab(3, " 🎧 3단계: 통화·오디오·자막 ")

        self._current_build_tab_idx = 0
        self._build_tab_prompt(tab_prompt.inner)
        self._current_build_tab_idx = 1
        self._build_tab_step1(tab_step1.inner)
        self._current_build_tab_idx = 2
        self._build_tab_step2(tab_step2.inner)
        self._current_build_tab_idx = 3
        self._build_tab_step3(tab_step3.inner)
        if self._sv_available:
            tab_sv = _add_scrollable_tab(4, " 🖥️ 화면 공유·공부 ")
            self._current_build_tab_idx = 4
            self._build_tab_screen_vision(tab_sv.inner)

        self.notebook.bind("<<NotebookTabChanged>>", self._on_notebook_tab_changed, add="+")

    def _card(self, parent: tk.Misc, title: str, *, keywords: str = "") -> tk.LabelFrame:
        card = tk.LabelFrame(
            parent,
            text=f" {title} ",
            font=("Malgun Gothic", 9, "bold"),
            bg="#FFFFFF",
            fg="#2A3446",
            padx=12,
            pady=9,
            bd=1,
            relief="groove",
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )
        card.pack(fill="x", pady=(0, 8))
        self._searchable_sections.append(
            {
                "tab_idx": self._current_build_tab_idx,
                "card": card,
                "title": title,
                "keywords": keywords,
                "haystack": "",
            }
        )
        return card

    # ------------------------------------------------------------------ Tab 0
    def _open_unified_persona_dialog_from_settings(self) -> None:
        if self.app is None or not hasattr(self.app, "open_persona_trait_weights_dialog"):
            return
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
        try:
            self.app.open_persona_trait_weights_dialog()
        except Exception:
            pass

    def _build_tab_prompt(self, parent: tk.Frame) -> None:
        if self.app is not None and hasattr(self.app, "open_persona_trait_weights_dialog"):
            quick_bar = tk.Frame(
                parent,
                bg="#FFF1F4",
                highlightbackground="#FB7390",
                highlightthickness=1,
                padx=12,
                pady=8,
            )
            quick_bar.pack(fill="x", pady=(0, 8))
            lbl_quick = tk.Label(
                quick_bar,
                text=(
                    "💡 이제 설정 창에 들어오지 않아도 모모톡 화면 [🧠 기억] 옆 [🎭] 버튼에서 "
                    "프롬프트·언어와 캐릭터별 성격 가중치를 한 화면에서 동시에 설정할 수 있습니다!"
                ),
                bg="#FFF1F4",
                fg="#9F1239",
                font=("Malgun Gothic", 8, "bold"),
                justify="left",
                anchor="w",
            )
            lbl_quick.pack(side="left", fill="x", expand=True, padx=(0, 10))
            self._wrap(lbl_quick, pad=180, min_wrap=220, container=quick_bar)
            tk.Button(
                quick_bar,
                text="🎭 페르소나·성격 통합 창 열기",
                command=self._open_unified_persona_dialog_from_settings,
                bg="#FB7390",
                fg="#FFFFFF",
                activebackground="#E45C7A",
                activeforeground="#FFFFFF",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=10,
                pady=5,
                cursor="hand2",
            ).pack(side="right")

        c_interp = self._card(
            parent,
            "0. 프롬프트 해석 버전 선택 (공식 원작 정사 vs 2차창작 4종)",
            keywords="프롬프트 원작 2차창작 페르소나 선톡 RP",
        )

        r_char = tk.Frame(c_interp, bg="#FFFFFF")
        r_char.pack(fill="x", pady=(0, 6))
        tk.Label(
            r_char,
            text="현재 선택 학생:",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left")
        self.lbl_tab0_char_title = tk.Label(
            r_char,
            text=f"  {self._current_character_title()}",
            bg="#FFF1F4",
            fg="#D94B6A",
            font=("Malgun Gothic", 9, "bold"),
            padx=8,
            pady=3,
        )
        self.lbl_tab0_char_title.pack(side="left", padx=(6, 0))

        r_var = tk.Frame(c_interp, bg="#FFFFFF")
        r_var.pack(fill="x", pady=3)
        tk.Label(
            r_var,
            text="프롬프트 해석 버전:",
            width=18,
            anchor="w",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left")
        self.cmb_persona_variant = ttk.Combobox(
            r_var,
            textvariable=self.persona_variant_var,
            values=list(PERSONA_VARIANT_LABELS.values()),
            state="readonly",
            width=40,
        )
        self.cmb_persona_variant.pack(side="left", fill="x", expand=True)

        chk_pro = tk.Checkbutton(
            c_interp,
            text="🎭 선톡 유도 지시문(선생님 침묵 시 먼저 말걸기) 프롬프트에 자동 포함",
            variable=self.proactive_prompt_var,
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 9),
            justify="left",
            anchor="w",
        )
        chk_pro.pack(anchor="w", fill="x", pady=(6, 4))

        r_btns = tk.Frame(c_interp, bg="#FFFFFF")
        r_btns.pack(fill="x", pady=(4, 2))
        btn_state = "normal" if self.app is not None else "disabled"
        tk.Button(
            r_btns,
            text="① 통화 프롬프트 복사 (선택 버전)",
            command=lambda: self._run_app_method("copy_jp_prompt", sync_variant=True),
            bg="#374254",
            fg="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=9,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            r_btns,
            text="② 공식 심층 RP 복사",
            command=lambda: self._run_app_method("copy_rp_chat_prompt"),
            bg="#EFF6FF",
            fg="#1D4ED8",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=9,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            r_btns,
            text="③ 공식 vs 2차창작 5종 상세보기",
            command=lambda: self._run_app_method("open_persona_inspector", release_grab=True),
            bg="#FFF1F4",
            fg="#D94B6A",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=9,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).pack(side="left")

        c_lang = self._card(
            parent,
            "🌐 학생 답변 언어 선택 (모모톡 상단 일본어/한국어 버튼과 연동)",
            keywords="답변 언어 일본어 한국어 더빙",
        )

        def _on_dlg_reply_lang_changed() -> None:
            self._on_reply_language_var_written()

        def _on_dlg_coach_changed() -> None:
            if self.jp_beginner_coach_var.get() and self.reply_language_var.get() != "ja":
                self.reply_language_var.set("ja")

        tk.Radiobutton(
            c_lang,
            text="🇯🇵 일본어 답변 (일본어 원음 · 기본)",
            variable=self.reply_language_var,
            value="ja",
            command=_on_dlg_reply_lang_changed,
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(anchor="w", fill="x")
        tk.Radiobutton(
            c_lang,
            text="🇰🇷 한국어 답변 (한국어 대화 · 한국어 더빙 보이스)",
            variable=self.reply_language_var,
            value="ko",
            command=_on_dlg_reply_lang_changed,
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(anchor="w", fill="x", pady=(2, 0))

        c_coach = self._card(
            parent,
            "🌸 서툰 일본어 눈높이 배려 모드 (페르소나 설정과 별개 ON/OFF)",
            keywords="일본어 초보 눈높이 배려 코치",
        )
        chk_coach = tk.Checkbutton(
            c_coach,
            text="🌸 일본어가 서툰 한국인 상대에게 눈높이를 맞춰 자연스럽게 대화하기 (과도한 선생·교정 말투 없음)",
            variable=self.jp_beginner_coach_var,
            command=_on_dlg_coach_changed,
            bg="#FFFFFF",
            fg="#BE185D",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        chk_coach.pack(anchor="w", fill="x")
        self._wrap(chk_coach, pad=44, min_wrap=260, container=c_coach)
        lbl_coach_desc = tk.Label(
            c_coach,
            text=(
                "• 선택한 캐릭터의 고유 페르소나·말투(반말/존댓말)·공식/2차창작 버전은 100% 그대로 유지한 채, "
                "실제 일본인이 서툰 한국인과 대화할 때처럼 쉬운 일상 어휘와 편한 문장으로 맞춰 주며 문맥으로 자연스럽게 알아듣습니다."
            ),
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            justify="left",
            anchor="w",
        )
        lbl_coach_desc.pack(anchor="w", fill="x", padx=(22, 0), pady=(3, 0))
        self._wrap(lbl_coach_desc, pad=54, min_wrap=240, container=c_coach)

        c_per = self._card(
            parent,
            "캐릭터 페르소나 사용 방식 (블루 아카이브 196인 DB vs 직접 작성 커스텀)",
            keywords="커스텀 페르소나 지시문 직접 작성 196인 DB",
        )

        rb_db = tk.Radiobutton(
            c_per,
            text="🎓 모모톡에서 선택한 블루 아카이브 196인 캐릭터 DB + 일본어 감정 디렉팅 사용 (권장)",
            variable=self.use_custom_persona_var,
            value=False,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        rb_db.pack(anchor="w", fill="x")
        self._wrap(rb_db, pad=44, min_wrap=260, container=c_per)
        rb_custom = tk.Radiobutton(
            c_per,
            text="✍️ 아래에 직접 입력한 커스텀 캐릭터 페르소나 지시문 사용 (자유 캐릭터/한국어 대화용)",
            variable=self.use_custom_persona_var,
            value=True,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            fg="#7C2D12",
            justify="left",
            anchor="w",
        )
        rb_custom.pack(anchor="w", fill="x", pady=(2, 6))
        self._wrap(rb_custom, pad=44, min_wrap=260, container=c_per)

        self.txt_persona = scrolledtext.ScrolledText(c_per, height=7, font=("Malgun Gothic", 9), wrap="word")
        self.txt_persona.pack(fill="x", expand=False)
        self.txt_persona.insert("1.0", str(self.cfg.get("custom_persona_prompt", "")))

    # ------------------------------------------------------------------ Tab 1
    def _build_tab_step1(self, parent: tk.Frame) -> None:
        if self.first_run:
            guide = tk.Frame(
                parent,
                bg="#FFF1F4",
                highlightbackground="#FB7390",
                highlightthickness=1,
                padx=12,
                pady=9,
            )
            guide.pack(fill="x", pady=(0, 8))
            tk.Label(
                guide,
                text="🚀 처음 시작하기 — 딱 2단계면 바로 통화할 수 있어요!",
                bg="#FFF1F4",
                fg="#BE123C",
                font=("Malgun Gothic", 10, "bold"),
                anchor="w",
            ).pack(fill="x")
            lbl_guide_body = tk.Label(
                guide,
                text=(
                    "① 아래 [🔑 키 발급]으로 Fish Audio API 키를 입력하거나, API 키가 없다면 [🔐 웹 크레딧 로그인 (공식 MCP OAuth)]으로 연결하세요.\n"
                    "② [💾 저장] 버튼(또는 하단 [💾 설정 저장 및 적용]) 클릭 → 학생 선택 후 [통화 시작]!\n"
                    "💡 사전 등록된 공개 보이스가 이미 연결되어 있어 별도의 음성 추출 없이 바로 통화할 수 있습니다."
                ),
                bg="#FFF1F4",
                fg="#881337",
                font=("Malgun Gothic", 8),
                justify="left",
                anchor="w",
            )
            lbl_guide_body.pack(fill="x", pady=(3, 0))
            self._wrap(lbl_guide_body, pad=32, min_wrap=240, container=guide)

        c_steam = self._card(
            parent,
            "1-A. Fish Audio 연결 (API 키 또는 공식 MCP 웹 크레딧) & 스팀 음성 추출 (선택)",
            keywords="Fish Audio API 키 스팀 음성 추출 wav 보이스 탐색",
        )

        # Keep Fish API Key entry and "🔑 키 발급" button as direct children of r_fk (grid layout)
        r_fk = tk.Frame(c_steam, bg="#FFFFFF")
        r_fk.pack(fill="x", pady=(0, 6))
        r_fk.columnconfigure(1, weight=1)
        tk.Label(
            r_fk, text="Fish Audio API Key:", width=18, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.ent_fish_key = tk.Entry(r_fk, textvariable=self.fish_key_var, show="*", width=24, font=("Consolas", 9))
        self.ent_fish_key.grid(row=0, column=1, sticky="ew", padx=(0, 5), pady=(0, 4))
        self.ent_fish_key.bind("<Return>", lambda _e: self._save_and_close())
        tk.Button(r_fk, text="👁", command=self._toggle_fish_eye, bg="#E2E8F0", width=3, cursor="hand2").grid(
            row=0, column=2, padx=(0, 4), pady=(0, 4)
        )
        tk.Button(
            r_fk, text="📋 붙여넣기", command=lambda: self._paste_into(self.fish_key_var), bg="#DCFCE7", cursor="hand2"
        ).grid(row=0, column=3, padx=(0, 4), pady=(0, 4))
        tk.Button(
            r_fk,
            text="💾 저장",
            command=self._save_and_close,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=9,
            pady=2,
            cursor="hand2",
        ).grid(row=0, column=4, pady=(0, 4))

        tk.Button(
            r_fk,
            text="🔑 키 발급",
            command=lambda: self._open_external_url("https://fish.audio/app/api-keys/"),
            bg="#DBEAFE",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        ).grid(row=1, column=1, sticky="w", padx=(0, 6))
        tk.Button(
            r_fk,
            text="🔊 보이스 탐색",
            command=lambda: self._open_external_url("https://fish.audio/discovery/"),
            bg="#F1F5F9",
            font=("Malgun Gothic", 8),
            padx=8,
            pady=2,
            cursor="hand2",
        ).grid(row=1, column=2, columnspan=3, sticky="w")

        r_ext = tk.Frame(c_steam, bg="#FFFFFF")
        r_ext.pack(fill="x", pady=(4, 2))
        tk.Button(
            r_ext,
            text="📂 스팀 음성 추출·레퍼런스 열기",
            command=lambda: self._run_app_method("open_reference_folder", release_grab=True),
            bg="#374254",
            fg="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
            state="normal" if self.app is not None else "disabled",
        ).pack(side="right", padx=(8, 0))
        lbl_ext = tk.Label(
            r_ext,
            text="(선택) 스팀 블루아카에서 직접 캐릭터 .wav 보이스를 추출할 때만 사용:",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            justify="left",
            anchor="w",
        )
        lbl_ext.pack(side="left", fill="x", expand=True)
        self._wrap(lbl_ext, pad=220, min_wrap=180, container=r_ext)

        if ENABLE_ON_DEMAND_VOICE_UI:
            r_st = tk.Frame(c_steam, bg="#FFFFFF")
            r_st.pack(fill="x", pady=(4, 4))
            tk.Label(r_st, text="스팀 블루아카 폴더:", width=18, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
                side="left"
            )
            self.ent_steam_dir = tk.Entry(r_st, textvariable=self.steam_game_dir_var, width=28, font=("Consolas", 8))
            self.ent_steam_dir.pack(side="left", fill="x", expand=True, padx=(0, 6))
            tk.Button(
                r_st,
                text="📁 폴더 지정",
                command=self._browse_steam_game_dir,
                bg="#F1F5F9",
                fg="#334155",
                font=("Malgun Gothic", 8, "bold"),
            ).pack(side="left", padx=(0, 4))
            tk.Button(
                r_st,
                text="🔄 자동 감지",
                command=self._auto_detect_steam_game_dir,
                bg="#E0F2FE",
                fg="#0369A1",
                font=("Malgun Gothic", 8, "bold"),
            ).pack(side="left")
            self.lbl_steam_dir_status = tk.Label(
                c_steam,
                text="",
                bg="#FFFFFF",
                fg="#64748B",
                font=("Malgun Gothic", 8),
                anchor="w",
                justify="left",
            )
            self.lbl_steam_dir_status.pack(fill="x", pady=(0, 6))
            self._wrap(self.lbl_steam_dir_status, pad=32, min_wrap=220, container=c_steam)
            self._refresh_steam_dir_status_label()

        c_mcp = self._card(
            parent,
            "1-A2. Fish Audio 공식 MCP 웹 크레딧 (무료 8,000 B/월) · 절약 모드 · 로컬 캐시",
            keywords="MCP OAuth 웹 크레딧 무료 절약 캐시",
        )
        mcp_btn_state = "normal" if self.app is not None else "disabled"

        r_mcp_pill = tk.Frame(c_mcp, bg="#FFFFFF")
        r_mcp_pill.pack(fill="x", pady=(0, 5))
        self.lbl_fish_mcp_status = tk.Label(
            r_mcp_pill,
            text="미연결",
            bg="#F1F5F9",
            fg="#475569",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=3,
            anchor="w",
            justify="left",
        )
        self.lbl_fish_mcp_status.pack(side="left", fill="x", expand=True)
        self._wrap(self.lbl_fish_mcp_status, pad=24, min_wrap=220, container=r_mcp_pill)

        r_mcp_st = tk.Frame(c_mcp, bg="#FFFFFF")
        r_mcp_st.pack(fill="x", pady=(0, 6))
        self.btn_fish_mcp_login = tk.Button(
            r_mcp_st,
            text="웹 크레딧 로그인 (공식 MCP OAuth)",
            command=self._fish_mcp_login_async,
            bg="#DBEAFE",
            fg="#1D4ED8",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=4,
            cursor="hand2",
            state=mcp_btn_state,
        )
        self.btn_fish_mcp_login.pack(side="left", padx=(0, 6))
        self.btn_fish_mcp_refresh = tk.Button(
            r_mcp_st,
            text="잔액 새로고침",
            command=self._fish_mcp_refresh_balance_async,
            bg="#ECFEFF",
            fg="#0E7490",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_fish_mcp_refresh.pack(side="left", padx=(0, 6))
        self.btn_fish_mcp_logout = tk.Button(
            r_mcp_st,
            text="연결 해제",
            command=self._fish_mcp_logout_clicked,
            bg="#FEE2E2",
            fg="#B91C1C",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=4,
            cursor="hand2",
            state="disabled",
        )
        self.btn_fish_mcp_logout.pack(side="left")

        r_mcp_chk1 = tk.Frame(c_mcp, bg="#FFFFFF")
        r_mcp_chk1.pack(fill="x", pady=(1, 2))
        self.chk_fish_mcp_fallback = tk.Checkbutton(
            r_mcp_chk1,
            text="API 실패 시 웹 크레딧(MCP) 자동 전환",
            variable=self.fish_mcp_fallback_var,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 8, "bold"),
        )
        self.chk_fish_mcp_fallback.pack(side="left", padx=(0, 14))
        self.chk_fish_mcp_primary = tk.Checkbutton(
            r_mcp_chk1,
            text="웹 크레딧(MCP) 우선 사용",
            variable=self.fish_mcp_primary_var,
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 8),
        )
        self.chk_fish_mcp_primary.pack(side="left")

        r_mcp_chk2 = tk.Frame(c_mcp, bg="#FFFFFF")
        r_mcp_chk2.pack(fill="x", pady=(1, 0))
        self.chk_fish_credit_saver = tk.Checkbutton(
            r_mcp_chk2,
            text="크레딧 절약 모드 (짧은 영어 태그 사용)",
            variable=self.fish_credit_saver_var,
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 8, "bold"),
        )
        self.chk_fish_credit_saver.pack(side="left", padx=(0, 14))
        self.chk_fish_tts_cache = tk.Checkbutton(
            r_mcp_chk2,
            text="로컬 TTS 캐시 사용",
            variable=self.fish_tts_cache_var,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 8),
        )
        self.chk_fish_tts_cache.pack(side="left", padx=(0, 10))
        self.btn_clear_tts_cache = tk.Button(
            r_mcp_chk2,
            text="캐시 비우기 (0.0 MB)",
            command=self._clear_tts_cache_clicked,
            bg="#F1F5F9",
            fg="#334155",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
            state=mcp_btn_state,
        )
        self.btn_clear_tts_cache.pack(side="right")

        self._refresh_fish_mcp_ui_state()
        self._refresh_tts_cache_button_label()
        # Automatically sync live web credit balance when opening Settings while already signed in
        if (
            self.app is not None
            and hasattr(self.app, "fish_mcp_refresh_balance_blocking")
            and self._get_fish_mcp_connection_status()[0]
            and not self._has_cached_fish_mcp_balance()
        ):
            self._schedule_after(120, lambda: self._fish_mcp_refresh_balance_async(silent=True))

        if (_sd_attr("colab_s2pro_backend", None) is not None) and (not is_public_release_mode()):
            c_s2 = self._card(
                parent,
                "1-A+. 🚀 선택 기능 · Google Colab Fish Audio S2-Pro 전용 서버 (기본 OFF · 2_코랩_실행하기.bat)",
                keywords="코랩 Colab S2-Pro GPU 서버 Drive 노트북 터널 반납",
            )

            lbl_s2_intro = tk.Label(
                c_s2,
                text=(
                    "Colab(A100/L4)에서 오픈소스 Fish Audio S2-Pro를 단독 실행해 기계음 없는 44.1kHz 스튜디오 원음을 무료·무제한 스트리밍합니다.\n"
                    "PC에 추출된 158명 블루 아카이브 원음·대본이 자동 업로드·캐싱되므로 별도 모델 등록 없이 전 캐릭터 즉시 사용 가능합니다.\n"
                    "💡 프로그램을 켜 둔 동안 코랩 연결을 자동 유지하고, 프로그램을 종료하면 코랩 연결 해제·GPU 반납을 자동으로 처리합니다 (비정상 종료 시 30분 안전장치)."
                ),
                bg="#FFFFFF",
                fg="#334155",
                font=("Malgun Gothic", 8),
                justify="left",
                anchor="w",
            )
            lbl_s2_intro.pack(anchor="w", fill="x", pady=(0, 6))
            self._wrap(lbl_s2_intro, pad=36, min_wrap=240, container=c_s2)

            r_s2_en = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_en.pack(fill="x", pady=(0, 5))
            self.chk_colab_s2pro = tk.Checkbutton(
                r_s2_en,
                text="Colab S2-Pro 전용 서버 우선 사용 (기본 OFF · 기본값은 Fish Audio s3-pro-free · 서버 꺼지면 자동 폴백)",
                variable=self.colab_s2pro_enabled_var,
                bg="#FFFFFF",
                fg="#0369A1",
                font=("Malgun Gothic", 8, "bold"),
                justify="left",
                anchor="w",
            )
            self.chk_colab_s2pro.pack(side="left", fill="x", expand=True)
            self._wrap(self.chk_colab_s2pro, pad=44, min_wrap=240, container=c_s2)

            r_s2_url = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_url.pack(fill="x", pady=(0, 4))
            tk.Label(
                r_s2_url, text="서버 주소(URL):", bg="#FFFFFF", fg="#0F172A", font=("Malgun Gothic", 8, "bold"), width=13, anchor="w"
            ).pack(side="left")
            self.ent_colab_s2pro_url = tk.Entry(
                r_s2_url,
                textvariable=self.colab_s2pro_url_var,
                font=("Consolas", 9),
                bg="#F8FAFC",
                fg="#0F172A",
                relief="solid",
                bd=1,
            )
            self.ent_colab_s2pro_url.pack(side="left", fill="x", expand=True, ipady=2)

            r_s2_key = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_key.pack(fill="x", pady=(0, 6))
            tk.Label(
                r_s2_key, text="인증 토큰(Key):", bg="#FFFFFF", fg="#0F172A", font=("Malgun Gothic", 8, "bold"), width=13, anchor="w"
            ).pack(side="left")
            self.ent_colab_s2pro_key = tk.Entry(
                r_s2_key,
                textvariable=self.colab_s2pro_key_var,
                show="•",
                font=("Consolas", 9),
                bg="#F8FAFC",
                fg="#0F172A",
                relief="solid",
                bd=1,
            )
            self.ent_colab_s2pro_key.pack(side="left", fill="x", expand=True, ipady=2)
            self._colab_key_shown = False

            def _toggle_colab_key() -> None:
                self._colab_key_shown = not self._colab_key_shown
                self.ent_colab_s2pro_key.configure(show="" if self._colab_key_shown else "•")

            tk.Button(
                r_s2_key,
                text="👁",
                command=_toggle_colab_key,
                bg="#F1F5F9",
                fg="#334155",
                relief="flat",
                font=("Segoe UI Emoji", 8),
                padx=6,
                pady=1,
                cursor="hand2",
            ).pack(side="left", padx=(4, 0))

            r_s2_drive = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_drive.pack(fill="x", pady=(0, 6))
            tk.Label(
                r_s2_drive, text="Drive 폴더 ID:", bg="#FFFFFF", fg="#475569", font=("Malgun Gothic", 8), width=13, anchor="w"
            ).pack(side="left")
            self.ent_colab_s2pro_folder_id = tk.Entry(
                r_s2_drive,
                textvariable=self.colab_s2pro_drive_folder_var,
                font=("Consolas", 8),
                bg="#F8FAFC",
                fg="#334155",
                relief="solid",
                bd=1,
                width=18,
            )
            self.ent_colab_s2pro_folder_id.pack(side="left", fill="x", expand=True, ipady=1, padx=(0, 8))
            tk.Label(
                r_s2_drive, text="노트북 ID:", bg="#FFFFFF", fg="#475569", font=("Malgun Gothic", 8), anchor="w"
            ).pack(side="left", padx=(0, 4))
            self.ent_colab_s2pro_notebook_id = tk.Entry(
                r_s2_drive,
                textvariable=self.colab_s2pro_notebook_id_var,
                font=("Consolas", 8),
                bg="#F8FAFC",
                fg="#334155",
                relief="solid",
                bd=1,
                width=18,
            )
            self.ent_colab_s2pro_notebook_id.pack(side="left", fill="x", expand=True, ipady=1)

            lbl_s2_note = tk.Label(
                c_s2,
                text="※ 선택 입력: 개인 Google Drive 폴더 ID / Colab 노트북 ID를 저장해 두면 2_코랩_실행하기.bat 에서 원클릭 자동 연결됩니다 (공개 배포 기본값: 비어 있음).",
                bg="#FFFFFF",
                fg="#64748B",
                font=("Malgun Gothic", 7),
                justify="left",
                anchor="w",
            )
            lbl_s2_note.pack(anchor="w", fill="x", pady=(0, 6))
            self._wrap(lbl_s2_note, pad=36, min_wrap=240, container=c_s2)

            r_s2_btn = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_btn.pack(fill="x", pady=(0, 4))
            self.btn_colab_s2pro_open = tk.Button(
                r_s2_btn,
                text="☁️ Colab 서버 노트북 열기",
                command=self._open_colab_nb_safe,
                bg="#E0F2FE",
                fg="#0369A1",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=9,
                pady=4,
                cursor="hand2",
            )
            self.btn_colab_s2pro_open.pack(side="left", padx=(0, 6))
            self.btn_colab_s2pro_paste = tk.Button(
                r_s2_btn,
                text="📋 연결 정보 붙여넣기",
                command=self._colab_s2pro_paste_bundle,
                bg="#FEF3C7",
                fg="#92400E",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=9,
                pady=4,
                cursor="hand2",
            )
            self.btn_colab_s2pro_paste.pack(side="left", padx=(0, 6))
            self.btn_colab_s2pro_auto = tk.Button(
                r_s2_btn,
                text="🔄 Drive에서 주소 자동 가져오기",
                command=self._colab_s2pro_auto_discover_async,
                bg="#DCFCE7",
                fg="#166534",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=9,
                pady=4,
                cursor="hand2",
            )
            self.btn_colab_s2pro_auto.pack(side="left", padx=(0, 6))

            r_s2_btn2 = tk.Frame(c_s2, bg="#FFFFFF")
            r_s2_btn2.pack(fill="x", pady=(0, 4))
            self.btn_colab_s2pro_test = tk.Button(
                r_s2_btn2,
                text="🧪 연결 테스트",
                command=self._colab_s2pro_test_health_async,
                bg="#F1F5F9",
                fg="#0F172A",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=9,
                pady=4,
                cursor="hand2",
            )
            self.btn_colab_s2pro_test.pack(side="left", padx=(0, 6))
            self.btn_colab_s2pro_shutdown = tk.Button(
                r_s2_btn2,
                text="🛑 코랩 GPU 반납",
                command=self._colab_s2pro_shutdown_gpu_async,
                bg="#FFE4E6",
                fg="#BE123C",
                activebackground="#FECDD3",
                activeforeground="#9F1239",
                relief="flat",
                font=("Malgun Gothic", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            )
            self.btn_colab_s2pro_shutdown.pack(side="left")

            lbl_s2_status = tk.Label(
                c_s2,
                textvariable=self.colab_s2pro_status_var,
                bg="#FFFFFF",
                fg="#0F766E",
                font=("Malgun Gothic", 8, "bold"),
                justify="left",
                anchor="w",
            )
            lbl_s2_status.pack(anchor="w", fill="x", pady=(2, 0))
            self._wrap(lbl_s2_status, pad=36, min_wrap=240, container=c_s2)

        c_gem = self._card(
            parent,
            "1-B. AI 대화 엔진 선택 (제미니 · 클로드 · 챗지피티) & 로그인 인증",
            keywords="AI 제미니 Gemini 클로드 Claude 챗지피티 ChatGPT OpenAI 브라우저 로그인 API 키",
        )

        r_prov = tk.Frame(c_gem, bg="#FFFFFF")
        r_prov.pack(fill="x", pady=(0, 6))
        tk.Label(
            r_prov,
            text="사용할 AI:",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left", padx=(0, 8))
        for p_code, p_fg in (("gemini", "#0F766E"), ("claude", "#C2410C"), ("chatgpt", "#1D4ED8")):
            tk.Radiobutton(
                r_prov,
                text=AI_PROVIDER_LABELS[p_code],
                variable=self.ai_provider_var,
                value=p_code,
                command=self._on_ai_provider_ui_changed,
                bg="#FFFFFF",
                fg=p_fg,
                font=("Malgun Gothic", 9, "bold"),
            ).pack(side="left", padx=(0, 12))

        self.rb_backend_browser = tk.Radiobutton(
            c_gem,
            text="🌐 전용 브라우저 연동 — gemini.google.com 웹 로그인 (기본 · 권장 · 무료 계정 안정)",
            variable=self.gemini_backend_var,
            value="browser",
            command=self._on_backend_mode_changed,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            fg="#0F766E",
            justify="left",
            anchor="w",
        )
        self.rb_backend_browser.pack(anchor="w", fill="x")
        self._wrap(self.rb_backend_browser, pad=44, min_wrap=240, container=c_gem)
        self.rb_backend_api = tk.Radiobutton(
            c_gem,
            text="⚡ 공식 Gemini API 연동 — Google AI Studio 키 (고급 사용자용 · 한도/과금 주의)",
            variable=self.gemini_backend_var,
            value="api",
            command=self._on_backend_mode_changed,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
            fg="#B45309",
            justify="left",
            anchor="w",
        )
        self.rb_backend_api.pack(anchor="w", fill="x", pady=(2, 6))
        self._wrap(self.rb_backend_api, pad=44, min_wrap=240, container=c_gem)

        self.lbl_browser_default_hint = tk.Label(
            c_gem,
            text=(
                "✅ 기본 권장 모드: 별도의 AI API 키가 필요하지 않습니다!\n"
                "• 아래 [🌐 제미니 창 보기/숨기기] 또는 통화 시작 시 열리는 전용 웹 창에서 "
                "한 번만 로그인하면 한도 초과(429)·과금 걱정 없이 안정적으로 대화할 수 있습니다."
            ),
            bg="#ECFDF5",
            fg="#065F46",
            highlightbackground="#A7F3D0",
            highlightthickness=1,
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            padx=10,
            pady=6,
        )
        self._wrap(self.lbl_browser_default_hint, pad=54, min_wrap=240, container=c_gem)

        self.lbl_api_warning_banner = tk.Label(
            c_gem,
            text=(
                "⚠️ 공식 API 모드 주의: 일반/무료 계정은 기본값인 웹 로그인 모드가 가장 안정적입니다.\n"
                "• 무료 Google AI Studio 키는 분당/일일 한도(RPM·RPD)로 지연·중단될 수 있으며, "
                "결제(Billing) 연결 Gemini 및 Claude/OpenAI API 키는 사용량에 따라 요금이 청구됩니다. "
                "발급 키는 외부 공유 금지(로컬 암호화 저장)."
            ),
            bg="#FEF3C7",
            fg="#92400E",
            highlightbackground="#F59E0B",
            highlightthickness=1,
            font=("Malgun Gothic", 8, "bold"),
            justify="left",
            anchor="w",
            padx=10,
            pady=6,
        )
        self._wrap(self.lbl_api_warning_banner, pad=54, min_wrap=240, container=c_gem)

        self._api_key_rows_host = tk.Frame(c_gem, bg="#FFFFFF")

        # Gemini API Key row (always instantiated with show="*")
        self._row_gem_key = tk.Frame(self._api_key_rows_host, bg="#FFFFFF")
        tk.Label(self._row_gem_key, text="Gemini API Key (선택):", width=19, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9)).pack(
            side="left"
        )
        self.ent_gem_key = tk.Entry(self._row_gem_key, textvariable=self.gemini_key_var, show="*", width=20, font=("Consolas", 9))
        self.ent_gem_key.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.ent_gem_key.bind("<Return>", lambda _e: self._save_and_close())
        tk.Button(self._row_gem_key, text="👁", command=self._toggle_gem_eye, bg="#E2E8F0", width=3, cursor="hand2").pack(side="left", padx=(0, 4))
        tk.Button(self._row_gem_key, text="📋", command=lambda: self._paste_into(self.gemini_key_var), bg="#DCFCE7", width=3, cursor="hand2").pack(
            side="left", padx=(0, 4)
        )
        self.btn_fetch_api_models = tk.Button(
            self._row_gem_key,
            text="🔄 API 모델 조회",
            command=lambda: self._fetch_api_models_async("gemini"),
            bg="#E0F2FE",
            fg="#0369A1",
            cursor="hand2",
        )
        self.btn_fetch_api_models.pack(side="left", padx=(0, 4))
        self.btn_gem_key_portal = tk.Button(
            self._row_gem_key,
            text="🔑 키 발급",
            command=lambda: self._open_api_key_portal_with_warning("gemini", "https://aistudio.google.com/apikey"),
            bg="#DBEAFE",
            cursor="hand2",
        )
        self.btn_gem_key_portal.pack(side="left")

        # Claude API Key row (always instantiated with show="*")
        self._row_claude_key = tk.Frame(self._api_key_rows_host, bg="#FFFFFF")
        tk.Label(self._row_claude_key, text="Claude API Key (선택):", width=19, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9)).pack(
            side="left"
        )
        self.ent_claude_key = tk.Entry(self._row_claude_key, textvariable=self.claude_key_var, show="*", width=20, font=("Consolas", 9))
        self.ent_claude_key.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.ent_claude_key.bind("<Return>", lambda _e: self._save_and_close())
        tk.Button(self._row_claude_key, text="👁", command=self._toggle_claude_eye, bg="#E2E8F0", width=3, cursor="hand2").pack(side="left", padx=(0, 4))
        tk.Button(self._row_claude_key, text="📋", command=lambda: self._paste_into(self.claude_key_var), bg="#DCFCE7", width=3, cursor="hand2").pack(
            side="left", padx=(0, 4)
        )
        self.btn_fetch_claude_models = tk.Button(
            self._row_claude_key,
            text="🔄 API 모델 조회",
            command=lambda: self._fetch_api_models_async("claude"),
            bg="#FFEDD5",
            fg="#9A3412",
            cursor="hand2",
        )
        self.btn_fetch_claude_models.pack(side="left", padx=(0, 4))
        self.btn_claude_key_portal = tk.Button(
            self._row_claude_key,
            text="🔑 키 발급",
            command=lambda: self._open_api_key_portal_with_warning("claude", "https://platform.claude.com/settings/keys"),
            bg="#FFEDD5",
            cursor="hand2",
        )
        self.btn_claude_key_portal.pack(side="left")

        # OpenAI / ChatGPT API Key row (always instantiated with show="*")
        self._row_openai_key = tk.Frame(self._api_key_rows_host, bg="#FFFFFF")
        tk.Label(self._row_openai_key, text="OpenAI API Key (선택):", width=19, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9)).pack(
            side="left"
        )
        self.ent_openai_key = tk.Entry(self._row_openai_key, textvariable=self.openai_key_var, show="*", width=20, font=("Consolas", 9))
        self.ent_openai_key.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.ent_openai_key.bind("<Return>", lambda _e: self._save_and_close())
        tk.Button(self._row_openai_key, text="👁", command=self._toggle_openai_eye, bg="#E2E8F0", width=3, cursor="hand2").pack(side="left", padx=(0, 4))
        tk.Button(self._row_openai_key, text="📋", command=lambda: self._paste_into(self.openai_key_var), bg="#DCFCE7", width=3, cursor="hand2").pack(
            side="left", padx=(0, 4)
        )
        self.btn_fetch_openai_models = tk.Button(
            self._row_openai_key,
            text="🔄 API 모델 조회",
            command=lambda: self._fetch_api_models_async("chatgpt"),
            bg="#E0F2FE",
            fg="#1E40AF",
            cursor="hand2",
        )
        self.btn_fetch_openai_models.pack(side="left", padx=(0, 4))
        self.btn_openai_key_portal = tk.Button(
            self._row_openai_key,
            text="🔑 키 발급",
            command=lambda: self._open_api_key_portal_with_warning("chatgpt", "https://platform.openai.com/api-keys"),
            bg="#DBEAFE",
            cursor="hand2",
        )
        self.btn_openai_key_portal.pack(side="left")

        self._row_br_controls = tk.Frame(c_gem, bg="#FFFFFF")
        r_br = self._row_br_controls
        btn_state = "normal" if self.app is not None else "disabled"
        self.lbl_br_login = tk.Label(
            r_br,
            text="전용 브라우저 로그인 관리:",
            bg="#FFFFFF",
            fg="#475569",
            font=("Malgun Gothic", 9, "bold"),
        )
        self.lbl_br_login.pack(side="left")
        self.btn_br_toggle = tk.Button(
            r_br,
            text="🌐 제미니 창 보기/숨기기",
            command=self._open_active_provider_browser,
            bg="#E0F2FE",
            fg="#0369A1",
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
            state=btn_state,
        )
        self.btn_br_toggle.pack(side="left", padx=(10, 6))
        self.btn_br_login_confirm = tk.Button(
            r_br,
            text="✅ 로그인 완료 확인",
            command=self._confirm_active_provider_login,
            bg="#DCFCE7",
            fg="#166534",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
            state=btn_state,
        )
        self.btn_br_login_confirm.pack(side="left")
        self._apply_provider_step1_ui(self._active_provider_ui)

    def _rebuild_alt_voice_controls(self) -> None:
        """Dynamically rebuild Tab 2 dual-voice controls (showing KR top / JP bottom) for the active character."""
        self._clear_alt_voice_traces()
        self._alt_voice_status_labels.clear()
        container = getattr(self, "_alt_voice_container", None)
        if container is not None:
            for child in list(container.winfo_children()):
                try:
                    child.destroy()
                except Exception:
                    pass

        cid = self._current_character_id()
        rlang = self._get_reply_lang()
        raw_kr = self.cfg.get("saved_voices_kr")
        raw_jp = self.cfg.get("saved_voices")
        saved_kr = raw_kr if isinstance(raw_kr, dict) else {}
        saved_jp = raw_jp if isinstance(raw_jp, dict) else {}

        cur_ch = getattr(self.app, "current_char", None) if self.app is not None else None
        if (not isinstance(cur_ch, dict) or str(cur_ch.get("id") or "") != cid) and self.app is not None:
            chars_map = getattr(self.app, "characters", None)
            if isinstance(chars_map, dict) and isinstance(chars_map.get(cid), dict):
                cur_ch = chars_map[cid]

        new_specs: list[tuple[str, str, str]] = []
        new_vars: dict[str, tk.StringVar] = {}
        new_kr_vars: dict[str, tk.StringVar] = {}
        new_jp_vars: dict[str, tk.StringVar] = {}
        if isinstance(cur_ch, dict) and isinstance(cur_ch.get("alt_voice_personas"), dict):
            for ak, spec in cur_ch["alt_voice_personas"].items():
                if not isinstance(spec, dict):
                    continue
                slot_id = str(spec.get("voice_slot_id") or f"{cid}_{ak.capitalize()}").strip()
                lbl_kr = str(spec.get("label_kr") or ak).strip()
                new_specs.append((str(ak), slot_id, lbl_kr))
                init_kr = str(saved_kr.get(slot_id) or "")
                init_jp = str(saved_jp.get(slot_id) or "")
                v_kr = tk.StringVar(master=self, value=init_kr)
                v_jp = tk.StringVar(master=self, value=init_jp)
                v_act = tk.StringVar(master=self, value=(init_kr if rlang == "ko" else init_jp))
                new_kr_vars[slot_id] = v_kr
                new_jp_vars[slot_id] = v_jp
                new_vars[slot_id] = v_act

                def _make_alt_lang_cb(sid: str, is_kr_slot: bool) -> Callable[..., None]:
                    def _cb(*_a: object) -> None:
                        self._refresh_voice_ref_status_ui()
                        if self._syncing_alt_vars:
                            return
                        if (self._voice_editor_lang == "ko") == is_kr_slot:
                            src = self._alt_voice_kr_vars.get(sid) if is_kr_slot else self._alt_voice_jp_vars.get(sid)
                            dst = self._alt_voice_vars.get(sid)
                            if src is not None and dst is not None:
                                self._syncing_alt_vars = True
                                try:
                                    dst.set(src.get())
                                finally:
                                    self._syncing_alt_vars = False

                    return _cb

                def _make_alt_act_cb(sid: str) -> Callable[..., None]:
                    def _cb(*_a: object) -> None:
                        if self._syncing_alt_vars:
                            return
                        src = self._alt_voice_vars.get(sid)
                        dst = (
                            self._alt_voice_kr_vars.get(sid)
                            if self._voice_editor_lang == "ko"
                            else self._alt_voice_jp_vars.get(sid)
                        )
                        if src is not None and dst is not None:
                            self._syncing_alt_vars = True
                            try:
                                dst.set(src.get())
                            finally:
                                self._syncing_alt_vars = False
                        self._refresh_voice_ref_status_ui()

                    return _cb

                for var_obj, cb_fn in (
                    (v_kr, _make_alt_lang_cb(slot_id, True)),
                    (v_jp, _make_alt_lang_cb(slot_id, False)),
                    (v_act, _make_alt_act_cb(slot_id)),
                ):
                    try:
                        tok = var_obj.trace_add("write", cb_fn)
                        self._alt_voice_trace_tokens.append((var_obj, tok))
                    except Exception:
                        pass

        self._alt_voice_specs = new_specs
        self._alt_voice_vars = new_vars
        self._alt_voice_kr_vars = new_kr_vars
        self._alt_voice_jp_vars = new_jp_vars

        if container is None:
            return
        if not self._alt_voice_specs:
            try:
                container.pack_forget()
            except Exception:
                pass
            self._refresh_tab_scroll(2, defer=True)
            return

        container.pack(fill="x", pady=(2, 0))
        btn_state = "normal" if self.app is not None else "disabled"
        for ak, slot_id, lbl_kr in self._alt_voice_specs:
            alt_kr_var = self._alt_voice_kr_vars[slot_id]
            alt_jp_var = self._alt_voice_jp_vars[slot_id]
            alt_act_var = self._alt_voice_vars[slot_id]
            r_alt = tk.Frame(container, bg="#FFF7FA", padx=8, pady=5, highlightbackground="#FBCFE8", highlightthickness=1)
            r_alt.pack(fill="x", pady=(6, 0))

            r_alt_hdr = tk.Frame(r_alt, bg="#FFF7FA")
            r_alt_hdr.pack(fill="x", pady=(0, 4))
            tk.Label(
                r_alt_hdr,
                text=f"🎭 보조 보이스 [{lbl_kr}] ({slot_id})",
                bg="#FFF7FA",
                fg="#BE185D",
                font=("Malgun Gothic", 8, "bold"),
                anchor="w",
            ).pack(side="left")
            tk.Button(
                r_alt_hdr,
                text="🔊 테스트" if ENABLE_ON_DEMAND_VOICE_UI else "🔊 보조 보이스 테스트",
                command=lambda k=ak, s=slot_id, v=alt_act_var: self._test_alt_voice(k, s, v),
                bg="#FCE7F3",
                fg="#9D174D",
                font=("Malgun Gothic", 8, "bold"),
                relief="flat",
                padx=7 if ENABLE_ON_DEMAND_VOICE_UI else 8,
                pady=1,
                state=btn_state,
            ).pack(side="right")
            if ENABLE_ON_DEMAND_VOICE_UI:
                tk.Button(
                    r_alt_hdr,
                    text="✨ 자동 생성",
                    command=lambda k=ak, s=slot_id: self._auto_create_alt_voice(k, s),
                    bg="#FFF1F4",
                    fg="#D94B6A",
                    font=("Malgun Gothic", 8, "bold"),
                    relief="flat",
                    padx=7,
                    pady=1,
                    state=btn_state,
                ).pack(side="right", padx=(0, 4))

            for lang_key, lang_label, lang_var in (
                ("kr", "🇰🇷 KR:", alt_kr_var),
                ("jp", "🇯🇵 JP:", alt_jp_var),
            ):
                sub_row = tk.Frame(r_alt, bg="#FFF7FA")
                sub_row.pack(fill="x", pady=(0, 2 if lang_key == "kr" else 0))
                tk.Label(
                    sub_row,
                    text=lang_label,
                    width=8,
                    anchor="w",
                    bg="#FFF7FA",
                    fg="#9D174D",
                    font=("Malgun Gothic", 8, "bold"),
                ).pack(side="left")
                b_txt, b_bg, b_fg = self._voice_ref_badge_style(lang_var.get())
                lbl_badge = tk.Label(
                    sub_row,
                    text=b_txt,
                    width=9,
                    anchor="center",
                    bg=b_bg,
                    fg=b_fg,
                    font=("Malgun Gothic", 8, "bold"),
                    padx=3,
                    pady=1,
                )
                lbl_badge.pack(side="left", padx=(0, 6))
                self._alt_voice_status_labels[(slot_id, lang_key)] = lbl_badge
                tk.Entry(sub_row, textvariable=lang_var, width=30, font=("Consolas", 8)).pack(
                    side="left", fill="x", expand=True, padx=(0, 5)
                )
                tk.Button(
                    sub_row,
                    text="📋 붙여넣기",
                    command=lambda v=lang_var: self._paste_into(v, clean_ref=True),
                    bg="#DCFCE7",
                    fg="#166534",
                    font=("Malgun Gothic", 8),
                    relief="flat",
                    padx=6,
                    pady=1,
                ).pack(side="left")

            lbl_alt_note = tk.Label(
                container,
                text=(
                    f"  └ 대화 중 `[VOICE:{ak}]` 연출 시 자동으로 이 보이스({slot_id})로 전환됩니다. "
                    "(일괄 자동화 실행 시 자동 추출·업로드 · 미연결 시에도 로컬 Zero-Shot 자동 작동)"
                ),
                bg="#FFFFFF",
                fg="#9D174D",
                font=("Malgun Gothic", 8),
                anchor="w",
                justify="left",
            )
            lbl_alt_note.pack(anchor="w", fill="x", pady=(2, 0))
            self._wrap(lbl_alt_note, pad=36, min_wrap=220, container=container)
        self._refresh_tab_scroll(2, defer=True)

    # ------------------------------------------------------------------ Tab 2
    def _build_tab_step2(self, parent: tk.Frame) -> None:
        c_voice = self._card(
            parent,
            f"2-A. 캐릭터별 Voice Reference ID 설정 — [{self._current_character_title()}]",
            keywords="보이스 Voice Reference ID KR JP 보조 보이스 검색 테스트 일괄 자동화",
        )
        self._card_voice_step2 = c_voice

        # Top row: KR Voice Reference ID
        self._row_ref_kr = tk.Frame(
            c_voice,
            bg="#F8FAFC",
            padx=8,
            pady=5,
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )
        self._row_ref_kr.pack(fill="x", pady=(2, 4))
        self._lbl_ref_kr_title = tk.Label(
            self._row_ref_kr,
            text="🇰🇷 KR Voice Reference ID:",
            width=21,
            anchor="w",
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
        )
        self._lbl_ref_kr_title.pack(side="left")
        self.lbl_ref_kr_status = tk.Label(
            self._row_ref_kr,
            text="⬜ 미등록",
            width=9,
            anchor="center",
            bg="#E2E8F0",
            fg="#475569",
            font=("Malgun Gothic", 8, "bold"),
            padx=4,
            pady=2,
        )
        self.lbl_ref_kr_status.pack(side="left", padx=(0, 6))
        self.ent_ref_kr = tk.Entry(self._row_ref_kr, textvariable=self.ref_id_kr_var, width=22, font=("Consolas", 9))
        self.ent_ref_kr.pack(side="left", fill="x", expand=True, padx=(0, 6))
        tk.Button(
            self._row_ref_kr,
            text="📋 URL 붙여넣기",
            command=lambda: self._paste_into(self.ref_id_kr_var, clean_ref=True),
            bg="#DCFCE7",
            fg="#166534",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        ).pack(side="left")

        # Bottom row: JP Voice Reference ID
        self._row_ref_jp = tk.Frame(
            c_voice,
            bg="#F8FAFC",
            padx=8,
            pady=5,
            highlightbackground="#E2E8F0",
            highlightthickness=1,
        )
        self._row_ref_jp.pack(fill="x", pady=(0, 3))
        self._lbl_ref_jp_title = tk.Label(
            self._row_ref_jp,
            text="🇯🇵 JP Voice Reference ID:",
            width=21,
            anchor="w",
            bg="#F8FAFC",
            fg="#334155",
            font=("Malgun Gothic", 9, "bold"),
        )
        self._lbl_ref_jp_title.pack(side="left")
        self.lbl_ref_jp_status = tk.Label(
            self._row_ref_jp,
            text="⬜ 미등록",
            width=9,
            anchor="center",
            bg="#E2E8F0",
            fg="#475569",
            font=("Malgun Gothic", 8, "bold"),
            padx=4,
            pady=2,
        )
        self.lbl_ref_jp_status.pack(side="left", padx=(0, 6))
        self.ent_ref_jp = tk.Entry(self._row_ref_jp, textvariable=self.ref_id_jp_var, width=22, font=("Consolas", 9))
        self.ent_ref_jp.pack(side="left", fill="x", expand=True, padx=(0, 6))
        tk.Button(
            self._row_ref_jp,
            text="📋 URL 붙여넣기",
            command=lambda: self._paste_into(self.ref_id_jp_var, clean_ref=True),
            bg="#DCFCE7",
            fg="#166534",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
        ).pack(side="left")

        # 2x2 action button grid so all 4 buttons fit cleanly at any dialog width
        r_act = tk.Frame(c_voice, bg="#FFFFFF")
        r_act.pack(fill="x", pady=(6, 2))
        r_act.columnconfigure(0, weight=1, uniform="voice_act")
        r_act.columnconfigure(1, weight=1, uniform="voice_act")
        btn_state = "normal" if self.app is not None else "disabled"
        tk.Button(
            r_act,
            text="🔍 인기 보이스 검색",
            command=lambda: self._run_app_method("open_voice_search_dialog", release_grab=True),
            bg="#EFF6FF",
            fg="#1D4ED8",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
        tk.Button(
            r_act,
            text="✨ 스팀 원본 업로드 · 전용 모델 자동 생성",
            command=self._auto_create_current_voice,
            bg="#FFF1F4",
            fg="#D94B6A",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 4))
        tk.Button(
            r_act,
            text="🔊 시그니처 대사 테스트",
            command=self._test_current_voice,
            bg="#ECFDF5",
            fg="#047857",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).grid(row=1, column=0, sticky="ew", padx=(0, 4))
        tk.Button(
            r_act,
            text="🚀 전 캐릭터 일괄 자동화 (JP/KR)",
            command=self._open_batch_voice_dialog,
            bg="#FB7390",
            fg="#FFFFFF",
            activebackground="#E45C7A",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Malgun Gothic", 9, "bold"),
            padx=11,
            pady=5,
            cursor="hand2",
            state=btn_state,
        ).grid(row=1, column=1, sticky="ew", padx=(4, 0))

        self.lbl_voice_ref_hint = tk.Label(
            c_voice,
            text="",
            bg="#FFFFFF",
            fg="#64748B",
            font=("Malgun Gothic", 8),
            anchor="w",
            justify="left",
        )
        self.lbl_voice_ref_hint.pack(anchor="w", fill="x", pady=(5, 4 if ENABLE_ON_DEMAND_VOICE_UI else 0))
        self._wrap(self.lbl_voice_ref_hint, pad=36, min_wrap=240, container=c_voice)

        if ENABLE_ON_DEMAND_VOICE_UI:
            r_auto_opt = tk.Frame(c_voice, bg="#F8FAFC", padx=8, pady=5, highlightbackground="#E2E8F0", highlightthickness=1)
            r_auto_opt.pack(fill="x", pady=(2, 2))
            tk.Label(
                r_auto_opt,
                text="원클릭 생성 공개범위:",
                bg="#F8FAFC",
                fg="#334155",
                font=("Malgun Gothic", 8, "bold"),
            ).pack(side="left", padx=(0, 5))
            ttk.Combobox(
                r_auto_opt,
                textvariable=self.auto_voice_vis_var,
                values=list(AUTO_VOICE_VISIBILITY_LABELS.values()),
                width=26,
                state="readonly",
            ).pack(side="left", fill="x", expand=True, padx=(0, 10))
            tk.Label(
                r_auto_opt,
                text="음질:",
                bg="#F8FAFC",
                fg="#334155",
                font=("Malgun Gothic", 8, "bold"),
            ).pack(side="left", padx=(0, 4))
            ttk.Combobox(
                r_auto_opt,
                textvariable=self.auto_voice_prof_var,
                values=list(AUTO_VOICE_PROFILE_LABELS.values()),
                width=20,
                state="readonly",
            ).pack(side="left")

        # Dual-voice alt persona controls (e.g. Kisaki <-> Kiki real-time sentence voice switching)
        self._alt_voice_container = tk.Frame(c_voice, bg="#FFFFFF")
        self._rebuild_alt_voice_controls()
        self._refresh_voice_ref_status_ui()

        c_dir = self._card(
            parent,
            "2-B. Fish Audio 합성 엔진 · 응답 속도 · 감정/억양 디렉팅",
            keywords="합성 엔진 스트리밍 속도 음량 볼륨 감정 억양 디렉팅 텐션",
        )

        r_eng1 = tk.Frame(c_dir, bg="#FFFFFF")
        r_eng1.pack(fill="x", pady=3)
        tk.Label(r_eng1, text="음성 합성 엔진(model):", width=20, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        active_fish_headers = list(
            PUBLIC_FISH_MODEL_HEADERS if is_public_release_mode() else FISH_MODEL_HEADERS
        )
        ttk.Combobox(
            r_eng1,
            textvariable=self.fish_model_hdr_var,
            values=active_fish_headers,
            width=22,
            state="readonly",
        ).pack(side="left")
        tk.Label(
            r_eng1,
            text=(" (s3-pro-free 전용 · 무료)" if is_public_release_mode() else " (기본값: s3-pro-free)"),
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 8, "bold"),
        ).pack(side="left", padx=(6, 0))

        r_eng2 = tk.Frame(c_dir, bg="#FFFFFF")
        r_eng2.pack(fill="x", pady=3)
        tk.Label(r_eng2, text="스트리밍 모드:", width=20, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        ttk.Combobox(
            r_eng2,
            textvariable=self.speed_mode_var,
            values=list(SPEED_MODE_LABELS.values()),
            width=36,
            state="readonly",
        ).pack(side="left", fill="x", expand=True)

        r_vol = tk.Frame(c_dir, bg="#FFFFFF")
        r_vol.pack(fill="x", pady=(6, 3))
        tk.Label(r_vol, text="캐릭터 출력 음량:", width=20, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        self.lbl_vol_pct = tk.Label(
            r_vol,
            text=f"{int(round(self.vol_var.get() * 100))}%",
            width=6,
            bg="#FFFFFF",
            fg="#D94B6A",
            font=("Malgun Gothic", 9, "bold"),
        )
        self.lbl_vol_pct.pack(side="left")
        tk.Scale(
            r_vol,
            from_=0.10,
            to=2.00,
            resolution=0.05,
            orient="horizontal",
            variable=self.vol_var,
            showvalue=False,
            bg="#FFFFFF",
            highlightthickness=0,
            length=260,
            command=lambda v: self.lbl_vol_pct.configure(text=f"{int(round(float(v) * 100))}%"),
        ).pack(side="left", fill="x", expand=True, padx=(4, 8))

        r_boost = tk.Frame(c_dir, bg="#FFFFFF")
        r_boost.pack(fill="x", pady=3)
        tk.Label(r_boost, text="연기 텐션/억양 강도:", width=20, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        ttk.Combobox(
            r_boost,
            textvariable=self.boost_preset_var,
            values=list(BOOST_PRESET_LABELS.values()),
            width=32,
            state="readonly",
        ).pack(side="left", fill="x", expand=True)

        chk_emo = tk.Checkbutton(
            c_dir,
            text="🎭 문맥 · 대사 분석 기반 자동 감정/억양 디렉팅 (v4 엔진 + 정밀패치 스파이크/속삭임 적용)",
            variable=self.auto_emotion_var,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        chk_emo.pack(anchor="w", fill="x", pady=(6, 0))
        self._wrap(chk_emo, pad=44, min_wrap=240, container=c_dir)

    # ------------------------------------------------------------------ Tab 3
    def _build_tab_step3(self, parent: tk.Frame) -> None:
        c_mode = self._card(
            parent,
            "3-A. PC 마이크 직통 AI 보이스 통화 & 오디오 장치",
            keywords="통화 방식 Mode 1 마이크 출력 장치 이어폰 스피커 STT VAD Whisper 음성인식 잡음 차단 숨소리 키보드 끼어들기 보호",
        )

        lbl_m1_info = tk.Label(
            c_mode,
            text="🎤 PC 마이크 직통 AI 컴패니언 통화 (별도 가상 오디오 케이블 불필요)",
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        lbl_m1_info.pack(anchor="w", fill="x", pady=(0, 6))
        self._wrap(lbl_m1_info, pad=28, min_wrap=240, container=c_mode)

        out_vals = list(getattr(self.app, "primary_outputs", []) or [])
        mic_vals = list(getattr(self.app, "mic_inputs", []) or [])
        trig_vals = list(getattr(self.app, "trigger_outputs", []) or [])

        r_dev1 = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev1.pack(fill="x", pady=2)
        tk.Label(r_dev1, text="출력 장치 (이어폰/스피커):", width=22, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        self.cmb_set_out = ttk.Combobox(r_dev1, textvariable=self.primary_out_var, values=out_vals, width=28, state="readonly")
        self.cmb_set_out.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Button(
            r_dev1,
            text="🔄 장치 새로고침",
            command=self._refresh_app_devices,
            bg="#F1F5F9",
            fg="#334155",
            relief="flat",
            padx=8,
            pady=2,
            cursor="hand2",
            state="normal" if self.app is not None else "disabled",
        ).pack(side="left")

        if self.app is not None and hasattr(self.app, "lbl_gpu_status") and self.app.lbl_gpu_status is not None:
            try:
                gpu_txt = str(self.app.lbl_gpu_status.cget("text") or "").strip()
            except Exception:
                gpu_txt = ""
            if gpu_txt:
                r_gpu = tk.Frame(c_mode, bg="#FFFFFF")
                r_gpu.pack(fill="x", pady=(1, 3))
                tk.Label(r_gpu, text="", width=22, bg="#FFFFFF").pack(side="left")
                self.lbl_settings_gpu = tk.Label(
                    r_gpu,
                    text=gpu_txt,
                    bg="#0F172A",
                    fg="#86EFAC" if "준비" in gpu_txt or "CUDA" in gpu_txt else "#FDE047",
                    font=("Malgun Gothic", 8, "bold"),
                    padx=8,
                    pady=2,
                )
                self.lbl_settings_gpu.pack(side="left")

        r_dev2 = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev2.pack(fill="x", pady=2)
        tk.Label(r_dev2, text="PC 마이크 입력:", width=22, anchor="w", bg="#FFFFFF", font=("Malgun Gothic", 9, "bold")).pack(
            side="left"
        )
        self.cmb_set_mic = ttk.Combobox(r_dev2, textvariable=self.mic_input_var, values=mic_vals, width=28, state="readonly")
        self.cmb_set_mic.pack(side="left", fill="x", expand=True)

        r_dev4a = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev4a.pack(fill="x", pady=2)
        tk.Label(r_dev4a, text="STT 음성인식 언어:", width=22, anchor="w", bg="#FFFFFF").pack(side="left")
        ttk.Combobox(
            r_dev4a,
            textvariable=self.stt_lang_var,
            values=list(STT_LANG_LABELS.values()),
            width=28,
            state="readonly",
        ).pack(side="left", fill="x", expand=True)

        r_dev4b = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev4b.pack(fill="x", pady=2)
        tk.Label(r_dev4b, text="VAD 마이크 민감도:", width=22, anchor="w", bg="#FFFFFF").pack(side="left")
        ttk.Combobox(
            r_dev4b,
            textvariable=self.vad_preset_var,
            values=list(VAD_PRESETS.keys()),
            width=28,
            state="readonly",
        ).pack(side="left", fill="x", expand=True)

        r_dev4c = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev4c.pack(fill="x", pady=2)
        tk.Label(r_dev4c, text="마이크 잡음·끼어들기 보호:", width=22, anchor="w", bg="#FFFFFF").pack(side="left")
        self.cmb_barge_in_guard = ttk.Combobox(
            r_dev4c,
            textvariable=self.mic_barge_in_guard_var,
            values=list(MIC_BARGE_IN_GUARD_LABELS.values()),
            width=28,
            state="readonly",
        )
        self.cmb_barge_in_guard.pack(side="left", fill="x", expand=True)

        r_dev5 = tk.Frame(c_mode, bg="#FFFFFF")
        r_dev5.pack(fill="x", pady=2)
        tk.Label(r_dev5, text="Whisper 음성인식 모델:", width=22, anchor="w", bg="#FFFFFF").pack(side="left")
        self.cmb_whisper_model = ttk.Combobox(
            r_dev5,
            textvariable=self.whisper_model_var,
            values=list(WHISPER_MODEL_LABELS.values()),
            width=30,
            state="readonly",
        )
        self.cmb_whisper_model.pack(side="left", fill="x", expand=True)

        c_mod = self._card(
            parent,
            "3-B. AI 대화 모델 & 실시간 대사 자막 엔진",
            keywords="대화 모델 브라우저 웹 모델 동기화 추론 공식 API 자막 번역 엔진 트리거",
        )
        api_vals = self._build_api_model_dropdown_values(self._active_provider_ui)

        rm0 = tk.Frame(c_mod, bg="#FFFFFF")
        rm0.pack(fill="x", pady=(0, 6))
        self.btn_sync_web_models = tk.Button(
            rm0,
            text="🔄 웹 모델 동기화",
            command=self._sync_web_models_async,
            bg="#ECFEFF",
            fg="#0E7490",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_sync_web_models.pack(side="right", padx=(8, 0))
        self.lbl_step3_provider = tk.Label(
            rm0,
            text=f"현재 선택된 AI 엔진: {AI_PROVIDER_LABELS[self._active_provider_ui]}  (1단계 탭 또는 메인 상단에서 즉시 변경 가능)",
            bg="#FFF1F4",
            fg="#BE123C",
            font=("Malgun Gothic", 8, "bold"),
            padx=8,
            pady=3,
            anchor="w",
            justify="left",
        )
        self.lbl_step3_provider.pack(side="left", fill="x", expand=True)
        self._wrap(self.lbl_step3_provider, pad=160, min_wrap=200, container=rm0)

        rm1 = tk.Frame(c_mod, bg="#FFFFFF")
        rm1.pack(fill="x", pady=2)
        tk.Label(rm1, text="브라우저 대화 모델:", width=17, anchor="w", bg="#FFFFFF").pack(side="left")
        self.cmb_browser_model = ttk.Combobox(
            rm1,
            textvariable=self.gemini_browser_model_var,
            values=[lbl for _, lbl in self._all_browser_models],
            width=22,
            state="readonly",
        )
        self.cmb_browser_model.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Label(rm1, text="추론:", bg="#FFFFFF").pack(side="left")
        self.cmb_chat_thinking = ttk.Combobox(
            rm1,
            textvariable=self.gemini_thinking_var,
            values=[lbl for _, lbl in GEMINI_THINKING_LEVELS],
            width=18,
            state="readonly",
        )
        self.cmb_chat_thinking.pack(side="left", padx=(4, 0))

        rm2 = tk.Frame(c_mod, bg="#FFFFFF")
        rm2.pack(fill="x", pady=2)
        tk.Label(rm2, text="공식 API 대화 모델:", width=17, anchor="w", bg="#FFFFFF").pack(side="left")
        self.cmb_api_model = ttk.Combobox(
            rm2,
            textvariable=self.gemini_model_var,
            values=api_vals,
            width=22,
            state="normal",
        )
        self.cmb_api_model.pack(side="left", fill="x", expand=True, padx=(0, 8))
        tk.Label(rm2, text="트리거(M2):", bg="#FFFFFF").pack(side="left")
        self.cmb_set_trig = ttk.Combobox(
            rm2, textvariable=self.proactive_trig_dev_var, values=trig_vals, width=18, state="readonly"
        )
        self.cmb_set_trig.pack(side="left", padx=(4, 0))

        rm3 = tk.Frame(c_mod, bg="#FFFFFF")
        rm3.pack(fill="x", pady=2)
        tk.Label(rm3, text="대사 자막 모델:", width=17, anchor="w", bg="#FFFFFF").pack(side="left")
        self.cmb_sub_engine = ttk.Combobox(
            rm3,
            textvariable=self.subtitle_engine_var,
            values=[lbl for _, lbl in self._all_sub_choices],
            width=22,
            state="readonly",
        )
        self.cmb_sub_engine.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.cmb_sub_engine.bind("<<ComboboxSelected>>", lambda _e: self._sync_sub_thinking_state())
        tk.Label(rm3, text="자막 추론:", bg="#FFFFFF").pack(side="left")
        self.cmb_sub_thinking = ttk.Combobox(
            rm3,
            textvariable=self.subtitle_thinking_var,
            values=[lbl for _, lbl in GEMINI_THINKING_LEVELS],
            width=18,
            state="readonly",
        )
        self.cmb_sub_thinking.pack(side="left", padx=(4, 0))
        self._sync_sub_thinking_state()

        c_tm = self._card(
            parent,
            "3-C. 양방향 무음 선톡 타이머 & AFK 설정",
            keywords="선톡 타이머 무음 대기 시간 AFK 자동 유도",
        )
        rt1 = tk.Frame(c_tm, bg="#FFFFFF")
        rt1.pack(fill="x", pady=2)
        tk.Checkbutton(
            rt1,
            text="Mode 1 랜덤 무음 선톡",
            variable=self.companion_proactive_var,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left", padx=(0, 10))
        tk.Label(rt1, text="대기 범위(초):", bg="#FFFFFF").pack(side="left")
        tk.Entry(rt1, textvariable=self.min_idle_var, width=5, justify="center").pack(side="left", padx=(4, 2))
        tk.Label(rt1, text="~", bg="#FFFFFF").pack(side="left")
        tk.Entry(rt1, textvariable=self.max_idle_var, width=5, justify="center").pack(side="left", padx=(2, 10))
        tk.Label(rt1, text="AFK 전환:", bg="#FFFFFF").pack(side="left")
        tk.Entry(rt1, textvariable=self.afk_count_var, width=4, justify="center").pack(side="left", padx=(4, 2))
        tk.Label(rt1, text="회 무응답", bg="#FFFFFF").pack(side="left")

        rt2 = tk.Frame(c_tm, bg="#FFFFFF")
        rt2.pack(fill="x", pady=(4, 0))
        tk.Checkbutton(
            rt2,
            text="Mode 2 자동 선톡 유도",
            variable=self.proactive_enable_var,
            bg="#FFFFFF",
            font=("Malgun Gothic", 9),
        ).pack(side="left", padx=(0, 8))
        ttk.Combobox(
            rt2,
            textvariable=self.proactive_timeout_var,
            values=list(PROACTIVE_TIMEOUT_LABELS.values()),
            width=14,
            state="readonly",
        ).pack(side="left", padx=(0, 6))
        ttk.Combobox(
            rt2,
            textvariable=self.proactive_vol_var,
            values=list(PROACTIVE_VOL_LABELS.values()),
            width=14,
            state="readonly",
        ).pack(side="left")

    # ------------------------------------------------------------------ Tab 4 (Local-Only Screen Vision)
    def _init_screen_vision_vars(self) -> None:
        from src.screen_vision.config import load_screen_vision_config

        sv_cfg = load_screen_vision_config()
        self._sv_cfg = deepcopy(sv_cfg)
        self._sv_denylist = list(sv_cfg.get("privacy_denylist") or [])

        mode_val = "econ_study" if str(sv_cfg.get("mode", "active_chat")) == "econ_study" else "active_chat"
        self.sv_mode_var = tk.StringVar(value=mode_val)
        self.sv_auto_react_var = tk.BooleanVar(value=bool(sv_cfg.get("active_chat_auto_react", True)))
        self.sv_threshold_var = tk.StringVar(
            value=str(self._safe_float(sv_cfg.get("active_chat_change_threshold", 12.0), 12.0, 3.0, 45.0))
        )
        self.sv_cooldown_var = tk.StringVar(
            value=str(int(round(self._safe_float(sv_cfg.get("active_chat_cooldown_sec", 14.0), 14.0, 5.0, 120.0))))
        )
        self.sv_stuck_enabled_var = tk.BooleanVar(value=bool(sv_cfg.get("study_stuck_enabled", True)))
        self.sv_stuck_sec_var = tk.StringVar(
            value=str(int(round(self._safe_float(sv_cfg.get("study_stuck_sec", 210.0), 210.0, 45.0, 900.0))))
        )
        self.sv_board_auto_open_var = tk.BooleanVar(value=bool(sv_cfg.get("study_board_auto_open", True)))
        self.sv_dedup_var = tk.BooleanVar(value=bool(sv_cfg.get("dedup_identical_turns", True)))
        self.sv_privacy_auto_pause_var = tk.BooleanVar(value=bool(sv_cfg.get("privacy_auto_pause", True)))
        self.sv_deny_entry_var = tk.StringVar(value="")
        self.sv_hotkeys_enabled_var = tk.BooleanVar(value=bool(sv_cfg.get("hotkeys_enabled", True)))

    def _build_tab_screen_vision(self, parent: tk.Frame) -> None:
        c_preset = self._card(
            parent,
            "4-A. 화면 공유 기본 모드 · 전송 최적화 (Gemini 전용 · 앱 시작 시 항상 OFF)",
            keywords="화면 공유 프리셋 적극적 대화 공부 경제학 중복 첨부",
        )

        tk.Label(
            c_preset,
            text="기본 프리셋 모드:",
            anchor="w",
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(anchor="w", pady=(0, 2))
        rb_sv_chat = tk.Radiobutton(
            c_preset,
            text="🎮 적극적 대화 (화면 변화에 즉각 리액션 · 1~2문장 티키타카)",
            variable=self.sv_mode_var,
            value="active_chat",
            bg="#FFFFFF",
            fg="#1D4ED8",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        rb_sv_chat.pack(anchor="w", fill="x", padx=(8, 0))
        self._wrap(rb_sv_chat, pad=52, min_wrap=240, container=c_preset)
        rb_sv_study = tk.Radiobutton(
            c_preset,
            text="📚 공부 모드 (수식·그래프 보드 연동)",
            variable=self.sv_mode_var,
            value="econ_study",
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        rb_sv_study.pack(anchor="w", fill="x", padx=(8, 0), pady=(2, 4))
        self._wrap(rb_sv_study, pad=52, min_wrap=240, container=c_preset)

        chk_dedup = tk.Checkbutton(
            c_preset,
            text="♻️ 직전 턴과 화면이 같으면 중복 첨부 생략 (토큰·응답 속도 절약)",
            variable=self.sv_dedup_var,
            bg="#FFFFFF",
            fg="#334155",
            font=("Malgun Gothic", 9),
            justify="left",
            anchor="w",
        )
        chk_dedup.pack(anchor="w", fill="x", pady=(2, 0))
        self._wrap(chk_dedup, pad=44, min_wrap=240, container=c_preset)

        c_modes = self._card(
            parent,
            "4-B. 🎮 대화 모드 자동 반응 & 📚 공부 모드 설정",
            keywords="자동 리액션 민감도 쿨다운 막힘 감지 학습 보드",
        )

        r_chat = tk.Frame(c_modes, bg="#FFFFFF")
        r_chat.pack(fill="x", pady=(0, 4))
        tk.Checkbutton(
            r_chat,
            text="🎮 대화 모드: 화면 변화 자동 리액션",
            variable=self.sv_auto_react_var,
            bg="#FFFFFF",
            fg="#1E293B",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left", padx=(0, 12))
        tk.Label(r_chat, text="변화 민감도(3~45):", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8)).pack(side="left")
        tk.Entry(r_chat, textvariable=self.sv_threshold_var, width=6, justify="center").pack(side="left", padx=(4, 10))
        tk.Label(r_chat, text="쿨다운(5~120초):", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8)).pack(side="left")
        tk.Entry(r_chat, textvariable=self.sv_cooldown_var, width=6, justify="center").pack(side="left", padx=(4, 0))

        r_study = tk.Frame(c_modes, bg="#FFFFFF")
        r_study.pack(fill="x", pady=(2, 2))
        tk.Checkbutton(
            r_study,
            text="📚 공부 모드: 막힘 감지 체크인",
            variable=self.sv_stuck_enabled_var,
            bg="#FFFFFF",
            fg="#0F766E",
            font=("Malgun Gothic", 9, "bold"),
        ).pack(side="left", padx=(0, 12))
        tk.Label(r_study, text="정지 감지(45~900초):", bg="#FFFFFF", fg="#334155", font=("Malgun Gothic", 8)).pack(side="left")
        tk.Entry(r_study, textvariable=self.sv_stuck_sec_var, width=6, justify="center").pack(side="left", padx=(4, 0))

        tk.Checkbutton(
            c_modes,
            text="📊 학습 보드 자동 열기",
            variable=self.sv_board_auto_open_var,
            bg="#FFFFFF",
            fg="#0369A1",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(anchor="w", fill="x", pady=(2, 0))

        c_priv = self._card(
            parent,
            "4-C. 🔒 프라이버시 자동 보호 & 제외 창/앱 목록 (100% RAM 캡처 · 디스크 저장 없음)",
            keywords="프라이버시 보호 제외 앱 키워드 은행 결제 암호 관리자",
        )

        chk_priv = tk.Checkbutton(
            c_priv,
            text="🔒 민감한 창(암호 관리자·은행·결제·로그인 등) 감지 시 화면 공유 자동 일시정지",
            variable=self.sv_privacy_auto_pause_var,
            bg="#FFFFFF",
            fg="#92400E",
            font=("Malgun Gothic", 9, "bold"),
            justify="left",
            anchor="w",
        )
        chk_priv.pack(anchor="w", fill="x")
        self._wrap(chk_priv, pad=44, min_wrap=240, container=c_priv)
        lbl_priv_tip = tk.Label(
            c_priv,
            text="💡 기본 내장 보호: 1Password · Bitwarden · KeePass · Windows 보안 · 공동/금융인증서 · 은행/결제/로그인 창은 목록에 없어도 자동 차단됩니다.",
            bg="#FFFBEB",
            fg="#92400E",
            font=("Malgun Gothic", 8),
            padx=8,
            pady=4,
            anchor="w",
            justify="left",
        )
        lbl_priv_tip.pack(fill="x", pady=(4, 5))
        self._wrap(lbl_priv_tip, pad=48, min_wrap=240, container=c_priv)

        r_deny_in = tk.Frame(c_priv, bg="#FFFFFF")
        r_deny_in.pack(fill="x", pady=(0, 4))
        tk.Label(r_deny_in, text="추가 제외 앱/키워드:", bg="#FFFFFF", fg="#0F172A", font=("Malgun Gothic", 8, "bold")).pack(
            side="left", padx=(0, 6)
        )
        self.ent_sv_deny = tk.Entry(r_deny_in, textvariable=self.sv_deny_entry_var, font=("Malgun Gothic", 9))
        self.ent_sv_deny.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.ent_sv_deny.bind("<Return>", lambda _e: self._sv_add_denylist_item())
        tk.Button(
            r_deny_in,
            text="추가",
            command=self._sv_add_denylist_item,
            bg="#DBEAFE",
            fg="#1D4ED8",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=10,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            r_deny_in,
            text="선택 삭제",
            command=self._sv_remove_denylist_selected,
            bg="#FEE2E2",
            fg="#B91C1C",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=2,
            cursor="hand2",
        ).pack(side="left", padx=(0, 4))
        tk.Button(
            r_deny_in,
            text="초기화",
            command=self._sv_clear_denylist,
            bg="#F1F5F9",
            fg="#475569",
            relief="flat",
            font=("Malgun Gothic", 8, "bold"),
            padx=9,
            pady=2,
            cursor="hand2",
        ).pack(side="left")

        r_deny_list = tk.Frame(c_priv, bg="#FFFFFF")
        r_deny_list.pack(fill="x")
        self.lst_sv_denylist = tk.Listbox(
            r_deny_list,
            height=3,
            selectmode="extended",
            font=("Malgun Gothic", 8),
            bg="#F8FAFC",
            fg="#1E293B",
            relief="solid",
            bd=1,
        )
        sb_deny = ttk.Scrollbar(r_deny_list, orient="vertical", command=self.lst_sv_denylist.yview)
        self.lst_sv_denylist.configure(yscrollcommand=sb_deny.set)
        self.lst_sv_denylist.pack(side="left", fill="x", expand=True)
        sb_deny.pack(side="right", fill="y")
        self._sv_refresh_denylist_widget()

        c_hk = self._card(
            parent,
            "4-D. ⌨️ 전역 단축키 (게임·PDF·브라우저 위에서 즉시 제어)",
            keywords="단축키 Ctrl Shift S V B 미니 자막 바",
        )
        tk.Checkbutton(
            c_hk,
            text="⌨️ 전역 단축키 활성화 (Windows 공식 RegisterHotKey 사용)",
            variable=self.sv_hotkeys_enabled_var,
            bg="#FFFFFF",
            fg="#0F172A",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        ).pack(anchor="w", fill="x")
        lbl_hk_list = tk.Label(
            c_hk,
            text="• Ctrl+Shift+S : 화면 공유 일시정지 / 전환    • Ctrl+Shift+V : 지금 화면 봐! (즉시 캡처)    • Ctrl+Shift+B : 항상 위 미니 자막 바 토글",
            bg="#F1F5F9",
            fg="#334155",
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=4,
            anchor="w",
            justify="left",
        )
        lbl_hk_list.pack(fill="x", pady=(4, 0))
        self._wrap(lbl_hk_list, pad=48, min_wrap=240, container=c_hk)

    def _sv_refresh_denylist_widget(self) -> None:
        lb = getattr(self, "lst_sv_denylist", None)
        if lb is None:
            return
        try:
            lb.delete(0, tk.END)
            for item in self._sv_denylist:
                lb.insert(tk.END, item)
        except Exception:
            pass

    def _sv_add_denylist_item(self) -> None:
        raw = self.sv_deny_entry_var.get().strip()
        if not raw:
            return
        cleaned = "".join(ch for ch in raw if ord(ch) >= 32 or ch == "\t").strip()[:128]
        if not cleaned:
            return
        if all(existing.casefold() != cleaned.casefold() for existing in self._sv_denylist):
            self._sv_denylist.append(cleaned)
            self._sv_refresh_denylist_widget()
        self.sv_deny_entry_var.set("")

    def _sv_remove_denylist_selected(self) -> None:
        lb = getattr(self, "lst_sv_denylist", None)
        if lb is None:
            return
        sel = sorted((int(i) for i in lb.curselection()), reverse=True)
        if not sel:
            return
        for idx in sel:
            if 0 <= idx < len(self._sv_denylist):
                self._sv_denylist.pop(idx)
        self._sv_refresh_denylist_widget()

    def _sv_clear_denylist(self) -> None:
        self._sv_denylist.clear()
        self._sv_refresh_denylist_widget()

