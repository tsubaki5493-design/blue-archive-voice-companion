"""
Shared LLM Provider Constants, Validators, Text Sanitizers & Streaming Sentence Parsers
-------------------------------------------------------------------------------------
Extracted from `gemini_connector.py` (Phase 3 modularization) so both official REST/SSE
API backends (`llm_api_backends.py`) and browser CDP backends (`gemini_connector.py`)
share a single acyclic source of truth for validation, sanitization, and turn framing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from concurrent.futures import Future
from typing import Any, Callable
from urllib.parse import urlsplit

from src.controller.jp_conversation_coach import (
    build_jp_coach_bilingual_addon,
    build_jp_coach_turn_reminder,
)
from src.controller.persona_enhancer import (
    CHARACTER_DNA_HEADER_PREFIX,
    CHARACTER_DNA_HEADER_PREFIX_KO,
    build_variant_opening_instruction,
    get_llm_temperature_for_variant,
    has_character_dna_header,
)
from src.controller.register_drift_guard import (
    build_register_repair_cues,
    detect_register_drift,
)
from src.utils import app_paths as _app_paths

PERSONA_REFRESH_INTERVAL_TURNS = 10
IDLE_PING_TOKEN = "[IDLE_PING]"
SCREEN_CHANGE_REACT_TOKEN = "[SCREEN_CHANGE_REACT]"
STUDY_STUCK_CHECKIN_TOKEN = "[STUDY_STUCK_CHECKIN]"
_REFRESH_HEADER_MARKERS: tuple[str, ...] = (
    "[장기 대화 페르소나 재고정",
    "[長期会話ペルソナ再固定",
    "[長期会話",
)
IDLE_PING_SYSTEM_RULE = (
    "[시스템 규칙: 앞으로 내가 '[IDLE_PING]'이나 '[SCREEN_CHANGE_REACT]'·'[STUDY_STUCK_CHECKIN]' 같은 시스템 트리거 태그를 입력하면 그 문구 자체를 언급하거나 설명하지 마. "
    "대신 우리가 대화하다 잠시 조용해진 정적 상황이나 화면 변화·공부 멈춤 신호로 간주하고, 직전 대화 맥락과 너의 페르소나에 맞춰 "
    "자연스럽게 먼저 말을 걸거나 새로운 질문을 던져라. 모든 대답은 실제 사람과 전화로 티키타카하듯 "
    "자연스러운 구어체로 작성하되, 평상시 일상 대화·인사·장난은 짧은 1~2문장(한 턴에 한 박자만 치고 바로 상대에게 말 넘기기, "
    "혼자 3~4문장씩 길게 읊거나 '보케+자폭+수습+새 화제'를 한 번에 몰아넣기 금지)으로 경쾌하게 주고받고, "
    "사용자가 진지한 설명·상담·위로·긴 이야기를 요청한 순간에만 분량 제한 없이 충분히 길고 풍부하게 말하며 마크다운 기호나 목록 사용을 피해라. "
    "또한 사용자 발화는 실시간 마이크 음성인식(STT) 결과이므로 캐릭터 이름이나 짧은 인사가 발음이 비슷한 오타(예: '히카리'→'시칼이'·'까리', '안녕'→'안간이')로 들어와도 "
    "지적하거나 되묻지 말고 문맥상 원래 의도로 자연스럽게 알아듣고 대답해라. "
    "사용자가 한국어로 말하거나 STT 오타가 섞여도 캐릭터 설정 언어·화법 규칙을 절대 깨뜨리지 말고 그대로 역할극을 이어가라. "
    "짧은 인사나 모호한 입력이 들어와도 직전 턴이나 첫인사에서 이미 쓴 첫 감탄사·문장 구조·특정 소재(소파, 지정석, 무릎 위 등 같은 장소·사물)를 절대 복사·재탕하지 말고, "
    "매번 시간대·간식·일과·날씨·장난·주변 인물 등 새로운 화제와 다른 첫마디로 변주해라.]"
)
IDLE_PING_COACH_SYSTEM_RULE = (
    "[시스템 규칙: 앞으로 내가 '[IDLE_PING]'이나 '[SCREEN_CHANGE_REACT]'·'[STUDY_STUCK_CHECKIN]' 같은 시스템 트리거 태그를 입력하면 그 문구 자체를 언급하거나 설명하지 마. "
    "대신 우리가 대화하다 잠시 조용해진 정적 상황이나 화면 변화·공부 멈춤 신호로 간주하고, 직전 대화 맥락과 너의 페르소나에 맞춰 "
    "일본어가 아직 조금 서툰 한국인 상대도 편하게 알아들을 수 있는 쉬운 일상 일본어와 짧은 1~2문장으로 "
    "자연스럽게 먼저 말을 걸거나 가벼운 질문을 던져라. 절대 일본어 선생님처럼 구술 연습이나 따라 말하기를 시키지 말고 평소 대화처럼 짧게 티키타카 이어가라. "
    "모든 대답은 실제로 옆에서 말하는 것처럼 자연스러운 구어체로 작성하고 마크다운 기호나 목록 사용을 피해라. "
    "또한 사용자 발화는 실시간 마이크 음성인식(STT) 결과이므로 캐릭터 이름의 순수 음성인식 오타(예: '히카리'→'시칼이')나 "
    "서툰 일본어, 틀린 조사·활용, 한국어 발음·단어 섞임이 들어와도 일일이 고치거나 선생처럼 훈계하지 말고 "
    "문맥상 원래 의도를 자연스럽게 알아듣고 대화 내용과 감정에만 다정하게 대답해라. "
    "사용자가 한국어로 말하거나 문법이 서툴러도 캐릭터 설정 언어·화법 규칙을 절대 깨뜨리지 말고 그대로 역할극을 이어가라. "
    "짧은 인사나 모호한 입력이 들어와도 직전 턴이나 첫인사에서 이미 쓴 첫 감탄사·문장 구조·특정 소재를 절대 복사·재탕하지 말고, "
    "매번 시간대·간식·일과·날씨·장난·주변 인물 등 새로운 화제와 다른 첫마디로 변주해라.]"
)
JAPANESE_VOICE_OUTPUT_LOCK = (
    "[최우선 출력 언어 고정 — 한국어 출력 절대 금지]\n"
    "1. 사용자가 한국어로 질문·감탄·메모·잡담을 건네더라도, 너는 위 캐릭터로서 반드시 100% 자연스러운 일본어(히라가나·가타카나·한자) 구어체 대사로만 대답하라.\n"
    "2. 한국어(한글), 한국어 번역문, 로마자 독음, AI 메타 설명('알겠습니다', '이해했습니다' 등), 괄호 지문, 마크다운 기호(*, #, -), 이모지를 단 한 글자도 출력하지 마라.\n"
    "3. 일본어 캐릭터 대사 외의 어떤 안내문도 붙이지 마라."
)
KOREAN_VOICE_OUTPUT_LOCK = (
    "[최우선 출력 언어 고정 — 100% 한국어 구어체 대사만 출력 (일본어 출력 절대 금지)]\n"
    "1. 반드시 위 【한국어 고유 화법 DNA】에 지정된 블루 아카이브 한국어판 공식 말투(1인칭·선생님 호칭·높임말/반말 층위·고유 어미·금지 표현)와 "
    "캐릭터 성격·관계·공식/2차창작 해석을 100% 엄수하여, **100% 자연스러운 블루 아카이브 한국어판 더빙 구어체**로만 대답하라. "
    "(일본어 원작과 한국어판의 높임말/반말 층위가 다른 캐릭터라도 한국어 출력에서는 반드시 위 한국어 화법 DNA 기준만 따른다.)\n"
    "2. 일본어(히라가나·가타카나·일본어 원문), 번역 병기, `||` 구분자, 로마자, 괄호 지문, 마크다운 기호(*, #, -), 이모지, AI 메타 설명('알겠습니다' 등)을 단 한 글자도 출력하지 마라. "
    "(만약 커스텀 페르소나 등에 '일본어만 출력 / 한국어 금지' 규칙이 적혀 있더라도 이번 세션에서는 완전히 해제된다.)\n"
    "3. 실제 한국어 성우가 전화 통화로 티키타카하듯 평상시엔 짧은 1~2문장으로 생동감 있게 주고받고, 깊은 상담·설명 요청 시에만 자연스럽게 길게 말하라."
)
BILINGUAL_STREAM_OUTPUT_RULE = (
    "[실시간 이중언어 출력 규칙 — 반드시 아래 형식을 엄격히 준수하라]\n"
    "1. 사용자가 한국어로 말하더라도 모든 대답을 한 문장씩 아래 형식으로만 출력하라:\n"
    "일본어 대사 || 자연스러운 한국어 번역\n"
    "2. 반드시 문장마다 줄바꿈(\\n)으로 구분하고, 구분자 `||` 왼쪽에는 캐릭터의 일본어 원작 화법(일본어 1인칭·경어/반말 층위·고유 어미)을 100% 지킨 순수 일본어(히라가나·가타카나·한자) 구어체 대사만 적어라(한국어·괄호·이모지·지문·번역 혼입 절대 금지). "
    "구분자 `||` 오른쪽에는 아래 한국어 자막 말투 가이드에 지정된 블루 아카이브 한국어판 공식 화법(한국어 1인칭·호칭·말투·어미)을 그대로 살린 자연스러운 한국어 구어체 번역만 적어라(일본어 원문과 한국어판의 경어/반말 층위가 다른 캐릭터라도 왼쪽은 일본어 원작, 오른쪽은 한국어 자막 가이드 기준을 각각 독립 적용하라).\n"
    "3. 왼쪽과 오른쪽 순서를 절대 뒤바꾸지 말고(`일본어 || 한국어` 고정), `||` 없이 한국어만 단독으로 출력하지 마라.\n"
    "4. 평상시 대화는 실제 전화 티키타카처럼 짧은 1~2줄(1~2문장, 한 줄을 쉼표로 길게 늘이지 말 것)로 템포 있게 주고받고, 진지한 상담·자세한 설명 요청 시에만 3줄 이상으로 늘려라.\n"
    "5. 인사말, 번호 매기기, 마크다운 기호(*, #, -), 괄호 지문, 메타 설명을 절대 넣지 마라.\n"
    "출력 형식 예: <현재 페르소나의 짧은 일본어 구어체 1문장> || <그 문장의 자연스러운 한국어 번역>"
)

AI_PROVIDERS: tuple[str, ...] = ("gemini", "claude", "chatgpt")

AI_PROVIDER_LABELS: dict[str, str] = {
    "gemini": "✨ 제미니 (Gemini)",
    "claude": "🧡 클로드 (Claude)",
    "chatgpt": "💬 챗지피티 (ChatGPT)",
}

AI_PROVIDER_SHORT_NAMES: dict[str, str] = {
    "gemini": "제미니",
    "claude": "클로드",
    "chatgpt": "챗지피티",
}


def normalize_ai_provider(provider: Any) -> str:
    """Normalize an AI provider string into `'gemini'`, `'claude'`, or `'chatgpt'`."""
    raw = str(provider or "gemini").strip().lower()
    if raw in ("claude", "anthropic"):
        return "claude"
    if raw in ("chatgpt", "openai", "gpt"):
        return "chatgpt"
    return "gemini"


GEMINI_THINKING_LEVELS: list[tuple[str, str]] = [
    ("low", "⚡ 낮음 (속도·효율)"),
    ("medium", "⚖️ 보통 (균형)"),
    ("high", "💎 높음 (매우 철저함)"),
    ("xhigh", "🌌 최고 (xhigh · 심층 추론)"),
]
GEMINI_THINKING_LEVEL_LABELS: dict[str, str] = dict(GEMINI_THINKING_LEVELS)

GEMINI_BROWSER_MODELS: list[tuple[str, str]] = [
    ("auto", "✨ Auto (자동 · 무료 계정 지원)"),
    ("hydrogen", "💬 4 Hydrogen (일상생활 지원 · 무료/기본)"),
    ("neon_4", "⚡ 4 Neon (심층 분석 · Pro/Ultra)"),
    ("carbon_4", "🏆 4 카본 (코드 및 복잡한 작업 · Ultra)"),
]
GEMINI_BROWSER_MODEL_LABELS: dict[str, str] = dict(GEMINI_BROWSER_MODELS)

GEMINI_FREE_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
)

GEMINI_API_MODELS: list[tuple[str, str]] = [
    ("gemini-3.5-flash-lite", "🚀 gemini-3.5-flash-lite (무료 계정 지원 · 초저지연 기본)"),
    ("gemini-3.8-flash", "✨ gemini-3.8-flash (무료 계정 지원 · 고효율 Flash 최신)"),
    ("gemini-2.5-flash-lite", "🔹 gemini-2.5-flash-lite (무료 계정 지원 · 경량)"),
    ("gemini-2.5-flash", "🔹 gemini-2.5-flash (무료/기존 호환 · 안정)"),
    ("gemini-4-hydrogen", "💬 gemini-4-hydrogen (유료 API · 일상/고속)"),
    ("gemini-4-neon", "⚡ gemini-4-neon (유료 API · 심층 추론)"),
    ("gemini-4-carbon", "🏆 gemini-4-carbon (유료 API · 최상위)"),
    ("gemini-3.1-pro-preview", "📚 gemini-3.1-pro-preview (유료/프리뷰)"),
    ("gemini-2.5-pro", "🧠 gemini-2.5-pro (고급 추론)"),
]
GEMINI_API_MODEL_LABELS: dict[str, str] = dict(GEMINI_API_MODELS)

CLAUDE_BROWSER_MODELS: list[tuple[str, str]] = [
    ("default", "🧡 현재 웹 선택 모델 (기본 · 계정 기본값 유지)"),
    ("haiku", "⚡ Claude Haiku (초고속 대화)"),
    ("sonnet", "✨ Claude Sonnet (속도·연기 균형 권장)"),
    ("opus", "💎 Claude Opus (심층 연기 · Pro/Max)"),
    ("fable", "🏆 Claude Fable (최상위 추론 · Max)"),
]
CLAUDE_BROWSER_MODEL_LABELS: dict[str, str] = dict(CLAUDE_BROWSER_MODELS)

CLAUDE_API_MODELS: list[tuple[str, str]] = [
    ("claude-sonnet-5-5", "✨ claude-sonnet-5-5 (속도·연기 균형 권장)"),
    ("claude-haiku-5-5", "🚀 claude-haiku-5-5 (초고속·경량)"),
    ("claude-opus-5-5", "💎 claude-opus-5-5 (심층 연기·복잡 맥락)"),
    ("claude-fable-5-2", "🏆 claude-fable-5-2 (최상위 프런티어)"),
    ("claude-sonnet-4-6", "🔹 claude-sonnet-4-6 (균형 모델)"),
    ("claude-haiku-4-5", "🔹 claude-haiku-4-5 (고속 경량)"),
    ("claude-opus-4-6", "🧠 claude-opus-4-6 (심층 모델)"),
]
CLAUDE_API_MODEL_LABELS: dict[str, str] = dict(CLAUDE_API_MODELS)

CHATGPT_BROWSER_MODELS: list[tuple[str, str]] = [
    ("default", "💬 현재 웹 선택 모델 (기본 · 계정 기본값 유지)"),
    ("auto", "✨ Auto / Instant (자동 · 빠른 응답)"),
    ("mini", "⚡ Mini / Fast (초고속 대화)"),
    ("thinking", "🧠 Thinking (심층 추론)"),
    ("pro", "🏆 Pro (최상위 추론 · Pro)"),
]
CHATGPT_BROWSER_MODEL_LABELS: dict[str, str] = dict(CHATGPT_BROWSER_MODELS)

CHATGPT_API_MODELS: list[tuple[str, str]] = [
    ("gpt-5.4-mini", "🚀 gpt-5.4-mini (고속·균형 권장)"),
    ("gpt-5.4-nano", "⚡ gpt-5.4-nano (초저지연·경량)"),
    ("gpt-5.4", "✨ gpt-5.4 (고품질 연기·대화)"),
    ("gpt-6-luna", "🌙 gpt-6-luna (GPT-6 경량 고속)"),
    ("gpt-6.2-sol", "☀️ gpt-6.2-sol (GPT-6 균형)"),
    ("gpt-6.2-astra", "🌌 gpt-6.2-astra (GPT-6 최상위)"),
    ("gpt-5-mini", "🔹 gpt-5-mini (기존 고속)"),
    ("gpt-4.1-mini", "🔹 gpt-4.1-mini (기존 경량)"),
    ("gpt-4o-mini", "🔹 gpt-4o-mini (기존 호환)"),
]
CHATGPT_API_MODEL_LABELS: dict[str, str] = dict(CHATGPT_API_MODELS)


def get_provider_browser_models(provider: str) -> list[tuple[str, str]]:
    p = normalize_ai_provider(provider)
    if p == "claude":
        return list(CLAUDE_BROWSER_MODELS)
    if p == "chatgpt":
        return list(CHATGPT_BROWSER_MODELS)
    return list(GEMINI_BROWSER_MODELS)


def get_provider_api_models(provider: str) -> list[tuple[str, str]]:
    p = normalize_ai_provider(provider)
    if p == "claude":
        return list(CLAUDE_API_MODELS)
    if p == "chatgpt":
        return list(CHATGPT_API_MODELS)
    return list(GEMINI_API_MODELS)


def get_provider_default_api_model(provider: str) -> str:
    p = normalize_ai_provider(provider)
    if p == "claude":
        return "claude-sonnet-5-5"
    if p == "chatgpt":
        return "gpt-5.4-mini"
    return "gemini-3.5-flash-lite"


def get_provider_default_browser_model(provider: str) -> str:
    p = normalize_ai_provider(provider)
    if p in ("claude", "chatgpt"):
        return "default"
    return "hydrogen"

_LEGACY_BROWSER_MODEL_MAP: dict[str, tuple[str, str | None]] = {
    "hydrogen_low": ("hydrogen", "low"),
    "hydrogen_medium": ("hydrogen", "medium"),
    "hydrogen_high": ("hydrogen", "high"),
    "flash_lite": ("auto", None),
    "pro_31": ("neon_4", None),
    "argon_4": ("neon_4", None),
}


def split_legacy_browser_model(code: str, level: str = "low") -> tuple[str, str]:
    """Normalize combined or retired legacy browser model keys into `(base_model, thinking_level)`."""
    valid_levels = ("low", "medium", "high", "xhigh")
    clean_lvl = level if level in valid_levels else "low"
    raw = (code or "hydrogen").strip()
    if raw in _LEGACY_BROWSER_MODEL_MAP:
        base_m, mapped_lvl = _LEGACY_BROWSER_MODEL_MAP[raw]
        if mapped_lvl is None:
            return base_m, clean_lvl
        return base_m, mapped_lvl
    return raw, clean_lvl


def _coerce_finite_float(value: Any, default: float, *, low: float, high: float) -> float:
    """Coerce numeric input safely into a finite float clamped to `[low, high]`."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(low, min(high, num))


def build_api_thinking_config(model: str, thinking_level: str = "low") -> dict[str, Any] | None:
    """Build generation-appropriate `thinkingConfig` for Gemini API (never mixes level & budget)."""
    lvl = thinking_level if thinking_level in ("low", "medium", "high", "xhigh") else "low"
    m = (model or "").strip().lower()
    if not m or m.startswith("gemini-2.0") or m.startswith("gemini-1."):
        return None
    if "gemini-2.5" in m:
        if "pro" in m:
            budget = {"low": 512, "medium": 2048, "high": 8192, "xhigh": 16384}[lvl]
        else:
            budget = {"low": 0, "medium": 1024, "high": 4096, "xhigh": 8192}[lvl]
        return {"thinkingBudget": budget}
    if m.startswith("gemini-3") and lvl == "xhigh":
        lvl = "high"
    return {"thinkingLevel": lvl.upper()}

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_RE_CODE_FENCE = re.compile(r"```[\s\S]*?```")
_RE_INLINE_CODE = re.compile(r"`([^`]*)`")
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_URL = re.compile(r"https?://\S+")
_RE_MD_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_RE_MD_LIST = re.compile(r"(?m)^\s*(?:[-*+•▪▫]|(?:\d{1,3}|[①-⑳])[.)])\s+")
_RE_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_RE_STAGE_PARENS = re.compile(
    r"(?:"
    r"(?<!\*)\*[^*\n]{1,40}\*(?!\*)"
    r"|（[^）]{1,36}）"
    r"|\([^)]{0,24}(?:"
    r"웃|미소|한숨|속삭|부끄|당황|작게|소곤|찡긋|끄덕|고개|머뭇|중얼|피식|킥킥|헛기침|어깨|살짝|조용히|작은\s*목소리"
    r"|にっこり|にやり|ふふ|くす|ぺこり|首を傾げ|頷|うなず|照れ|赤面|頬|ため息|小声|ささや|呟|つぶや|じっと|目を逸ら|苦笑|微笑|笑|咳払|慌て|拗ね|膨れ|ぽつり|震え|泣|涙|驚|目を見開|肩をすくめ|手を振|頭を抱え|小さく|そっと|静かに"
    r"|chuckles?|laughs?|giggles?|sighs?|whispers?|blushes?|smiles?|smirks?|grins?|nods?|tilts?\s+head|pouts?|stammers?|mumbles?|mutters?|coughs?|clears?\s+throat|shrugs?|waves?|softly|quietly|shyly|nervously|teasingly|playfully"
    r")[^)]{0,24}\)"
    r")",
    re.IGNORECASE,
)
_RE_CITATIONS = re.compile(r"\[\d+\]")
_RE_IDLE_ECHO = re.compile(
    r"\[?\s*(?:IDLE_PING|SCREEN_CHANGE_REACT|STUDY_STUCK_CHECKIN)\s*\]?",
    re.IGNORECASE,
)
_RE_GEMINI_CHROME_PREFIX = re.compile(
    r"^\s*(?:Gemini의\s*응답|Gemini's\s*response|Gemini\s*の\s*回答\s*:?"
    r"|ChatGPT의\s*말\s*:?|ChatGPT\s*답변\s*:?|ChatGPT\s*said\s*:?|ChatGPT\s*の\s*回答\s*:?|ChatGPT\s*:"
    r"|Claude의\s*응답|Claude's\s*response|Claude\s*の\s*(?:応答|回答)\s*:?)\s*",
    re.IGNORECASE,
)
_RE_SPECIAL_MD = re.compile(r"[*#_~>|`]+")
_RE_MULTI_SPACE = re.compile(r"[ \t\r\n]+")
_RE_HANGUL_ALL = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]+")
_RE_JP_SCRIPT = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff々〆ヵヶー]")
_RE_PIPE_SEPS = re.compile(r"[|｜]+")
_RE_VOICE_TAG = re.compile(r"\[\s*VOICE\s*:\s*([A-Za-z0-9_-]+)\s*\]", re.IGNORECASE)

_SENTENCE_SPLIT_RE = re.compile(r"((?<![0-9.])\.(?![0-9.])|[。！？!?\n]+)")
_BILINGUAL_SEP_RE = re.compile(r"\|\||｜｜")


def extract_voice_tag_prefix(raw: str) -> tuple[str, str]:
    """Extract the first `[VOICE:<key>]` tag (lowercased) and return `(voice_key, text_without_voice_tags)`."""
    if not raw:
        return "", ""
    m = _RE_VOICE_TAG.search(raw)
    vkey = m.group(1).strip().lower() if m else ""
    cleaned = _RE_VOICE_TAG.sub(" ", raw)
    cleaned = _RE_MULTI_SPACE.sub(" ", cleaned).strip()
    return vkey, cleaned


def strip_voice_persona_tags(raw: str) -> str:
    """Remove all `[VOICE:<key>]` directives cleanly from spoken/subtitle/history text."""
    if not raw:
        return ""
    return _RE_MULTI_SPACE.sub(" ", _RE_VOICE_TAG.sub(" ", raw)).strip()


_ALLOWED_IMAGE_MIMES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/webp"})
_MAX_VISION_IMAGE_BYTES = 6 * 1024 * 1024
_RE_STUDY_VISUAL_FALLBACK = re.compile(r"\[STUDY_VISUAL\][\s\S]*?(?:\[/STUDY_VISUAL\]|$)", re.IGNORECASE)


def _normalize_vision_image(
    image_bytes: bytes | None,
    image_mime: str = "image/jpeg",
) -> tuple[bytes | None, str]:
    """Validate and normalize optional RAM-only screen image bytes and MIME type."""
    if image_bytes is None:
        return None, "image/jpeg"
    if isinstance(image_bytes, (bytearray, memoryview)):
        raw = bytes(image_bytes)
    elif isinstance(image_bytes, bytes):
        raw = image_bytes
    else:
        return None, "image/jpeg"
    if not raw or len(raw) > _MAX_VISION_IMAGE_BYTES:
        return None, "image/jpeg"
    mime = str(image_mime or "image/jpeg").strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in _ALLOWED_IMAGE_MIMES:
        return None, "image/jpeg"
    return raw, mime


def _create_study_visual_filter(enabled: bool) -> Any:
    """Lazily instantiate optional local-only StudyVisualStreamFilter when enabled and installed."""
    if not enabled:
        return None
    try:
        from src.screen_vision.prompts import StudyVisualStreamFilter

        return StudyVisualStreamFilter()
    except ImportError:
        return None
    except Exception:
        return None


def _strip_study_visual_for_storage(text: str) -> str:
    """Remove `[STUDY_VISUAL]...[/STUDY_VISUAL]` blocks before history storage or language-lock checks."""
    raw = str(text or "")
    if not raw:
        return ""
    if "[study_visual]" not in raw.lower():
        return raw.strip()
    try:
        from src.screen_vision.prompts import strip_study_visual_blocks

        cleaned, _ = strip_study_visual_blocks(raw)
        return str(cleaned or "").strip()
    except Exception:
        return _RE_STUDY_VISUAL_FALLBACK.sub("", raw).strip()


def _dispatch_study_visuals(
    study_visual_cb: Callable[[dict[str, Any]], None] | None,
    visuals: list[dict[str, Any]] | None,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """Safely invoke `study_visual_cb(spec)` for each parsed Economics Study Board dict."""
    if study_visual_cb is None or not visuals:
        return
    for vis in visuals:
        if not isinstance(vis, dict):
            continue
        try:
            study_visual_cb(vis)
        except Exception as exc:
            if log_fn is not None:
                try:
                    log_fn(f"⚠️ [StudyVisual] 콜백 처리 중 오류 무시: {type(exc).__name__}")
                except Exception:
                    pass


DEFAULT_GEMINI_URL = "https://gemini.google.com/app"
DEFAULT_CLAUDE_URL = "https://claude.ai/new"
DEFAULT_CHATGPT_URL = "https://chatgpt.com/"

DEFAULT_PROVIDER_URLS: dict[str, str] = {
    "gemini": DEFAULT_GEMINI_URL,
    "claude": DEFAULT_CLAUDE_URL,
    "chatgpt": DEFAULT_CHATGPT_URL,
}

_ALLOWED_GEMINI_WEB_HOSTS: tuple[str, ...] = ("gemini.google.com",)
_ALLOWED_GEMINI_LOGIN_HOSTS: tuple[str, ...] = ("gemini.google.com", "accounts.google.com")
_ALLOWED_GEMINI_API_HOSTS: tuple[str, ...] = ("generativelanguage.googleapis.com",)

_ALLOWED_CLAUDE_WEB_HOSTS: tuple[str, ...] = ("claude.ai",)
_ALLOWED_CLAUDE_LOGIN_HOSTS: tuple[str, ...] = (
    "claude.ai",
    "claude.com",
    "accounts.claude.ai",
    "accounts.google.com",
    "appleid.apple.com",
    "login.microsoftonline.com",
    "challenges.cloudflare.com",
)
_ALLOWED_CLAUDE_API_HOSTS: tuple[str, ...] = ("api.anthropic.com",)

_ALLOWED_CHATGPT_WEB_HOSTS: tuple[str, ...] = ("chatgpt.com", "chat.openai.com")
_ALLOWED_CHATGPT_LOGIN_HOSTS: tuple[str, ...] = (
    "chatgpt.com",
    "chat.openai.com",
    "auth.openai.com",
    "auth0.openai.com",
    "accounts.google.com",
    "appleid.apple.com",
    "login.microsoftonline.com",
    "challenges.cloudflare.com",
)
_ALLOWED_OPENAI_API_HOSTS: tuple[str, ...] = ("api.openai.com",)

_ALLOWED_PROVIDER_WEB_HOSTS: dict[str, tuple[str, ...]] = {
    "gemini": _ALLOWED_GEMINI_WEB_HOSTS,
    "claude": _ALLOWED_CLAUDE_WEB_HOSTS,
    "chatgpt": _ALLOWED_CHATGPT_WEB_HOSTS,
}
_ALLOWED_PROVIDER_LOGIN_HOSTS: dict[str, tuple[str, ...]] = {
    "gemini": _ALLOWED_GEMINI_LOGIN_HOSTS,
    "claude": _ALLOWED_CLAUDE_LOGIN_HOSTS,
    "chatgpt": _ALLOWED_CHATGPT_LOGIN_HOSTS,
}

_MAX_SELECTORS_FILE_BYTES = 256 * 1024
_MAX_SELECTOR_COUNT = 32
_MAX_SELECTOR_LEN = 512

_MAX_CDP_HANDSHAKE_BYTES = 16 * 1024
_MAX_CDP_CONTROL_FRAME_BYTES = 125
_DEFAULT_MAX_CDP_FRAME_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_CDP_MESSAGE_BYTES = 8 * 1024 * 1024
_MAX_CDP_FRAGMENTS = 256
_MAX_CDP_SEND_BYTES = 4 * 1024 * 1024
_MAX_CDP_HTTP_JSON_BYTES = 2 * 1024 * 1024

_MAX_GEMINI_API_JSON_BYTES = 4 * 1024 * 1024
_MAX_GEMINI_API_ERROR_BYTES = 8 * 1024
_MAX_GEMINI_SSE_LINE_CHARS = 512 * 1024
_MAX_GEMINI_SSE_TOTAL_CHARS = 2 * 1024 * 1024

_RE_CTRL_OR_WS = re.compile(r"[\x00-\x20\x7f]")
_RE_CTRL_NON_SPACE = re.compile(r"[\x00-\x1f\x7f]")
_RE_SAFE_GEMINI_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_RE_REDACT_DPAPI = re.compile(r"dpapi:[A-Za-z0-9+/=]{16,}")
_RE_REDACT_AIZA = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")
_RE_REDACT_SK = re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}\b")
_RE_REDACT_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._\-~+/]+=*")
_RE_REDACT_HEADER_SECRET = re.compile(r"(?i)((?:x-goog-api-key|x-api-key|authorization)\s*[:=]\s*['\"]?)[^\s'\",;}\]]+")
_RE_REDACT_QUERY_SECRET = re.compile(r"(?i)([?&](?:key|api_key|apikey|token|access_token)=)[^&\s'\"<>]+")
_RE_REDACT_JSON_SECRET = re.compile(
    r'(?i)("(?:fish_api_key|gemini_api_key|claude_api_key|openai_api_key|api_key)"\s*:\s*")[^"]+(")'
)


def _redact_secrets_fallback(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Fallback secret scrubber active even before app_paths.redact_secrets is imported."""
    out = str(text or "")
    for sec in extra_secrets:
        s = str(sec or "").strip()
        if s and len(s) >= 4:
            out = out.replace(s, "[REDACTED]")
    out = _RE_REDACT_DPAPI.sub("dpapi:[REDACTED]", out)
    out = _RE_REDACT_AIZA.sub("[REDACTED_GEMINI_KEY]", out)
    out = _RE_REDACT_SK.sub("[REDACTED_API_KEY]", out)
    out = _RE_REDACT_BEARER.sub(r"\1[REDACTED]", out)
    out = _RE_REDACT_HEADER_SECRET.sub(r"\1[REDACTED]", out)
    out = _RE_REDACT_QUERY_SECRET.sub(r"\1[REDACTED]", out)
    out = _RE_REDACT_JSON_SECRET.sub(r"\1[REDACTED]\2", out)
    return out


def _scrub_secrets(text: Any, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, tokens, and DPAPI blobs using app_paths.redact_secrets with local fallback."""
    raw = str(text or "")
    fn = getattr(_app_paths, "redact_secrets", None)
    if callable(fn):
        try:
            raw = str(fn(raw, extra_secrets=extra_secrets))
        except TypeError:
            try:
                raw = str(fn(raw))
            except Exception:
                pass
        except Exception:
            pass
    return _redact_secrets_fallback(raw, extra_secrets=extra_secrets)


def is_valid_provider_url(url: Any, provider: str = "gemini") -> bool:
    """Return True strictly for safe HTTPS URLs on the selected provider's allowlisted web host."""
    p = normalize_ai_provider(provider)
    allowed_hosts = _ALLOWED_PROVIDER_WEB_HOSTS.get(p, _ALLOWED_GEMINI_WEB_HOSTS)
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or len(raw) > 512 or _RE_CTRL_OR_WS.search(raw) or "\\" in raw:
        return False
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if (parsed.hostname or "").lower() not in allowed_hosts:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port not in (None, 443):
        return False
    if parsed.path and (
        not parsed.path.startswith("/")
        or "/../" in parsed.path
        or parsed.path.endswith("/..")
        or parsed.path == "/.."
    ):
        return False
    return True


def validate_provider_url(url: Any, provider: str = "gemini", fallback: str | None = None) -> str:
    """Validate a provider web URL strictly against its allowlisted HTTPS domain, falling back safely."""
    p = normalize_ai_provider(provider)
    eff_fallback = fallback if fallback is not None else DEFAULT_PROVIDER_URLS[p]
    if is_valid_provider_url(url, provider=p):
        return str(url).strip()
    return eff_fallback


def is_valid_gemini_url(url: Any) -> bool:
    """Return True strictly for safe `https://gemini.google.com/...` URLs."""
    return is_valid_provider_url(url, provider="gemini")


def validate_gemini_url(url: Any, fallback: str = DEFAULT_GEMINI_URL) -> str:
    """Validate a Gemini web URL strictly against `https://gemini.google.com/...`, falling back safely."""
    return validate_provider_url(url, provider="gemini", fallback=fallback)


def _validate_https_url(url: str, allowed_hosts: tuple[str, ...]) -> str:
    """Enforce strict HTTPS-only URL to an explicitly allowlisted host."""
    raw = str(url or "").strip()
    if not raw or len(raw) > 2048 or _RE_CTRL_OR_WS.search(raw):
        raise ValueError("Invalid HTTPS URL")
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid HTTPS URL") from exc
    if parsed.scheme.lower() != "https":
        raise ValueError("Refusing non-HTTPS outbound URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refusing credentials in outbound URL")
    if (parsed.hostname or "").lower() not in allowed_hosts:
        raise ValueError(f"Refusing untrusted outbound host: {parsed.hostname!r}")
    if port not in (None, 443):
        raise ValueError(f"Refusing non-standard HTTPS port: {port!r}")
    return raw


_RE_UNSAFE_MODEL_CHARS = re.compile(r"(?:\.\.|[/\\?#&=;<>\x00-\x1f\x7f])")
_RE_PROVIDER_MODEL_TOKENS: dict[str, re.Pattern[str]] = {
    "gemini": re.compile(r"\b(gemini-[A-Za-z0-9][A-Za-z0-9._-]{1,120})\b"),
    "claude": re.compile(r"\b(claude-[A-Za-z0-9][A-Za-z0-9._-]{1,120})\b"),
    "chatgpt": re.compile(r"\b((?:gpt-[A-Za-z0-9]|o[1-9])[A-Za-z0-9._-]{1,120})\b"),
}
_GEMINI_NON_CHAT_TOKENS: tuple[str, ...] = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "tts",
    "robotics",
    "computer-use",
    "decision",
    "lyria",
    "native-audio",
    "-image",
    "image-generation",
    "deep-research",
)


def extract_safe_api_model_id(raw: Any, provider: str = "gemini") -> str:
    """
    Extract a validated API model identifier from raw config/UI input (exact ID, `models/<id>`,
    or known UI display label such as `🚀 gemini-3.5-flash-lite (...)`).
    Returns `""` for empty, cross-provider/browser labels, or any path/query injection attempt.
    """
    p = normalize_ai_provider(provider)
    s = str(raw or "").strip()
    if not s:
        return ""
    for code, lbl in get_provider_api_models(p):
        if s == code or s == lbl:
            return code
    if s.lower().startswith("models/"):
        tail = s[7:].strip()
        if tail and ".." not in tail and _RE_SAFE_GEMINI_MODEL.fullmatch(tail):
            return tail
        return ""
    if ".." not in s and _RE_SAFE_GEMINI_MODEL.fullmatch(s):
        return s
    if _RE_UNSAFE_MODEL_CHARS.search(s):
        return ""
    pat = _RE_PROVIDER_MODEL_TOKENS.get(p)
    if pat is not None:
        m = pat.search(s)
        if m:
            cand = m.group(1).strip()
            if cand and ".." not in cand and _RE_SAFE_GEMINI_MODEL.fullmatch(cand):
                return cand
    return ""


def coerce_safe_api_model_id(raw: Any, provider: str = "gemini", default: str | None = None) -> str:
    """Return a guaranteed-safe API model ID for `provider`, falling back to `default` on corruption."""
    p = normalize_ai_provider(provider)
    eff_default = default if (default and _RE_SAFE_GEMINI_MODEL.fullmatch(default)) else get_provider_default_api_model(p)
    extracted = extract_safe_api_model_id(raw, provider=p)
    return extracted or eff_default


def pick_best_gemini_free_model(available_models: list[str], preferred: str = "") -> str:
    """Choose the best free-tier-compatible Gemini text model from `available_models`."""
    clean_avail: list[str] = []
    seen: set[str] = set()
    for m in available_models or []:
        cid = extract_safe_api_model_id(m, provider="gemini")
        if not cid or cid in seen:
            continue
        low = cid.lower()
        if not low.startswith("gemini-"):
            continue
        if any(tok in low for tok in _GEMINI_NON_CHAT_TOKENS):
            continue
        seen.add(cid)
        clean_avail.append(cid)
    if not clean_avail:
        return get_provider_default_api_model("gemini")
    pref = extract_safe_api_model_id(preferred, provider="gemini")
    if pref and pref in seen:
        return pref
    for cand in GEMINI_FREE_FALLBACK_MODELS:
        if cand in seen:
            return cand
    flash_lites = sorted([m for m in clean_avail if "flash-lite" in m.lower()], reverse=True)
    if flash_lites:
        return flash_lites[0]
    flashes = sorted([m for m in clean_avail if "flash" in m.lower()], reverse=True)
    if flashes:
        return flashes[0]
    return clean_avail[0]


def _validate_api_model_id(model: str, default: str = "gemini-3.5-flash-lite", provider_label: str = "AI") -> str:
    """Validate an API model identifier before interpolating into REST paths or payloads."""
    clean = (model or default).strip()
    if clean.lower().startswith("models/"):
        clean = clean[7:].strip()
    if not clean or ".." in clean or not _RE_SAFE_GEMINI_MODEL.fullmatch(clean):
        raise ValueError(f"Invalid {provider_label} API model identifier")
    return clean


def _validate_gemini_model_id(model: str) -> str:
    """Validate a Gemini API model identifier before interpolating into REST paths."""
    return _validate_api_model_id(model, default="gemini-3.5-flash-lite", provider_label="Gemini")


_RE_API_KEY_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def _validate_api_key_header(api_key: Any, provider_label: str) -> str:
    """Validate and trim an API key before sending it in HTTP headers (blocks header injection and non-ASCII key leaks)."""
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise RuntimeError(f"{provider_label} API Key가 비어 있습니다. [⚙️ 설정 열기]에서 키를 입력해 주세요.")
    if _RE_API_KEY_CTRL.search(clean_key) or not clean_key.isascii() or len(clean_key) > 4096:
        raise RuntimeError(
            f"{provider_label} API Key 형식이 올바르지 않습니다. 영문·숫자·기호로 된 유효한 키만 공백·줄바꿈 없이 입력해 주세요."
        )
    return clean_key


def _js_literal(value: Any) -> str:
    """Safely serialize Python data into an ASCII-escaped JavaScript literal."""
    return json.dumps(value, ensure_ascii=True).replace("</", "<\\/")


def _is_trusted_page_url(url: Any, allowed_hosts: tuple[str, ...]) -> bool:
    if not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or _RE_CTRL_OR_WS.search(raw):
        return False
    try:
        parsed = urlsplit(raw)
        _ = parsed.port
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and (parsed.hostname or "").lower() in allowed_hosts



def sanitize_gemini_spoken_text(raw: str) -> str:
    """Clean markdown, list bullets, code blocks, stage directions, and raw symbols for natural TTS."""
    if not raw:
        return ""
    s = _RE_GEMINI_CHROME_PREFIX.sub("", raw)
    s = _RE_IDLE_ECHO.sub("", s)
    s = _RE_CODE_FENCE.sub(" ", s)
    s = _RE_INLINE_CODE.sub(r"\1", s)
    s = _RE_MD_LINK.sub(r"\1", s)
    s = _RE_URL.sub("", s)
    s = _RE_MD_HEADING.sub("", s)
    s = _RE_MD_LIST.sub("", s)
    s = _RE_MD_BOLD.sub(r"\1", s)
    s = _RE_STAGE_PARENS.sub("", s)
    s = _RE_CITATIONS.sub("", s)
    s = _RE_SPECIAL_MD.sub("", s)
    s = _RE_MULTI_SPACE.sub(" ", s).strip()
    return s


def has_japanese_script(text: str) -> bool:
    """Return True when text contains at least one Hiragana, Katakana, or Kanji character."""
    return bool(_RE_JP_SCRIPT.search(text or ""))


def is_hangul_dominant(text: str) -> bool:
    """Return True when Hangul content exists without Japanese script or outnumbers Japanese script."""
    s = (text or "").strip()
    if not s:
        return False
    hangul_chars = sum(len(m.group(0)) for m in _RE_HANGUL_ALL.finditer(s))
    if hangul_chars == 0:
        return False
    jp_chars = len(_RE_JP_SCRIPT.findall(s))
    if jp_chars == 0:
        return True
    return hangul_chars >= jp_chars


_RE_HANGUL_TTS_STRIP = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]+[\s.,!?~…]*")
_RE_JP_KANA_TTS_STRIP = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]+[\s.,!?~…]*")
_RE_JP_AND_KANJI_TTS_STRIP = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff々〆ヵヶ]+"
    r"(?:[\s、。！？〜ー・]*[\u3040-\u30ff\u31f0-\u31ff\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff々〆ヵヶ]+)*"
    r"[、。！？〜ー・]*(?:[!?,.\s]+(?=\s|[\uac00-\ud7a3]|$))?"
)
_RE_KO_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?])")
_RE_KO_DUP_PUNCT = re.compile(r"([,])(?:\s*[,])+")
_RE_KO_LEADING_PUNCT = re.compile(r"^[\s,.;:!?、。！？・]+")
_RE_KO_TO_JP_BOUNDARY = re.compile(
    r"(?:\[VOICE:[A-Za-z0-9_-]{1,32}\]\s*)?(?:(?<=\s)…+\s*)?[「『（(]?[\u3040-\u30ff\u4e00-\u9fff]"
)


def has_korean_script(text: str) -> bool:
    """Return True when text contains at least one Hangul character."""
    return bool(_RE_HANGUL_ALL.search(text or ""))


def is_japanese_dominant(text: str) -> bool:
    """Return True when Japanese script exists without Hangul or outnumbers Hangul."""
    s = (text or "").strip()
    if not s:
        return False
    jp_chars = len(_RE_JP_SCRIPT.findall(s))
    if jp_chars == 0:
        return False
    hangul_chars = sum(len(m.group(0)) for m in _RE_HANGUL_ALL.finditer(s))
    if hangul_chars == 0:
        return True
    return jp_chars > hangul_chars


def sanitize_japanese_tts_text(raw: str, preserve_voice_tag: bool = False) -> str:
    """Clean TTS text and strictly strip Hangul and pipe separators so Fish Audio receives pure Japanese."""
    head = _BILINGUAL_SEP_RE.split(raw or "", 1)[0]
    vkey, head_no_tag = extract_voice_tag_prefix(head)
    s = sanitize_gemini_spoken_text(head_no_tag)
    if not s:
        return ""
    s = _RE_PIPE_SEPS.sub(" ", s)
    s = _RE_HANGUL_TTS_STRIP.sub(" ", s)
    s = _RE_MULTI_SPACE.sub(" ", s).strip()
    if not has_japanese_script(s):
        return ""
    if preserve_voice_tag and vkey:
        return f"[VOICE:{vkey}] {s}"
    return s


def sanitize_korean_tts_text(raw: str, preserve_voice_tag: bool = False) -> str:
    """Clean TTS text for Korean-reply mode, stripping stray `||` bilingual leaks, JP kana/kanji, and orphaned JP punct."""
    vkey_all, _ = extract_voice_tag_prefix(raw or "")
    parts = _BILINGUAL_SEP_RE.split(raw or "", 1)
    if len(parts) == 2:
        left_s, right_s = strip_voice_persona_tags(parts[0]), strip_voice_persona_tags(parts[1])
        # If Gemini accidentally emitted `JP || KO`, prefer the Korean side
        chosen = right_s if (has_korean_script(right_s) and not has_korean_script(left_s)) else left_s
    else:
        chosen = strip_voice_persona_tags(raw or "")
    s = sanitize_gemini_spoken_text(chosen)
    if not s:
        return ""
    s = _RE_PIPE_SEPS.sub(" ", s)
    s = _RE_JP_AND_KANJI_TTS_STRIP.sub(" ", s)
    s = s.replace("、", ", ").replace("。", ". ").replace("！", "!").replace("？", "?")
    s = _RE_MULTI_SPACE.sub(" ", s)
    s = _RE_KO_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _RE_KO_DUP_PUNCT.sub(r"\1", s)
    s = _RE_KO_LEADING_PUNCT.sub("", s)
    s = s.rstrip(" ,、・").strip()
    if not has_korean_script(s):
        return ""
    if preserve_voice_tag and vkey_all:
        return f"[VOICE:{vkey_all}] {s}"
    return s


def sanitize_korean_subtitle_out(raw: str) -> str:
    """Clean Korean inline subtitle segment returned after `||` (never leaking `[VOICE:...]` tags)."""
    s = strip_voice_persona_tags(raw or "")
    s = _RE_PIPE_SEPS.sub(" ", s)
    s = sanitize_gemini_spoken_text(s)
    return s.strip()


_RE_INLINE_MD_DRIFT = re.compile(r"[*_`~]+")


def _extract_cumulative_dom_delta(prev_full: str, new_full: str) -> str:
    """
    Compute the newly appended suffix between two cumulative DOM `innerText` snapshots,
    staying resilient when ChatGPT/Claude markdown conversion (e.g. `**word**` -> `<strong>word</strong>`)
    shrinks or shifts earlier characters mid-stream.
    """
    if not new_full:
        return ""
    if not prev_full:
        return new_full
    if new_full.startswith(prev_full):
        return new_full[len(prev_full) :]
    if prev_full.startswith(new_full):
        return ""

    # Find longest common prefix
    max_lcp = min(len(prev_full), len(new_full))
    lcp = 0
    while lcp < max_lcp and prev_full[lcp] == new_full[lcp]:
        lcp += 1

    # Anchor using trailing markdown-stripped substring of prev_full so formatting collapses never skip/duplicate chars
    prev_tail_clean = _RE_INLINE_MD_DRIFT.sub("", prev_full)
    if prev_tail_clean:
        search_start = max(0, lcp - 16)
        max_anchor = min(28, len(prev_tail_clean))
        min_anchor = 2 if len(prev_tail_clean) >= 2 else 1
        for k in range(max_anchor, min_anchor - 1, -1):
            anchor = prev_tail_clean[-k:]
            if not anchor.strip():
                continue
            pos = new_full.rfind(anchor, search_start)
            if pos != -1:
                return new_full[pos + len(anchor) :]

    # Fallback when full prefix changed unexpectedly without shrinking
    if len(new_full) > len(prev_full):
        return new_full[len(prev_full) :]
    return ""


class BilingualSentenceStreamParser:
    """
    Parses streaming `JP || KO` lines emitted by Gemini:
    - As soon as `||` appears on the active line, emits `(jp_clean, kr_future)` so Fish Audio TTS
      begins immediately with 0.00s added latency.
    - When the line finishes (`\\n` or `flush()`), resolves `kr_future` with the paired Korean subtitle.
    - If Gemini omits `||` on a line, falls back cleanly by emitting `(jp_clean, completed_empty_future)`.
    """

    def __init__(self, min_sentence_chars: int = 1) -> None:
        self.min_sentence_chars = max(1, int(min_sentence_chars))
        self._buffer = ""
        self._seen_len = 0
        self._last_seen_full = ""
        self._active_pair: tuple[str, Future[str]] | None = None

    def reset(self) -> None:
        self._buffer = ""
        self._seen_len = 0
        self._last_seen_full = ""
        if self._active_pair is not None:
            _, fut = self._active_pair
            if not fut.done():
                fut.set_result("")
            self._active_pair = None

    def feed(self, full_accumulated_text: str) -> list[tuple[str, Future[str]]]:
        if not full_accumulated_text:
            return []
        cleaned_full = _RE_GEMINI_CHROME_PREFIX.sub("", full_accumulated_text)
        if not cleaned_full:
            return []
        delta = _extract_cumulative_dom_delta(self._last_seen_full, cleaned_full)
        self._last_seen_full = cleaned_full
        self._seen_len = len(cleaned_full)
        return self.feed_delta(delta)

    @staticmethod
    def _split_ko_then_jp_segment(seg: str) -> tuple[str, str, int]:
        """Split an intermediate `KO_1 JP_2` segment (between two `||` separators) into `(ko_part, jp_part, jp_start_idx)`."""
        if not seg:
            return "", "", 0
        hangul_matches = list(_RE_HANGUL_ALL.finditer(seg))
        if not hangul_matches:
            return "", seg, 0
        last_h_end = hangul_matches[-1].end()
        tail = seg[last_h_end:]
        m_jp = _RE_KO_TO_JP_BOUNDARY.search(tail)
        if m_jp is None:
            return seg, "", len(seg)
        jp_start = last_h_end + m_jp.start()
        return seg[:jp_start], seg[jp_start:], jp_start

    def feed_delta(self, delta: str) -> list[tuple[str, Future[str]]]:
        if not delta:
            return []
        self._buffer += delta
        emitted: list[tuple[str, Future[str]]] = []

        while "\n" in self._buffer:
            line, rest = self._buffer.split("\n", 1)
            self._buffer = rest
            emitted.extend(self._finalize_line_pairs(line))

        # Active incomplete line: emit each JP sentence as soon as its `||` arrives,
        # and if multiple `JP || KO` pairs share one line without newlines, split & emit sequentially.
        while self._buffer:
            seps = list(_BILINGUAL_SEP_RE.finditer(self._buffer))
            if not seps:
                break
            if self._active_pair is None:
                sep = seps[0]
                jp_raw = self._buffer[: sep.start()]
                if not is_hangul_dominant(jp_raw):
                    jp_clean = sanitize_japanese_tts_text(jp_raw, preserve_voice_tag=True)
                    if len(strip_voice_persona_tags(jp_clean)) >= self.min_sentence_chars and has_japanese_script(jp_clean):
                        kr_fut: Future[str] = Future()
                        self._active_pair = (jp_clean, kr_fut)
                        emitted.append((jp_clean, kr_fut))
                    else:
                        break
                else:
                    break
            if len(seps) >= 2 and self._active_pair is not None:
                between = self._buffer[seps[0].end() : seps[1].start()]
                ko_part, jp_next, jp_offset = self._split_ko_then_jp_segment(between)
                if jp_next and has_japanese_script(jp_next):
                    _, fut = self._active_pair
                    self._active_pair = None
                    if not fut.done():
                        fut.set_result(sanitize_korean_subtitle_out(ko_part))
                    self._buffer = self._buffer[seps[0].end() + jp_offset :]
                    continue
            break

        return emitted

    def _build_completed_pair(self, left_raw: str, right_raw: str) -> tuple[str, Future[str]] | None:
        left_vkey, _ = extract_voice_tag_prefix(left_raw)
        left_jp = sanitize_japanese_tts_text(left_raw, preserve_voice_tag=True)
        right_jp = sanitize_japanese_tts_text(right_raw, preserve_voice_tag=True)
        if (
            (not left_jp or is_hangul_dominant(left_raw))
            and right_jp
            and has_japanese_script(right_jp)
            and (not is_hangul_dominant(right_raw))
        ):
            # Recover swapped `한국어 번역 || 일본어 대사` lines cleanly
            jp_clean = right_jp
            if left_vkey and not extract_voice_tag_prefix(jp_clean)[0]:
                jp_clean = f"[VOICE:{left_vkey}] {jp_clean}"
            ko_clean = sanitize_korean_subtitle_out(left_raw)
        elif not is_hangul_dominant(left_raw):
            jp_clean = left_jp
            ko_clean = sanitize_korean_subtitle_out(right_raw)
        else:
            jp_clean = ""
            ko_clean = ""

        if len(strip_voice_persona_tags(jp_clean)) >= self.min_sentence_chars and has_japanese_script(jp_clean):
            kr_fut: Future[str] = Future()
            kr_fut.set_result(ko_clean)
            return (jp_clean, kr_fut)
        return None

    def _finalize_line_pairs(self, line: str) -> list[tuple[str, Future[str]]]:
        seps = list(_BILINGUAL_SEP_RE.finditer(line))
        if len(seps) >= 2:
            segments: list[str] = []
            prev_end = 0
            for m in seps:
                segments.append(line[prev_end : m.start()])
                prev_end = m.end()
            segments.append(line[prev_end:])

            results: list[tuple[str, Future[str]]] = []
            cur_left = segments[0]
            for seg_idx in range(1, len(segments)):
                raw_mid = segments[seg_idx]
                if seg_idx < len(segments) - 1:
                    ko_part, next_left, _ = self._split_ko_then_jp_segment(raw_mid)
                else:
                    ko_part, next_left = raw_mid, ""

                if seg_idx == 1 and self._active_pair is not None:
                    _, fut = self._active_pair
                    self._active_pair = None
                    if not fut.done():
                        fut.set_result(sanitize_korean_subtitle_out(ko_part))
                else:
                    pair = self._build_completed_pair(cur_left, ko_part)
                    if pair is not None:
                        results.append(pair)
                cur_left = next_left
            return results

        if len(seps) == 1:
            sep = seps[0]
            left_raw = line[: sep.start()]
            right_raw = line[sep.end() :]
            if self._active_pair is not None:
                _, fut = self._active_pair
                self._active_pair = None
                ko_clean = sanitize_korean_subtitle_out(right_raw)
                if not fut.done():
                    fut.set_result(ko_clean)
                return []

            pair = self._build_completed_pair(left_raw, right_raw)
            return [pair] if pair is not None else []

        # Fallback if a complete line arrived without `||`
        if self._active_pair is not None:
            _, fut = self._active_pair
            self._active_pair = None
            if not fut.done():
                fut.set_result("")
        if is_hangul_dominant(line):
            return []
        jp_clean = sanitize_japanese_tts_text(line, preserve_voice_tag=True)
        if len(strip_voice_persona_tags(jp_clean)) >= self.min_sentence_chars and has_japanese_script(jp_clean):
            empty_fut: Future[str] = Future()
            empty_fut.set_result("")
            return [(jp_clean, empty_fut)]
        return []

    def _finalize_line(self, line: str) -> tuple[str, Future[str]] | None:
        pairs = self._finalize_line_pairs(line)
        return pairs[0] if pairs else None

    def flush(self) -> list[tuple[str, Future[str]]]:
        emitted: list[tuple[str, Future[str]]] = []
        rem = self._buffer
        self._buffer = ""
        if rem or self._active_pair is not None:
            emitted.extend(self._finalize_line_pairs(rem))
        return emitted


class IncrementalSentenceSplitter:
    """
    Streams complete spoken sentences as text accumulates (from MutationObserver or SSE),
    preserving trailing punctuation pairs ('！？', '……') so Fish Audio parallel TTS starts immediately.
    When `japanese_only=True`, strictly rejects Hangul/non-Japanese sentences before TTS emission.
    """

    def __init__(self, min_sentence_chars: int = 2, japanese_only: bool = False, korean_only: bool = False) -> None:
        self.min_sentence_chars = max(1, int(min_sentence_chars))
        self.japanese_only = bool(japanese_only)
        self.korean_only = bool(korean_only) and not self.japanese_only
        self._buffer = ""
        self._seen_len = 0
        self._last_seen_full = ""
        self._line_voice_tag = ""

    def reset(self) -> None:
        self._buffer = ""
        self._seen_len = 0
        self._last_seen_full = ""
        self._line_voice_tag = ""

    def feed(self, full_accumulated_text: str) -> list[str]:
        """Feed cumulative response text (e.g. from DOM MutationObserver) and emit new finished sentences."""
        if not full_accumulated_text:
            return []
        cleaned_full = _RE_GEMINI_CHROME_PREFIX.sub("", full_accumulated_text)
        if not cleaned_full:
            return []
        delta = _extract_cumulative_dom_delta(self._last_seen_full, cleaned_full)
        self._last_seen_full = cleaned_full
        self._seen_len = len(cleaned_full)
        return self.feed_delta(delta)

    def feed_delta(self, delta: str) -> list[str]:
        """Feed incremental text delta (e.g. from SSE) and emit finished sentences."""
        if not delta:
            return []
        self._buffer += delta
        emitted: list[str] = []

        def _apply_line_voice_tag(raw_chunk: str, ends_line: bool) -> str:
            vkey, body = extract_voice_tag_prefix(raw_chunk)
            if vkey:
                self._line_voice_tag = "" if vkey in ("base", "default", "main", "normal") else vkey
            eff_tag = self._line_voice_tag
            if ends_line:
                self._line_voice_tag = ""
            return f"[VOICE:{eff_tag}] {body}" if (eff_tag and body) else body

        while True:
            match = _SENTENCE_SPLIT_RE.search(self._buffer)
            if not match:
                break
            end_idx = match.end()
            tail = self._buffer[end_idx:]
            # Wait until at least 2 non-whitespace characters follow the punctuation so '！？' / quotes stay intact
            if len(tail.strip()) < 2:
                break
            candidate = self._buffer[:end_idx]
            self._buffer = tail
            ends_line = "\n" in candidate or ("\n" in tail[:2])
            tagged_candidate = _apply_line_voice_tag(candidate, ends_line=ends_line)
            if self.japanese_only:
                if is_hangul_dominant(tagged_candidate):
                    continue
                cleaned = sanitize_japanese_tts_text(tagged_candidate, preserve_voice_tag=True)
                if cleaned and has_japanese_script(cleaned):
                    emitted.append(cleaned)
                continue
            if self.korean_only:
                if is_japanese_dominant(tagged_candidate) and not has_korean_script(tagged_candidate):
                    continue
                cleaned = sanitize_korean_tts_text(tagged_candidate, preserve_voice_tag=True)
                if cleaned and has_korean_script(cleaned):
                    emitted.append(cleaned)
                continue
            v_tag, v_body = extract_voice_tag_prefix(tagged_candidate)
            cleaned_body = sanitize_gemini_spoken_text(v_body)
            cleaned = f"[VOICE:{v_tag}] {cleaned_body}" if (v_tag and cleaned_body) else cleaned_body
            if len(cleaned_body) >= self.min_sentence_chars:
                emitted.append(cleaned)
        return emitted

    def flush(self) -> list[str]:
        """Emit any remaining tail once streaming finishes."""
        raw_rem = self._buffer
        self._buffer = ""
        vkey, body = extract_voice_tag_prefix(raw_rem)
        if vkey:
            self._line_voice_tag = "" if vkey in ("base", "default", "main", "normal") else vkey
        eff_tag = self._line_voice_tag
        self._line_voice_tag = ""
        tagged_rem = f"[VOICE:{eff_tag}] {body}" if (eff_tag and body) else body
        if self.japanese_only:
            if is_hangul_dominant(tagged_rem):
                return []
            rem = sanitize_japanese_tts_text(tagged_rem, preserve_voice_tag=True)
            if rem and has_japanese_script(rem):
                return [rem]
            return []
        if self.korean_only:
            if is_japanese_dominant(tagged_rem) and not has_korean_script(tagged_rem):
                return []
            rem = sanitize_korean_tts_text(tagged_rem, preserve_voice_tag=True)
            if rem and has_korean_script(rem):
                return [rem]
            return []
        rem_body = sanitize_gemini_spoken_text(body)
        rem = f"[VOICE:{eff_tag}] {rem_body}" if (eff_tag and rem_body) else rem_body
        if len(rem_body) >= 1:
            return [rem]
        return []


def _is_character_dna_already_embedded(clean_persona: str, clean_dna: str) -> bool:
    """Return True if `clean_dna` is already contained inside `clean_persona` to prevent duplicate injection."""
    if not clean_dna:
        return True
    if not clean_persona:
        return False
    if clean_dna in clean_persona:
        return True
    first_line = clean_dna.splitlines()[0].strip()
    if first_line and first_line in clean_persona:
        return True
    if has_character_dna_header(clean_dna) and has_character_dna_header(clean_persona):
        return True
    return False


def build_first_message_prompt(
    persona_prompt: str,
    use_japanese_lock: bool = False,
    bilingual_inline: bool = False,
    ko_style_guide: str = "",
    jp_beginner_coach: bool = False,
    use_korean_lock: bool = False,
    memory_context: str = "",
    variant_directive: str = "",
    character_dna_block: str = "",
    study_library_toc: str = "",
    notebook_name: str = "",
) -> str:
    """Combine user/character persona, optional Canon DNA block, memory context, study library TOC, NotebookLM guidance, high-recency variant directive, and output rules."""
    clean_persona = (persona_prompt or "").strip()
    clean_dna = (character_dna_block or "").strip()
    clean_guide = (ko_style_guide or "").strip()
    clean_memory = (memory_context or "").strip()
    clean_study_toc = (study_library_toc or "").strip()
    clean_nb_name = (notebook_name or "").strip()
    clean_variant_dir = (variant_directive or "").strip()
    parts = []
    if clean_persona:
        parts.append(f"[캐릭터 페르소나 설정]\n{clean_persona}")
    if clean_dna and not _is_character_dna_already_embedded(clean_persona, clean_dna):
        parts.append(clean_dna)
    if clean_memory:
        parts.append(clean_memory)
    if clean_study_toc:
        parts.append(clean_study_toc)
    if clean_nb_name:
        if use_japanese_lock and not use_korean_lock:
            parts.append(
                f"[連携NotebookLM知識ベース: {clean_nb_name}]\n"
                "・このチャットには教科書・解説書をまとめたNotebookLMノートブックが接続されている。教材の理論・公式・章間の繋がりを頭の中の知識として自在に横断活用し、キャラクター本来の口調・距離感を崩さず話し言葉で説明すること。\n"
                "・発話テキストにファイル名(.pdf/.md)や機械的な出典番号([1]等)を絶対に読み上げないこと。画像が同時に添付されたターンは、OCR誤字より添付画像の生の数式・グラフを最優先すること。"
            )
        else:
            parts.append(
                f"[연결된 NotebookLM 통합 지식 베이스: {clean_nb_name}]\n"
                "- 이 대화방에는 전공책·기출해설을 통합한 NotebookLM 노트북이 연결되어 있다. 앞뒤 장의 이론·공식·비교 논리를 머릿속 전체 지식으로 자유롭게 연결해 설명하되, 캐릭터 고유의 말투와 거리감을 끝까지 유지하라.\n"
                "- 음성으로 읽힐 대사 본문에는 `.pdf`/`.md` 같은 파일명이나 출처 각주 번호([1] 등)를 절대 출력하지 마라. 같은 턴에 원본 페이지/화면 이미지가 함께 첨부되면 OCR 오타보다 이미지 속 실제 수식·그래프·화살표를 최우선 기준으로 삼아라."
            )
    if (not use_japanese_lock) and clean_guide:
        parts.append(clean_guide)
    parts.append(IDLE_PING_COACH_SYSTEM_RULE if (jp_beginner_coach and not use_korean_lock) else IDLE_PING_SYSTEM_RULE)
    if clean_variant_dir:
        # Place 2-A~2-D variant contrast rules near the high-recency tail so boilerplate never buries them
        parts.append(clean_variant_dir)
    if use_japanese_lock:
        if bilingual_inline:
            bilingual_rule = (
                f"{BILINGUAL_STREAM_OUTPUT_RULE}\n\n{build_jp_coach_bilingual_addon()}"
                if jp_beginner_coach
                else BILINGUAL_STREAM_OUTPUT_RULE
            )
            if clean_guide:
                parts.append(
                    f"{bilingual_rule}\n\n"
                    f"[`||` 오른쪽 한국어 번역 자막 전용 말투 가이드 — 왼쪽 일본어 원작 말투에는 절대 적용 금지(일본어·한국어 경어/반말 층위가 다른 캐릭터는 각 언어 원작 기준을 독립 유지)]\n"
                    f"{clean_guide}"
                )
            else:
                parts.append(bilingual_rule)
        else:
            parts.append(JAPANESE_VOICE_OUTPUT_LOCK)
    elif use_korean_lock:
        parts.append(KOREAN_VOICE_OUTPUT_LOCK)
    return "\n\n".join(parts)


_IDLE_PING_SILENCE_CUE = (
    "(무음 감지: 선생님이 잠시 말이 없으니 캐릭터 본인의 성격과 말투로 먼저 자연스럽게 말을 걸어라. `[IDLE_PING]` 단어는 절대 말하지 마라.)"
)

_TRANSIENT_PREFIX_HEADERS: tuple[str, ...] = (
    "[실시간 화면 공유 상황",
    "[リアルタイム画面共有状況",
    "[로컬 공부 서재",
    "[ローカル勉強書庫",
    "[장기 대화 페르소나 재고정",
    "[長期会話ペルソナ再固定",
    "[長期会話",
    "[화법 교정 알림",
    "[口調矯正通知",
    "[선톡 화법 힌트",
    "[先掛け口調ヒント",
    "[최신 기억 업데이트",
    "[最新記憶アップデート",
    "[최우선 출력 언어 고정",
    "[실시간 이중언어 출력 규칙",
)

_TRIGGER_TOKENS: tuple[str, ...] = (
    IDLE_PING_TOKEN,
    SCREEN_CHANGE_REACT_TOKEN,
    STUDY_STUCK_CHECKIN_TOKEN,
)


def _strip_leading_transient_blocks(raw: str) -> str:
    """Strip any leading transient prefix blocks (screen addon, refresh, drift note, idle cue) separated by blank lines."""
    cur = (raw or "").strip()
    while cur:
        matched = False
        for hdr in _TRANSIENT_PREFIX_HEADERS:
            if cur.startswith(hdr):
                split_idx = cur.find("\n\n")
                if split_idx != -1:
                    cur = cur[split_idx + 2 :].strip()
                    matched = True
                break
        if not matched:
            break
    return cur


def _strip_turn_wrapper_for_history(text: str) -> str:
    """Extract the clean user utterance from a wrapped per-turn prompt so API history never duplicates boilerplate."""
    raw = (text or "").strip()
    if not raw:
        return ""
    stripped = _strip_leading_transient_blocks(raw)
    prefix = "[선생님의 말]\n"
    prefix_idx = stripped.find(prefix)
    if prefix_idx != -1:
        body = stripped[prefix_idx + len(prefix) :]
        markers = (
            "\n\n[출력 ",
            "\n\n[일본어 눈높이 배려",
            "\n\n[日本語思いやり会話",
            "\n\n[커스텀 페르소나 유지",
            "\n\n[🌸",
            "\n\n[페르소나",
            "\n\n[캐릭터",
            "\n\n[キャラ維持",
            "\n\n[ペルソナ維持",
            "\n\n[カスタムペルソナ維持",
            "\n\n[長期会話",
            "\n\n[장기 대화",
            "\n\n[화법 교정",
            "\n\n[口調矯正",
            "\n\n[최신 기억",
            "\n\n[VOICE",
            "\n\n(출력 ",
            "\n\n(무음 ",
        )
        earliest = -1
        for marker in markers:
            idx = body.find(marker)
            if idx != -1 and (earliest == -1 or idx < earliest):
                earliest = idx
        if earliest != -1:
            body = body[:earliest]
        cleaned = body.strip()
        if cleaned:
            return cleaned
    for tok in _TRIGGER_TOKENS:
        if stripped.startswith(tok):
            return tok
    return stripped or raw


def _has_persona_refresh_header(text: str) -> bool:
    s = str(text or "")
    return any(hdr in s for hdr in _REFRESH_HEADER_MARKERS)


def _build_effective_refresh_block(
    persona_refresh_block: str,
    persona_anchor_fallback: str,
    next_turn: int,
) -> str:
    refresh_txt = (persona_refresh_block or "").strip()
    if not refresh_txt and (persona_anchor_fallback or "").strip():
        refresh_txt = f"[장기 대화 페르소나 재고정 — {next_turn}턴]\n{persona_anchor_fallback.strip()}"
    return refresh_txt


def _build_compact_memory_delta(new_memory: str, prev_memory: str, max_chars: int = 600) -> str:
    """Build a compact <=600-char browser memory-delta block when mid-call memory updates."""
    clean_new = (new_memory or "").strip()
    clean_prev = (prev_memory or "").strip()
    if not clean_new or clean_new == clean_prev:
        return ""
    prev_lines = {ln.strip() for ln in clean_prev.splitlines() if ln.strip()}
    diff_lines = [ln.strip() for ln in clean_new.splitlines() if ln.strip() and ln.strip() not in prev_lines]
    body = "\n".join(diff_lines) if diff_lines else clean_new
    header = "[최신 기억 업데이트]"
    budget = max(80, int(max_chars) - len(header) - 1)
    if len(body) > budget:
        body = body[: max(1, budget - 1)].rstrip() + "…"
    out = f"{header}\n{body}"
    return out[:max_chars]


def _extract_bilingual_jp_side(raw: str) -> str:
    """Extract only the Japanese left-of-`||` portion from a bilingual reply."""
    text = (raw or "").strip()
    if not text or not _BILINGUAL_SEP_RE.search(text):
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sep_lines = [ln for ln in lines if _BILINGUAL_SEP_RE.search(ln)]
    if len(sep_lines) == 1 and len(lines) > 1:
        left, _ = _BILINGUAL_SEP_RE.split(text, 1)
        return left.strip()
    jp_parts: list[str] = []
    for ln in lines:
        if _BILINGUAL_SEP_RE.search(ln):
            left, _ = _BILINGUAL_SEP_RE.split(ln, 1)
            if left.strip():
                jp_parts.append(left.strip())
    return "\n".join(jp_parts).strip()


def _strip_bilingual_ko_side_for_history(text: str) -> str:
    """Strip `|| Korean subtitle` suffixes from an assistant history turn when bilingual mode turns OFF."""
    raw = (text or "").strip()
    if not raw or not _BILINGUAL_SEP_RE.search(raw):
        return raw
    jp_only = _extract_bilingual_jp_side(raw)
    return jp_only or raw


def _sanitize_assistant_reply_for_history(
    raw_text: str,
    emitted_text: str,
    *,
    use_japanese_lock: bool,
    use_korean_lock: bool,
    bilingual_active: bool,
) -> str:
    """Ensure dropped wrong-script sentences from a partial-turn drift never poison API conversation history."""
    raw = (raw_text or "").strip()
    emitted = (emitted_text or "").strip()
    if not raw:
        return ""
    if bilingual_active:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        valid_pairs: list[str] = []
        for ln in lines:
            if _BILINGUAL_SEP_RE.search(ln):
                left, _ = _BILINGUAL_SEP_RE.split(ln, 1)
                left_clean = strip_voice_persona_tags(left).strip()
                if left_clean and has_japanese_script(left_clean) and not is_hangul_dominant(left_clean):
                    valid_pairs.append(ln)
        if valid_pairs:
            return "\n".join(valid_pairs)
        return raw
    if use_japanese_lock:
        if has_korean_script(strip_voice_persona_tags(raw)):
            kept: list[str] = []
            for seg in re.split(r"(?<=[。！？!?\n])", raw):
                s = seg.strip()
                if not s:
                    continue
                s_clean = strip_voice_persona_tags(s).strip()
                if not s_clean:
                    continue
                if has_japanese_script(s_clean) and not is_hangul_dominant(s_clean):
                    kept.append(s)
            if kept:
                return " ".join(kept).strip()
            if emitted:
                return emitted
        return raw
    if use_korean_lock:
        if has_japanese_script(strip_voice_persona_tags(raw)):
            kept = []
            for seg in re.split(r"(?<=[.!?。！？\n])", raw):
                s = seg.strip()
                if not s:
                    continue
                s_clean = strip_voice_persona_tags(s).strip()
                if not s_clean:
                    continue
                if has_korean_script(s_clean) and not is_japanese_dominant(s_clean):
                    kept.append(s)
            if kept:
                return " ".join(kept).strip()
            if emitted:
                return emitted
        return raw
    return raw


def _resolve_drift_reply_lang(
    reply_text: str,
    *,
    use_japanese_lock: bool,
    use_korean_lock: bool,
) -> str:
    if use_korean_lock and not use_japanese_lock:
        return "ko"
    if use_japanese_lock:
        return "ja"
    clean = strip_voice_persona_tags(reply_text or "").strip()
    if has_korean_script(clean) and not has_japanese_script(clean):
        return "ko"
    return "ja"


def _sanitize_opening_for_banmal(text: str) -> str:
    """Replace polite meta-instruction endings (`~하세요`/`~세요`) with neutral plain form (`~하라`) for banmal priming."""
    if not text:
        return ""
    s = str(text)
    replacements = (
        ("출력하세요", "출력하라"),
        ("말하세요", "말하라"),
        ("대답하세요", "대답하라"),
        ("시작하세요", "시작하라"),
        ("인사하세요", "인사하라"),
        ("건네세요", "건네라"),
        ("이어가세요", "이어가라"),
        ("주세요", "달라"),
        ("하세요", "하라"),
    )
    for src_tok, dst_tok in replacements:
        s = s.replace(src_tok, dst_tok)
    return s


def wrap_user_turn_for_japanese_lock(
    user_text: str,
    use_japanese_lock: bool,
    bilingual_inline: bool = False,
    jp_beginner_coach: bool = False,
    use_korean_lock: bool = False,
    persona_anchor: str = "",
    turn_prefix_addon: str = "",
) -> str:
    """Wrap per-turn user input to enforce output language AND keep the active persona anchored."""
    raw = (user_text or "").strip()
    if not raw:
        return user_text
    anchor = (persona_anchor or "").strip()
    anchor_suffix = f"\n{anchor}" if anchor else ""
    addon = (turn_prefix_addon or "").strip()
    is_idle = (raw == IDLE_PING_TOKEN) or (IDLE_PING_TOKEN in raw)

    def _with_addon(body: str) -> str:
        return f"{addon}\n\n{body}" if addon else body

    if use_korean_lock and not use_japanese_lock:
        if is_idle:
            return _with_addon(
                f"{raw}\n"
                f"{_IDLE_PING_SILENCE_CUE}\n"
                f"(출력 언어 강제: 일본어·`||` 금지, 캐릭터의 한국어 화법 DNA에 맞는 100% 자연스러운 한국어 구어체 대사만 출력){anchor_suffix}"
            )
        return _with_addon(
            f"[선생님의 말]\n{raw}\n\n"
            "[출력 언어 강제: 일본어·번역·`||` 구분자·메타 설명 절대 금지. "
            f"반드시 캐릭터의 한국어 화법 DNA(지정된 말투·1인칭·호칭·어미)를 엄수해 100% 자연스러운 한국어 구어체 대사만 출력하라]{anchor_suffix}"
        )
    if not use_japanese_lock:
        if is_idle:
            return _with_addon(f"{raw}\n{_IDLE_PING_SILENCE_CUE}{anchor_suffix}")
        if anchor:
            return _with_addon(f"[선생님의 말]\n{raw}\n\n{anchor}")
        if addon:
            return _with_addon(f"[선생님의 말]\n{raw}")
        return user_text
    if jp_beginner_coach:
        reminder = build_jp_coach_turn_reminder(
            bilingual_inline=bilingual_inline,
            is_idle_ping=is_idle,
        )
        if is_idle:
            return _with_addon(f"{raw}\n{reminder}{anchor_suffix}")
        return _with_addon(f"[선생님의 말]\n{raw}\n\n{reminder}{anchor_suffix}")
    if is_idle:
        if bilingual_inline:
            return _with_addon(
                f"{raw}\n"
                f"{_IDLE_PING_SILENCE_CUE}\n"
                f"(출력 형식 강제: 반드시 `일본어 대사 || 한국어 번역` 형식으로만 말할 것){anchor_suffix}"
            )
        return _with_addon(
            f"{raw}\n"
            f"{_IDLE_PING_SILENCE_CUE}\n"
            f"(출력 언어 강제: 한국어 금지, 캐릭터의 100% 자연스러운 일본어 구어체 대사만 출력){anchor_suffix}"
        )
    if bilingual_inline:
        return _with_addon(
            f"[선생님의 말]\n{raw}\n\n"
            "[출력 형식 강제: 한국어 질문이더라도 한국어 단독 응답·설명 금지. "
            f"반드시 한 문장씩 `일본어 대사 || 한국어 번역` 형식으로만 대답하라(왼쪽은 일본어 원작 화법, 오른쪽은 한국어 자막 가이드 화법을 각각 독립 준수)]{anchor_suffix}"
        )
    return _with_addon(
        f"[선생님의 말]\n{raw}\n\n"
        "[출력 언어 강제: 위 한국어 말에 대답할 때도 한국어·한글·번역·메타 설명 절대 금지. "
        f"반드시 캐릭터 본인으로서 100% 자연스러운 일본어 구어체 대사만 출력하라]{anchor_suffix}"
    )


def _needs_japanese_repair_retry(
    raw_text: str,
    emitted_text: str,
    use_japanese_lock: bool,
    bilingual_active: bool = False,
) -> bool:
    """Return True when a Japanese-locked reply produced non-empty non-Japanese, Hangul-dominated,
    or missing-`||` (in bilingual mode) text AND nothing valid in Japanese has been emitted to TTS yet.
    """
    if not use_japanese_lock:
        return False
    raw = (raw_text or "").strip()
    if not raw:
        return False
    emitted_clean = strip_voice_persona_tags(emitted_text or "").strip()
    if emitted_clean and has_japanese_script(emitted_clean) and not is_hangul_dominant(emitted_clean):
        return False
    if bilingual_active:
        if not _BILINGUAL_SEP_RE.search(raw):
            return True
        jp_side = _extract_bilingual_jp_side(raw)
        if not jp_side:
            return True
        return is_hangul_dominant(jp_side) or (not has_japanese_script(jp_side))
    return is_hangul_dominant(raw) or (not has_japanese_script(raw))


def _needs_korean_repair_retry(
    raw_text: str,
    emitted_text: str,
    use_korean_lock: bool,
) -> bool:
    """Return True when a Korean-locked reply produced Japanese-only or non-Korean text
    AND nothing valid in Korean has been emitted to TTS yet (preventing spliced double audio).
    """
    if not use_korean_lock:
        return False
    raw = (raw_text or "").strip()
    if not raw:
        return False
    emitted_clean = strip_voice_persona_tags(emitted_text or "").strip()
    if emitted_clean and has_korean_script(emitted_clean) and not is_japanese_dominant(emitted_clean):
        return False
    return is_japanese_dominant(raw) or (not has_korean_script(raw))


def _build_korean_repair_prompt(
    bad_reply: str = "",
    *,
    persona_anchor: str = "",
    char_data: dict[str, Any] | None = None,
) -> str:
    """Build a short urgent plain-form 1-shot self-healing instruction to regenerate a leaked Japanese reply in Korean."""
    bad_preview = _RE_MULTI_SPACE.sub(" ", (bad_reply or "").strip())[:80]
    cues = build_register_repair_cues(char_data, "ko") if char_data else {}
    cue_line = str(cues.get("summary_line") or "").strip()
    anchor_line = (persona_anchor or "").strip()
    extra_parts: list[str] = []
    if cue_line:
        extra_parts.append(f"[캐릭터 화법 기준] {cue_line}")
    if anchor_line:
        extra_parts.append(anchor_line)
    extra = ("\n" + "\n".join(extra_parts)) if extra_parts else ""
    return (
        "[시스템 긴급 언어 교정 — 방금 일본어 응답 폐기]\n"
        f"직전 응답({bad_preview!r})이 일본어로 출력되어 한국어 음성 합성이 차단됨.\n"
        "사과('알겠습니다', '죄송합니다' 등)나 설명을 절대 출력하지 말고, 직전 선생님의 말에 대해 "
        "캐릭터의 한국어 화법 DNA(지정된 말투·1인칭·호칭·어미)를 엄수해 100% 자연스러운 한국어 구어체 대사만 지금 즉시 다시 출력하라. 일본어·`||`·괄호·지문 절대 금지."
        f"{extra}"
    )


def _build_japanese_repair_prompt(
    bad_reply: str = "",
    bilingual_inline: bool = False,
    *,
    persona_anchor: str = "",
    char_data: dict[str, Any] | None = None,
) -> str:
    """Build a short urgent plain-form 1-shot self-healing instruction to regenerate the discarded reply in Japanese."""
    bad_preview = _RE_MULTI_SPACE.sub(" ", (bad_reply or "").strip())[:80]
    cues = build_register_repair_cues(char_data, "ja", bilingual=bilingual_inline) if char_data else {}
    cue_line = str(cues.get("summary_line") or "").strip()
    anchor_line = (persona_anchor or "").strip()
    extra_parts: list[str] = []
    if cue_line:
        extra_parts.append(f"[キャラ口調基準] {cue_line}")
    if anchor_line:
        extra_parts.append(anchor_line)
    extra = ("\n" + "\n".join(extra_parts)) if extra_parts else ""
    if bilingual_inline:
        return (
            "[시스템 긴급 언어 교정 — 방금 응답 폐기]\n"
            f"직전 응답({bad_preview!r})이 `일본어 대사 || 한국어 번역` 형식을 어기거나 일본어가 누락됨.\n"
            "사과나 메타 설명 없이, 직전 선생님의 말에 대해 캐릭터 본인의 자연스러운 일본어 구어체로 지금 즉시 다시 대답하라.\n"
            "반드시 모든 줄을 `일본어 대사 || 한국어 번역`으로만 출력하라."
            f"{extra}"
        )
    return (
        "[시스템 긴급 언어 교정 — 방금 한국어 응답 폐기]\n"
        f"직전 응답({bad_preview!r})이 한국어로 출력되어 음성 합성이 차단됨.\n"
        "사과('알겠습니다', '죄송합니다' 등)나 설명을 절대 출력하지 말고, 직전 선생님의 말에 대해 "
        "캐릭터 본인의 100% 자연스러운 일본어(히라가나·가타카나·한자) 구어체 대사만 지금 즉시 다시 출력하라. 한글·괄호·지문·번역 절대 금지."
        f"{extra}"
    )


def _build_register_repair_prompt(
    bad_reply: str,
    drift_info: dict[str, Any],
    *,
    reply_lang: str,
    bilingual_inline: bool = False,
    persona_anchor: str = "",
    char_data: dict[str, Any] | None = None,
) -> str:
    """Build a concise plain-form 1-shot repair instruction when speech register drifted before TTS emission."""
    bad_preview = _RE_MULTI_SPACE.sub(" ", (bad_reply or "").strip())[:80]
    cues = build_register_repair_cues(char_data, reply_lang, bilingual=bilingual_inline) if char_data else {}
    cue_line = str(cues.get("summary_line") or "").strip()
    anchor_line = (persona_anchor or "").strip()
    expected = str(drift_info.get("expected") or "")
    observed = str(drift_info.get("observed") or "")
    extra_parts: list[str] = []
    if cue_line:
        extra_parts.append(f"[캐릭터 화법 고정] {cue_line}")
    if anchor_line:
        extra_parts.append(anchor_line)
    extra = ("\n" + "\n".join(extra_parts)) if extra_parts else ""
    if reply_lang == "ja" and not bilingual_inline:
        return (
            "[システム緊急口調矯正 — 直前の応答を破棄]\n"
            f"直前応答({bad_preview!r})で口調逸脱を検知(期待={expected} / 検知={observed})。\n"
            "謝罪やメタ説明は一切出さず、直前の先生の言葉に対してキャラクター本来の口調・一人称・呼称・語尾だけで今すぐ自然に言い直せ。"
            f"{extra}"
        )
    if bilingual_inline:
        return (
            "[시스템 긴급 화법 교정 — 방금 응답 폐기]\n"
            f"직전 응답({bad_preview!r})에서 말투/호칭 이탈이 감지됨(기대={expected} / 감지={observed}).\n"
            "사과나 설명 없이 직전 선생님의 말에 대해 왼쪽 일본어 원작 화법과 오른쪽 한국어 화법 DNA를 각각 엄수해 `일본어 대사 || 한국어 번역` 형식으로 지금 즉시 다시 대답하라."
            f"{extra}"
        )
    return (
        "[시스템 긴급 화법 교정 — 방금 응답 폐기]\n"
        f"직전 응답({bad_preview!r})에서 캐릭터 말투/호칭 이탈이 감지됨(기대={expected} / 감지={observed}).\n"
        "사과('알겠습니다', '죄송합니다' 등)나 설명을 절대 출력하지 말고, 직전 선생님의 말에 대해 캐릭터 본인의 지정된 말투·1인칭·호칭·어미로 지금 즉시 다시 대답하라."
        f"{extra}"
    )


def _build_next_turn_drift_correction_note(
    drift_info: dict[str, Any],
    *,
    reply_lang: str,
    bilingual_inline: bool = False,
    char_data: dict[str, Any] | None = None,
) -> str:
    """Build a 1-line live correction note for the next turn after an already-emitted or unrecovered register drift."""
    cues = build_register_repair_cues(char_data, reply_lang, bilingual=bilingual_inline) if char_data else {}
    cue_line = str(cues.get("summary_line") or "").strip()
    expected = str(drift_info.get("expected") or "")
    observed = str(drift_info.get("observed") or "")
    if reply_lang == "ja" and not bilingual_inline:
        target = cue_line or f"基準={expected}"
        return f"[口調矯正通知: 直前ターンで口調逸脱({observed})を検知。今ターンから必ず {target} を厳守し、謝罪やメタ言及はせず自然に返答せよ。]"
    target = cue_line or f"기준={expected}"
    return f"[화법 교정 알림: 직전 턴에서 말투/호칭 이탈({observed}) 감지됨. 이번 턴부터 반드시 {target} 기준을 엄수하고 사과·메타 언급 없이 자연스럽게 대답하라.]"

