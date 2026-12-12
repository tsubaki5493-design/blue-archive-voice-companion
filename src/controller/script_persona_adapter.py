"""
Character Script Persona Adaptation Engine & Korean Inline Acting Tag System
----------------------------------------------------------------------------
Transforms arbitrary reading text (study notes, textbooks, articles, stories,
plain prose) into natural, character-faithful Blue Archive spoken dialogue with
editable Korean inline acting tags (e.g. `[웃으며]`, `[잔소리하듯]`, `[부드럽게]`,
`[한숨]`) while strictly guaranteeing:

  1. Bracket acting directives `[...]` are NEVER read aloud by TTS engines
     (`parse_inline_acting_tags` strips ALL `[...]` directives cleanly).
  2. Inline Korean acting tags drive rich, character-archetype-aware prosody
     and engine-safe voice tags:
       - `engine == "colab_s2pro"`: strictly listening-verified open-weights
         tags (`[laughing]`, `[sigh]`, `[soft tone]`) + dynamic expressive
         sampling parameters safely below the cracked-shriek threshold.
       - `engine == "fish"`: rich Fish 2.1 acting tags (`[happy]`, `[laughs]`,
         `[sigh]`, `[whisper]`, `[excited]`, or character `allowed_s2_tags`) +
         dynamic prosody respecting `forbidden_s2_tags`.
       - `engine == "colab_drama3"`: preserves rich Korean/natural-language
         `[...]` stage directions (all 16 Korean tags + free-form brackets +
         `[laughs]`/`[sighs]`/`[breath]`/`[pause]`), paired word-level tags
         (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`, `<soft>`,
         `<fast>`, `<slow>`, `<stress>`, `<forceful>`), and `<|speaker:N|>`
         multi-speaker dialogue markers.
  3. Multi-character dialogue parsing, character auto-mapping, Drama 3
     `<|speaker:N|>` scene chunking, and 2–4 character Gemini dialogue
     adaptation.
  4. Long documents (e.g. 8,000+ chars) are split into paragraph-preserving
     sections (~1,400-1,800 chars) with concise rolling context from the
     previous section's ending so tone flows seamlessly with ZERO factual
     omission in `preserve_info` mode.
  5. Supports BOTH Gemini Browser (`BrowserGeminiBackend` hidden helper tab)
     and Official Gemini API (`OfficialGeminiApiBackend` / direct `httpx`
     with `build_api_thinking_config(model_code, thinking_level)`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import inspect
import math
import re
import threading
import time
from typing import Any, Callable, Sequence
import unicodedata

import httpx

from src.controller.gemini_connector import (
    GEMINI_API_MODELS,
    GEMINI_BROWSER_MODELS,
    GEMINI_THINKING_LEVELS,
    build_api_thinking_config,
    split_legacy_browser_model,
)
from src.controller.ko_speech_profiles import (
    _sanitize_ko_guide_text,
    build_korean_voice_acting_guide,
    extract_ko_speech_profile,
)
from src.utils.app_paths import redact_secrets


# ---------------------------------------------------------------------------
# Public UI Constants
# ---------------------------------------------------------------------------

PERSONA_VARIANT_CHOICES: tuple[tuple[str, str], ...] = (
    ("official", "공식 인게임"),
    ("fanon_optimal_blend", "2차창작 최적배합"),
    ("fanon_pure_love", "순애·다정 모드"),
    ("fanon_spicy_meme", "개그·밈 강조"),
)

ADAPTATION_INTENSITY_CHOICES: tuple[tuple[str, str], ...] = (
    ("preserve_info", "정보 100% 보존 (강의·공부형)"),
    ("conversational", "자연스러운 대화형"),
    ("immersive", "캐릭터 과몰입형"),
)

INFO_RETENTION_CHOICES: tuple[tuple[str, str], ...] = (
    ("preserve_all", "정보 100% 보존 (누락 금지)"),
    ("keep_core", "핵심 유지 (유연한 대화)"),
)

DIALOGUE_STYLE_CHOICES: tuple[tuple[str, str], ...] = (
    ("tutor_1on1", "1:1 과외 (캐릭터 맞춤)"),
    ("lecture", "강의·낭독형"),
    ("conversational", "자연스러운 대화형"),
    ("immersive", "과몰입 드라마형"),
)

EXPLANATION_DEPTH_CHOICES: tuple[tuple[str, str], ...] = (
    ("active", "적극적 (비유·부가 풀이)"),
    ("moderate", "보통 (핵심 용어 풀이)"),
    ("minimal", "최소 (원문 위주 간결)"),
)

VALID_PERSONA_VARIANTS: frozenset[str] = frozenset(code for code, _ in PERSONA_VARIANT_CHOICES)
VALID_ADAPTATION_INTENSITIES: frozenset[str] = frozenset(code for code, _ in ADAPTATION_INTENSITY_CHOICES)
VALID_INFO_RETENTIONS: frozenset[str] = frozenset(code for code, _ in INFO_RETENTION_CHOICES)
VALID_DIALOGUE_STYLES: frozenset[str] = frozenset(code for code, _ in DIALOGUE_STYLE_CHOICES)
VALID_EXPLANATION_DEPTHS: frozenset[str] = frozenset(code for code, _ in EXPLANATION_DEPTH_CHOICES)
DEFAULT_INFO_RETENTION: str = "keep_core"
DEFAULT_DIALOGUE_STYLE: str = "tutor_1on1"
DEFAULT_EXPLANATION_DEPTH: str = "active"
MAX_CUSTOM_INSTRUCTION_CHARS: int = 300
VALID_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")

TONE_RETURN_TAG: str = "[평소 톤으로]"
TRANSIENT_STRONG_CUES: frozenset[str] = frozenset({
    "strict",
    "surprised",
    "flustered",
    "nag",
    "excited",
    "whisper",
})

KOREAN_ACTING_TAGS: tuple[str, ...] = (
    "[웃으며]",
    "[잔소리하듯]",
    "[엄격하게]",
    "[부드럽게]",
    "[다정하게]",
    "[당황하며]",
    "[한숨]",
    "[자신만만하게]",
    "[속삭이며]",
    "[장난스럽게]",
    "[차분하게]",
    "[신나게]",
    "[놀라며]",
    "[진지하게]",
    "[수줍게]",
    "[피곤하게]",
)


class ScriptAdaptationCancelledError(RuntimeError):
    """Raised when Gemini script adaptation is cancelled via `cancel_event`."""


# ---------------------------------------------------------------------------
# Korean Inline Acting Tag System
# ---------------------------------------------------------------------------

# Maps canonical cue -> display Korean tag
CANONICAL_CUE_TO_KO_TAG: dict[str, str] = {
    "laugh": "[웃으며]",
    "nag": "[잔소리하듯]",
    "strict": "[엄격하게]",
    "soft": "[부드럽게]",
    "affectionate": "[다정하게]",
    "flustered": "[당황하며]",
    "sigh": "[한숨]",
    "confident": "[자신만만하게]",
    "whisper": "[속삭이며]",
    "playful": "[장난스럽게]",
    "calm": "[차분하게]",
    "excited": "[신나게]",
    "surprised": "[놀라며]",
    "serious": "[진지하게]",
    "shy": "[수줍게]",
    "tired": "[피곤하게]",
}

# Exact normalized inner-text aliases -> canonical cue (Korean inline tags + safe open-weights tags)
_EXACT_TAG_TO_CUE: dict[str, str] = {
    # Laugh
    "웃으며": "laugh",
    "웃으면서": "laugh",
    "미소지으며": "laugh",
    "미소 지으며": "laugh",
    "살짝 웃으며": "laugh",
    "가볍게 웃으며": "laugh",
    "밝게 웃으며": "laugh",
    "피식 웃으며": "laugh",
    "호탕하게 웃으며": "laugh",
    "키득거리며": "laugh",
    "웃음": "laugh",
    "laughing": "laugh",
    "laughs": "laugh",
    "chuckle": "laugh",
    "giggle": "laugh",
    # Nag
    "잔소리하듯": "nag",
    "잔소리하며": "nag",
    "잔소리": "nag",
    "투덜거리며": "nag",
    "꾸짖듯": "nag",
    "혼내듯": "nag",
    "타박하듯": "nag",
    "핀잔주듯": "nag",
    "어이없다는 듯": "nag",
    # Strict
    "엄격하게": "strict",
    "단호하게": "strict",
    "단호히": "strict",
    "단정하듯": "strict",
    "강하게": "strict",
    "힘주어": "strict",
    "엄하게": "strict",
    "날카롭게": "strict",
    "칼같이": "strict",
    "엄숙하게": "strict",
    "딱 부러지게": "strict",
    # Soft
    "부드럽게": "soft",
    "온화하게": "soft",
    "포근하게": "soft",
    "부드러운 목소리로": "soft",
    "살며시": "soft",
    "soft tone": "soft",
    # Affectionate
    "다정하게": "affectionate",
    "따뜻하게": "affectionate",
    "상냥하게": "affectionate",
    "애정어리게": "affectionate",
    "다정스레": "affectionate",
    "달콤하게": "affectionate",
    # Flustered
    "당황하며": "flustered",
    "당황해서": "flustered",
    "당황": "flustered",
    "허둥대며": "flustered",
    "허둥지둥": "flustered",
    "황급히": "flustered",
    "쩔쩔매며": "flustered",
    "안절부절": "flustered",
    "급하게": "flustered",
    # Sigh
    "한숨": "sigh",
    "한숨 쉬며": "sigh",
    "한숨쉬며": "sigh",
    "깊은 한숨": "sigh",
    "작게 한숨": "sigh",
    "한숨을 쉬며": "sigh",
    "sigh": "sigh",
    "sighs": "sigh",
    # Confident
    "자신만만하게": "confident",
    "당당하게": "confident",
    "도도하게": "confident",
    "으쓱하며": "confident",
    "허세부리며": "confident",
    "득의양양하게": "confident",
    "자신있게": "confident",
    "자신 있게": "confident",
    "의기양양하게": "confident",
    "뿌듯하게": "confident",
    # Whisper
    "속삭이며": "whisper",
    "속삭이듯": "whisper",
    "작은 목소리로": "whisper",
    "소곤거리며": "whisper",
    "귓속말하듯": "whisper",
    "나직이 속삭이며": "whisper",
    "조용히 속삭이며": "whisper",
    "속삭임": "whisper",
    "whisper": "whisper",
    "whispering": "whisper",
    # Playful
    "장난스럽게": "playful",
    "장난치듯": "playful",
    "놀리듯": "playful",
    "능청스럽게": "playful",
    "짓궂게": "playful",
    "익살스럽게": "playful",
    "개구지게": "playful",
    "장난기있게": "playful",
    "장난기 있게": "playful",
    # Calm / Tone-return neutral reset
    "차분하게": "calm",
    "담담하게": "calm",
    "조용하게": "calm",
    "평온하게": "calm",
    "나직하게": "calm",
    "침착하게": "calm",
    "차분히": "calm",
    "평소 톤으로": "calm",
    "평소처럼": "calm",
    "평소 어조로": "calm",
    "원래 톤으로": "calm",
    "보통 톤으로": "calm",
    "자연스럽게": "calm",
    "편안하게": "calm",
    "다시 차분하게": "calm",
    "톤을 풀어": "calm",
    "힘을 빼고": "calm",
    # Excited
    "신나게": "excited",
    "활기차게": "excited",
    "들뜬 목소리로": "excited",
    "기쁘게": "excited",
    "밝게": "excited",
    "힘차게": "excited",
    "생기있게": "excited",
    "생기 있게": "excited",
    "반갑게": "excited",
    "흥분하며": "excited",
    # Surprised
    "놀라며": "surprised",
    "깜짝 놀라며": "surprised",
    "놀라서": "surprised",
    "경악하며": "surprised",
    "의아하게": "surprised",
    "의아해하며": "surprised",
    # Serious
    "진지하게": "serious",
    "진중하게": "serious",
    "무겁게": "serious",
    "진심을 담아": "serious",
    "진지한 어조로": "serious",
    "진심으로": "serious",
    "비장하게": "serious",
    # Shy
    "수줍게": "shy",
    "부끄러워하며": "shy",
    "쑥스럽게": "shy",
    "얼굴을 붉히며": "shy",
    "수줍어하며": "shy",
    "부끄럽게": "shy",
    "머뭇거리며": "shy",
    "수줍은 듯": "shy",
    # Tired
    "피곤하게": "tired",
    "나른하게": "tired",
    "졸린 듯": "tired",
    "졸린 목소리로": "tired",
    "지친 듯": "tired",
    "귀찮다는 듯": "tired",
    "힘없이": "tired",
    "맥없이": "tired",
    "하품하며": "tired",
    "피곤한 듯": "tired",
}

# Ordered keyword stems for compound hand-edited Korean acting directives
# e.g. "[조금 당황하며]", "[살짝 잔소리하듯]", "[아주 조용히 속삭이며]"
_KO_STEM_TO_CUE: tuple[tuple[str, str], ...] = (
    ("속삭", "whisper"),
    ("소곤", "whisper"),
    ("귓속말", "whisper"),
    ("작은 목소리", "whisper"),
    ("한숨", "sigh"),
    ("웃", "laugh"),
    ("미소", "laugh"),
    ("키득", "laugh"),
    ("피식", "laugh"),
    ("당황", "flustered"),
    ("허둥", "flustered"),
    ("쩔쩔", "flustered"),
    ("안절부절", "flustered"),
    ("잔소리", "nag"),
    ("투덜", "nag"),
    ("꾸짖", "nag"),
    ("혼내", "nag"),
    ("타박", "nag"),
    ("핀잔", "nag"),
    ("엄격", "strict"),
    ("단호", "strict"),
    ("단정", "strict"),
    ("강하게", "strict"),
    ("힘주어", "strict"),
    ("엄하", "strict"),
    ("날카롭", "strict"),
    ("다정", "affectionate"),
    ("따뜻", "affectionate"),
    ("상냥", "affectionate"),
    ("달콤", "affectionate"),
    ("애정", "affectionate"),
    ("부드럽", "soft"),
    ("온화", "soft"),
    ("포근", "soft"),
    ("수줍", "shy"),
    ("부끄", "shy"),
    ("쑥스", "shy"),
    ("머뭇", "shy"),
    ("피곤", "tired"),
    ("나른", "tired"),
    ("졸린", "tired"),
    ("지친", "tired"),
    ("귀찮", "tired"),
    ("하품", "tired"),
    ("장난", "playful"),
    ("놀리", "playful"),
    ("능청", "playful"),
    ("짓궂", "playful"),
    ("자신만만", "confident"),
    ("당당", "confident"),
    ("도도", "confident"),
    ("허세", "confident"),
    ("으쓱", "confident"),
    ("자신있", "confident"),
    ("뿌듯", "confident"),
    ("신나", "excited"),
    ("활기", "excited"),
    ("들뜬", "excited"),
    ("기쁘", "excited"),
    ("밝게", "excited"),
    ("힘차", "excited"),
    ("생기", "excited"),
    ("놀라", "surprised"),
    ("경악", "surprised"),
    ("깜짝", "surprised"),
    ("진지", "serious"),
    ("진중", "serious"),
    ("진심", "serious"),
    ("차분", "calm"),
    ("담담", "calm"),
    ("조용", "calm"),
    ("침착", "calm"),
    ("나직", "calm"),
    ("평소", "calm"),
    ("원래 톤", "calm"),
    ("보통 톤", "calm"),
    ("자연스럽", "calm"),
    ("편안하", "calm"),
    ("톤을 풀", "calm"),
    ("힘을 빼", "calm"),
)

# Matches any single-line bracket directive `[...]` (never spans newlines to avoid eating paragraphs)
_ANY_BRACKET_DIRECTIVE_RE = re.compile(r"\[[^\[\]\r\n]{1,256}\]")
_HANGUL_PRESENT_RE = re.compile(r"[\uac00-\ud7a3]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?。！？、])")
_MULTI_HORIZ_SPACE_RE = re.compile(r"[ \t]{2,}")

# Written laugh/sigh opening patterns (avoid doubling `[laughing]` / `[sigh]` when text already starts with one)
_WRITTEN_SIGH_OPEN_RE = re.compile(r"^(?:[…・\s])*(?:はあ|はぁ|ふぅ|ふわ|하아|후우|휴우|에휴)")
_WRITTEN_LAUGH_OPEN_RE = re.compile(
    r"^(?:[…・\s])*(?:ふふ|フフ|あは|アハ|うは|ウハ|くす|うふふ|えへ|にひ|きひ|후훗|후후|아하|우하|하하|히히|헤헤|크크|키키)"
)

# Listening-verified safe open-weights S2-Pro tags ONLY
SAFE_COLAB_S2PRO_TAGS: frozenset[str] = frozenset({"[laughing]", "[sigh]", "[soft tone]"})

# Canonical Fish Audio Drama 3 word-tag & citation-bracket definitions (single source of truth)
from src.controller.acting_tags import (
    AUTO_SAFE_ANGLE_CUES as _AUTO_SAFE_ANGLE_CUES,
    CITATION_LIKE_BRACKET_RE as _CITATION_LIKE_BRACKET_RE,
    DRAMA3_ANGLE_TOKEN_RE as _DRAMA3_ANGLE_TOKEN_RE,
    DRAMA3_NONVERBAL_TAGS,
    DRAMA3_NONVERBAL_TAG_SET,
    DRAMA3_SPEAKER_MARKER_RE as _DRAMA3_SPEAKER_MARKER_RE,
    DRAMA3_WORD_TAGS,
    DRAMA3_WORD_TAG_SET,
    DRAMA3_WORD_TAG_TOKEN_RE as _DRAMA3_WORD_TAG_TOKEN_RE,
    DRAMA3_UNCLOSED_WORD_TAG_RE as _DRAMA3_UNCLOSED_WORD_TAG_RE,
    encode_drama3_word_tags_for_browser,
    is_likely_math_angle_match as _is_likely_math_angle_match,
    restore_browser_safe_drama3_word_tags,
    strip_drama3_word_tag_wrappers,
)

MIN_MULTICHAR_CAST: int = 2
MAX_MULTICHAR_CAST: int = 4

_PURE_DIGITS_RE = re.compile(r"^\d+$")

# Archetype expressiveness categories (covers all real JSON archetypes + legacy aliases)
_RESTRAINED_ARCHETYPES: frozenset[str] = frozenset({
    "cool_downer",
    "kuudere_deadpan",
    "stoic_formal",
    "sleepy_soft",
    "lazy_my_pace",
    "timid_fragile",
})
_DYNAMIC_ARCHETYPES: frozenset[str] = frozenset({
    "bluff_gap_comic",
    "sharp_tsundere",
    "genki_high_tension",
    "teasing_ojou_ara",
    "genki_bright",
    "chaotic_playful",
    "theatrical_smug",
    "mesugaki_tease",
    "hyper_cheerful",
})


def _safe_float(val: Any, default: float, *, low: float | None = None, high: float | None = None) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        num = float(default)
    if not math.isfinite(num):
        num = float(default)
    if low is not None:
        num = max(low, num)
    if high is not None:
        num = min(high, num)
    return num


def canonicalize_acting_tag(raw_tag: str, *, allow_canonical_ids: bool = False) -> str:
    """
    Map a raw bracket tag (e.g. `"[웃으며]"`, `"잔소리하듯"`, `"[살짝 웃으며]"`)
    to its canonical cue string (e.g. `"laugh"`, `"nag"`), or `""` if not recognized.
    When `allow_canonical_ids=True` (used by `resolve_acting_prosody_for_engine`),
    canonical cue IDs like `"excited"` or `"flustered"` are also accepted directly.
    """
    s = str(raw_tag or "").strip()
    if not s:
        return ""
    was_bracketed = s.startswith("[") and s.endswith("]")
    if was_bracketed:
        s = s[1:-1].strip()
    if not s:
        return ""
    norm = re.sub(r"\s+", " ", s).strip().lower()
    if allow_canonical_ids and (not was_bracketed) and norm in CANONICAL_CUE_TO_KO_TAG:
        return norm
    if norm in _EXACT_TAG_TO_CUE:
        return _EXACT_TAG_TO_CUE[norm]
    compact = norm.replace(" ", "")
    if compact in _EXACT_TAG_TO_CUE:
        return _EXACT_TAG_TO_CUE[compact]
    # Keyword stem fallback for compound Korean acting tags like "[조금 당황하며]"
    if _HANGUL_PRESENT_RE.search(norm):
        for stem, cue in _KO_STEM_TO_CUE:
            if stem in norm or stem in compact:
                return cue
    return ""


def _clean_stripped_text(text: str, *, preserve_newlines: bool = True) -> str:
    """Collapse leftover horizontal spaces after removing `[...]` without damaging newlines or punctuation."""
    if not text:
        return ""
    if preserve_newlines:
        cleaned_lines: list[str] = []
        for line in text.splitlines():
            ln = _MULTI_HORIZ_SPACE_RE.sub(" ", line)
            ln = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", ln)
            cleaned_lines.append(ln.strip())
        out = "\n".join(cleaned_lines)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()
    out = _MULTI_HORIZ_SPACE_RE.sub(" ", text)
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    return out.strip()


def _normalize_engine_name(engine: str | None) -> str:
    eng_raw = str(engine or "colab_s2pro").strip().lower()
    if eng_raw in ("colab_drama3", "drama3", "drama-3", "drama_3", "fish_drama3"):
        return "colab_drama3"
    if eng_raw in ("fish", "fish_audio", "fish_mcp", "cloud"):
        return "fish"
    return "colab_s2pro"


def _should_preserve_drama3_tags(target_engine: str | None, text: str = "") -> bool:
    """Return True when Drama 3 word tags (`<forceful>`/`<emphasis>`/etc.) should be preserved (C6 fix)."""
    raw = str(target_engine or "auto").strip().lower()
    if _normalize_engine_name(raw) == "colab_drama3":
        return True
    if raw in ("", "auto") and text and _DRAMA3_WORD_TAG_TOKEN_RE.search(text):
        return True
    return False


_DRAMA3_WORD_TAG_WITH_ATTRS_RE = re.compile(
    r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)\s+[^<>\r\n]+>",
    re.IGNORECASE,
)


def _strip_non_drama3_angle_tags_on_line(line: str, *, preserve_auto_cues: bool = False) -> str:
    """Strip Drama 3 word tags AND unknown HTML/XML tags while preserving math inequalities (`MC<MR and P>AC`)."""
    if "<" not in line:
        return line
    parts: list[str] = []
    pos = 0
    for m in _DRAMA3_ANGLE_TOKEN_RE.finditer(line):
        if m.start() > pos:
            parts.append(line[pos : m.start()])
        if m.group(1) is None:
            is_close = bool(m.group(3))
            tag_name = m.group(4).lower()
            attrs = str(m.group(5) or "")
            if _is_likely_math_angle_match(line, m, tag_name, attrs):
                parts.append(m.group(0))
            elif preserve_auto_cues and (not is_close) and (not attrs.strip()) and (tag_name in _AUTO_SAFE_ANGLE_CUES):
                parts.append(m.group(0))
        pos = m.end()
    if pos < len(line):
        parts.append(line[pos:])
    rebuilt = "".join(parts)
    if "<" in rebuilt:
        rebuilt = _DRAMA3_WORD_TAG_TOKEN_RE.sub("", rebuilt)
        rebuilt = _DRAMA3_UNCLOSED_WORD_TAG_RE.sub("", rebuilt)
    return rebuilt


def _sanitize_drama3_angle_tags_on_line(line: str) -> str:
    if "<" not in line:
        return line

    # Tokenize into ("lit", text), ("spk", marker), ("open", tag), ("close", tag)
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _DRAMA3_ANGLE_TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.append(("lit", line[pos : m.start()]))
        if m.group(1) is not None:
            spk_idx = int(m.group(2))
            if 0 <= spk_idx <= 15:
                tokens.append(("spk", f"<|speaker:{spk_idx}|>"))
        else:
            is_close = bool(m.group(3))
            tag_name = m.group(4).lower()
            attrs = str(m.group(5) or "")
            if tag_name in DRAMA3_WORD_TAG_SET:
                if (not is_close) and attrs.rstrip().endswith("/"):
                    pass  # Drop empty self-closing word tag like `<whisper/>` cleanly
                else:
                    tokens.append(("close" if is_close else "open", tag_name))
            elif _is_likely_math_angle_match(line, m, tag_name, attrs):
                tokens.append(("lit", m.group(0)))
            # Unknown HTML/XML-like tags are silently dropped while inner text stays literal.
        pos = m.end()
    if pos < len(line):
        tokens.append(("lit", line[pos:]))

    keep = [False] * len(tokens)
    stack: list[tuple[int, str]] = []
    for idx, (kind, val) in enumerate(tokens):
        if kind in ("lit", "spk"):
            keep[idx] = True
        elif kind == "open":
            # Prevent nested duplicate of the exact same word tag
            if not any(t_name == val for _, t_name in stack):
                stack.append((idx, val))
        elif kind == "close":
            match_pos = -1
            for s_idx in range(len(stack) - 1, -1, -1):
                if stack[s_idx][1] == val:
                    match_pos = s_idx
                    break
            if match_pos >= 0:
                open_idx, _ = stack[match_pos]
                # Any inner unclosed tags above match_pos remain keep=False
                del stack[match_pos:]
                has_spoken_inner = any(
                    tokens[k][0] == "lit" and bool(tokens[k][1].strip())
                    for k in range(open_idx + 1, idx)
                )
                if has_spoken_inner:
                    keep[open_idx] = True
                    keep[idx] = True

    out_parts: list[str] = []
    for idx, (kind, val) in enumerate(tokens):
        if not keep[idx]:
            continue
        if kind == "open":
            out_parts.append(f"<{val}>")
        elif kind == "close":
            out_parts.append(f"</{val}>")
        else:
            out_parts.append(val)

    rebuilt = "".join(out_parts)
    if "<" in rebuilt:
        rebuilt = _DRAMA3_WORD_TAG_WITH_ATTRS_RE.sub("", rebuilt)
        rebuilt = _DRAMA3_UNCLOSED_WORD_TAG_RE.sub("", rebuilt)
    return rebuilt


def _sanitize_drama3_brackets_on_line(line: str) -> str:
    if "[" not in line and "]" not in line:
        return line
    out: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch == "[":
            # Look for a closing ']' before any nested '['
            j = i + 1
            found_close = -1
            while j < n:
                if line[j] == "]":
                    found_close = j
                    break
                if line[j] == "[":
                    break
                j += 1
            if found_close >= 0:
                inner = re.sub(r"\s+", " ", line[i + 1 : found_close]).strip()
                if not inner or _PURE_DIGITS_RE.match(inner):
                    # Drop empty brackets or pure numeric footnote citations like [1]
                    prev_non_ws = bool(out and not out[-1].endswith((" ", "\t")))
                    next_non_ws = found_close + 1 < n and line[found_close + 1] not in " \t,.;:!?。！？、"
                    if prev_non_ws and next_non_ws:
                        out.append(" ")
                elif len(inner) <= 180:
                    out.append(f"[{inner}]")
                else:
                    out.append(inner)
                i = found_close + 1
            else:
                # Unclosed '[' — drop the stray bracket character without eating spoken words
                i += 1
        elif ch == "]":
            # Stray unmatched ']'
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def sanitize_drama3_acting_text(text: str) -> str:
    """
    Prepare text for Fish Audio Drama 3 (`engine == "colab_drama3"`):
      - PRESERVES all rich Korean/natural-language `[...]` stage directions (all 16
        `KOREAN_ACTING_TAGS`, arbitrary free-form brackets like `[살짝 당황하며, 목소리를 낮춰]`,
        and non-verbal cues `[laughs]`, `[sighs]`, `[breath]`, `[pause]`).
      - PRESERVES valid paired word-level Drama 3 tags (`<whisper>...</whisper>`,
        `<emphasis>...</emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`).
      - PRESERVES `<|speaker:0|>`..`<|speaker:15|>` multi-speaker markers.
      - SAFELY repairs/strips broken unclosed brackets, unmatched/misnested/empty XML tags,
        unknown HTML tags, and pure-numeric footnote brackets `[1]` without losing spoken words.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return ""
    cleaned_lines: list[str] = []
    for line in raw.split("\n"):
        if not line.strip():
            cleaned_lines.append("")
            continue
        ln = restore_browser_safe_drama3_word_tags(line)
        ln = _sanitize_drama3_angle_tags_on_line(ln)
        ln = _sanitize_drama3_brackets_on_line(ln)
        ln = _MULTI_HORIZ_SPACE_RE.sub(" ", ln)
        ln = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", ln)
        ln = re.sub(r"(<\|speaker:\d+\|>)[ \t]+", r"\1", ln)
        cleaned_lines.append(ln.strip())
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def extract_acting_tag_spans(text: str) -> list[tuple[int, int, str]]:
    """
    Return `[(start, end, matched_tag), ...]` for inline acting tags in `text`,
    intended for visual pill highlighting in `VoiceReaderStudioDialog`.

    Matches:
      - Recognized Korean/safe inline acting tags (`[웃으며]`, `[잔소리하듯]`, `[살짝 당황하며]`)
      - Free-form Korean natural-language stage directions (`[목소리를 낮춰]`,
        `[살짝 당황하며, 목소리를 낮춰]`) while ignoring numeric/page citations like `[1]`
      - Drama 3 non-verbal cues (`[laughs]`, `[sighs]`, `[breath]`, `[pause]`)
      - Drama 3 word-level tag tokens (`<whisper>`, `</whisper>`, `<emphasis>`, `</emphasis>`, etc.)
    """
    raw = str(text or "")
    if not raw or ("[" not in raw and "<" not in raw):
        return []
    spans: list[tuple[int, int, str]] = []
    if "[" in raw:
        for m in _ANY_BRACKET_DIRECTIVE_RE.finditer(raw):
            token = m.group(0)
            inner = token[1:-1].strip()
            if not inner or _CITATION_LIKE_BRACKET_RE.match(inner):
                continue
            cue = canonicalize_acting_tag(token)
            if cue or token.lower() in DRAMA3_NONVERBAL_TAG_SET:
                spans.append((m.start(), m.end(), token))
            elif _HANGUL_PRESENT_RE.search(inner) and len(inner) <= 80 and ":" not in inner and "：" not in inner:
                spans.append((m.start(), m.end(), token))
    if "<" in raw:
        for m in _DRAMA3_WORD_TAG_TOKEN_RE.finditer(raw):
            spans.append((m.start(), m.end(), m.group(0)))
    spans.sort(key=lambda item: item[0])
    return spans


def parse_inline_acting_tags(text: str) -> tuple[str, list[str]]:
    """
    Parse inline Korean acting tags from `text` and strip ALL `[...]` directives,
    `<|speaker:N|>` markers, and Drama 3 word-level tag wrappers (`<whisper>`/`</whisper>`,
    `<emphasis>`/`</emphasis>`, etc.) while KEEPING the spoken words inside word tags.

    Returns `(clean_spoken_text, canonical_cues)` where `canonical_cues` is an
    order-preserving deduplicated list of canonical cue keys (e.g. `["laugh", "nag"]`).
    """
    raw = str(text or "")
    if not raw:
        return "", []

    cues: list[str] = []
    seen: set[str] = set()

    def _consume(match: re.Match[str]) -> str:
        tok = match.group(0)
        cue = canonicalize_acting_tag(tok)
        if cue and cue not in seen:
            seen.add(cue)
            cues.append(cue)
        return " "

    # Strip Drama 3 word-tag wrappers & speaker markers without deleting inner spoken words
    work = strip_drama3_word_tag_wrappers(raw)
    stripped = _ANY_BRACKET_DIRECTIVE_RE.sub(_consume, work)
    # Safety pass for any unclosed or long `[...]` remnants
    if "[" in stripped and "]" in stripped:
        stripped = re.sub(r"\[[^\]]{1,512}\]", " ", stripped)
    clean_text = _clean_stripped_text(stripped, preserve_newlines=True)
    return clean_text, cues


def strip_acting_tags_for_display_stats(text: str) -> str:
    """
    Return `text` with inline `[...]` acting directives, `<|speaker:N|>` markers,
    and Drama 3 word-level tag wrappers (`<whisper>`/`</whisper>`, `<emphasis>`/`</emphasis>`, etc.)
    stripped for accurate spoken character count and reading duration estimation
    (keeping the spoken words inside `<whisper>...</whisper>` and preserving paragraph structure).
    """
    clean_text, _cues = parse_inline_acting_tags(text)
    return clean_text


def strip_inline_acting_tags(text: str) -> str:
    """Alias for `strip_acting_tags_for_display_stats`."""
    return strip_acting_tags_for_display_stats(text)


# Prosody delta table per canonical cue:
#   (colab_temp_delta, colab_top_p_delta, rep_pen_delta, speed_mult, fish_temp_delta, fish_top_p_delta)
_CUE_PROSODY_DELTAS: dict[str, tuple[float, float, float, float, float, float]] = {
    "laugh": (0.04, 0.03, -0.01, 1.02, 0.05, 0.03),
    "nag": (0.05, 0.04, 0.01, 1.06, 0.07, 0.04),
    "strict": (-0.02, -0.02, 0.02, 1.02, -0.02, -0.02),
    "soft": (-0.04, -0.03, -0.01, 0.95, -0.05, -0.03),
    "affectionate": (-0.03, -0.02, -0.01, 0.94, -0.04, -0.02),
    "flustered": (0.06, 0.04, 0.00, 1.08, 0.09, 0.05),
    "sigh": (-0.03, -0.03, 0.00, 0.94, -0.04, -0.03),
    "confident": (0.03, 0.03, 0.01, 1.03, 0.05, 0.03),
    "whisper": (-0.05, -0.05, -0.01, 0.92, -0.06, -0.05),
    "playful": (0.05, 0.04, -0.01, 1.04, 0.07, 0.04),
    "calm": (-0.04, -0.04, 0.01, 0.97, -0.05, -0.04),
    "excited": (0.06, 0.05, -0.01, 1.06, 0.09, 0.05),
    "surprised": (0.06, 0.04, 0.00, 1.06, 0.08, 0.05),
    "serious": (-0.03, -0.03, 0.02, 0.96, -0.04, -0.03),
    "shy": (-0.02, -0.02, -0.01, 0.95, -0.02, -0.02),
    "tired": (-0.04, -0.04, 0.00, 0.92, -0.05, -0.04),
}

# Colab S2-Pro open-weights safe tag candidates per cue (STRICTLY `[laughing]`, `[sigh]`, `[soft tone]` only)
_COLAB_CUE_TAG_MAP: dict[str, tuple[str, ...]] = {
    "laugh": ("[laughing]",),
    "playful": ("[laughing]",),
    "sigh": ("[sigh]",),
    "tired": ("[sigh]",),
    "soft": ("[soft tone]",),
    "affectionate": ("[soft tone]",),
    "whisper": ("[soft tone]",),
    "shy": ("[soft tone]",),
}

# Fish 2.1 / S3 rich ASCII tag candidates per cue (plus character allowed_s2_tags fallback).
# IMPORTANT: Never map gentle everyday cues (`soft`, `affectionate`, `shy`, `tired`) to `[whisper]`,
# and never map `nag` to `[angry]` — Fish S3 renders `[whisper]` as extreme ASMR whispering and
# `[angry]` as shouting, causing jarring whisper<->shouting whiplash in study/audiobook reading!
_FISH_CUE_TAG_MAP: dict[str, tuple[str, ...]] = {
    "laugh": ("[laughs]", "[happy]"),
    "playful": ("[happy]", "[laughs]"),
    "excited": ("[excited]", "[happy]"),
    "surprised": ("[happy]", "[excited]"),
    "flustered": ("[happy]",),
    "confident": ("[happy]",),
    "nag": (),
    "strict": (),
    "sigh": ("[sigh]",),
    "tired": ("[sigh]",),
    "whisper": ("[whisper]",),
    "soft": (),
    "affectionate": (),
    "shy": (),
    "calm": (),
    "serious": (),
}


def resolve_acting_prosody_for_engine(
    tags: Sequence[str] | None,
    *,
    char_data: dict[str, Any] | None,
    engine: str,
    reading_style: str = "auto",
    base_temp: float = 0.72,
    base_top_p: float = 0.78,
    base_rep_pen: float = 1.12,
    base_speed: float = 1.0,
) -> dict[str, Any]:
    """
    Resolve engine-appropriate safe voice tag + character-archetype-aware dynamic prosody
    `(temperature, top_p, repetition_penalty, speed_scale, speed)` from inline Korean acting
    tags (or canonical cue IDs) and `reading_style`.

    - `engine == "colab_s2pro"`: maps strictly to listening-verified safe open-weights tags
      (`"[laughing]"`, `"[sigh]"`, `"[soft tone]"`) and clamps sampling inside the expressive,
      distortion-free headroom (`temp` in `[0.63, 0.79]`, `top_p` in `[0.68, 0.82]`).
    - `engine == "fish"`: maps to rich Fish 2.1 acting tags (`[happy]`, `[laughs]`, `[sigh]`,
      `[whisper]`, `[excited]`, or character `allowed_s2_tags`), respecting `forbidden_s2_tags`.
    - `engine == "colab_drama3"`: PRESERVES rich Korean/natural-language `[...]` stage directions
      (all 16 Korean tags + free-form user directions + `[laughs]`/`[sighs]`/`[breath]`/`[pause]`)
      without collapsing them down to 3 S2-Pro tags, with Drama 3-tuned expressive prosody.
    """
    eff_engine = _normalize_engine_name(engine)

    style = str(reading_style or "auto").strip().lower()
    if style not in ("auto", "calm", "bright", "gentle"):
        style = "auto"

    # Extract character voice acting profile safely
    persona = char_data.get("persona") if isinstance(char_data, dict) else None
    persona_dict = persona if isinstance(persona, dict) else {}
    raw_vap = persona_dict.get("voice_acting_profile")
    if not isinstance(raw_vap, dict) and isinstance(char_data, dict):
        raw_vap = char_data.get("voice_acting_profile")
    vap = raw_vap if isinstance(raw_vap, dict) else {}

    archetype = str(vap.get("archetype") or "").strip()
    char_base_temp = _safe_float(vap.get("base_temperature"), base_temp, low=0.55, high=0.90)
    char_spike_temp = _safe_float(vap.get("spike_temperature"), max(char_base_temp + 0.08, 0.80), low=0.65, high=0.95)
    forbidden = {str(t).strip().lower() for t in (vap.get("forbidden_s2_tags") or ()) if str(t).strip()}
    allowed_s2_tags = [str(t).strip() for t in (vap.get("allowed_s2_tags") or ()) if str(t).strip()]

    # Archetype expressiveness scale
    if archetype in _RESTRAINED_ARCHETYPES:
        arch_scale = 0.72
    elif archetype in _DYNAMIC_ARCHETYPES:
        arch_scale = 1.15
    else:
        arch_scale = 1.00

    # Normalize incoming tags/cues (accepts `["[웃으며]"]`, `["웃으며"]`, `["laugh"]`, or free-form Drama 3 tags)
    cues: list[str] = []
    seen: set[str] = set()
    preserved_drama3_tags: list[str] = []
    seen_drama3: set[str] = set()
    for raw_t in tags or ():
        s_t = str(raw_t or "").strip()
        if not s_t:
            continue
        cue = canonicalize_acting_tag(s_t, allow_canonical_ids=True)
        if cue and cue not in seen:
            seen.add(cue)
            cues.append(cue)
        if eff_engine == "colab_drama3":
            if s_t.startswith("[") and s_t.endswith("]"):
                inner = re.sub(r"\s+", " ", s_t[1:-1]).strip()
                norm_tok = f"[{inner}]" if inner else ""
            elif s_t.lower() in CANONICAL_CUE_TO_KO_TAG:
                norm_tok = CANONICAL_CUE_TO_KO_TAG[s_t.lower()]
            else:
                inner = re.sub(r"\s+", " ", s_t).strip()
                norm_tok = f"[{inner}]" if inner else ""
            if norm_tok and norm_tok.lower() not in seen_drama3:
                seen_drama3.add(norm_tok.lower())
                preserved_drama3_tags.append(norm_tok)
    primary_cue = cues[0] if cues else ""

    in_temp = _safe_float(base_temp, 0.72, low=0.50, high=0.95)
    in_top_p = _safe_float(base_top_p, 0.78, low=0.50, high=0.95)
    in_rep_pen = _safe_float(base_rep_pen, 1.12, low=1.00, high=1.30)
    in_speed = _safe_float(base_speed, 1.0, low=0.80, high=1.25)

    # Compute cue deltas (blend first + secondary cue gently if multiple tags appear in one chunk)
    t_delta = 0.0
    p_delta = 0.0
    rp_delta = 0.0
    cue_speed_mult = 1.0
    if cues:
        weights = (1.0, 0.35, 0.15)
        w_sum = 0.0
        for idx, cue in enumerate(cues[:3]):
            d = _CUE_PROSODY_DELTAS.get(cue)
            if d is None:
                continue
            w = weights[idx]
            w_sum += w
            if eff_engine == "colab_s2pro":
                t_delta += w * d[0]
                p_delta += w * d[1]
            elif eff_engine == "colab_drama3":
                t_delta += w * (d[4] * 0.75)
                p_delta += w * (d[5] * 0.75)
            else:
                t_delta += w * d[4]
                p_delta += w * d[5]
            rp_delta += w * d[2]
            cue_speed_mult += w * (d[3] - 1.0)
        if w_sum > 1.0:
            t_delta /= w_sum
            p_delta /= w_sum
            rp_delta /= w_sum
            cue_speed_mult = 1.0 + (cue_speed_mult - 1.0) / w_sum
        t_delta *= arch_scale
        p_delta *= arch_scale

    # Resolve safe tag for target engine
    chosen_tag = ""
    if eff_engine == "colab_drama3":
        if preserved_drama3_tags:
            chosen_tag = preserved_drama3_tags[0]
        elif primary_cue:
            chosen_tag = CANONICAL_CUE_TO_KO_TAG.get(primary_cue, "")
        elif style == "gentle":
            chosen_tag = "[부드럽게]"
        elif style == "bright":
            chosen_tag = "[밝게]"
    elif eff_engine == "colab_s2pro":
        if primary_cue:
            for cand in _COLAB_CUE_TAG_MAP.get(primary_cue, ()):
                cand_low = cand.lower()
                if cand_low in forbidden:
                    continue
                if cand_low == "[soft tone]" and "[whisper]" in forbidden:
                    continue
                if cand_low == "[laughing]" and "[laughs]" in forbidden:
                    continue
                chosen_tag = cand
                break
        if not chosen_tag and style == "gentle":
            if "[soft tone]" not in forbidden and "[whisper]" not in forbidden:
                chosen_tag = "[soft tone]"
    else:
        # Fish 2.1 rich acting tag resolution
        def _pick_fish_tag(cands: Sequence[str]) -> str:
            for cand in cands:
                if cand and cand.lower() not in forbidden:
                    return cand
            return ""

        if primary_cue:
            if primary_cue in ("flustered", "surprised") and archetype in _RESTRAINED_ARCHETYPES:
                chosen_tag = _pick_fish_tag(["[happy]"])
            elif primary_cue == "nag" and archetype in _RESTRAINED_ARCHETYPES:
                chosen_tag = _pick_fish_tag(["[sigh]"])
            else:
                chosen_tag = _pick_fish_tag(_FISH_CUE_TAG_MAP.get(primary_cue, ()))
            # If no ASCII tag matched and character has allowed_s2_tags matching ASCII style, pick a safe one
            if not chosen_tag and primary_cue in ("confident", "excited", "playful") and allowed_s2_tags:
                ascii_allowed = [
                    t for t in allowed_s2_tags
                    if t.isascii() and t.lower() not in forbidden and t.lower() not in ("[whisper]", "[angry]")
                ]
                if ascii_allowed:
                    chosen_tag = ascii_allowed[0]
        elif style == "gentle":
            # Gentle style softens speed & temperature cleanly without forcing extreme ASMR [whisper]
            chosen_tag = ""
        elif style == "bright":
            chosen_tag = _pick_fish_tag(["[happy]"])

    # Apply reading_style tonal offset WITHOUT turning off directing
    style_speed_mult = 1.0
    if eff_engine == "colab_drama3":
        if style == "calm":
            target_t = in_temp + t_delta - 0.03
            target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta + 0.01
        elif style == "bright":
            target_t = in_temp + t_delta + 0.03
            target_p = in_top_p + p_delta + 0.02
            target_rp = in_rep_pen + rp_delta - 0.01
            if cues:
                style_speed_mult = 1.02
        elif style == "gentle":
            target_t = in_temp + t_delta - 0.03
            target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta - 0.01
            style_speed_mult = 0.96
        else:  # "auto"
            target_t = in_temp + t_delta
            target_p = in_top_p + p_delta
            target_rp = in_rep_pen + rp_delta

        max_d3_t = 0.86 if archetype not in _RESTRAINED_ARCHETYPES else 0.82
        final_temp = round(max(0.62, min(max_d3_t, target_t)), 2)
        final_top_p = round(max(0.68, min(0.88, target_p)), 2)
        final_rep_pen = round(max(1.02, min(1.18, target_rp)), 2)
    elif eff_engine == "colab_s2pro":
        if style == "calm":
            if not cues:
                # Anchor around character's calm register (Hina 0.68 -> 0.68, Yuuka 0.72 -> 0.70)
                target_t = min(in_temp - 0.02, max(0.66, char_base_temp - max(0.0, (char_base_temp - 0.68) * 0.5)))
                target_p = min(in_top_p - 0.06, 0.72)
            else:
                target_t = in_temp + t_delta - 0.02
                target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta + 0.01
        elif style == "bright":
            if not cues:
                target_t = max(in_temp + 0.02, 0.74)
                target_p = max(in_top_p, 0.78)
                target_t = min(target_t, 0.76 if archetype not in _RESTRAINED_ARCHETYPES else 0.74)
                target_p = min(target_p, 0.78)
            else:
                target_t = in_temp + t_delta + 0.02
                target_p = in_top_p + p_delta + 0.02
                style_speed_mult = 1.02
            target_rp = in_rep_pen + rp_delta - 0.01
        elif style == "gentle":
            if not cues:
                target_t = min(in_temp - 0.04, max(0.64, char_base_temp - 0.02))
                target_p = min(in_top_p - 0.06, 0.72)
            else:
                target_t = in_temp + t_delta - 0.03
                target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta - 0.01
            style_speed_mult = 0.96
        else:  # "auto"
            target_t = in_temp + t_delta
            target_p = in_top_p + p_delta
            target_rp = in_rep_pen + rp_delta

        # Safe expressive clamp for open-weights Colab S2-Pro (rich headroom, zero cracked shrieks)
        max_colab_t = 0.79 if cues else 0.76
        if archetype in _RESTRAINED_ARCHETYPES and not cues:
            max_colab_t = 0.74
        final_temp = round(max(0.63, min(max_colab_t, target_t)), 2)
        max_colab_p = 0.82 if cues else 0.78
        final_top_p = round(max(0.68, min(max_colab_p, target_p)), 2)
        final_rep_pen = round(max(1.08, min(1.18, target_rp)), 2)
    else:
        # Fish 2.1 dynamic prosody
        if style == "calm":
            if not cues:
                target_t = min(in_temp, max(0.65, char_base_temp))
                target_p = min(in_top_p, 0.74)
            else:
                target_t = in_temp + t_delta - 0.03
                target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta + 0.01
        elif style == "bright":
            target_t = in_temp + t_delta + 0.04
            target_p = in_top_p + p_delta + 0.02
            target_rp = in_rep_pen + rp_delta - 0.01
            if cues:
                style_speed_mult = 1.02
        elif style == "gentle":
            if not cues:
                target_t = min(in_temp - 0.04, max(0.64, char_base_temp - 0.02))
                target_p = min(in_top_p - 0.04, 0.74)
            else:
                target_t = in_temp + t_delta - 0.04
                target_p = in_top_p + p_delta - 0.03
            target_rp = in_rep_pen + rp_delta - 0.01
            style_speed_mult = 0.96
        else:  # "auto"
            target_t = in_temp + t_delta
            target_p = in_top_p + p_delta
            target_rp = in_rep_pen + rp_delta

        max_fish_t = min(0.90, char_spike_temp + 0.04)
        if archetype in _RESTRAINED_ARCHETYPES:
            max_fish_t = min(max_fish_t, char_spike_temp + 0.02)
        final_temp = round(max(0.58, min(max_fish_t, target_t)), 2)
        final_top_p = round(max(0.68, min(0.88, target_p)), 2)
        final_rep_pen = round(max(1.08, min(1.18, target_rp)), 2)

    combined_speed_scale = round(max(0.85, min(1.18, cue_speed_mult * style_speed_mult)), 3)
    final_speed = round(max(0.80, min(1.25, in_speed * combined_speed_scale)), 2)

    return {
        "engine": eff_engine,
        "tag": chosen_tag,
        "cues": cues,
        "primary_cue": primary_cue,
        "preserve_inline_tags": eff_engine == "colab_drama3",
        "temperature": final_temp,
        "top_p": final_top_p,
        "repetition_penalty": final_rep_pen,
        "speed_scale": combined_speed_scale,
        "speed": final_speed,
        "archetype": archetype,
    }


def apply_safe_tag_to_spoken_text(
    spoken_text: str,
    tag: str,
    *,
    engine: str = "colab_s2pro",
) -> str:
    """
    Prepend a safe resolved tag to `spoken_text` while preventing duplicate written
    laugh/sigh openings and strictly guarding open-weights Colab S2-Pro tags.

    For `engine == "colab_drama3"`, preserves rich Korean/natural-language `[...]`
    stage directions and Drama 3 non-verbal cues without restricting them to S2-Pro's
    3-tag subset.
    """
    clean = str(spoken_text or "").strip()
    t = str(tag or "").strip()
    if not clean or not t:
        return clean
    eff_engine = _normalize_engine_name(engine)
    if eff_engine == "colab_s2pro":
        if t.lower() not in SAFE_COLAB_S2PRO_TAGS:
            return clean
    elif eff_engine == "colab_drama3":
        if not (t.startswith("[") and t.endswith("]") and len(t) > 2):
            return clean
        if clean.lower().startswith(t.lower()):
            return clean
    low_t = t.lower()
    if low_t in ("[sigh]", "[sighs]") and _WRITTEN_SIGH_OPEN_RE.search(clean):
        return clean
    if low_t in ("[laughing]", "[laughs]") and _WRITTEN_LAUGH_OPEN_RE.search(clean):
        return clean
    return f"{t} {clean}".strip()


def render_segment_for_engine(
    text: str,
    *,
    engine: str = "colab_s2pro",
    char_data: dict[str, Any] | None = None,
    reading_style: str = "auto",
    base_temp: float = 0.72,
    base_top_p: float = 0.78,
    base_rep_pen: float = 1.12,
    base_speed: float = 1.0,
) -> tuple[str, dict[str, Any]]:
    """
    Render a script segment into engine-ready TTS text plus resolved prosody parameters.

    - `engine == "colab_drama3"`: PRESERVES rich Korean/natural-language `[...]` stage
      directions, `[laughs]`/`[sighs]`/`[breath]`/`[pause]`, paired word-level tags
      (`<whisper>...</whisper>`, `<emphasis>...</emphasis>`, `<soft>`, `<fast>`, `<slow>`,
      `<stress>`, `<forceful>`), and `<|speaker:N|>` markers while repairing broken tags.
    - `engine == "colab_s2pro"`: strips inline brackets & word-tag wrappers, maps to
      listening-verified safe open-weights tags (`[laughing]`, `[sigh]`, `[soft tone]`).
    - `engine == "fish"`: strips inline brackets & word-tag wrappers, maps to Fish 2.1
      rich ASCII tags respecting `forbidden_s2_tags`.
    """
    raw = str(text or "").strip()
    eff_engine = _normalize_engine_name(engine)
    if not raw:
        prosody = resolve_acting_prosody_for_engine(
            [],
            char_data=char_data,
            engine=eff_engine,
            reading_style=reading_style,
            base_temp=base_temp,
            base_top_p=base_top_p,
            base_rep_pen=base_rep_pen,
            base_speed=base_speed,
        )
        return "", prosody

    if eff_engine == "colab_drama3":
        sanitized = sanitize_drama3_acting_text(raw)
        raw_brackets = [m.group(0) for m in _ANY_BRACKET_DIRECTIVE_RE.finditer(sanitized)]
        prosody = resolve_acting_prosody_for_engine(
            raw_brackets,
            char_data=char_data,
            engine="colab_drama3",
            reading_style=reading_style,
            base_temp=base_temp,
            base_top_p=base_top_p,
            base_rep_pen=base_rep_pen,
            base_speed=base_speed,
        )
        if sanitized and not raw_brackets and prosody.get("tag"):
            # Insert style-level tag after leading <|speaker:N|> if present
            m_spk = re.match(r"^(<\|speaker:\d+\|>)(.*)$", sanitized, re.DOTALL)
            if m_spk:
                body = apply_safe_tag_to_spoken_text(m_spk.group(2), prosody["tag"], engine="colab_drama3")
                rendered = f"{m_spk.group(1)}{body}"
            else:
                rendered = apply_safe_tag_to_spoken_text(sanitized, prosody["tag"], engine="colab_drama3")
        else:
            rendered = sanitized
        return rendered, prosody

    spoken, cues = parse_inline_acting_tags(raw)
    prosody = resolve_acting_prosody_for_engine(
        cues,
        char_data=char_data,
        engine=eff_engine,
        reading_style=reading_style,
        base_temp=base_temp,
        base_top_p=base_top_p,
        base_rep_pen=base_rep_pen,
        base_speed=base_speed,
    )
    rendered = apply_safe_tag_to_spoken_text(spoken, prosody["tag"], engine=eff_engine) or spoken
    return rendered, prosody


# ---------------------------------------------------------------------------
# Section Splitter & Rolling Context Helpers (for Long Scripts, 8,000+ chars)
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*")


def _split_oversized_paragraph(para: str, max_chars: int) -> list[str]:
    """Split a single paragraph exceeding `max_chars` cleanly along line or sentence boundaries.

    Preserves `\\n` between newline-delimited lines (C4 fix: never flattens multi-character
    speaker turns or Q&A lines into one horizontal line!) and uses `" "` (or `""` for spaceless
    CJK punctuation `。！？、`) when rejoining sentence fragments split out of the same single line.
    """
    clean = para.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []

    sub_lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    # Represent each unit as `(text, sep_from_prev)` where `sep_from_prev` is "\n" for new lines,
    # "" after CJK full-width sentence/clause punctuation, or " " for space-delimited sentences.
    units: list[tuple[str, str]] = []
    for ln_i, ln in enumerate(sub_lines):
        line_sep = "\n" if ln_i > 0 else ""
        if len(ln) <= max_chars:
            units.append((ln, line_sep))
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_BOUNDARY_RE.split(ln) if s.strip()]
            first_of_line = True
            prev_cjk_end = False
            for s in sents:
                if len(s) <= max_chars:
                    u_sep = line_sep if first_of_line else ("" if prev_cjk_end else " ")
                    units.append((s, u_sep))
                    first_of_line = False
                    prev_cjk_end = s.endswith(("。", "！", "？", "、"))
                else:
                    rem = s
                    while len(rem) > max_chars:
                        cut = rem.rfind(" ", int(max_chars * 0.6), max_chars)
                        include_delim = False
                        if cut <= 0:
                            cut = rem.rfind("、", int(max_chars * 0.6), max_chars)
                            include_delim = cut > 0
                        if cut <= 0:
                            cut = rem.rfind(",", int(max_chars * 0.6), max_chars)
                            include_delim = cut > 0
                        if cut <= 0:
                            cut = max_chars
                        slice_end = (cut + 1) if include_delim else cut
                        part = rem[:slice_end].strip()
                        if part:
                            u_sep = line_sep if first_of_line else ("" if prev_cjk_end else " ")
                            units.append((part, u_sep))
                            first_of_line = False
                            prev_cjk_end = part.endswith(("。", "！", "？", "、"))
                        rem = rem[slice_end:].strip()
                    if rem:
                        u_sep = line_sep if first_of_line else ("" if prev_cjk_end else " ")
                        units.append((rem, u_sep))
                        first_of_line = False
                        prev_cjk_end = rem.endswith(("。", "！", "？", "、"))

    chunks: list[str] = []
    cur_parts: list[str] = []
    cur_len = 0
    for u_txt, u_sep in units:
        eff_sep = u_sep if cur_parts else ""
        if cur_parts and (cur_len + len(eff_sep) + len(u_txt) > max_chars):
            chunks.append("".join(cur_parts).strip())
            cur_parts = [u_txt]
            cur_len = len(u_txt)
        else:
            if eff_sep:
                cur_parts.append(eff_sep)
                cur_len += len(eff_sep)
            cur_parts.append(u_txt)
            cur_len += len(u_txt)
    if cur_parts:
        chunks.append("".join(cur_parts).strip())
    return chunks


_RE_ANSWER_EXPLANATION_PARA = re.compile(
    r"^\s*(?:"
    r"[\[\(【]?\s*(?:정답|해설|풀이|답|해답|오답\s*해설|핵심\s*해설|참고|포인트)\s*[\]\)】]?\s*[:：\-\s]"
    r"|(?:→|⇒|▶|※)\s*(?:정답|해설|풀이)"
    r"|[①②③④⑤]"
    r"|\(\s*[OX○×]\s*\)(?:\s|$|[-–:])"
    r"|[OX○×]\s*[:：\-]\s*"
    r")",
    re.IGNORECASE,
)
_RE_ORPHAN_HEADING_OR_STEM_PARA = re.compile(
    r"^\s*(?:"
    r"#{1,6}\s+\S"
    r"|제\s*\d+\s*(?:장|절|편|부|항|과)\b"
    r"|(?:Ch\.?|Chapter|Part|Section|Unit)\s*\d+\b"
    r"|【[^】\n]{1,60}】\s*$"
    r"|(?:문제|문|Q\.?)\s*\d{1,3}\s*[.)번]?\s*"
    r"|\d{1,3}\s*[.)번]\s+\S"
    r")",
    re.IGNORECASE,
)


def _is_orphan_heading_or_question_stem(para: str) -> bool:
    """Return True if `para` is a short heading or question stem that must NOT sit stranded at the end of a section."""
    s = str(para or "").strip()
    if not s or len(s) > 130 or "\n" in s:
        return False
    if _RE_ORPHAN_HEADING_OR_STEM_PARA.match(s):
        return True
    # Short single-line title without sentence-final punctuation
    if len(s) <= 48 and not re.search(r"[.!?。！？다요죠]$", s):
        return True
    return False


def split_script_into_adaptation_sections(
    text: str,
    *,
    target_chars: int = 1400,
    max_chars: int = 1650,
    qa_overflow_cap: int = 300,
) -> list[str]:
    """
    Split a long script into paragraph-preserving sections (~1,400-1,650 chars by default)
    so Gemini adapts multi-thousand-character files into rich, easy-to-understand spoken
    dialogue with far fewer seams and zero late-section compression.
    - Preserves `\\n` inside oversized multi-char or Q&A blocks (C4).
    - Keeps `정답`/`해설`/`풀이`/`①②③④`/bare `(O)/(X)` paragraphs attached to their preceding question.
    - Never leaves a short heading (`### 주제`, `제3장 ...`) or question stem orphaned at the end of a section (H5).
    """
    norm = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        return []
    eff_max = max(400, int(max_chars))
    eff_target = max(300, min(eff_max, int(target_chars)))
    qa_overflow = min(max(160, int(qa_overflow_cap)), max(200, int(eff_max * 0.35)))

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", norm) if p.strip()]
    paras: list[str] = []
    para_seps: list[str] = []
    for rp_idx, p in enumerate(raw_paras):
        rp_sep = "" if rp_idx == 0 else "\n\n"
        if len(p) <= eff_max:
            paras.append(p)
            para_seps.append(rp_sep)
        else:
            sub_chunks = _split_oversized_paragraph(p, eff_max)
            scan_p = 0
            for sc_i, sc in enumerate(sub_chunks):
                if sc_i == 0:
                    paras.append(sc)
                    para_seps.append(rp_sep)
                    pos_sc = p.find(sc, scan_p)
                    if pos_sc >= 0:
                        scan_p = pos_sc + len(sc)
                else:
                    pos_sc = p.find(sc, scan_p)
                    if pos_sc >= 0:
                        between_sc = p[scan_p:pos_sc]
                        if "\n" in between_sc:
                            sc_sep = "\n"
                        elif between_sc == "":
                            sc_sep = ""
                        else:
                            sc_sep = " "
                        scan_p = pos_sc + len(sc)
                    else:
                        sc_sep = "" if paras[-1].endswith(("。", "！", "？", "、")) else " "
                    paras.append(sc)
                    para_seps.append(sc_sep)

    def _join_buf(items: list[tuple[str, str]]) -> str:
        return "".join((sep if i > 0 else "") + txt for i, (txt, sep) in enumerate(items))

    def _calc_buf_len(items: list[tuple[str, str]]) -> int:
        return sum((len(sep) if i > 0 else 0) + len(txt) for i, (txt, sep) in enumerate(items))

    sections: list[str] = []
    section_seps: list[str] = []
    buf: list[tuple[str, str]] = []
    buf_len = 0
    for idx_p, (p, p_sep) in enumerate(zip(paras, para_seps)):
        sep_len = len(p_sep) if buf else 0
        next_len = buf_len + sep_len + len(p)
        is_expl_followup = bool(buf and _RE_ANSWER_EXPLANATION_PARA.match(p))
        # Keep a trailing answer/explanation/choice paragraph attached to its problem when reasonably sized
        if is_expl_followup and next_len <= eff_max + qa_overflow:
            buf.append((p, p_sep))
            buf_len = next_len
            continue
        # H5 fix: If `p` is a heading or question stem and adding `p` + the next paragraph would overflow,
        # flush `buf` BEFORE `p` so the heading/question stays with its body/choices in the next section!
        has_next = (idx_p + 1) < len(paras)
        next_p_len = len(paras[idx_p + 1]) if has_next else 0
        next_p_sep_len = len(para_seps[idx_p + 1]) if has_next else 0
        if (
            buf
            and has_next
            and _is_orphan_heading_or_question_stem(p)
            and (not all(_is_orphan_heading_or_question_stem(x) for x, _ in buf))
            and (buf_len >= int(eff_target * 0.55))
            and (next_len + next_p_sep_len + next_p_len > eff_max)
        ):
            carried: list[tuple[str, str]] = []
            while len(buf) >= 2 and _is_orphan_heading_or_question_stem(buf[-1][0]):
                carried.insert(0, buf.pop())
            sections.append(_join_buf(buf))
            section_seps.append(buf[0][1])
            buf = carried + [(p, p_sep)]
            buf_len = _calc_buf_len(buf)
            continue
        # Start a new section if adding this paragraph exceeds max_chars, or if current buffer
        # already reached target_chars and adding this paragraph is substantial.
        if buf and (next_len > eff_max or (buf_len >= eff_target and len(p) >= 240)):
            # A-P1-2 fix: Never flush a standalone heading-only buffer before its body paragraph!
            if all(_is_orphan_heading_or_question_stem(x) for x, _ in buf) and buf_len < eff_max:
                buf.append((p, p_sep))
                buf_len = next_len
            else:
                # Also avoid leaving consecutive orphan headings as the trailing elements of `buf`
                carried = []
                while len(buf) >= 2 and _is_orphan_heading_or_question_stem(buf[-1][0]):
                    carried.insert(0, buf.pop())
                sections.append(_join_buf(buf))
                section_seps.append(buf[0][1])
                buf = carried + [(p, p_sep)]
                buf_len = _calc_buf_len(buf)
        else:
            buf.append((p, p_sep))
            buf_len = next_len
    if buf:
        sections.append(_join_buf(buf))
        section_seps.append(buf[0][1])

    # Avoid an awkward tiny final sliver if it fits comfortably into the previous section
    sliver_max = min(320, max(160, int(eff_target * 0.25)))
    if len(sections) >= 2:
        merge_sep = section_seps[-1]
        if (
            len(sections[-1]) < sliver_max
            and (len(sections[-2]) + len(merge_sep) + len(sections[-1]) <= eff_max + qa_overflow)
        ):
            sections[-2] = f"{sections[-2]}{merge_sep}{sections[-1]}"
            sections.pop()
            section_seps.pop()

    return sections


def _extract_rolling_tail(adapted_text: str, max_chars: int = 360) -> str:
    """Extract the last 2-4 complete sentences/turns of the previous adapted section for seamless tone continuation."""
    clean = str(adapted_text or "").strip()
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean
    tail = clean[-max_chars:]
    # Prefer snapping forward to a newline (preserves whole multi-char speaker turns!) or sentence boundary
    nl_pos = tail.find("\n")
    if 0 <= nl_pos <= int(max_chars * 0.6):
        candidate = tail[nl_pos + 1 :].strip()
        if len(candidate) >= 60:
            return candidate
    m = re.search(r"(?:[.!?]\s+|[。！？]\s*)", tail[: int(max_chars * 0.6)])
    if m:
        candidate = tail[m.end() :].strip()
        if len(candidate) >= 60:
            return candidate
    return tail.strip()


def _extract_section_topic_hint(section_text: str, max_len: int = 52) -> str:
    """Extract a brief 1-line topic/heading hint from a section for the structured continuity anchor."""
    for raw_ln in str(section_text or "").splitlines():
        ln = re.sub(r"^#{1,6}\s+", "", raw_ln.strip()).strip()
        if not ln:
            continue
        ln = re.sub(r"\s+", " ", ln)
        return (ln[: max_len - 1].rstrip() + "…") if len(ln) > max_len else ln
    return ""


def _truncate_at_word_boundary(text: str, max_len: int) -> str:
    """Truncate `text` at a clean sentence or word boundary without chopping Korean words in half (H4)."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_len:
        return s
    head = s[:max_len]
    # Prefer cutting after the last complete sentence boundary inside the latter half
    m_sent = None
    for m in re.finditer(r"[.!?。！？](?:\s|$)", head):
        if m.end() >= int(max_len * 0.55):
            m_sent = m
    if m_sent is not None:
        return head[: m_sent.end()].strip()
    cut = head.rfind(" ", int(max_len * 0.65), max_len)
    if cut > 0:
        return head[:cut].rstrip(" ,·/")
    return head.rstrip(" ,·/")


# ---------------------------------------------------------------------------
# Character Profile & Gemini Adaptation Prompt Builder
# ---------------------------------------------------------------------------

def normalize_persona_variant(persona_variant: str | None) -> str:
    code = str(persona_variant or "official").strip().lower()
    if code == "fanon_mainstream":
        return "fanon_optimal_blend"
    if code in VALID_PERSONA_VARIANTS:
        return code
    return "official"


def normalize_adaptation_intensity(intensity: str | None) -> str:
    code = str(intensity or "preserve_info").strip().lower()
    if code in VALID_ADAPTATION_INTENSITIES:
        return code
    return "preserve_info"


def normalize_info_retention(info_retention: str | None) -> str:
    code = str(info_retention or DEFAULT_INFO_RETENTION).strip().lower()
    if code in ("preserve_all", "preserve_info", "full", "all", "100"):
        return "preserve_all"
    if code in ("keep_core", "core", "flexible", "conversational", "immersive"):
        return "keep_core"
    return DEFAULT_INFO_RETENTION


def normalize_dialogue_style(dialogue_style: str | None) -> str:
    code = str(dialogue_style or DEFAULT_DIALOGUE_STYLE).strip().lower()
    if code in ("tutor_1on1", "tutor", "1on1", "one_on_one", "study"):
        return "tutor_1on1"
    if code in ("lecture", "preserve_info", "reading"):
        return "lecture"
    if code in ("conversational", "chat", "natural"):
        return "conversational"
    if code in ("immersive", "drama", "roleplay"):
        return "immersive"
    return DEFAULT_DIALOGUE_STYLE


def normalize_explanation_depth(explanation_depth: str | None) -> str:
    """Normalize an explanation-depth code or KR/EN alias into `active` / `moderate` / `minimal`."""
    raw = str(explanation_depth or DEFAULT_EXPLANATION_DEPTH).strip()
    if not raw:
        return DEFAULT_EXPLANATION_DEPTH
    code = raw.lower()
    compact = re.sub(r"\s+", "", code)
    if (
        code in ("active", "high", "detailed", "rich", "full", "deep", "elaborate")
        or compact in ("적극", "적극적", "풀이적극", "많이", "자세히", "상세")
        or compact.startswith("적극")
    ):
        return "active"
    if (
        code in ("moderate", "normal", "medium", "mid", "balanced", "standard")
        or compact in ("보통", "풀이보통", "적당", "적당히", "균형", "중간")
        or compact.startswith("보통")
    ):
        return "moderate"
    if (
        code in ("minimal", "min", "low", "concise", "brief", "none", "off", "short", "compact")
        or compact in ("최소", "최소한", "풀이최소", "간결", "없음", "원문위주")
        or compact.startswith("최소")
    ):
        return "minimal"
    return DEFAULT_EXPLANATION_DEPTH


def resolve_adaptation_axes(
    adaptation_intensity: str | None = None,
    *,
    info_retention: str | None = None,
    dialogue_style: str | None = None,
) -> tuple[str, str]:
    """
    Resolve `(info_retention, dialogue_style)` with full backward compatibility for
    legacy `adaptation_intensity` callers (`preserve_info` / `conversational` / `immersive`).
    """
    has_ret = info_retention is not None and bool(str(info_retention).strip())
    has_sty = dialogue_style is not None and bool(str(dialogue_style).strip())
    legacy = normalize_adaptation_intensity(adaptation_intensity)

    if has_ret:
        eff_ret = normalize_info_retention(info_retention)
    else:
        eff_ret = "preserve_all" if legacy == "preserve_info" else "keep_core"

    if has_sty:
        eff_sty = normalize_dialogue_style(dialogue_style)
    elif legacy == "preserve_info":
        eff_sty = "lecture"
    elif legacy == "immersive":
        eff_sty = "immersive"
    else:
        eff_sty = "conversational"

    return eff_ret, eff_sty


def derive_legacy_adaptation_intensity(info_retention: str, dialogue_style: str) -> str:
    """Map 2-axis `(info_retention, dialogue_style)` back to a legacy intensity code."""
    ret = normalize_info_retention(info_retention)
    sty = normalize_dialogue_style(dialogue_style)
    if ret == "preserve_all":
        return "preserve_info"
    if sty == "immersive":
        return "immersive"
    return "conversational"


def sanitize_custom_instruction(raw_instruction: str | None) -> str:
    """Clean and bound optional user adaptation instruction (max 300 chars, single-line safe)."""
    txt = str(raw_instruction or "").replace("\r", " ").replace("\n", " ")
    txt = re.sub(r"[\x00-\x1f\x7f]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > MAX_CUSTOM_INSTRUCTION_CHARS:
        txt = txt[:MAX_CUSTOM_INSTRUCTION_CHARS].rstrip()
    return txt


def _build_character_tutoring_guidance(
    char_data: dict[str, Any] | None,
    persona_variant: str = "official",
) -> str:
    """Derive persona-matched 1:1 tutoring coaching guidance from character archetype & variant."""
    c = char_data if isinstance(char_data, dict) else {}
    persona = c.get("persona") if isinstance(c.get("persona"), dict) else {}
    vap = persona.get("voice_acting_profile") if isinstance(persona.get("voice_acting_profile"), dict) else {}
    if not vap and isinstance(c.get("voice_acting_profile"), dict):
        vap = c["voice_acting_profile"]
    archetype = str(vap.get("archetype") or "").strip().lower()
    variant = normalize_persona_variant(persona_variant)

    if archetype in ("stoic_formal", "cool_downer", "kuudere_deadpan"):
        arch_hint = (
            "이 캐릭터는 차분하고 이성적·절제된 성향이므로, 군더더기 없이 핵심과 함정을 딱 부러지게 짚어주되 "
            "선생님을 은근히 챙기는 짧은 한마디나 담백한 호흡으로 1:1 과외를 이끌어라."
        )
    elif archetype in ("sleepy_soft", "lazy_my_pace"):
        arch_hint = (
            "이 캐릭터는 나른하고 여유로운 성향이므로, 억지로 하이텐션을 내지 말고 선생님 바로 옆에서 "
            "편안하고 느긋한 호흡으로 교재를 같이 넘기듯 부드럽게 핵심을 짚어주는 1:1 과외를 연출하라."
        )
    elif archetype in ("genki_high_tension", "genki_bright", "hyper_cheerful"):
        arch_hint = (
            "이 캐릭터는 밝고 활기찬 성향이므로, 선생님 옆에서 같이 퀴즈를 풀고 응원하며 "
            "리액션과 생동감 있는 추임새로 즐겁게 끌어주는 1:1 과외를 연출하라."
        )
    elif archetype in ("gentle_earnest_passion",):
        arch_hint = (
            "이 캐릭터는 다정하고 성실·진심이 담긴 성향이므로, 선생님이 헷갈려도 따뜻하게 다독이고 "
            "차근차근 눈높이를 맞춰 함께 이해해 나가는 포근한 1:1 과외를 연출하라."
        )
    elif archetype in ("timid_fragile",):
        arch_hint = (
            "이 캐릭터는 소심하고 수줍지만 선생님을 돕고 싶어 하는 성향이므로, 살짝 조심스럽고 부드러운 호흡으로 "
            "노트를 함께 보며 중요한 포인트를 조곤조곤 짚어주는 1:1 과외를 연출하라."
        )
    elif archetype in ("teasing_ojou_ara", "bluff_gap_comic", "mesugaki_tease", "chaotic_playful", "theatrical_smug"):
        arch_hint = (
            "이 캐릭터는 장난기·허세·도발·갭모에가 살아 있는 성향이므로, 능청스럽게 떠보거나 가벼운 장난·태클을 섞어 "
            "지루할 틈 없이 몰입시키되 정답과 핵심 해설만큼은 확실하게 짚어주는 1:1 과외를 연출하라."
        )
    elif archetype in ("sharp_tsundere",):
        arch_hint = (
            "이 캐릭터는 깐깐하지만 챙김이 깊은 츤데레 성향이므로, 헷갈리기 쉬운 함정을 콕 집어 잔소리하듯 주의를 주다가도 "
            "핵심을 차분히 짚어 주고 은근히 격려하는 1:1 과외를 연출하라."
        )
    else:
        arch_hint = (
            "위 캐릭터 프로필의 성격·텐션·고유 말투에 맞춰 과외 진행 톤과 호응 유도 방식(단호한 체크 / 다정한 격려 / "
            "능청스러운 질문 등)을 캐릭터답게 다르게 연출하라."
        )

    variant_hint = ""
    if variant == "fanon_pure_love":
        variant_hint = " (순애·다정 성향 반영: 단둘이 공부하는 따뜻한 밀착감과 다정한 응원을 자연스럽게 녹여라.)"
    elif variant == "fanon_spicy_meme":
        variant_hint = " (개그·밈 강조 반영: 해설의 정확성을 해치지 않는 선에서 캐릭터 특유의 재치 있는 태클·허당 갭을 살려라.)"

    return arch_hint + variant_hint


def _build_adaptation_policy_blocks(
    *,
    info_retention: str,
    dialogue_style: str,
    explanation_depth: str | None = DEFAULT_EXPLANATION_DEPTH,
    char_data: dict[str, Any] | None = None,
    persona_variant: str = "official",
    custom_instruction: str = "",
    is_multichar: bool = False,
) -> str:
    """Assemble orthogonal `정보 보존` + `대화 스타일` + `부가 설명·쉬운 풀이` + optional `사용자 추가 요청` prompt blocks."""
    ret = normalize_info_retention(info_retention)
    sty = normalize_dialogue_style(dialogue_style)
    depth = normalize_explanation_depth(explanation_depth)
    clean_custom = sanitize_custom_instruction(custom_instruction)

    exam_source_omission_rule = (
        "【기출 출처·장황한 문제 소개 생략 & 자연스러운 대화 전환 (필수)】\n"
        "- 원문에 붙은 기출 출처 표기(`[2023 국가직 7급]`, `(2022 회계사 기출)`, `2021년 국회 8급 변형`, `제14회`, `p.128`, 단순 문제 번호 등)와 "
        "'이 문제는 20XX년 OO시험에서 출제된 무슨 문제다' 같은 장황한 출처·도입 소개 문장은 **모두 생략**하고 바로 문제와 핵심 내용으로 들어가라.\n"
        "  (단, 문제·해설 본문 내용 자체로 등장하는 역사적 연도·경제 수치·공식·법조문은 절대 빼지 말고 정확히 유지하라.)\n"
        "- 문제나 주제가 바뀔 때 '자, 다음 문제야', '다음은 3번 문제입니다'처럼 기계적인 전환 문구를 반복하지 말고, "
        "진짜 옆에서 함께 공부하며 대화하듯 앞선 개념의 흐름이나 캐릭터 고유의 호흡·추임새를 살려 자연스럽게 화제를 넘겨라."
    )

    # Axis 1: 정보 보존 (fact/detail preservation vs flexible restructuring + accuracy lock ONLY)
    if ret == "preserve_all":
        if sty == "lecture":
            retention_block = (
                "【정보 보존: 정보 100% 보존 (절대 누락 금지)】\n"
                "1. 원문에 등장하는 **모든 개념, 용어, 정의, 해설의 근거(이유), 예시, 수치, 본문 연도, 공식, 고유명사, 보기, 정답, 함정 포인트, 핵심 논리**를 "
                "단 하나도 빠뜨리거나 왜곡하지 말고 100% 정확히 포함하라.\n"
                "2. 각 문단의 정보 순서를 그대로 유지하고, 본문 사실·수치·정답·공식·법조문은 절대 왜곡하거나 원문에 반하는 사실을 지어내지 마라."
            )
        else:
            retention_block = (
                "【정보 보존: 정보 100% 보존 (절대 누락 금지 · 자연 구어체 재구성 허용)】\n"
                "1. 원문에 등장하는 **모든 개념, 용어, 정의, 해설의 근거(이유), 예시, 수치, 본문 연도, 공식, 고유명사, 보기, 정답, 함정 포인트, 핵심 논리**를 "
                "단 하나도 빠뜨리거나 왜곡하지 말고 100% 정확히 포함하라.\n"
                "2. **정보는 100% 지키되, 원문의 딱딱한 문어체 문장 구조에 기계적으로 묶이지 마라.** "
                "긴 문장은 말하기 편한 호흡으로 자연스럽게 쪼개어 재구성하되, 본문 전문 용어·수치·정답·공식·법조문·사실관계는 절대 왜곡하거나 지어내지 마라."
            )
    else:  # "keep_core"
        retention_block = (
            "【정보 보존: 핵심 유지 (해설 무누락 · 유연한 구성)】\n"
            "1. **핵심 내용·해설·근거·예시 누락 금지**: 원문의 모든 문제·소주제·핵심 개념·**해설의 이유(근거)·핵심 예시·정답·함정 포인트**는 "
            "건너뛰거나 대충 뭉뚱그려 축약하지 말고 빠짐없이 전달하라.\n"
            "2. **유연한 문장 재구성**: 딱딱한 원문 문장 구조나 지엽적 수식에 기계적으로 얽매이지 말고, 구어체 호흡에 맞게 문장 순서와 흐름을 유연하게 재구성하라.\n"
            "3. **시험 핵심 정확성 고정**: 본문에 나오는 **시험용 전문 용어·수치·본문 연도·공식·O/X 정답·법조문**은 절대 왜곡·변형하거나 "
            "원문에 반하는 사실을 지어내지 말고 정확히 유지하라."
        )

    # Axis 2: 대화 스타일 (delivery format, persona interaction & Q->A framing ONLY — NO explanation-depth overlap)
    if sty == "tutor_1on1":
        if is_multichar:
            mc_var_hint = ""
            v_norm = normalize_persona_variant(persona_variant)
            if v_norm == "fanon_pure_love":
                mc_var_hint = " (순애·다정 기조: 각 캐릭터가 선생님을 아끼는 다정한 밀착감과 은근한 애정 경쟁을 자연스럽게 녹여라.)"
            elif v_norm == "fanon_spicy_meme":
                mc_var_hint = " (개그·밈 기조: 해설 정확성을 해치지 않는 선에서 재치 있는 태클과 허당 갭을 살려라.)"
            style_block = (
                "【대화 스타일: 1:1 밀착 과외·스터디형 (캐릭터 페르소나 맞춤)】\n"
                "1. 출연 캐릭터들이 선생님 바로 옆에서 1:1 밀착 과외·스터디를 진행하는 듯한 생동감 있는 구어체 대화로 연출하라.\n"
                "2. **튜터 역할 고정 & 자유로운 리액션**: 모든 출연 캐릭터는 선생님께 문제·개념을 제시하고 함께 짚어 주는 과외 튜터 역할을 기본으로 유지하되, "
                f"그 선 안에서 각 캐릭터의 성격·말투 대비가 자연스럽게 살아나는 자유로운 리액션·격려·호응을 주고받아라.{mc_var_hint}\n"
                "3. **OX 문제·객관식·문제+해설 원문 대응**: 원문이 문제와 해설 형식이라면 기계적으로 '1번. 정답 X. 해설: ...'이나 출처 소개를 낭독하지 말고, "
                "① 앞 흐름과 자연스럽게 이어 문제 제시 → ② 캐릭터 성격에 맞는 짧은 생각할 틈·호응 유도 → ③ 정답 공개 및 함정 포인트 짚기 → "
                "④ 원문 해설의 근거·이유·예시를 대화 호흡에 맞춰 짚어 주는 흐름으로 진행하라.\n"
                "4. 원문이 일반 정리·교과서 본문이면 억지로 퀴즈를 지어내지 말고, 교재를 함께 보며 중요한 포인트를 짚어 주는 과외 대화로 진행하라."
            )
        else:
            tutor_hint = _build_character_tutoring_guidance(char_data, persona_variant=persona_variant)
            style_block = (
                "【대화 스타일: 1:1 과외형 (캐릭터 페르소나 맞춤)】\n"
                "1. 캐릭터가 선생님 바로 옆자리에 앉아 직접 1:1 과외를 진행하는 듯한 밀착 대화체·구어체로 연출하라.\n"
                f"2. **튜터 역할 고정 & 캐릭터 성격 맞춤 스타일**: 캐릭터는 선생님께 문제·개념을 제시하고 함께 짚어 주는 과외 역할을 유지하되, {tutor_hint} "
                "(기계적 강사 톤 대신 이 캐릭터 고유의 성격·호흡·자유로운 리액션과 선생님 반응 받아치기가 자연스럽게 배어 나오게 하라.)\n"
                "3. **OX 문제·객관식·문제+해설 원문 대응**: 원문이 문제와 해설 형식이라면 기계적으로 '1번. 정답 X. 해설: ...'이나 출처 소개를 낭독하지 말고, "
                "① 앞 흐름에서 자연스럽게 이어 문제 제시 → ② 캐릭터 성격에 맞는 짧은 반응 유도·생각할 틈 → ③ 정답 공개 및 함정 포인트 짚기 → "
                "④ 원문 해설의 근거·이유·예시를 옆에서 펜으로 짚어 주듯 구어체로 이어 전달하는 흐름으로 진행하라.\n"
                "4. 원문이 일반 정리·교과서 본문이면 억지로 퀴즈를 지어내지 말고, 선생님 옆에서 노트를 함께 보며 핵심을 짚어 주는 1:1 과외 톤으로 진행하라."
            )
    elif sty == "lecture":
        if is_multichar:
            style_block = (
                "【대화 스타일: 다중 캐릭터 강의·해설형】\n"
                "1. 한 캐릭터가 강의를 차분하고 명료하게 이끌고 다른 캐릭터가 질문·호응·핵심 정리를 주고받으며, "
                "선생님이 듣기만 해도 흐름이 또렷하게 잡히는 강의·해설 구도로 구성하라."
            )
        else:
            style_block = (
                "【대화 스타일: 강의·낭독형】\n"
                "1. 딱딱한 교과서·문서·문제 해설 문어체를 캐릭터가 선생님께 차분하고 명료하게 전달하는 듣기 편한 구어체 강의·낭독 대사로 바꿔라."
            )
    elif sty == "conversational":
        if is_multichar:
            style_block = (
                "【대화 스타일: 자연스러운 다중 캐릭터 대화형】\n"
                "1. 캐릭터들이 서로 자연스럽게 호흡을 주고받으며 선생님께 편안하게 들려주는 생동감 있는 일상 구어체 대화 대본으로 각색하라.\n"
                "2. 문장이 지나치게 길거나 건조하면 자연스럽게 호흡을 나누고 캐릭터다운 짧은 리액션이나 연결어를 보태라."
            )
        else:
            style_block = (
                "【대화 스타일: 자연스러운 대화형】\n"
                "1. 딱딱한 문어체를 캐릭터가 선생님께 바로 옆에서 편안하게 들려주는 자연스러운 구어체·대화체로 각색하라.\n"
                "2. 문장이 지나치게 길거나 건조하면 자연스럽게 호흡을 나누고 캐릭터다운 짧은 리액션·추임새·연결어를 자연스럽게 보태라."
            )
    else:  # "immersive"
        if is_multichar:
            style_block = (
                "【대화 스타일: 캐릭터 과몰입 오디오 드라마형】\n"
                "1. 출연 캐릭터들 사이의 케미·성격 대비·감정 기복·갭모에·티키타카가 극대화된 몰입형 오디오 드라마 대본으로 연출하라."
            )
        else:
            style_block = (
                "【대화 스타일: 캐릭터 과몰입 드라마형】\n"
                "1. 캐릭터의 성격·고유 습관·감정 기복·갭모에·선생님과의 관계성이 생생하게 살아나는 몰입형 보이스 드라마 대본으로 연출하라.\n"
                "2. 건조한 설명 문장이라도 캐릭터 특유의 시선과 추임새, 감정 변화가 느껴지게 재구성하라."
            )

    # Axis 3: 부가 설명·쉬운 풀이 (dedicated orthogonal axis controlling extra explanation / analogies / term unpacking)
    if depth == "active":
        explanation_block = (
            "【부가 설명·쉬운 풀이: 적극적 (비유·부가 풀이 적극 추가)】\n"
            "1. 이해를 돕기 위해 **직관적 비유·단계별 인과 풀이·쉬운 부가 설명**을 적극적으로 덧붙여, 처음 듣는 내용도 귀로만 듣고 바로 이해되도록 풀어 설명하라.\n"
            "2. 어려운 전문 용어나 개념은 **원래 용어를 먼저 정확히 짚어 준 뒤 쉬운 말로 풀어 설명**하라"
            "(예: '유동성 선호, 쉽게 말해 사람들이 현금을 손에 쥐고 싶어 하는 성향이지').\n"
            "3. 충실한 이해를 위한 부가 풀이로 **대본 분량이 원문보다 1.4~1.8배 늘어나도 허용**하니 설명을 축약하지 말고 친절하게 풀어내라."
        )
    elif depth == "moderate":
        explanation_block = (
            "【부가 설명·쉬운 풀이: 보통 (핵심 용어·근거 위주 간결 보충)】\n"
            "1. 원문 흐름을 해치지 않는 선에서 **어려운 전문 용어나 이해가 막히기 쉬운 핵심 근거만 짧고 명확하게 쉬운 말로 보충 풀이**하라.\n"
            "2. 전문 용어는 원래 용어를 정확히 짚어 준 뒤 한 문장 안팎으로 간결히 풀어 주는 수준으로 절제하고, **장황한 비유나 과도한 분량 팽창은 자제**하라."
        )
    else:  # "minimal"
        explanation_block = (
            "【부가 설명·쉬운 풀이: 최소 (원문 위주 간결 전달)】\n"
            "1. **원문에 없는 부가 설명·비유·추가 예시·장황한 부연 풀이를 덧붙이지 마라.**\n"
            "2. 원문에 담긴 내용과 해설을 캐릭터 고유의 말투·호흡·추임새만 살려 간결하고 정확하게 전달하라."
        )

    parts = [retention_block, style_block, explanation_block, exam_source_omission_rule]
    if clean_custom:
        parts.append(
            "【사용자 추가 요청 (선택 — 적극 반영)】\n"
            f"- {clean_custom}\n"
            "- 위 추가 요청을 대본 흐름과 분위기에 자연스럽게 반영하되, 위의 정보 보존 규칙·연기 태그 형식·마크다운/메타 문구 금지 규칙은 반드시 지켜라."
        )
    return "\n\n".join(parts)


def build_character_adaptation_profile(
    char_data: dict[str, Any] | None,
    *,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    target_engine: str = "auto",
) -> str:
    """
    Assemble a comprehensive character persona & speech guide for script adaptation from:
      - `char_data["persona"]` (`summary`, `personality_analysis_kr`, `speech_mechanics_jp`,
        `fanon_dc_ba_gallery`, `voice_acting_profile`)
      - `ko_speech_profiles.extract_ko_speech_profile` & `build_korean_voice_acting_guide`
    """
    c = char_data if isinstance(char_data, dict) else {}
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    variant = normalize_persona_variant(persona_variant)

    cid = str(c.get("id") or "Character").strip()
    name_kr = str(c.get("name_kr") or cid).strip()
    name_jp = str(c.get("name_jp") or name_kr).strip()
    school = str(c.get("school") or "").strip()
    club = str(c.get("club") or "").strip()
    affil = " / ".join(x for x in (school, club) if x and x not in ("없음", "기타", "???"))

    persona = c.get("persona") if isinstance(c.get("persona"), dict) else {}
    summary = str(persona.get("summary") or "").strip()
    analysis_kr = str(persona.get("personality_analysis_kr") or "").strip()
    sm_jp = persona.get("speech_mechanics_jp") if isinstance(persona.get("speech_mechanics_jp"), dict) else {}
    vap = persona.get("voice_acting_profile") if isinstance(persona.get("voice_acting_profile"), dict) else {}
    fanon = persona.get("fanon_dc_ba_gallery") if isinstance(persona.get("fanon_dc_ba_gallery"), dict) else {}

    blocks: list[str] = []
    header = f"【캐릭터 프로필: {name_kr}" + (f" ({name_jp})" if name_jp and name_jp != name_kr else "")
    if affil:
        header += f" — {affil}"
    header += "】"
    blocks.append(header)

    _RE_OFFICIAL_FANON_LEAK = re.compile(
        r"(?:블아갤|픽시브|pixiv|팬덤|2차\s*창작|개념글|디시인사이드|밈|정실|고습도|쵸로인|조강지처|음해|발작|얀데레|신부력|허벅지\s*음해)",
        re.IGNORECASE,
    )
    _RE_KR_REG_PARENS = re.compile(r"\((?:[^()]{0,60}(?:반말|존댓말|하오체|해요체|합쇼체)[^()]{0,60})\)")

    def _clean_profile_text(raw_s: str, *, max_len: int) -> str:
        txt = str(raw_s or "").strip()
        if not txt:
            return ""
        if lang == "ko":
            txt = _sanitize_ko_guide_text(txt, max_len + 120)
        else:
            txt = _RE_KR_REG_PARENS.sub("", txt)
            txt = _MULTI_HORIZ_SPACE_RE.sub(" ", txt)
            txt = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", txt).strip()
        return _truncate_at_word_boundary(txt, max_len)

    if summary and lang != "ko":
        # In KO mode, `build_korean_voice_acting_guide` already includes the sanitized summary without duplication!
        clean_sum = _clean_profile_text(summary, max_len=200)
        if variant == "official" and _RE_OFFICIAL_FANON_LEAK.search(clean_sum):
            clean_sum = _RE_OFFICIAL_FANON_LEAK.sub("", clean_sum).strip(" ,·/-")
        if clean_sum:
            blocks.append(f"- 한 줄 요약: {clean_sum}")
    if analysis_kr:
        # H4 fix: Split cleanly ONLY on real sentence boundaries (never mid-word on `~마다 ` / `~려다 `!)
        if variant == "official":
            raw_sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", analysis_kr) if s.strip()]
            clean_sents = [s for s in raw_sents if not _RE_OFFICIAL_FANON_LEAK.search(s)]
            if clean_sents:
                joined_official = _clean_profile_text(" ".join(clean_sents), max_len=420)
                if joined_official:
                    blocks.append(f"- 원작 성격: {joined_official}")
        else:
            joined_ana = _clean_profile_text(analysis_kr, max_len=440)
            if joined_ana:
                blocks.append(f"- 성격·매력 분석: {joined_ana}")

    arch_kr = str(vap.get("archetype_kr") or vap.get("archetype") or "").strip()
    if variant == "official" and arch_kr and _RE_OFFICIAL_FANON_LEAK.search(arch_kr):
        # Strip fanon buzzwords from archetype display label in strict official mode
        arch_kr = re.sub(r"\s+", " ", _RE_OFFICIAL_FANON_LEAK.sub("", arch_kr)).strip(" ,·/-")
    tension = str(vap.get("baseline_tension") or "").strip()
    if arch_kr or tension:
        blocks.append(f"- 연기 아키타입: {arch_kr}" + (f" (텐션: {tension})" if tension else ""))

    if lang == "ko":
        # C3 + A-P2-5 fix: Pass `allow_acting_tags=True` and engine-gated `allow_angle_tags` so
        # S2-Pro/Fish prompts never advertise `<...>` word tags while Drama 3 prompts allow them.
        is_drama3_eng = str(target_engine or "auto").strip().lower() in (
            "colab_drama3",
            "drama3",
            "drama-3",
            "drama_3",
            "fish_drama3",
        )
        ko_guide = build_korean_voice_acting_guide(
            c,
            persona_variant=variant,
            include_samples=True,
            allow_acting_tags=True,
            allow_angle_tags=is_drama3_eng,
        )
        ko_profile = extract_ko_speech_profile(c)
        blocks.append(ko_guide)
        # Note polarity lock explicitly
        pol = str(ko_profile.get("polarity") or "mixed")
        if pol == "banmal":
            blocks.append("- [화법 잠금] 한국어 공식 기준 반말 고정 — 해요체·합쇼체로 풀리지 말 것.")
        elif pol == "jondaetmal":
            reg_s = str(ko_profile.get("register_kr") or "")
            forb_s = " ".join(str(x) for x in (ko_profile.get("forbidden_kr") or ()))
            prefers_haeyo_only = (
                ("해요체" in reg_s and "합니다체" not in reg_s and "합쇼체" not in reg_s)
                or ("합쇼체" in forb_s)
                or ("합니다체" in forb_s)
            )
            if prefers_haeyo_only:
                blocks.append(
                    "- [화법 잠금] 한국어 공식 기준 해요체 존댓말 중심 일관 유지 — 딱딱한 강사·보고서식 합쇼체(~습니다/~입니다/~하군요)로 굳지 말 것."
                )
            else:
                blocks.append("- [화법 잠금] 한국어 공식 기준 존댓말(해요체/합니다체) 일관 유지.")
        elif pol == "haoche":
            blocks.append("- [화법 잠금] 한국어 공식 기준 고풍 하오체 일관 유지.")
    else:
        jp_lines = ["[일본어 원작 화법 가이드]"]
        if sm_jp.get("first_person"):
            jp_lines.append(f"- 1인칭: {sm_jp['first_person']}")
        if sm_jp.get("sensei_address"):
            jp_lines.append(f"- 선생님 호칭: {sm_jp['sensei_address']}")
        if sm_jp.get("base_register"):
            jp_lines.append(f"- 기본 문체/말투: {sm_jp['base_register']}")
        endings = sm_jp.get("signature_endings")
        if isinstance(endings, list) and endings:
            jp_lines.append("- 대표 어미: " + " / ".join(str(x) for x in endings[:6]))
        interj = sm_jp.get("interjections_and_laughs")
        if isinstance(interj, list) and interj:
            jp_lines.append("- 감탄사·웃음: " + " / ".join(str(x) for x in interj[:6]))
        if sm_jp.get("emotional_and_gap_shifts"):
            jp_lines.append(f"- 감정 전환·갭: {sm_jp['emotional_and_gap_shifts']}")
        forb = sm_jp.get("forbidden_expressions")
        if isinstance(forb, list) and forb:
            jp_lines.append("- 금지 표현: " + " | ".join(str(x) for x in forb[:4]))
        quotes = persona.get("verbatim_reference_quotes_jp")
        if isinstance(quotes, list) and quotes:
            jp_lines.append("- 원작 대사 참고: " + " / ".join(str(q) for q in quotes[:3]))
        blocks.append("\n".join(jp_lines))

    # Add variant-specific fanon flavor ONLY for non-official variants (H4 fix: keep pure_love free of spicy memes!)
    if variant != "official" and fanon:
        fanon_lines = [f"[페르소나 성향 반영: {dict(PERSONA_VARIANT_CHOICES).get(variant, variant)}]"]
        if variant == "fanon_pure_love":
            # P1-5 fix: Read real JSON schema (`fanon_tiers["Lv.2"]["items"]`, `["Lv.3"]["triggers"/"items"]`,
            # `spontaneous_slip_rule_kr`) with pure-love filtering, falling back to filtered `summary_kr`.
            tiers = fanon.get("fanon_tiers") if isinstance(fanon.get("fanon_tiers"), dict) else {}
            _spicy_re = re.compile(
                r"(?:음해|100kg|발작|개그|고멘|도발|자폭|폭파|광기|블랙리스트|은행\s*강도|허벅지|드립|호통|반성회|추궁|약점|소악마)"
            )
            _pure_re = re.compile(
                r"(?:순애|다정|칭찬|설렘|정실|애정|졸음|기대|신뢰|위로|챙김|달달|부끄|고백|애교|단둘|손을|소매|따뜻|부드럽|좋아|마음|미소|친밀|함께|파티|곁|독점)"
            )

            def _score_pure(text_s: str) -> int:
                return len(_pure_re.findall(text_s)) * 2 - len(_spicy_re.findall(text_s)) * 3

            cand_entries: list[tuple[int, str]] = []
            for tk_k in ("lv2_sweet_gap_kr", "lv3_high_humidity_kr", "pure_love_kr", "spontaneous_slip_hint_kr"):
                tv = str(tiers.get(tk_k) or fanon.get(tk_k) or "").strip()
                if tv:
                    clean_tv = _clean_profile_text(tv, max_len=150)
                    if clean_tv and not _spicy_re.search(clean_tv):
                        cand_entries.append((5 + _score_pure(clean_tv), clean_tv))

            for lv_key in ("Lv.3", "Lv.2"):
                lv_obj = tiers.get(lv_key)
                if not isinstance(lv_obj, dict):
                    continue
                slip_rule = str(lv_obj.get("spontaneous_slip_rule_kr") or "").strip()
                if slip_rule:
                    clean_slip = _clean_profile_text(slip_rule, max_len=150)
                    if clean_slip and not _spicy_re.search(clean_slip):
                        cand_entries.append((2 + _score_pure(clean_slip), clean_slip))
                raw_entries: list[Any] = []
                for list_k in ("items", "triggers"):
                    val_l = lv_obj.get(list_k)
                    if isinstance(val_l, list):
                        raw_entries.extend(val_l)
                for entry in raw_entries:
                    if not isinstance(entry, dict):
                        continue
                    title = str(entry.get("title_kr") or entry.get("label_kr") or "").strip()
                    detail = str(entry.get("spontaneous_slip_hint_kr") or entry.get("situation_kr") or "").strip()
                    piece = f"{title}: {detail}" if (title and detail) else (title or detail)
                    clean_piece = _clean_profile_text(piece, max_len=150)
                    if not clean_piece or _spicy_re.search(clean_piece):
                        continue
                    sc = _score_pure(clean_piece)
                    if sc >= 0:
                        cand_entries.append((sc + (1 if lv_key == "Lv.3" else 0), clean_piece))

            cand_entries.sort(key=lambda item: item[0], reverse=True)
            pure_hints: list[str] = []
            seen_hints: set[str] = set()
            for _sc, h in cand_entries:
                if h and h not in seen_hints:
                    seen_hints.add(h)
                    pure_hints.append(h)
                    if len(pure_hints) >= 2:
                        break

            if pure_hints:
                fanon_lines.append("- 순애·밀착 매력 포인트: " + " / ".join(pure_hints))
            elif fanon.get("summary_kr"):
                # Filter out spicy-meme sentences if only summary_kr is available
                pl_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?。！？])\s+", str(fanon["summary_kr"]))
                    if s.strip() and not _spicy_re.search(s)
                ]
                if pl_sents:
                    fanon_lines.append(f"- 순애 핵심 매력: {_clean_profile_text(' '.join(pl_sents), max_len=220)}")
            fanon_lines.append(
                "- 순애·다정 연출: 선생님과 단둘이 있는 듯한 다정함, 따뜻한 챙김, 은근한 설렘과 신뢰를 캐릭터 고유 말투 안에서 자연스럽게 녹여라."
            )
        else:
            if fanon.get("summary_kr"):
                fanon_lines.append(f"- 2차창작 핵심 매력: {_clean_profile_text(str(fanon['summary_kr']), max_len=240)}")
            if variant == "fanon_optimal_blend" and fanon.get("optimal_blend_ratio_kr"):
                fanon_lines.append(f"- 최적 배합 비율: {_clean_profile_text(str(fanon['optimal_blend_ratio_kr']), max_len=220)}")
            elif variant == "fanon_spicy_meme":
                fanon_lines.append(
                    "- 개그·밈 강조 연출: 캐릭터 대표 밈·억울한 해명·허당 갭·재치 있는 태클을 내용의 흐름을 해치지 않는 선에서 생동감 있게 섞어라."
                )
            memes = fanon.get("representative_memes_kr")
            if isinstance(memes, list) and memes and variant in ("fanon_optimal_blend", "fanon_spicy_meme"):
                cleaned_memes = [_clean_profile_text(str(m), max_len=76) for m in memes[:3]]
                cleaned_memes = [m for m in cleaned_memes if m]
                if cleaned_memes:
                    fanon_lines.append("- 대표 밈/소재 참고(과도한 반복 금지): " + " | ".join(cleaned_memes))
        blocks.append("\n".join(fanon_lines))

    return "\n\n".join(b for b in blocks if b.strip())


def _build_acting_tag_prompt_rule(
    target_engine: str = "auto",
    *,
    browser_safe_word_tags: bool = False,
) -> str:
    """Build acting-tag prompt guidance tailored to the target synthesis engine with strict scope/reset hygiene."""
    norm_eng = str(target_engine or "auto").strip().lower()
    is_drama3 = norm_eng in ("colab_drama3", "drama3", "drama-3", "drama_3", "fish_drama3")
    tags_list_str = " ".join(KOREAN_ACTING_TAGS)
    if is_drama3:
        if browser_safe_word_tags:
            word_tag_clause = (
                "  2) 문장 안의 짧은 1~4어절 강조·정답 단언·핵심어·속삭임·부드러운 구간에는 대괄호 지문 대신 **반드시 이중 대괄호 구간 태그 쌍** "
                "`[[forceful]]...[[/forceful]]`, `[[emphasis]]...[[/emphasis]]`, `[[stress]]...[[/stress]]`, "
                "`[[whisper]]...[[/whisper]]`, `[[soft]]...[[/soft]]`, `[[slow]]...[[/slow]]`를 우선 사용하라 "
                "(웹 브라우저 출력에서 꺾쇠 `<>`가 HTML로 삭제되는 것을 막기 위한 표기이며, 저장 시 자동으로 "
                "`<forceful>`, `<emphasis>`, `<stress>`, `<whisper>`, `<soft>`, `<slow>` 구간 태그로 복원된다. "
                "직접 `<>` 꺾쇠를 쓰지 말고 반드시 `[[...]]...[[/...]]` 쌍으로 닫아라).\n"
            )
            good_ex_word = (
                "     - 좋은 예: `[[forceful]]아니에요, 이건 X예요![[/forceful]] 여기서 헷갈리기 쉬운 포인트는 [[emphasis]]예외 조항[[/emphasis]]이에요.`\n"
                "     - 좋은 예: `[[soft]]잠깐 눈 좀 감고 숨 돌려요, 선생님.[[/soft]]`\n"
            )
            whisper_warn = (
                "  4) **과도한 속삭임·톤 급변 방지 (매우 중요)**: `[[whisper]]...[[/whisper]]`(`<whisper>`)나 `[속삭이며]`는 정말 비밀을 귓속말하는 극소수 순간에만 제한적으로 사용하고, "
            )
        else:
            word_tag_clause = (
                "  2) 문장 안의 짧은 1~4어절 강조·정답 단언·핵심어·속삭임에는 대괄호 지문 대신 **닫는 태그가 있는 구간 태그** "
                "`<forceful>...</forceful>`, `<emphasis>...</emphasis>`, `<stress>...</stress>`, `<whisper>...</whisper>`, `<soft>...</soft>`, `<slow>...</slow>`를 우선 사용하라 "
                "(여는/닫는 태그 쌍을 정확히 맞추면 닫히는 즉시 자연스러운 평소 톤으로 돌아온다).\n"
            )
            good_ex_word = (
                "     - 좋은 예: `<forceful>아니에요, 이건 X예요!</forceful> 여기서 헷갈리기 쉬운 포인트는 예외 조항이에요.`\n"
            )
            whisper_warn = (
                "  4) **과도한 속삭임·톤 급변 방지 (매우 중요)**: `<whisper>...</whisper>`나 `[속삭이며]`는 정말 비밀을 귓속말하는 극소수 순간에만 제한적으로 사용하고, "
            )
        return (
            "【Drama 3 풍부한 자연어 연기 지문 & 구간 강조 태그 규칙 (필수)】\n"
            f"- 기본 한국어 연기 태그: {tags_list_str} (+ 톤 복귀 태그: {TONE_RETURN_TAG})\n"
            "- Drama 3 엔진은 풍부한 자연어 한국어 연기 지문을 직접 이해하므로, 기본 태그 외에도 "
            "`[살짝 당황하며, 목소리를 낮춰]`, `[가볍게 한숨을 내쉬며]`, `[살짝 웃으며 차분하게]`, "
            "`[진심을 담아 천천히]` 같은 구체적인 자연어 대괄호 지문과 비언어 큐(`[laughs]`, `[sighs]`, `[breath]`, `[pause]`)를 "
            "장면 감정선에 맞게 생동감 있게 활용하라.\n"
            "- **★ 강한 연기 지시 적용 범위 & 톤 복귀 원칙 (절대 준수)**:\n"
            "  1) `[단호하게]`, `[엄격하게]`, `[놀라며]`, `[당황하며]`, `[잔소리하듯]`, `[신나게]`, `[속삭이며]` 같은 **강한 순간 감정 태그를 절대 긴 설명 문장이나 복합 문장 전체에 씌우지 마라.** (한 문장 전체에 과한 톤이 이어져 대화가 어색해진다.)\n"
            f"{word_tag_clause}"
            "  3) 대괄호 `[단호하게]` 등 강한 지문을 쓸 때는 반드시 **짧은 한마디(보통 25자 이내의 감탄·정답 단언)**로 딱 끊고, "
            f"바로 뒤에 일반 설명이나 대화가 이어지면 반드시 `{TONE_RETURN_TAG}` 또는 `[차분하게]`/`[부드럽게]` 같은 **톤 복귀 지문**을 붙여 원래 어조로 돌아오게 하라.\n"
            f"{good_ex_word}"
            f"     - 좋은 예: `[단호하게] 절대 안 돼요! {TONE_RETURN_TAG} 왜냐하면 계약이 성립하려면 청약과 승낙이 합치되어야 하거든요.`\n"
            "     - 나쁜 예(금지): `[단호하게] 아니에요, 이건 X인데 왜냐하면 계약이 성립하려면 청약과 승낙이 합치되어야 하고...`\n"
            f"{whisper_warn}"
            "일반 설명·강의·과외·문제 해설 문장에는 절대 쓰지 마라. 평소 설명은 캐릭터 고유 어조의 또렷하고 자연스러운 일반 톤을 기본으로 유지하라.\n"
            "- 모든 문장마다 과하게 도배하지 말고, 흐름과 감정 전환이 살아나는 지점에 적재적소로 배치하라.\n"
            "- 연기 태그 외의 소괄호 지문 `(웃음)`이나 별표 동작 묘사 `*고개를 끄덕이며*`, 마크다운 기호(`#`, `**`, `-`, `---`, ```), "
            "AI 인사말('알겠습니다', '각색 결과입니다') 및 **대본 끝 후속 질문·요약 제안**('다음 N번째 구간도 이어서 각색/검수해 드릴까요?', "
            "'지금까지 마친 핵심을 총정리해 드릴까요?', '수정할 부분이 있으신가요?' 등)은 절대 한 글자도 출력하지 마라."
        )
    return (
        "【인라인 한국어 감정 연기 태그 규칙 (필수)】\n"
        f"- 사용 가능 태그 예시: {tags_list_str} (+ 톤 복귀 태그: {TONE_RETURN_TAG})\n"
        "- 감정이나 어조가 바뀌는 문단·문장 앞에 `[차분하게]`, `[웃으며]`, `[잔소리하듯]`, `[부드럽게]` 같은 한국어 대괄호 연기 태그를 자연스럽게 배치하라.\n"
        "- **★ 강한 연기 지시 적용 범위 & 톤 복귀 원칙 (절대 준수)**:\n"
        "  1) `[단호하게]`, `[엄격하게]`, `[놀라며]`, `[당황하며]`, `[잔소리하듯]`, `[신나게]`, `[속삭이며]` 같은 **강한 순간 감정 태그는 절대 긴 설명 문장이나 복합 문장 전체에 씌우지 마라.**\n"
        "  2) 강한 태그는 **짧은 한마디(보통 25~30자 이내의 감탄·정답 단언·짧은 강조 문장)**에만 딱 적용하고, "
        f"바로 뒤에 일반 설명이나 대화가 이어질 때는 반드시 `{TONE_RETURN_TAG}` 또는 `[차분하게]`/`[부드럽게]` 같은 **톤 복귀 태그**를 붙여 자연스럽게 원래 어조로 돌아오게 하라.\n"
        f"     - 좋은 예: `[단호하게] 아니에요, 이건 X예요! {TONE_RETURN_TAG} 왜냐하면 계약이 성립하려면 청약과 승낙이 합치되어야 하거든요.`\n"
        "     - 나쁜 예(금지): `[단호하게] 아니에요, 이건 X인데 왜냐하면 계약이 성립하려면 청약과 승낙이 합치되어야 하고...`\n"
        "  3) **과도한 속삭임·톤 급변 방지**: `[속삭이며]`는 정말 비밀을 귓속말하는 극소수 순간에만 제한적으로 사용하고, "
        "일반 설명·강의·과외·문제 해설 문장에는 절대 쓰지 마라.\n"
        "- 모든 문장마다 과하게 도배하지 말고, 흐름과 감정 전환이 살아나는 지점(대략 2~4문장마다 또는 문단 시작·강조 지점)에 적재적소로 배치하라.\n"
        "- 이 `[...]` 태그는 음성 합성 시 소리 내어 읽히지 않고 감정·억양 연출에만 반영되며 사용자가 직접 편집할 수 있다.\n"
        "- 연기 태그 외의 소괄호 지문 `(웃음)`이나 별표 동작 묘사 `*고개를 끄덕이며*`, 마크다운 기호(`#`, `**`, `-`, `---`, ```), "
        "AI 인사말('알겠습니다', '각색 결과입니다') 및 **대본 끝 후속 질문·요약 제안**('다음 N번째 구간도 이어서 각색/검수해 드릴까요?', "
        "'지금까지 마친 핵심을 총정리해 드릴까요?', '수정할 부분이 있으신가요?' 등)은 절대 한 글자도 출력하지 마라."
    )


from src.controller.persona_trait_weights import (
    apply_layer3_guard_yield,
    build_trait_weights_prompt_block,
    build_trait_weights_turn_anchor,
    is_trait_profile_active,
)


def build_script_adaptation_prompt(
    section_text: str,
    *,
    char_data: dict[str, Any] | None,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    adaptation_intensity: str = "preserve_info",
    info_retention: str | None = None,
    dialogue_style: str | None = None,
    explanation_depth: str | None = None,
    custom_instruction: str = "",
    target_engine: str = "auto",
    section_index: int = 1,
    total_sections: int = 1,
    rolling_context: str = "",
    trait_profile: dict[str, Any] | None = None,
    browser_safe_word_tags: bool = False,
) -> str:
    """Build the Gemini instruction prompt for adapting one script section into in-character dialogue."""
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    variant = normalize_persona_variant(persona_variant)
    eff_retention, eff_style = resolve_adaptation_axes(
        adaptation_intensity,
        info_retention=info_retention,
        dialogue_style=dialogue_style,
    )
    eff_depth = normalize_explanation_depth(explanation_depth)
    profile_block = build_character_adaptation_profile(
        char_data,
        reply_lang=lang,
        persona_variant=variant,
        target_engine=target_engine,
    )
    if is_trait_profile_active(trait_profile):
        profile_block = apply_layer3_guard_yield(profile_block, trait_profile, reply_lang=lang)
        l3_block = build_trait_weights_prompt_block(char_data, trait_profile, reply_lang=lang)
        if l3_block:
            profile_block = f"{profile_block}\n\n{l3_block}" if profile_block else l3_block

    policy_blocks = _build_adaptation_policy_blocks(
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
        char_data=char_data,
        persona_variant=variant,
        custom_instruction=custom_instruction,
        is_multichar=False,
    )

    lang_output_rule = (
        "출력 대사 언어: 반드시 **100% 자연스러운 일본어(히라가나·가타카나·한자) 구어체 대사**로 작성하라. "
        "단, 아래 감정 연기 태그 `[...]`만 사용자가 편집하기 쉽도록 한국어 태그(`[웃으며]`, `[부드럽게]` 등) 그대로 유지하라."
        if lang == "ja"
        else "출력 대사 언어: 반드시 **100% 자연스러운 블루 아카이브 한국어판 성우 더빙 구어체**로 작성하라(일본어·번역 병기·AI 해설 금지)."
    )

    acting_tag_rule = _build_acting_tag_prompt_rule(
        target_engine=target_engine,
        browser_safe_word_tags=browser_safe_word_tags,
    )

    continuity_lines = [f"【진행 구간: 전체 {total_sections}개 구간 중 {section_index}번째 구간】"]
    if section_index == 1:
        continuity_lines.append(
            "- 첫 구간이므로 캐릭터답게 자연스럽게 말을 열되, 길게 사족을 끌지 말고 바로 원문 첫 문단 내용으로 들어가라."
        )
    else:
        continuity_lines.append(
            "- 이어지는 구간이므로 절대 '안녕하세요/어서 와요 선생님' 같은 첫인사를 다시 반복하지 말고, 직전 대사의 호흡에서 바로 자연스럽게 이어 말하라."
        )
    if rolling_context.strip():
        rc_disp = (
            encode_drama3_word_tags_for_browser(rolling_context.strip())
            if browser_safe_word_tags
            else rolling_context.strip()
        )
        continuity_lines.append(
            "[직전 구간 마지막 대사 (톤·호흡 연결 참고용 — 이 내용을 다시 반복하지 말고 바로 다음 원문으로 이어갈 것)]\n"
            f"{rc_disp}"
        )
    continuity_block = "\n".join(continuity_lines)

    return (
        "너는 블루 아카이브 공식 더빙 대본 각색 작가다. "
        "아래 캐릭터 설정과 말투를 완벽히 체화하여, 주어진 원문 텍스트를 음성 낭독 스튜디오에서 바로 읽을 수 있는 생동감 있는 캐릭터 대본으로 각색하라.\n\n"
        f"{profile_block}\n\n"
        f"{policy_blocks}\n\n"
        f"{acting_tag_rule}\n"
        f"- {lang_output_rule}\n"
        "- 원문의 문단 구분(빈 줄)은 읽기 쉽게 유지하고, 각색된 대본 본문만 출력하라.\n\n"
        f"{continuity_block}\n\n"
        "=== 각색할 원문 시작 ===\n"
        f"{section_text.strip()}\n"
        "=== 각색할 원문 끝 ===\n\n"
        "【필수 출력 형식 (자동 파이프라인 엄수 — 후속 질문·인사말 절대 금지)】\n"
        "- 이 응답은 채팅 대화가 아니라 음성 낭독 대본으로 바로 저장되는 자동 파이프라인 출력이다.\n"
        "- 반드시 아래 시작·끝 구분선 사이에 대본 본문만 출력하고, 구분선 바깥이나 대본 끝에 "
        "인사말(`알겠습니다`), 구분선(`---`), 코드 블록(```), "
        "**후속 질문·다음 구간 진행 제안·요약/총정리 제안**('다음 N번째 구간도 이어서 각색해 드릴까요?', '지금까지 마친 핵심을 총정리해 드릴까요?' 등)을 "
        "단 한 글자도 붙이지 말고 즉시 종료하라.\n\n"
        "=== 각색 대본 시작 ===\n"
        "(여기에 각색된 대본 본문만 출력)\n"
        "=== 각색 대본 끝 ==="
    )


_RE_CODE_FENCE_WRAP = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n?\s*```\s*$")
_RE_LONE_CODE_FENCE_LINE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*$")
_RE_META_PREFIX = re.compile(
    r"^\s*(?:"
    r"Gemini의\s*응답|Gemini's\s*response|Gemini\s*の\s*回答\s*:?"
    r"|각색\s*결과\s*:?|각색된\s*대본\s*:?|대본\s*각색\s*결과\s*:?"
    r"|교정\s*결과\s*:?|검수\s*결과\s*:?|수정\s*결과\s*:?|교정된\s*대본\s*:?|최종\s*대본\s*:?"
    r"|알겠습니다[.!]?\s*(?:아래와\s*같이[^\n]*\n)?"
    r"|네[,!]?\s*알겠습니다[.!]?\s*\n"
    r")\s*",
    re.IGNORECASE,
)
_RE_MD_BOLD_ITALIC_CLEAN = re.compile(r"\*\*\*([^*\r\n]+)\*\*\*")
_RE_MD_BOLD_CLEAN = re.compile(r"\*\*([^*]+)\*\*")
_RE_MD_HEADING_CLEAN = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_RE_MD_HRULE_CLEAN = re.compile(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")

_RE_ADAPT_START_HDR = re.compile(
    r"(?m)^\s*={2,}\s*(?:각색\s*(?:완료\s*)?대본|각색\s*결과|최종\s*대본|대화\s*대본)(?:\s*시작)?\s*={2,}\s*$"
)
_RE_ADAPT_END_HDR = re.compile(
    r"(?m)^\s*={2,}\s*(?:각색\s*(?:완료\s*)?대본|각색\s*결과|최종\s*대본|대화\s*대본|대본)\s*끝\s*={2,}\s*$"
)
_RE_VERIFY_END_HDR = re.compile(
    r"(?m)^\s*={2,}\s*(?:교정\s*(?:완료\s*)?대본|수정\s*대본|최종\s*대본|검증\s*(?:완료\s*)?대본|대본)\s*끝\s*={2,}\s*$"
)
_RE_TRAILING_META_SECTION_HDR = re.compile(
    r"(?m)^\s*={2,}\s*(?:참고(?:\s*사항)?|추가\s*(?:안내|제안|설명|질문)|다음\s*(?:단계|구간)|비고|코멘트|해설)\s*={2,}\s*$"
)
_RE_ECHOED_DELIM_LINE = re.compile(
    r"^\s*={2,}\s*(?:각색|원문|대조용|검증|교정|수정|패치|최종|대본|참고|추가|다음)[^\r\n]{0,60}={2,}\s*$"
)
_RE_META_SECTION_STANDALONE = re.compile(
    r"^(?:참고\s*사항|수정\s*내역|교정\s*내역|검수\s*요약|각색\s*안내|다음\s*단계|추가\s*제안|비고)\s*[:：]?\s*$"
)
_RE_BULLET_OR_QUOTE_PREFIX = re.compile(r"^(?:[>*•·\-※▶▷▸▹📌💡👉✨✅🔹🔸]+\s*|\d+[.)]\s+)+")
_RE_HAS_INLINE_TAG = re.compile(
    r"\[[^\[\]\r\n]{1,120}\]|</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)\b",
    re.IGNORECASE,
)
_RE_SENSEI_ADDRESS = re.compile(r"(?:선생님|선생(?=[,!?.\s]|$)|그대(?=[,!?.\s]|$)|先生|sensei)", re.IGNORECASE)
_META_SPEAKER_LABELS: frozenset[str] = frozenset({
    "gemini",
    "ai",
    "assistant",
    "system",
    "시스템",
    "안내",
    "참고",
    "비고",
    "요약",
    "제안",
    "해설",
    "note",
    "tip",
})

# Strict Korean script-pipeline / AI-workflow meta terms (out-of-universe vocabulary)
_RE_KO_PIPELINE_META = re.compile(
    r"(?:"
    r"검수|교정|각색|재각색|재검수|재교정|윤문|퇴고"
    r"|(?:다음|이전|남은|나머지|해당|이번|\d+\s*번째)\s*(?:구간|파트|섹션|청크)"
    r"|(?:구간|파트|섹션)\s*(?:\d+|대본|원문|작업)"
    r"|대본(?:도|을|의|은|이|으로|에서|만|\s|$)"
    r"|(?:같은|동일한|위와\s*같은|현재)\s*(?:기준|방식|규칙|톤)으로"
    r"|(?:연기\s*태그|감정\s*태그|연기\s*지문|화자\s*표기|구간\s*태그|대괄호\s*태그|출력\s*형식|마크다운)"
    r"|(?:[가-힣A-Za-z0-9]{1,12}\s+)?(?:말투|어조|화법|톤|스타일|버전|페르소나)로"
    r"|원문(?:과|을|의|이|에서)?\s*(?:대조|비교|누락|보내|주시면|입력|확인)"
    r"|(?:검증\s*요약|수정\s*내역|교정\s*완료|검수\s*완료|각색\s*완료|수정\s*사항|보완할\s*부분)"
    r"|지금까지\s*(?:마친|진행한|작업한|완료한|검수한|교정한|각색한)"
    r")"
)
_RE_KO_ASSISTANT_OFFER_END = re.compile(
    r"(?:"
    r"(?:해\s*드릴까요|드릴까요|진행할까요|이어갈까요|계속할까요|작업할까요|"
    r"검수할까요|교정할까요|각색할까요|총정리할까요|요약할까요|도와드릴까요)"
    r"|(?:있으신가요|있으실까요|필요하신가요|원하시나요|괜찮으신가요|어떠신가요|어떠세요)"
    r"|(?:보내\s*주시겠어요|보내\s*주시겠습니까|올려\s*주시겠어요|입력해\s*주시겠어요|"
    r"입력해\s*주시겠습니까|알려\s*주시겠어요|말씀해\s*주시겠어요)"
    r")\s*[?？!！]*$"
)
_RE_KO_ASSISTANT_DIRECTIVE_END = re.compile(
    r"(?:"
    r"말씀해\s*주세요|알려\s*주세요|알려주세요|보내\s*주세요|보내주세요|"
    r"입력해\s*주세요|전달해\s*주세요|올려\s*주세요|요청해\s*주세요|선택해\s*주세요|"
    r"골라\s*주세요|지시해\s*주세요|부탁드립니다|참고해\s*주세요|참고하세요|"
    r"사용해\s*보세요|적용해\s*보세요|활용해\s*보세요|주시면\s*됩니다"
    r")[.!~]*$"
)
_RE_KO_ASSISTANT_DECLARATIVE_END = re.compile(
    r"(?:"
    r"완료(?:했|되었)습니다|마칩니다|마쳤습니다|끝났습니다|제공해\s*드렸습니다|"
    r"반영(?:했|되었)습니다|교정(?:했|되었)습니다|각색(?:했|되었)습니다|검수(?:했|되었)습니다|"
    r"수정(?:했|되었)습니다|정리(?:했|되었)습니다|작성(?:했|되었)습니다|(?:해\s*)?드리겠습니다|해\s*드릴게요|"
    r"결과입니다|본문입니다|대본입니다"
    r")[.!~]*$"
)
_RE_KO_EXPLICIT_WORKFLOW_COMPLETION = re.compile(
    r"(?:각색|검수|교정|재각색|재검수|재교정|대본)[^\r\n]{0,100}?"
    r"(?:완료(?:했|되었)?|마쳤|작성했|교정했|수정했|각색했|검수했)"
    r"(?:습니다|어요|니다)?[.!~]*$"
)
_RE_KO_PURE_AI_CHATTER = re.compile(
    r"(?:"
    r"^(?:혹시\s*)?(?:추가로|더)\s*(?:수정|보완|교정|검수|각색|변경|조정|다듬|요청|원하시|필요하시|진행하).*?"
    r"(?:있으신가요|있으실까요|있으시면|있다면|말씀해\s*주세요|알려\s*주세요|드릴까요|할까요)\s*[?？.!~]*$"
    r"|(?:수정|보완|변경|조정|다듬)(?:하?고\s*싶은|할|이\s*필요한)\s*(?:부분|곳|대사|표현|내용|사항|구간).*?"
    r"(?:있으신가요|있으실까요|있으시면|있다면|말씀해\s*주세요|알려\s*주세요|드릴까요)\s*[?？.!~]*$"
    r"|(?:마음에\s*들지\s*않는|어색한|바꾸고\s*싶은)\s*(?:부분|표현|대사|톤|말투).*?"
    r"(?:말씀해\s*주세요|알려\s*주세요|드릴까요|있으신가요)\s*[?？.!~]*$"
    r"|(?:더\s*)?(?:도와드릴|필요하신)\s*(?:부분|내용|일|것|사항|게)이?\s*"
    r"(?:있으신가요|있으실까요|있을까요|있으시면|있다면|말씀해\s*주세요)\s*[?？.!~]*$"
    r"|(?:원하시는|다른)\s*(?:요청|지시|스타일|말투|캐릭터|톤|버전|작업).*?"
    r"(?:있으신가요|있으시면|말씀해\s*주세요|알려\s*주세요|드릴까요)\s*[?？.!~]*$"
    r"|^(?:다음으로\s*)?(?:어떤|무슨)\s*(?:작업|내용|부분|구간).*?"
    r"(?:도와드릴까요|진행할까요|해\s*드릴까요|원하시나요)\s*[?？]*$"
    r"|^(?:이대로|바로)\s*(?:음성\s*낭독|녹음|TTS|스튜디오).*?(?:사용하셔도|진행하셔도|좋습니다|됩니다)[.!~]*$"
    r"|^(?:네[,!]?\s*)?(?:알겠습니다|물론입니다|물론이죠|좋습니다|확인했습니다)[.!~]?\s*"
    r"(?:요청하신|아래|바로|이어서|해당|주어진|지금|말씀하신|[^\r\n]{0,60}?(?:각색|검수|교정|대본))"
    r"|^(?:요청하신|주어진|제공해\s*주신|보내주신)\s*.*?(?:대본|구간|원문|텍스트|내용).*?"
    r"(?:각색|검수|교정|수정|결과|본문|작성|완료|정리)"
    r"|^(?:아래(?:는|에)|다음(?:은|과\s*같이))\s*.*?(?:각색|검수|교정|수정|최종)\s*(?:완료\s*)?(?:대본|결과|본문)"
    r"|^(?:원하시면|필요하시면|혹시\s*원하신다면|희망하시면)\s*.*?"
    r"(?:해\s*드릴까요|드릴까요|진행할까요|만들어\s*드릴까요|바꿔\s*드릴까요|정리해\s*드릴까요|요약해\s*드릴까요|말씀해\s*주세요)\s*[?？.!~]*$"
    r")"
)
_RE_KO_EDGE_OFFER_CUE = re.compile(
    r"(?:이어서|계속해서|다음\s*(?:구간|파트|섹션|장|챕터|내용|본문|원문)|남은\s*(?:구간|파트|내용|분량)|"
    r"지금까지\s*(?:마친|진행한|다룬|작업한|완료한)|전체\s*(?:내용|대본|핵심)|총정리|요약본|요약해|"
    r"퀴즈로|표로\s*정리|추가\s*(?:수정|보완|작업|요청)|수정해|보완해|바꿔\s*드릴|변환해|"
    r"다듬어\s*드릴|말투|어조|톤으로|버전으로|스타일로|캐릭터|검토해|점검해)"
)
_RE_KO_AFTER_HRULE_HINT = re.compile(
    r"^(?:참고|※|Note:|Tip:|혹시|추가로|원하시면|필요하시면|다음|이어서|지금까지|전체|더\s)",
    re.IGNORECASE,
)

# Japanese & English AI system/workflow chatter patterns
_RE_JP_PIPELINE_META = re.compile(
    r"(?:検収|校正|脚色|リライト|添削|演技タグ|ト書き|同じ基準で|台本|口調で|"
    r"(?:次の|残りの|第\s*\d+\s*)(?:区間|パート|セクション)|これまでに終えた)"
)
_RE_JP_ASSISTANT_CADENCE = re.compile(
    r"(?:ましょうか|いたしましょうか|差し上げましょうか|続けましょうか|まとめましょうか|"
    r"いかがですか|ありますか|でしょうか|お知らせください|お申し付けください|お送りください|"
    r"ご指示ください|完了しました|以上です|結果です|承知いたしました|かしこまりました)[。.!！?？]*$"
)
_RE_JP_PURE_AI_CHATTER = re.compile(
    r"(?:"
    r"^(?:他に|他にも|もし)(?:修正|調整|変更|追加|ご要望|ご希望).*?(?:ありますか|でしょうか|お知らせください|お申し付けください)[。.!！?？]*$"
    r"|^(?:よろしければ|ご希望でしたら|必要であれば).*?(?:ましょうか|ください)[。.!！?？]*$"
    r"|^(?:はい[、,]?\s*)?(?:承知いたしました|かしこまりました|わかりました)[。!！]?\s*(?:以下|リクエスト|ご指定|続けて)"
    r")"
)
_RE_EN_PURE_AI_CHATTER = re.compile(
    r"^(?:"
    r"would you like(?: me)? to|do you want(?: me)? to|shall i|should i|want me to"
    r"|let me know if|please let me know|feel free to (?:share|send|provide|ask)"
    r"|if you(?:'d| would) like(?: me)? to"
    r"|here(?:'s| is) the (?:adapted|corrected|proofread|revised|final|updated)"
    r"|sure[!,.]?\s+(?:here(?:'s| is)|i(?:'ve| have))"
    r"|i(?:'ve| have) (?:adapted|proofread|corrected|verified|reviewed|completed|finished)"
    r")\b",
    re.IGNORECASE,
)
_RE_MD_LIST_ITEM_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
_RE_AI_OPTION_BULLET_HINT = re.compile(
    r"(?:검수|교정|각색|구간|파트|섹션|대본|말투로|어조로|톤으로|총정리|요약|연기\s*태그|수정|보완|"
    r"検収|校正|脚色|区間|台本|口調で|next\s+section|proofread|adapt|summarize)",
    re.IGNORECASE,
)
_RE_LAST_SENTENCE_SPLIT = re.compile(r"^(.*[.!?。！？…\"'”’」』)])\s+([^\r\n]{8,260})$")

_TRANSIENT_STRONG_FREEFORM_STEMS: tuple[str, ...] = (
    "단호",
    "엄격",
    "엄하",
    "날카롭",
    "단정",
    "강하게",
    "힘주어",
    "놀라",
    "경악",
    "당황",
    "허둥",
    "잔소리",
    "혼내",
    "꾸짖",
    "버럭",
    "화내",
    "소리치",
    "외치",
    "속삭",
    "귓속말",
    "흥분",
    "신나",
)
_RE_SPEAKER_LINE_PREFIX = re.compile(r"^([^\[\]<>\r\n:：]{1,28}[:：][ \t]*)(.*)$")
_RE_EXPLANATION_PIVOT = re.compile(
    r"(?<=\s)(?:왜냐하면|그\s*이유는|이유는|사실은|다만|하지만|그런데|참고로|여기서는|여기서|구체적으로|예를\s*들어|쉽게\s*말해|실제로는|원래는|결국)\b"
)
_RE_KO_CONJUNCTIVE_END = re.compile(
    r"(?:는데도|는데|인데요|인데|이지만요|이지만|지만요|지만|거든요|거든|니까요|니까|면서도|면서|이라서요|이라서|라서요|라서|때문에|므로요|므로|이고|이며|하며|하고)(?=\s)"
)
_RE_SCOPE_CLOSERS = frozenset('"\'”’」』)]')


def is_transient_strong_acting_tag(raw_tag: str) -> bool:
    """Return True if a `[...]` acting directive is a transient/high-intensity cue that should not bleed over long prose."""
    tok = str(raw_tag or "").strip()
    if not (tok.startswith("[") and tok.endswith("]")):
        return False
    inner = re.sub(r"\s+", " ", tok[1:-1]).strip()
    if not inner or _CITATION_LIKE_BRACKET_RE.match(inner):
        return False
    if tok.lower() in DRAMA3_NONVERBAL_TAG_SET:
        return False
    cue = canonicalize_acting_tag(tok)
    if cue in TRANSIENT_STRONG_CUES:
        return True
    if cue:
        return False
    compact = inner.replace(" ", "")
    return any(stem in inner or stem in compact for stem in _TRANSIENT_STRONG_FREEFORM_STEMS)


def _drama3_word_tag_for_short_bracket(raw_tag: str) -> str:
    """Return Drama 3 paired word-tag name (`forceful`/`whisper`) ONLY for exact forceful/whisper cues (H6 fix)."""
    tok = str(raw_tag or "").strip()
    if not (tok.startswith("[") and tok.endswith("]")):
        return ""
    inner = re.sub(r"\s+", " ", tok[1:-1]).strip()
    if not inner or len(inner) > 9 or "," in inner:
        return ""
    compact = inner.replace(" ", "")
    # Never map solemn `[엄숙하게]` to `<forceful>` or soft `[작은 목소리로]` to ASMR `<whisper>`!
    if any(k in compact for k in ("엄숙", "작은목소리", "조용히", "나직")):
        return ""
    cue = canonicalize_acting_tag(tok)
    if cue == "strict":
        return "forceful"
    if cue == "whisper" and any(k in compact for k in ("속삭", "귓속말", "소곤", "whisper")):
        return "whisper"
    return ""


def _angle_tag_spans_in_text(text: str) -> list[tuple[int, int]]:
    if "<" not in text:
        return []
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"<(whisper|emphasis|soft|fast|slow|stress|forceful)>.*?</\1>", text, re.IGNORECASE | re.DOTALL):
        spans.append((m.start(), m.end()))
    for m in _DRAMA3_WORD_TAG_TOKEN_RE.finditer(text):
        spans.append((m.start(), m.end()))
    spans.sort()
    return spans


def _pos_inside_spans(pos: int, spans: Sequence[tuple[int, int]]) -> bool:
    for s, e in spans:
        if s < pos < e:
            return True
        if s >= pos:
            break
    return False


def _find_first_sentence_boundary(body: str) -> int:
    """Find index right after the first sentence end inside `body`, or -1 if none before the end."""
    n = len(body)
    if n < 4:
        return -1
    angle_spans = _angle_tag_spans_in_text(body)
    i = 0
    while i < n:
        ch = body[i]
        if ch in ".!?。！？…" and not _pos_inside_spans(i, angle_spans):
            if ch == "…":
                # H6 fix: Don't treat a short stutter (`어…`, `그…`, `저…`) as a sentence end!
                if len(strip_acting_tags_for_display_stats(body[:i])) < 4:
                    i += 1
                    continue
            if ch == ".":
                prev_ch = body[i - 1] if i > 0 else ""
                next_ch = body[i + 1] if i + 1 < n else ""
                # Skip decimal numbers like `3.5` and short numbered list prefixes like `1. `
                if prev_ch.isdigit() and next_ch.isdigit():
                    i += 1
                    continue
                if prev_ch.isdigit() and i <= 3 and (not next_ch or next_ch.isspace()):
                    i += 1
                    continue
                # Skip short ellipsis stutter `어... `
                if next_ch == "." and len(strip_acting_tags_for_display_stats(body[:i])) < 4:
                    while i < n and body[i] == ".":
                        i += 1
                    continue
                # Require end-of-token after ASCII period (space, closer, or another period for `...`)
                if next_ch and (not next_ch.isspace()) and next_ch not in ".!?\"'”’」』)]":
                    i += 1
                    continue
            end = i + 1
            while end < n and body[end] in ".!?。！？…":
                end += 1
            while end < n and body[end] in _RE_SCOPE_CLOSERS:
                end += 1
            if end < n:
                return end
            return -1
        i += 1
    return -1


def _find_clause_return_boundary(body: str) -> int:
    """Find a natural early clause boundary inside a long single-sentence `body` for tone reset, or -1."""
    angle_spans = _angle_tag_spans_in_text(body)

    def _valid_split(pos: int) -> bool:
        if pos <= 0 or pos >= len(body) or _pos_inside_spans(pos, angle_spans):
            return False
        head_spoken = len(strip_acting_tags_for_display_stats(body[:pos]))
        tail_spoken = len(strip_acting_tags_for_display_stats(body[pos:]))
        return (4 <= head_spoken <= 34) and (tail_spoken >= 14)

    # 1) Explicit explanation/contrast pivot word (`왜냐하면`, `여기서`, `하지만`, ...)
    for m in _RE_EXPLANATION_PIVOT.finditer(body):
        pos = m.start()
        if _valid_split(pos):
            return pos

    # 2) Explicit clause punctuation (`,`, `、`, `—`, `–`, `;`, `:`), skipping numeric commas like `1,000`
    for idx, ch in enumerate(body):
        if ch in ",、—–;:":
            if ch == "," and idx > 0 and idx + 1 < len(body) and body[idx - 1].isdigit() and body[idx + 1].isdigit():
                continue
            pos = idx + 1
            if _valid_split(pos):
                return pos

    # 3) Korean conjunctive endings followed by whitespace (`는데 `, `지만 `, `거든요 `, ...)
    for m in _RE_KO_CONJUNCTIVE_END.finditer(body):
        pos = m.end()
        if _valid_split(pos):
            return pos

    return -1


def _scope_guard_dialogue_line(line_body: str, *, is_drama3: bool) -> tuple[str, bool]:
    """
    Scope-guard a single line body so transient strong tags like `[단호하게]` never bleed across
    multiple sentences or long compound explanations without resetting to neutral tone.

    Returns `(guarded_line, ended_with_unreset_strong_tag)`.
    """
    raw = str(line_body or "").strip()
    if not raw or "[" not in raw:
        return raw, False

    matches = [
        m for m in _ANY_BRACKET_DIRECTIVE_RE.finditer(raw)
        if not _CITATION_LIKE_BRACKET_RE.match(m.group(0)[1:-1].strip())
    ]
    if not matches:
        return raw, False

    # Build segments: `(leading_tags_list, body_text)`
    prefix_text = raw[: matches[0].start()].strip()
    segments: list[tuple[list[str], str]] = []
    idx = 0
    while idx < len(matches):
        tags: list[str] = [matches[idx].group(0)]
        end_pos = matches[idx].end()
        idx += 1
        while idx < len(matches) and not raw[end_pos : matches[idx].start()].strip():
            tags.append(matches[idx].group(0))
            end_pos = matches[idx].end()
            idx += 1
        next_start = matches[idx].start() if idx < len(matches) else len(raw)
        seg_body = raw[end_pos:next_start].strip()
        segments.append((tags, seg_body))

    rebuilt: list[str] = []
    if prefix_text:
        rebuilt.append(prefix_text)

    ended_strong = False
    active_strong_open = False
    active_strong_spoken = 0
    active_strong_ended_sentence = False
    active_strong_rebuilt_idx = -1
    active_strong_d3_word = ""
    active_strong_body = ""
    active_strong_earlier_prefix = ""
    for seg_i, (tags, seg_body) in enumerate(segments):
        is_last = seg_i == len(segments) - 1
        non_nv_tags = [t for t in tags if t.strip().lower() not in DRAMA3_NONVERBAL_TAG_SET]
        if not seg_body:
            rebuilt.append(" ".join(tags))
            if non_nv_tags:
                active_strong_open = is_transient_strong_acting_tag(non_nv_tags[-1])
                active_strong_spoken = 0
                active_strong_ended_sentence = False
                active_strong_rebuilt_idx = -1
                active_strong_d3_word = ""
                active_strong_body = ""
                active_strong_earlier_prefix = ""
            if is_last:
                ended_strong = active_strong_open
            continue

        # H6 + P2-9 + A-P2-2 fix: Carry strong-tag state across intervening nonverbal-only segments
        # (`[pause]`/`[laughs]`/`[sighs]`/`[breath]`) so `[단호하게] 절대 안 돼요! [pause] long_text` gets scoped!
        if not non_nv_tags:
            seg_spoken_len = len(strip_acting_tags_for_display_stats(seg_body))
            if active_strong_open and seg_spoken_len >= 6 and (
                active_strong_ended_sentence or (active_strong_spoken + seg_spoken_len > 36)
            ):
                if (
                    is_drama3
                    and active_strong_rebuilt_idx >= 0
                    and active_strong_d3_word
                    and active_strong_ended_sentence
                    and "<" not in active_strong_body
                    and 2 <= active_strong_spoken <= 34
                ):
                    core_prev = f"<{active_strong_d3_word}>{active_strong_body}</{active_strong_d3_word}>"
                    rebuilt[active_strong_rebuilt_idx] = (
                        f"{active_strong_earlier_prefix} {core_prev}".strip()
                        if active_strong_earlier_prefix
                        else core_prev
                    )
                    rebuilt.append(f"{' '.join(tags)} {seg_body}".strip())
                else:
                    rebuilt.append(f"{' '.join(tags)} {TONE_RETURN_TAG} {seg_body}".strip())
                active_strong_open = False
                active_strong_spoken = 0
                active_strong_ended_sentence = False
                active_strong_rebuilt_idx = -1
                active_strong_d3_word = ""
                active_strong_body = ""
                active_strong_earlier_prefix = ""
                if is_last:
                    ended_strong = False
                continue
            rebuilt.append(f"{' '.join(tags)} {seg_body}".strip())
            if active_strong_open:
                active_strong_spoken += seg_spoken_len
                if active_strong_spoken >= 4 and re.search(r"[.!?。！？…][\"'”’」』)\]]*$", seg_body.strip()):
                    active_strong_ended_sentence = True
                active_strong_rebuilt_idx = -1
            if is_last:
                ended_strong = active_strong_open
            continue

        # Inspect ONLY the LAST non-nonverbal tag so `[단호하게] [pause]` stays guarded
        # while `[단호하게] [차분하게]` properly resets to neutral tone!
        if not is_transient_strong_acting_tag(non_nv_tags[-1]):
            rebuilt.append(f"{' '.join(tags)} {seg_body}".strip())
            active_strong_open = False
            active_strong_spoken = 0
            active_strong_ended_sentence = False
            active_strong_rebuilt_idx = -1
            active_strong_d3_word = ""
            active_strong_body = ""
            active_strong_earlier_prefix = ""
            if is_last:
                ended_strong = False
            continue

        active_tag = non_nv_tags[-1]
        active_idx = len(tags) - 1 - list(reversed(tags)).index(active_tag)
        # Only convert to `<forceful>` when no trailing nonverbal tag separates active_tag from seg_body
        earlier_prefix = " ".join(tags[:active_idx]).strip()
        d3_word = (
            _drama3_word_tag_for_short_bracket(active_tag)
            if (is_drama3 and active_idx == len(tags) - 1)
            else ""
        )
        spoken_total = len(strip_acting_tags_for_display_stats(seg_body))
        first_sent_end = _find_first_sentence_boundary(seg_body)
        scoped_piece = ""

        # Case 1: Strong tag followed by multiple sentences where sentence 1 is <= 36 spoken chars (idempotent with Case 2!)
        if first_sent_end > 0:
            s1 = seg_body[:first_sent_end].strip()
            rest = seg_body[first_sent_end:].strip()
            s1_spoken = len(strip_acting_tags_for_display_stats(s1))
            rest_spoken = len(strip_acting_tags_for_display_stats(rest))
            if (2 <= s1_spoken <= 36) and rest_spoken >= 6:
                if d3_word and "<" not in s1 and s1_spoken <= 34:
                    core = f"<{d3_word}>{s1}</{d3_word}> {rest}"
                    scoped_piece = f"{earlier_prefix} {core}".strip() if earlier_prefix else core
                else:
                    scoped_piece = f"{' '.join(tags)} {s1} {TONE_RETURN_TAG} {rest}".strip()
                if is_last:
                    ended_strong = False

        # Case 2: Strong tag covers a single overly-long compound sentence (>36 spoken chars) or a >36-char sentence 1
        if not scoped_piece and spoken_total > 36:
            clause_target = seg_body[:first_sent_end] if first_sent_end > 0 else seg_body
            clause_pos = _find_clause_return_boundary(clause_target)
            if clause_pos > 0:
                head = seg_body[:clause_pos].strip()
                tail = seg_body[clause_pos:].strip()
                head_spoken = len(strip_acting_tags_for_display_stats(head))
                if d3_word and "<" not in head and head_spoken <= 32:
                    core = f"<{d3_word}>{head}</{d3_word}> {tail}"
                    scoped_piece = f"{earlier_prefix} {core}".strip() if earlier_prefix else core
                else:
                    scoped_piece = f"{' '.join(tags)} {head} {TONE_RETURN_TAG} {tail}".strip()
                if is_last:
                    ended_strong = False

        # Case 3: Fallback when sentence 1 is 37..48 chars with no internal clause boundary (remains idempotent on pass 2!)
        if not scoped_piece and first_sent_end > 0:
            s1 = seg_body[:first_sent_end].strip()
            rest = seg_body[first_sent_end:].strip()
            s1_spoken = len(strip_acting_tags_for_display_stats(s1))
            rest_spoken = len(strip_acting_tags_for_display_stats(rest))
            if (37 <= s1_spoken <= 48) and rest_spoken >= 6:
                scoped_piece = f"{' '.join(tags)} {s1} {TONE_RETURN_TAG} {rest}".strip()
                if is_last:
                    ended_strong = False

        if scoped_piece:
            rebuilt.append(scoped_piece)
            active_strong_open = False
            active_strong_spoken = 0
            active_strong_ended_sentence = False
            active_strong_rebuilt_idx = -1
            active_strong_d3_word = ""
            active_strong_body = ""
            active_strong_earlier_prefix = ""
            if is_last:
                ended_strong = False
        else:
            rebuilt.append(f"{' '.join(tags)} {seg_body}".strip())
            active_strong_open = True
            active_strong_spoken = spoken_total
            active_strong_ended_sentence = bool(
                spoken_total >= 4 and re.search(r"[.!?。！？…][\"'”’」』)\]]*$", seg_body.strip())
            )
            active_strong_rebuilt_idx = len(rebuilt) - 1
            active_strong_d3_word = d3_word
            active_strong_body = seg_body
            active_strong_earlier_prefix = earlier_prefix
            if is_last:
                ended_strong = True

    out = " ".join(p for p in rebuilt if p).strip()
    out = _MULTI_HORIZ_SPACE_RE.sub(" ", out)
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    return out, ended_strong


def enforce_acting_tag_scope_guard(
    text: str,
    *,
    target_engine: str = "auto",
    script_mode: str = "auto",
) -> str:
    """
    Post-adaptation safety guard preventing transient strong acting directives (e.g. `[단호하게]`,
    `[엄격하게]`, `[놀라며]`, `[당황하며]`) from bleeding across entire long explanations:
      - In Drama 3 mode: converts concise strict/whisper opening clauses before long tails into
        paired `<forceful>...</forceful>` / `<whisper>...</whisper>` word-scoped tags, or inserts
        `[평소 톤으로]` after the first punchy clause/sentence.
      - In S2-Pro / Fish / Auto mode: inserts `[평소 톤으로]` right after the first short punchy
        sentence or clause so downstream chunking isolates the strong cue cleanly.
      - Preserves 100% of spoken words and multi-character `화자:` speaker prefixes, and is
        strictly idempotent. Intended ONLY for fresh LLM adaptation output (never user manual edits).
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip() or "[" not in raw:
        return raw.strip()

    norm_eng = str(target_engine or "auto").strip().lower()
    is_drama3 = norm_eng in ("colab_drama3", "drama3", "drama-3", "drama_3", "fish_drama3")
    eff_mode = str(script_mode or "auto").strip().lower()

    paragraphs = re.split(r"\n[ \t]*\n+", raw.strip())
    out_paragraphs: list[str] = []

    for para in paragraphs:
        lines = para.split("\n")
        guarded_lines: list[str] = []
        prev_ended_strong_plain = False

        for ln in lines:
            stripped_ln = ln.strip()
            if not stripped_ln:
                guarded_lines.append("")
                prev_ended_strong_plain = False
                continue

            m_spk = _RE_SPEAKER_LINE_PREFIX.match(stripped_ln) if eff_mode != "single" else None
            if m_spk:
                raw_spk_cand = m_spk.group(1).rstrip(":： \t").strip()
                # H6 fix: Reject numeric/ratio colons like `비율이 3:1이라서`!
                if re.search(r"\d$", raw_spk_cand) or (not _is_valid_speaker_label(raw_spk_cand)):
                    m_spk = None
            if m_spk:
                spk_prefix = m_spk.group(1)
                body = m_spk.group(2).strip()
                guarded_body, _ended = _scope_guard_dialogue_line(body, is_drama3=is_drama3)
                guarded_lines.append(f"{spk_prefix}{guarded_body}".strip())
                prev_ended_strong_plain = False
                continue

            # Same-paragraph continuation line right after a short strong-tag line (no leading tag)
            if (
                prev_ended_strong_plain
                and not stripped_ln.startswith("[")
                and not stripped_ln.startswith("<")
                and len(strip_acting_tags_for_display_stats(stripped_ln)) >= 6
            ):
                # Prefer Drama 3 word-tag wrap on the previous short line when cleanly applicable
                wrapped_prev = False
                if is_drama3 and guarded_lines:
                    prev_ln = guarded_lines[-1]
                    m_prev = re.match(r"^(\[[^\[\]]{1,12}\])\s+([^<\[\]]+)$", prev_ln)
                    if m_prev:
                        d3_w = _drama3_word_tag_for_short_bracket(m_prev.group(1))
                        prev_body = m_prev.group(2).strip()
                        if d3_w and 2 <= len(prev_body) <= 34:
                            guarded_lines[-1] = f"<{d3_w}>{prev_body}</{d3_w}>"
                            wrapped_prev = True
                if not wrapped_prev:
                    stripped_ln = f"{TONE_RETURN_TAG} {stripped_ln}"

            guarded_ln, ended_strong = _scope_guard_dialogue_line(stripped_ln, is_drama3=is_drama3)
            guarded_lines.append(guarded_ln)
            prev_ended_strong_plain = ended_strong

        out_paragraphs.append("\n".join(guarded_lines).strip())

    return "\n\n".join(p for p in out_paragraphs if p).strip()


def _normalize_chatter_probe(line: str) -> str:
    """Strip markdown styling, leading quote/list markers, and trailing emojis to inspect for AI meta chatter."""
    s = str(line or "").strip()
    if not s:
        return ""
    s = _RE_BULLET_OR_QUOTE_PREFIX.sub("", s).strip()
    s = _RE_MD_BOLD_ITALIC_CLEAN.sub(r"\1", s)
    s = _RE_MD_BOLD_CLEAN.sub(r"\1", s)
    s = re.sub(r"^[*_`~\"'“‘]+|[*_`~\"'”’]+$", "", s).strip()
    # Strip trailing decorative emojis / variation selectors (e.g. `드릴까요? 😊`)
    while s and (unicodedata.category(s[-1]) in ("So", "Sk", "Cf") or s[-1] in "\ufe0f\u200d "):
        s = s[:-1]
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_llm_meta_chatter_line(
    line: str,
    *,
    edge_context: bool = False,
    after_hrule: bool = False,
    script_mode: str = "single",
) -> bool:
    """
    Return True if `line` is an out-of-character LLM assistant preamble, follow-up offer/question
    (e.g. `다음 4번째 구간 대본도 같은 기준으로 이어서 검수하고 교정해 드릴까요?`,
    `지금까지 마친 8장 화폐시장과 장단기 균형 핵심을 키사키 말투로 짧게 총정리해 드릴까요?`),
    or system meta marker that must NEVER enter a voice-reading script.

    - `edge_context=False` (default): strict high-precision check safe anywhere mid-script.
    - `edge_context=True`: also catches softer unaddressed assistant follow-up offers at the
      start/end of a fresh LLM response (especially after a trailing `---` horizontal rule).
    """
    raw = str(line or "").strip()
    if not raw:
        return False
    if _RE_LONE_CODE_FENCE_LINE.match(raw):
        return True
    if _RE_ECHOED_DELIM_LINE.match(raw):
        return True

    probe = _normalize_chatter_probe(raw)
    if not probe:
        return False
    if _RE_META_PREFIX.match(raw) or _RE_META_PREFIX.match(probe) or _RE_META_SECTION_STANDALONE.match(probe):
        return True
    if len(probe) > 300:
        return False

    has_acting_tag = bool(_RE_HAS_INLINE_TAG.search(raw))
    has_char_speaker = False
    spk_body_for_chatter = ""
    if str(script_mode or "single").strip().lower() == "multi":
        spk, spk_body = _parse_speaker_prefix(raw)
        if spk is not None:
            if spk.strip().lower() in _META_SPEAKER_LABELS:
                probe = _normalize_chatter_probe(spk_body) or probe
            else:
                has_char_speaker = True
                spk_body_for_chatter = _normalize_chatter_probe(spk_body)
    else:
        # Even in single-char mode, strip explicit meta labels like `안내: ...`, `참고: ...`, `Gemini: ...`
        m_meta_lbl = re.match(r"^(Gemini|AI|Assistant|System|시스템|안내|참고|비고|Note|Tip)\s*[:：]\s*(.+)$", probe, re.IGNORECASE)
        if m_meta_lbl:
            probe = m_meta_lbl.group(2).strip()

    if has_char_speaker:
        # M1 fix: Even if prefixed by a character name, explicit pipeline follow-up questions
        # like `유우카: 다음 4번째 구간도 이어서 각색해 드릴까요?` are unmistakably AI meta-chatter!
        if (
            spk_body_for_chatter
            and (not has_acting_tag)
            and re.search(r"(?:다음|남은|\d+\s*번째)\s*(?:구간|파트|섹션)", spk_body_for_chatter)
            and _RE_KO_ASSISTANT_OFFER_END.search(spk_body_for_chatter)
        ):
            return True
        return False

    # --- Tier 1: Strict unambiguous AI system / script-pipeline chatter (safe anywhere) ---
    # A-P0-2 fix: Explicit AI-workflow completion lines (`각색/검수/교정/대본 ... 완료/마쳤/작성했/교정했/수정했`)
    # MUST be stripped even when `선생님` appears in prose (as long as there is no inline acting tag).
    if (not has_acting_tag) and _RE_KO_EXPLICIT_WORKFLOW_COMPLETION.search(probe):
        return True

    if _RE_KO_PIPELINE_META.search(probe):
        if _RE_KO_ASSISTANT_OFFER_END.search(probe) or _RE_KO_ASSISTANT_DIRECTIVE_END.search(probe):
            return True
        # C6 + P0-5 + A-P0-2 fix: Mid-script & edge declarative deletion requires explicit AI-workflow framing
        # AND must NEVER strip in-character dialogue addressing 선생님/그대 OR normal teaching explanations
        # (`설명해 드릴게요`, `정리해 드릴게요`) lacking explicit AI-pipeline verbs (`각색`/`검수`/`교정`/`대본`/`요청하신`)!
        # Edge-only `"다음 구간도 ... 정리해 드리겠습니다."` is treated as AI chatter when `edge_context=True`.
        if (
            (not has_acting_tag)
            and (not _RE_SENSEI_ADDRESS.search(probe))
            and _RE_KO_ASSISTANT_DECLARATIVE_END.search(probe)
        ):
            _is_teaching_future = bool(re.search(r"(?:설명|정리|풀이|알려|짚어)\s*해?\s*(?:드릴게요|드리겠습니다)[.!~]*$", probe))
            _has_explicit_workflow = bool(
                re.search(
                    r"(?:요청하신|위와\s*같이|말투로|어조로|스타일로|페르소나로|완료했습니다|완료되었습니다|마쳤습니다|"
                    r"검수|교정|각색|재각색|재검수|재교정|검증\s*요약|수정\s*내역|대본(?:을|은|도|\s|$))",
                    probe,
                )
            )
            _is_edge_next_chunk_promise = bool(
                edge_context
                and re.search(
                    r"(?:다음|남은|나머지|\d+\s*번째)\s*(?:구간|파트|섹션|청크)(?:도|까지|은|을| 역시|\s)",
                    probe,
                )
                and (not re.search(r"(?:구간|파트|섹션)으로\s*넘어가", probe))
                and re.search(r"(?:정리|진행|준비|작성|변환|처리|작업|이어)\s*해?\s*드리겠습니다[.!~]*$", probe)
            )
            if (not _is_teaching_future) or _has_explicit_workflow or _is_edge_next_chunk_promise:
                if edge_context or _has_explicit_workflow or re.search(
                    r"(?:다음|이전|남은|해당|이번|\d+\s*번째)\s*(?:구간|파트|섹션|청크)",
                    probe,
                ):
                    return True

    if (not has_acting_tag) and _RE_KO_PURE_AI_CHATTER.search(probe):
        return True

    if _RE_JP_PIPELINE_META.search(probe) and _RE_JP_ASSISTANT_CADENCE.search(probe):
        if (not has_acting_tag) or probe.endswith(("?", "？", "か?", "か？", "か")):
            return True
    if (not has_acting_tag) and _RE_JP_PURE_AI_CHATTER.search(probe):
        return True

    if (not has_acting_tag) and _RE_EN_PURE_AI_CHATTER.search(probe):
        return True

    # --- Tier 2: Edge-only softer assistant follow-up offers (never mid-script) ---
    if edge_context and (not has_acting_tag) and (not _RE_SENSEI_ADDRESS.search(probe)):
        if after_hrule:
            if (
                _RE_KO_ASSISTANT_OFFER_END.search(probe)
                or _RE_KO_ASSISTANT_DIRECTIVE_END.search(probe)
                or _RE_JP_ASSISTANT_CADENCE.search(probe)
                or (
                    _RE_KO_AFTER_HRULE_HINT.search(probe)
                    and probe.endswith(("?", "？", "주세요", "주세요.", "드립니다", "드립니다.", "습니다", "습니다."))
                )
            ):
                return True
        if len(probe) <= 230 and _RE_KO_ASSISTANT_OFFER_END.search(probe) and _RE_KO_EDGE_OFFER_CUE.search(probe):
            return True

    return False


def _strip_trailing_hrule_chatter_block(text: str, *, script_mode: str = "single") -> str:
    """If the response ends with a horizontal rule (`---`) followed by an AI follow-up block, remove both."""
    matches = list(_RE_MD_HRULE_CLEAN.finditer(text))
    if not matches:
        return text
    last_hr = matches[-1]
    before = text[: last_hr.start()].strip()
    after = text[last_hr.end() :].strip()
    if not before:
        return after
    if not after or len(after) > 650:
        return text

    after_lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
    if not after_lines or len(after_lines) > 8:
        return text
    if any(_RE_HAS_INLINE_TAG.search(ln) for ln in after_lines):
        return text

    first_is_chatter = is_llm_meta_chatter_line(
        after_lines[0],
        edge_context=True,
        after_hrule=True,
        script_mode=script_mode,
    )
    all_are_chatter_or_bullets = all(
        is_llm_meta_chatter_line(ln, edge_context=True, after_hrule=True, script_mode=script_mode)
        or (bool(_RE_MD_LIST_ITEM_LINE.match(ln)) and bool(_RE_AI_OPTION_BULLET_HINT.search(ln)))
        for ln in after_lines
    )
    if all_are_chatter_or_bullets or (
        first_is_chatter
        and all(
            bool(_RE_MD_LIST_ITEM_LINE.match(ln))
            or is_llm_meta_chatter_line(ln, edge_context=True, after_hrule=True, script_mode=script_mode)
            for ln in after_lines[1:]
        )
    ):
        return before
    return text


def _peel_edge_chatter_lines(text: str, *, script_mode: str = "single") -> str:
    """Iteratively peel leading AI preambles and trailing AI follow-up lines/option-lists/glued sentences."""
    lines = text.splitlines()

    def _non_empty_count(seq: list[str]) -> int:
        return sum(1 for item in seq if item.strip())

    # 1) Peel trailing blank lines, horizontal rules, bullet option lists, and AI follow-up lines
    changed = True
    while changed and lines:
        changed = False
        while lines and (not lines[-1].strip() or _RE_MD_HRULE_CLEAN.match(lines[-1])):
            lines.pop()
            changed = True
        if not lines:
            break

        # Detect trailing option-list block headed by an AI follow-up prompt (e.g. `다음으로 어떤 작업을 도와드릴까요?\n- ...`)
        if _RE_MD_LIST_ITEM_LINE.match(lines[-1]):
            j = len(lines) - 1
            bullet_lines: list[str] = []
            while j >= 0 and _RE_MD_LIST_ITEM_LINE.match(lines[j]):
                bullet_lines.append(lines[j])
                j -= 1
            k = j
            while k >= 0 and (not lines[k].strip() or _RE_MD_HRULE_CLEAN.match(lines[k])):
                k -= 1
            has_body_before_block = k >= 0 and _non_empty_count(lines[:k]) >= 1
            header_is_chatter = (
                k >= 0
                and has_body_before_block
                and is_llm_meta_chatter_line(lines[k], edge_context=True, script_mode=script_mode)
            )
            all_bullets_workflow = (
                (j >= 0 and _non_empty_count(lines[: j + 1]) >= 1)
                and all(
                    (not _RE_HAS_INLINE_TAG.search(bl)) and bool(_RE_AI_OPTION_BULLET_HINT.search(bl))
                    for bl in bullet_lines
                )
            )
            if header_is_chatter:
                del lines[k:]
                changed = True
                continue
            if all_bullets_workflow:
                del lines[j + 1 :]
                changed = True
                continue

        last_ln = lines[-1]
        if _non_empty_count(lines) > 1 and is_llm_meta_chatter_line(
            last_ln,
            edge_context=True,
            script_mode=script_mode,
        ):
            lines.pop()
            changed = True
            continue

        # Check if a strict Tier-1 follow-up question was glued onto the same line after the last sentence
        m_tail = _RE_LAST_SENTENCE_SPLIT.match(last_ln.strip())
        if m_tail:
            head_part = m_tail.group(1).strip()
            tail_sent = m_tail.group(2).strip()
            if (
                head_part
                and (not _RE_HAS_INLINE_TAG.search(tail_sent))
                and is_llm_meta_chatter_line(tail_sent, edge_context=False, script_mode=script_mode)
            ):
                lines[-1] = head_part
                changed = True
                continue

    # 2) Peel leading blank lines, horizontal rules, and AI preamble lines
    changed = True
    while changed and lines:
        changed = False
        while lines and (not lines[0].strip() or _RE_MD_HRULE_CLEAN.match(lines[0])):
            lines.pop(0)
            changed = True
        if not lines:
            break
        if _non_empty_count(lines) > 1 and is_llm_meta_chatter_line(
            lines[0],
            edge_context=False,
            script_mode=script_mode,
        ):
            lines.pop(0)
            changed = True

    return "\n".join(lines).strip()


def strip_llm_conversational_chatter(
    text: str,
    *,
    script_mode: str = "single",
    strip_mid_script_strict: bool = False,
) -> str:
    """
    Strip LLM conversational preambles, trailing system follow-up questions/suggestions,
    explicit output boundary markers (`=== 각색 대본 시작/끝 ===`, `=== 교정 대본 끝 ===`),
    and surrounding code fences while strictly preserving all in-character spoken dialogue
    and inline `[...]` / Drama 3 `<...>` acting tags.
    """
    txt = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not txt:
        return ""

    # 1) Authoritative boundary extraction when explicit output sentinels are present
    m_start = _RE_ADAPT_START_HDR.search(txt)
    if m_start is not None:
        after_start = txt[m_start.end() :].strip()
        if after_start:
            txt = after_start
    for end_pat in (_RE_ADAPT_END_HDR, _RE_VERIFY_END_HDR, _RE_TRAILING_META_SECTION_HDR):
        m_end = end_pat.search(txt)
        if m_end is not None:
            before_end = txt[: m_end.start()].strip()
            if before_end:
                txt = before_end

    # 2) Strip trailing `---` + AI follow-up block BEFORE horizontal rules are removed
    txt = _strip_trailing_hrule_chatter_block(txt, script_mode=script_mode)

    # 3) Peel leading preambles & trailing follow-up lines (so outer code fences unwrap cleanly!)
    txt = _peel_edge_chatter_lines(txt, script_mode=script_mode)

    # 4) Unwrap matched code fence (and re-run sentinel/edge peel inside the fence if needed)
    m_fence = _RE_CODE_FENCE_WRAP.match(txt)
    if m_fence:
        txt = m_fence.group(1).strip()
        m_start_in = _RE_ADAPT_START_HDR.search(txt)
        if m_start_in is not None and txt[m_start_in.end() :].strip():
            txt = txt[m_start_in.end() :].strip()
        for end_pat in (_RE_ADAPT_END_HDR, _RE_VERIFY_END_HDR, _RE_TRAILING_META_SECTION_HDR):
            m_end_in = end_pat.search(txt)
            if m_end_in is not None and txt[: m_end_in.start()].strip():
                txt = txt[: m_end_in.start()].strip()
        txt = _strip_trailing_hrule_chatter_block(txt, script_mode=script_mode)
        txt = _peel_edge_chatter_lines(txt, script_mode=script_mode)

    # 5) Remove stray leading/trailing unmatched code fence lines & inline meta prefix
    lines = txt.splitlines()
    while lines and _RE_LONE_CODE_FENCE_LINE.match(lines[0]):
        lines.pop(0)
    while lines and _RE_LONE_CODE_FENCE_LINE.match(lines[-1]):
        lines.pop()
    txt = "\n".join(lines).strip()
    txt = _RE_META_PREFIX.sub("", txt).strip()

    # 6) Optional mid-script pass (used in deterministic repair to clean pre-existing section-seam contaminations)
    if strip_mid_script_strict and txt:
        kept: list[str] = []
        raw_lines = txt.splitlines()
        non_chatter_count = sum(
            1
            for ln in raw_lines
            if ln.strip() and not is_llm_meta_chatter_line(ln, edge_context=False, script_mode=script_mode)
        )
        if non_chatter_count > 0:
            for ln in raw_lines:
                st = ln.strip()
                if not st:
                    kept.append("")
                    continue
                if is_llm_meta_chatter_line(st, edge_context=False, script_mode=script_mode):
                    continue
                # Also strip a strict follow-up sentence glued to the end of a mid-script line
                m_tail = _RE_LAST_SENTENCE_SPLIT.match(st)
                if m_tail:
                    head_part = m_tail.group(1).strip()
                    tail_sent = m_tail.group(2).strip()
                    if (
                        head_part
                        and (not _RE_HAS_INLINE_TAG.search(tail_sent))
                        and is_llm_meta_chatter_line(tail_sent, edge_context=False, script_mode=script_mode)
                    ):
                        kept.append(head_part)
                        continue
                kept.append(ln)
            txt = "\n".join(kept).strip()
            txt = _peel_edge_chatter_lines(txt, script_mode=script_mode)

    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _clean_adapted_section_output(
    raw_output: str,
    *,
    script_mode: str = "single",
    drop_standalone_headings: bool = False,
    strip_edge_chatter: bool = True,
    target_engine: str = "auto",
) -> str:
    """Clean LLM chrome/chatter/markdown wrappers while preserving inline `[...]` acting tags, Drama 3 tags, and paragraph breaks."""
    if strip_edge_chatter:
        txt = strip_llm_conversational_chatter(
            raw_output,
            script_mode=script_mode,
            strip_mid_script_strict=True,
        )
    else:
        txt = str(raw_output or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        m_fence = _RE_CODE_FENCE_WRAP.match(txt)
        if m_fence:
            txt = m_fence.group(1).strip()
        lines_nf = [ln for ln in txt.splitlines() if not _RE_LONE_CODE_FENCE_LINE.match(ln)]
        txt = "\n".join(lines_nf).strip()
    if not txt:
        return ""
    # Remove echoed boundary markers if the model repeated them
    txt = re.sub(r"^===+\s*(?:각색|교정|검증|최종|수정).*?===+\s*\n?", "", txt).strip()
    txt = re.sub(r"\n?===+\s*(?:각색|교정|검증|최종|수정|끝).*?===+\s*$", "", txt).strip()
    if drop_standalone_headings:
        txt = re.sub(r"(?m)^\s{0,3}#{1,6}\s+[^\r\n]*$", "", txt)
    # A-P0-1 fix: Strip `***bold-italic***` BEFORE `**bold**` so `***핵심 공식***` never degrades into `*핵심 공식*`!
    txt = _RE_MD_BOLD_ITALIC_CLEAN.sub(r"\1", txt)
    txt = _RE_MD_BOLD_CLEAN.sub(r"\1", txt)
    txt = _RE_MD_HEADING_CLEAN.sub("", txt)
    txt = _RE_MD_HRULE_CLEAN.sub("", txt)
    if strip_edge_chatter:
        txt = _peel_edge_chatter_lines(txt, script_mode=script_mode)
    if _normalize_engine_name(target_engine) == "colab_drama3":
        txt = restore_browser_safe_drama3_word_tags(txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


# ---------------------------------------------------------------------------
# Gemini Backend Execution (Browser & Official API)
# ---------------------------------------------------------------------------

def _section_timeout_for_thinking(thinking_level: str) -> float:
    return {
        "low": 90.0,
        "medium": 140.0,
        "high": 210.0,
        "xhigh": 300.0,
    }.get(str(thinking_level or "medium").strip().lower(), 140.0)


def _has_unclosed_drama3_angle_tag(line: str) -> bool:
    """Return True if `line` has an unclosed/unmatched Drama 3 word-level angle tag (stack-aware, math-safe)."""
    if "<" not in line:
        return False
    stack: list[str] = []
    for m in _DRAMA3_ANGLE_TOKEN_RE.finditer(line):
        if m.group(1) is not None:
            continue
        is_close = bool(m.group(3))
        tag_name = m.group(4).lower()
        attrs = str(m.group(5) or "")
        if _is_likely_math_angle_match(line, m, tag_name, attrs):
            continue
        if tag_name not in DRAMA3_WORD_TAG_SET:
            continue
        if (not is_close) and attrs.rstrip().endswith("/"):
            continue
        if not is_close:
            stack.append(tag_name)
        else:
            if tag_name in stack:
                while stack:
                    top = stack.pop()
                    if top == tag_name:
                        break
    return bool(stack)


_RE_KO_BANMAL_WA_END = re.compile(r"(?:들어|나|도|올라|내려|돌아|찾아|다녀|가져|데려)와$")
_RE_KO_DANGLING_PARTICLE_END = re.compile(
    r"(?:[가-힣]{1,6}(?:은|는|이|가|을|를|의|에|에서|으로|로|와|과|고|며|면|지만|는데|해서|되어|하고|되고|이고))$|"
    r"(?:에\s*대해|기\s*위해|[을를]\s*통해|에\s*관해)$|"
    r"(?:그리고|하지만|그러나|그런데|왜냐하면|따라서|그래서|즉|또한)$"
)


def is_abruptly_truncated_script(
    text: str,
    *,
    script_mode: str = "single",
    raw_output: str = "",
    source_section: str = "",
) -> bool:
    """
    Return True when an adapted script section appears abruptly cut off mid-sentence
    (unclosed `[` or Drama 3 `<tag>`, dangling empty speaker turn, final spoken line ending
    mid-phrase, dangling Korean particle/conjunction, or missing closing sentinel with low coverage).
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return False
    non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not non_empty:
        return False
    last_ln = non_empty[-1]
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    if mode == "multi":
        last_spk, last_body = _parse_speaker_prefix(last_ln)
        if last_spk is not None and not strip_acting_tags_for_display_stats(last_body).strip():
            return True
    else:
        last_body = last_ln
    if not last_body:
        return False
    # Unclosed bracket `[` or unclosed Drama 3 angle tag (stack-aware & math-safe) signals mid-stream truncation
    if last_body.count("[") > last_body.count("]"):
        return True
    if re.search(r"<(?:whisper|emphasis|soft|fast|slow|stress|forceful)(?:\b[^>]*)?$", last_body, re.IGNORECASE):
        return True
    if _has_unclosed_drama3_angle_tag(last_body):
        return True

    last_spoken = strip_acting_tags_for_display_stats(last_body).strip()
    if len(last_spoken) >= 6:
        # Catch short trailing lines cut mid-phrase on a particle/conjunction (H2 + A-P2-1 fix)
        if not re.search(r"[.!?。！？…~〜～♪\"'”’」』)\]]$", last_spoken):
            if (not _RE_KO_BANMAL_WA_END.search(last_spoken)) and _RE_KO_DANGLING_PARTICLE_END.search(last_spoken):
                return True
            if len(last_spoken) >= 14 and not bool(_RE_NATURAL_END_CHAR.search(last_spoken)):
                return True

    # H2 fix: Catch complete-sentence early cutoff when start sentinel was emitted WITHOUT end sentinel
    # and spoken output covers < 45% of a substantial source section
    if raw_output and source_section and len(source_section.strip()) >= 320:
        has_start_hdr = bool(_RE_ADAPT_START_HDR.search(raw_output))
        has_end_hdr = bool(_RE_ADAPT_END_HDR.search(raw_output))
        if has_start_hdr and (not has_end_hdr):
            spoken_len = len(strip_acting_tags_for_display_stats(raw))
            if spoken_len < int(len(source_section.strip()) * 0.45):
                return True
    return False


def _merge_truncated_continuation(prefix: str, continuation: str, *, script_mode: str = "single") -> str:
    """Seamlessly stitch a continuation onto a cut-off script prefix while deduplicating seam overlap (H1 fix)."""
    p = str(prefix or "").rstrip()
    c = str(continuation or "").lstrip()
    if not p:
        return c
    if not c:
        return p
    if c in p[-min(len(p), len(c) + 40) :]:
        return p

    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    c_lines = c.splitlines()
    first_c = c_lines[0].strip() if c_lines else c
    rest_c = "\n".join(c_lines[1:]).strip() if len(c_lines) > 1 else ""

    # H1 fix: Check overlap even when continuation repeats the speaker prefix or inserts a leading `[tag]`
    c_body_cmp = first_c
    same_speaker_repeat = False
    if mode == "multi":
        p_last_ln = p.splitlines()[-1].strip() if p.splitlines() else p
        p_spk, _ = _parse_speaker_prefix(p_last_ln)
        c_spk, c_spk_body = _parse_speaker_prefix(first_c)
        if p_spk and c_spk and p_spk.strip() == c_spk.strip():
            same_speaker_repeat = True
            c_body_cmp = c_spk_body.strip()
    c_body_no_lead_tag = re.sub(r"^(?:\[[^\[\]\r\n]{1,36}\]\s*)+", "", c_body_cmp).strip()

    for cand_first, use_rest in (
        (c, False),
        (c_body_cmp, True) if c_body_cmp != first_c else ("", True),
        (c_body_no_lead_tag, True) if c_body_no_lead_tag and c_body_no_lead_tag != c_body_cmp else ("", True),
    ):
        if not cand_first:
            continue
        max_ov = min(len(p), len(cand_first), 140)
        best_ov = 0
        for ov in range(max_ov, 1, -1):
            if p[-ov:] == cand_first[:ov]:
                best_ov = ov
                break
        if best_ov >= 2:
            tail_joined = (p + cand_first[best_ov:]).rstrip()
            if use_rest and rest_c:
                return f"{tail_joined}\n{rest_c}".strip()
            return tail_joined.strip()

    # In multi-character mode, handle same-speaker continuation vs new speaker cleanly
    if mode == "multi":
        spk, spk_body = _parse_speaker_prefix(first_c)
        if same_speaker_repeat and spk_body and not re.search(r"[.!?。！？…~]$", p):
            rem_join = f"{p} {spk_body}".strip()
            return f"{rem_join}\n{rest_c}".strip() if rest_c else rem_join
        if spk is not None:
            return f"{p}\n{c}".strip()

    # Join directly without extra space if continuation starts with closing punct or a Korean particle/ending
    if c[0] in ",.;:!?。！？…~\"'”’」』)]" or re.match(
        r"^(?:은|는|이|가|을|를|에|의|도|로|으로|와|과|라|서|고|며|면|니|다|요|죠|지|네|까|군|걸|래|줘|해|돼)(?:[\s,.!?。！？]|$)",
        c,
    ):
        return f"{p}{c}".strip()
    return f"{p} {c}".strip()


def _build_truncation_continuation_prompt(
    section_text: str,
    partial_adapted: str,
    *,
    script_mode: str = "single",
    reply_lang: str = "ko",
    target_engine: str = "auto",
    char_label: str = "",
    profile_block: str = "",
    policy_blocks: str = "",
    allowed_speakers: Sequence[str] | None = None,
    trait_anchor: str = "",
    browser_safe_word_tags: bool = False,
) -> str:
    """Build a focused 1-shot continuation prompt preserving FULL persona, trait weights, speakers, and tag rules (H1 fix)."""
    raw_tail = str(partial_adapted or "").strip()[-520:]
    tail_snippet = encode_drama3_word_tags_for_browser(raw_tail) if browser_safe_word_tags else raw_tail
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    lang_hint = "자연스러운 일본어 구어체" if reply_lang == "ja" else "자연스러운 한국어 구어체"
    if mode == "multi":
        spk_str = ", ".join(str(s) for s in (allowed_speakers or ()) if str(s).strip())
        mode_hint = (
            f"다중 캐릭터 대화 형식(`화자명: [연기 지문] 대사`)과 허용 화자명({spk_str or char_label})을 엄격히 유지하라 "
            "(목록 외 화자·'선생님:' 절대 추가 금지)."
        )
    else:
        mode_hint = f"캐릭터({char_label or '지정 캐릭터'})의 고유 말투·화법 잠금·호칭을 끝까지 동일하게 유지하라."

    acting_rule = _build_acting_tag_prompt_rule(
        target_engine=target_engine,
        browser_safe_word_tags=browser_safe_word_tags,
    )
    extra_blocks: list[str] = []
    if profile_block.strip():
        extra_blocks.append(profile_block.strip())
    if trait_anchor.strip():
        extra_blocks.append(trait_anchor.strip())
    if policy_blocks.strip():
        extra_blocks.append(policy_blocks.strip())
    extra_blocks.append(acting_rule)
    ctx_header = "\n\n".join(extra_blocks)

    return (
        "방금 생성된 대본이 마지막 문장 또는 해설 도중에 끊겼다. "
        f"{mode_hint} {lang_hint}를 유지하며, "
        "끊긴 마지막 2~3어절부터 자연스럽게 이어서 아래 원문의 남은 내용 끝까지 누락 없이 완벽하게 마무리하라.\n"
        "- 이미 출력된 앞부분 전체를 처음부터 다시 쓰지 말고, 끊긴 지점부터 이어지는 뒷부분만 출력하라.\n"
        "- 인사말, 구분선(`---`), 코드 블록(```), 후속 질문('다음 구간도 진행할까요?' 등)은 절대 출력하지 마라.\n\n"
        f"{ctx_header}\n\n"
        "=== 원문 (누락 없이 끝까지 반영할 기준) ===\n"
        f"{section_text.strip()}\n"
        "=== 원문 끝 ===\n\n"
        "=== 도중에 끊긴 직전 대본 끝부분 ===\n"
        f"{tail_snippet}\n"
        "=== 끊긴 끝부분 종료 ===\n\n"
        "=== 각색 대본 시작 ===\n"
        "(끊긴 지점부터 자연스럽게 이어지는 완결 대본만 출력)\n"
        "=== 각색 대본 끝 ==="
    )


def _temperature_for_adaptation(
    intensity: str,
    persona_variant: str,
    *,
    info_retention: str | None = None,
    dialogue_style: str | None = None,
    explanation_depth: str | None = None,
) -> float:
    eff_ret, eff_sty = resolve_adaptation_axes(
        intensity,
        info_retention=info_retention,
        dialogue_style=dialogue_style,
    )
    eff_depth = normalize_explanation_depth(explanation_depth)
    base = {
        ("preserve_all", "lecture"): 0.48,
        ("preserve_all", "conversational"): 0.56,
        ("preserve_all", "tutor_1on1"): 0.58,
        ("preserve_all", "immersive"): 0.66,
        ("keep_core", "lecture"): 0.55,
        ("keep_core", "conversational"): 0.65,
        ("keep_core", "tutor_1on1"): 0.66,
        ("keep_core", "immersive"): 0.78,
    }.get((eff_ret, eff_sty), 0.56)
    if eff_depth == "minimal":
        base -= 0.06
    elif eff_depth == "moderate":
        base -= 0.03
    if persona_variant == "fanon_spicy_meme":
        base += 0.06
    elif persona_variant == "fanon_optimal_blend":
        base += 0.03
    return round(max(0.35, min(0.90, base)), 2)


def _call_gemini_api_one_shot(
    prompt: str,
    *,
    api_key: str,
    model_code: str,
    thinking_level: str,
    temperature: float,
    timeout_sec: float,
    api_backend: Any | None = None,
    max_output_tokens: int = 4096,
) -> str:
    """
    Execute a stateless one-shot Gemini API `generateContent` call respecting
    `build_api_thinking_config(model_code, thinking_level)`. Never mutates live chat history.
    """
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise RuntimeError(
            "Gemini API 키가 설정되어 있지 않습니다. ⚙️ 설정에서 API 키를 입력하거나 전용 브라우저 모드로 전환해 주세요."
        )
    clean_model = str(model_code or "gemini-3.5-flash-lite").strip()
    if clean_model.lower().startswith("models/"):
        clean_model = clean_model[7:].strip()
    eff_level = thinking_level if thinking_level in VALID_THINKING_LEVELS else "medium"
    base_max = max(2048, int(max_output_tokens))

    # Path 1: Reuse OfficialGeminiApiBackend's per-key fallback & thinkingConfig helper when available
    if api_backend is not None:
        post_fb = getattr(api_backend, "_post_generate_content_with_fallback", None)
        extract_fn = getattr(api_backend, "_extract_non_thought_text", None)
        if callable(post_fb) and callable(extract_fn):
            extra_budget = 6144 if eff_level == "xhigh" else (3072 if eff_level in ("high", "medium") else 1024)
            cur_max = base_max
            last_text = ""
            for attempt in range(2):
                data = post_fb(
                    clean_key=clean_key,
                    requested_model=clean_model,
                    prompt_text=prompt,
                    base_gen={"temperature": float(temperature), "maxOutputTokens": cur_max},
                    thinking_level=eff_level,
                    extra_level_budget=extra_budget,
                    timeout_sec=timeout_sec,
                )
                if isinstance(data, dict):
                    cands = data.get("candidates")
                    if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                        cand0 = cands[0]
                        finish_reason = str(cand0.get("finishReason") or "").strip().upper()
                        content = cand0.get("content")
                        parts = content.get("parts") if isinstance(content, dict) else None
                        text_out = str(extract_fn(parts if isinstance(parts, list) else []) or "").strip()
                        if text_out:
                            last_text = text_out
                            if finish_reason == "MAX_TOKENS" and attempt == 0 and cur_max < 24576:
                                cur_max = min(32768, max(cur_max * 2, 16384))
                                extra_budget = min(16384, extra_budget * 2)
                                continue
                            return text_out
                        if finish_reason == "MAX_TOKENS" and attempt == 0 and cur_max < 24576:
                            cur_max = min(32768, max(cur_max * 2, 16384))
                            extra_budget = min(16384, extra_budget * 2)
                            continue
            if last_text:
                return last_text
            raise RuntimeError(
                f"Gemini API({clean_model})가 각색 응답을 반환하지 못했습니다. API 키·모델 권한 또는 네트워크 상태를 확인해 주세요."
            )

        gen_bg = getattr(api_backend, "generate_background_text", None)
        if callable(gen_bg):
            text_out = str(
                gen_bg(
                    api_key=clean_key,
                    model=clean_model,
                    prompt=prompt,
                    thinking_level=eff_level,
                    timeout_sec=timeout_sec,
                    max_output_tokens=base_max,
                )
                or ""
            ).strip()
            if text_out:
                return text_out
            raise RuntimeError(f"Gemini API({clean_model})가 빈 각색 결과를 반환했습니다.")

    # Path 2: Direct httpx Gemini REST API call with `build_api_thinking_config` + MAX_TOKENS auto-retry
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key,
    }
    t_cfg = build_api_thinking_config(clean_model, eff_level)
    cur_max = base_max
    last_visible = ""

    for attempt in range(2):
        gen_cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": cur_max,
        }
        if t_cfg is not None:
            gen_cfg["thinkingConfig"] = t_cfg
            if "thinkingBudget" in t_cfg:
                gen_cfg["maxOutputTokens"] = min(32768, cur_max + int(t_cfg["thinkingBudget"]))
            elif t_cfg.get("thinkingLevel") == "XHIGH":
                gen_cfg["maxOutputTokens"] = min(32768, cur_max + 12288)
            elif t_cfg.get("thinkingLevel") in ("MEDIUM", "HIGH"):
                gen_cfg["maxOutputTokens"] = min(32768, cur_max + 4096)
            elif t_cfg.get("thinkingLevel") == "LOW":
                gen_cfg["maxOutputTokens"] = min(32768, cur_max + 1024)

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        try:
            with httpx.Client(timeout=max(15.0, float(timeout_sec))) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Gemini API 연결 오류 ({type(exc).__name__}): 네트워크 상태를 확인해 주세요.") from exc

        if resp.status_code in (401, 403):
            raise RuntimeError(f"Gemini API 키 인증에 실패했습니다 (HTTP {resp.status_code}). 설정에서 API 키를 확인해 주세요.")
        if resp.status_code == 429:
            raise RuntimeError("Gemini API 요청 한도를 초과했습니다 (HTTP 429). 잠시 후 다시 시도하거나 모델을 변경해 주세요.")
        if resp.status_code != 200:
            safe_err = redact_secrets(resp.text[:240], extra_secrets=(clean_key,))
            raise RuntimeError(f"Gemini API 각색 요청 오류 (HTTP {resp.status_code}): {safe_err}")

        try:
            body = resp.json()
        except Exception as exc:
            raise RuntimeError("Gemini API 응답 JSON 파싱에 실패했습니다.") from exc

        cands = body.get("candidates") if isinstance(body, dict) else None
        if isinstance(cands, list) and cands and isinstance(cands[0], dict):
            cand0 = cands[0]
            finish_reason = str(cand0.get("finishReason") or "").strip().upper()
            content = cand0.get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                visible = "".join(
                    str(p.get("text") or "")
                    for p in parts
                    if isinstance(p, dict) and not p.get("thought")
                ).strip()
                if visible:
                    last_visible = visible
                    if finish_reason == "MAX_TOKENS" and attempt == 0 and cur_max < 24576:
                        cur_max = min(32768, max(cur_max * 2, 16384))
                        continue
                    return visible
            if finish_reason == "MAX_TOKENS" and attempt == 0 and cur_max < 24576:
                cur_max = min(32768, max(cur_max * 2, 16384))
                continue
        break

    if last_visible:
        return last_visible
    raise RuntimeError(f"Gemini API({clean_model}) 응답에서 각색 텍스트를 찾지 못했습니다.")


def _call_gemini_browser_one_shot(
    prompt: str,
    *,
    browser_backend: Any,
    model_code: str,
    thinking_level: str,
    timeout_sec: float,
    cancel_event: threading.Event | None = None,
    early_end_sentinel: dict[str, Any] | None = None,
    use_worker_pool: bool = True,
) -> str:
    """
    Execute a stateless one-shot Gemini Browser call on a hidden CDP helper tab
    via `BrowserGeminiBackend.run_background_prompt(...)` without disrupting live call threads.
    Honors `cancel_event` end-to-end and surfaces actionable provider/login/timeout errors.
    """
    if browser_backend is None:
        raise RuntimeError("Gemini 전용 브라우저 백엔드가 초기화되지 않았습니다.")

    eff_model, eff_level = split_legacy_browser_model(model_code or "hydrogen", thinking_level or "medium")
    if eff_level not in VALID_THINKING_LEVELS:
        eff_level = "medium"

    if bool(getattr(browser_backend, "login_mode_active", False)):
        raise RuntimeError(
            "Gemini 전용 브라우저 로그인 창이 열려 있습니다. 로그인을 완료한 뒤 다시 시도해 주세요."
        )

    # If the browser isn't started yet, start it silently in the background (without popping up windows)
    is_running_fn = getattr(browser_backend, "is_running", None)
    running = bool(is_running_fn()) if callable(is_running_fn) else True
    if not running:
        ensure_fn = getattr(browser_backend, "ensure_ready_and_check_login", None)
        if callable(ensure_fn):
            try:
                ok, reason = ensure_fn(
                    show_if_ready=False,
                    allow_interactive_login=False,
                    cancel_event=cancel_event,
                )
            except TypeError:
                ok, reason = ensure_fn(show_if_ready=False, allow_interactive_login=False)
            if not ok:
                reason_s = str(reason or "NOT_READY").strip()
                if "CANCEL" in reason_s.upper():
                    raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")
                if "LOGIN" in reason_s.upper() or "CHALLENGE" in reason_s.upper():
                    raise RuntimeError(
                        "Gemini 전용 브라우저 로그인이 필요합니다. 메인 창에서 [전용 브라우저 창 열기]로 Google 로그인을 완료한 뒤 다시 시도해 주세요."
                    )
                if "NO_BROWSER" in reason_s.upper():
                    raise RuntimeError(
                        "Microsoft Edge 또는 Google Chrome 브라우저를 찾지 못했습니다. 브라우저를 설치하거나 Gemini API 모드를 사용해 주세요."
                    )
                raise RuntimeError(f"Gemini 전용 브라우저 준비에 실패했습니다 ({reason_s}).")

    if cancel_event is not None and cancel_event.is_set():
        raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")

    run_bg = getattr(browser_backend, "run_background_prompt", None)
    if not callable(run_bg):
        raise RuntimeError("Gemini 브라우저 백엔드가 보조 탭 각색 기능(run_background_prompt)을 지원하지 않습니다.")

    all_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "model_code": eff_model,
        "thinking_level": eff_level,
        "timeout_sec": max(30.0, float(timeout_sec)),
        "fresh_chat": True,
        "settle_idle_ms": 1000,
        "min_stable_polls": 2,
        "cancel_event": cancel_event,
        "early_end_sentinel": early_end_sentinel,
        "raise_on_error": True,
        "use_worker_pool": bool(use_worker_pool),
    }
    try:
        sig = inspect.signature(run_bg)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            call_kwargs = all_kwargs
        else:
            call_kwargs = {k: v for k, v in all_kwargs.items() if k in params}
    except Exception:
        call_kwargs = {
            "prompt": prompt,
            "model_code": eff_model,
            "thinking_level": eff_level,
            "timeout_sec": max(30.0, float(timeout_sec)),
            "fresh_chat": True,
        }

    try:
        out = str(run_bg(**call_kwargs) or "").strip()
    except ScriptAdaptationCancelledError:
        raise
    except TimeoutError as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.") from exc
        raise RuntimeError(
            f"Gemini 전용 브라우저 응답 대기 시간({int(timeout_sec)}초)을 초과했습니다. ({exc})"
        ) from exc
    except RuntimeError as exc:
        err_s = str(exc)
        if "CANCEL" in err_s.upper() or (cancel_event is not None and cancel_event.is_set()):
            raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.") from exc
        if "[LOGIN_REQUIRED]" in err_s or "TRANSLATOR_LOGIN_REQUIRED" in err_s:
            raise RuntimeError(
                "Gemini 전용 브라우저 로그인이 필요하거나 세션이 만료되었습니다. 메인 창에서 [전용 브라우저 창 열기]로 로그인을 완료한 뒤 다시 시도해 주세요."
            ) from exc
        if "[CHALLENGE_REQUIRED]" in err_s:
            raise RuntimeError(
                "Gemini 전용 브라우저에서 보안 확인이 필요합니다. 전용 브라우저 창을 열어 확인을 완료해 주세요."
            ) from exc
        if "[PROVIDER_ERROR]" in err_s:
            raise RuntimeError(err_s.replace("[PROVIDER_ERROR]", "").strip()) from exc
        raise

    if cancel_event is not None and cancel_event.is_set():
        raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")
    if not out:
        raise RuntimeError(
            "Gemini 전용 브라우저에서 각색 응답을 받지 못했습니다. "
            "Google 로그인 상태와 네트워크를 확인하거나 다른 모델/추론 강도로 다시 시도해 주세요."
        )
    return out


_ADAPT_EARLY_END_SENTINEL: dict[str, Any] = {
    "start_re": r"^\s*===+\s*각색\s*대본\s*시작\s*===+\s*$",
    "end_re": r"^\s*===+\s*각색\s*대본\s*끝\s*===+\s*$",
    "min_chars": 80,
}
_VERIFY_PATCH_EARLY_END_SENTINEL: dict[str, Any] = {
    "start_re": r"^\s*===+\s*(?:수정\s*)?패치(?:\s*시작)?\s*===+\s*$",
    "end_re": r"^\s*===+\s*(?:패치|수정)\s*끝\s*===+\s*$",
    "min_chars": 10,
}
_VERIFY_FULL_EARLY_END_SENTINEL: dict[str, Any] = {
    "start_re": r"^\s*===+\s*(?:교정\s*(?:완료\s*)?대본|수정\s*대본|최종\s*대본|검증\s*(?:완료\s*)?대본)(?:\s*시작)?\s*===+\s*$",
    "end_re": r"^\s*===+\s*(?:교정\s*(?:완료\s*)?대본|교정|수정\s*대본|최종\s*대본|검증\s*(?:완료\s*)?대본|대본)\s*끝\s*===+\s*$",
    "min_chars": 80,
}


def _lookup_char_trait_profile(traits_map: Any, cid: str) -> Any:
    """Case-insensitive character ID lookup in a `trait_profiles_by_char` mapping."""
    if not isinstance(traits_map, dict) or not cid:
        return None
    if cid in traits_map:
        return traits_map[cid]
    cid_low = cid.lower()
    if cid_low in traits_map:
        return traits_map[cid_low]
    for k, v in traits_map.items():
        if str(k or "").strip().lower() == cid_low:
            return v
    return None


def _build_adaptation_continuity_bridge(
    prev_adapted: str,
    *,
    script_mode: str = "single",
    prev_source: str = "",
    char_data: dict[str, Any] | None = None,
    cast_list: Sequence[dict[str, Any]] | None = None,
    trait_profile: dict[str, Any] | None = None,
    trait_profiles_by_char: dict[str, Any] | None = None,
    reply_lang: str = "ko",
) -> str:
    """
    Build a concise, high-signal continuity bridge for the next fresh-chat adaptation section:
      - 2-line structured continuity anchor (last topic, last speaker in multi-char, active Layer-3 trait reminder)
      - Verbatim rolling tail (`360` chars single / `450` chars multi) snapped cleanly at newline/sentence boundaries
    """
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    tail = _extract_rolling_tail(prev_adapted, max_chars=(450 if mode == "multi" else 360))
    if not tail:
        return ""

    anchor_parts: list[str] = []
    topic_hint = _extract_section_topic_hint(prev_source or prev_adapted, max_len=90)
    if mode == "multi":
        last_spk = ""
        for ln in reversed(str(prev_adapted or "").splitlines()):
            s = ln.strip()
            if not s:
                continue
            spk, _body = _parse_speaker_prefix(s)
            if spk:
                last_spk = spk.strip()
                break
        meta_bits: list[str] = []
        if last_spk:
            meta_bits.append(f"직전 마지막 화자: {last_spk}")
        if topic_hint:
            meta_bits.append(f"직전 주제: {topic_hint}")
        if meta_bits:
            anchor_parts.append(" / ".join(meta_bits))
        if isinstance(trait_profiles_by_char, dict) and cast_list:
            spk_labels_b = _resolve_cast_speaker_labels(cast_list, reply_lang=reply_lang)
            t_notes: list[str] = []
            for c, lbl in zip(cast_list, spk_labels_b):
                cid = str(c.get("id") or "").strip()
                tp = _lookup_char_trait_profile(trait_profiles_by_char, cid)
                if is_trait_profile_active(tp):
                    t_anc = build_trait_weights_turn_anchor(tp, reply_lang=reply_lang)
                    if t_anc:
                        t_notes.append(f"{lbl}: {t_anc}")
            if t_notes:
                anchor_parts.append(" | ".join(t_notes))
    else:
        if topic_hint:
            anchor_parts.append(f"직전 주제: {topic_hint}")
        if is_trait_profile_active(trait_profile):
            t_anc = build_trait_weights_turn_anchor(trait_profile, reply_lang=reply_lang)
            if t_anc:
                anchor_parts.append(t_anc)

    if anchor_parts:
        anchor_block = "\n".join(f"- {ln}" for ln in anchor_parts[:2])
        return f"{anchor_block}\n{tail}"
    return tail


def adapt_script_for_character(
    text: str,
    *,
    char_data: dict[str, Any] | None,
    reply_lang: str = "ko",
    backend_mode: str = "browser",
    model_code: str = "",
    thinking_level: str = "medium",
    persona_variant: str = "official",
    adaptation_intensity: str = "preserve_info",
    info_retention: str | None = None,
    dialogue_style: str | None = None,
    explanation_depth: str | None = None,
    custom_instruction: str = "",
    target_engine: str = "auto",
    trait_profile: dict[str, Any] | None = None,
    browser_backend: Any | None = None,
    api_backend: Any | None = None,
    api_key: str = "",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    section_target_chars: int = 1400,
    section_max_chars: int = 1650,
    llm_call: Callable[[str], str] | None = None,
) -> str:
    """
    Adapt an entire reading script (short or 8,000+ char multi-section document) into
    natural in-character Blue Archive spoken dialogue with editable Korean inline acting tags.

    - Preserves paragraph boundaries and splits long documents into ~1,400-1,650 char sections
      (keeping problem + explanation pairs together) to prevent late-section omission.
    - Carries concise rolling context from each adapted section's ending to the next section.
    - Supports orthogonal `info_retention` (`preserve_all` / `keep_core`) × `dialogue_style`
      (`tutor_1on1` / `lecture` / `conversational` / `immersive`) × `explanation_depth`
      (`active` / `moderate` / `minimal`) + optional `custom_instruction`
      while remaining 100% backward compatible with legacy `adaptation_intensity`.
    - When `target_engine == "colab_drama3"`, encourages rich natural-language Korean stage
      directions `[...]` and paired word-level `<forceful>` / `<whisper>` / `<emphasis>` tags.
    - Applies post-adaptation `enforce_acting_tag_scope_guard` so strong cues never bleed over
      long explanations.
    - Reports progress via `progress_cb({"current", "total", "percent", "detail"})`.
    - Honors `cancel_event` cleanly before and after each section call.
    """
    raw_text = str(text or "").strip()
    if not raw_text:
        return ""
    if cancel_event is not None and cancel_event.is_set():
        raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")

    eff_lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    eff_variant = normalize_persona_variant(persona_variant)
    eff_intensity = normalize_adaptation_intensity(adaptation_intensity)
    eff_retention, eff_style = resolve_adaptation_axes(
        eff_intensity,
        info_retention=info_retention,
        dialogue_style=dialogue_style,
    )
    eff_depth = normalize_explanation_depth(explanation_depth)
    eff_custom = sanitize_custom_instruction(custom_instruction)
    eff_thinking = str(thinking_level or "medium").strip().lower()
    if eff_thinking not in VALID_THINKING_LEVELS:
        eff_thinking = "medium"

    eff_backend = str(backend_mode or "browser").strip().lower()
    if eff_backend not in ("browser", "api"):
        eff_backend = "api" if (str(model_code or "").strip().lower().startswith("gemini-") and str(api_key or "").strip()) else "browser"
    # If caller passed an explicit Gemini API model ID (`gemini-...`) with an API key, route to API cleanly
    if eff_backend == "browser" and str(model_code or "").strip().lower().startswith("gemini-") and str(api_key or "").strip() and browser_backend is None:
        eff_backend = "api"

    if not str(model_code or "").strip():
        eff_model = "gemini-3.5-flash-lite" if eff_backend == "api" else "hydrogen"
    else:
        eff_model = str(model_code).strip()

    sections = split_script_into_adaptation_sections(
        raw_text,
        target_chars=section_target_chars,
        max_chars=section_max_chars,
    )
    if not sections:
        return ""

    total = len(sections)
    char_name = str((char_data or {}).get("name_kr") or (char_data or {}).get("id") or "캐릭터").strip()
    timeout_sec = _section_timeout_for_thinking(eff_thinking)
    temp = _temperature_for_adaptation(
        eff_intensity,
        eff_variant,
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
    )

    def _emit_progress(current: int, percent: float, detail: str) -> None:
        if callable(progress_cb):
            try:
                progress_cb(
                    {
                        "current": int(current),
                        "total": int(total),
                        "percent": round(max(0.0, min(100.0, float(percent))), 1),
                        "detail": str(detail),
                    }
                )
            except Exception:
                pass

    _emit_progress(0, 0.0, f"{char_name} 말투로 각색 준비 중... (총 {total}개 구간)")

    use_browser_safe_tags = (eff_backend == "browser") and (_normalize_engine_name(target_engine) == "colab_drama3")
    adapted_parts: list[str] = []
    rolling_ctx = ""

    for idx, sec in enumerate(sections, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")

        start_pct = ((idx - 1) / total) * 100.0
        _emit_progress(
            idx - 1,
            start_pct,
            f"✨ {char_name} 말투 각색 중... ({idx}/{total} 구간 · {len(sec):,}자)",
        )

        prompt = build_script_adaptation_prompt(
            sec,
            char_data=char_data,
            reply_lang=eff_lang,
            persona_variant=eff_variant,
            adaptation_intensity=eff_intensity,
            info_retention=eff_retention,
            dialogue_style=eff_style,
            explanation_depth=eff_depth,
            custom_instruction=eff_custom,
            target_engine=target_engine,
            section_index=idx,
            total_sections=total,
            rolling_context=rolling_ctx,
            trait_profile=trait_profile,
            browser_safe_word_tags=use_browser_safe_tags,
        )

        def _invoke_section(call_prompt: str, token_cap: int) -> str:
            if callable(llm_call):
                return str(llm_call(call_prompt) or "")
            if eff_backend == "api":
                return _call_gemini_api_one_shot(
                    call_prompt,
                    api_key=api_key,
                    model_code=eff_model,
                    thinking_level=eff_thinking,
                    temperature=temp,
                    timeout_sec=timeout_sec,
                    api_backend=api_backend,
                    max_output_tokens=token_cap,
                )
            return _call_gemini_browser_one_shot(
                call_prompt,
                browser_backend=browser_backend,
                model_code=eff_model,
                thinking_level=eff_thinking,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
                early_end_sentinel=_ADAPT_EARLY_END_SENTINEL,
            )

        sec_tok_cap = max(4096, min(14336, int(len(sec) * 3.2)))
        raw_out = _invoke_section(prompt, sec_tok_cap)

        if cancel_event is not None and cancel_event.is_set():
            raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")

        cleaned = _clean_adapted_section_output(raw_out, script_mode="single", target_engine=target_engine)
        # Auto-heal mid-sentence or early-sentinel truncation with 1 full-persona continuation call
        if cleaned and is_abruptly_truncated_script(
            cleaned,
            script_mode="single",
            raw_output=raw_out,
            source_section=sec,
        ):
            _emit_progress(
                idx - 1,
                start_pct + (50.0 / total),
                f"🔧 구간 {idx}/{total} 문장 끊김 감지 — 이어쓰기 보완 중...",
            )
            cont_prof = build_character_adaptation_profile(
                char_data,
                reply_lang=eff_lang,
                persona_variant=eff_variant,
                target_engine=target_engine,
            )
            if is_trait_profile_active(trait_profile):
                cont_prof = apply_layer3_guard_yield(cont_prof, trait_profile, reply_lang=eff_lang)
            cont_policy = _build_adaptation_policy_blocks(
                info_retention=eff_retention,
                dialogue_style=eff_style,
                explanation_depth=eff_depth,
                char_data=char_data,
                persona_variant=eff_variant,
                custom_instruction=eff_custom,
                is_multichar=False,
            )
            cont_trait_anc = (
                build_trait_weights_turn_anchor(trait_profile, reply_lang=eff_lang)
                if is_trait_profile_active(trait_profile)
                else ""
            )
            cont_prompt = _build_truncation_continuation_prompt(
                sec,
                cleaned,
                script_mode="single",
                reply_lang=eff_lang,
                target_engine=target_engine,
                char_label=char_name,
                profile_block=cont_prof,
                policy_blocks=cont_policy,
                trait_anchor=cont_trait_anc,
                browser_safe_word_tags=use_browser_safe_tags,
            )
            try:
                cont_raw = _invoke_section(cont_prompt, max(2048, sec_tok_cap // 2))
                if cancel_event is not None and cancel_event.is_set():
                    raise ScriptAdaptationCancelledError("대본 각색이 취소되었습니다.")
                cont_clean = _clean_adapted_section_output(
                    cont_raw,
                    script_mode="single",
                    target_engine=target_engine,
                )
                if cont_clean:
                    cleaned = _merge_truncated_continuation(cleaned, cont_clean, script_mode="single")
            except ScriptAdaptationCancelledError:
                raise
            except Exception:
                pass

        cleaned = enforce_acting_tag_scope_guard(
            cleaned,
            target_engine=target_engine,
            script_mode="single",
        )
        if not cleaned:
            raise RuntimeError(f"구간 {idx}/{total} 각색 결과가 비어 있습니다. 다시 시도해 주세요.")

        adapted_parts.append(cleaned)
        if idx < total:
            rolling_ctx = _build_adaptation_continuity_bridge(
                cleaned,
                script_mode="single",
                prev_source=sec,
                char_data=char_data,
                trait_profile=trait_profile,
                reply_lang=eff_lang,
            )

        done_pct = (idx / total) * 100.0
        _emit_progress(
            idx,
            done_pct,
            f"✅ 구간 {idx}/{total} 각색 완료!" if idx < total else f"🎉 {char_name} 대본 각색 완료! (총 {total}개 구간)",
        )

    return "\n\n".join(adapted_parts).strip()


# ---------------------------------------------------------------------------
# Multi-Character Script Parser & Character Auto-Mapping
# ---------------------------------------------------------------------------

@dataclass
class DialogueTurn:
    speaker_label: str
    text: str
    char_id: str | None = None
    line_number: int = 1
    paragraph_break_before: bool = False


@dataclass
class ParsedMultiCharScript:
    turns: list[DialogueTurn]
    speakers: list[str]
    speaker_to_char_id: dict[str, str | None]
    unmatched_speakers: list[str]


@dataclass
class MultiSpeakerScene:
    scene_index: int
    speaker_char_ids: list[str]
    speaker_labels: list[str]
    drama3_text: str
    turns: list[DialogueTurn]
    paragraph_break_before: bool = False


_RE_SPEAKER_LENTICULAR = re.compile(r"^【([^【】\[\]\r\n]{1,32})】\s*(?:[:：]\s*)?(.*)$")
_RE_SPEAKER_CORNER = re.compile(r"^「([^「」\[\]\r\n]{1,28})」\s*(?:[:：]\s*)?(.+)$")
_RE_SPEAKER_COLON = re.compile(
    r"^(?:\*\*([^\r\n:：\[\]<>]{1,36}?)\*\*|([^\r\n:：\[\]<>]{1,36}?))\s*([:：])(?!//|\\\\)([ \t]*)(.*)$"
)
_RE_SPEAKER_HAS_WORD_CHAR = re.compile(r"[A-Za-z\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]")
_RE_SPEAKER_FORBIDDEN_PUNCT = re.compile(r"[.!?。！？,;…\[\]<>]")
_RE_PROSE_KO_ENDINGS = (
    "습니다",
    "입니다",
    "됩니다",
    "합니다",
    "하세요",
    "했다",
    "한다",
    "이다",
    "였다",
    "있다",
    "없다",
    "에요",
    "예요",
)
_RE_URL_SCHEMES = frozenset({"http", "https", "ftp", "mailto", "file", "tel", "ws", "wss"})
_RE_COMPACT_PUNCT = re.compile(r"[\s\-_·・*＊()（）\[\]【】「」.:!?/／,~`'\"“”‘’]+")
_RE_PAREN_SEGMENT = re.compile(r"[(\（]([^)）]+)[)）]")
_RE_JP_GIVEN_KANA = re.compile(r"([\u30a0-\u30ff\u3040-\u309f]{2,})$")
_RE_HONORIFIC_SUFFIX = re.compile(
    r"(?:\s*(?:쨩|짱|씨|님|양|군|선배|ちゃん|さん|くん|様|先輩))$"
)


def _is_valid_speaker_label(candidate: str) -> bool:
    name = str(candidate or "").strip()
    if not name or len(name) > 30:
        return False
    if name[0] in "[\"<'(（“‘-*#>•·":
        return False
    if _RE_SPEAKER_FORBIDDEN_PUNCT.search(name):
        return False
    if not _RE_SPEAKER_HAS_WORD_CHAR.search(name):
        return False
    if name.count(" ") > 3:
        return False
    if name.lower() in _RE_URL_SCHEMES:
        return False
    if any(name.endswith(ending) for ending in _RE_PROSE_KO_ENDINGS):
        return False
    return True


def _parse_speaker_prefix(line: str) -> tuple[str | None, str]:
    """
    Parse a speaker declaration prefix from a single stripped line.

    Recognizes:
      - `유우카: 대사`, `유우카 : 대사`, `유우카：대사`, `**유우카**: 대사`
      - `【유우카】 대사`, `【유우카】: 대사`
      - `「유우카」 대사`, `「유우카」: 대사` (only when dialogue follows `」`)

    CRITICAL: Never treats `[...]` acting tags (e.g. `[웃으며] 안녕!`,
    `[살짝 당황하며] 선생님!`), `<...>` tags, timestamps (`12:30`), or URLs
    as speaker names!
    """
    s = str(line or "").strip()
    if not s:
        return None, ""
    # Inline acting tags `[...]` and Drama 3 angle tags `<...>` NEVER declare a speaker
    if s[0] in "[<(（":
        return None, s

    m_lent = _RE_SPEAKER_LENTICULAR.match(s)
    if m_lent:
        name = m_lent.group(1).strip()
        if _is_valid_speaker_label(name):
            return name, m_lent.group(2).strip()

    m_corner = _RE_SPEAKER_CORNER.match(s)
    if m_corner:
        name = m_corner.group(1).strip()
        rest = m_corner.group(2).strip()
        if rest and _is_valid_speaker_label(name) and name.count(" ") <= 2:
            return name, rest

    m_col = _RE_SPEAKER_COLON.match(s)
    if m_col:
        raw_name = m_col.group(1) if m_col.group(1) is not None else m_col.group(2)
        colon = m_col.group(3)
        space_after = m_col.group(4)
        rest = m_col.group(5).strip()
        name = str(raw_name or "").strip()
        # Reject timestamps/ratios like `12:30에 만나요` or `오후 3:45` (digit:digit with no space)
        if colon == ":" and not space_after and name and rest and name[-1].isdigit() and rest[0].isdigit():
            return None, s
        if _is_valid_speaker_label(name):
            return name, rest

    return None, s


def _normalize_match_compact(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    return _RE_COMPACT_PUNCT.sub("", nfkc)


def _iter_character_dicts(
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if characters is None:
        return []
    if isinstance(characters, dict):
        out: list[dict[str, Any]] = []
        for k, v in characters.items():
            if isinstance(v, dict):
                if v.get("id"):
                    out.append(v)
                else:
                    copied = dict(v)
                    copied["id"] = str(k)
                    out.append(copied)
        return out
    return [c for c in characters if isinstance(c, dict)]


def _build_character_match_index(
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for c in _iter_character_dicts(characters):
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        name_kr = str(c.get("name_kr") or "").strip()
        name_jp = str(c.get("name_jp") or "").strip()
        is_variant = "_" in cid

        base_kr = _RE_PAREN_SEGMENT.sub("", name_kr).strip()
        base_jp = _RE_PAREN_SEGMENT.sub("", name_jp).strip()

        exact_keys: set[str] = set()
        for raw_val in (cid, name_kr, name_jp):
            comp = _normalize_match_compact(raw_val)
            if comp:
                exact_keys.add(comp)
        if not is_variant:
            for raw_val in (base_kr, base_jp):
                comp = _normalize_match_compact(raw_val)
                if comp:
                    exact_keys.add(comp)

        given_keys: set[str] = set()
        surname_keys: set[str] = set()
        kr_tokens = [tok for tok in re.split(r"\s+", base_kr) if tok]
        if kr_tokens:
            gk = _normalize_match_compact(kr_tokens[-1])
            if gk:
                given_keys.add(gk)
            if len(kr_tokens) >= 2:
                sk = _normalize_match_compact(kr_tokens[0])
                if sk and len(sk) >= 2:
                    surname_keys.add(sk)
        jp_tokens = [tok for tok in re.split(r"\s+", base_jp) if tok]
        if jp_tokens:
            gk_jp = _normalize_match_compact(jp_tokens[-1])
            if gk_jp:
                given_keys.add(gk_jp)
        m_kana = _RE_JP_GIVEN_KANA.search(base_jp)
        if m_kana:
            gk_kana = _normalize_match_compact(m_kana.group(1))
            if gk_kana:
                given_keys.add(gk_kana)

        alias_keys: set[str] = set()
        for raw_nm in (name_kr, name_jp):
            for pm in _RE_PAREN_SEGMENT.finditer(raw_nm):
                for part in re.split(r"[/／,、]+", pm.group(1)):
                    ak = _normalize_match_compact(part)
                    if ak and len(ak) >= 2:
                        alias_keys.add(ak)
        for field in ("aliases", "nicknames"):
            extra = c.get(field)
            if isinstance(extra, (list, tuple)):
                for item in extra:
                    ak = _normalize_match_compact(str(item or ""))
                    if ak:
                        alias_keys.add(ak)

        entries.append(
            {
                "id": cid,
                "is_variant": is_variant,
                "name_len": len(base_kr or name_kr or cid),
                "base_kr_compact": _normalize_match_compact(base_kr),
                "base_jp_compact": _normalize_match_compact(base_jp),
                "exact_keys": exact_keys,
                "given_keys": given_keys,
                "alias_keys": alias_keys,
                "surname_keys": surname_keys,
            }
        )
    return entries


def _match_compact_against_index(query_compact: str, index: list[dict[str, Any]]) -> str | None:
    if not query_compact or not index:
        return None

    # Tier 1: Exact normalized match (id, full name_kr, full name_jp, base name for non-variants)
    exact_hits = [e for e in index if query_compact in e["exact_keys"]]
    if exact_hits:
        exact_hits.sort(key=lambda e: (e["is_variant"], e["name_len"], e["id"]))
        return exact_hits[0]["id"]

    # Tier 2: Given-name token match (e.g. "유우카" -> "하야세 유우카", "노아" -> "우시오 노아")
    given_hits = [e for e in index if query_compact in e["given_keys"]]
    if given_hits:
        given_hits.sort(key=lambda e: (e["is_variant"], e["name_len"], e["id"]))
        return given_hits[0]["id"]

    # Tier 3: Parenthetical / explicit alias match (e.g. "시로코*테러" -> Shiroko_Terror, "Key" -> Kei)
    alias_hits = [e for e in index if query_compact in e["alias_keys"]]
    if alias_hits:
        alias_hits.sort(key=lambda e: (e["is_variant"], e["name_len"], e["id"]))
        return alias_hits[0]["id"]

    # Tier 4: Unique surname match (only when unambiguous across non-variant base characters)
    if len(query_compact) >= 2:
        sur_hits = [e for e in index if query_compact in e["surname_keys"]]
        base_sur_hits = [e for e in sur_hits if not e["is_variant"]]
        candidates = base_sur_hits or sur_hits
        if len(candidates) == 1:
            return candidates[0]["id"]

    # Tier 5: Compact suffix match on base_kr/base_jp (min len 2, high overlap ratio)
    if len(query_compact) >= 2:
        suffix_hits: list[tuple[bool, float, str]] = []
        for e in index:
            for target in (e["base_kr_compact"], e["base_jp_compact"]):
                if target and len(target) > len(query_compact) and target.endswith(query_compact):
                    ratio = len(query_compact) / len(target)
                    if ratio >= 0.40:
                        suffix_hits.append((e["is_variant"], -ratio, e["id"]))
                        break
        if suffix_hits:
            suffix_hits.sort()
            return suffix_hits[0][2]

    return None


def match_speaker_to_character(
    speaker_label: str,
    *,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    explicit_mapping: dict[str, str] | None = None,
    _cached_index: list[dict[str, Any]] | None = None,
) -> str | None:
    """
    Resolve a dialogue `speaker_label` (e.g. `"유우카"`, `"하야세 유우카"`, `"Yuuka"`,
    `"早瀬ユウカ"`, `"시로코*테러"`, `"유우카 쨩"`) to a character `id`, honoring
    `explicit_mapping` overrides first. Returns `None` if unmatched.
    """
    label = str(speaker_label or "").strip()
    index = _cached_index if _cached_index is not None else _build_character_match_index(characters)

    # Canonicalize character ID casing if characters catalog is present
    known_ids_lower = {e["id"].lower(): e["id"] for e in index}

    # Priority 0: explicit_mapping override
    if explicit_mapping:
        q_low = label.lower()
        q_comp = _normalize_match_compact(label)
        chosen_explicit: str | None = None
        if label in explicit_mapping:
            chosen_explicit = explicit_mapping[label]
        else:
            for k, v in explicit_mapping.items():
                ks = str(k or "").strip()
                if ks.lower() == q_low or (q_comp and _normalize_match_compact(ks) == q_comp):
                    chosen_explicit = v
                    break
        if chosen_explicit is not None:
            cid_str = str(chosen_explicit).strip()
            if not cid_str:
                return None
            return known_ids_lower.get(cid_str.lower(), cid_str)

    if not label or not index:
        return None

    q_comp = _normalize_match_compact(label)
    hit = _match_compact_against_index(q_comp, index)
    if hit:
        return hit

    # Tier 6: Retry after stripping common honorifics/affectionate suffixes (e.g. "유우카 쨩", "노아씨")
    stripped_hon = _RE_HONORIFIC_SUFFIX.sub("", label).strip()
    if stripped_hon and stripped_hon != label:
        hon_comp = _normalize_match_compact(stripped_hon)
        if len(hon_comp) >= 2:
            hit_hon = _match_compact_against_index(hon_comp, index)
            if hit_hon:
                return hit_hon

    return None


def parse_multicharacter_script(
    raw_text: str,
    *,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    explicit_mapping: dict[str, str] | None = None,
) -> ParsedMultiCharScript:
    """
    Parse a multi-character dialogue script into ordered `DialogueTurn` items and
    automatically map each speaker label to a Blue Archive character `id`.

    Supports speaker prefixes:
      - `유우카: 대사`, `유우카 : 대사`, `유우카：대사`, `**유우카**: 대사`
      - `【유우카】 대사`
      - `「유우카」 대사`

    Preserves multi-line continuation under the previous speaker, paragraph breaks
    (`paragraph_break_before=True`), and inline stage directions (`[웃으며]`,
    `[살짝 당황하며]`) without EVER misclassifying bracket acting tags as speakers.
    """
    norm = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not norm.strip():
        return ParsedMultiCharScript(turns=[], speakers=[], speaker_to_char_id={}, unmatched_speakers=[])

    turns: list[DialogueTurn] = []
    speakers: list[str] = []
    seen_speakers: set[str] = set()

    current_speaker = ""
    pending_para_break = False
    pending_empty_speaker: tuple[str, int, bool] | None = None

    for line_no, raw_line in enumerate(norm.split("\n"), start=1):
        stripped = raw_line.strip()
        if not stripped:
            if turns or pending_empty_speaker is not None:
                pending_para_break = True
            continue

        spk, body = _parse_speaker_prefix(stripped)
        if spk is not None:
            current_speaker = spk
            if spk not in seen_speakers:
                seen_speakers.add(spk)
                speakers.append(spk)
            if body:
                turns.append(
                    DialogueTurn(
                        speaker_label=spk,
                        text=body,
                        char_id=None,
                        line_number=line_no,
                        paragraph_break_before=bool(pending_para_break and len(turns) > 0),
                    )
                )
                pending_para_break = False
                pending_empty_speaker = None
            else:
                pending_empty_speaker = (
                    spk,
                    line_no,
                    bool(pending_para_break and len(turns) > 0),
                )
                pending_para_break = False
        else:
            # Continuation line, leading inline acting tag `[...]`, or unattributed narration
            if pending_empty_speaker is not None:
                p_spk, p_line, p_break = pending_empty_speaker
                turns.append(
                    DialogueTurn(
                        speaker_label=p_spk,
                        text=stripped,
                        char_id=None,
                        line_number=p_line,
                        paragraph_break_before=p_break,
                    )
                )
                pending_empty_speaker = None
                pending_para_break = False
            elif turns and not pending_para_break:
                turns[-1].text = f"{turns[-1].text}\n{stripped}"
            else:
                turns.append(
                    DialogueTurn(
                        speaker_label=current_speaker,
                        text=stripped,
                        char_id=None,
                        line_number=line_no,
                        paragraph_break_before=bool(pending_para_break and len(turns) > 0),
                    )
                )
                pending_para_break = False

    char_index = _build_character_match_index(characters)
    speaker_to_char_id: dict[str, str | None] = {}
    for spk in speakers:
        speaker_to_char_id[spk] = match_speaker_to_character(
            spk,
            characters=characters,
            explicit_mapping=explicit_mapping,
            _cached_index=char_index,
        )

    # Optional explicit narrator fallback if caller provided explicit_mapping[""]
    unattributed_char_id = (
        match_speaker_to_character("", characters=characters, explicit_mapping=explicit_mapping, _cached_index=char_index)
        if explicit_mapping and "" in explicit_mapping
        else None
    )

    for turn in turns:
        if turn.speaker_label:
            turn.char_id = speaker_to_char_id.get(turn.speaker_label)
        else:
            turn.char_id = unattributed_char_id

    unmatched_speakers = [spk for spk in speakers if not speaker_to_char_id.get(spk)]
    return ParsedMultiCharScript(
        turns=turns,
        speakers=speakers,
        speaker_to_char_id=speaker_to_char_id,
        unmatched_speakers=unmatched_speakers,
    )


# ---------------------------------------------------------------------------
# Drama 3 Multi-Speaker Scene Chunker (Tag-Safe Long-Turn Splitting)
# ---------------------------------------------------------------------------

_DRAMA3_PAIRED_WORD_TAG_RE = re.compile(
    r"<(whisper|emphasis|soft|fast|slow|stress|forceful)>(.*?)</\1>",
    re.IGNORECASE,
)


def _split_sentence_units_tag_safe(text: str) -> list[str]:
    """
    Split `text` at sentence boundaries OUTSIDE `[...]` bracket directions and
    OUTSIDE paired Drama 3 `<tag>...</tag>` spans, keeping leading `[...]` cues
    bound to the spoken sentence that follows them.
    """
    s = str(text or "").strip()
    if not s:
        return []
    n = len(s)
    in_bracket = False
    tag_depth = 0
    units: list[str] = []
    start = 0
    i = 0

    while i < n:
        ch = s[i]
        if ch == "[" and tag_depth == 0:
            in_bracket = True
            i += 1
            continue
        if ch == "]" and in_bracket:
            in_bracket = False
            i += 1
            continue
        if not in_bracket and ch == "<":
            m_tag = _DRAMA3_WORD_TAG_TOKEN_RE.match(s, i)
            if m_tag:
                tok = m_tag.group(0)
                if tok.startswith("</"):
                    tag_depth = max(0, tag_depth - 1)
                else:
                    tag_depth += 1
                i = m_tag.end()
                continue
        if not in_bracket and tag_depth == 0 and ch in ".!?。！？":
            # Consume consecutive sentence punctuation / closing quotes
            j = i + 1
            while j < n and s[j] in ".!?。！？\"'”’」』)":
                j += 1
            is_cjk_punct = any(c in "。！？" for c in s[i:j])
            if j < n and (is_cjk_punct or s[j] in " \t"):
                candidate = s[start:j].strip()
                if candidate and strip_acting_tags_for_display_stats(candidate):
                    units.append(candidate)
                    while j < n and s[j] in " \t":
                        j += 1
                    start = j
                    i = j
                    continue
        i += 1

    rem = s[start:].strip()
    if rem:
        if units and not strip_acting_tags_for_display_stats(rem):
            units[-1] = f"{units[-1]} {rem}".strip()
        else:
            units.append(rem)
    return units


def _find_safe_split_index(text: str, max_chars: int) -> int:
    """
    Find the best split index `<= max_chars` strictly OUTSIDE `[...]` brackets
    and OUTSIDE Drama 3 `<tag>...</tag>` spans. Returns `-1` if no safe cut exists.
    """
    n = len(text)
    limit = min(max_chars, n)
    in_bracket = False
    tag_depth = 0
    best_clause = -1
    best_space = -1
    min_pos = max(1, int(limit * 0.35))

    i = 0
    while i < limit:
        ch = text[i]
        if ch == "[" and tag_depth == 0:
            in_bracket = True
            i += 1
            continue
        if ch == "]" and in_bracket:
            in_bracket = False
            i += 1
            continue
        if not in_bracket and ch == "<":
            m_tag = _DRAMA3_WORD_TAG_TOKEN_RE.match(text, i)
            if m_tag:
                if m_tag.group(0).startswith("</"):
                    tag_depth = max(0, tag_depth - 1)
                else:
                    tag_depth += 1
                i = m_tag.end()
                continue
        if not in_bracket and tag_depth == 0:
            if ch == "、" and i + 1 < n and i + 1 >= min_pos:
                if strip_acting_tags_for_display_stats(text[: i + 1]):
                    best_clause = i + 1
            elif ch in ",;·—–" and i + 1 < n and text[i + 1] in " \t" and i + 1 >= min_pos:
                if strip_acting_tags_for_display_stats(text[: i + 1]):
                    best_clause = i + 1
            elif ch in " \t" and i >= min_pos:
                if strip_acting_tags_for_display_stats(text[:i]):
                    best_space = i
        i += 1

    if best_clause > 0:
        return best_clause
    if best_space > 0:
        return best_space

    # Second pass: accept ANY safe space or Japanese comma `、` outside brackets/tags even below 35%
    in_bracket = False
    tag_depth = 0
    i = 0
    while i < limit:
        ch = text[i]
        if ch == "[" and tag_depth == 0:
            in_bracket = True
            i += 1
            continue
        if ch == "]" and in_bracket:
            in_bracket = False
            i += 1
            continue
        if not in_bracket and ch == "<":
            m_tag = _DRAMA3_WORD_TAG_TOKEN_RE.match(text, i)
            if m_tag:
                if m_tag.group(0).startswith("</"):
                    tag_depth = max(0, tag_depth - 1)
                else:
                    tag_depth += 1
                i = m_tag.end()
                continue
        if not in_bracket and tag_depth == 0:
            if ch == "、" and i + 1 < n:
                if strip_acting_tags_for_display_stats(text[: i + 1]):
                    best_space = i + 1
            elif ch in " \t":
                if strip_acting_tags_for_display_stats(text[:i]):
                    best_space = i
        i += 1
    return best_space


def _split_oversized_drama3_unit(unit: str, max_chars: int) -> list[str]:
    """Split an oversized single unit (> max_chars) without ever corrupting `[...]` or `<tag>...</tag>`."""
    s = unit.strip()
    if not s or len(s) <= max_chars:
        return [s] if s else []

    # 1) Try clean split outside brackets and paired word tags
    cut = _find_safe_split_index(s, max_chars)
    if 0 < cut < len(s):
        left = s[:cut].strip()
        right = s[cut:].strip()
        if left and right:
            return _split_oversized_drama3_unit(left, max_chars) + _split_oversized_drama3_unit(right, max_chars)

    # 2) If any single oversized `<tag>...</tag>` spans past max_chars, split inside and re-wrap each piece
    m_pair = next(
        (m for m in _DRAMA3_PAIRED_WORD_TAG_RE.finditer(s) if len(m.group(0)) > max_chars),
        None,
    )
    if m_pair is not None:
        prefix = s[: m_pair.start()].strip()
        tag_name = m_pair.group(1).lower()
        inner = m_pair.group(2).strip()
        suffix = s[m_pair.end() :].strip()
        overhead = len(f"<{tag_name}></{tag_name}>")
        inner_budget = max(16, max_chars - overhead)
        out: list[str] = []
        if prefix:
            out.extend(_split_oversized_drama3_unit(prefix, max_chars))
        inner_parts = _split_drama3_text_preserving_tags(inner, inner_budget)
        for ip in inner_parts:
            if ip.strip():
                out.append(f"<{tag_name}>{ip.strip()}</{tag_name}>")
        if suffix:
            out.extend(_split_oversized_drama3_unit(suffix, max_chars))
        return out

    # 3) If a leading `[...]` plus unbroken text exceeds max_chars, keep `[...]` attached to first chunk
    #    and hard-cut the remaining plain text safely outside brackets/tags.
    in_bracket = False
    tag_depth = 0
    hard_cut = -1
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "[" and tag_depth == 0:
            in_bracket = True
            i += 1
            continue
        if ch == "]" and in_bracket:
            in_bracket = False
            i += 1
            if i >= max_chars and strip_acting_tags_for_display_stats(s[:i]):
                hard_cut = i
                break
            continue
        if not in_bracket and ch == "<":
            m_tag = _DRAMA3_WORD_TAG_TOKEN_RE.match(s, i)
            if m_tag:
                if m_tag.group(0).startswith("</"):
                    tag_depth = max(0, tag_depth - 1)
                else:
                    tag_depth += 1
                i = m_tag.end()
                continue
        i += 1
        if not in_bracket and tag_depth == 0 and i >= max_chars:
            if strip_acting_tags_for_display_stats(s[:i]):
                hard_cut = i
                break

    if 0 < hard_cut < n:
        left = s[:hard_cut].strip()
        right = s[hard_cut:].strip()
        if left and right:
            return [left] + _split_oversized_drama3_unit(right, max_chars)

    return [s]


def _split_drama3_text_preserving_tags(text: str, max_chars: int) -> list[str]:
    """
    Split a single turn's Drama 3 text into chunks `<= max_chars` along sentence
    boundaries while strictly preserving `[...]` stage directions and paired
    `<whisper>...</whisper>` / `<emphasis>...</emphasis>` word-level tags.
    """
    s = str(text or "").strip()
    if not s:
        return []
    eff_max = max(32, int(max_chars))
    if len(s) <= eff_max:
        return [s]

    sent_units = _split_sentence_units_tag_safe(s)
    atomic_units: list[str] = []
    for u in sent_units:
        if len(u) <= eff_max:
            atomic_units.append(u)
        else:
            atomic_units.extend(_split_oversized_drama3_unit(u, eff_max))

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for u in atomic_units:
        u_clean = u.strip()
        if not u_clean:
            continue
        sep = 1 if cur else 0
        if cur and (cur_len + sep + len(u_clean) > eff_max):
            chunks.append(" ".join(cur).strip())
            cur = [u_clean]
            cur_len = len(u_clean)
        else:
            cur.append(u_clean)
            cur_len += sep + len(u_clean)
    if cur:
        chunks.append(" ".join(cur).strip())
    return chunks


def split_multicharacter_scenes(
    turns: Sequence[DialogueTurn],
    speaker_to_char_id: dict[str, str | None],
    *,
    max_scene_chars: int = 480,
    max_turns_per_scene: int = 8,
    max_speakers_per_scene: int = 8,
) -> list[MultiSpeakerScene]:
    """
    Group mapped `DialogueTurn`s into Fish Audio Drama 3 native multi-speaker scenes
    formatted with deterministic local speaker markers (`<|speaker:0|>...\\n<|speaker:1|>...`).

    - Each unique `char_id` in a scene receives a deterministic local slot `0..K-1`
      matching `scene.speaker_char_ids[slot]`.
    - Extraordinarily long single turns (`> max_scene_chars`) are split cleanly at
      sentence boundaries without breaking `[...]` stage directions or paired
      `<whisper>...</whisper>` / `<emphasis>...</emphasis>` tags.
    - Raises `ValueError` if any non-empty turn lacks a resolved `char_id`.
    """
    if not turns:
        return []

    eff_max_chars = max(64, int(max_scene_chars))
    eff_max_turns = max(1, int(max_turns_per_scene))
    eff_max_speakers = max(1, min(16, int(max_speakers_per_scene)))

    mapping = speaker_to_char_id or {}
    expanded_turns: list[DialogueTurn] = []

    for turn in turns:
        sanitized = sanitize_drama3_acting_text(turn.text)
        # Keep each <|speaker:N|> turn cleanly on a single line for Drama 3
        single_line = re.sub(r"\s*\n+\s*", " ", sanitized).strip()
        if not single_line:
            continue

        resolved_cid = ""
        if turn.speaker_label in mapping and mapping[turn.speaker_label]:
            resolved_cid = str(mapping[turn.speaker_label]).strip()
        elif turn.char_id:
            resolved_cid = str(turn.char_id).strip()
        if not resolved_cid:
            label_disp = turn.speaker_label or "(화자 없음)"
            raise ValueError(
                f"화자 '{label_disp}'(줄 {turn.line_number})에 매핑된 캐릭터가 없습니다. "
                "녹음 전에 화자별 캐릭터를 지정해 주세요."
            )

        pieces = _split_drama3_text_preserving_tags(single_line, eff_max_chars)
        for p_idx, piece in enumerate(pieces):
            expanded_turns.append(
                DialogueTurn(
                    speaker_label=turn.speaker_label or resolved_cid,
                    text=piece,
                    char_id=resolved_cid,
                    line_number=turn.line_number,
                    paragraph_break_before=bool(turn.paragraph_break_before) if p_idx == 0 else False,
                )
            )

    if not expanded_turns:
        return []

    scenes: list[MultiSpeakerScene] = []
    cur_turns: list[DialogueTurn] = []
    cur_chars = 0
    cur_char_ids: set[str] = set()

    def _flush() -> None:
        if not cur_turns:
            return
        slot_by_cid: dict[str, int] = {}
        spk_cids: list[str] = []
        spk_labels: list[str] = []
        lines: list[str] = []
        for t in cur_turns:
            cid = str(t.char_id or "")
            if cid not in slot_by_cid:
                slot_by_cid[cid] = len(spk_cids)
                spk_cids.append(cid)
                spk_labels.append(t.speaker_label or cid)
            slot = slot_by_cid[cid]
            lines.append(f"<|speaker:{slot}|>{t.text}")
        scenes.append(
            MultiSpeakerScene(
                scene_index=len(scenes),
                speaker_char_ids=spk_cids,
                speaker_labels=spk_labels,
                drama3_text="\n".join(lines),
                turns=list(cur_turns),
                paragraph_break_before=bool(cur_turns[0].paragraph_break_before),
            )
        )

    for nt in expanded_turns:
        cid = str(nt.char_id or "")
        sep = 1 if cur_turns else 0
        exceeds_chars = bool(cur_turns) and (cur_chars + sep + len(nt.text) > eff_max_chars)
        exceeds_turns = len(cur_turns) >= eff_max_turns
        exceeds_speakers = (cid not in cur_char_ids) and (len(cur_char_ids) >= eff_max_speakers)
        if cur_turns and (exceeds_chars or exceeds_turns or exceeds_speakers):
            _flush()
            cur_turns = []
            cur_chars = 0
            cur_char_ids = set()
            sep = 0
        cur_turns.append(nt)
        cur_chars += sep + len(nt.text)
        cur_char_ids.add(cid)

    _flush()
    return scenes


# ---------------------------------------------------------------------------
# Gemini Multi-Character Dialogue Adaptation (2–4 Characters)
# ---------------------------------------------------------------------------

def _validate_multichar_cast(cast: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if cast is None or isinstance(cast, (str, bytes)):
        raise ValueError("다중 캐릭터 각색에는 2~4명의 캐릭터 목록(cast)이 필요합니다.")
    cast_list = list(cast)
    if len(cast_list) < MIN_MULTICHAR_CAST:
        raise ValueError(
            f"다중 캐릭터 각색에는 최소 {MIN_MULTICHAR_CAST}명 이상의 캐릭터가 필요합니다. (현재: {len(cast_list)}명)"
        )
    if len(cast_list) > MAX_MULTICHAR_CAST:
        raise ValueError(
            f"다중 캐릭터 각색은 최대 {MAX_MULTICHAR_CAST}명까지 지원합니다. (현재: {len(cast_list)}명)"
        )
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(cast_list, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"출연자 {idx}의 캐릭터 정보 형식이 올바르지 않습니다.")
        cid = str(item.get("id") or item.get("name_kr") or "").strip()
        if not cid:
            raise ValueError(f"출연자 {idx}의 캐릭터 ID 또는 이름이 비어 있습니다.")
        cid_low = cid.lower()
        if cid_low in seen_ids:
            raise ValueError(f"다중 캐릭터 각색에는 서로 다른 캐릭터를 선택해 주세요. (중복: {cid})")
        seen_ids.add(cid_low)
        validated.append(item)
    return validated


def _resolve_cast_speaker_labels(cast: Sequence[dict[str, Any]], *, reply_lang: str = "ko") -> list[str]:
    """Derive clean, unambiguous short speaker labels for a 2–4 character cast (e.g. `유우카`, `노아`)."""
    raw_short: list[str] = []
    full_names: list[str] = []
    for c in cast:
        cid = str(c.get("id") or "캐릭터").strip()
        name_kr = str(c.get("name_kr") or cid).strip()
        name_jp = str(c.get("name_jp") or name_kr).strip()
        base_kr = _RE_PAREN_SEGMENT.sub("", name_kr).strip()
        parens = _RE_PAREN_SEGMENT.findall(name_kr)

        if reply_lang == "ja" and name_jp and not _HANGUL_PRESENT_RE.search(name_jp):
            # Still prefer clean Korean speaker labels when Korean name exists so Studio mapping is effortless
            pass

        tokens = [t for t in re.split(r"\s+", base_kr) if t]
        short = tokens[-1] if tokens else (name_kr or cid)
        if "_" in cid and parens:
            first_alias = re.split(r"[/／,、]+", parens[0])[0].strip()
            if first_alias:
                short = first_alias
        raw_short.append(short)
        full_names.append(name_kr or cid)

    counts: dict[str, int] = {}
    for s in raw_short:
        counts[s] = counts.get(s, 0) + 1

    labels: list[str] = []
    for short, full in zip(raw_short, full_names):
        labels.append(full if counts[short] > 1 else short)
    return labels


def build_multicharacter_adaptation_prompt(
    section_text: str,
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
    section_index: int = 1,
    total_sections: int = 1,
    rolling_context: str = "",
    trait_profiles_by_char: dict[str, Any] | None = None,
    browser_safe_word_tags: bool = False,
) -> str:
    """
    Build the Gemini instruction prompt for adapting one script section into a
    2–4 character Blue Archive audio-drama dialogue (`캐릭터이름: [연기 지문] 대사`).
    """
    cast_list = _validate_multichar_cast(cast)
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    variant = normalize_persona_variant(persona_variant)
    eff_retention, eff_style = resolve_adaptation_axes(
        intensity,
        info_retention=info_retention,
        dialogue_style=dialogue_style,
    )
    eff_depth = normalize_explanation_depth(explanation_depth)
    speaker_labels = _resolve_cast_speaker_labels(cast_list, reply_lang=lang)

    cast_blocks: list[str] = []
    traits_map = trait_profiles_by_char if isinstance(trait_profiles_by_char, dict) else {}
    for idx, (char_data, spk_label) in enumerate(zip(cast_list, speaker_labels), start=1):
        prof = build_character_adaptation_profile(
            char_data,
            reply_lang=lang,
            persona_variant=variant,
            target_engine=target_engine,
        )
        cid = str(char_data.get("id") or "").strip()
        c_trait = _lookup_char_trait_profile(traits_map, cid)
        if is_trait_profile_active(c_trait):
            prof = apply_layer3_guard_yield(prof, c_trait, reply_lang=lang)
            l3_block = build_trait_weights_prompt_block(char_data, c_trait, reply_lang=lang)
            if l3_block:
                prof = f"{prof}\n\n{l3_block}" if prof else l3_block
        cast_blocks.append(f"### 출연자 {idx} — 반드시 사용할 출력 화자명: `{spk_label}`\n{prof}")
    cast_section = "\n\n".join(cast_blocks)
    allowed_names_str = ", ".join(speaker_labels)

    policy_blocks = _build_adaptation_policy_blocks(
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
        char_data=None,
        persona_variant=variant,
        custom_instruction=custom_instruction,
        is_multichar=True,
    )

    lang_output_rule = (
        "출력 대사 언어: 반드시 **100% 자연스러운 일본어(히라가나·가타카나·한자) 구어체 대사**로 작성하라. "
        f"단, 줄 맨 앞 화자명(`{allowed_names_str}`)과 대괄호 감정 연기 지문(`[...]`)은 그대로 한국어 표기를 유지하라."
        if lang == "ja"
        else "출력 대사 언어: 반드시 **100% 자연스러운 블루 아카이브 한국어판 성우 더빙 구어체**로 작성하라(일본어·번역 병기·AI 해설 금지)."
    )

    acting_tag_rule = _build_acting_tag_prompt_rule(
        target_engine=target_engine,
        browser_safe_word_tags=browser_safe_word_tags,
    )

    format_rule = (
        "【다중 캐릭터 출력 형식 & 캐릭터성 대비 규칙 (절대 준수)】\n"
        f"- 허용된 화자명 목록: {allowed_names_str} (이 목록 외의 제3자·해설자·'선생님:' 화자는 절대 추가하지 말 것).\n"
        "- 모든 대사 줄은 반드시 아래 형식을 정확히 따르라:\n"
        f"  {speaker_labels[0]}: [연기 지문] 대사 내용\n"
        f"  {speaker_labels[1]}: [연기 지문] 응답 대사 내용\n"
        "- **말투·호칭 분리 필수**: 출연 캐릭터마다 고유한 존댓말/반말/하오체, 1인칭, 선생님 호칭, 말버릇이 "
        "서로 섞이지 않고 뚜렷하게 대비되도록 작성하라.\n"
        "- 한 캐릭터가 독백으로 끝내지 말고 모든 출연자가 자연스럽게 대화를 주고받도록 분량을 고르게 배분하라.\n"
        "- 화자명 앞뒤에 마크다운 볼드(`**`), 번호, 글머리 기호(`-`), 코드 펜스(```), 장면 제목(`###`)을 절대 붙이지 마라."
    )

    continuity_lines = [f"【진행 구간: 전체 {total_sections}개 구간 중 {section_index}번째 구간】"]
    if section_index == 1:
        continuity_lines.append(
            "- 첫 구간이므로 출연 캐릭터들이 자연스럽게 대화를 열되, 긴 인사치레 없이 바로 원문 첫 문단 내용으로 들어가라."
        )
    else:
        continuity_lines.append(
            "- 이어지는 구간이므로 첫인사를 반복하지 말고, 직전 대사의 화자 흐름과 분위기에서 자연스럽게 이어가라."
        )
    if rolling_context.strip():
        rc_disp = (
            encode_drama3_word_tags_for_browser(rolling_context.strip())
            if browser_safe_word_tags
            else rolling_context.strip()
        )
        continuity_lines.append(
            "[직전 구간 마지막 대화 (화자 호흡·톤 연결 참고용 — 이 대사를 반복하지 말고 바로 다음 원문으로 이어갈 것)]\n"
            f"{rc_disp}"
        )
    continuity_block = "\n".join(continuity_lines)

    return (
        f"너는 블루 아카이브 공식 오디오 드라마 작가다. "
        f"아래 {len(cast_list)}명의 캐릭터 설정과 말투를 완벽히 구분해 체화하여, "
        "주어진 원문 텍스트를 음성 낭독 스튜디오에서 바로 연기할 수 있는 생동감 있는 다중 캐릭터 대화 대본으로 각색하라.\n\n"
        f"{cast_section}\n\n"
        f"{policy_blocks}\n\n"
        f"{format_rule}\n\n"
        f"{acting_tag_rule}\n"
        f"- {lang_output_rule}\n"
        "- 원문의 문단 전환(주제 변화) 지점에만 빈 줄을 넣고, 각색된 대화 대본 본문만 출력하라.\n\n"
        f"{continuity_block}\n\n"
        "=== 각색할 원문 시작 ===\n"
        f"{section_text.strip()}\n"
        "=== 각색할 원문 끝 ===\n\n"
        "【필수 출력 형식 (자동 파이프라인 엄수 — 후속 질문·인사말 절대 금지)】\n"
        "- 이 응답은 채팅 대화가 아니라 음성 낭독 대본으로 바로 저장되는 자동 파이프라인 출력이다.\n"
        "- 반드시 아래 시작·끝 구분선 사이에 다중 캐릭터 대화 대본 본문만 출력하고, 구분선 바깥이나 대본 끝에 "
        "인사말(`알겠습니다`), 구분선(`---`), 코드 블록(```), "
        "**후속 질문·다음 구간 진행 제안·요약/총정리 제안**('다음 N번째 구간도 이어서 각색해 드릴까요?', '핵심을 총정리해 드릴까요?' 등)을 "
        "단 한 글자도 붙이지 말고 즉시 종료하라.\n\n"
        "=== 각색 대본 시작 ===\n"
        "(여기에 다중 캐릭터 대화 대본 본문만 출력)\n"
        "=== 각색 대본 끝 ==="
    )


def adapt_multicharacter_script_with_gemini(
    raw_text: str,
    cast: Sequence[dict[str, Any]],
    *,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    intensity: str = "preserve_info",
    adaptation_intensity: str | None = None,
    info_retention: str | None = None,
    dialogue_style: str | None = None,
    explanation_depth: str | None = None,
    custom_instruction: str = "",
    target_engine: str = "auto",
    trait_profiles_by_char: dict[str, Any] | None = None,
    backend_mode: str = "browser",
    model_code: str | None = "",
    thinking_level: str = "medium",
    browser_backend: Any | None = None,
    api_backend: Any | None = None,
    api_key: str = "",
    section_target_chars: int = 1100,
    section_max_chars: int = 1350,
    llm_call: Callable[[str], str] | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """
    Adapt a reading script into a 2–4 character Blue Archive dialogue script
    (`캐릭터이름: [연기 지문] 대사`) using Gemini Browser or Official Gemini API.

    - Strictly validates 2..4 distinct characters in `cast`.
    - Injects each character's distinct persona, `ko_speech_profiles` register,
      honorifics, and speaking quirks.
    - Supports orthogonal `info_retention` × `dialogue_style` × `explanation_depth`
      + optional `custom_instruction` and post-adaptation `enforce_acting_tag_scope_guard`.
    - Supports long-document sectioning, rolling dialogue context, cancellation
      via `cancel_event`, and progress reporting via `progress_cb`.
    """
    cast_list = _validate_multichar_cast(cast)
    clean_raw = str(raw_text or "").strip()
    if not clean_raw:
        return ""
    if cancel_event is not None and cancel_event.is_set():
        raise ScriptAdaptationCancelledError("다중 캐릭터 대본 각색이 취소되었습니다.")

    eff_lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    eff_variant = normalize_persona_variant(persona_variant)
    eff_intensity = normalize_adaptation_intensity(
        adaptation_intensity if adaptation_intensity is not None else intensity
    )
    eff_retention, eff_style = resolve_adaptation_axes(
        eff_intensity,
        info_retention=info_retention,
        dialogue_style=dialogue_style,
    )
    eff_depth = normalize_explanation_depth(explanation_depth)
    eff_custom = sanitize_custom_instruction(custom_instruction)
    eff_thinking = str(thinking_level or "medium").strip().lower()
    if eff_thinking not in VALID_THINKING_LEVELS:
        eff_thinking = "medium"

    clean_model_in = str(model_code or "").strip()
    eff_backend = str(backend_mode or "browser").strip().lower()
    if eff_backend not in ("browser", "api"):
        eff_backend = "api" if (clean_model_in.lower().startswith("gemini-") and str(api_key or "").strip()) else "browser"
    if eff_backend == "browser" and clean_model_in.lower().startswith("gemini-") and str(api_key or "").strip() and browser_backend is None:
        eff_backend = "api"

    if not clean_model_in:
        eff_model = "gemini-3.5-flash-lite" if eff_backend == "api" else "hydrogen"
    else:
        eff_model = clean_model_in

    sections = split_script_into_adaptation_sections(
        clean_raw,
        target_chars=section_target_chars,
        max_chars=section_max_chars,
    )
    if not sections:
        return ""

    total = len(sections)
    speaker_labels = _resolve_cast_speaker_labels(cast_list, reply_lang=eff_lang)
    cast_label = " · ".join(speaker_labels)
    timeout_sec = _section_timeout_for_thinking(eff_thinking)
    temp = _temperature_for_adaptation(
        eff_intensity,
        eff_variant,
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
    )

    def _emit_progress(current: int, percent: float, detail: str) -> None:
        if callable(progress_cb):
            try:
                progress_cb(
                    {
                        "current": int(current),
                        "total": int(total),
                        "percent": round(max(0.0, min(100.0, float(percent))), 1),
                        "detail": str(detail),
                    }
                )
            except Exception:
                pass

    _emit_progress(0, 0.0, f"🎭 {cast_label} 다중 캐릭터 각색 준비 중... (총 {total}개 구간)")

    use_browser_safe_tags = (eff_backend == "browser") and (_normalize_engine_name(target_engine) == "colab_drama3")
    adapted_parts: list[str] = []
    rolling_ctx = ""

    for idx, sec in enumerate(sections, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise ScriptAdaptationCancelledError("다중 캐릭터 대본 각색이 취소되었습니다.")

        start_pct = ((idx - 1) / total) * 100.0
        _emit_progress(
            idx - 1,
            start_pct,
            f"🎭 {cast_label} 대화 대본 각색 중... ({idx}/{total} 구간 · {len(sec):,}자)",
        )

        prompt = build_multicharacter_adaptation_prompt(
            sec,
            cast_list,
            reply_lang=eff_lang,
            persona_variant=eff_variant,
            intensity=eff_intensity,
            info_retention=eff_retention,
            dialogue_style=eff_style,
            explanation_depth=eff_depth,
            custom_instruction=eff_custom,
            target_engine=target_engine,
            section_index=idx,
            total_sections=total,
            rolling_context=rolling_ctx,
            trait_profiles_by_char=trait_profiles_by_char,
            browser_safe_word_tags=use_browser_safe_tags,
        )

        def _invoke_multi_section(call_prompt: str, token_cap: int) -> str:
            if callable(llm_call):
                return str(llm_call(call_prompt) or "")
            if eff_backend == "api":
                return _call_gemini_api_one_shot(
                    call_prompt,
                    api_key=api_key,
                    model_code=eff_model,
                    thinking_level=eff_thinking,
                    temperature=temp,
                    timeout_sec=timeout_sec,
                    api_backend=api_backend,
                    max_output_tokens=token_cap,
                )
            return _call_gemini_browser_one_shot(
                call_prompt,
                browser_backend=browser_backend,
                model_code=eff_model,
                thinking_level=eff_thinking,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
                early_end_sentinel=_ADAPT_EARLY_END_SENTINEL,
            )

        sec_tok_cap = max(4096, min(14336, int(len(sec) * 3.4)))
        raw_out = _invoke_multi_section(prompt, sec_tok_cap)

        if cancel_event is not None and cancel_event.is_set():
            raise ScriptAdaptationCancelledError("다중 캐릭터 대본 각색이 취소되었습니다.")

        cleaned = _clean_adapted_section_output(
            raw_out,
            script_mode="multi",
            drop_standalone_headings=True,
            target_engine=target_engine,
        )
        if cleaned and is_abruptly_truncated_script(
            cleaned,
            script_mode="multi",
            raw_output=raw_out,
            source_section=sec,
        ):
            _emit_progress(
                idx - 1,
                start_pct + (50.0 / total),
                f"🔧 구간 {idx}/{total} 문장 끊김 감지 — 이어쓰기 보완 중...",
            )
            traits_map_c = trait_profiles_by_char if isinstance(trait_profiles_by_char, dict) else {}
            cont_cast_blocks: list[str] = []
            cont_t_notes: list[str] = []
            for c_item, spk_lbl in zip(cast_list, speaker_labels):
                c_prof = build_character_adaptation_profile(
                    c_item,
                    reply_lang=eff_lang,
                    persona_variant=eff_variant,
                    target_engine=target_engine,
                )
                cid = str(c_item.get("id") or "").strip()
                c_tp = _lookup_char_trait_profile(traits_map_c, cid)
                if is_trait_profile_active(c_tp):
                    c_prof = apply_layer3_guard_yield(c_prof, c_tp, reply_lang=eff_lang)
                    t_anc = build_trait_weights_turn_anchor(c_tp, reply_lang=eff_lang)
                    if t_anc:
                        cont_t_notes.append(f"{spk_lbl}: {t_anc}")
                cont_cast_blocks.append(f"### `{spk_lbl}`\n{c_prof}")
            cont_policy_m = _build_adaptation_policy_blocks(
                info_retention=eff_retention,
                dialogue_style=eff_style,
                explanation_depth=eff_depth,
                char_data=None,
                persona_variant=eff_variant,
                custom_instruction=eff_custom,
                is_multichar=True,
            )
            cont_prompt = _build_truncation_continuation_prompt(
                sec,
                cleaned,
                script_mode="multi",
                reply_lang=eff_lang,
                target_engine=target_engine,
                char_label=cast_label,
                profile_block="\n\n".join(cont_cast_blocks),
                policy_blocks=cont_policy_m,
                allowed_speakers=speaker_labels,
                trait_anchor=" | ".join(cont_t_notes),
                browser_safe_word_tags=use_browser_safe_tags,
            )
            try:
                cont_raw = _invoke_multi_section(cont_prompt, max(2048, sec_tok_cap // 2))
                if cancel_event is not None and cancel_event.is_set():
                    raise ScriptAdaptationCancelledError("다중 캐릭터 대본 각색이 취소되었습니다.")
                cont_clean = _clean_adapted_section_output(
                    cont_raw,
                    script_mode="multi",
                    drop_standalone_headings=True,
                    target_engine=target_engine,
                )
                if cont_clean:
                    cleaned = _merge_truncated_continuation(cleaned, cont_clean, script_mode="multi")
            except ScriptAdaptationCancelledError:
                raise
            except Exception:
                pass

        cleaned = enforce_acting_tag_scope_guard(
            cleaned,
            target_engine=target_engine,
            script_mode="multi",
        )
        if not cleaned:
            raise RuntimeError(f"구간 {idx}/{total} 다중 캐릭터 각색 결과가 비어 있습니다. 다시 시도해 주세요.")

        adapted_parts.append(cleaned)
        if idx < total:
            rolling_ctx = _build_adaptation_continuity_bridge(
                cleaned,
                script_mode="multi",
                prev_source=sec,
                cast_list=cast_list,
                trait_profiles_by_char=trait_profiles_by_char,
                reply_lang=eff_lang,
            )

        done_pct = (idx / total) * 100.0
        _emit_progress(
            idx,
            done_pct,
            (
                f"✅ 구간 {idx}/{total} 다중 캐릭터 각색 완료!"
                if idx < total
                else f"🎉 {cast_label} 다중 캐릭터 대본 각색 완료! (총 {total}개 구간)"
            ),
        )

    return "\n\n".join(adapted_parts).strip()


# ---------------------------------------------------------------------------
# Post-Adaptation Script Diagnosis, Verification & Surgical Auto-Fix Engine
# ---------------------------------------------------------------------------

@dataclass
class ScriptDiagnosticIssue:
    category: str
    severity: str
    message: str
    line_number: int = 0
    snippet: str = ""


@dataclass
class ScriptVerificationResult:
    corrected_text: str
    changed: bool
    local_issues: list[ScriptDiagnosticIssue] = field(default_factory=list)
    ai_fixes: list[str] = field(default_factory=list)
    remaining_issues: list[ScriptDiagnosticIssue] = field(default_factory=list)
    summary: str = ""
    sections_checked: int = 1
    used_original_reference: bool = False
    fallback_local_only: bool = False


_DIAG_CATEGORY_LABELS_KR: dict[str, str] = {
    "tag_syntax": "태그 문법",
    "tag_scope": "강한 태그 범위",
    "whisper_overuse": "속삭임 과용",
    "tts_artifact": "TTS 방해 기호",
    "speaker_format": "화자 형식",
    "register_drift": "말투·어조 불일치",
    "language_mix": "언어 혼입",
    "info_omission": "원문 정보·수치 누락",
    "truncation": "문장 잘림",
}

_PAREN_STAGE_ACTION_STEMS: tuple[str, ...] = (
    "웃음",
    "웃으며",
    "미소",
    "피식",
    "키득",
    "한숨",
    "속삭",
    "소곤",
    "귓속말",
    "당황",
    "허둥",
    "잔소리",
    "엄격",
    "단호",
    "부드럽",
    "다정",
    "수줍",
    "부끄",
    "피곤",
    "나른",
    "장난",
    "자신만만",
    "신나",
    "놀라",
    "진지",
    "차분",
    "침묵",
    "정적",
    "박수",
    "짝짝",
    "끄덕",
    "고개를",
    "손을",
    "눈을",
    "목소리를",
    "작은 목소리",
    "톤으로",
    "말을 끊",
    "잠시 멈춤",
    "숨을",
    "기침",
    "헛기침",
)

_RE_PAREN_DIRECTIVE = re.compile(r"\(([^()\r\n]{1,32})\)")
_RE_ASTERISK_ACTION = re.compile(
    r"(?<![가-힣A-Za-z0-9*)])\*(?=\S)([^*\r\n+=()/]{0,39}[^\s*\r\n+=()/])\*(?![가-힣A-Za-z0-9*(])"
)
_RE_SPACED_ASTERISK_ACTION = re.compile(
    r"(?:(?<=^)|(?<=[\s,.;:!?。！？、\"'“”‘’「」『』—–]))"
    r"\*[ \t]?([^\s*\r\n+=()/0-9](?:[^*\r\n+=()/0-9]{0,38}[^\s*\r\n+=()/0-9])?)[ \t]?\*"
    r"(?=$|[\s,.;:!?。！？、\"'“”‘’「」『』—–])"
)
_RE_KO_SPACED_ACTION_CUE = re.compile(
    r"(?:하며|면서|이며|으며|쓰며|보며|쉬며|치며|내며|지며|하듯|듯이|하게|"
    r"조용히|나직이|천천히|살며시|급히|황급히|단호히|차분히|"
    r"고개를|손을|눈을|몸을|어깨를|입을|숨을|목소리를|목소리로|톤으로|"
    r"끄덕|웃음|미소|한숨|속삭임|기침|헛기침|침묵|정적|박수|짝짝|멈춤)"
)
_RE_JP_SPACED_ACTION_CUE = re.compile(
    r"(?:ながら|つつ|笑い|微笑|ため息|頷|うなず|咳|沈黙|小声|囁|ささや|拍手|くすっ|ふふ)"
)
_RE_RAW_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_RE_RAW_ASCII_ARROW = re.compile(r"(?:-->|==>|<-{1,2}>|=>)")
_RE_MARKDOWN_BULLET_LINE = re.compile(r"^\s*[-*•]\s+\S")
_RE_MARKDOWN_SPEAKER_LINE = re.compile(r"^\s*\*\*([^\r\n:：\[\]<>]{1,30}?)\*\*\s*[:：]")
_RE_QUOTED_SPAN = re.compile(r"\"[^\"\r\n]{1,160}\"|'[^'\r\n]{1,160}'|「[^」\r\n]{1,160}」|『[^』\r\n]{1,160}』|“[^”\r\n]{1,160}”")
_RE_SENTENCE_SPLIT_DIAG = re.compile(r"(?<=[.!?。！？…~])\s+|\n+")

_RE_KO_POLITE_END = re.compile(
    r"(?:습니다|입니다|됩니다|합니다|옵니?다|겠습니?다|였습니?다|았습니?다|었습니?다|합시다|읍시다|시다|"
    r"(?![아다지거]니다)[가-힣]니다|"
    r"해요|세요|예요|이에요|거든요|잖아요|네요|군요|나요|까요|을게요|드릴게요|주세요|[가-힣]게요|"
    r"아요|어요|여요|워요|져요|려요|쳐요|켜요|펴요|셔요|해요|"
    r"있어요|없어요|돼요|봐요|줘요|가요|와요|할게요|볼게요|줄게요|거예요|인가요|건가요|[가-힣]죠)[.!?~…\s]*$"
)
_RE_KO_BANMAL_PLAIN_END = re.compile(
    r"(?:(?<!니)(?:한다|된다|이다|였다|했다|않는다|없다|있다|같다|해라|하라|거라|마라)|"
    r"(?:잖아|거든|이야|거야|할게|줄게|볼게|하자|하냐|되냐|있냐|없냐|지\s*마|하지\s*마|야만\s*한다|"
    r"알겠지|맞지|그렇지|좋지|쉬워|어려워|있어|없어|해\s*둬|기억해|봐|줘|구나|"
    r"(?:있|없|좋|맞|되|하|오|가|보|주|크|많|적|쉽|같|겠|았|었|였|이|났|됐|했|왔|갔|봤|줬)네|"
    r"(?:있|없|좋|맞|되|하|겠|았|었|였|이|그렇|그랬|컸|많|적)군))[.!?~…\s]*$"
)
_RE_KO_DRY_NOTE_END = re.compile(
    r"(?<!마)(?<!책)(?<!처)(?<!다)(?<!모)(?<!소)(?<!도)(?<!믿)(?<!느)(?<!발)(?<!흐)(?<!보)(?<!사)(?<!가)(?<!아)(?<!기)(?<!우)(?<!죽)(?<!싸)(?<!잠)(?<!숨)"
    r"(?:함|임|됨|음)\.(?:\s|$)"
)
_RE_KO_HAOCHE_DRIFT = re.compile(
    r"(?:습니다|입니다|해요|세요|예요|이에요|거든요|잖아요|아요|어요|워요|죠|잖아|거든|이야|거야|할게|있어|없어|알겠지)[.!?~…\s]*$"
)
_RE_JP_KANA_SEQ = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]{2,}")
_RE_KO_HANGUL_SEQ = re.compile(r"[\uac00-\ud7a3]{2,}")
_RE_MID_GREETING = re.compile(
    r"(?:안녕하세요|어서\s*오세요|반가워요|반갑습니다|어서\s*와|안녕)\s*,?\s*(?:선생님|선생)"
)
_RE_SIG_NUMERIC_TOKENS = re.compile(
    r"(?:제\s*\d+\s*조(?:의\s*\d+)?|(?<![0-9A-Za-z])(?:19|20)\d{2}년?|(?<![0-9A-Za-z])\d+(?:\.\d+)?%|"
    r"(?<![0-9A-Za-z])\d+\.\d+(?![0-9A-Za-z])|(?<![0-9A-Za-z])\d{1,3}(?:,\d{3})+(?![0-9A-Za-z])|"
    r"(?<![0-9A-Za-z])\d{2,}(?![0-9A-Za-z]))"
)
_RE_EXPLICIT_OX_ANSWER = re.compile(
    r"(?:(?:정답|正解)\s*[:：은는は]?\s*[\(\[「『\"']?\s*(?:([OX○×])|(マル|バツ))\s*[\)\]」』\"']?|"
    r"\(\s*([OX○×])\s*\)(?=\s*(?:$|\n|[-–:]|해설|解説)))",
    re.IGNORECASE,
)
_RE_ADAPTED_OX_MENTION = re.compile(
    r"(?:정답은?\s*[^.\n]{0,12}?(?<![A-Za-z])([OX○×])(?![A-Za-z])|"
    r"(?<![A-Za-z])([OX○×])(?![A-Za-z])[」』\"'）\]]?\s*(?:[,!?.]\s*(?:맞|틀|아니|그래|정답)|예요|이에요|입니다|이야|야|거든|네요|죠|지|맞|틀|니라|이니라|구나|다|라|일세|이오|하오|です|だよ|だね|だ|よ|ね)|"
    r"(동그라미|엑스)\s*(?:[!?.]|예요|이에요|입니다|야|이야|죠|지|맞|틀)|"
    r"正解[は:：]?\s*[^.\n。]{0,12}?(?:(?<![A-Za-z])([OX○×])(?![A-Za-z])|(マル|バツ))|"
    r"(マル|バツ)[」』\"'）\]]?\s*(?:[!?。！？]|です|だよ|だね|だ|よ|ね))",
    re.IGNORECASE,
)
_RE_NATURAL_END_CHAR = re.compile(
    r"[.!?。！？…~〜～♪\"'”’」』)\]]$"
    r"|(?:느니라|니라|거라|하라|어라|아라|이오|하오|일세|소서|"
    r"았어|었어|였어|했어|됐어|봤어|왔어|갔어|줬어|났어|쳤어|썼어|탔어|뒀어|겠어|있어|없어|싶어|같어|좋아|맞아|몰라|알아|같아|잖아|거든|이야|거야|할게|줄게|볼게|"
    r"쉬워|어려워|추워|더워|고마워|들어와|나와|도와|외워|멈춰|끝내|보내|꺼내|"
    r"요|다|야|네|지|까|군|걸|래|줘|돼|셔|죠|오|냐|렴|해|봐|자|마|"
    r"な|よ|ね|わ|ぞ|さ|る|う|い|た|す|ん|の|か|て|っ)$"
)
_RE_VERIFY_SUMMARY_HDR = re.compile(r"(?m)^\s*={2,}\s*(?:검증\s*요약|수정\s*내역|교정\s*요약)(?:\s*시작)?\s*={2,}\s*$")
_RE_VERIFY_SCRIPT_HDR = re.compile(
    r"(?m)^\s*={2,}\s*(?:교정\s*(?:완료\s*)?대본|수정\s*대본|최종\s*대본|검증\s*(?:완료\s*)?대본)(?:\s*시작)?\s*={2,}\s*$"
)


def _truncate_snippet(text: str, max_len: int = 56) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip() + "…"


_RE_ACADEMIC_PAREN_NOUN_GUARD = re.compile(
    r"(?:소비성향|균형|조건|이론|효과|법칙|곡선|모형|함수|원리|정책|시장|제도|규정|권리|의무|계약|요건|판례|사건|기준|방식|관계|현상|구조|특징|개념|정의|변동|수요|공급|이자율|통화|소득|비용|가격|확률|통계|지표|비율|범위|기간|구간|단계|유형|형태|성격|특성|요인|변수|기대|예상|가설|전제|원칙|예외)"
)
_RE_STAGE_ACTION_SUFFIX = re.compile(
    r"(?:하며|면서|하게|하듯|듯이|톤으로|목소리로|웃음|미소|피식|키득|한숨|속삭임|귓속말|기침|헛기침|박수|짝짝|끄덕|멈춤|웃으며|놀라며|당황하며|수줍게|부끄럽게|차분하게|다정하게|부드럽게|단호하게|엄격하게|진지하게|나른하게|신나게|장난스럽게|자신만만하게)$"
)


def _is_parenthetical_stage_direction(inner: str) -> bool:
    """Return True ONLY for unambiguous parenthetical acting directions like `(웃음)`/`(한숨)`/`(속삭이며)`.

    Strictly protects academic parentheticals such as `(평소 소비성향)`, `(정적 균형)`, `(엄격한 조건)`,
    `(침묵의 나선 이론)` from ever being mutilated or deleted (C6 fix).
    """
    s = re.sub(r"\s+", " ", str(inner or "")).strip()
    if not s or len(s) > 28:
        return False
    # Never flag academic abbreviations, numbers, years, citations, or O/X labels
    if re.match(r"^[A-Za-z0-9\s.,%/+-]+$", s):
        return False
    if re.match(r"^(?:예|참고|주|단|갑|을|병|정|O|X|○|×)\b", s):
        return False
    if _RE_ACADEMIC_PAREN_NOUN_GUARD.search(s):
        return False
    low = s.lower()
    compact = low.replace(" ", "")
    # 1) Exact match against known acting-tag dictionary (NOT broad substring stem matching!)
    if low in _EXACT_TAG_TO_CUE or compact in _EXACT_TAG_TO_CUE:
        return True
    # 2) Standalone 1-word silent/pause/action cues like `(침묵)`, `(정적)`, `(웃음)`, `(한숨)`
    if " " not in s and compact in ("침묵", "정적", "웃음", "미소", "한숨", "기침", "헛기침", "박수", "짝짝", "피식", "키득", "속삭임", "귓속말"):
        return True
    # 3) Multi-word action/tone phrases MUST carry an explicit stage-direction suffix or body-action verb
    if _RE_STAGE_ACTION_SUFFIX.search(compact):
        return any(stem in s or stem in compact for stem in _PAREN_STAGE_ACTION_STEMS)
    if re.search(r"(?:고개를|손을|눈을|목소리를|숨을|말을\s*끊|잠시\s*멈춤)", s):
        return True
    return False


def _is_spaced_asterisk_stage_action(inner: str) -> bool:
    """Return True ONLY for spaced `* ... *` stage actions (e.g. `* 고개를 끄덕이며 *`), never math like `가격 * 수량 * 세율`."""
    s = re.sub(r"\s+", " ", str(inner or "")).strip()
    if not s or len(s) > 40:
        return False
    if re.search(r"[0-9+=()/*]", s):
        return False
    if not (_HANGUL_PRESENT_RE.search(s) or _RE_JP_KANA_SEQ.search(s) or re.search(r"[\u4e00-\u9fff]", s)):
        return False
    if _RE_ACADEMIC_PAREN_NOUN_GUARD.search(s):
        return False
    if _is_parenthetical_stage_direction(s) or bool(canonicalize_acting_tag(s)):
        return True
    if _RE_KO_SPACED_ACTION_CUE.search(s) or _RE_JP_SPACED_ACTION_CUE.search(s):
        return True
    return False


def _check_bracket_balance_on_line(line: str) -> str:
    """Return a Korean diagnostic message if `[` / `]` brackets are malformed on `line`, else `""`."""
    depth = 0
    last_open = -1
    for i, ch in enumerate(line):
        if ch == "[":
            if depth >= 1:
                return "중첩된 대괄호 `[[...]]`가 감지되었습니다."
            depth += 1
            last_open = i
        elif ch == "]":
            if depth == 0:
                return "여는 `[` 없이 닫는 `]`가 남아 있습니다."
            inner = line[last_open + 1 : i].strip()
            if not inner:
                return "내용이 비어 있는 빈 대괄호 `[]`가 있습니다."
            depth -= 1
    if depth > 0:
        return "닫히지 않은 대괄호 `[`가 있습니다."
    return ""


def _check_angle_tags_on_line(line: str, *, is_drama3: bool, preserve_auto_cues: bool = False) -> list[str]:
    """Return syntax diagnostic messages for Drama 3 `<...>` tags on a single line."""
    if "<" not in line and ">" not in line:
        return []
    msgs: list[str] = []
    if _DRAMA3_SPEAKER_MARKER_RE.search(line):
        msgs.append("내부 전용 `<|speaker:N|>` 마커가 편집 대본에 노출되어 있습니다.")
    if _DRAMA3_UNCLOSED_WORD_TAG_RE.search(line):
        msgs.append("닫는 `>`가 빠진 불완전한 구간 태그가 있습니다.")

    stack: list[str] = []
    found_valid_word_tag = False
    unknown_tags: list[str] = []
    for m in _DRAMA3_ANGLE_TOKEN_RE.finditer(line):
        if m.group(1) is not None:
            continue
        is_close = bool(m.group(3))
        tag_name = m.group(4).lower()
        attrs = str(m.group(5) or "")
        if _is_likely_math_angle_match(line, m, tag_name, attrs):
            continue
        if tag_name in DRAMA3_WORD_TAG_SET:
            found_valid_word_tag = True
            if not is_close:
                if attrs.rstrip().endswith("/"):
                    continue
                if tag_name in stack:
                    msgs.append(f"구간 태그 `<{tag_name}>`가 중복 중첩되어 있습니다.")
                stack.append(tag_name)
            else:
                if tag_name in stack:
                    while stack:
                        top = stack.pop()
                        if top == tag_name:
                            break
                        msgs.append(f"구간 태그 `<{top}>`와 `</{tag_name}>`의 순서가 어긋났습니다.")
                else:
                    msgs.append(f"여는 태그 없이 `</{tag_name}>`만 남아 있습니다.")
        elif preserve_auto_cues and (not is_close) and (not attrs.strip()) and (tag_name in _AUTO_SAFE_ANGLE_CUES):
            continue
        else:
            if tag_name not in unknown_tags:
                unknown_tags.append(tag_name)
    for unclosed in stack:
        msgs.append(f"구간 태그 `<{unclosed}>`가 닫히지 않았습니다 (`</{unclosed}>` 누락).")
    if unknown_tags:
        msgs.append(f"지원하지 않는 HTML/XML 태그가 포함되어 있습니다: {', '.join(f'<{t}>' for t in unknown_tags[:3])}")
    if (not is_drama3) and found_valid_word_tag:
        msgs.append("Drama 3 전용 `<...>` 구간 태그가 일반 엔진(S2-Pro/Fish) 대본에 포함되어 있습니다.")
    return msgs


def _detect_ko_polarity_drift_sentences(spoken_text: str, polarity: str) -> list[str]:
    """Return short snippets of spoken Korean sentences whose ending clearly violates `polarity`."""
    pol = str(polarity or "mixed").strip().lower()
    if pol not in ("banmal", "jondaetmal", "haoche"):
        return []
    # Strip quoted material so reading a quoted definition doesn't false-positive
    work = _RE_QUOTED_SPAN.sub(" ", str(spoken_text or ""))
    work = re.sub(r"\s+", " ", work).strip()
    if not work:
        return []

    hits: list[str] = []
    for raw_sent in _RE_SENTENCE_SPLIT_DIAG.split(work):
        sent = raw_sent.strip()
        if len(sent) < 4:
            continue
        if pol == "banmal" and _RE_KO_POLITE_END.search(sent):
            hits.append(_truncate_snippet(sent, 44))
        elif pol == "jondaetmal" and _RE_KO_BANMAL_PLAIN_END.search(sent):
            if not _RE_KO_POLITE_END.search(sent):
                hits.append(_truncate_snippet(sent, 44))
        elif pol == "haoche" and _RE_KO_HAOCHE_DRIFT.search(sent):
            hits.append(_truncate_snippet(sent, 44))
        if len(hits) >= 4:
            break
    return hits


_RE_EXAM_SOURCE_META_TAG = re.compile(
    r"[\[\(【<]\s*[^\[\]\(\)【】<>\r\n]{1,42}?"
    r"(?:기출|변형|국가직|지방직|서울시|국회|회계사|세무사|노무사|감평|감정평가|변호사|변시|사시|행시|"
    r"입시|수능|모의|모평|학평|고시|공채|경채|[56789]급|1차|2차|회차|\d+\s*회|\d+\s*쪽|\d+\s*페이지|p\.\s*\d+)"
    r"[^\[\]\(\)【】<>\r\n]{0,24}\s*[\]\)】>]",
    re.IGNORECASE,
)
_RE_LEADING_PROBLEM_NUM = re.compile(r"(?m)^\s*(?:문제\s*|문\s*|Q\.?\s*)?\d{1,3}\s*(?:번|[.)])\s*")
_RE_EXPLANATION_BLOCK_SPLIT = re.compile(
    r"(?:^|\n)\s*(?:[\[\(【]?\s*(?:해설|풀이|해답|오답\s*해설|핵심\s*해설)\s*[\]\)】]?\s*[:：\-\s]|(?:→|⇒|▶)\s*(?:해설|풀이))([^\n]+(?:\n(?!\s*(?:문제\s*\d|\d{1,3}\s*[.)번]|정답\s*[:：]|[\[\(【]?\s*(?:문제|문)\s*\d))[^\n]+)*)"
)
_RE_KO_CONTENT_TERM = re.compile(r"[가-힣]{3,10}")
_KO_TERM_STOPWORDS: frozenset[str] = frozenset({
    "따라서", "때문에", "그러나", "하지만", "그런데", "그러므로", "오히려", "반면에", "또한", "그리고",
    "경우에", "경우에는", "경우는", "경우가", "것이다", "것으로", "것이므로", "것이며", "것이고",
    "있으며", "있고", "있다", "없으며", "없고", "없다", "된다", "되며", "되고", "한다", "하며", "하고",
    "않는다", "않으며", "않고", "아니라", "아니다", "위해서", "통해서", "대해서", "관해서", "의해서",
    "설명하", "설명한", "설명으", "해당하", "나타낸", "의미한", "말한다", "올바른", "옳은", "틀린",
    "정답은", "해설은", "문제는", "보기는", "다음은", "모두", "항상", "반드시", "일반적", "구체적",
    "기본적", "상대적", "절대적", "단순히", "직접적", "간접적", "결과적", "부분적", "전체적",
})
_KO_POSTPOSITION_SUFFIX_RE = re.compile(
    r"(?:에서는|에서의|으로는|에게는|까지는|부터는|보다는|처럼은|이라서|이므로|에서|으로|에게|까지|부터|보다|처럼|에는|에도|과는|와는|이나|라는|이란|은|는|이|가|을|를|의|에|로|과|와|도|만)$"
)


_RE_BARE_EXAM_SOURCE_META = re.compile(
    r"(?:(?:19|20)\d{2}\s*년?\s*(?:국가직|지방직|서울시|국회|회계사|세무사|노무사|감평|감정평가|변호사|변시|사시|행시|수능|모의|모평|학평|고시)\s*(?:[56789]급|1차|2차|기출|변형)?(?:\s*(?:기출|변형))?|"
    r"제\s*\d{1,3}\s*회\b|p\.\s*\d{1,4}\b)",
    re.IGNORECASE,
)


def _strip_exam_source_metadata_for_checks(text: str) -> str:
    """Strip exam-source tags (`[2023 국가직 7급]`, `2021년 국회 8급 변형`, `제14회`, `p.128`) and leading item numbers while keeping real content numbers/years."""
    cleaned = _RE_EXAM_SOURCE_META_TAG.sub(" ", str(text or ""))
    cleaned = _RE_BARE_EXAM_SOURCE_META.sub(" ", cleaned)
    cleaned = _RE_LEADING_PROBLEM_NUM.sub("", cleaned)
    return cleaned


def _extract_significant_numeric_tokens(text: str) -> list[str]:
    """Extract ordered, deduplicated high-signal content numeric tokens (ignoring exam-source metadata tags)."""
    clean = _strip_exam_source_metadata_for_checks(text)
    clean = _ANY_BRACKET_DIRECTIVE_RE.sub(" ", clean)
    tokens: list[str] = []
    seen: set[str] = set()
    for m in _RE_SIG_NUMERIC_TOKENS.finditer(clean):
        raw = re.sub(r"\s+", "", m.group(0))
        norm = raw.replace(",", "").rstrip("년")
        if not norm or norm in seen:
            continue
        seen.add(norm)
        tokens.append(raw)
    return tokens


def _extract_explanation_key_terms(orig_text: str) -> list[str]:
    """Extract distinctive 3+ Hangul-char concept terms from explicit `해설:`/`풀이:` blocks in `orig_text`."""
    raw = _strip_exam_source_metadata_for_checks(orig_text)
    expl_bodies = [m.group(1).strip() for m in _RE_EXPLANATION_BLOCK_SPLIT.finditer(raw) if m.group(1).strip()]
    if not expl_bodies:
        return []
    combined = "\n".join(expl_bodies)
    terms: list[str] = []
    seen: set[str] = set()
    for m in _RE_KO_CONTENT_TERM.finditer(combined):
        tok = m.group(0)
        stem = _KO_POSTPOSITION_SUFFIX_RE.sub("", tok)
        if len(stem) < 3 or tok in _KO_TERM_STOPWORDS or stem in _KO_TERM_STOPWORDS:
            continue
        if stem.endswith(("한다", "된다", "이다", "였다", "했다", "했다면", "하면", "되면", "해서", "되어", "하지", "되지", "하고", "되고", "하는", "되는", "않는", "있는", "없는")):
            continue
        if stem not in seen:
            seen.add(stem)
            terms.append(stem)
            if len(terms) >= 18:
                break
    return terms


def diagnose_adapted_script(
    adapted_text: str,
    *,
    original_text: str = "",
    script_mode: str = "single",
    char_data: dict[str, Any] | None = None,
    cast: Sequence[dict[str, Any]] | None = None,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    reply_lang: str = "ko",
    target_engine: str = "auto",
    info_retention: str = DEFAULT_INFO_RETENTION,
) -> list[ScriptDiagnosticIssue]:
    """
    Run fast, high-precision deterministic quality checks on an adapted reading script
    (single-character or 2-4 character multi-speaker) to pinpoint concrete errors before
    and after Gemini verification.
    """
    raw = str(adapted_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return [ScriptDiagnosticIssue(category="truncation", severity="error", message="검증할 대본 내용이 비어 있습니다.")]

    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    is_drama3 = _should_preserve_drama3_tags(target_engine, raw)
    is_auto_eng = str(target_engine or "auto").strip().lower() in ("", "auto")
    eff_retention = normalize_info_retention(info_retention)
    orig_clean = str(original_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    issues: list[ScriptDiagnosticIssue] = []

    def _add(category: str, severity: str, message: str, line_number: int = 0, snippet: str = "") -> None:
        if len(issues) >= 35:
            return
        issues.append(
            ScriptDiagnosticIssue(
                category=category,
                severity=severity,
                message=message,
                line_number=int(line_number),
                snippet=_truncate_snippet(snippet, 56) if snippet else "",
            )
        )

    lines = raw.split("\n")
    non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
    whisper_count = 0
    md_artifact_lines: list[int] = []
    meta_lines: list[int] = []
    paren_stage_hits: list[tuple[int, str]] = []
    asterisk_hits: list[tuple[int, str]] = []
    dry_note_lines: list[int] = []
    empty_spoken_lines: list[int] = []
    strong_bleed_lines: list[tuple[int, str]] = []
    raw_symbol_lines: list[int] = []

    for ln_no, raw_ln in enumerate(lines, start=1):
        ln = raw_ln.strip()
        if not ln:
            continue

        # 1. Bracket syntax
        br_err = _check_bracket_balance_on_line(ln)
        if br_err:
            _add("tag_syntax", "error", f"{ln_no}번 줄: {br_err}", line_number=ln_no, snippet=ln)

        # 2. Angle / Drama 3 word tags
        for ang_msg in _check_angle_tags_on_line(ln, is_drama3=is_drama3, preserve_auto_cues=is_auto_eng):
            sev = "warning" if ("일반 엔진" in ang_msg) else "error"
            _add("tag_syntax", sev, f"{ln_no}번 줄: {ang_msg}", line_number=ln_no, snippet=ln)

        # 3. Markdown / AI meta artifacts
        if (
            "```" in ln
            or _RE_MD_BOLD_CLEAN.search(ln)
            or re.match(r"^\s{0,3}#{1,6}\s+\S", ln)
            or _RE_MD_HRULE_CLEAN.match(ln)
            or _RE_MARKDOWN_BULLET_LINE.match(ln)
        ):
            md_artifact_lines.append(ln_no)

        if (
            _RE_META_PREFIX.match(ln)
            or re.match(r"^={2,}\s*(?:각색|원문|검증|교정|수정|패치|최종|대본)", ln)
            or is_llm_meta_chatter_line(ln, edge_context=False, script_mode=mode)
        ):
            meta_lines.append(ln_no)

        if _RE_RAW_URL.search(ln) or _RE_RAW_ASCII_ARROW.search(ln):
            raw_symbol_lines.append(ln_no)

        # Separate optional speaker prefix in multi mode for line-body checks
        body = ln
        if mode == "multi":
            spk_p, spk_body = _parse_speaker_prefix(ln)
            if spk_p is not None:
                body = spk_body

        # Parenthetical stage directions `(웃음)` / `(한숨)` that TTS reads aloud
        for pm in _RE_PAREN_DIRECTIVE.finditer(body):
            if _is_parenthetical_stage_direction(pm.group(1)):
                paren_stage_hits.append((ln_no, pm.group(0)))

        # Asterisk action descriptions `*고개를 끄덕이며*` and spaced `* 고개를 끄덕이며 *`
        body_no_bold = _RE_MD_BOLD_CLEAN.sub("", _RE_MD_BOLD_ITALIC_CLEAN.sub("", body))
        seen_ast_spans: set[tuple[int, int]] = set()
        for am in _RE_ASTERISK_ACTION.finditer(body_no_bold):
            if _HANGUL_PRESENT_RE.search(am.group(1)) or _RE_JP_KANA_SEQ.search(am.group(1)):
                seen_ast_spans.add((am.start(), am.end()))
                asterisk_hits.append((ln_no, am.group(0)))
        for am in _RE_SPACED_ASTERISK_ACTION.finditer(body_no_bold):
            if (am.start(), am.end()) not in seen_ast_spans and _is_spaced_asterisk_stage_action(am.group(1)):
                asterisk_hits.append((ln_no, am.group(0)))

        # Count whisper cues
        for bm in _ANY_BRACKET_DIRECTIVE_RE.finditer(body):
            if canonicalize_acting_tag(bm.group(0)) == "whisper":
                whisper_count += 1
        whisper_count += len(re.findall(r"<whisper\b", body, re.IGNORECASE))

        # Check empty spoken body (tags only)
        spoken_body, _cues = parse_inline_acting_tags(body)
        if ("[" in body or "<" in body) and not spoken_body:
            empty_spoken_lines.append(ln_no)

        # Dry study-note nominalized endings (~함. / ~임. / ~됨.)
        if lang == "ko" and spoken_body and _RE_KO_DRY_NOTE_END.search(spoken_body):
            dry_note_lines.append(ln_no)

        # Strong transient tag bleeding across long span (>55 chars) or multiple sentences without reset
        if "[" in body:
            b_matches = [
                m for m in _ANY_BRACKET_DIRECTIVE_RE.finditer(body)
                if not _CITATION_LIKE_BRACKET_RE.match(m.group(0)[1:-1].strip())
            ]
            for idx_m, m_b in enumerate(b_matches):
                tok = m_b.group(0)
                if not is_transient_strong_acting_tag(tok):
                    continue
                next_idx = idx_m + 1
                while next_idx < len(b_matches) and b_matches[next_idx].group(0).strip().lower() in DRAMA3_NONVERBAL_TAG_SET:
                    next_idx += 1
                seg_end = b_matches[next_idx].start() if next_idx < len(b_matches) else len(body)
                seg_after = body[m_b.end() : seg_end].strip()
                seg_spoken = strip_acting_tags_for_display_stats(seg_after)
                if len(seg_spoken) > 55 or (_find_first_sentence_boundary(seg_after) > 0 and len(seg_spoken) > 36):
                    strong_bleed_lines.append((ln_no, f"{tok} 뒤 {len(seg_spoken)}자 연속"))
                    break

    if md_artifact_lines:
        ln_hint = ", ".join(f"{n}번" for n in md_artifact_lines[:4])
        _add(
            "tts_artifact",
            "error",
            f"마크다운 기호(`**`, `###`, `-`, 코드블록 등)가 남아 있습니다 ({ln_hint} 줄).",
            line_number=md_artifact_lines[0],
            snippet=lines[md_artifact_lines[0] - 1],
        )
    if meta_lines:
        ln_hint = ", ".join(f"{n}번" for n in meta_lines[:4])
        _add(
            "tts_artifact",
            "error",
            f"AI 안내·후속 질문 문구 또는 구분선 메타 텍스트가 포함되어 있습니다 ({ln_hint} 줄).",
            line_number=meta_lines[0],
            snippet=lines[meta_lines[0] - 1],
        )
    if paren_stage_hits:
        sample_tags = ", ".join(dict.fromkeys(tok for _, tok in paren_stage_hits[:4]))
        _add(
            "tts_artifact",
            "error",
            f"TTS가 소리 내어 읽을 수 있는 소괄호 지문이 있습니다: {sample_tags} (대괄호 `[...]` 지문으로 변환 또는 제거 필요).",
            line_number=paren_stage_hits[0][0],
            snippet=lines[paren_stage_hits[0][0] - 1],
        )
    if asterisk_hits:
        sample_ast = ", ".join(dict.fromkeys(tok for _, tok in asterisk_hits[:4]))
        _add(
            "tts_artifact",
            "error",
            f"별표 동작 묘사({sample_ast})가 포함되어 있어 TTS가 그대로 읽을 수 있습니다.",
            line_number=asterisk_hits[0][0],
            snippet=lines[asterisk_hits[0][0] - 1],
        )
    if raw_symbol_lines:
        ln_hint = ", ".join(f"{n}번" for n in raw_symbol_lines[:3])
        _add(
            "tts_artifact",
            "warning",
            f"낭독하기 어색한 기호(`-->`, `=>`) 또는 URL이 남아 있습니다 ({ln_hint} 줄).",
            line_number=raw_symbol_lines[0],
            snippet=lines[raw_symbol_lines[0] - 1],
        )
    if empty_spoken_lines:
        ln_hint = ", ".join(f"{n}번" for n in empty_spoken_lines[:4])
        _add(
            "tag_scope",
            "warning",
            f"연기 태그만 있고 실제 읽을 대사가 비어 있는 줄이 있습니다 ({ln_hint} 줄).",
            line_number=empty_spoken_lines[0],
            snippet=lines[empty_spoken_lines[0] - 1],
        )
    if strong_bleed_lines:
        sample_b = "; ".join(f"{ln_n}번 줄({desc})" for ln_n, desc in strong_bleed_lines[:3])
        _add(
            "tag_scope",
            "warning",
            f"강한 순간 감정 태그가 긴 설명 구간까지 이어집니다: {sample_b} (`{TONE_RETURN_TAG}` 또는 구간 태그로 범위 제한 필요).",
            line_number=strong_bleed_lines[0][0],
            snippet=lines[strong_bleed_lines[0][0] - 1],
        )
    if whisper_count >= 3 and (whisper_count >= 4 or whisper_count >= max(3, int(len(non_empty_lines) * 0.25))):
        _add(
            "whisper_overuse",
            "warning",
            f"속삭임 태그(`[속삭이며]`/`<whisper>`)가 {whisper_count}회 과다 사용되었습니다 (일반 설명 구간은 평소 톤으로 교정 권장).",
        )
    if dry_note_lines:
        ln_hint = ", ".join(f"{n}번" for n in dry_note_lines[:4])
        _add(
            "register_drift",
            "warning",
            f"요약 노트식 문어체 종결(`~함.`, `~임.`, `~됨.`)이 구어체로 각색되지 않고 남아 있습니다 ({ln_hint} 줄).",
            line_number=dry_note_lines[0],
            snippet=lines[dry_note_lines[0] - 1],
        )

    # 4. Multi-character speaker & cast validation
    cast_list = [dict(c) for c in (cast or ()) if isinstance(c, dict)]
    if mode == "multi":
        md_spk_lines = [i for i, ln in enumerate(lines, start=1) if _RE_MARKDOWN_SPEAKER_LINE.match(ln)]
        if md_spk_lines:
            _add(
                "speaker_format",
                "error",
                f"화자명에 마크다운 볼드(`**캐릭터**:`)가 붙어 있습니다 ({md_spk_lines[0]}번 줄 등).",
                line_number=md_spk_lines[0],
                snippet=lines[md_spk_lines[0] - 1],
            )
        match_pool: list[dict[str, Any]] = []
        seen_pool_ids: set[str] = set()
        for c in cast_list + _iter_character_dicts(characters):
            cid = str(c.get("id") or "").strip()
            if cid and cid.lower() not in seen_pool_ids:
                seen_pool_ids.add(cid.lower())
                match_pool.append(c)

        parsed_mc = parse_multicharacter_script(raw, characters=match_pool)
        missing_spk_lines: list[tuple[int, str]] = []
        seen_first_non_empty = False
        prev_was_blank = True
        for ln_i, raw_l in enumerate(lines, start=1):
            st_l = raw_l.strip()
            if not st_l:
                prev_was_blank = True
                continue
            spk_here, _body_here = _parse_speaker_prefix(st_l)
            if spk_here is None and bool(strip_acting_tags_for_display_stats(st_l)):
                if (not seen_first_non_empty) or prev_was_blank:
                    missing_spk_lines.append((ln_i, st_l))
            seen_first_non_empty = True
            prev_was_blank = False
        for t in parsed_mc.turns:
            if not str(t.speaker_label or "").strip() and bool(strip_acting_tags_for_display_stats(t.text)):
                if all(ln_i != t.line_number for ln_i, _ in missing_spk_lines):
                    missing_spk_lines.append((t.line_number, t.text))
        if missing_spk_lines:
            missing_spk_lines.sort(key=lambda x: x[0])
            ln_hint = ", ".join(f"{ln_i}번" for ln_i, _ in missing_spk_lines[:4])
            _add(
                "speaker_format",
                "error",
                f"화자 표기(`캐릭터명: 대사`)가 누락된 줄이 {len(missing_spk_lines)}곳 있습니다 ({ln_hint} 줄).",
                line_number=missing_spk_lines[0][0],
                snippet=missing_spk_lines[0][1],
            )
        if not parsed_mc.speakers:
            _add(
                "speaker_format",
                "error",
                "다중 캐릭터 모드이지만 `캐릭터명: 대사` 형식의 화자 줄이 하나도 감지되지 않았습니다.",
            )
        elif cast_list:
            allowed_ids = {str(c.get("id") or "").strip().lower(): c for c in cast_list if str(c.get("id") or "").strip()}
            allowed_labels = _resolve_cast_speaker_labels(cast_list, reply_lang=lang)
            disallowed_speakers: list[str] = []
            for spk in parsed_mc.speakers:
                cid = parsed_mc.speaker_to_char_id.get(spk)
                if not cid or cid.lower() not in allowed_ids:
                    disallowed_speakers.append(spk)
            if disallowed_speakers:
                _add(
                    "speaker_format",
                    "error",
                    f"선택한 출연진({', '.join(allowed_labels)})에 없는 화자가 포함되어 있습니다: {', '.join(disallowed_speakers[:5])}.",
                )
            if len(parsed_mc.turns) >= 6:
                spoken_cids = {str(t.char_id or "").strip().lower() for t in parsed_mc.turns if t.char_id}
                silent_names = [
                    lbl for c, lbl in zip(cast_list, allowed_labels)
                    if str(c.get("id") or "").strip().lower() not in spoken_cids
                ]
                if silent_names:
                    _add(
                        "speaker_format",
                        "warning",
                        f"출연진 중 대사가 한 줄도 없는 캐릭터가 있습니다: {', '.join(silent_names)}.",
                    )
        elif parsed_mc.unmatched_speakers:
            _add(
                "speaker_format",
                "error",
                f"블루 아카이브 캐릭터와 자동 매핑되지 않는 화자가 있습니다: {', '.join(parsed_mc.unmatched_speakers[:5])}.",
            )

        # Per-speaker Korean polarity drift check in multi-character mode
        if lang == "ko" and cast_list:
            cast_by_id = {str(c.get("id") or "").strip().lower(): c for c in cast_list if str(c.get("id") or "").strip()}
            drift_by_speaker: dict[str, tuple[str, int, str]] = {}
            for turn in parsed_mc.turns:
                cid_low = str(turn.char_id or "").strip().lower()
                c_obj = cast_by_id.get(cid_low)
                if c_obj is None:
                    continue
                ko_prof = extract_ko_speech_profile(c_obj)
                pol = str(ko_prof.get("polarity") or "mixed")
                t_spoken = strip_acting_tags_for_display_stats(turn.text)
                hits = _detect_ko_polarity_drift_sentences(t_spoken, pol)
                if hits and turn.speaker_label not in drift_by_speaker:
                    drift_by_speaker[turn.speaker_label] = (pol, turn.line_number, hits[0])
            for spk_nm, (pol, ln_n, snip) in drift_by_speaker.items():
                pol_desc = (
                    "반말 고정 캐릭터인데 해요체/합쇼체가 섞임"
                    if pol == "banmal"
                    else ("존댓말 캐릭터인데 문어체·반말이 섞임" if pol == "jondaetmal" else "하오체에서 현대 어미로 이탈")
                )
                _add(
                    "register_drift",
                    "warning",
                    f"{ln_n}번 줄 화자 '{spk_nm}': {pol_desc} (`{snip}`).",
                    line_number=ln_n,
                    snippet=snip,
                )
    else:
        # Single-character Korean polarity drift check
        if lang == "ko" and isinstance(char_data, dict) and char_data:
            ko_prof = extract_ko_speech_profile(char_data)
            pol = str(ko_prof.get("polarity") or "mixed")
            all_spoken = strip_acting_tags_for_display_stats(raw)
            hits = _detect_ko_polarity_drift_sentences(all_spoken, pol)
            if hits:
                c_name = str(char_data.get("name_kr") or char_data.get("id") or "캐릭터").strip()
                if pol == "banmal":
                    msg = f"'{c_name}' 캐릭터는 반말 기준인데 해요체/합쇼체 문장이 섞여 있습니다 (예: `{hits[0]}`)."
                elif pol == "jondaetmal":
                    msg = f"'{c_name}' 캐릭터는 존댓말 기준인데 문어체·반말 문장이 섞여 있습니다 (예: `{hits[0]}`)."
                else:
                    msg = f"'{c_name}' 캐릭터는 하오체 기준인데 현대 어미가 섞여 있습니다 (예: `{hits[0]}`)."
                _add("register_drift", "warning", msg, snippet=hits[0])

    # 5. Language purity check
    if mode == "multi":
        spoken_for_lang = "\n".join(
            strip_acting_tags_for_display_stats(_parse_speaker_prefix(ln)[1]) for ln in non_empty_lines
        )
    else:
        spoken_for_lang = strip_acting_tags_for_display_stats(raw)

    if lang == "ko":
        jp_hits = [m.group(0) for m in _RE_JP_KANA_SEQ.finditer(spoken_for_lang) if m.group(0) not in orig_clean]
        if jp_hits:
            sample_jp = ", ".join(dict.fromkeys(jp_hits[:4]))
            _add("language_mix", "error", f"한국어 대본인데 원문에 없던 일본어 가나 표기가 섞여 있습니다: {sample_jp}.")
    else:
        ko_hits = [m.group(0) for m in _RE_KO_HANGUL_SEQ.finditer(spoken_for_lang)]
        if ko_hits:
            sample_ko = ", ".join(dict.fromkeys(ko_hits[:4]))
            _add("language_mix", "error", f"일본어 대본인데 대괄호 태그 바깥에 한국어 대사가 섞여 있습니다: {sample_ko}.")

    # 6. Mid-script duplicate greeting check (section boundary glitch)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
    if len(paragraphs) >= 3:
        for p_idx, para in enumerate(paragraphs[1:], start=2):
            if _RE_MID_GREETING.search(para):
                _add(
                    "tts_artifact",
                    "warning",
                    f"{p_idx}번째 문단 중간에 첫인사('안녕하세요/어서 오세요 선생님')가 중복 등장합니다.",
                    snippet=para,
                )
                break

    # 7. Abrupt end-of-script truncation check (aligned with is_abruptly_truncated_script + empty speaker turn)
    if non_empty_lines:
        last_ln = non_empty_lines[-1]
        last_spk, last_body = (_parse_speaker_prefix(last_ln) if mode == "multi" else (None, last_ln))
        last_spoken = strip_acting_tags_for_display_stats(last_body)
        is_trunc = is_abruptly_truncated_script(raw, script_mode=mode) or (
            len(last_spoken) >= 12 and not _RE_NATURAL_END_CHAR.search(last_spoken)
        )
        if is_trunc:
            _add(
                "truncation",
                "error",
                "대본 마지막 문장이 자연스럽게 끝나지 않고 중간에 잘린 것처럼 보입니다.",
                line_number=len(lines),
                snippet=last_spoken or last_ln,
            )

    # 8. Original-vs-adapted cross-checks (when original backup is provided)
    if orig_clean:
        adapted_spoken_all = spoken_for_lang.strip()
        orig_content_only = _strip_exam_source_metadata_for_checks(orig_clean).strip() or orig_clean
        if len(orig_content_only) >= 120:
            ratio = len(adapted_spoken_all) / max(1, len(orig_content_only))
            if eff_retention == "preserve_all" and ratio < 0.55:
                _add(
                    "info_omission",
                    "error",
                    f"원문({len(orig_content_only):,}자) 대비 각색 대본({len(adapted_spoken_all):,}자, {ratio * 100:.0f}%)이 지나치게 짧아 내용 누락이 의심됩니다.",
                )
            elif eff_retention == "keep_core" and len(orig_content_only) >= 180 and ratio < 0.52:
                _add(
                    "info_omission",
                    "warning",
                    f"원문({len(orig_content_only):,}자) 대비 각색 대본({len(adapted_spoken_all):,}자, {ratio * 100:.0f}%)이 과도하게 축약되어 해설·근거·예시 누락이 의심됩니다.",
                )

        orig_nums = _extract_significant_numeric_tokens(orig_clean)
        if orig_nums:
            # M1 fix: Strip whitespace too so spaced law citations (`민법 제 12 조`) match `제12조` cleanly!
            adapted_norm_digits = re.sub(r"\s+", "", adapted_spoken_all).replace(",", "")
            missing_nums: list[str] = []
            for tok in orig_nums:
                norm_tok = re.sub(r"\s+", "", tok).replace(",", "")
                core_digits = norm_tok.rstrip("년%")
                if norm_tok not in adapted_norm_digits and core_digits not in adapted_norm_digits:
                    missing_nums.append(tok)
            if missing_nums:
                sev = "error" if (eff_retention == "preserve_all" and len(missing_nums) >= 2) else "warning"
                _add(
                    "info_omission",
                    sev,
                    f"원문의 주요 수치·조항({', '.join(missing_nums[:6])})이 각색 대본에서 누락되었거나 변경되었을 수 있습니다.",
                )

        if lang == "ko":
            expl_terms = _extract_explanation_key_terms(orig_clean)
            if len(expl_terms) >= 3:
                adapted_compact_ko = re.sub(r"\s+", "", adapted_spoken_all)
                missing_terms = [t for t in expl_terms if t not in adapted_compact_ko]
                if len(missing_terms) >= 3 and (len(missing_terms) / len(expl_terms)) >= 0.45:
                    _add(
                        "info_omission",
                        "warning",
                        f"원문 해설의 핵심 용어·근거({', '.join(missing_terms[:6])})가 각색 대본에서 누락되었거나 과도하게 생략되었을 수 있습니다.",
                    )

        orig_ox = [
            (
                m.group(1)
                or ("O" if m.group(2) == "マル" else "X" if m.group(2) == "バツ" else "")
                or m.group(3)
                or ""
            )
            .upper()
            .replace("○", "O")
            .replace("×", "X")
            for m in _RE_EXPLICIT_OX_ANSWER.finditer(orig_clean)
        ]
        if orig_ox:
            adapted_ox = [
                (
                    m.group(1)
                    or m.group(2)
                    or ("O" if m.group(3) == "동그라미" else "X" if m.group(3) == "엑스" else "")
                    or m.group(4)
                    or ("O" if (m.group(5) or m.group(6)) == "マル" else "X" if (m.group(5) or m.group(6)) == "バツ" else "")
                )
                .upper()
                .replace("○", "O")
                .replace("×", "X")
                for m in _RE_ADAPTED_OX_MENTION.finditer(adapted_spoken_all)
            ]
            if len(adapted_ox) < len(orig_ox):
                _add(
                    "info_omission",
                    "warning",
                    f"원문에 O/X 정답 표기가 {len(orig_ox)}개 있으나 각색 대본에서는 {len(adapted_ox)}개만 확인됩니다 (정답 누락·오답 여부 대조 필요).",
                )

    return issues


def apply_deterministic_script_fixes(
    text: str,
    *,
    script_mode: str = "single",
    target_engine: str = "auto",
    strip_edge_chatter: bool = True,
) -> str:
    """
    Apply strictly safe, deterministic mechanical repairs without altering spoken meaning:
      - Unwrap code fences, markdown headings/bold/bullets, AI meta prefixes
      - Normalize `**화자**: 대사` -> `화자: 대사`
      - Convert unambiguous parenthetical acting directions `(웃음)` / `(한숨)` -> `[웃으며]` / `[한숨]`
      - Enforce strong transient acting-tag scope guard (`[평소 톤으로]` / paired Drama 3 tags)
      - Sanitize Drama 3 angle/bracket syntax when `target_engine == "colab_drama3"`, or strip
        stray Drama 3 XML wrappers while preserving spoken words on non-Drama 3 engines
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""

    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    is_drama3 = _should_preserve_drama3_tags(target_engine, raw)

    # Unwrap delimiters, code fence, AI preambles/follow-up questions (C6: preserve `#` heading text in single mode!)
    work = _clean_adapted_section_output(
        raw,
        script_mode=mode,
        drop_standalone_headings=(mode == "multi"),
        strip_edge_chatter=strip_edge_chatter,
        target_engine=("colab_drama3" if is_drama3 else target_engine),
    )

    # Normalize lines
    repaired_lines: list[str] = []
    for raw_ln in work.split("\n"):
        ln = raw_ln.strip()
        if not ln:
            repaired_lines.append("")
            continue
        # A-P0-1 fix: Ensure `***bold-italic***` is unwrapped before `**bold**` and handle spaced
        # stage actions (`* 고개를 끄덕이며 * 안녕하세요.`) BEFORE the leading bullet strip!
        ln = _RE_MD_BOLD_ITALIC_CLEAN.sub(r"\1", ln)
        ln = _RE_MD_BOLD_CLEAN.sub(r"\1", ln)

        def _replace_spaced_ast(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if not _is_spaced_asterisk_stage_action(inner):
                return m.group(0)
            cue = canonicalize_acting_tag(inner)
            if cue and cue in CANONICAL_CUE_TO_KO_TAG:
                return CANONICAL_CUE_TO_KO_TAG[cue]
            return f"[{inner}]" if (is_drama3 and len(inner) <= 24) else ""

        ln = _RE_SPACED_ASTERISK_ACTION.sub(_replace_spaced_ast, ln).strip()
        if not ln:
            continue
        # Remove leading markdown bullet
        ln = re.sub(r"^[-*•]\s+", "", ln).strip()
        # Normalize markdown-bold speaker prefix
        ln = _RE_MARKDOWN_SPEAKER_LINE.sub(r"\1: ", ln)

        # Convert clear parenthetical stage directions `(웃음)` -> `[웃으며]` (or drop if non-mapped)
        def _replace_paren(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if not _is_parenthetical_stage_direction(inner):
                return m.group(0)
            cue = canonicalize_acting_tag(inner)
            if cue and cue in CANONICAL_CUE_TO_KO_TAG:
                return CANONICAL_CUE_TO_KO_TAG[cue]
            return f"[{inner}]" if is_drama3 else ""

        ln = _RE_PAREN_DIRECTIVE.sub(_replace_paren, ln)

        # Convert asterisk action descriptions `*웃으며*` safely
        def _replace_ast(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if not (_HANGUL_PRESENT_RE.search(inner) or _RE_JP_KANA_SEQ.search(inner)):
                return m.group(0)
            cue = canonicalize_acting_tag(inner)
            if cue and cue in CANONICAL_CUE_TO_KO_TAG:
                return CANONICAL_CUE_TO_KO_TAG[cue]
            return f"[{inner}]" if (is_drama3 and len(inner) <= 24) else ""

        ln = _RE_ASTERISK_ACTION.sub(_replace_ast, ln)

        # Sanitize angle/bracket tags per engine
        if is_drama3:
            if mode == "multi":
                spk_p, spk_body = _parse_speaker_prefix(ln)
                if spk_p is not None:
                    san_body = sanitize_drama3_acting_text(spk_body)
                    ln = f"{spk_p}: {san_body}".strip() if san_body else f"{spk_p}:"
                else:
                    ln = sanitize_drama3_acting_text(ln)
            else:
                ln = sanitize_drama3_acting_text(ln)
        else:
            if "<" in ln:
                is_auto_eng = str(target_engine or "auto").strip().lower() in ("", "auto")
                ln = _strip_non_drama3_angle_tags_on_line(ln, preserve_auto_cues=is_auto_eng)
            ln = _sanitize_drama3_brackets_on_line(ln)

        ln = _MULTI_HORIZ_SPACE_RE.sub(" ", ln)
        ln = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", ln).strip()
        repaired_lines.append(ln)

    joined = "\n".join(repaired_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return enforce_acting_tag_scope_guard(
        joined,
        target_engine=("colab_drama3" if is_drama3 else target_engine),
        script_mode=mode,
    )


@dataclass
class ScriptBlock:
    """Typed atomic unit inside a verification window for `@@B01@@` red-pen block-patch editing."""

    block_id: str
    text: str
    sep_before: str = ""
    speaker: str = ""


_RE_VERIFY_PATCH_START_HDR = re.compile(r"^\s*===+\s*(?:수정\s*)?패치(?:\s*시작)?\s*===+\s*$", re.MULTILINE)
_RE_VERIFY_PATCH_END_HDR = re.compile(r"^\s*===+\s*(?:패치|수정)\s*끝\s*===+\s*$", re.MULTILINE)
_RE_PATCH_DIRECTIVE_ANY = re.compile(
    r"^\s*(?:[*_`]\s*)*@@\s*(?:REPLACE|INSERT_AFTER|DELETE|NO_CHANGES)(?:\s+B\d{1,3})?\s*@@(?:\s*[*_`])*\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_RE_PATCH_REPLACE_OPEN = re.compile(r"^\s*@@\s*REPLACE\s+(B\d{1,3})\s*@@\s*$", re.IGNORECASE)
_RE_PATCH_INSERT_OPEN = re.compile(r"^\s*@@\s*INSERT_AFTER\s+(B\d{1,3})\s*@@\s*$", re.IGNORECASE)
_RE_PATCH_DELETE_OP = re.compile(r"^\s*@@\s*DELETE\s+(B\d{1,3})\s*@@\s*$", re.IGNORECASE)
_RE_PATCH_END_OP = re.compile(r"^\s*@@\s*END\s*@@\s*$", re.IGNORECASE)
_RE_PATCH_NO_CHANGES_OP = re.compile(r"^\s*@@\s*NO_CHANGES\s*@@\s*$", re.IGNORECASE)
_RE_PATCH_MARKER_LEAK = re.compile(
    r"@@\s*(?:B\d+|SCENE_BREAK|(?:REPLACE|INSERT(?:_AFTER)?|DELETE|END|NO_CHANGES)(?:\s*B\d+)?)\s*@@",
    re.IGNORECASE,
)
_RE_LEXICAL_ANCHOR_TOKEN = re.compile(
    r"(?:제\s*\d+\s*조|\d{4}\s*년|\d+(?:[.,]\d+)?\s*(?:%|퍼센트|원|명|배|개|일|개월)|"
    r"[\uac00-\ud7a3]{2,}|[\u4e00-\u9fff]{2,}|[\u30a0-\u30ff]{2,}|[\u3040-\u309f]{3,}|[A-Za-z][A-Za-z0-9_-]{1,})"
)
_LEXICAL_STOPWORDS = frozenset(
    {
        "선생님", "그리고", "하지만", "그래서", "그런데", "때문에", "경우에는", "것입니다",
        "입니다", "합니다", "됩니다", "있습니다", "없습니다", "그렇다면", "여기서는",
        "이제", "바로", "정말", "아주", "매우", "조금", "다시", "함께", "먼저", "다음",
        "문제", "해설", "정답", "설명", "부분", "내용", "핵심", "중요", "기억", "이해",
        "先生", "そして", "しかし", "ところ",
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "not", "but", "you", "your", "can", "will", "into", "about",
    }
)


def _normalize_patch_directive_line(raw_line: str) -> str:
    """Strip stacked markdown bold/italic/underline/backtick wrappers around a patch directive line."""
    s = str(raw_line or "").strip()
    while s:
        if len(s) >= 4 and ((s.startswith("**") and s.endswith("**")) or (s.startswith("__") and s.endswith("__"))):
            s = s[2:-2].strip()
        elif len(s) >= 2 and ((s.startswith("`") and s.endswith("`")) or (s.startswith("*") and s.endswith("*"))):
            s = s[1:-1].strip()
        else:
            break
    return s


def _canonicalize_block_id(raw_bid: str) -> str:
    """Normalize block IDs (`b1` / `B1` / `B01` / `B100`) to canonical zero-padded `B01`..`B999`."""
    s = str(raw_bid or "").strip().upper()
    m = re.match(r"^B(\d{1,3})$", s)
    if not m:
        return s
    return f"B{int(m.group(1)):02d}"


def _extract_lexical_anchors(text: str) -> set[str]:
    clean = strip_acting_tags_for_display_stats(str(text or ""))
    out: set[str] = set()
    for m in _RE_LEXICAL_ANCHOR_TOKEN.finditer(clean):
        tok = re.sub(r"\s+", "", m.group(0))
        if tok.isascii():
            tok = tok.lower()
        if len(tok) < 2 or tok in _LEXICAL_STOPWORDS:
            continue
        out.add(tok)
    return out


def _trigram_jaccard_ratio(text_a: str, text_b: str) -> float:
    a = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(str(text_a or "")))
    b = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(str(text_b or "")))
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 4 or len(b) < 4:
        sa, sb = set(a), set(b)
    else:
        sa = {a[i : i + 3] for i in range(0, len(a) - 2)}
        sb = {b[i : i + 3] for i in range(0, len(b) - 2)}
    union_n = len(sa | sb)
    return (len(sa & sb) / float(union_n)) if union_n > 0 else 0.0


def _trigram_overlap_ratio(text_a: str, text_b: str) -> float:
    a = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(str(text_a or "")))
    b = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(str(text_b or "")))
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 4 or len(b) < 4:
        sa, sb = set(a), set(b)
    else:
        sa = {a[i : i + 3] for i in range(0, len(a) - 2)}
        sb = {b[i : i + 3] for i in range(0, len(b) - 2)}
    inter = len(sa & sb)
    denom = min(len(sa), len(sb))
    return (inter / float(denom)) if denom > 0 else 0.0


def _split_multichar_script_for_verification(
    adapted_text: str,
    *,
    target_chars: int = 2000,
    max_chars: int = 2500,
    max_blocks: int = 22,
) -> list[str]:
    """
    Turn-aware sectioning for multi-character verification windows:
    preserves `\\n` between adjacent speaker turns and `\\n\\n` at scene breaks,
    grouping logical speaker turns up to `max_chars` and `max_blocks` turns.
    """
    norm = str(adapted_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        return []
    blocks = _build_verification_blocks(norm, script_mode="multi")
    if not blocks:
        return [norm]
    if len(norm) <= max_chars and len(blocks) <= max_blocks:
        return [norm]

    sections: list[str] = []
    cur: list[ScriptBlock] = []
    cur_len = 0
    for blk in blocks:
        sep_len = len(blk.sep_before) if cur else 0
        next_len = cur_len + sep_len + len(blk.text)
        # Prefer flushing at scene breaks once past target_chars, or force flush at max_chars / max_blocks
        should_flush = False
        if cur:
            if len(cur) >= max_blocks or next_len > max_chars:
                should_flush = True
            elif blk.sep_before == "\n\n" and cur_len >= target_chars:
                should_flush = True
        if should_flush:
            sections.append(_reassemble_blocks(cur))
            cur = [ScriptBlock(block_id=blk.block_id, text=blk.text, sep_before="", speaker=blk.speaker)]
            cur_len = len(blk.text)
        else:
            eff_sep = blk.sep_before if cur else ""
            cur.append(ScriptBlock(block_id=blk.block_id, text=blk.text, sep_before=eff_sep, speaker=blk.speaker))
            cur_len += len(eff_sep) + len(blk.text)
    if cur:
        sections.append(_reassemble_blocks(cur))
    return [s for s in sections if s.strip()]


def _build_verification_blocks(
    section_text: str,
    *,
    script_mode: str = "single",
    single_block_max_chars: int = 380,
) -> list[ScriptBlock]:
    """
    Build typed `ScriptBlock` entries (`B01`, `B02`, ...) from one verification window.
      - `multi`: 1 block = 1 logical speaker turn (`\\n` between turns, `\\n\\n` at scene breaks).
      - `single`: 1 block = 1 paragraph (`\\n\\n`), sub-splitting paragraphs > `single_block_max_chars`
        at sentence boundaries (`sep_before=" "`) so surgical patches stay tiny.
    """
    norm = str(section_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        return []
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    raw_blocks: list[tuple[str, str, str]] = []  # (text, sep_before, speaker)

    if mode == "multi":
        pending_scene_break = False
        for raw_ln in norm.split("\n"):
            ln = raw_ln.strip()
            if not ln:
                if raw_blocks:
                    pending_scene_break = True
                continue
            spk, _body = _parse_speaker_prefix(ln)
            if spk is not None:
                sep = "" if not raw_blocks else ("\n\n" if pending_scene_break else "\n")
                raw_blocks.append((ln, sep, spk.strip()))
                pending_scene_break = False
            else:
                if raw_blocks and not pending_scene_break:
                    prev_txt, prev_sep, prev_spk = raw_blocks[-1]
                    raw_blocks[-1] = (f"{prev_txt}\n{ln}", prev_sep, prev_spk)
                else:
                    sep = "" if not raw_blocks else ("\n\n" if pending_scene_break else "\n")
                    raw_blocks.append((ln, sep, ""))
                    pending_scene_break = False
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", norm) if p.strip()]
        for p_idx, para in enumerate(paras):
            first_sep = "" if p_idx == 0 else "\n\n"
            if len(para) <= single_block_max_chars:
                raw_blocks.append((para, first_sep, ""))
                continue
            # Sub-split long single paragraph at newline or sentence boundaries
            if "\n" in para:
                lines_p = [ln.strip() for ln in para.split("\n") if ln.strip()]
                acc = ""
                first_piece = True
                for ln in lines_p:
                    if acc and len(acc) + 1 + len(ln) > single_block_max_chars:
                        raw_blocks.append((acc, first_sep if first_piece else "\n", ""))
                        first_piece = False
                        acc = ln
                    else:
                        acc = f"{acc}\n{ln}" if acc else ln
                if acc:
                    raw_blocks.append((acc, first_sep if first_piece else "\n", ""))
            else:
                # A-P1-6 fix: Use `_SENTENCE_SPLIT_BOUNDARY_RE` so spaceless Japanese (`。！？`) splits cleanly
                # and preserves exact `""` vs `" "` separator between blocks!
                sents_with_sep: list[tuple[str, str]] = []
                pos_s = 0
                prev_sep = ""
                for m_sp in _SENTENCE_SPLIT_BOUNDARY_RE.finditer(para):
                    seg = para[pos_s : m_sp.start()].strip()
                    if seg:
                        sents_with_sep.append((seg, prev_sep))
                        prev_sep = " " if m_sp.group(0) else ""
                    pos_s = m_sp.end()
                tail_seg = para[pos_s:].strip()
                if tail_seg:
                    sents_with_sep.append((tail_seg, prev_sep))
                if len(sents_with_sep) <= 1:
                    raw_blocks.append((para, first_sep, ""))
                else:
                    acc = ""
                    acc_sep = first_sep
                    first_piece = True
                    for s_txt, s_sep in sents_with_sep:
                        join_sep = s_sep if acc else ""
                        if acc and len(acc) + len(join_sep) + len(s_txt) > single_block_max_chars:
                            raw_blocks.append((acc, acc_sep, ""))
                            first_piece = False
                            acc = s_txt
                            acc_sep = s_sep
                        else:
                            acc = f"{acc}{join_sep}{s_txt}" if acc else s_txt
                            if first_piece:
                                acc_sep = first_sep
                    if acc:
                        raw_blocks.append((acc, acc_sep, ""))

    return [
        ScriptBlock(
            block_id=f"B{idx:02d}",
            text=txt,
            sep_before=("" if idx == 1 else sep),
            speaker=spk,
        )
        for idx, (txt, sep, spk) in enumerate(raw_blocks, start=1)
    ]


def _render_blocks_for_patch_prompt(
    blocks: Sequence[ScriptBlock],
    *,
    encode_browser_word_tags: bool = False,
) -> str:
    """Render numbered `@@B01@@` blocks with explicit `@@SCENE_BREAK@@` markers for the red-pen prompt."""
    lines: list[str] = []
    for idx, blk in enumerate(blocks):
        if idx > 0 and blk.sep_before == "\n\n":
            lines.append("@@SCENE_BREAK@@")
        blk_txt = encode_drama3_word_tags_for_browser(blk.text) if encode_browser_word_tags else blk.text
        lines.append(f"@@{blk.block_id}@@ {blk_txt}")
    return "\n".join(lines)


def _reassemble_blocks(blocks: Sequence[ScriptBlock]) -> str:
    """Reassemble `ScriptBlock` items back into clean script text preserving original separators (including `""` for spaceless CJK)."""
    parts: list[str] = []
    for idx, blk in enumerate(blocks):
        txt = str(blk.text or "").strip()
        if not txt:
            continue
        if parts:
            parts.append(blk.sep_before if blk.sep_before is not None else "\n\n")
        parts.append(txt)
    return "".join(parts).strip()


def _align_original_and_adapted_sections_detailed(
    adapted_text: str,
    original_text: str = "",
    *,
    script_mode: str = "single",
    target_chars: int = 2400,
    max_chars: int = 3000,
) -> list[tuple[str, str, str]]:
    """
    Split `adapted_text` into verification sections and align each section to a lexical-anchored
    `(core_orig, neighbor_ctx, adapt_sec)` triple (fixes C5: `diagnose_adapted_script` runs strictly
    on `core_orig` while `neighbor_ctx` gives read-only boundary context to the LLM).
    """
    norm_adapted = str(adapted_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    norm_orig = str(original_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm_adapted:
        return []

    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    if mode == "multi":
        adapted_secs = _split_multichar_script_for_verification(
            norm_adapted,
            target_chars=target_chars,
            max_chars=max_chars,
            max_blocks=22,
        )
    else:
        if len(norm_adapted) <= max_chars and len(norm_orig) <= max_chars + 600:
            return [(norm_orig, "", norm_adapted)]
        adapted_secs = split_script_into_adaptation_sections(
            norm_adapted,
            target_chars=target_chars,
            max_chars=max_chars,
        )
    if not adapted_secs:
        return []
    if not norm_orig or len(adapted_secs) == 1:
        return [(norm_orig, "", sec) for sec in adapted_secs]

    orig_paras = [p.strip() for p in re.split(r"\n\s*\n+", norm_orig) if p.strip()]
    if len(orig_paras) <= 1:
        orig_secs = split_script_into_adaptation_sections(
            norm_orig,
            target_chars=max(500, int(len(norm_orig) / len(adapted_secs))),
            max_chars=max(800, int((len(norm_orig) / len(adapted_secs)) * 1.4)),
        )
        triples: list[tuple[str, str, str]] = []
        for idx, a_sec in enumerate(adapted_secs):
            o_idx = min(len(orig_secs) - 1, int((idx / max(1, len(adapted_secs))) * len(orig_secs))) if orig_secs else 0
            core_o = orig_secs[o_idx] if orig_secs else ""
            nb_parts: list[str] = []
            if o_idx > 0:
                nb_parts.append(f"[앞 문맥 참고]\n{orig_secs[o_idx - 1][-360:]}")
            if o_idx + 1 < len(orig_secs):
                nb_parts.append(f"[뒤 문맥 참고]\n{orig_secs[o_idx + 1][:360]}")
            triples.append((core_o, "\n\n".join(nb_parts), a_sec))
        return triples

    total_a = sum(len(s) for s in adapted_secs) or 1
    total_o = sum(len(p) for p in orig_paras) or 1

    o_bounds: list[tuple[float, float]] = []
    acc_o = 0
    for p in orig_paras:
        start_r = acc_o / total_o
        acc_o += len(p)
        end_r = acc_o / total_o
        o_bounds.append((start_r, end_r))

    a_bounds: list[tuple[float, float]] = []
    acc_a = 0
    for a_sec in adapted_secs:
        a_start = acc_a / total_a
        acc_a += len(a_sec)
        a_end = acc_a / total_a
        a_bounds.append((a_start, a_end))

    o_anchors = [_extract_lexical_anchors(p) for p in orig_paras]
    a_anchors = [_extract_lexical_anchors(s) for s in adapted_secs]

    # P1-6 fix: Partition `orig_paras` monotonically across `adapted_secs` with disjoint `cuts[0..N]`
    # maximizing lexical anchor overlap + positional proximity prior so no paragraph bleeds across `core_orig`!
    n_secs = len(adapted_secs)
    m_paras = len(orig_paras)

    weights: list[list[float]] = []
    for s_idx in range(n_secs):
        a_s, a_e = a_bounds[s_idx]
        a_mid = (a_s + a_e) / 2.0
        cur_anc = a_anchors[s_idx]
        row: list[float] = []
        for p_idx in range(m_paras):
            o_s, o_e = o_bounds[p_idx]
            o_mid = (o_s + o_e) / 2.0
            ov = len(cur_anc & o_anchors[p_idx]) if (cur_anc and o_anchors[p_idx]) else 0
            pos_prior = max(0.0, 1.0 - abs(o_mid - a_mid)) + (0.35 if (o_e > a_s and o_s < a_e) else 0.0)
            row.append(ov * 3.0 + pos_prior)
        weights.append(row)

    sec_ranges: list[tuple[int, int]] = []
    if m_paras >= n_secs:
        pref: list[list[float]] = []
        for s_idx in range(n_secs):
            pr = [0.0] * (m_paras + 1)
            for p_idx in range(m_paras):
                pr[p_idx + 1] = pr[p_idx] + weights[s_idx][p_idx]
            pref.append(pr)

        # A-P1-5 fix: Exact O(S * P) running prefix-max (`dp[s][k] = pr_s[k] + max_{lo < k}(dp[s-1][lo] - pr_s[lo])`)
        neg_inf = float("-inf")
        dp = [[neg_inf] * (m_paras + 1) for _ in range(n_secs + 1)]
        parent = [[-1] * (m_paras + 1) for _ in range(n_secs + 1)]
        dp[0][0] = 0.0
        for s in range(1, n_secs + 1):
            pr_s = pref[s - 1]
            if s == 1:
                k_max = m_paras if n_secs == 1 else (m_paras - (n_secs - 1))
                for k in range(1, k_max + 1):
                    dp[1][k] = pr_s[k]
                    parent[1][k] = 0
                continue
            if s == n_secs:
                best_prev = neg_inf
                best_lo = s - 1
                for lo in range(s - 1, m_paras):
                    prev_v = dp[s - 1][lo]
                    if prev_v != neg_inf:
                        val_lo = prev_v - pr_s[lo]
                        if val_lo > best_prev:
                            best_prev = val_lo
                            best_lo = lo
                if best_prev != neg_inf:
                    dp[s][m_paras] = pr_s[m_paras] + best_prev
                    parent[s][m_paras] = best_lo
                continue
            k_min = s
            k_max = m_paras - (n_secs - s)
            best_prev = neg_inf
            best_lo = s - 1
            for k in range(k_min, k_max + 1):
                cand_lo = k - 1
                prev_v = dp[s - 1][cand_lo]
                if prev_v != neg_inf:
                    val_lo = prev_v - pr_s[cand_lo]
                    if val_lo > best_prev:
                        best_prev = val_lo
                        best_lo = cand_lo
                if best_prev != neg_inf:
                    dp[s][k] = pr_s[k] + best_prev
                    parent[s][k] = best_lo

        cuts = [0] * (n_secs + 1)
        cuts[n_secs] = m_paras
        cur_k = m_paras
        for s in range(n_secs, 0, -1):
            prev_k = parent[s][cur_k]
            cuts[s - 1] = prev_k if prev_k >= 0 else max(0, cur_k - 1)
            cur_k = cuts[s - 1]
        for s_idx in range(n_secs):
            lo = cuts[s_idx]
            hi = max(lo, cuts[s_idx + 1] - 1)
            sec_ranges.append((lo, hi))
    else:
        # A-P1-5 fix: Monotonic surjective covering DP (`f(0)=0`, `f(N-1)=M-1`, step in `{0, +1}`) so EVERY
        # original paragraph `0..m_paras-1` is guaranteed covered by >=1 section and omitted paragraphs are never dropped!
        neg_inf = float("-inf")
        dp_m = [[neg_inf] * m_paras for _ in range(n_secs)]
        par_m = [[0] * m_paras for _ in range(n_secs)]
        dp_m[0][0] = weights[0][0]
        for s in range(1, n_secs):
            p_lo = max(0, m_paras - (n_secs - s))
            p_hi = min(s, m_paras - 1)
            for p_idx in range(p_lo, p_hi + 1):
                best_prev = dp_m[s - 1][p_idx]
                best_p = p_idx
                if p_idx > 0 and dp_m[s - 1][p_idx - 1] > best_prev:
                    best_prev = dp_m[s - 1][p_idx - 1]
                    best_p = p_idx - 1
                if best_prev != neg_inf:
                    dp_m[s][p_idx] = best_prev + weights[s][p_idx]
                    par_m[s][p_idx] = best_p
        chosen = [0] * n_secs
        chosen[n_secs - 1] = m_paras - 1
        for s in range(n_secs - 1, 0, -1):
            chosen[s - 1] = par_m[s][chosen[s]]
        sec_ranges = [(p_i, p_i) for p_i in chosen]

    aligned: list[tuple[str, str, str]] = []
    for (lo, hi), a_sec in zip(sec_ranges, adapted_secs):
        core_orig = "\n\n".join(orig_paras[lo : hi + 1])
        nb_parts: list[str] = []
        if lo > 0:
            nb_parts.append(f"[앞 구간 원문 참고 (이미 앞 구간에서 다룸 — 중복 추가 금지)]\n{orig_paras[lo - 1]}")
        if hi + 1 < len(orig_paras):
            nb_parts.append(f"[뒤 구간 원문 참고 (뒤 구간에서 다룸 — 미리 당겨 쓰기 금지)]\n{orig_paras[hi + 1]}")
        aligned.append((core_orig, "\n\n".join(nb_parts), a_sec))
    return aligned


def _align_original_and_adapted_sections(
    adapted_text: str,
    original_text: str = "",
    *,
    target_chars: int = 2400,
    max_chars: int = 3000,
) -> list[tuple[str, str]]:
    """Backward-compatible wrapper returning `(core_orig, adapt_sec)` pairs."""
    return [
        (core_orig, adapt_sec)
        for core_orig, _nb_ctx, adapt_sec in _align_original_and_adapted_sections_detailed(
            adapted_text,
            original_text,
            target_chars=target_chars,
            max_chars=max_chars,
        )
    ]


def _build_verification_profile_and_mode_rule(
    *,
    mode: str,
    lang: str,
    variant: str,
    char_data: dict[str, Any] | None,
    cast: Sequence[dict[str, Any]] | None,
    target_engine: str = "auto",
    trait_profile: dict[str, Any] | None = None,
    trait_profiles_by_char: dict[str, Any] | None = None,
) -> tuple[str, str, list[str]]:
    """Shared profile + Layer-3 trait-weight injection for both full-section and red-pen patch verify prompts (fixes C1!)."""
    if mode == "multi":
        cast_list = _validate_multichar_cast(cast or ())
        speaker_labels = _resolve_cast_speaker_labels(cast_list, reply_lang=lang)
        traits_map = trait_profiles_by_char if isinstance(trait_profiles_by_char, dict) else {}
        cast_blocks: list[str] = []
        for idx, (c, lbl) in enumerate(zip(cast_list, speaker_labels), start=1):
            prof = build_character_adaptation_profile(
                c,
                reply_lang=lang,
                persona_variant=variant,
                target_engine=target_engine,
            )
            cid = str(c.get("id") or "").strip()
            c_trait = _lookup_char_trait_profile(traits_map, cid)
            if is_trait_profile_active(c_trait):
                prof = apply_layer3_guard_yield(prof, c_trait, reply_lang=lang)
                l3_block = build_trait_weights_prompt_block(c, c_trait, reply_lang=lang)
                if l3_block:
                    prof = f"{prof}\n\n{l3_block}" if prof else l3_block
            cast_blocks.append(f"### 출연자 {idx} — 허용 화자명: `{lbl}`\n{prof}")
        profile_section = "\n\n".join(cast_blocks)
        allowed_names_str = ", ".join(speaker_labels)
        mode_rule = (
            "【다중 캐릭터 검수 규칙 (필수)】\n"
            f"- 허용된 화자명 목록: {allowed_names_str} (이 목록 외의 제3자·해설자·'선생님:' 화자가 있으면 제거하거나 허용 출연진 대사로 자연스럽게 수정하라).\n"
            "- 모든 대사 줄은 반드시 `화자명: [연기 지문] 대사` 형식을 정확히 지키고, 화자가 빠진 줄을 복구하라.\n"
            "- 각 출연자의 고유 존댓말/반말/하오체·1인칭·호칭·성격 대비(및 활성화된 성격 가중치 뉘앙스)가 섞이거나 지워지지 않았는지 교정하라."
        )
        return profile_section, mode_rule, speaker_labels

    profile_section = build_character_adaptation_profile(
        char_data,
        reply_lang=lang,
        persona_variant=variant,
        target_engine=target_engine,
    )
    if is_trait_profile_active(trait_profile):
        profile_section = apply_layer3_guard_yield(profile_section, trait_profile, reply_lang=lang)
        l3_block = build_trait_weights_prompt_block(char_data, trait_profile, reply_lang=lang)
        if l3_block:
            profile_section = f"{profile_section}\n\n{l3_block}" if profile_section else l3_block
    mode_rule = (
        "【1인 낭독 검수 규칙 (필수)】\n"
        "- 위 캐릭터 프로필의 고유 말투(반말/존댓말/하오체), 1인칭, 선생님 호칭 및 활성화된 성격 가중치 뉘앙스가 끝까지 일관되는지 확인하고 어긋난 문장만 정교하게 고쳐라.\n"
        "- 불필요한 `화자:` 접두어를 붙이지 말고 1인 독백/대화 대본 본문만 출력하라."
    )
    return profile_section, mode_rule, []


def build_script_verification_prompt(
    adapted_section: str,
    *,
    original_section: str = "",
    neighbor_context: str = "",
    script_mode: str = "single",
    char_data: dict[str, Any] | None = None,
    cast: Sequence[dict[str, Any]] | None = None,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    info_retention: str = DEFAULT_INFO_RETENTION,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    explanation_depth: str | None = DEFAULT_EXPLANATION_DEPTH,
    custom_instruction: str = "",
    target_engine: str = "auto",
    trait_profile: dict[str, Any] | None = None,
    trait_profiles_by_char: dict[str, Any] | None = None,
    local_issues: Sequence[ScriptDiagnosticIssue] | None = None,
    section_index: int = 1,
    total_sections: int = 1,
    rolling_context: str = "",
    browser_safe_word_tags: bool = False,
) -> str:
    """
    Build a surgical Gemini QA & error-correction prompt (full-section format) that cross-checks
    an adapted reading script against character profiles, Layer-3 trait weights, target TTS engine
    tag rules, local diagnostic findings, and (when available) the original source text.
    """
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    variant = normalize_persona_variant(persona_variant)
    eff_retention = normalize_info_retention(info_retention)
    eff_style = normalize_dialogue_style(dialogue_style)
    eff_depth = normalize_explanation_depth(explanation_depth)

    profile_section, mode_rule, _speaker_labels = _build_verification_profile_and_mode_rule(
        mode=mode,
        lang=lang,
        variant=variant,
        char_data=char_data,
        cast=cast,
        target_engine=target_engine,
        trait_profile=trait_profile,
        trait_profiles_by_char=trait_profiles_by_char,
    )

    policy_blocks = _build_adaptation_policy_blocks(
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
        char_data=(None if mode == "multi" else char_data),
        persona_variant=variant,
        custom_instruction=custom_instruction,
        is_multichar=(mode == "multi"),
    )
    acting_tag_rule = _build_acting_tag_prompt_rule(
        target_engine=target_engine,
        browser_safe_word_tags=browser_safe_word_tags,
    )

    lang_rule = (
        "출력 대사 언어: 대사는 반드시 100% 자연스러운 일본어 구어체로 유지하고, 대괄호 연기 태그 `[...]`(및 다중 화자명)만 한국어를 유지하라."
        if lang == "ja"
        else "출력 대사 언어: 대사는 반드시 100% 자연스러운 한국어 블루 아카이브 성우 더빙 구어체로 유지하라."
    )

    diag_list = list(local_issues or ())
    if diag_list:
        diag_lines = ["【자동 사전 진단에서 감지된 의심 오류 목록 (반드시 모두 확인·해결)】"]
        for d in diag_list[:15]:
            cat_lbl = _DIAG_CATEGORY_LABELS_KR.get(d.category, d.category)
            sev_mark = "[오류]" if d.severity == "error" else "[주의]"
            diag_lines.append(f"- {sev_mark} [{cat_lbl}] {d.message}")
        diag_block = "\n".join(diag_lines)
    else:
        diag_block = (
            "【자동 사전 진단 결과】\n"
            "- 기계적 형식 오류는 적으나, 원문 대조·정답/수치 정확성·말투 일관성·자연스러운 발음/호흡·오탈자를 정밀 검수하라."
        )

    orig_clean = str(original_section or "").strip()
    nb_clean = str(neighbor_context or "").strip()
    if eff_depth == "active":
        verify_recover_style = "반드시 캐릭터의 자연스럽고 쉬운 구어체 풀이로 복구하라."
        verify_depth_rule = (
            "  3) 이해를 돕기 위해 캐릭터가 덧붙인 직관적 비유·쉬운 부가 설명은 오류가 아니므로 삭제하지 말고 유지하라"
            "(단, 핵심 용어·수치·정답이 왜곡된 경우만 정확히 교정).\n"
        )
        qa_item1 = (
            "1. **정보 정확성·해설 누락 방지**: 원문과 대조해 빠진 핵심 개념·**해설의 근거(이유)·예시**·본문 수치·보기·정답(O/X 포함)이나 "
            "왜곡된 설명을 캐릭터의 쉬운 구어체로 즉시 복구. (기출 출처 표기 생략과 직관적 부가 비유는 유지하되, "
            "'어디서 나온 무슨 문제다' 식 장황한 출처 소개·기계적 전환 반복은 매끄럽게 정리.)\n"
        )
    elif eff_depth == "moderate":
        verify_recover_style = "캐릭터의 자연스러운 구어체로 복구하되 어려운 용어나 핵심 근거만 짧게 보충하라."
        verify_depth_rule = (
            "  3) 어려운 용어나 핵심 근거에 덧붙인 짧은 보충 풀이는 오류가 아니므로 유지하되, "
            "지나치게 장황한 비유나 불필요한 분량 팽창이 있다면 간결하게 다듬어라(핵심 용어·수치·정답 왜곡은 반드시 교정).\n"
        )
        qa_item1 = (
            "1. **정보 정확성·해설 누락 방지**: 원문과 대조해 빠진 핵심 개념·**해설의 근거(이유)·예시**·본문 수치·보기·정답(O/X 포함)이나 "
            "왜곡된 설명을 캐릭터의 구어체로 즉시 복구. (기출 출처 표기 생략과 핵심 용어에 대한 짧은 보충 풀이는 유지하되, "
            "장황한 출처 소개·기계적 전환 반복·과도한 분량 팽창은 매끄럽게 정리.)\n"
        )
    else:  # "minimal"
        verify_recover_style = "원문에 없는 사족이나 부연 없이 캐릭터 말투로 간결하고 정확하게 복구하라."
        verify_depth_rule = (
            "  3) 부가 설명·풀이 정도가 '최소'이므로, 원문에 없는 장황한 부연·추가 예시가 과하게 덧붙어 있으면 간결하게 덜어내고 "
            "원문 핵심을 캐릭터 말투로 정확히 유지하라(단, 원문 자체의 해설 근거·예시·수치·정답은 절대 삭제 금지).\n"
        )
        qa_item1 = (
            "1. **정보 정확성·해설 누락 방지**: 원문과 대조해 빠진 핵심 개념·**해설의 근거(이유)·예시**·본문 수치·보기·정답(O/X 포함)이나 "
            "왜곡된 설명을 캐릭터 말투로 간결하고 정확하게 복구. (기출 출처 표기 생략은 유지하고, "
            "원문에 없는 장황한 부연이나 '어디서 나온 무슨 문제다' 식 출처 소개·기계적 전환 반복은 간결하게 정리.)\n"
        )

    if orig_clean:
        nb_block = (
            f"\n\n=== 앞뒤 인접 문맥 참고 (읽기 전용 — 중복 추가 금지) ===\n{nb_clean}\n=== 인접 문맥 참고 끝 ==="
            if nb_clean
            else ""
        )
        orig_block = (
            "=== 대조용 원문 시작 ===\n"
            f"{orig_clean}\n"
            "=== 대조용 원문 끝 ==="
            f"{nb_block}\n\n"
            "※ 원문 대조 최우선 원칙:\n"
            "  1) 원문의 각 문제·소주제·핵심 개념·**해설의 이유(근거)·핵심 예시**·본문 수치·본문 연도·공식·보기·O/X 정답·함정 포인트가 "
            f"누락·압축·왜곡·뒤바뀜(예: O와 X 반전, 숫자 오기)되었으면 {verify_recover_style}\n"
            "  2) 원문에 붙어 있던 기출 출처 표기(`[2023 국가직 7급]`, `(2022 회계사)` 등)나 단순 문제 번호가 대본에서 생략된 것은 **정상**이므로 억지로 되살리지 마라. "
            "오히려 '이 문제는 20XX년 OO시험에서 나온 무슨 문제다' 같은 장황한 출처 소개나 기계적인 '자, 다음 문제야' 반복이 대본에 남아 있으면 자연스러운 대화 전환으로 다듬어라.\n"
            f"{verify_depth_rule}"
            "  4) 앞뒤 인접 문맥 참고에 포함된 내용은 이미 인접 구간에서 다루므로 중복 추가하지 마라."
        )
    else:
        orig_block = (
            "※ 원문 백업이 없어 각색 대본 자체의 문맥·형식·화법·연기 태그·TTS 낭독 안전성을 중심으로 정밀 검수·교정하라."
        )

    continuity_lines = [f"【검수 구간: 전체 {total_sections}개 구간 중 {section_index}번째 구간】"]
    if section_index > 1:
        continuity_lines.append("- 이어지는 구간이므로 첫인사 중복이 있으면 제거하고 직전 호흡에서 자연스럽게 이어지게 하라.")
    if rolling_context.strip():
        rc_v = (
            encode_drama3_word_tags_for_browser(rolling_context.strip())
            if browser_safe_word_tags
            else rolling_context.strip()
        )
        continuity_lines.append(
            "[직전 구간 끝부분 (연결 참고용 — 반복 출력 금지)]\n"
            f"{rc_v}"
        )
    continuity_block = "\n".join(continuity_lines)

    qa_checklist = (
        "【7대 정밀 검증·교정 체크리스트】\n"
        f"{qa_item1}"
        "2. **말투·화법 일관성**: 캐릭터 반말/존댓말/하오체 이탈, 원문에서 그대로 남은 딱딱한 문어체(`~이다/~한다/~함`)를 자연스러운 구어체로 교정.\n"
        "3. **연기 태그 & 구간 태그 안전성**: 닫히지 않은 `[` `]` 또는 구간 태그 쌍 복구, 강한 태그(`[단호하게]` 등)가 긴 설명에 번지지 않도록 범위 축소 또는 `[평소 톤으로]` 삽입, 속삭임 과용 정리.\n"
        "4. **TTS 방해 요소 및 AI 시스템 문구 완전 제거**: TTS가 그대로 읽어버리는 소괄호 지문 `(웃음)`/`(한숨)`, 별표 동작 `*...*`, 마크다운(`**`, `###`, `-`, `---`, ```), 어색한 기호(`-->`, URL), 그리고 **AI 어시스턴트의 안내·후속 질문**('다음 N번째 구간 대본도 이어서 검수/교정해 드릴까요?', '핵심을 총정리해 드릴까요?', '수정할 부분이 있으신가요?' 등)을 빠짐없이 삭제·수정.\n"
        "5. **오탈자·문장 잘림·중복 정리**: 오타, 어색한 조사, 반복 문장, 구간 경계 중복 인사, 끝부분 잘린 문장을 자연스럽게 완결.\n"
        "6. **다중 화자 무결성 (다중 모드 시)**: 허용 화자명 외 제3자/해설자 제거, 화자 누락 줄 복구.\n"
        "7. **외과적 최소 수정 원칙**: 이미 잘 각색된 자연스러운 대사와 연기 지문은 억지로 갈아엎지 말고, 실제 오류가 있는 지점만 정확히 바로잡아라."
    )

    output_format_block = (
        "【필수 출력 형식 (자동 파이프라인 엄수 — 후속 질문·인사말 절대 금지)】\n"
        "- 이 응답은 채팅 대화가 아니라 자동 파이프라인이 즉시 음성 낭독 대본으로 저장하는 출력이다.\n"
        "- 반드시 아래 세 구분선만 사용해 출력하고, 코드 블록(```), 마크다운 구분선(`---`), 시작 인사말을 절대 붙이지 마라.\n"
        "- **특히 `=== 교정 대본 끝 ===` 앞뒤에 어떤 AI 후속 질문·제안도 절대 쓰지 마라** "
        "(예: '다음 N번째 구간 대본도 같은 기준으로 이어서 검수하고 교정해 드릴까요?', '지금까지 마친 핵심을 캐릭터 말투로 짧게 총정리해 드릴까요?', "
        "'추가로 수정할 부분이 있으신가요?' 등 일절 금지). `=== 교정 대본 끝 ===`을 쓰는 즉시 출력을 끝내라.\n\n"
        "=== 검증 요약 ===\n"
        "- [카테고리] 발견하고 수정한 오류 내용을 1줄씩 간결히 기록 (오류가 전혀 없으면 `- 발견된 오류 없음 (검수 완료)` 1줄만 작성)\n"
        "=== 교정 대본 ===\n"
        "(여기에 음성 낭독 스튜디오에서 바로 읽을 수 있는 최종 교정 완료 대본 본문만 출력)\n"
        "=== 교정 대본 끝 ==="
    )

    adapted_for_prompt = (
        encode_drama3_word_tags_for_browser(adapted_section.strip())
        if browser_safe_word_tags
        else adapted_section.strip()
    )

    return (
        "너는 블루 아카이브 공식 더빙 대본 수석 검수·교정 편집자다. "
        "1차 각색된 대본에 남아 있는 사실 누락·오류, 말투 이탈, 태그 문법 오류, TTS 방해 기호, 화자 오류를 정확히 찾아 바로잡아라.\n\n"
        f"{profile_section}\n\n"
        f"{policy_blocks}\n\n"
        f"{mode_rule}\n\n"
        f"{acting_tag_rule}\n"
        f"- {lang_rule}\n\n"
        f"{qa_checklist}\n\n"
        f"{diag_block}\n\n"
        f"{continuity_block}\n\n"
        f"{orig_block}\n\n"
        "=== 검증할 1차 각색 대본 시작 ===\n"
        f"{adapted_for_prompt}\n"
        "=== 검증할 1차 각색 대본 끝 ===\n\n"
        f"{output_format_block}"
    )


def build_script_patch_verification_prompt(
    blocks: Sequence[ScriptBlock],
    *,
    original_section: str = "",
    neighbor_context: str = "",
    script_mode: str = "single",
    char_data: dict[str, Any] | None = None,
    cast: Sequence[dict[str, Any]] | None = None,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    info_retention: str = DEFAULT_INFO_RETENTION,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    explanation_depth: str | None = DEFAULT_EXPLANATION_DEPTH,
    custom_instruction: str = "",
    target_engine: str = "auto",
    trait_profile: dict[str, Any] | None = None,
    trait_profiles_by_char: dict[str, Any] | None = None,
    local_issues: Sequence[ScriptDiagnosticIssue] | None = None,
    section_index: int = 1,
    total_sections: int = 1,
    rolling_context: str = "",
    browser_safe_word_tags: bool = False,
) -> str:
    """
    Build the fast, high-precision `@@B01@@` Red-Pen Block-Patch verification prompt.
    Instead of rewriting the entire 2,500-char section from scratch, Gemini emits ONLY
    `@@REPLACE Bxx@@`, `@@INSERT_AFTER Bxx@@`, `@@DELETE Bxx@@`, or `@@NO_CHANGES@@`
    for blocks that genuinely have factual, register, speaker, or TTS errors.
    """
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    variant = normalize_persona_variant(persona_variant)
    eff_retention = normalize_info_retention(info_retention)
    eff_style = normalize_dialogue_style(dialogue_style)
    eff_depth = normalize_explanation_depth(explanation_depth)

    profile_section, mode_rule, speaker_labels = _build_verification_profile_and_mode_rule(
        mode=mode,
        lang=lang,
        variant=variant,
        char_data=char_data,
        cast=cast,
        target_engine=target_engine,
        trait_profile=trait_profile,
        trait_profiles_by_char=trait_profiles_by_char,
    )

    policy_blocks = _build_adaptation_policy_blocks(
        info_retention=eff_retention,
        dialogue_style=eff_style,
        explanation_depth=eff_depth,
        char_data=(None if mode == "multi" else char_data),
        persona_variant=variant,
        custom_instruction=custom_instruction,
        is_multichar=(mode == "multi"),
    )
    acting_tag_rule = _build_acting_tag_prompt_rule(
        target_engine=target_engine,
        browser_safe_word_tags=browser_safe_word_tags,
    )
    lang_rule = (
        "출력 대사 언어: 대사는 반드시 100% 자연스러운 일본어 구어체로 유지하고, 대괄호 연기 태그 `[...]`(및 다중 화자명)만 한국어를 유지하라."
        if lang == "ja"
        else "출력 대사 언어: 대사는 반드시 100% 자연스러운 한국어 블루 아카이브 성우 더빙 구어체로 유지하라."
    )

    diag_list = list(local_issues or ())
    if diag_list:
        diag_lines = ["【자동 사전 진단에서 감지된 의심 오류 목록 (반드시 해당 블록을 찾아 패치로 해결)】"]
        for d in diag_list[:15]:
            cat_lbl = _DIAG_CATEGORY_LABELS_KR.get(d.category, d.category)
            sev_mark = "[오류]" if d.severity == "error" else "[주의]"
            diag_lines.append(f"- {sev_mark} [{cat_lbl}] {d.message}")
        diag_block = "\n".join(diag_lines)
    else:
        diag_block = (
            "【자동 사전 진단 결과】\n"
            "- 기계적 오류는 적으나, 원문 대조·정답/수치/해설 정확성·말투 일관성·자연스러운 발음/호흡·오탈자를 정밀 검수하고 "
            "오류가 있는 블록만 빨간펜 패치로 고쳐라. 전체가 완벽하면 `@@NO_CHANGES@@`를 출력하라."
        )

    orig_clean = str(original_section or "").strip()
    nb_clean = str(neighbor_context or "").strip()
    if orig_clean:
        nb_block = (
            f"\n\n=== 앞뒤 인접 문맥 참고 (읽기 전용 — 중복 추가 금지) ===\n{nb_clean}\n=== 인접 문맥 참고 끝 ==="
            if nb_clean
            else ""
        )
        if eff_depth == "active":
            patch_depth_rule = "  2) 기출 출처 표기(`[2023 국가직 7급]` 등) 생략과 직관적 부가 비유는 정상이므로 건드리지 마라.\n"
        elif eff_depth == "moderate":
            patch_depth_rule = (
                "  2) 기출 출처 표기(`[2023 국가직 7급]` 등) 생략과 핵심 용어·근거에 대한 짧은 보충 풀이는 정상이므로 유지하되, "
                "지나치게 장황한 분량 팽창이 있는 블록만 간결히 다듬어라.\n"
            )
        else:  # "minimal"
            patch_depth_rule = (
                "  2) 기출 출처 표기(`[2023 국가직 7급]` 등) 생략은 정상이므로 되살리지 말고, "
                "원문에 없는 장황한 부연·추가 예시가 과하게 붙은 블록은 간결히 다듬되 원문 해설 근거·예시는 절대 삭제하지 마라.\n"
            )
        orig_block = (
            "=== 대조용 원문 시작 ===\n"
            f"{orig_clean}\n"
            "=== 대조용 원문 끝 ==="
            f"{nb_block}\n\n"
            "※ 원문 대조 최우선 원칙:\n"
            "  1) 원문의 핵심 개념·**해설의 근거(이유)·예시**·본문 수치·연도·공식·보기·O/X 정답이 누락·왜곡·반전되었으면 "
            "해당 위치 블록을 `@@REPLACE Bxx@@` 또는 `@@INSERT_AFTER Bxx@@`로 정확히 복구하라.\n"
            f"{patch_depth_rule}"
            "  3) 앞뒤 인접 문맥 참고 내용은 이미 인접 구간에서 다루므로 중복 추가하지 마라."
        )
    else:
        orig_block = (
            "※ 원문 백업이 없어 각색 대본 자체의 문맥·화법·연기 태그·TTS 낭독 안전성을 중심으로 정밀 검수하라."
        )

    continuity_lines = [f"【검수 구간: 전체 {total_sections}개 구간 중 {section_index}번째 구간 (총 {len(blocks)}개 블록)】"]
    if section_index > 1:
        continuity_lines.append("- 이어지는 구간이므로 첫 블록(`B01`)에 불필요한 첫인사 중복이 있으면 자연스럽게 다듬어라.")
    if rolling_context.strip():
        rc_p = (
            encode_drama3_word_tags_for_browser(rolling_context.strip())
            if browser_safe_word_tags
            else rolling_context.strip()
        )
        continuity_lines.append(
            "[직전 구간 끝부분 (연결 참고용 — 반복 출력 금지)]\n"
            f"{rc_p}"
        )
    continuity_block = "\n".join(continuity_lines)

    qa_checklist = (
        "【7대 정밀 빨간펜 검수 체크리스트】\n"
        "1. **정보 정확성·해설 누락 방지**: 원문 대비 누락된 해설 이유·예시·수치·정답(O/X)이나 왜곡을 복구.\n"
        "2. **말투·화법 일관성**: 캐릭터 반말/존댓말/하오체 이탈, 딱딱한 문어체(`~이다/~한다/~함`) 교정.\n"
        "3. **연기 태그 & 구간 태그 안전성**: 닫히지 않은 `[` `]` / `<tag>` 복구, 강한 태그 번짐 정리.\n"
        "4. **TTS 방해 요소·AI 문구 제거**: 소괄호 지문 `(웃음)`, 별표 `*...*`, 마크다운, AI 후속 질문 삭제.\n"
        "5. **오탈자·문장 잘림·중복 정리**: 잘린 문장 완결, 중복 인사/문장 정리.\n"
        "6. **다중 화자 무결성 (다중 모드 시)**: 허용 화자명 외 제3자/해설자 제거, 화자 표기 복구.\n"
        "7. **외과적 최소 패치 원칙**: 오류가 없는 멀쩡한 블록은 출력하지 말고 그대로 두어라! 실제 오류가 있는 블록 번호만 골라 수정하라."
    )

    multi_patch_note = (
        f"- 다중 캐릭터 모드이므로 `@@REPLACE` / `@@INSERT_AFTER` 본문의 모든 대사 줄은 반드시 허용 화자명(`{', '.join(speaker_labels)}`)으로 시작하라 (`화자명: [연기 지문] 대사`).\n"
        if mode == "multi" and speaker_labels
        else ""
    )

    patch_format_block = (
        "【필수 출력 형식: 빨간펜 블록 패치 (자동 파이프라인 엄수 — 전체 대본을 다시 복사하지 말 것!)】\n"
        "- 멀쩡한 블록은 다시 쓰지 마라! **수정이 필요한 블록 번호(`B01`, `B02`...)만** 아래 명령으로 출력하라.\n"
        "- 사용 가능한 명령 4가지:\n"
        "  1) 블록 교체: `@@REPLACE B03@@` 다음 줄에 교체할 본문만 쓰고 `@@END@@`로 닫는다.\n"
        "  2) 누락 내용 추가: `@@INSERT_AFTER B05@@` 다음 줄에 바로 뒤에 추가할 본문을 쓰고 `@@END@@`로 닫는다.\n"
        "  3) 불필요·중복 블록 삭제: `@@DELETE B07@@` 한 줄만 쓴다.\n"
        "  4) 수정할 오류가 전혀 없을 때: `@@NO_CHANGES@@` 한 줄만 쓴다.\n"
        f"{multi_patch_note}"
        "- 교체 본문 안에 `@@B03@@` 같은 블록 번호나 `@@SCENE_BREAK@@`를 넣지 마라.\n"
        "- 하나의 블록 번호에 `REPLACE`와 `DELETE`를 중복 지정하지 말고, 여러 블록의 내용을 한 블록에 몰아넣지 마라.\n"
        "- 코드 블록(```), 마크다운 구분선(`---`), 인사말, **후속 질문('다음 구간도 검수해 드릴까요?' 등)**을 절대 쓰지 말고 `=== 패치 끝 ===` 직후 즉시 종료하라.\n\n"
        "=== 검증 요약 ===\n"
        "- [카테고리] 수정한 블록 번호와 이유를 1줄씩 간결히 기록 (오류가 전혀 없으면 `- 발견된 오류 없음 (검수 완료)` 1줄)\n"
        "=== 패치 시작 ===\n"
        "(여기에 `@@REPLACE Bxx@@ ... @@END@@`, `@@INSERT_AFTER Bxx@@ ... @@END@@`, `@@DELETE Bxx@@`, 또는 `@@NO_CHANGES@@`만 출력)\n"
        "=== 패치 끝 ==="
    )

    rendered_blocks = _render_blocks_for_patch_prompt(
        blocks,
        encode_browser_word_tags=browser_safe_word_tags,
    )
    return (
        "너는 블루 아카이브 공식 더빙 대본 수석 검수·교정 편집자다. "
        "아래 번호가 붙은 1차 각색 대본 블록(`@@B01@@`, `@@B02@@`...)을 정밀 검수하고, "
        "오류가 있는 블록만 빨간펜 패치 형식으로 정확히 고쳐라.\n\n"
        f"{profile_section}\n\n"
        f"{policy_blocks}\n\n"
        f"{mode_rule}\n\n"
        f"{acting_tag_rule}\n"
        f"- {lang_rule}\n\n"
        f"{qa_checklist}\n\n"
        f"{diag_block}\n\n"
        f"{continuity_block}\n\n"
        f"{orig_block}\n\n"
        "=== 검증할 1차 각색 대본 블록 시작 ===\n"
        f"{rendered_blocks}\n"
        "=== 검증할 1차 각색 대본 블록 끝 ===\n\n"
        f"{patch_format_block}"
    )


def _is_patch_format_output(raw_output: str) -> bool:
    txt = str(raw_output or "").lstrip("\ufeff")
    if _RE_VERIFY_PATCH_START_HDR.search(txt):
        return True
    if _RE_PATCH_DIRECTIVE_ANY.search(txt):
        return True
    if _RE_PATCH_MARKER_LEAK.search(txt):
        return True
    return False


def _strip_multi_speaker_prefixes_for_overlap(text: str, *, script_mode: str) -> str:
    if script_mode != "multi":
        return str(text or "")
    out_lines: list[str] = []
    for ln in str(text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        spk, body = _parse_speaker_prefix(s)
        out_lines.append(body.strip() if spk is not None else s)
    return "\n".join(out_lines)


def _is_allowed_multi_speaker(
    spk: str,
    *,
    allowed_spk_norm: set[str],
    cast_list: Sequence[dict[str, Any]] | None,
    cast_ids_low: set[str],
) -> bool:
    if _normalize_match_compact(spk) in allowed_spk_norm:
        return True
    if cast_list and cast_ids_low:
        matched_cid = match_speaker_to_character(spk, characters=cast_list)
        if matched_cid and matched_cid.lower() in cast_ids_low:
            return True
    return False


def _parse_and_apply_verification_patch(
    raw_output: str,
    blocks: Sequence[ScriptBlock],
    *,
    script_mode: str = "single",
    allowed_speakers: Sequence[str] = (),
    target_engine: str = "auto",
    original_core: str = "",
    char_data: dict[str, Any] | None = None,
    cast_list: Sequence[dict[str, Any]] | None = None,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    reply_lang: str = "ko",
    info_retention: str = DEFAULT_INFO_RETENTION,
    pre_issues: Sequence[ScriptDiagnosticIssue] = (),
) -> tuple[bool, list[str], str, str]:
    """
    Parse and atomically apply a `@@B01@@` Red-Pen Block Patch response with ALL 8 section guards (G1-G8).
    Returns `(ok, ai_fixes, repaired_section_text, reject_reason)`.
    On any guard failure (`ok=False`), the caller falls back cleanly to full-section surgical rewrite.
    """
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    txt = str(raw_output or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not txt:
        return False, [], "", "G1:empty_output"
    m_fence = _RE_CODE_FENCE_WRAP.match(txt)
    if m_fence:
        txt = m_fence.group(1).strip()

    # Extract summary & patch body (G1)
    m_pstart = _RE_VERIFY_PATCH_START_HDR.search(txt)
    m_sum = _RE_VERIFY_SUMMARY_HDR.search(txt)
    fixes: list[str] = []
    if m_pstart is not None:
        patch_body = txt[m_pstart.end() :]
        sum_start = m_sum.end() if (m_sum is not None and m_sum.end() <= m_pstart.start()) else 0
        summary_part = txt[sum_start : m_pstart.start()].strip()
    else:
        # Allow bare directive block if `=== 패치 시작 ===` header was omitted
        m_first_dir = _RE_PATCH_DIRECTIVE_ANY.search(txt)
        if m_first_dir is None:
            return False, [], "", "G1:missing_patch_directives"
        patch_body = txt[m_first_dir.start() :]
        sum_start = m_sum.end() if (m_sum is not None and m_sum.end() <= m_first_dir.start()) else 0
        summary_part = txt[sum_start : m_first_dir.start()].strip()

    m_pend = _RE_VERIFY_PATCH_END_HDR.search(patch_body)
    if m_pend is not None:
        patch_body = patch_body[: m_pend.start()]
    elif m_pstart is not None:
        # Strip trailing lone code fences, hrules & trailing AI chatter before checking final op closure (P2-16 + A-P2-3)
        tail_non_empty = [ln.strip() for ln in patch_body.splitlines() if ln.strip()]
        while tail_non_empty and (
            _RE_LONE_CODE_FENCE_LINE.match(tail_non_empty[-1])
            or _RE_MD_HRULE_CLEAN.match(tail_non_empty[-1])
            or is_llm_meta_chatter_line(tail_non_empty[-1], edge_context=True, script_mode=mode)
        ):
            tail_non_empty.pop()
        last_norm = _normalize_patch_directive_line(tail_non_empty[-1]) if tail_non_empty else ""
        if not last_norm or not (
            _RE_PATCH_END_OP.match(last_norm)
            or _RE_PATCH_DELETE_OP.match(last_norm)
            or _RE_PATCH_NO_CHANGES_OP.match(last_norm)
        ):
            return False, [], "", "G1:unclosed_patch_section"

    for raw_ln in summary_part.splitlines():
        if _RE_LONE_CODE_FENCE_LINE.match(raw_ln) or _RE_ECHOED_DELIM_LINE.match(raw_ln):
            continue
        ln = re.sub(r"^\s*[-*•\d.)]+\s*", "", raw_ln).strip()
        if not ln:
            continue
        if m_sum is None and is_llm_meta_chatter_line(ln, edge_context=False, script_mode=mode):
            continue
        if re.match(
            r"^(?:문제점\s*[:：]\s*)?(?:발견된\s*오류\s*없음|오류\s*없음|수정\s*사항\s*없음|특이사항\s*없음|이상\s*없음|없음(?:\s*\(.*\))?$)",
            ln,
        ):
            continue
        if len(ln) >= 3:
            fixes.append(ln)

    # Parse operations atomically (G1 + G2)
    valid_ids = {b.block_id for b in blocks}
    id_to_idx = {b.block_id: i for i, b in enumerate(blocks)}
    ops: list[tuple[str, str, str]] = []  # (op_kind, block_id, payload)
    no_changes = False
    cur_op: str | None = None
    cur_bid: str = ""
    cur_lines: list[str] = []

    for raw_ln in patch_body.splitlines():
        s_ln = raw_ln.strip()
        norm_ln = _normalize_patch_directive_line(s_ln)
        if cur_op is None:
            if not s_ln or _RE_LONE_CODE_FENCE_LINE.match(s_ln) or _RE_MD_HRULE_CLEAN.match(s_ln):
                continue
            if _RE_PATCH_NO_CHANGES_OP.match(norm_ln):
                no_changes = True
                continue
            m_rep = _RE_PATCH_REPLACE_OPEN.match(norm_ln)
            if m_rep:
                cur_op = "REPLACE"
                cur_bid = _canonicalize_block_id(m_rep.group(1))
                cur_lines = []
                continue
            m_ins = _RE_PATCH_INSERT_OPEN.match(norm_ln)
            if m_ins:
                cur_op = "INSERT_AFTER"
                cur_bid = _canonicalize_block_id(m_ins.group(1))
                cur_lines = []
                continue
            m_del = _RE_PATCH_DELETE_OP.match(norm_ln)
            if m_del:
                ops.append(("DELETE", _canonicalize_block_id(m_del.group(1)), ""))
                continue
            if _RE_PATCH_END_OP.match(norm_ln):
                return False, [], "", "G1:stray_end_marker"
            # Unexpected garbage line outside directive
            if is_llm_meta_chatter_line(s_ln, edge_context=True, script_mode=mode):
                continue
            return False, [], "", f"G1:unexpected_line:{s_ln[:40]}"
        else:
            if _RE_PATCH_END_OP.match(norm_ln):
                payload = "\n".join(cur_lines).strip()
                ops.append((cur_op, cur_bid, payload))
                cur_op = None
                cur_bid = ""
                cur_lines = []
                continue
            # Unclosed op if another directive begins before @@END@@
            if (
                _RE_PATCH_REPLACE_OPEN.match(norm_ln)
                or _RE_PATCH_INSERT_OPEN.match(norm_ln)
                or _RE_PATCH_DELETE_OP.match(norm_ln)
                or _RE_PATCH_NO_CHANGES_OP.match(norm_ln)
            ):
                return False, [], "", f"G1:unclosed_{cur_op}_{cur_bid}"
            cur_lines.append(raw_ln)

    if cur_op is not None:
        return False, [], "", f"G1:eof_unclosed_{cur_op}_{cur_bid}"

    if no_changes and ops:
        return False, [], "", "G2:no_changes_mixed_with_ops"
    if (not no_changes) and (not ops):
        return False, [], "", "G1:zero_ops_without_no_changes"

    # G8: False @@NO_CHANGES@@ check when objective error-severity local issues exist
    pre_err_count = sum(1 for iss in pre_issues if iss.severity == "error")
    if no_changes:
        if pre_err_count > 0:
            return False, [], "", f"G8:false_no_changes_with_{pre_err_count}_errors"
        original_assembled = _reassemble_blocks(blocks)
        # P2-21 fix: zero patches applied -> return empty fixes list so summary never inflates fix count!
        return True, [], original_assembled, ""

    # G1 (valid block IDs) + G2 (no conflicting or duplicate ops on same block)
    seen_replace_or_delete: set[str] = set()
    seen_insert_after: set[str] = set()
    deletions: set[str] = set()
    for op_kind, bid, payload in ops:
        if bid not in valid_ids:
            return False, [], "", f"G1:unknown_block_id:{bid}"
        if op_kind in ("REPLACE", "DELETE"):
            if bid in seen_replace_or_delete:
                return False, [], "", f"G2:conflict_or_dup_op:{bid}"
            seen_replace_or_delete.add(bid)
            if op_kind == "DELETE":
                deletions.add(bid)
        elif op_kind == "INSERT_AFTER":
            if bid in seen_insert_after:
                return False, [], "", f"G2:dup_insert_after:{bid}"
            seen_insert_after.add(bid)
        if op_kind in ("REPLACE", "INSERT_AFTER") and not payload:
            return False, [], "", f"G1:empty_payload:{op_kind}:{bid}"

    # G6 pre-check: reject mass-deletion (>35% of blocks when >=3 blocks; net of DELETE+INSERT_AFTER replacements)
    net_delete_count = len(deletions - seen_insert_after)
    if len(blocks) >= 3 and net_delete_count > max(1, int(len(blocks) * 0.35)):
        return False, [], "", f"G6:mass_delete:{net_delete_count}/{len(blocks)}"

    # Build sanitized payloads & run G3, G4, G5 checks (`deletions` is already fully populated!)
    allowed_spk_norm = {_normalize_match_compact(s) for s in allowed_speakers if str(s or "").strip()}
    cast_ids_low = {
        str(c.get("id") or "").strip().lower()
        for c in (cast_list or ())
        if isinstance(c, dict) and str(c.get("id") or "").strip()
    }
    replacements: dict[str, str] = {}
    insertions: dict[str, str] = {}

    for op_kind, bid, payload in ops:
        if op_kind == "DELETE":
            continue

        # G3: strip/reject leaked patch markers or conversational chatter
        if _RE_PATCH_MARKER_LEAK.search(payload):
            # Only strip a single accidental echoed leading `@@Bxx@@` (including unpadded `@@B1@@`) prefix; reject embedded directives
            m_bnum = re.match(r"^B0*(\d+)$", bid, re.IGNORECASE)
            bid_pat = rf"B0*{re.escape(m_bnum.group(1))}" if m_bnum else re.escape(bid)
            stripped_lead = re.sub(rf"^\s*@@\s*{bid_pat}\s*@@\s*", "", payload, flags=re.IGNORECASE).strip()
            if _RE_PATCH_MARKER_LEAK.search(stripped_lead):
                return False, [], "", f"G3:marker_leak:{bid}"
            payload = stripped_lead

        clean_payload = strip_llm_conversational_chatter(
            payload,
            script_mode=mode,
            strip_mid_script_strict=True,
        )
        clean_payload = apply_deterministic_script_fixes(
            clean_payload,
            script_mode=mode,
            target_engine=target_engine,
        )
        if not clean_payload:
            return False, [], "", f"G3:empty_after_clean:{op_kind}:{bid}"

        # G4: Multi-character speaker integrity on every patched/inserted line (P1-8: supports full-name/JA cast aliases!)
        if mode == "multi" and (allowed_spk_norm or cast_ids_low):
            for ln in clean_payload.splitlines():
                s_ln = ln.strip()
                if not s_ln:
                    continue
                spk, body = _parse_speaker_prefix(s_ln)
                if spk is None:
                    return False, [], "", f"G4:unattributed_line:{bid}"
                if not _is_allowed_multi_speaker(
                    spk,
                    allowed_spk_norm=allowed_spk_norm,
                    cast_list=cast_list,
                    cast_ids_low=cast_ids_low,
                ):
                    return False, [], "", f"G4:disallowed_speaker:{spk}"
                if not body.strip():
                    return False, [], "", f"G4:empty_speaker_body:{bid}"

        if op_kind == "REPLACE":
            replacements[bid] = clean_payload
        else:
            insertions[bid] = clean_payload

    # G5: Order-independent anti-duplication guard (covers REPLACE long-block stuffing & INSERT_AFTER vs final replaced anchor!)
    for bid, clean_payload in replacements.items():
        orig_idx = id_to_idx[bid]
        orig_blk = blocks[orig_idx]
        cand_cmp = _strip_multi_speaker_prefixes_for_overlap(clean_payload, script_mode=mode)
        orig_cmp = _strip_multi_speaker_prefixes_for_overlap(orig_blk.text, script_mode=mode)
        if len(cand_cmp) >= 55:
            for adj_idx in (orig_idx - 1, orig_idx + 1):
                if 0 <= adj_idx < len(blocks):
                    adj_blk = blocks[adj_idx]
                    if adj_blk.block_id not in deletions:
                        adj_text = replacements.get(adj_blk.block_id, adj_blk.text)
                        adj_cmp = _strip_multi_speaker_prefixes_for_overlap(adj_text, script_mode=mode)
                        if len(adj_cmp) >= 30 and (
                            len(cand_cmp) > int(max(24, len(orig_cmp)) * 1.45)
                            or len(cand_cmp) >= len(orig_cmp) + max(25, int(len(adj_cmp) * 0.7))
                        ):
                            if (
                                _trigram_overlap_ratio(cand_cmp, adj_cmp) >= 0.72
                                and _trigram_overlap_ratio(orig_cmp, adj_cmp) < 0.55
                            ):
                                return False, [], "", f"G5:adjacent_block_duplication:{bid}:{adj_blk.block_id}"

    for bid, clean_payload in insertions.items():
        orig_idx = id_to_idx[bid]
        cand_cmp = _strip_multi_speaker_prefixes_for_overlap(clean_payload, script_mode=mode)
        if len(cand_cmp) >= 30:
            for adj_idx in (orig_idx, orig_idx + 1):
                if 0 <= adj_idx < len(blocks):
                    adj_blk = blocks[adj_idx]
                    if adj_blk.block_id not in deletions:
                        adj_text = replacements.get(adj_blk.block_id, adj_blk.text)
                        adj_cmp = _strip_multi_speaker_prefixes_for_overlap(adj_text, script_mode=mode)
                        if len(adj_cmp) >= 30 and _trigram_overlap_ratio(cand_cmp, adj_cmp) >= 0.78:
                            return False, [], "", f"G5:insert_adjacent_duplication:{bid}:{adj_blk.block_id}"

    # Apply atomically to a fresh block list with separator propagation across deletions (P2-17)
    _sep_rank = {"": 0, " ": 1, "\n": 2, "\n\n": 3}
    new_blocks: list[ScriptBlock] = []
    pending_deleted_sep = ""
    for b_idx, blk in enumerate(blocks):
        eff_sep = blk.sep_before
        if pending_deleted_sep:
            if _sep_rank.get(pending_deleted_sep, 0) > _sep_rank.get(eff_sep, 0):
                eff_sep = pending_deleted_sep
            pending_deleted_sep = ""
        if blk.block_id in deletions:
            if blk.block_id in insertions:
                # Rare DELETE + INSERT_AFTER combo: insert replacement with preserved separator
                new_blocks.append(
                    ScriptBlock(
                        block_id=f"{blk.block_id}_ins",
                        text=insertions[blk.block_id],
                        sep_before=eff_sep,
                        speaker=blk.speaker,
                    )
                )
            else:
                if _sep_rank.get(eff_sep, 0) > _sep_rank.get(pending_deleted_sep, 0):
                    pending_deleted_sep = eff_sep
            continue
        final_blk_txt = replacements.get(blk.block_id, blk.text)
        new_blocks.append(
            ScriptBlock(
                block_id=blk.block_id,
                text=final_blk_txt,
                sep_before=eff_sep,
                speaker=blk.speaker,
            )
        )
        if blk.block_id in insertions:
            ins_txt = insertions[blk.block_id]
            next_blk = blocks[b_idx + 1] if (b_idx + 1) < len(blocks) else None
            if mode == "multi":
                ins_sep = "\n"
            elif next_blk is not None and next_blk.sep_before in (" ", "") and "\n\n" not in ins_txt:
                ins_sep = next_blk.sep_before
            else:
                ins_sep = "\n\n"
            new_blocks.append(
                ScriptBlock(
                    block_id=f"{blk.block_id}_ins",
                    text=ins_txt,
                    sep_before=ins_sep,
                    speaker="",
                )
            )

    candidate = _reassemble_blocks(new_blocks)
    candidate = apply_deterministic_script_fixes(
        candidate,
        script_mode=mode,
        target_engine=target_engine,
    )
    if not candidate:
        return False, [], "", "G6:empty_candidate"

    # G3 final check: zero marker leakage anywhere in candidate
    if _RE_PATCH_MARKER_LEAK.search(candidate):
        return False, [], "", "G3:residual_marker_leak"

    # G6: Anti-truncation spoken-length floor (>= 72% for sections >= 120 spoken chars)
    orig_assembled = _reassemble_blocks(blocks)
    in_spoken = len(strip_acting_tags_for_display_stats(orig_assembled))
    out_spoken = len(strip_acting_tags_for_display_stats(candidate))
    if in_spoken >= 120 and out_spoken < int(in_spoken * 0.72):
        return False, [], "", f"G6:spoken_truncation:{out_spoken}/{in_spoken}"

    # G7: Diagnostic regression check (must NOT increase error count OR introduce new strict syntax/truncation/lang errors!)
    post_issues = diagnose_adapted_script(
        candidate,
        original_text=original_core,
        script_mode=mode,
        char_data=char_data,
        cast=cast_list if mode == "multi" else None,
        characters=characters,
        reply_lang=reply_lang,
        target_engine=target_engine,
        info_retention=info_retention,
    )
    post_err_count = sum(1 for iss in post_issues if iss.severity == "error")
    if post_err_count > pre_err_count:
        return False, [], "", f"G7:diagnostic_regression:{pre_err_count}->{post_err_count}"
    _strict_cats = frozenset({"truncation", "tag_syntax", "language_mix"})
    pre_strict = {iss.category for iss in pre_issues if iss.severity == "error" and iss.category in _strict_cats}
    post_strict = {iss.category for iss in post_issues if iss.severity == "error" and iss.category in _strict_cats}
    new_strict = post_strict - pre_strict
    if new_strict:
        return False, [], "", f"G7:new_strict_error:{','.join(sorted(new_strict))}"

    return True, fixes, candidate, ""


def _dedup_cross_section_seams(
    sections: Sequence[str],
    *,
    script_mode: str = "single",
) -> list[str]:
    """
    G9: Remove exact or symmetric high-overlap duplicate boundary sentences/lines and duplicate
    opening mid-script greetings across adjacent verified section seams.
    """
    cleaned = [str(s or "").strip() for s in sections if str(s or "").strip()]
    if len(cleaned) <= 1:
        return cleaned
    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"

    def _is_symmetric_dup(cand_s: str, ref_s: str) -> bool:
        c_clean = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(cand_s))
        r_clean = re.sub(r"\s+", "", strip_acting_tags_for_display_stats(ref_s))
        if len(c_clean) < 12 or len(r_clean) < 12:
            return False
        # Distinct numbers (e.g. `21번 항목` vs `23번 항목`) are sequential items, never duplicates
        if re.findall(r"\d+", c_clean) != re.findall(r"\d+", r_clean):
            return False
        len_ratio = len(c_clean) / float(max(1, len(r_clean)))
        if not (0.65 <= len_ratio <= 1.55):
            return False
        return _trigram_overlap_ratio(cand_s, ref_s) >= 0.85 and _trigram_jaccard_ratio(cand_s, ref_s) >= 0.72

    out: list[str] = [cleaned[0]]
    for sec in cleaned[1:]:
        cur = sec
        if mode == "multi":
            prev_lines = [ln.strip() for ln in out[-1].splitlines() if ln.strip()]
            prev_refs = prev_lines[-1:] if prev_lines else []
            lines = cur.splitlines()
            while len(lines) > 1:
                first_ln = lines[0].strip()
                if not first_ln:
                    lines.pop(0)
                    continue
                if len(first_ln) >= 18 and any(_is_symmetric_dup(first_ln, ref) for ref in prev_refs):
                    lines.pop(0)
                    continue
                break
            cur = "\n".join(lines).strip()
        else:
            prev_sents = [
                s.strip()
                for line_p in out[-1].splitlines()
                if line_p.strip()
                for s in _SENTENCE_SPLIT_BOUNDARY_RE.split(line_p.strip())
                if s.strip()
            ]
            prev_refs = prev_sents[-1:] if prev_sents else []
            # A-P1-6 + A-P0-3 fix: Handle spaceless Japanese `。！？` AND restrict opening-greeting stripping
            # strictly to short (`<= 32` spoken chars), unquoted sentences starting with `_RE_MID_GREETING`!
            m_first = re.match(r"^([^\n]{4,200}?(?:[.!?](?=\s|$)|[。！？]))[ \t]*", cur)
            if m_first:
                first_sent = m_first.group(1).strip()
                first_spoken = strip_acting_tags_for_display_stats(first_sent).strip()
                is_dup = len(first_sent) >= 12 and any(_is_symmetric_dup(first_sent, ref) for ref in prev_refs)
                has_quote = any(q in first_spoken for q in "\"'“”‘’「」『』")
                is_mid_greet = (
                    (not has_quote)
                    and len(first_spoken) <= 32
                    and bool(_RE_MID_GREETING.match(first_spoken))
                )
                if is_dup or is_mid_greet:
                    rem = cur[m_first.end() :].strip()
                    if rem:
                        cur = rem
        if cur:
            out.append(cur)
    return out


def _parse_verification_llm_output(
    raw_output: str,
    *,
    script_mode: str = "single",
) -> tuple[list[str], str]:
    """
    Parse `(ai_fixes_list, corrected_script)` from Gemini's verification response.
    Gracefully handles explicit closing delimiters (`=== 교정 대본 끝 ===`), code fences,
    missing headers, and trailing AI conversational follow-up questions without losing script text.
    """
    txt = str(raw_output or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not txt:
        return [], ""
    m_fence = _RE_CODE_FENCE_WRAP.match(txt)
    if m_fence:
        txt = m_fence.group(1).strip()

    m_script = _RE_VERIFY_SCRIPT_HDR.search(txt)
    m_sum = _RE_VERIFY_SUMMARY_HDR.search(txt)

    fixes: list[str] = []
    if m_script is not None:
        script_part = txt[m_script.end() :].strip()
        summary_start = m_sum.end() if (m_sum is not None and m_sum.end() <= m_script.start()) else 0
        summary_part = txt[summary_start : m_script.start()].strip()
        for raw_ln in summary_part.splitlines():
            if _RE_LONE_CODE_FENCE_LINE.match(raw_ln) or _RE_ECHOED_DELIM_LINE.match(raw_ln):
                continue
            ln = re.sub(r"^\s*[-*•\d.)]+\s*", "", raw_ln).strip()
            if not ln:
                continue
            if m_sum is None and is_llm_meta_chatter_line(ln, edge_context=False, script_mode=script_mode):
                continue
            if re.match(r"^(?:발견된\s*오류\s*없음|오류\s*없음|수정\s*사항\s*없음)", ln):
                continue
            if len(ln) >= 3:
                fixes.append(ln)
    else:
        # Fallback: model returned the corrected script directly without section headers
        script_part = txt
        if m_sum is not None:
            script_part = txt[m_sum.end() :].strip()

    # Authoritatively truncate anything after `=== 교정 대본 끝 ===` or trailing meta section headers
    for end_pat in (_RE_VERIFY_END_HDR, _RE_ADAPT_END_HDR, _RE_TRAILING_META_SECTION_HDR):
        m_end = end_pat.search(script_part)
        if m_end is not None:
            before_end = script_part[: m_end.start()].strip()
            if before_end:
                script_part = before_end

    # Strip echoed boundary markers, code fences, and any leading/trailing AI conversational chatter
    script_part = re.sub(r"^===+\s*(?:교정|검증|최종|수정|각색).*?===+\s*\n?", "", script_part).strip()
    script_part = re.sub(r"\n?===+\s*(?:교정|검증|최종|수정|각색|끝).*?===+\s*$", "", script_part).strip()
    script_part = strip_llm_conversational_chatter(
        script_part,
        script_mode=script_mode,
        strip_mid_script_strict=True,
    )
    return fixes, script_part


def _build_verification_summary_text(
    *,
    changed: bool,
    local_issues: Sequence[ScriptDiagnosticIssue],
    ai_fixes: Sequence[str],
    remaining_issues: Sequence[ScriptDiagnosticIssue],
    used_original_reference: bool,
    fallback_local_only: bool = False,
    fallback_section_count: int = 0,
) -> str:
    local_err_n = sum(1 for i in local_issues if i.severity == "error")
    local_warn_n = sum(1 for i in local_issues if i.severity != "error")
    rem_err_n = sum(1 for i in remaining_issues if i.severity == "error")
    rem_warn_n = sum(1 for i in remaining_issues if i.severity != "error")
    fixed_local_n = max(0, len(local_issues) - len(remaining_issues))
    real_ai_fixes = [fx for fx in ai_fixes if not str(fx or "").lstrip().startswith("[안전 보호]")]
    total_fix_n = max(len(real_ai_fixes), fixed_local_n)
    ref_tag = "원문 대조 포함" if used_original_reference else "대본 단독 검수"
    fb_cnt = max(0, int(fallback_section_count))

    if fallback_local_only:
        if changed:
            return f"🔧 자동 규칙 교정 완료 ({ref_tag} · {max(1, fixed_local_n)}건 교정 · 잔여 경고 {len(remaining_issues)}건)"
        return f"✅ 자동 규칙 점검 완료 ({ref_tag} · 잔여 경고 {len(remaining_issues)}건)"

    fb_part = f" · 안전 보호 구간 {fb_cnt}개" if fb_cnt > 0 else ""

    if total_fix_n > 0 or changed:
        fix_cnt = total_fix_n if total_fix_n > 0 else 1
        rem_part = (
            " · 잔여 오류 없음"
            if (rem_err_n == 0 and rem_warn_n == 0)
            else f" · 잔여 확인 {rem_err_n + rem_warn_n}건"
        )
        return f"✅ 대본 검증·교정 완료! ({ref_tag} · {fix_cnt}건 오류 바로잡음{rem_part}{fb_part})"

    if fb_cnt > 0:
        return f"⚠️ 대본 일부 구간 자동 규칙 보완 ({ref_tag} · 안전 보호 구간 {fb_cnt}개 · 잔여 확인 {rem_err_n + rem_warn_n}건)"

    if rem_err_n == 0 and rem_warn_n == 0 and local_err_n == 0 and local_warn_n == 0:
        return f"✅ 대본 검증 완료! ({ref_tag} · 발견된 오류 없음 — 바로 녹음 가능)"
    return f"✅ 대본 검증 완료 ({ref_tag} · 잔여 확인 {rem_err_n + rem_warn_n}건)"


def _is_clear_edge_ai_chatter_line(line: str, *, is_trailing: bool, script_mode: str) -> bool:
    """Return True for unambiguous leading/trailing AI meta-chatter/wrapper lines safe to exempt from the 85% floor."""
    raw = str(line or "").strip()
    if not raw:
        return False
    if _RE_LONE_CODE_FENCE_LINE.match(raw) or _RE_ECHOED_DELIM_LINE.match(raw) or _RE_MD_HRULE_CLEAN.match(raw):
        return True
    probe = _normalize_chatter_probe(raw)
    if not probe:
        return False
    if _RE_META_PREFIX.match(raw) or _RE_META_PREFIX.match(probe) or _RE_META_SECTION_STANDALONE.match(probe):
        return True
    has_acting_tag = bool(_RE_HAS_INLINE_TAG.search(raw))
    if not has_acting_tag:
        if (
            _RE_KO_EXPLICIT_WORKFLOW_COMPLETION.search(probe)
            or _RE_KO_PURE_AI_CHATTER.search(probe)
            or _RE_JP_PURE_AI_CHATTER.search(probe)
            or _RE_EN_PURE_AI_CHATTER.search(probe)
        ):
            return True
    if _RE_KO_PIPELINE_META.search(probe) and (
        _RE_KO_ASSISTANT_OFFER_END.search(probe) or _RE_KO_ASSISTANT_DIRECTIVE_END.search(probe)
    ):
        return True
    if is_trailing and is_llm_meta_chatter_line(raw, edge_context=True, script_mode=script_mode):
        return True
    return False


def _apply_safe_deterministic_fixes(
    text: str,
    *,
    script_mode: str = "single",
    target_engine: str = "auto",
) -> str:
    """
    Apply deterministic fixes with an intelligent 85% spoken-length safety floor (A-P0-2):
    - Never bypasses mechanical cleanup (`**bold**`, `(웃음)`, `*...*`) or clear edge AI-chatter removal
      just because AI intro/outro chatter made up >= 15% of a short script.
    - Still protects legitimate body paragraphs (e.g. polite 5-paragraph study scripts) against over-stripping.
    """
    full_fixed = apply_deterministic_script_fixes(
        text,
        script_mode=script_mode,
        target_engine=target_engine,
        strip_edge_chatter=True,
    )
    raw_spoken_len = len(strip_acting_tags_for_display_stats(text))
    full_spoken_len = len(strip_acting_tags_for_display_stats(full_fixed)) if full_fixed else 0
    if full_fixed and (raw_spoken_len < 100 or full_spoken_len >= int(raw_spoken_len * 0.85)):
        return full_fixed

    # Dropped below 85% of raw_spoken_len: separate genuine edge AI chatter from real script body
    raw_lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip().splitlines()
    lo_i = 0
    hi_i = len(raw_lines) - 1
    edge_chatter_spoken = 0
    while lo_i < hi_i:
        st = raw_lines[lo_i].strip()
        if not st:
            lo_i += 1
            continue
        if _is_clear_edge_ai_chatter_line(st, is_trailing=False, script_mode=script_mode):
            edge_chatter_spoken += len(strip_acting_tags_for_display_stats(st))
            lo_i += 1
            continue
        break
    while hi_i > lo_i:
        st = raw_lines[hi_i].strip()
        if not st:
            hi_i -= 1
            continue
        if _is_clear_edge_ai_chatter_line(st, is_trailing=True, script_mode=script_mode):
            edge_chatter_spoken += len(strip_acting_tags_for_display_stats(st))
            hi_i -= 1
            continue
        break

    expected_body_spoken = max(1, raw_spoken_len - edge_chatter_spoken)
    edge_peeled_body = "\n".join(raw_lines[lo_i : hi_i + 1]).strip()
    mech_on_body = apply_deterministic_script_fixes(
        edge_peeled_body,
        script_mode=script_mode,
        target_engine=target_engine,
        strip_edge_chatter=False,
    )
    mech_body_spoken = len(strip_acting_tags_for_display_stats(mech_on_body)) if mech_on_body else 0
    if full_fixed and full_spoken_len >= int(max(1, mech_body_spoken) * 0.85):
        return full_fixed
    if mech_on_body and mech_body_spoken >= int(expected_body_spoken * 0.70):
        return mech_on_body
    mech_all = apply_deterministic_script_fixes(
        text,
        script_mode=script_mode,
        target_engine=target_engine,
        strip_edge_chatter=False,
    )
    if mech_all and len(strip_acting_tags_for_display_stats(mech_all)) >= int(raw_spoken_len * 0.70):
        return mech_all
    return text


def verify_and_fix_adapted_script(
    adapted_text: str,
    *,
    original_text: str = "",
    script_mode: str = "single",
    char_data: dict[str, Any] | None = None,
    cast: Sequence[dict[str, Any]] | None = None,
    characters: Sequence[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    reply_lang: str = "ko",
    persona_variant: str = "official",
    info_retention: str = DEFAULT_INFO_RETENTION,
    dialogue_style: str = DEFAULT_DIALOGUE_STYLE,
    explanation_depth: str | None = DEFAULT_EXPLANATION_DEPTH,
    custom_instruction: str = "",
    target_engine: str = "auto",
    trait_profile: dict[str, Any] | None = None,
    trait_profiles_by_char: dict[str, Any] | None = None,
    backend_mode: str = "browser",
    model_code: str = "",
    thinking_level: str = "medium",
    browser_backend: Any | None = None,
    api_backend: Any | None = None,
    api_key: str = "",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    section_target_chars: int = 2400,
    section_max_chars: int = 3000,
    max_workers: int | None = None,
    llm_call: Callable[[str], str] | None = None,
) -> ScriptVerificationResult:
    """
    Hybrid local-diagnostic + `@@B01@@` Red-Pen Block-Patch verification & surgical auto-fix
    pass for adapted scripts (both 1-character and 2-4 character multi-speaker modes).

    1. Runs `diagnose_adapted_script` on `raw_adapted`, then pre-applies deterministic mechanical
       fixes (`apply_deterministic_script_fixes`) so zero LLM tokens are wasted on formatting bugs.
    2. Splits into tuned verification windows (2,400-3,000 chars single / 2,000-2,500 chars & <=22
       turns multi) with lexical-anchored `core_orig` separated from read-only `±1` neighbor context.
    3. Sends numbered `@@B01@@` blocks + Layer-3 trait weights to Gemini for fast Red-Pen Patch
       output (`@@REPLACE` / `@@INSERT_AFTER` / `@@DELETE` / `@@NO_CHANGES@@`), validates atomically
       with 9 guards (G1-G9), and falls back per-section to full-section surgical rewrite -> deterministic
       safety fallback if any guard rejects.
    4. Supports safe ordered parallel window execution (when `max_workers > 1` or browser pool/API)
       while passing read-only `prev_section_tail` (~450 chars) for seamless boundary checks.
    """
    raw_adapted = str(adapted_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw_adapted:
        raise ValueError("검증할 대본 텍스트가 비어 있습니다.")
    if cancel_event is not None and cancel_event.is_set():
        raise ScriptAdaptationCancelledError("대본 검증이 취소되었습니다.")

    mode = "multi" if str(script_mode or "single").strip().lower() == "multi" else "single"
    eff_lang = "ja" if str(reply_lang or "ko").strip().lower() in ("ja", "jp", "japanese") else "ko"
    eff_variant = normalize_persona_variant(persona_variant)
    eff_retention = normalize_info_retention(info_retention)
    eff_style = normalize_dialogue_style(dialogue_style)
    eff_depth = normalize_explanation_depth(explanation_depth)
    eff_custom = sanitize_custom_instruction(custom_instruction)
    eff_thinking = str(thinking_level or "medium").strip().lower()
    if eff_thinking not in VALID_THINKING_LEVELS:
        eff_thinking = "medium"

    cast_list = _validate_multichar_cast(cast or ()) if mode == "multi" else []
    allowed_speakers = _resolve_cast_speaker_labels(cast_list, reply_lang=eff_lang) if mode == "multi" else []
    allowed_spk_norm = {_normalize_match_compact(s) for s in allowed_speakers if s}
    cast_ids_low = {
        str(c.get("id") or "").strip().lower()
        for c in cast_list
        if isinstance(c, dict) and str(c.get("id") or "").strip()
    }
    clean_orig = str(original_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    clean_model_in = str(model_code or "").strip()
    eff_backend = str(backend_mode or "browser").strip().lower()
    if eff_backend not in ("browser", "api"):
        eff_backend = "api" if (clean_model_in.lower().startswith("gemini-") and str(api_key or "").strip()) else "browser"
    if eff_backend == "browser" and clean_model_in.lower().startswith("gemini-") and str(api_key or "").strip() and browser_backend is None:
        eff_backend = "api"
    eff_model = clean_model_in or ("gemini-3.5-flash-lite" if eff_backend == "api" else "hydrogen")

    if mode == "multi":
        subject_lbl = " · ".join(allowed_speakers)
    else:
        subject_lbl = str((char_data or {}).get("name_kr") or (char_data or {}).get("id") or "캐릭터").strip()

    # Step 1: Global local diagnosis BEFORE deterministic pre-fix (for accurate report metrics)
    global_local_issues = diagnose_adapted_script(
        raw_adapted,
        original_text=clean_orig,
        script_mode=mode,
        char_data=char_data,
        cast=cast_list if mode == "multi" else None,
        characters=characters,
        reply_lang=eff_lang,
        target_engine=target_engine,
        info_retention=eff_retention,
    )

    # Pre-apply safe deterministic fixes before block building (P0-5 + A-P0-2 intelligent safety floor!)
    work_adapted = _apply_safe_deterministic_fixes(
        raw_adapted,
        script_mode=mode,
        target_engine=target_engine,
    )

    # Mode-aware window tuning: multi-char defaults to 2,000-2,500 chars when caller passed default (2400, 3000)
    eff_sec_target = int(section_target_chars)
    eff_sec_max = int(section_max_chars)
    if mode == "multi" and eff_sec_target == 2400 and eff_sec_max == 3000:
        eff_sec_target, eff_sec_max = 2000, 2500

    aligned_triples = _align_original_and_adapted_sections_detailed(
        work_adapted,
        clean_orig,
        script_mode=mode,
        target_chars=eff_sec_target,
        max_chars=eff_sec_max,
    )
    if not aligned_triples:
        aligned_triples = [(clean_orig, "", work_adapted)]

    # P2-17 fix: Record exact original inter-section separators (`\n` vs `\n\n`) so multi-section join
    # never injects fake `\n\n` scene breaks into continuous single-`\n` scripts.
    section_seps: list[str] = []
    if len(aligned_triples) > 1:
        scan_pos = 0
        for s_i in range(len(aligned_triples) - 1):
            cur_s = aligned_triples[s_i][2]
            nxt_s = aligned_triples[s_i + 1][2]
            pos_cur = work_adapted.find(cur_s, scan_pos)
            sep_found = "\n\n"
            if pos_cur >= 0:
                end_cur = pos_cur + len(cur_s)
                pos_nxt = work_adapted.find(nxt_s, end_cur)
                if pos_nxt >= 0:
                    between = work_adapted[end_cur:pos_nxt]
                    if "\n\n" not in between and "\n" in between:
                        sep_found = "\n"
                    elif between == " ":
                        sep_found = " "
                    elif between == "":
                        sep_found = ""
                    scan_pos = pos_nxt
                else:
                    scan_pos = end_cur
            section_seps.append(sep_found)

    total = len(aligned_triples)
    timeout_sec = _section_timeout_for_thinking(eff_thinking)
    verify_temp = 0.22 if eff_retention == "preserve_all" else 0.30
    use_browser_safe_tags = (eff_backend == "browser") and (_normalize_engine_name(target_engine) == "colab_drama3")

    # Resolve safe worker concurrency (parallel verify windows!)
    if max_workers is not None:
        eff_workers = max(1, min(3, int(max_workers)))
    elif callable(llm_call):
        eff_workers = 1
    elif eff_backend == "api":
        eff_workers = min(3, total)
    else:
        conc_fn = getattr(browser_backend, "get_background_pool_concurrency", None)
        try:
            eff_workers = max(1, min(3, int(conc_fn()))) if callable(conc_fn) else 1
        except Exception:
            eff_workers = 1
    eff_workers = min(eff_workers, max(1, total))

    prog_lock = threading.Lock()
    highest_pct = [0.0]

    def _emit_progress(current: int, percent: float, detail: str) -> None:
        if callable(progress_cb):
            with prog_lock:
                clamped = round(max(highest_pct[0], min(100.0, float(percent))), 1)
                highest_pct[0] = clamped
            try:
                progress_cb(
                    {
                        "current": int(current),
                        "total": int(total),
                        "percent": clamped,
                        "detail": str(detail),
                    }
                )
            except Exception:
                pass

    parallel_hint = f" · 병렬 {eff_workers}창" if eff_workers > 1 else ""
    _emit_progress(
        0,
        5.0,
        f"🔍 사전 진단 완료 (의심 항목 {len(global_local_issues)}건) — {subject_lbl} 빨간펜 정밀 검증 시작 (총 {total}개 구간{parallel_hint})",
    )

    abort_ev = threading.Event()

    class _CompositeCancelEvent:
        """Cancel event proxy set whenever EITHER external `cancel_event` OR internal `abort_ev` fires (P1-7 + A-P1-3)."""

        def __init__(self, ext_ev: threading.Event | None, int_ev: threading.Event) -> None:
            self._ext = ext_ev
            self._int = int_ev

        def is_set(self) -> bool:
            return self._int.is_set() or (self._ext is not None and self._ext.is_set())

        def set(self) -> None:
            self._int.set()

        def clear(self) -> None:
            self._int.clear()

        def wait(self, timeout: float | None = None) -> bool:
            if self.is_set():
                return True
            if self._ext is None:
                return self._int.wait(timeout=timeout)
            deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
            while not self.is_set():
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return self.is_set()
                    step = min(0.05, remaining)
                else:
                    step = 0.05
                if self._int.wait(timeout=step):
                    return True
            return True

    composite_cancel_ev = _CompositeCancelEvent(cancel_event, abort_ev)

    def _is_cancelled() -> bool:
        return composite_cancel_ev.is_set()

    def _invoke_verify_llm(
        call_prompt: str,
        *,
        token_cap: int,
        early_sentinel: dict[str, Any] | None,
    ) -> str:
        if callable(llm_call):
            return str(llm_call(call_prompt) or "")
        if eff_backend == "api":
            return _call_gemini_api_one_shot(
                call_prompt,
                api_key=api_key,
                model_code=eff_model,
                thinking_level=eff_thinking,
                temperature=verify_temp,
                timeout_sec=timeout_sec,
                api_backend=api_backend,
                max_output_tokens=token_cap,
            )
        return _call_gemini_browser_one_shot(
            call_prompt,
            browser_backend=browser_backend,
            model_code=eff_model,
            thinking_level=eff_thinking,
            timeout_sec=timeout_sec,
            cancel_event=composite_cancel_ev,  # type: ignore[arg-type]
            early_end_sentinel=early_sentinel,
            use_worker_pool=True,
        )

    def _validate_legacy_full_rewrite(
        raw_full_out: str,
        adapt_sec: str,
        core_orig: str,
        pre_issues: Sequence[ScriptDiagnosticIssue],
        idx: int,
    ) -> tuple[bool, list[str], str]:
        sec_fixes, parsed_script = _parse_verification_llm_output(raw_full_out, script_mode=mode)
        repaired = apply_deterministic_script_fixes(
            parsed_script,
            script_mode=mode,
            target_engine=target_engine,
        )
        # P0-6 fix: NEVER allow raw patch protocol markers (`@@REPLACE`, `@@END@@`, etc.) to leak via legacy fallback!
        if (not repaired) or _RE_PATCH_MARKER_LEAK.search(repaired):
            return False, [], ""
        in_spoken = len(strip_acting_tags_for_display_stats(adapt_sec))
        out_spoken = len(strip_acting_tags_for_display_stats(repaired))
        if in_spoken >= 120 and out_spoken < int(in_spoken * 0.70):
            return False, [], ""
        if in_spoken >= 30 and out_spoken < int(in_spoken * 0.55):
            return False, [], ""
        if in_spoken >= 16 and _RE_VERIFY_SCRIPT_HDR.search(str(raw_full_out or "")) is None:
            if out_spoken < int(in_spoken * 0.60) or _trigram_overlap_ratio(adapt_sec, repaired) < 0.25:
                return False, [], ""
        # P1-8 fix: Support full-name and JA cast aliases via `match_speaker_to_character` fallback
        if mode == "multi" and (allowed_spk_norm or cast_ids_low):
            for ln in repaired.splitlines():
                s_ln = ln.strip()
                if not s_ln:
                    continue
                spk, body = _parse_speaker_prefix(s_ln)
                if spk is None or not body.strip():
                    return False, [], ""
                if not _is_allowed_multi_speaker(
                    spk,
                    allowed_spk_norm=allowed_spk_norm,
                    cast_list=cast_list,
                    cast_ids_low=cast_ids_low,
                ):
                    return False, [], ""
        # P1-9 fix: Strictly forbid increasing objective error count OR introducing new truncation/syntax/lang errors!
        pre_err_n = sum(1 for i in pre_issues if i.severity == "error")
        post_issues_f = diagnose_adapted_script(
            repaired,
            original_text=core_orig,
            script_mode=mode,
            char_data=char_data,
            cast=cast_list if mode == "multi" else None,
            characters=characters,
            reply_lang=eff_lang,
            target_engine=target_engine,
            info_retention=eff_retention,
        )
        post_err_n = sum(1 for i in post_issues_f if i.severity == "error")
        if post_err_n > pre_err_n:
            return False, [], ""
        _strict_cats = frozenset({"truncation", "tag_syntax", "language_mix"})
        pre_strict = {i.category for i in pre_issues if i.severity == "error" and i.category in _strict_cats}
        post_strict = {i.category for i in post_issues_f if i.severity == "error" and i.category in _strict_cats}
        if post_strict - pre_strict:
            return False, [], ""
        if is_abruptly_truncated_script(repaired, script_mode=mode) and (
            not is_abruptly_truncated_script(adapt_sec, script_mode=mode)
        ):
            return False, [], ""
        return True, sec_fixes, repaired

    def _run_fallback1_full_rewrite(
        idx: int,
        core_orig: str,
        nb_ctx: str,
        adapt_sec: str,
        prev_tail: str,
        sec_issues: Sequence[ScriptDiagnosticIssue],
    ) -> tuple[bool, list[str], str]:
        full_prompt = build_script_verification_prompt(
            adapt_sec,
            original_section=core_orig,
            neighbor_context=nb_ctx,
            script_mode=mode,
            char_data=char_data,
            cast=cast_list if mode == "multi" else None,
            reply_lang=eff_lang,
            persona_variant=eff_variant,
            info_retention=eff_retention,
            dialogue_style=eff_style,
            explanation_depth=eff_depth,
            custom_instruction=eff_custom,
            target_engine=target_engine,
            trait_profile=trait_profile,
            trait_profiles_by_char=trait_profiles_by_char,
            local_issues=sec_issues,
            section_index=idx,
            total_sections=total,
            rolling_context=prev_tail,
            browser_safe_word_tags=use_browser_safe_tags,
        )
        full_tok_cap = max(3072, min(14336, int(len(adapt_sec) * 3.0) + 800))
        full_raw = _invoke_verify_llm(
            full_prompt,
            token_cap=full_tok_cap,
            early_sentinel=_VERIFY_FULL_EARLY_END_SENTINEL,
        )
        if _is_cancelled():
            raise ScriptAdaptationCancelledError("대본 검증이 취소되었습니다.")
        return _validate_legacy_full_rewrite(full_raw, adapt_sec, core_orig, sec_issues, idx)

    def _verify_one_section(idx: int, core_orig: str, nb_ctx: str, adapt_sec: str, prev_tail: str) -> tuple[str, list[str], bool]:
        if _is_cancelled():
            raise ScriptAdaptationCancelledError("대본 검증이 취소되었습니다.")

        # C5 fix: diagnose strictly against `core_orig` (NEVER padded neighbor context!)
        sec_issues = diagnose_adapted_script(
            adapt_sec,
            original_text=core_orig,
            script_mode=mode,
            char_data=char_data,
            cast=cast_list if mode == "multi" else None,
            characters=characters,
            reply_lang=eff_lang,
            target_engine=target_engine,
            info_retention=eff_retention,
        )
        blocks = _build_verification_blocks(adapt_sec, script_mode=mode)
        if not blocks:
            return adapt_sec, [], False

        patch_prompt = build_script_patch_verification_prompt(
            blocks,
            original_section=core_orig,
            neighbor_context=nb_ctx,
            script_mode=mode,
            char_data=char_data,
            cast=cast_list if mode == "multi" else None,
            reply_lang=eff_lang,
            persona_variant=eff_variant,
            info_retention=eff_retention,
            dialogue_style=eff_style,
            explanation_depth=eff_depth,
            custom_instruction=eff_custom,
            target_engine=target_engine,
            trait_profile=trait_profile,
            trait_profiles_by_char=trait_profiles_by_char,
            local_issues=sec_issues,
            section_index=idx,
            total_sections=total,
            rolling_context=prev_tail,
            browser_safe_word_tags=use_browser_safe_tags,
        )
        patch_tok_cap = max(2048, min(8192, int(len(adapt_sec) * 1.8) + 800))
        raw_out = _invoke_verify_llm(
            patch_prompt,
            token_cap=patch_tok_cap,
            early_sentinel=_VERIFY_PATCH_EARLY_END_SENTINEL,
        )
        if _is_cancelled():
            raise ScriptAdaptationCancelledError("대본 검증이 취소되었습니다.")

        # Path 1: Red-Pen Block-Patch format (primary fast path)
        if _is_patch_format_output(raw_out):
            ok_patch, patch_fixes, patched_text, _rej_reason = _parse_and_apply_verification_patch(
                raw_out,
                blocks,
                script_mode=mode,
                allowed_speakers=allowed_speakers,
                target_engine=target_engine,
                original_core=core_orig,
                char_data=char_data,
                cast_list=cast_list if mode == "multi" else None,
                characters=characters,
                reply_lang=eff_lang,
                info_retention=eff_retention,
                pre_issues=sec_issues,
            )
            if ok_patch:
                return patched_text, patch_fixes, False

            # Fallback 1: Per-section legacy full-section surgical rewrite
            ok_fb1, fb1_fixes, fb1_text = _run_fallback1_full_rewrite(
                idx, core_orig, nb_ctx, adapt_sec, prev_tail, sec_issues
            )
            if ok_fb1:
                return fb1_text, fb1_fixes, False
        else:
            # Model (or legacy test double) directly returned full-section `=== 교정 대본 ===` format
            ok_direct, direct_fixes, direct_text = _validate_legacy_full_rewrite(
                raw_out, adapt_sec, core_orig, sec_issues, idx
            )
            if ok_direct:
                return direct_text, direct_fixes, False
            # P0-6 fix: If model returned garbled non-`=== 교정 대본 ===` output, attempt Fallback 1 before Fallback 2
            if _RE_VERIFY_SCRIPT_HDR.search(str(raw_out or "")) is None:
                ok_fb1, fb1_fixes, fb1_text = _run_fallback1_full_rewrite(
                    idx, core_orig, nb_ctx, adapt_sec, prev_tail, sec_issues
                )
                if ok_fb1:
                    return fb1_text, fb1_fixes, False

        # Fallback 2: Deterministic fixes + intelligent spoken-length safety floor + safety protection note
        safe_text = _apply_safe_deterministic_fixes(
            adapt_sec,
            script_mode=mode,
            target_engine=target_engine,
        )
        fallback_note = f"[안전 보호] 구간 {idx}의 AI 출력이 안전 기준을 벗어나 자동 규칙 교정만 안전 적용했습니다."
        return safe_text, [fallback_note], True

    verified_parts_ordered: list[str] = [""] * total
    fixes_by_sec: list[list[str]] = [[] for _ in range(total)]
    fb2_by_sec: list[bool] = [False] * total

    if eff_workers <= 1 or total <= 1:
        rolling_ctx = ""
        for idx, (core_orig, nb_ctx, adapt_sec) in enumerate(aligned_triples, start=1):
            if _is_cancelled():
                raise ScriptAdaptationCancelledError("대본 검증이 취소되었습니다.")
            start_pct = 5.0 + ((idx - 1) / total) * 90.0
            _emit_progress(
                idx - 1,
                start_pct,
                f"🔍 {subject_lbl} 빨간펜 검증·교정 중... ({idx}/{total} 구간 · {len(adapt_sec):,}자)",
            )
            sec_text, sec_fixes, used_fb2 = _verify_one_section(idx, core_orig, nb_ctx, adapt_sec, rolling_ctx)
            verified_parts_ordered[idx - 1] = sec_text
            fixes_by_sec[idx - 1] = sec_fixes
            fb2_by_sec[idx - 1] = used_fb2
            rolling_ctx = _extract_rolling_tail(sec_text, max_chars=450)
            done_pct = 5.0 + (idx / total) * 90.0
            _emit_progress(
                idx,
                done_pct,
                f"✅ 구간 {idx}/{total} 검증·교정 완료!" if idx < total else "🔍 최종 무결성 재점검 중...",
            )
    else:
        # Parallel verification windows with read-only `prev_section_tail` (~450 chars) and fail-fast abort!
        completed_count = [0]
        first_exc: list[BaseException | None] = [None]

        def _parallel_job(idx: int) -> tuple[int, str, list[str], bool]:
            try:
                core_orig, nb_ctx, adapt_sec = aligned_triples[idx - 1]
                prev_tail = (
                    _extract_rolling_tail(aligned_triples[idx - 2][2], max_chars=450)
                    if idx > 1
                    else ""
                )
                sec_text, sec_fixes, used_fb2 = _verify_one_section(idx, core_orig, nb_ctx, adapt_sec, prev_tail)
                return idx, sec_text, sec_fixes, used_fb2
            except BaseException:
                # P1-7 fix: Signal abort IMMEDIATELY inside worker thread before returning to pool!
                abort_ev.set()
                raise

        with ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="ScriptVerifyWorker") as pool:
            futs = {pool.submit(_parallel_job, i): i for i in range(1, total + 1)}
            for fut in as_completed(futs):
                try:
                    idx_done, sec_text, sec_fixes, used_fb2 = fut.result()
                    verified_parts_ordered[idx_done - 1] = sec_text
                    fixes_by_sec[idx_done - 1] = sec_fixes
                    fb2_by_sec[idx_done - 1] = used_fb2
                    completed_count[0] += 1
                    done_pct = 5.0 + (completed_count[0] / total) * 90.0
                    _emit_progress(
                        completed_count[0],
                        done_pct,
                        f"✅ {completed_count[0]}/{total} 구간 검증 완료 (병렬 {eff_workers}창)"
                        if completed_count[0] < total
                        else "🔍 최종 무결성 재점검 중...",
                    )
                except BaseException as exc:
                    abort_ev.set()
                    if first_exc[0] is None:
                        first_exc[0] = exc
                    for pending_f in futs:
                        pending_f.cancel()
        if first_exc[0] is not None:
            raise first_exc[0]

    # G9: Cross-section seam deduplication + P2-17 original inter-section separator preservation
    deduped_parts = _dedup_cross_section_seams(verified_parts_ordered, script_mode=mode)
    if len(deduped_parts) == len(aligned_triples) and len(section_seps) == len(deduped_parts) - 1:
        rejoined_pieces: list[str] = []
        for p_idx, part in enumerate(deduped_parts):
            if not str(part or "").strip():
                continue
            if rejoined_pieces:
                rejoined_pieces.append(section_seps[p_idx - 1])
            rejoined_pieces.append(part)
        final_text = "".join(rejoined_pieces).strip()
    else:
        final_text = "\n\n".join(p for p in deduped_parts if p).strip()
    changed = final_text != raw_adapted

    all_ai_fixes: list[str] = []
    seen_fixes: set[str] = set()
    for idx, sec_fixes in enumerate(fixes_by_sec, start=1):
        for fx in sec_fixes:
            clean_fx = fx if (total == 1 or fx.startswith("[안전 보호]")) else f"(구간 {idx}) {fx}"
            if clean_fx not in seen_fixes:
                seen_fixes.add(clean_fx)
                all_ai_fixes.append(clean_fx)

    fallback_section_count = sum(1 for flag in fb2_by_sec if flag)
    fallback_local_only = bool(fb2_by_sec) and all(fb2_by_sec)

    remaining_issues = diagnose_adapted_script(
        final_text,
        original_text=clean_orig,
        script_mode=mode,
        char_data=char_data,
        cast=cast_list if mode == "multi" else None,
        characters=characters,
        reply_lang=eff_lang,
        target_engine=target_engine,
        info_retention=eff_retention,
    )

    summary = _build_verification_summary_text(
        changed=changed,
        local_issues=global_local_issues,
        ai_fixes=all_ai_fixes,
        remaining_issues=remaining_issues,
        used_original_reference=bool(clean_orig),
        fallback_local_only=fallback_local_only,
        fallback_section_count=fallback_section_count,
    )

    _emit_progress(total, 100.0, summary)

    return ScriptVerificationResult(
        corrected_text=final_text,
        changed=changed,
        local_issues=global_local_issues,
        ai_fixes=all_ai_fixes,
        remaining_issues=remaining_issues,
        summary=summary,
        sections_checked=total,
        used_original_reference=bool(clean_orig),
        fallback_local_only=fallback_local_only,
    )


__all__ = [
    "PERSONA_VARIANT_CHOICES",
    "ADAPTATION_INTENSITY_CHOICES",
    "INFO_RETENTION_CHOICES",
    "DIALOGUE_STYLE_CHOICES",
    "EXPLANATION_DEPTH_CHOICES",
    "VALID_PERSONA_VARIANTS",
    "VALID_ADAPTATION_INTENSITIES",
    "VALID_INFO_RETENTIONS",
    "VALID_DIALOGUE_STYLES",
    "VALID_EXPLANATION_DEPTHS",
    "DEFAULT_INFO_RETENTION",
    "DEFAULT_DIALOGUE_STYLE",
    "DEFAULT_EXPLANATION_DEPTH",
    "MAX_CUSTOM_INSTRUCTION_CHARS",
    "VALID_THINKING_LEVELS",
    "TONE_RETURN_TAG",
    "TRANSIENT_STRONG_CUES",
    "KOREAN_ACTING_TAGS",
    "CANONICAL_CUE_TO_KO_TAG",
    "SAFE_COLAB_S2PRO_TAGS",
    "DRAMA3_WORD_TAGS",
    "DRAMA3_WORD_TAG_SET",
    "DRAMA3_NONVERBAL_TAGS",
    "DRAMA3_NONVERBAL_TAG_SET",
    "MIN_MULTICHAR_CAST",
    "MAX_MULTICHAR_CAST",
    "ScriptAdaptationCancelledError",
    "ScriptBlock",
    "ScriptDiagnosticIssue",
    "ScriptVerificationResult",
    "DialogueTurn",
    "ParsedMultiCharScript",
    "MultiSpeakerScene",
    "canonicalize_acting_tag",
    "is_transient_strong_acting_tag",
    "enforce_acting_tag_scope_guard",
    "is_llm_meta_chatter_line",
    "strip_llm_conversational_chatter",
    "is_abruptly_truncated_script",
    "strip_drama3_word_tag_wrappers",
    "sanitize_drama3_acting_text",
    "extract_acting_tag_spans",
    "parse_inline_acting_tags",
    "strip_acting_tags_for_display_stats",
    "strip_inline_acting_tags",
    "resolve_acting_prosody_for_engine",
    "apply_safe_tag_to_spoken_text",
    "render_segment_for_engine",
    "normalize_persona_variant",
    "normalize_adaptation_intensity",
    "normalize_info_retention",
    "normalize_dialogue_style",
    "normalize_explanation_depth",
    "resolve_adaptation_axes",
    "derive_legacy_adaptation_intensity",
    "sanitize_custom_instruction",
    "split_script_into_adaptation_sections",
    "build_character_adaptation_profile",
    "build_script_adaptation_prompt",
    "adapt_script_for_character",
    "diagnose_adapted_script",
    "apply_deterministic_script_fixes",
    "build_script_verification_prompt",
    "build_script_patch_verification_prompt",
    "verify_and_fix_adapted_script",
    "match_speaker_to_character",
    "parse_multicharacter_script",
    "split_multicharacter_scenes",
    "build_multicharacter_adaptation_prompt",
    "adapt_multicharacter_script_with_gemini",
    "GEMINI_API_MODELS",
    "GEMINI_BROWSER_MODELS",
    "GEMINI_THINKING_LEVELS",
]
