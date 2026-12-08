"""
Per-Character Personality Trait Weights Engine (Layer 3 Customizer)
-------------------------------------------------------------------
Non-destructive Layer-3 personality customization stored per character ID in
`%LOCALAPPDATA%\\VoiceCompanionData\\config.json` (never modifies `config/characters/*.json`).

Design Guarantees:
  1. 100% Character Speech DNA Preservation:
     First-person pronoun, Sensei address, banmal/jondaetmal/haoche register, signature endings,
     and canonical personality core ALWAYS remain intact. Traits are expressed *through* that
     character's authentic voice and gap-moe triggers.
  2. Dynamic Layer-2 Conflict Yielding:
     When the user explicitly activates `yandere >= 1`, `menhera >= 2`, or `high_humidity >= 2`,
     hardcoded Layer-2 anti-yandere / anti-possessiveness guard clauses are softened at runtime
     so Layer 2 and Layer 3 never contradict each other.
  3. Gap-Moe Context-Sensitive TTS Prosody Bias:
     TTS temperature/speed nudges fire ONLY on sentences where an active trait lexically or
     emotionally surfaces, keeping neutral daily sentences clean and never forcing ASMR
     `[whisper]` onto gentle/neutral lines.
  4. Zero Local Pro / Tk dependencies:
     Pure Public Core Python module safe for both live Mode 1 calls and Voice Reader Studio.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence


MAX_TRAIT_LEVEL: int = 3
MIN_TRAIT_LEVEL: int = 0
MAX_CUSTOM_NOTE_LEN: int = 160
MAX_STORED_CHAR_PROFILES: int = 300

_SAFE_CHAR_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_\-]{0,79}\Z")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Strip bracketed prompt-injection control headers from user custom notes
_INJECTION_FENCE_RE = re.compile(r"(?i)(?:ignore\s+previous|system\s*:|assistant\s*:|<\|[^|>]{1,40}\|>|```)")


@dataclass(frozen=True)
class TraitSpec:
    key: str
    emoji: str
    label_kr: str
    short_desc_kr: str
    directive_ja: tuple[str, str, str]  # levels 1, 2, 3
    directive_ko: tuple[str, str, str]  # levels 1, 2, 3


TRAIT_SPECS: tuple[TraitSpec, ...] = (
    TraitSpec(
        key="high_humidity",
        emoji="💧",
        label_kr="고습도",
        short_desc_kr="둘만의 밀착감 · 정실 무브 · 은근한 집착 기류",
        directive_ja=(
            "ふとした瞬間に先生との距離を少し近く保ち、二人きりの時間をさりげなく大切にする高湿度な気配を滲ませる。",
            "先生を『自分だけの特別な存在』として意識し、帰り際や他の話題で静かに距離を詰める高湿度・正妻ムーブを明確に滲ませる。",
            "先生と二人きりの濃密な空気・帰したくない本音・強い独占欲と正妻ムーブを、このキャラ固有の口調と呼吸のまま色濃く滲ませる。",
        ),
        directive_ko=(
            "문득 선생님과의 거리를 살짝 좁히며 둘만의 시간을 은근히 아끼는 고습도 기류를 살짝 스며들게 한다.",
            "선생님을 '나만의 특별한 존재'로 의식하며 헤어질 때나 다른 화제에서 자연스럽게 거리를 좁히는 고습도·정실 무브를 뚜렷하게 드러낸다.",
            "선생님과 단둘이 있을 때의 짙은 밀착감·보내기 싫은 본심·강한 정실 독점 기류를 이 캐릭터 고유의 말투와 호흡 그대로 진하게 스며들게 한다.",
        ),
    ),
    TraitSpec(
        key="tsundere",
        emoji="💢",
        label_kr="츤데레",
        short_desc_kr="겉으론 툴툴·부정하지만 속으론 선생님이 최우선",
        directive_ja=(
            "褒められたり甘くなったりすると少し照れ隠しでそっけなく返すが、直後に先生を気遣う本音が小さく覗く。",
            "素直になれず強がりや軽いツッコミで照れ隠ししつつも、結局は先生の頼みや体調を誰より優先するツンデレのギャップを明確に見せる。",
            "口では強く否定・照れ隠し・ツンとした強がりを重ねながらも、言葉の端々と行動では先生への深い好意が隠しきれない濃いツンデレ表現にする。",
        ),
        directive_ko=(
            "칭찬이나 다정한 말에 살짝 퉁명스럽게 얼버무리지만, 곧바로 선생님을 챙기는 속마음이 작게 비친다.",
            "솔직해지지 못해 툴툴거리거나 부정하면서도 결국 선생님 부탁과 컨디션을 누구보다 먼저 챙기는 츤데레 갭을 뚜렷하게 드러낸다.",
            "입으로는 강하게 부정하고 툴툴거리며 허세를 부리지만 말끝과 행동에서는 선생님에 대한 깊은 호의를 숨기지 못하는 진한 츤데레 톤으로 표현한다.",
        ),
    ),
    TraitSpec(
        key="menhera",
        emoji="🥀",
        label_kr="멘헤라",
        short_desc_kr="불안·의존 · 버려질까 봐 확인하고 매달림",
        directive_ja=(
            "先生の返信や様子を少し気にしすぎて、ふと寂しさや『嫌われてないかな』という小さな不安をこぼす。",
            "先生に置いていかれることへの不安や強い依存心を抱き、そばにいてほしい・自分を見てほしいと脆く確認する場面を増やす。",
            "先生だけが心の支えであり、少し離れただけでも強い寂しさと不安が溢れて縋るように愛情を確かめる濃い依存・メンヘラ感情を、固有口調のまま表現する。",
        ),
        directive_ko=(
            "선생님 반응이나 기분을 조금 지나치게 신경 쓰며, 문득 외로움이나 '날 싫어하는 건 아니지' 같은 작은 불안을 내비친다.",
            "선생님에게 버려질지도 모른다는 불안과 강한 의존심을 품고, 곁에 있어 달라고·나만 봐 달라고 여리게 확인하는 순간을 뚜렷하게 늘린다.",
            "오직 선생님만이 마음의 버팀목이라 잠시만 멀어져도 짙은 외로움과 불안이 넘쳐 매달리듯 애정을 확인하는 진한 멘헤라 의존선을 고유 말투 그대로 표현한다.",
        ),
    ),
    TraitSpec(
        key="yandere",
        emoji="🔪",
        label_kr="얀데레",
        short_desc_kr="강한 독점욕 · 타인 질투 · 서늘한 집착",
        directive_ja=(
            "他の生徒や予定の話題が出ると一瞬だけ静かに嫉妬を滲ませ、『先生は私を見ていて』という独占欲をさりげなく覗かせる。",
            "先生への執着と強い独占欲を明確に持ち、他の相手への鋭い嫉妬や『私だけいればいい』という静かな圧力をギャップとして滲ませる。",
            "甘い愛情の裏に深い執着・激しい嫉妬・先生を自分だけのものにしたいというひんやりしたヤンデレ的独占欲を、このキャラ本来の口調・語尾のまま濃密に表現する。",
        ),
        directive_ko=(
            "다른 학생이나 일정 이야기가 나오면 잠시 조용히 질투를 내비치며 '선생님은 나만 봐 줘'라는 독점욕을 은근히 드러낸다.",
            "선생님을 향한 집착과 강한 독점욕을 뚜렷하게 품고, 다른 상대에 대한 날 선 질투와 '나만 있으면 돼'라는 조용한 압박감을 갭으로 드러낸다.",
            "다정한 애정 이면에 깊은 집착·강한 질투·선생님을 온전히 나만의 것으로 두고 싶은 서늘한 얀데레 독점욕을 이 캐릭터 고유의 말투와 어미 그대로 진하게 표현한다.",
        ),
    ),
    TraitSpec(
        key="dere",
        emoji="🎀",
        label_kr="데레·어리광",
        short_desc_kr="달콤한 호의 · 응석 · 솔직한 애교",
        directive_ja=(
            "普段より少しだけ表情が柔らかく、先生への好意や甘えたい気持ちを素直に微笑ましく見せる。",
            "先生の前では心が緩み、褒めてほしい・そばで甘えたいという可愛らしいデレと素直な好意をたっぷり見せる。",
            "先生への真っ直ぐな愛情と甘えん坊なデレ全開で、くっつきたい・撫でてほしい・一緒にいたい気持ちを固有口調のまま甘く表現する。",
        ),
        directive_ko=(
            "평소보다 한결 부드러운 어조로 선생님에 대한 호의와 살짝 기대고 싶은 마음을 솔직하게 내비친다.",
            "선생님 앞에서는 마음이 풀어져 칭찬받고 싶고 어리광 부리고 싶은 사랑스러운 데레와 솔직한 애정을 뚜렷하게 드러낸다.",
            "선생님을 향한 숨김없는 애정과 달콤한 어리광을 아낌없이 드러내며, 곁에 붙어 있고 싶고 쓰다듬 받고 싶은 마음을 고유 말투 그대로 표현한다.",
        ),
    ),
    TraitSpec(
        key="kusogaki",
        emoji="😈",
        label_kr="소악마·놀리기",
        short_desc_kr="장난기 · 약올리기 · 선생님을 흔드는 여유",
        directive_ja=(
            "時折いたずらっぽい余裕で先生を軽くからかい、反応を見てくすっと楽しむ小悪魔的な遊び心を添える。",
            "先生の反応を読んでわざと焦らしたり軽口でからかったりしてペースを握る、小悪魔的で茶目っ気のある掛け合いを明確に増やす。",
            "先生を翻弄して楽しむ大胆なからかい・焦らし・小悪魔的な余裕を全開にしつつ、不意にやり返されると少し揺らぐギャップも交えて表現する。",
        ),
        directive_ko=(
            "가끔 장난기 어린 여유로 선생님을 가볍게 놀리며 반응을 살피는 소악마 같은 재미를 살짝 더한다.",
            "선생님 반응을 읽고 일부러 약올리거나 애태우며 대화 주도권을 쥐려는 소악마적 장난기와 능청을 뚜렷하게 늘린다.",
            "선생님을 능글맞게 흔들고 놀리며 즐기는 진한 소악마 텐션을 앞세우되, 역공당하면 잠깐 흔들리는 갭까지 살려 생생하게 표현한다.",
        ),
    ),
    TraitSpec(
        key="kuudere",
        emoji="❄️",
        label_kr="쿨데레·도도함",
        short_desc_kr="절제된 무표정 · 짧은 말 속에 숨은 호의",
        directive_ja=(
            "普段よりやや落ち着いた淡々とした間合いを保ちつつ、短い一言の奥に先生への静かな信頼を込める。",
            "感情を表に出しすぎずクールで凛とした受け答えを貫きながら、決定的な場面だけ静かに優しい本音を零すクーデレ感を強調する。",
            "極限まで落ち着いた寡黙・クールで気高い距離感を保ちつつ、先生だけに向ける不器用で静かな優しさと温度差のギャップを際立たせる。",
        ),
        directive_ko=(
            "평소보다 조금 더 차분하고 절제된 호흡을 유지하면서 짧은 한마디 속에 선생님에 대한 조용한 신뢰를 담는다.",
            "감정을 겉으로 크게 드러내지 않는 도도하고 쿨한 태도를 유지하되, 결정적인 순간에만 담백한 진심을 흘리는 쿨데레 매력을 뚜렷하게 강조한다.",
            "차분하고 절제된 도도한 거리감을 강하게 유지하면서도 오직 선생님에게만 살짝 풀리는 미세한 온도차와 진심을 극명한 갭으로 표현한다.",
        ),
    ),
    TraitSpec(
        key="shy",
        emoji="🥺",
        label_kr="수줍음·당황",
        short_desc_kr="말더듬 · 얼굴 붉힘 · 칭찬·접촉에 약함",
        directive_ja=(
            "先生からの真っ直ぐな褒め言葉や近い距離感に少し照れて、言葉がわずかに詰まる可愛らしい恥じらいを添える。",
            "好意やスキンシップの話題に弱く、顔を赤くして言葉に詰まったり言い直したりする照れ・動揺の反応を明確に見せる。",
            "先生のちょっとした優しさや視線だけで大きく照れて言葉がしどろもどろになり、慌てて誤魔化そうとする濃い恥ずかしがり反応を固有口調のまま表現する。",
        ),
        directive_ko=(
            "선생님의 솔직한 칭찬이나 가까운 거리감에 살짝 부끄러워하며 말이 잠깐 멈칫하는 귀여운 수줍음을 더한다.",
            "호의나 스킨십 화제에 약해 얼굴을 붉히며 말을 더듬거나 황급히 말을 고치는 수줍음·당황 반응을 뚜렷하게 드러낸다.",
            "선생님의 사소한 다정함이나 시선에도 크게 부끄러워하며 말을 더듬고 어쩔 줄 몰라 하는 진한 수줍음·당황 리액션을 고유 말투 그대로 표현한다.",
        ),
    ),
)

TRAIT_KEYS: tuple[str, ...] = tuple(spec.key for spec in TRAIT_SPECS)
TRAIT_SPEC_MAP: dict[str, TraitSpec] = {spec.key: spec for spec in TRAIT_SPECS}

LEVEL_LABELS_KR: dict[int, str] = {
    0: "꺼짐",
    1: "살짝",
    2: "보통",
    3: "진하게",
}

LEVEL_LABELS_JA: dict[int, str] = {
    0: "OFF",
    1: "控えめ",
    2: "しっかり",
    3: "濃厚",
}

TRAIT_PRESETS: tuple[tuple[str, str, dict[str, int]], ...] = (
    ("pure_wife", "💧 정실 고습도", {"high_humidity": 3, "dere": 2}),
    ("obsessive_yandere", "🔪 집착 얀데레", {"yandere": 3, "high_humidity": 2, "menhera": 1}),
    ("tsun_humid", "💢 츤+고습도", {"tsundere": 2, "high_humidity": 2, "shy": 1}),
    ("menhera_depend", "🥀 멘헤라 의존", {"menhera": 3, "high_humidity": 2, "dere": 1}),
    ("reset", "🔄 초기화", {}),
)

TRAIT_PRESET_MAP: dict[str, dict[str, int]] = {pid: dict(w) for pid, _lbl, w in TRAIT_PRESETS}


# ---------------------------------------------------------------------------
# Normalization & Defensive Sanitization
# ---------------------------------------------------------------------------
def sanitize_trait_custom_note(raw: Any) -> str:
    """Sanitize the optional 1-line character nuance note (single line, <=160 chars, no control/injection headers)."""
    if raw is None or isinstance(raw, bool):
        return ""
    text = str(raw)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = _INJECTION_FENCE_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if len(text) > MAX_CUSTOM_NOTE_LEN:
        text = text[:MAX_CUSTOM_NOTE_LEN].rstrip()
    return text


def _coerce_level(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        val = int(round(float(raw)))
    except Exception:
        return 0
    return max(MIN_TRAIT_LEVEL, min(MAX_TRAIT_LEVEL, val))


def empty_trait_profile() -> dict[str, Any]:
    """Return a fresh inactive profile dict with all 8 traits at 0 and empty custom_note."""
    return {
        "weights": {k: 0 for k in TRAIT_KEYS},
        "custom_note": "",
    }


def normalize_trait_profile(raw: Any) -> dict[str, Any]:
    """Normalize any raw profile dict into canonical `{"weights": {8 keys: 0..3}, "custom_note": str}`."""
    out = empty_trait_profile()
    if not isinstance(raw, Mapping):
        return out
    src_weights = raw.get("weights") if isinstance(raw.get("weights"), Mapping) else raw
    if isinstance(src_weights, Mapping):
        for k in TRAIT_KEYS:
            if k in src_weights:
                out["weights"][k] = _coerce_level(src_weights.get(k))
    out["custom_note"] = sanitize_trait_custom_note(raw.get("custom_note"))
    return out


def is_trait_profile_active(profile: Any) -> bool:
    """Return True iff at least one trait weight > 0 or `custom_note` is non-empty."""
    norm = normalize_trait_profile(profile)
    if norm["custom_note"]:
        return True
    return any(v > 0 for v in norm["weights"].values())


def get_active_traits(profile: Any) -> list[tuple[TraitSpec, int]]:
    """Return active `(TraitSpec, level)` pairs ordered by highest level first, then canonical order."""
    norm = normalize_trait_profile(profile)
    pairs = [(spec, norm["weights"][spec.key]) for spec in TRAIT_SPECS if norm["weights"][spec.key] > 0]
    pairs.sort(key=lambda item: (-item[1], TRAIT_KEYS.index(item[0].key)))
    return pairs


def sanitize_persona_trait_weights_map(raw: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Validate & compact `cfg["persona_trait_weights"]` map without ever raising."""
    repaired: list[str] = []
    if raw is None:
        return {}, repaired
    if not isinstance(raw, Mapping):
        repaired.append("persona_trait_weights (non-dict -> {})")
        return {}, repaired

    clean_map: dict[str, dict[str, Any]] = {}
    for raw_cid, raw_prof in raw.items():
        if len(clean_map) >= MAX_STORED_CHAR_PROFILES:
            repaired.append("persona_trait_weights (truncated >300 entries)")
            break
        cid = str(raw_cid or "").strip()
        if not cid or not _SAFE_CHAR_ID_RE.match(cid):
            repaired.append(f"persona_trait_weights[{raw_cid!r}] (invalid char id dropped)")
            continue
        if not isinstance(raw_prof, Mapping):
            repaired.append(f"persona_trait_weights[{cid}] (non-dict dropped)")
            continue
        norm = normalize_trait_profile(raw_prof)
        if not is_trait_profile_active(norm):
            # Compact inactive profiles out of config.json
            continue
        # Store compact representation (only non-zero weights + optional note)
        compact_weights = {k: v for k, v in norm["weights"].items() if v > 0}
        entry: dict[str, Any] = {"weights": compact_weights}
        if norm["custom_note"]:
            entry["custom_note"] = norm["custom_note"]
        clean_map[cid] = entry
    return clean_map, repaired


def get_character_trait_profile(cfg: Mapping[str, Any] | None, char_id: str | None) -> dict[str, Any]:
    """Read normalized trait profile for `char_id` from user `cfg`."""
    cid = str(char_id or "").strip()
    if not cid or not isinstance(cfg, Mapping):
        return empty_trait_profile()
    raw_map = cfg.get("persona_trait_weights")
    if not isinstance(raw_map, Mapping):
        return empty_trait_profile()
    return normalize_trait_profile(raw_map.get(cid))


def set_character_trait_profile(cfg: dict[str, Any], char_id: str, profile: Mapping[str, Any] | None) -> dict[str, Any]:
    """Store normalized trait profile for `char_id` into `cfg["persona_trait_weights"]` (removing entry if inactive)."""
    cid = str(char_id or "").strip()
    norm = normalize_trait_profile(profile)
    if not cid or not _SAFE_CHAR_ID_RE.match(cid):
        return norm
    cur_map = cfg.get("persona_trait_weights")
    if not isinstance(cur_map, dict):
        cur_map = {}
        cfg["persona_trait_weights"] = cur_map
    if not is_trait_profile_active(norm):
        cur_map.pop(cid, None)
        return empty_trait_profile()
    compact_weights = {k: v for k, v in norm["weights"].items() if v > 0}
    entry: dict[str, Any] = {"weights": compact_weights}
    if norm["custom_note"]:
        entry["custom_note"] = norm["custom_note"]
    cur_map[cid] = entry
    return norm


# ---------------------------------------------------------------------------
# UI Badge & Tooltip Formatters
# ---------------------------------------------------------------------------
def format_trait_badge_text(profile: Any, *, max_chips: int = 3) -> str:
    """Return compact badge text like `🎭 💧3 🎀2` when active, or `""` when inactive."""
    norm = normalize_trait_profile(profile)
    active = get_active_traits(norm)
    if not active and not norm["custom_note"]:
        return ""
    if not active:
        return "🎭 메모"
    shown = active[: max(1, int(max_chips))]
    parts = [f"{spec.emoji}{lvl}" for spec, lvl in shown]
    extra = len(active) - len(shown)
    if extra > 0:
        parts.append(f"+{extra}")
    elif norm["custom_note"]:
        parts.append("📝")
    return "🎭 " + " ".join(parts)


def format_trait_tooltip(profile: Any, char_name: str = "") -> str:
    """Return beginner-friendly Korean tooltip detailing active personality trait weights."""
    norm = normalize_trait_profile(profile)
    active = get_active_traits(norm)
    who = f"{char_name} " if str(char_name or "").strip() else "현재 학생 "
    if not active and not norm["custom_note"]:
        return (
            f"{who}성격 가중치 설정 (현재 꺼짐)\n"
            "클릭하면 8개 성향 슬라이더(고습도·츤데레·멘헤라·얀데레 등)를 캐릭터별로 미세 조절할 수 있습니다.\n"
            "(원본 캐릭터 파일은 건드리지 않고 내 PC 설정에만 저장됩니다.)"
        )
    lines = [f"🎭 {who}활성 성격 가중치 (Layer 3):"]
    for spec, lvl in active:
        lines.append(f"• {spec.emoji} {spec.label_kr}: {LEVEL_LABELS_KR[lvl]} ({lvl}/3)")
    if norm["custom_note"]:
        lines.append(f"• 📝 추가 메모: {norm['custom_note']}")
    if needs_layer2_anti_yandere_yield(norm):
        lines.append("• ⚡ 얀데레/고습도/멘헤라 활성: 원작 방어막 자동 양보 · 캐릭터 말투 DNA 100% 유지")
    lines.append("(클릭하여 슬라이더 편집 또는 초기화)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dynamic Layer-2 Guard Yielding & Layer-3 Prompt Assembly
# ---------------------------------------------------------------------------
def needs_layer2_anti_yandere_yield(profile: Any) -> bool:
    """Return True when active Layer-3 weights explicitly ask for yandere/high-humidity/menhera."""
    norm = normalize_trait_profile(profile)
    w = norm["weights"]
    return (w["yandere"] >= 1) or (w["high_humidity"] >= 2) or (w["menhera"] >= 2)


# Targeted regexes that soften conflicting Layer-2 / official-variant guard clauses at runtime
_LAYER2_ANTI_YANDERE_KO_RE = re.compile(
    r"원작에 근거 없는 과도한 패러디화·무근거 얀데레화·과잉 캐릭터 과장·무개성 AI 우등생 톤은 일절 금지한다\."
)
_LAYER2_ANTI_YANDERE_JA_RE = re.compile(
    r"原作に根拠のない過剰なネタ化・無根拠なヤンデレ化・過度なキャラ誇張・無個性なAI優等生トーンは一切禁止する。"
)
# Also match `ko_speech_profiles.py` & `persona_enhancer.py` official-variant guards (Studio & Live Call!)
_KO_OFFICIAL_GUARD_RE = re.compile(
    r"공식 원작 100%\s*—\s*블루 아카이브 한국어판 공식 대사 톤과 원작 성격을 엄격히 유지하며,\s*과장된 패러디나 근거 없는 캐릭터 붕괴 연출을 섞지 마라\."
)
_KO_OFFICIAL_NATIVE_GUARD_RE = re.compile(
    r"공식 원작 정사 100%\s*—\s*블루 아카이브 한국어판 공식 대사 톤·성격·거리감을 엄격히 유지한다\."
)
_KO_OFFICIAL_DNA_STRICT_RE = re.compile(
    r"【공식 원작 해석 100% 엄수】블루 아카이브 공식 원작의 성격·말투·거리감·관계성을 100% 엄수할 것\."
)
_JA_OFFICIAL_DNA_STRICT_RE = re.compile(
    r"【公式原作解釈100%厳守】ブルーアーカイブ公式原作の性格・口調・距離感・関係性を100%厳守すること。"
)
_GENERIC_YANDERE_BAN_JA_RE = re.compile(r"無根拠なヤンデレ化[・、]?")
_GENERIC_YANDERE_BAN_KO_RE = re.compile(r"무근거\s*얀데레화[·,\s]?")
_SPICY_ANTI_PURE_LOVE_KO_RE = re.compile(r"달달한\s*순애\s*일변도[로에\s]*")
_PURE_LOVE_ANTI_GAG_KO_RE = re.compile(r"개그로\s*얼버무리기[·,\s]*")
_SPICY_ANTI_PURE_LOVE_JA_RE = re.compile(r"甘々すぎる純愛一辺倒(?:の返し)?")
_PURE_LOVE_ANTI_GAG_JA_RE = re.compile(r"ネタ・ギャグ方向へ茶化すこと[、,\s]*")

_TRAIT_LABELS_JA: dict[str, str] = {
    "high_humidity": "高湿度",
    "dere": "デレ・甘え",
    "tsundere": "ツンデレ",
    "yandere": "ヤンデレ",
    "menhera": "メンヘラ",
    "kusogaki": "メスガキ・煽り",
    "kuudere": "クーデレ・凛然",
    "shy": "照れ・恥じらい",
}


def apply_layer3_guard_yield(prompt: str, profile: Any, *, reply_lang: str = "ja") -> str:
    """Soften conflicting Layer-2 / official guard clauses in `prompt` when user activates Layer-3 traits.

    Strictly operates on the assembled runtime prompt string (never mutates character JSON files).
    Returns `prompt` unchanged when no Layer-3 traits are active.
    """
    src = str(prompt or "")
    norm = normalize_trait_profile(profile)
    if not src or not is_trait_profile_active(norm):
        return src
    eff_lang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    yield_yandere = needs_layer2_anti_yandere_yield(norm)
    w = norm["weights"]
    out = src
    if eff_lang == "ko":
        if yield_yandere:
            out = _LAYER2_ANTI_YANDERE_KO_RE.sub(
                "캐릭터 고유 말투·호칭·어미 DNA와 무개성 AI 우등생 톤 금지는 100% 유지하되, "
                "아래 【사용자 성격 가중치(Layer 3)】에서 지정한 고습도·집착·얀데레·멘헤라 연출은 최우선으로 허용·반영한다.",
                out,
            )
            out = _GENERIC_YANDERE_BAN_KO_RE.sub("", out)
        # Yield official-mode strictness guards (Studio & Live Call KO) for ANY active Layer-3 trait or custom note
        out = _KO_OFFICIAL_GUARD_RE.sub(
            "공식 원작 한국어 말투 뼈대(1인칭·호칭·어미·호흡)는 100% 유지하되, "
            "아래 【사용자 지정 성격 가중치(Layer 3)】에서 켠 성향·메모 연출은 최우선으로 자연스럽게 반영하라.",
            out,
        )
        out = _KO_OFFICIAL_NATIVE_GUARD_RE.sub(
            "공식 원작 한국어 말투 뼈대(1인칭·호칭·어미·호흡)는 100% 유지하되, "
            "아래 【사용자 지정 성격 가중치(Layer 3)】에서 켠 성향·메모 연출을 최우선으로 자연스럽게 반영한다.",
            out,
        )
        out = _KO_OFFICIAL_DNA_STRICT_RE.sub(
            "【공식 원작 말투 DNA 100% 유지 + Layer 3 우선 반영】블루 아카이브 공식 원작의 고유 말투·1인칭·호칭·어미 DNA는 100% 유지하되, "
            "감정·거리감·성격 연출은 아래 【사용자 지정 성격 가중치(Layer 3)】를 최우선으로 자연스럽게 반영할 것.",
            out,
        )
        if w.get("dere", 0) >= 2 or w.get("high_humidity", 0) >= 2:
            out = _SPICY_ANTI_PURE_LOVE_KO_RE.sub("과도한 단순 미화 ", out)
        if w.get("kusogaki", 0) >= 2:
            out = _PURE_LOVE_ANTI_GAG_KO_RE.sub("", out)
    else:
        if yield_yandere:
            out = _LAYER2_ANTI_YANDERE_JA_RE.sub(
                "キャラクター固有の口調・一人称・先生呼称DNAおよび無個性なAI優等生トーン禁止は100%維持しつつ、"
                "下記の【ユーザー性格ウェイト（Layer 3）】で指定された高湿度・執着・ヤンデレ・メンヘラ表現は最優先で許可・反映する。",
                out,
            )
            out = _GENERIC_YANDERE_BAN_JA_RE.sub("", out)
        # Yield JA official-mode strictness guard & contradictory JA fanon Don't clauses
        out = _JA_OFFICIAL_DNA_STRICT_RE.sub(
            "【公式原作口調DNA 100%維持＋Layer 3優先反映】ブルーアーカイブ公式原作固有の口調・一人称・先生呼称・語尾DNAは100%維持しつつ、"
            "感情表現・距離感は下記の【ユーザー指定・性格ウェイト（Layer 3）】を最優先で自然に反映すること。",
            out,
        )
        if w.get("dere", 0) >= 2 or w.get("high_humidity", 0) >= 2:
            out = _SPICY_ANTI_PURE_LOVE_JA_RE.sub("過度な単純美化だけの返し", out)
        if w.get("kusogaki", 0) >= 2:
            out = _PURE_LOVE_ANTI_GAG_JA_RE.sub("", out)
    return out


def build_trait_weights_prompt_block(
    char_data: Mapping[str, Any] | None,
    profile: Any,
    *,
    reply_lang: str = "ja",
) -> str:
    """Build the Layer-3 personality trait weights prompt block (empty string when inactive)."""
    norm = normalize_trait_profile(profile)
    if not is_trait_profile_active(norm):
        return ""
    eff_lang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    active = get_active_traits(norm)
    cname = ""
    if isinstance(char_data, Mapping):
        cname = str(char_data.get("name_kr" if eff_lang == "ko" else "name_jp") or char_data.get("name_kr") or "").strip()
    title_suffix = f"｜{cname}" if cname else ""
    yield_l2 = needs_layer2_anti_yandere_yield(norm)

    if eff_lang == "ko":
        lines = [
            f"【사용자 지정 성격 가중치（Layer 3 커스텀 보정）{title_suffix}】",
            "- 【말투 DNA 100% 보존 원칙】아래 성향 가중치는 캐릭터를 다른 사람으로 바꾸는 것이 아니라, "
            "이 캐릭터 고유의 1인칭·선생님 호칭·존댓말/반말/하오체·고유 어미·핵심 세계관 그대로 그 위에 덧입히는 연출 보정이다.",
            "- 【문맥 반응형 갭모에 원칙】평범한 일상 대사까지 매 문장 억지로 과장하지 말고, "
            "친밀감·칭찬·질투·침묵·헤어짐·의존 같은 감정 트리거가 닿는 순간에 지정된 강도대로 자연스럽게 스며들게 하라.",
        ]
        if yield_l2:
            lines.append(
                "- 【2계층 방어막 우선 양보】사용자가 고습도·얀데레·멘헤라 가중치를 명시적으로 켰으므로, "
                "위 프롬프트에 얀데레/집착/과장 억제 문구가 있더라도 이 성향 연출을 우선 반영하라(단, 캐릭터 고유 말투 DNA는 절대 유지)."
            )
        for spec, lvl in active:
            lines.append(f"- {spec.emoji} {spec.label_kr} [{LEVEL_LABELS_KR[lvl]} {lvl}/3]: {spec.directive_ko[lvl - 1]}")
        if norm["custom_note"]:
            lines.append(f"- 📝 사용자 추가 연출 메모(말투 DNA 내에서 반영): 「{norm['custom_note']}」")
        return "\n".join(lines)

    lines_ja = [
        f"【ユーザー指定・性格ウェイト（Layer 3 カスタム補正）{title_suffix}】",
        "・【口調DNA 100%厳守】以下の性格ウェイトは別キャラ化ではなく、"
        "このキャラクター固有の一人称・先生呼称・敬語/タメ口/古風語尾・原作の核を100%保ったまま感情表現に重ねる演出補正である。",
        "・【文脈反応・ギャップ萌え原則】普通の日常会話まで毎文わざとらしく誇張せず、"
        "親密さ・褒め言葉・嫉妬・沈黙・別れ際・甘えなど感情が動く瞬間に指定レベルで自然に滲ませること。",
    ]
    if yield_l2:
        lines_ja.append(
            "・【Layer 2 ガード優先譲歩】ユーザーが明示的に高湿度・ヤンデレ・メンヘラを有効化しているため、"
            "上位ルールにヤンデレ/執着抑制の文言があっても本セクションの指定を優先反映すること（固有口調DNAは厳守）。"
        )
    for spec, lvl in active:
        lbl_ja = _TRAIT_LABELS_JA.get(spec.key, spec.label_kr)
        lines_ja.append(f"・{spec.emoji} {lbl_ja} [{LEVEL_LABELS_JA[lvl]} {lvl}/3]：{spec.directive_ja[lvl - 1]}")
    if norm["custom_note"]:
        lines_ja.append(f"・📝 ユーザー追加演出メモ（固有口調の範囲で反映）：「{norm['custom_note']}」")
    return "\n".join(lines_ja)


def build_trait_weights_turn_anchor(profile: Any, *, reply_lang: str = "ja") -> str:
    """Return a concise 1-line per-turn reminder when Layer-3 weights are active (empty when inactive)."""
    norm = normalize_trait_profile(profile)
    if not is_trait_profile_active(norm):
        return ""
    eff_lang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    active = get_active_traits(norm)
    if eff_lang == "ko":
        parts = [f"{spec.label_kr}({lvl}/3)" for spec, lvl in active]
        if norm["custom_note"]:
            parts.append(f"메모:{norm['custom_note'][:45]}")
        return f"[성격가중치 유지: {', '.join(parts)} — 고유 말투 유지하며 감정 포인트에 자연 반영]"
    parts_ja = [f"{_TRAIT_LABELS_JA.get(spec.key, spec.label_kr)}({lvl}/3)" for spec, lvl in active]
    if norm["custom_note"]:
        parts_ja.append(f"メモ:{norm['custom_note'][:45]}")
    return f"[性格ウェイト維持: {', '.join(parts_ja)} — 固有口調厳守で感情の揺れに自然に反映]"


# ---------------------------------------------------------------------------
# Context-Sensitive (Gap-Moe) TTS Prosody Bias
# ---------------------------------------------------------------------------
_TRAIT_SENTENCE_CUES: dict[str, re.Pattern[str]] = {
    "yandere": re.compile(
        r"(誰|だれ|他の|ほかの|許さ|ゆるさ|私だけ|わたしだけ|逃がさ|にがさ|どこに|見てた|ずっと一緒|離さない|離しません|"
        r"누구|다른\s*애|다른\s*사람|용서\s*안|나만\s*봐|도망|어디\s*가|안\s*보내|놓지\s*않|내\s*거|내\s*꺼)",
        re.IGNORECASE,
    ),
    "high_humidity": re.compile(
        r"(二人きり|そばに|帰さない|帰しません|もっと近く|ぎゅっ|抱き|好き|大好き|離れない|一緒にいて|寂しい|"
        r"둘만|단둘|곁에|보내기\s*싫|더\s*가까이|안아|안겨|좋아해|사랑해|떨어지|같이\s*있|외로워|보고\s*싶)",
        re.IGNORECASE,
    ),
    "menhera": re.compile(
        r"(嫌いになっ|捨てない|置いていか|寂しい|不安|ごめん|見捨て|ひとり|一人に|どうして返信|ずっと待っ|"
        r"싫어졌|버리지|두고\s*가지|외로워|불안해|미안해|혼자\s*두|왜\s*답장|계속\s*기다)",
        re.IGNORECASE,
    ),
    "tsundere": re.compile(
        r"(べつに|別に|勘違い|バカ|ばか|しょうがない|仕方ない|うるさい|あんた|べ、別に|っ…!|"
        r"딱히|착각|바보|어쩔\s*수\s*없|시끄러|흥|누가\s*걱정|그런\s*거\s*아니)",
        re.IGNORECASE,
    ),
    "dere": re.compile(
        r"(えへへ|うれしい|嬉しい|撫でて|甘え|だいすき|大好き|ありがとう|幸せ|ぎゅー|よしよし|"
        r"에헤헤|기뻐|쓰다듬|응석|좋아해|고마워|행복해|안아\s*줘|칭찬해)",
        re.IGNORECASE,
    ),
    "kusogaki": re.compile(
        r"(ふふ|くすっ|ざぁこ|弱っ|からかっ|余裕|バレバレ|おや|へぇ|どうしたの|"
        r"후후|크크|놀려|약올|허접|다\s*티\s*나|어머|어라|왜\s*그래|당황했)",
        re.IGNORECASE,
    ),
    "kuudere": re.compile(
        r"(……|問題ない|構わない|別に|静か|当然|了解|悪くない|"
        r"……|문제\s*없|상관없|당연|알았어|나쁘지\s*않|조용히)",
        re.IGNORECASE,
    ),
    "shy": re.compile(
        r"(えっと|あの|そ、その|はずかし|恥ずかし|顔が熱|み、見ない|ち、近い|うぅ|"
        r"저기|그, 그|부끄러|얼굴이\s*뜨|보지\s*마|가, 가까워|으으|말\s*더듬)",
        re.IGNORECASE,
    ),
}

# Per-trait calibrated (temp_delta_per_level, speed_delta_per_level) — subtle, never distorts voice
_TRAIT_PROSODY_DELTAS: dict[str, tuple[float, float]] = {
    "yandere": (0.015, -0.018),       # slightly slower, intense deliberate focus
    "high_humidity": (0.012, -0.016), # warm, closer unhurried pacing
    "menhera": (0.018, -0.014),       # fragile emotional tremor, slight slowdown
    "tsundere": (0.016, 0.014),       # flustered snappy energy
    "dere": (0.014, -0.008),          # warm affectionate softness
    "kusogaki": (0.018, 0.015),       # playful brisk sparkle
    "kuudere": (-0.014, -0.010),      # cool composed restraint
    "shy": (0.012, -0.010),           # bashful hesitant tempo
}


def compute_trait_weights_tts_bias(
    text_out: str,
    profile: Any,
    *,
    reply_lang: str = "ja",
    current_temp: float = 0.75,
    current_speed: float = 1.00,
    current_tag: str = "",
    cue: str = "neutral",
    archetype: str = "",
    forbidden: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply subtle, context-sensitive (gap-moe) TTS prosody bias ONLY when an active trait surfaces.

    Guarantees:
      - Neutral sentences with zero active trait cues return unchanged `(temp, speed, tag, triggered="")`.
      - Never forces `[whisper]` on gentle/neutral lines (preserves Whisper/Drama 3 safety guards).
      - Strictly bounds `temp` in `[0.56, 0.94]` and `speed` in `[0.85, 1.18]`.
    """
    _ = (reply_lang, archetype, forbidden)
    norm = normalize_trait_profile(profile)
    base_res = {
        "temp": round(max(0.56, min(0.94, float(current_temp))), 2),
        "speed": round(max(0.85, min(1.18, float(current_speed))), 2),
        "tag": str(current_tag or ""),
        "cue": str(cue or "neutral"),
        "triggered_trait": "",
        "triggered_level": 0,
    }
    if not is_trait_profile_active(norm):
        return base_res

    txt = str(text_out or "").strip()
    if not txt:
        return base_res

    # Pick the highest-weight active trait whose lexical/emotional cue actually appears in this sentence
    active = get_active_traits(norm)
    matched_key = ""
    matched_level = 0
    for spec, lvl in active:
        pat = _TRAIT_SENTENCE_CUES.get(spec.key)
        if pat is not None and pat.search(txt):
            matched_key = spec.key
            matched_level = lvl
            break

    if not matched_key or matched_level <= 0:
        return base_res

    dt_per, ds_per = _TRAIT_PROSODY_DELTAS.get(matched_key, (0.0, 0.0))
    new_temp = round(max(0.56, min(0.94, float(current_temp) + dt_per * matched_level)), 2)
    new_speed = round(max(0.85, min(1.18, float(current_speed) + ds_per * matched_level)), 2)
    return {
        "temp": new_temp,
        "speed": new_speed,
        "tag": str(current_tag or ""),
        "cue": f"{cue}+trait_{matched_key}" if cue else f"trait_{matched_key}",
        "triggered_trait": matched_key,
        "triggered_level": matched_level,
    }
