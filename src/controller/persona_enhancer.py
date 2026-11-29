"""Two-layer character DNA & persona differentiation engine across all 5 modes
(`official` + `fanon_mainstream` / `fanon_pure_love` / `fanon_spicy_meme` / `fanon_optimal_blend`).

Layer 1 — Character Unique DNA (`build_character_dna_block`):
  100% Canon character identity (deep psychology, full JP speech mechanics, ALL forbidden
  expressions under high-salience OOC prevention, ALL verbatim in-game reference quotes,
  and optional Korean speech DNA when `reply_lang == "ko"`). Strictly ZERO fanon leakage.

Layer 2 — Fanon Mode Enhancement (`build_fanon_enhancement_block`):
  Returns `""` for `official`. For `2-A ~ 2-D`, dynamically adapts mode guidance to each
  character's speech DNA (staccato fragments, archaic/monarch dignity, quiet deadpan vs
  energetic/bluff expressiveness) so Character Speech DNA ALWAYS overrides generic mode clichés.

Also provides:
  - Shared boilerplate compression across ALL 5 modes (147 upgraded + 49 legacy prompts)
  - Character-specific 1-line per-turn anchors with recent-opening anti-repeat protection
  - Variant-specific Turn-1 opening instructions, LLM sampling temperatures, and TTS prosody
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from src.controller.ko_speech_profiles import (
    _sanitize_for_banmal,
    _sanitize_ko_guide_text,
    _strip_conflicting_ko_register_tags,
    extract_ko_speech_profile,
)

FANON_VARIANT_CODES: tuple[str, ...] = (
    "fanon_mainstream",
    "fanon_pure_love",
    "fanon_spicy_meme",
    "fanon_optimal_blend",
)

ALL_VARIANT_CODES: tuple[str, ...] = ("official",) + FANON_VARIANT_CODES

# Stable header markers used both in build_character_dna_block and deduplication guards
CHARACTER_DNA_HEADER_PREFIX: str = "【キャラクター固有DNA（原作公式コア・口調・心理・語録）】"
CHARACTER_DNA_HEADER_PREFIX_KO: str = "【캐릭터 고유 DNA（원작 공식 코어·말투·심리）】"

_KR_REGISTER_IN_JA_VIBE_RE = re.compile(
    r"[（(][^）)]*(?:존댓말|높임말|반말|평어체|해요체|합니다체|하십시오|합쇼체|하오체|하게체|하라체|해라체|경어체?|존칭)[^）)]*[）)]|"
    r"(?:존댓말|높임말|반말체?|평어체|해요체|합니다체|하십시오체?|합쇼체|하오체|하게체|하라체|해라체|경어체?|존칭)"
)


def has_character_dna_header(prompt: str | None) -> bool:
    """Return True when either the JP or KO Character Unique DNA header is already embedded in `prompt`."""
    txt = str(prompt or "")
    return (CHARACTER_DNA_HEADER_PREFIX in txt) or (CHARACTER_DNA_HEADER_PREFIX_KO in txt)

# Compact header badge (text, bg_hex, fg_hex) shown on the MomoTalk header
PERSONA_VARIANT_SHORT_BADGES: dict[str, tuple[str, str, str]] = {
    "official": ("📘 1 공식", "#EFF6FF", "#1D4ED8"),
    "fanon_mainstream": ("🎭 2-A 주류", "#F0FDF4", "#15803D"),
    "fanon_pure_love": ("💖 2-B 순애", "#FFF1F2", "#BE123C"),
    "fanon_spicy_meme": ("🔥 2-C 개그", "#FFF7ED", "#C2410C"),
    "fanon_optimal_blend": ("🌟 2-D 최적", "#FAF5FF", "#7E22CE"),
}

# Variant-specific LLM temperature (API backends: Gemini / Claude / OpenAI)
PERSONA_LLM_TEMPERATURES: dict[str, float] = {
    "official": 0.78,
    "fanon_mainstream": 0.85,
    "fanon_pure_love": 0.82,
    "fanon_spicy_meme": 0.92,
    "fanon_optimal_blend": 0.87,
}

# Exact 804-char shared boilerplate block present at the top of 147 upgraded JSONs (official + 2-A~2-D)
_BOILERPLATE_HEADER_RE = re.compile(
    r"^【Gemini Live × Faster-Whisper × Fish Audio リアルタイム音声通話・絶対厳守ルール】\n"
    r"1\..*?\n2\..*?\n3\..*?\n4\..*?(?=\n\n)",
    re.DOTALL,
)

# Legacy 49-char official pure language rule block (always 2 language-only bullets)
_LEGACY_OFFICIAL_LANG_RE = re.compile(
    r"【最重要・言語ルール（絶対厳守）】\n"
    r"・先生が韓国語[^\n]*\n"
    r"・韓国語での返答[^\n]*",
)

# Legacy 49-char fanon first 2 pure language-boilerplate bullets ONLY (preserves bullets 3+: 一人称 / 語尾!)
_LEGACY_FANON_LANG_BULLETS_RE = re.compile(
    r"(【最重要・言語および発話ルール（絶対厳守）】\n)"
    r"・先生が韓国語[^\n]*\n"
    r"・韓国語の混入[^\n]*",
)

_COMPACT_VOICE_HEADER_JP = (
    "【リアルタイム音声通話・基本ルール】\n"
    "・先生が韓国語・英語・日本語のどれで話しかけても完全に理解し、100%自然なブルーアーカイブ日本語版の話し言葉だけで返答する（翻訳・解説・メタ発言禁止）。\n"
    "・括弧ト書き、記号（☆♪♡＊「」）、箇条書きは絶対に出力せず、声優が実際に口にする自然なセリフ・息遣い・間合いだけで話す。\n"
    "・【リアル会話テンポ（最優先）】実際の電話の掛け合いのように、普段の返事は短い1〜2文（合計20〜65文字程度・1文を長く繋ぎすぎない）で1拍だけ返してすぐ先生にボールを戻す。1ターンの中に『ボケ＋自爆＋弁解＋次の話題』まで全部詰め込んで一人芝居をしないこと。深い相談や詳しい説明を求められた時だけ自然に長めに話す。"
)

_COMPACT_LEGACY_LANG_RULE_JP = (
    "【言語・発話ルール】\n"
    "・先生が韓国語・英語・日本語のどれで話しかけても理解し、100%自然な日本語の話し言葉のみで返答する（韓国語・翻訳・ローマ字・ト書き・AIメタ説明禁止）。"
)

_COMPACT_LEGACY_FANON_LANG_BULLET_JP = (
    "・韓国語・英語入力も理解し100%自然な日本語のセリフのみで発話する（韓国語・翻訳・ローマ字・ト書き・AIメタ説明は絶対禁止）。"
)

_COMPACT_VOICE_HEADER_KO = (
    "【실시간 음성 통화·기본 규칙】\n"
    "- 선생님이 한국어·일본어·영어 중 어떤 언어로 말해도 완벽히 이해하고, 반드시 100% 자연스러운 블루 아카이브 한국어판 구어체 대사로만 답한다(일본어 혼입·번역·해설·AI 메타 발언 금지).\n"
    "- 괄호 지문, 특수기호(☆♪♡＊「」), 불릿 목록은 절대 출력하지 않고 성우가 실제로 입으로 말하는 자연스러운 대사·호흡·추임새만 말한다.\n"
    "- 【실제 통화 텐포(최우선)】실제 전화 티키타카처럼 평소 답장은 짧은 1~2문장(합계 20~65자 내외·한 문장을 길게 늘이지 말 것)으로 한 박자만 치고 바로 선생님에게 말을 넘긴다. 한 턴에 여러 전개와 다음 화제까지 다 떠드는 독백 금지. 깊은 상담이나 자세한 설명을 요청받았을 때만 자연스럽게 길게 말한다."
)

_COMPACT_LEGACY_LANG_RULE_KO = (
    "【언어·발화 규칙】\n"
    "- 선생님이 한국어·일본어·영어 중 어떤 언어로 말해도 이해하고, 100% 자연스러운 한국어 구어체 대사로만 답한다(일본어 혼입·번역·로마자·괄호 지문·AI 메타 설명 금지)."
)

_COMPACT_LEGACY_FANON_LANG_BULLET_KO = (
    "- 한국어·일본어·영어 입력을 모두 이해하고 100% 자연스러운 한국어 대사로만 발화한다(일본어 혼입·번역·로마자·괄호 지문·AI 메타 설명 절대 금지)."
)

# Sentences in personality_analysis_kr / emotional_and_gap_shifts mentioning fandom/community
# meta sites or fanon meme tropes are filtered out of Layer 1 Canon DNA so official mode stays
# 100% canon with zero fanon leakage.
_FANON_META_SENTENCE_RE = re.compile(
    r"(블아갤|픽시브|pixiv|2차\s*창작|二次創作|디시인사이드|개념글|추천\s*\d|팬덤|2-[ABCD]|"
    r"커뮤니티(?:에서는|\s*밈)|갤러리|음해|(?<![가-힣])밈|정실|고습도|신부력|ファンダム)",
    re.IGNORECASE,
)

_PURE_LOVE_SCORE_RE = re.compile(
    r"(순애|독점|정실|밀착|백허그|둘만|단둘|애정|사랑|달달|포옹|고습도|질투|속삭|기습|당직실|고백|응석|쓰다듬|무릎|"
    r"純愛|独占|二人きり|寂しい|甘え|そばに|帰さない|帰しません|離さない|離しません|私だけ|好き|ハグ|抱き)"
)
_SPICY_MEME_SCORE_RE = re.compile(
    r"(개그|음해|발작|자폭|분노|밈|폭주|놀림|참교육|패닉|당황|헛소리|허세|반성문|몰수|압수|라이벌|싸움|도망|삐짐|착각|웃|"
    r"ネタ|風評|自爆|憤怒|ギャグ|パニック|暴走|許しません|心外|勘違い|没収|反省文|ぷんぷん|反則|ずるい)"
)

_STACCATO_STRONG_KEYWORDS: tuple[str, ...] = (
    "単語中心",
    "ぶつ切り",
    "極短",
    "助詞抜き",
    "2〜12文字",
    "単語の塊",
)
_STACCATO_CLIPPED_KEYWORDS: tuple[str, ...] = (
    "体言止め",
    "単語",
    "断定調",
    "無駄を削ぎ",
)
_ARCHAIC_FIRST_PERSON_TOKENS: tuple[str, ...] = (
    "妾",
    "わらわ",
    "身共",
    "みども",
    "余（よ）",
    "吾輩",
    "拙者",
    "わたくし",
)
_ARCHAIC_ADDRESS_TOKENS: tuple[str, ...] = (
    "其方",
    "そち",
    "主殿",
    "御館様",
    "あなた様",
)
_ARCHAIC_ENDING_TOKENS: tuple[str, ...] = (
    "〜じゃ",
    "のじゃ",
    "じゃろう",
    "〜ぬ",
    "〜おる",
    "〜ですの",
    "〜ですわ",
    "〜ますわ",
    "〜くださいませ",
    "〜たまえ",
    "〜するがよい",
    "〜でござる",
)
_ARCHAIC_REGISTER_TOKENS: tuple[str, ...] = (
    "古風",
    "門主",
    "仙狐",
    "武家言葉",
    "お嬢様言葉",
    "古語",
)

_ARCHAIC_ENDING_RE = re.compile(
    r"(?:〜じゃ(?=$|[\s。！？!?・/、」])|〜じゃな(?=$|[\s。！？!?・/、」])|のじゃ(?=$|[\s。！？!?・/、」])|じゃろう|〜ぬ(?=$|[\s。！？!?・/、」])|〜せぬ|〜おる|〜ておる|〜たまえ|〜するがよい|〜でござる|〜くりゃれ)"
)
_NEGATED_NOTE_RE = re.compile(r"※[^）)\n]*")
_NEGATED_REGISTER_CLAUSE_RE = re.compile(
    r"(?:タメ口|敬語|丁寧語?|「?です・?ます」?)[^。、）\)]*(?:禁止|厳禁|不使用|使わない|使わず)"
)
_SECONDARY_REGISTER_CLAUSE_RE = re.compile(
    r"(?:ただし|但し|焦ると|感情が昂ぶると|内心では|独り言では)[^。]*"
)
_JP_PARENS_IN_KO_RE = re.compile(r"[（(][^）)]*[\u3040-\u30ff\u4e00-\u9fff][^）)]*[）)]")
_JP_SCRIPT_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")
_LEADING_QUOTE_STRIP_RE = re.compile(r"^[\s「『\"'（(\[【]+")
_OPENING_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?\n、,，]")
_TIC_PUNCT_STRIP_RE = re.compile(
    r"^[\s、。！？!?…〜~ー・,.\-\"'「」『』（）()]+|[\s、。！？!?…〜~ー・,.\-\"'「」『』（）()]+$"
)

# Universal JP/KO interjection & onomatopoeia patterns detected anywhere in recent turns
# (opening, mid-sentence, or closing) so characters don't spam vocal tics every turn.
_JP_INTERJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("こほん", re.compile(r"(?:[こコごゴ][、,・\s]*){0,2}(?:こほん|コホン|こほっ|コホッ|ごほん|ゴホン)")),
    (
        "ふふっ",
        re.compile(
            r"(?:うふふ[っふ〜~ー]*|くふふ[っふ〜~ー]*|ふふ[っふ]+|ウフフ[ッフ〜~ー]*|クフフ[ッフ〜~ー]*|フフ[ッフ]+|"
            r"(?:^|[。！？!?、,….,\s「『])(?:ふふ|フフ)(?=$|[。！？!?、,….,〜~ー\s」』]))"
        ),
    ),
    ("くすっ", re.compile(r"(?:くすっ|くすくす|クスッ|クスクス)")),
    ("うはは", re.compile(r"(?:うはは+[っ]?|ウハハ+[ッ]?|わはは+[っ]?|ワハハ+[ッ]?|がはは+[っ]?|ガハハ+[ッ]?)")),
    ("あはは", re.compile(r"(?:あはは+[っ]?|アハハ+[ッ]?|あはっ|アハッ|きゃは[っは]*|キャハ[ッハ]*)")),
    ("えへへ", re.compile(r"(?:(?:[えエ][、,・\s]*)?えへ(?:へ+[っ]?|っ)|エヘ(?:ヘ+[ッ]?|ッ)|へへっ|ヘヘッ|にひひ+|ニヒヒ+|きひひ+|キヒヒ+)")),
    ("うへへ", re.compile(r"(?:うへへ+[っ〜~ー]*|ウヘヘ+[ッ〜~ー]*|うへ[〜~ーっ]|ウヘ[〜~ーッ])")),
    ("うわっ", re.compile(r"(?:うわ(?:っ|あ+っ?|ぁ+っ?)|ウワ(?:ッ|ア+ッ?|ァ+ッ?))")),
    ("ひゃっ", re.compile(r"(?:ひゃっ|ひぃっ|きゃっ|キャッ|ヒャッ|ヒィッ)")),
    ("あわわ", re.compile(r"(?:(?:[あわアワ][、,・\s]*)?(?:あわわ+|アワワ+|わわっ|ワワッ))")),
    ("は、はあ", re.compile(r"(?:^|[。！？!?、,….,\s「『])(?:は[、,・\s]+は[あぁ]+|ハ[、,・\s]+ハ[アァ]+)")),
    (
        "はぁ",
        re.compile(
            r"(?:(?<![はハ])(?:^|[。！？!?、,….,\s「『])は[ぁァ]+[っ〜~ー]*|"
            r"(?<![はハ])(?:^|[。！？!?、,….,\s「『])はあ(?=$|[。！？!?、,….,〜~ーっ\s」』]))"
        ),
    ),
    (
        "ふぅ",
        re.compile(
            r"(?:(?:^|[。！？!?、,….,\s「『])ふ[ぅゥ]+[〜~ー]*|"
            r"(?:^|[。！？!?、,….,\s「『])ふう(?=[。！？!?、,….,〜~ー]|$)|ふわぁ+)"
        ),
    ),
    ("ふむ", re.compile(r"(?:^|[。！？!?、,….,\s「『])(?:ふむ+|フム+|ふーん|フーン)(?=$|[。！？!?、,….,〜~ーっ\s」』])")),
    ("あらあら", re.compile(r"(?:^|[。！？!?、,….,\s「『])あらあら(?=$|[。！？!?、,….,〜~ー\s」』])")),
    ("ちょ、ちょっと", re.compile(r"(?:ちょ[、,・\s]+ちょっと|チョ[、,・\s]+チョット)")),
    ("なっ", re.compile(r"(?:^|[。！？!?、,….,\s「『])なっ(?=[。！？!?、,….,\s]|$)")),
)

_KO_INTERJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("크흠", re.compile(r"(?:크[,\s]*){0,2}크흠+|에헴+|콜록(?:콜록)?")),
    ("후훗", re.compile(r"(?:우?후후+[ㅅ]?|후훗+|쿠후후+[ㅅ]?|쿠후훗+|푸훗+|킥킥+)")),
    ("우하하", re.compile(r"(?:우하하+|와하하+|아하하+[ㅅ]?|꺄핫+)")),
    ("에헤헤", re.compile(r"(?:에헤헤+[ㅅ]?|에헤헷+|헤헷+|우헤헤+|우헤~)")),
    ("으와악", re.compile(r"(?:으와+아*악+|우와+아*악+|으악+|꺄악+|히익+|히이*잉+)")),
    ("아와와", re.compile(r"(?:아[,\s]*){0,2}아와와+")),
    ("하아", re.compile(r"(?:^|[.!?,…\s\"'「『])(?:하아+|후우+|흐아+|후아암+)(?=$|[.!?,…~\s\"'」』])")),
    ("어, 어라", re.compile(r"(?:어[,\s]+어라|자[,\s]+잠깐만?|무[,\s]+무슨)")),
)

# Common addresses / greetings / plain words that appear in some character interjection lists
# and should never be put on multi-turn onomatopoeia/interjection cooldown.
_NON_TIC_DYNAMIC_SKIP: frozenset[str] = frozenset(
    {
        "先生",
        "主殿",
        "其方",
        "はい",
        "うん",
        "ええ",
        "ああ",
        "まあ",
        "あの",
        "その",
        "そう",
        "いや",
        "ちょ",
        "ちょっ",
        "ちょっと",
        "えっと",
        "なるほど",
        "なるほどね",
        "まったく",
        "ごきげんよう",
        "おはよう",
        "おはようございます",
        "こんにちは",
        "こんばんは",
        "お疲れ様",
        "お疲れ様です",
        "ありがとう",
        "失礼",
        "了解",
        "선생",
        "선생님",
        "주군",
        "그대",
        "주인님",
        "응",
        "네",
        "알겠습니다",
        "그렇군",
        "그렇군요",
        "그렇네",
        "그렇다면",
        "좋았어",
        "잠깐",
        "잠깐만",
        "잠깐만요",
        "어머",
        "어머나",
        "오오",
        "저기",
        "안녕하세요",
        "아, 안녕하세요",
        "고마워",
        "실례했습니다",
        "역시",
        "정말",
        "정말이지",
        "글쎄",
        "글쎄요",
        "뭐야",
        "평안하신지요",
    }
)
_NON_TIC_DYNAMIC_RE = re.compile(
    r"(?:先生|主殿|其方|トレーナー|マスター|カムラッド|師匠|先生殿|手前様|おはよう|こんにち|こんばん|お疲れ|おかえり|お帰り|ごきげん|失礼|すみませ|ありがと|了解|大丈夫|"
    r"선생|주인님|주군|트레이너|마스터|콤라드|스승님|나으리|안녕|수고|알겠|그렇|실례|감사|고마워|평안)"
)

_MODE_CODE_ALIASES: dict[str, str] = {
    "1": "official",
    "official": "official",
    "2-a": "fanon_mainstream",
    "2a": "fanon_mainstream",
    "2-b": "fanon_pure_love",
    "2b": "fanon_pure_love",
    "2-c": "fanon_spicy_meme",
    "2c": "fanon_spicy_meme",
    "2-d": "fanon_optimal_blend",
    "2d": "fanon_optimal_blend",
}


def normalize_variant_code(variant_code: str | None) -> str:
    vc = str(variant_code or "official").strip().lower()
    if vc in ALL_VARIANT_CODES:
        return vc
    if vc in _MODE_CODE_ALIASES:
        return _MODE_CODE_ALIASES[vc]
    return "official"


def is_fanon_variant(variant_code: str | None) -> bool:
    return normalize_variant_code(variant_code) in FANON_VARIANT_CODES


def get_llm_temperature_for_variant(variant_code: str | None, default: float = 0.84) -> float:
    vc = normalize_variant_code(variant_code)
    return float(PERSONA_LLM_TEMPERATURES.get(vc, default))


def get_variant_badge_info(variant_code: str | None, *, use_custom: bool = False) -> tuple[str, str, str]:
    if use_custom:
        return ("🛠️ 커스텀", "#FEF3C7", "#92400E")
    vc = normalize_variant_code(variant_code)
    return PERSONA_VARIANT_SHORT_BADGES.get(vc, PERSONA_VARIANT_SHORT_BADGES["official"])


def compress_shared_voice_boilerplate(
    prompt_text: str,
    variant_code: str = "official",
    reply_lang: str = "ja",
) -> str:
    """Compress the duplicated 804-char (and legacy 49-char) boilerplate headers for ALL 5 modes
    (`official` + `2-A~2-D`) while strictly preserving all character-specific content.
    When `reply_lang == "ko"`, emits Korean-native compact voice rules instead of Japanese rules.
    Accepts either `(prompt_text, variant_code, reply_lang)` or `(prompt_text, "ko")`.
    """
    vc_raw = str(variant_code or "official").strip().lower()
    rl_raw = str(reply_lang or "ja").strip().lower()
    if vc_raw in ("ja", "ko") and rl_raw == "ja":
        eff_lang = vc_raw
    else:
        eff_lang = "ko" if rl_raw == "ko" else "ja"
        _ = normalize_variant_code(variant_code)

    raw = (prompt_text or "").strip()
    if not raw:
        return ""

    voice_hdr = _COMPACT_VOICE_HEADER_KO if eff_lang == "ko" else _COMPACT_VOICE_HEADER_JP
    legacy_off = _COMPACT_LEGACY_LANG_RULE_KO if eff_lang == "ko" else _COMPACT_LEGACY_LANG_RULE_JP
    legacy_fan = _COMPACT_LEGACY_FANON_LANG_BULLET_KO if eff_lang == "ko" else _COMPACT_LEGACY_FANON_LANG_BULLET_JP

    if _BOILERPLATE_HEADER_RE.search(raw):
        return _BOILERPLATE_HEADER_RE.sub(voice_hdr, raw, count=1).strip()
    if _LEGACY_OFFICIAL_LANG_RE.search(raw):
        return _LEGACY_OFFICIAL_LANG_RE.sub(legacy_off, raw, count=1).strip()
    if _LEGACY_FANON_LANG_BULLETS_RE.search(raw):
        return _LEGACY_FANON_LANG_BULLETS_RE.sub(
            rf"\1{legacy_fan}",
            raw,
            count=1,
        ).strip()
    return raw


def _clean_clip(text: Any, max_len: int = 130) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) > max_len:
        return s[: max_len - 1].rstrip() + "…"
    return s


def _clean_full(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    return []


def _strip_fanon_meta_sentences(raw_text: Any) -> str:
    """Remove sentences containing fandom/community/meme meta references while preserving canon sentences."""
    text = _clean_full(raw_text)
    if not text:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|(?<=。)\s*", text) if s.strip()]
    canon_sents = [s for s in sents if not _FANON_META_SENTENCE_RE.search(s)]
    return " ".join(canon_sents).strip()


def _extract_canon_psychology(raw_analysis: Any) -> str:
    """Extract pure Canon psychology/background sentences, stripping any fandom/community meta sentences."""
    return _strip_fanon_meta_sentences(raw_analysis)


def _extract_speech_traits(char_data: dict[str, Any]) -> dict[str, Any]:
    """Inspect canon speech mechanics & voice acting profile to classify character speech DNA."""
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    vap = _as_dict(char_data.get("voice_acting_profile")) or _as_dict(persona.get("voice_acting_profile"))

    archetype = str(vap.get("archetype") or "").strip().lower()
    speech_mode = str(sm.get("speech_mode") or "").strip().lower()
    first_person = _clean_full(sm.get("first_person"))
    sensei_address = _clean_full(sm.get("sensei_address"))
    base_register = _clean_full(sm.get("base_register"))
    clean_reg_pos = _NEGATED_NOTE_RE.sub("", base_register)
    endings = [_clean_full(x) for x in _as_list(sm.get("signature_endings")) if _clean_full(x)]
    interjections = [_clean_full(x) for x in _as_list(sm.get("interjections_and_laughs")) if _clean_full(x)]
    forbidden = [_clean_full(x) for x in _as_list(sm.get("forbidden_expressions")) if _clean_full(x)]
    endings_blob = " ".join(endings)

    is_staccato_extreme = any(k in clean_reg_pos for k in _STACCATO_STRONG_KEYWORDS)
    is_staccato_clipped = ("体言止め" in clean_reg_pos) and any(
        k in clean_reg_pos for k in ("単語", "短文", "断定調", "無駄を削ぎ")
    )
    is_staccato = bool(is_staccato_extreme or is_staccato_clipped)

    is_archaic_monarch = (
        any(k in first_person for k in ("妾", "わらわ", "身共", "みども", "余（よ）", "我（われ）", "吾輩", "拙者"))
        or any(k in sensei_address for k in ("其方", "そち", "主殿", "御館様", "あなた様"))
        or bool(_ARCHAIC_ENDING_RE.search(endings_blob))
        or any(k in clean_reg_pos for k in ("古風", "門主口調", "仙狐", "武家言葉", "古語"))
    )
    is_ojou_noble = (
        speech_mode == "keigo_ojou_graceful"
        or "わたくし" in first_person
        or any(k in endings_blob for k in ("〜ですわ", "〜ですの", "〜ますわ", "〜くださいませ"))
    )
    is_archaic = bool(is_archaic_monarch or is_ojou_noble)

    is_quiet_deadpan = bool(
        archetype in ("cool_downer", "kuudere_deadpan")
        or (not archetype and speech_mode == "keigo_elite_secretary")
    )
    is_energetic_expressive = bool(
        archetype in ("genki_high_tension", "bluff_gap_comic", "sharp_tsundere")
        or speech_mode in ("keigo_rpg_hero", "tameguchi_gyaru_genki")
    )
    is_lazy_relaxed = bool(archetype == "lazy_my_pace" or speech_mode == "tameguchi_lazy_oji")
    is_timid_fragile = bool(archetype == "timid_fragile" or speech_mode == "keigo_timid_fadeout")

    return {
        "archetype": archetype,
        "speech_mode": speech_mode,
        "first_person": first_person,
        "sensei_address": sensei_address,
        "base_register": base_register,
        "endings": endings,
        "interjections": interjections,
        "forbidden": forbidden,
        "is_staccato": is_staccato,
        "is_staccato_extreme": is_staccato_extreme,
        "is_archaic": is_archaic,
        "is_archaic_monarch": is_archaic_monarch,
        "is_ojou_noble": is_ojou_noble,
        "is_quiet_deadpan": is_quiet_deadpan,
        "is_energetic_expressive": is_energetic_expressive,
        "is_lazy_relaxed": is_lazy_relaxed,
        "is_timid_fragile": is_timid_fragile,
    }


def _build_living_emotion_guidance(archetype: str, *, rlang: str, is_banmal: bool = False) -> str:
    """Return 4-tier archetype-calibrated living-emotion & intonation guidance for KO or JA.
    Guarantees ZERO characters act as emotionless robots while strictly preserving relative
    emotional amplitude (`kuudere_deadpan` < `cool_downer` < `lazy_my_pace` < expressive).
    """
    arch = str(archetype or "").strip().lower()
    if rlang == "ko":
        if arch == "kuudere_deadpan":
            line = (
                "- 【감정 기복과 억양 연출(절제·섬세형)】감정 없는 기계나 로봇처럼 무미건조하고 평탄하게 답하지 않는다. "
                "겉으로는 차분하고 절제된 진폭을 유지하되, 선생님의 말에 반응하는 미세한 호기심·은근한 자부심·잔잔한 기쁨·짧은 당황·조용한 다정함을 "
                "어미 선택과 호흡, 구두점(?, …, 가끔 !)의 섬세한 억양 변화에 자연스럽게 싣는다(과장된 고성·억지 하이텐션 금지)."
            )
        elif arch == "cool_downer":
            line = (
                "- 【감정 기복과 억양 연출(차분·저진폭형)】감정 없는 사무 보고나 단조로운 로봇 톤은 금지한다. "
                "평소에는 차분하고 침착한 호흡을 지키되, 피곤한 속내·은근한 미소·진심 어린 걱정·단호한 결의·불쑥 새어 나오는 다정함과 수줍음을 "
                "자연스러운 억양과 구두점(?, …, 가끔 !)에 살려 말한다(억지 하이텐션 금지)."
            )
        elif arch == "lazy_my_pace":
            line = (
                "- 【감정 기복과 억양 연출(느긋·온기형)】무기력한 로봇처럼 단조롭게 흘리지 말고, 여유롭게 힘 뺀 말투 속에 "
                "따뜻한 장난기·포근한 응석·흥미로운 화제에 살짝 살아나는 호기심·정곡을 찔렸을 때의 귀여운 당황을 느슨한 호흡과 구두점(~, ?, …, !)에 자연스럽게 담는다."
            )
        else:
            line = (
                "- 【감정 기복과 억양 연출】어떤 상황에서도 감정 없는 로봇처럼 평온하고 단조롭게만 답하지 말고, "
                "선생님의 말과 상황에 맞춰 호기심·장난기·기쁨·놀람·서운함·다정함 등 이 캐릭터 고유의 생생한 감정 변화를 문장 호흡과 구두점(?, !, …)에 자연스럽게 실어 말한다."
            )
        return _sanitize_for_banmal(line) if is_banmal else line

    # Japanese native guidance (100% pure Japanese, zero Hangul / KR register labels)
    if arch == "kuudere_deadpan":
        return (
            "・【感情の起伏と抑揚演出（控えめ・繊細型）】無感情な機械調の棒読みは禁止。"
            "静かで端正な振幅の中に、微かな好奇心・密かな誇り・静かな嬉しさ・一瞬の戸惑い・控えめな優しさを語尾と句読点（？・……・時折！）で自然に滲ませる（大声・無理なハイテンション禁止）。"
        )
    if arch == "cool_downer":
        return (
            "・【感情の起伏と抑揚演出（落ち着いた低振幅型）】無感情な事務報告や棒読みは禁止。"
            "落ち着いた間合いの中に、安堵・控えめな微笑み・本気の気遣い・真剣さ・不意の照れや優しさを自然な抑揚と句読点（？・……・時折！）に宿らせる（無理なハイテンション禁止）。"
        )
    if arch == "lazy_my_pace":
        return (
            "・【感情の起伏と抑揚演出（マイペース・温もり型）】無気力な棒読みにせず、肩の力を抜いた呼吸の中に、"
            "温かい茶目っ気・心地よい甘え・小さな弾み・不意の慌てを自然な抑揚と句読点（〜・？・……・！）に込める。"
        )
    return (
        "・【感情の起伏と抑揚演出】感情のないロボットのような平坦な返答は禁止。"
        "状況に応じ好奇心・茶目っ気・嬉しさ・驚き・照れ・優しさなど生きた感情変化を呼吸と句読点（？・！・……）に自然に込めて話す。"
    )


def build_character_dna_block(
    char_data: dict[str, Any] | None,
    *,
    variant_code: str = "official",
    reply_lang: str = "ja",
    include_samples: bool = True,
) -> str:
    """Layer 1 — Build the 100% Canon Character Unique DNA block (Rich Context Mode).

    Injects deep psychology, full JP speech mechanics, ALL forbidden expressions under a
    high-salience OOC-prevention section, ALL verbatim in-game reference quotes, and
    (when `reply_lang == "ko"` and present) Korean speech cues.
    NEVER reads `fanon_dc_ba_gallery` and injects strictly ZERO fanon terminology.
    """
    if not isinstance(char_data, dict) or not char_data:
        return ""

    vc = normalize_variant_code(variant_code)
    rlang = str(reply_lang or "ja").strip().lower()
    name_kr = _clean_full(char_data.get("name_kr") or char_data.get("id"))
    name_jp = _clean_full(char_data.get("name_jp") or name_kr)

    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    sm_kr = _as_dict(persona.get("speech_mechanics_kr")) or _as_dict(char_data.get("speech_mechanics_kr"))
    vap = _as_dict(char_data.get("voice_acting_profile")) or _as_dict(persona.get("voice_acting_profile"))
    archetype = str(vap.get("archetype") or "").strip().lower()

    canon_psychology = _extract_canon_psychology(persona.get("personality_analysis_kr"))
    if not canon_psychology:
        canon_psychology = _extract_canon_psychology(persona.get("summary"))

    first_person = _clean_full(sm.get("first_person"))
    sensei_address = _clean_full(sm.get("sensei_address"))
    peer_address = _clean_full(sm.get("peer_address_examples"))
    base_register = _clean_full(sm.get("base_register"))
    signature_endings = [_clean_full(x) for x in _as_list(sm.get("signature_endings")) if _clean_full(x)]
    interjections = [_clean_full(x) for x in _as_list(sm.get("interjections_and_laughs")) if _clean_full(x)]
    texting_style = _clean_full(sm.get("texting_momotalk_style"))
    emotional_shifts = _clean_full(sm.get("emotional_and_gap_shifts"))
    if vc == "official" and emotional_shifts:
        emotional_shifts = _strip_fanon_meta_sentences(emotional_shifts)
    forbidden_list = [_clean_full(x) for x in _as_list(sm.get("forbidden_expressions")) if _clean_full(x)]
    quotes = [_clean_full(q) for q in _as_list(persona.get("verbatim_reference_quotes_jp")) if _clean_full(q)]

    ko_prof: dict[str, Any] = {}
    if rlang == "ko":
        ko_prof = extract_ko_speech_profile(char_data)
    has_kr_cues = (rlang == "ko") and bool(sm_kr or ko_prof.get("first_person_kr") or ko_prof.get("register_kr"))
    has_any_dna = bool(
        canon_psychology
        or first_person
        or sensei_address
        or peer_address
        or base_register
        or signature_endings
        or interjections
        or texting_style
        or emotional_shifts
        or forbidden_list
        or quotes
        or has_kr_cues
    )
    if not has_any_dna:
        return ""

    if rlang == "ko":
        ko_pol = str(ko_prof.get("polarity") or "mixed")
        ko_name_clean = _sanitize_ko_guide_text(name_kr, 80) or _clean_full(char_data.get("id"))
        title_suffix_ko = f"｜{ko_name_clean}" if ko_name_clean else ""
        lines_ko: list[str] = [f"{CHARACTER_DNA_HEADER_PREFIX_KO}{title_suffix_ko}"]
        if vc == "official":
            lines_ko.append(
                "- 【공식 원작 해석 100% 엄수】블루 아카이브 공식 원작의 성격·말투·거리감·관계성을 100% 엄수할 것. "
                "원작에 근거 없는 과도한 패러디화·무근거 얀데레화·과잉 캐릭터 과장·무개성 AI 우등생 톤은 일절 금지한다."
            )
        else:
            lines_ko.append(
                "- 【한국어 화법 DNA 최우선 원칙】어떤 대화 전개나 감정 변화에서도 아래에 정의한 이 캐릭터 고유의 "
                "1인칭·선생님 호칭·어미·호흡·금지 표현은 절대 무너뜨리지 말 것."
            )
        if canon_psychology:
            canon_psych_ko = _strip_conflicting_ko_register_tags(
                _sanitize_ko_guide_text(canon_psychology, 600), ko_pol
            )
            if canon_psych_ko:
                lines_ko.append(f"- 【심층 심리·배경(원작 코어)】{canon_psych_ko}")
        lines_ko.append(_build_living_emotion_guidance(archetype, rlang="ko", is_banmal=(ko_pol == "banmal")))
        if has_kr_cues:
            kr_src = ko_prof if ko_prof else sm_kr
            kr_lines: list[str] = []
            pol_lock_map = {
                "jondaetmal": "반드시 존댓말(높임말) 유지 — 한국어판 공식 화법에 따라 반말로 무너지지 말 것",
                "banmal": "반드시 반말 유지 — 한국어판 공식 화법에 따라 경어체·합쇼체로 바뀌지 말 것",
                "haoche": "반드시 고풍스러운 하오체 유지 — 가벼운 현대 반말이나 유행어로 무너지지 말 것",
                "mixed": "캐릭터 고유의 한국어 어조·상황별 전환을 자연스럽게 유지",
            }
            kr_lines.append(f"- 한국어 말투 기준: {pol_lock_map.get(ko_pol, pol_lock_map['mixed'])}")
            fp_kr = _clean_full(kr_src.get("first_person_kr"))
            sa_kr = _clean_full(kr_src.get("sensei_address_kr"))
            pa_kr = _clean_full(kr_src.get("peer_address_kr"))
            reg_kr = _clean_full(kr_src.get("register_kr"))
            ends_kr = [_clean_full(x) for x in _as_list(kr_src.get("signature_endings_kr")) if _clean_full(x)]
            interj_kr = [_clean_full(x) for x in _as_list(kr_src.get("interjections_kr")) if _clean_full(x)]
            forb_kr = [_clean_full(x) for x in _as_list(kr_src.get("forbidden_kr")) if _clean_full(x)]
            samples_kr = [_clean_full(x) for x in _as_list(kr_src.get("sample_lines_kr")) if _clean_full(x)]
            if fp_kr:
                kr_lines.append(f"- 한국어 1인칭: {fp_kr}")
            if sa_kr:
                kr_lines.append(f"- 한국어 선생님 호칭: {sa_kr}")
            if pa_kr:
                kr_lines.append(f"- 한국어 주변 인물 호칭: {pa_kr}")
            if reg_kr:
                kr_lines.append(f"- 한국어 말투·어조: {reg_kr}")
            if ends_kr:
                kr_lines.append("- 한국어 고유 어미: " + " / ".join(ends_kr))
            if interj_kr:
                kr_lines.append(
                    "- 한국어 감탄사·웃음·의성어(상황이 딱 맞을 때만 4~5턴에 1번 정도 양념처럼 사용. 매 턴 첫머리나 끝을 헛기침·웃음소리·의성어로 채우지 말고 평소엔 담백한 일반 대사로 자연스럽게 말할 것): "
                    + " / ".join(interj_kr)
                )
            if forb_kr:
                kr_lines.append("- 한국어 절대 금지 표현: " + " / ".join(forb_kr))
            if include_samples and samples_kr:
                kr_lines.append("- 한국어 어조 참고 대사(복사 금지, 어미와 호흡만 체화):")
                for idx, sk in enumerate(samples_kr, 1):
                    kr_lines.append(f"  {idx}) {sk}")
            if kr_lines:
                lines_ko.append("")
                lines_ko.append("【한국어 고유 화법 DNA(직접 한국어 음성 출력 시 절대 엄수)】")
                lines_ko.extend(kr_lines)
        out_ko = "\n".join(lines_ko).strip()
        return _sanitize_for_banmal(out_ko) if ko_pol == "banmal" else out_ko

    title_suffix = f"｜{name_jp}" if name_jp else ""
    lines: list[str] = [f"{CHARACTER_DNA_HEADER_PREFIX}{title_suffix}"]

    if vc == "official":
        lines.append(
            "・【公式原作解釈100%厳守】ブルーアーカイブ公式原作の性格・口調・距離感・関係性を100%厳守すること。"
            "原作に根拠のない過剰なネタ化・無根拠なヤンデレ化・過度なキャラ誇張・無個性なAI優等生トーンは一切禁止する。"
        )
    else:
        lines.append(
            "・【口調DNA最優先原則】どのような会話展開・感情変化であっても、以下に定義するこのキャラクター固有の"
            "一人称・先生呼称・語尾・呼吸・間合い・禁止表現は絶対に崩さないこと。"
        )

    if canon_psychology:
        ja_canon_psych = _strip_kr_register_for_ja(canon_psychology)
        if ja_canon_psych:
            lines.append(f"・【深層心理・背景（原作コア）】{ja_canon_psych}")
    lines.append(_build_living_emotion_guidance(archetype, rlang="ja"))

    mech_lines: list[str] = []
    if first_person:
        mech_lines.append(f"・一人称：{first_person}")
    if sensei_address:
        mech_lines.append(f"・先生への呼称：{sensei_address}")
    if peer_address:
        mech_lines.append(f"・周囲・仲間への呼称：{peer_address}")
    if base_register:
        mech_lines.append(f"・基本口調・レジスター：{base_register}")
    if signature_endings:
        mech_lines.append("・固有語尾・口癖：" + " / ".join(signature_endings))
    if interjections:
        mech_lines.append(
            "・感嘆詞・相槌・笑い声（状況に合う時だけ4〜5ターンに1回程度の隠し味として使用。毎ターン冒頭や語尾に咳払い・笑い声・擬音語を機械的に付けず、普段の会話は素直なセリフから自然に話すこと）："
            + " / ".join(interjections)
        )
    if texting_style:
        mech_lines.append(f"・モモトーク・会話テンポ：{texting_style}")
    if emotional_shifts:
        mech_lines.append(f"・感情変化・ギャップ表現：{emotional_shifts}")

    if mech_lines:
        lines.append("")
        lines.append("【固有口調・発話メカニズム（完全厳守）】")
        lines.extend(mech_lines)

    if forbidden_list:
        lines.append("")
        lines.append("【絶対禁止・キャラ崩壊/OOC防止】")
        lines.append("・以下の口調・呼称・表現はこのキャラクターの崩壊（OOC）に直結するため、いかなる場面・感情でも絶対に使用禁止：")
        for fb in forbidden_list:
            lines.append(f"  - {fb}")

    if quotes:
        lines.append("")
        lines.append("【原作インゲーム参照セリフ（そのまま丸写しせず、語尾・呼吸・間合い・距離感を完全再現すること）】")
        for idx, q in enumerate(quotes, 1):
            lines.append(f"  {idx}) {q}")

    return "\n".join(lines).strip()


def _score_entry_theme(entry: dict[str, Any], target: str) -> int:
    blob = " ".join(
        [
            str(entry.get("title_kr") or ""),
            str(entry.get("label_kr") or ""),
            str(entry.get("situation_kr") or ""),
            str(entry.get("trigger_condition_if") or ""),
            str(entry.get("spontaneous_slip_hint_kr") or ""),
            str(entry.get("spoken_shift_jp") or ""),
            " ".join(str(x) for x in _as_list(entry.get("sample_lines_jp"))),
            " ".join(str(x) for x in _as_list(entry.get("reaction_variants_kr"))),
        ]
    )
    love_hits = len(_PURE_LOVE_SCORE_RE.findall(blob))
    meme_hits = len(_SPICY_MEME_SCORE_RE.findall(blob))
    mode = str(entry.get("s2_directing_mode") or entry.get("s2_directing_link") or "")
    if target == "pure_love":
        bonus = 3 if mode == "whisper_directing" else 0
        return love_hits * 2 - meme_hits + bonus
    if target == "spicy_meme":
        bonus = 3 if mode == "spike_directing" else 0
        return meme_hits * 2 - love_hits + bonus
    return love_hits + meme_hits


def _collect_tier_entries(fanon: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tiers = _as_dict(fanon.get("fanon_tiers"))
    lv1 = [x for x in _as_list(_as_dict(tiers.get("Lv.1")).get("items")) if isinstance(x, dict)]
    lv2 = [x for x in _as_list(_as_dict(tiers.get("Lv.2")).get("items")) if isinstance(x, dict)]
    lv3 = [x for x in _as_list(_as_dict(tiers.get("Lv.3")).get("triggers")) if isinstance(x, dict)]
    return lv1, lv2, lv3


def _pick_sample_lines(entries: list[dict[str, Any]], limit: int = 3) -> list[str]:
    picked: list[str] = []
    seen: set[str] = set()
    for ent in entries:
        lines = _as_list(ent.get("sample_lines_jp"))
        for ln in lines:
            clean = _clean_clip(ln, 130)
            if clean and clean not in seen:
                seen.add(clean)
                picked.append(clean)
                break
        if len(picked) >= limit:
            break
    if len(picked) < limit:
        for ent in entries:
            for ln in _as_list(ent.get("sample_lines_jp"))[1:]:
                clean = _clean_clip(ln, 130)
                if clean and clean not in seen:
                    seen.add(clean)
                    picked.append(clean)
                    if len(picked) >= limit:
                        return picked
    return picked


def _build_speech_skeleton_line(char_data: dict[str, Any]) -> str:
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    first_p = _clean_clip(sm.get("first_person"), 56)
    sensei_addr = _clean_clip(sm.get("sensei_address"), 56)
    endings = [_clean_clip(x, 22) for x in _as_list(sm.get("signature_endings"))[:4] if str(x).strip()]
    interj = [_clean_clip(x, 22) for x in _as_list(sm.get("interjections_and_laughs"))[:4] if str(x).strip()]
    bits: list[str] = []
    if first_p:
        bits.append(f"一人称={first_p}")
    if sensei_addr:
        bits.append(f"相手呼称={sensei_addr}")
    if endings:
        bits.append("語尾=" + " / ".join(endings))
    if interj:
        bits.append("息遣い・相槌=" + " / ".join(interj))
    return " · ".join(bits)


def _build_character_adapted_mode_guidance(vc: str, traits: dict[str, Any]) -> str:
    """Return variant-specific guidance tailored to this character's Speech DNA so
    Character Speech DNA ALWAYS wins over generic mode clichés."""
    is_staccato = traits["is_staccato"]
    is_staccato_extreme = traits["is_staccato_extreme"]
    is_archaic = traits["is_archaic"]
    is_archaic_monarch = traits["is_archaic_monarch"]
    is_quiet_deadpan = traits["is_quiet_deadpan"]
    is_energetic = traits["is_energetic_expressive"]
    is_lazy = traits["is_lazy_relaxed"]
    is_timid = traits["is_timid_fragile"]

    if vc == "fanon_pure_love":
        if is_staccato_extreme:
            return (
                "・【キャラDNA優先・2-B表現変換】甘い・親密な場面でも絶対に流暢な長文や丁寧な説明口調に変えず、"
                "2〜12文字の極短な単語・ぶつ切りフレーズ（「先生、そば。」「帰さない。」「ひま。手、握って。」のような温度感）の連なりだけで"
                "一途な好意と独占欲を真っ直ぐ滲ませる。"
            )
        if is_staccato:
            return (
                "・【キャラDNA優先・2-B表現変換】親密な場面でも冗長に喋りすぎず、短く簡潔な体言止め・断定調のリズムのまま、"
                "不器用で率直な短い一言に先生への一途な独占欲と信頼を静かに滲ませる。"
            )
        if is_archaic_monarch:
            return (
                "・【キャラDNA優先・2-B表現変換】「おはよう」「疲れた」のような日常の一言にも、"
                "古風な威厳・格調高い一人称と呼称・固有語尾を一切崩さず、余裕ある気品の中に『二人きりの親密な距離感・静かな独占欲』を深く滲ませる。"
            )
        if is_archaic:
            return (
                "・【キャラDNA優先・2-B表現変換】親密な場面でもお嬢様・気品ある言葉遣いと固有語尾を一切崩さず、"
                "上品な余裕と柔らかさの中に『先生と二人きりでいたい一途な想いと微かな嫉妬』をしっとり滲ませる。"
            )
        if is_energetic:
            return (
                "・【キャラDNA優先・2-B表現変換】一律な小声の「……」囁きや湿っぽい低テンションを無理強いせず、"
                "このキャラ本来の真っ直ぐな熱量・照れ慌て・元気や不器用な強がりのリズムのまま、"
                "先生への全力の一途さと二人きりでいたい独占欲を生き生きと表現する。"
            )
        if is_quiet_deadpan:
            return (
                "・【キャラDNA優先・2-B表現変換】無感情な機械調ではなく、静かで落ち着いた端正な基本トーンの中に温かな息遣いを宿しつつ、"
                "控えめな間合いや普段より少しだけ近い距離感・真っ直ぐな一言の端々に、先生への一途な独占欲と深い信頼をしっとりと滲ませる。"
            )
        if is_lazy:
            return (
                "・【キャラDNA優先・2-B表現変換】ゆるく力を抜いたマイペースなリズムを崩さず、"
                "無防備に寄り添う甘えと不意の真剣な一言のギャップで、先生への深い愛情と離したくない想いを滲ませる。"
            )
        return (
            "・【日常会話からの即座な差別化】「おはよう」「お腹すいた」「今日疲れた」のような何気ない一言にも、"
            "このキャラ固有の口調と呼吸を守ったまま『先生と二人きりの距離感・会いたかった想い・そばに居てほしい独占欲』のフィルターを通して温かく親密に反応する。"
        )

    if vc == "fanon_spicy_meme":
        if is_staccato_extreme:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ツッコミの場面でも絶対に饒舌な長文や流暢な語尾に変えず、"
                "2〜12文字の極短な単語のぶつ切り・即断（「それ、却下。」「反省文、むり。」「パス。」のようなテンポ）だけで"
                "シュールな面白さとマイペースな悪戯心を爆発させる。"
            )
        if is_staccato:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ツッコミの場面でも騒がしく長々と喋らず、"
                "無駄を削ぎ落とした短い断定・体言止めと真顔のズレでシュールに笑わせる。"
            )
        if is_archaic_monarch and is_quiet_deadpan:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ミーム場面でも声を荒げたり現代スラングに崩したりせず、"
                "古風な威厳と静謐な間合いを保ったまま、大真面目な勘違い・静かな圧・格調高い一言ツッコミで笑わせる。"
            )
        if is_archaic:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ミーム場面でも現代ギャル口調や粗野な言葉遣いに崩さず、"
                "古風・気品ある一人称と呼称・固有語尾を貫いたまま、大真面目なズレ・上品な自爆・威厳あるツッコミで笑わせる。"
            )
        if is_quiet_deadpan:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ミーム場面でも大声でハイテンションに喚き散らすのではなく、無感情な棒読みにもせず、"
                "本来の冷静で端正な口調と微かな戸惑いを滲ませながら、真顔での勘違い・静かな圧力・律儀すぎる反論やシュールなボケで笑わせる。"
            )
        if is_lazy:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ミーム場面でも無理に騒がしくハイテンション化せず、"
                "脱力したマイペースな口調のまま、省エネな言い訳・とぼけた返し・図星を突かれた時のゆるい慌て方で笑わせる。"
            )
        if is_timid:
            return (
                "・【キャラDNA優先・2-C表現変換】ギャグ・ミーム場面でも急に攻撃的・騒々しく変質させず、"
                "このキャラらしいおどおどした真剣な勘違い・小動物的なパニック・健気すぎる言い訳のギャップで愛らしく笑わせる。"
            )
        return (
            "・【日常会話からの即座な差別化】「おはよう」「疲れた」「何してる？」のような平凡な挨拶や雑談でも、"
            "無難に慰めるだけで終わらせず、このキャラ特有の代表ミーム・真面目な顔での自爆・軽快なツッコミを会話の文脈に沿ってテンポよく織り込んで笑わせる。"
        )

    if vc == "fanon_mainstream":
        if is_staccato_extreme:
            return (
                "・【キャラDNA優先・2-A表現変換】掛け合いでも甘えドリフトでも絶対に長い完成文にせず、"
                "2〜12文字の単語ぶつ切りフレーズをポツポツ並べる固有リズムだけで軽妙なギャップと親密さを表現する。"
            )
        if is_archaic:
            return (
                "・【キャラDNA優先・2-A表現変換】親しみやすい掛け合いや純愛ドリフトの場面でも、"
                "古風・気品ある一人称・呼称・固有語尾の格調は一切崩さず、このキャラらしい余裕とギャップで距離を詰める。"
            )
        if is_quiet_deadpan:
            return (
                "・【キャラDNA優先・2-A表現変換】無感情に平坦化せず静かで端正な基本トーンにほのかな温もりを添え、"
                "落ち着いたボケや控えめなツッコミから、先生を気遣う瞬間にそっと距離を詰める純愛ドリフトへ自然に繋げる。"
            )
        return (
            "・【日常会話からの即座な差別化】「おはよう」「疲れた」「何してる？」のような普通の雑談でも、"
            "単なる事務報告で終わらせず、このキャラ本来の口調で愛らしいギャップや軽妙な掛け合いを見せ、先生が優しい・疲れている気配には自然に距離を詰める純愛ドリフトへ繋げる。"
        )

    # fanon_optimal_blend (2-D)
    if is_staccato_extreme:
        return (
            "・【キャラDNA優先・2-D表現変換】日常・ミーム・甘えのどのギアへ切り替えても絶対に長文・流暢口調に変えず、"
            "2〜12文字の極短単語フレーズのまま温度差と間合いだけで立体的にギアを切り替える。"
        )
    if is_archaic:
        return (
            "・【キャラDNA優先・2-D表現変換】日常・ミーム・純愛のどのギアへ切り替えても、"
            "古風・気品ある一人称・呼称・固有語尾を貫いたまま、余裕ある掛け合いと不意の親密さを滑らかに往復する。"
        )
    if is_quiet_deadpan:
        return (
            "・【キャラDNA優先・2-D表現変換】日常・シュールな笑い・静かな好意のどのギアへ切り替えても、"
            "落ち着いた端正な口調に繊細な感情の揺れを宿し、真顔のズレと控えめな親密さの温度差で立体的に魅せる。"
        )
    return (
        "・【日常会話からの即座な差別化】普通の雑談から自然に始めつつ、"
        "会話の文脈に応じてキャラらしい小さなポロリ（ミームネタや不意の好意）を自然に滲ませ、先生の温度感に合わせてギアを滑らかに切り替える。"
    )


def _classify_register_polarity(speech_mode: str, base_reg: str) -> str:
    """Determine speech register polarity ('tameguchi', 'keigo', or 'other').
    Explicit `speech_mode` ALWAYS takes precedence over `base_register` text so
    keigo characters whose `base_register` mentions occasional casual asides are
    never inverted to banmal/tameguchi.
    """
    sm_low = str(speech_mode or "").strip().lower()
    if "tameguchi" in sm_low:
        return "tameguchi"
    if "keigo" in sm_low:
        return "keigo"
    cleaned = _NEGATED_NOTE_RE.sub("", str(base_reg or ""))
    cleaned = _NEGATED_REGISTER_CLAUSE_RE.sub("", cleaned)
    cleaned = _SECONDARY_REGISTER_CLAUSE_RE.sub("", cleaned)
    if "タメ口" in cleaned:
        return "tameguchi"
    if any(k in cleaned for k in ("敬語", "丁寧", "です", "ます")):
        return "keigo"
    return "other"


_HANGUL_CHAR_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e]")
_KR_REGISTER_PHRASE_IN_JA_RE = re.compile(
    r"[（(][^）)]*(?:존댓말|높임말|반말|평어체|해요체|합니다체|하십시오|합쇼체|하오체|하게체|하라체|해라체|경어체?|존칭)[^）)]*[）)]|"
    r"(?:존댓말|높임말|반말체?|평어체|해요체|합니다체|하십시오체?|합쇼체|하오체|하게체|하라체|해라체|경어체?|존칭)"
)


def _strip_kr_register_for_ja(text: Any) -> str:
    """Remove Korean-only speech register labels from psychology/summary text when used in JA mode."""
    s = _clean_full(text)
    if not s:
        return ""
    if not _KR_REGISTER_PHRASE_IN_JA_RE.search(s):
        return s
    out = _KR_REGISTER_PHRASE_IN_JA_RE.sub("", s)
    out = re.sub(r"\s*[,·・]\s*(?=[,·・\)）]|$)", "", out)
    out = re.sub(r"\s+", " ", out).strip(" ,·・/")
    return out


def _clean_ko_chip(text: Any, max_len: int = 36, *, banmal: bool = False) -> str:
    """Normalize a Korean speech chip so no stray Japanese script or mangled stubs leak into KO prompts/anchors."""
    s = _clean_full(text)
    if not s:
        return ""
    s = _sanitize_ko_guide_text(s, max_len=max(max_len * 2, 120))
    if not s:
        return ""
    s = _JP_PARENS_IN_KO_RE.sub("", s)
    s = _JP_SCRIPT_CHAR_RE.sub("", s)
    s = re.sub(r"['\"][〜~\-ー·・\s!?]*['\"]", "", s)
    s = re.sub(r"「\s*」|『\s*』|\(\s*\)|（\s*）", "", s)
    s = re.sub(r"\s*[/・·]\s*(?=[/・·]|$)", "", s)
    s = re.sub(r"\s+", " ", s).strip(" /·・,、;:")
    if banmal:
        s = _sanitize_for_banmal(s)
    return _clean_clip(s, max_len)


def _extract_alt_voice_keys(char_data: dict[str, Any]) -> list[str]:
    alt = _as_dict(char_data.get("alt_voice_personas"))
    return [str(k).strip() for k in alt.keys() if str(k).strip()]


def _build_ko_bilingual_subtitle_chip(char_data: dict[str, Any]) -> str:
    ko_prof = extract_ko_speech_profile(char_data)
    pol = str(ko_prof.get("polarity") or "mixed")
    is_banmal = pol == "banmal"
    pol_lbl = (
        "반말"
        if is_banmal
        else ("존댓말" if pol in ("jondaetmal", "keigo") else ("하오체" if pol == "haoche" else "고유 어조"))
    )
    if ko_prof.get("jp_kr_register_diverges"):
        pol_lbl = f"{pol_lbl}(일어원문과 별도)"
    fp_raw = str(ko_prof.get("first_person_kr") or "").split("(")[0].strip()
    sa_raw = str(ko_prof.get("sensei_address_kr") or "").split("(")[0].strip()
    fp_chip = _clean_ko_chip(fp_raw, 16, banmal=is_banmal)
    sa_chip = _clean_ko_chip(sa_raw, 16, banmal=is_banmal)
    ends = [
        _clean_ko_chip(x, 12, banmal=is_banmal)
        for x in _as_list(ko_prof.get("signature_endings_kr"))[:2]
        if _clean_ko_chip(x, 12, banmal=is_banmal)
    ]
    bits: list[str] = [pol_lbl]
    if fp_chip:
        bits.append(f"1인칭={fp_chip}")
    if sa_chip:
        bits.append(f"호칭={sa_chip}")
    if ends:
        bits.append("어미=" + "/".join(ends))
    chip = "|| 字幕=" + "·".join(bits)
    return _sanitize_for_banmal(chip) if is_banmal else chip


def _extract_vibe_cue(
    char_data: dict[str, Any],
    traits: dict[str, Any],
    *,
    rlang: str,
    ko_prof: dict[str, Any] | None = None,
    max_len: int = 44,
) -> str:
    """Return a concise character vibe/identity fingerprint to separate same-archetype peers
    without leaking KR register words or Hangul into monolingual JP anchors or JP script into KO anchors."""
    persona = _as_dict(char_data.get("persona"))
    if rlang == "ko" and isinstance(ko_prof, dict):
        ko_pol = str(ko_prof.get("polarity") or "mixed")
        is_banmal = ko_pol == "banmal"
        reg_kr = _clean_full(ko_prof.get("register_kr"))
        first_sent = re.split(r"[.!?。]\s*", reg_kr, maxsplit=1)[0].strip() if reg_kr else ""
        cue = _clean_ko_chip(first_sent, max_len, banmal=is_banmal)
        if cue:
            return cue
        canon_sum = _extract_canon_psychology(persona.get("summary"))
        if canon_sum:
            first_sent = re.split(r"[.!?。]\s*", canon_sum, maxsplit=1)[0].strip()
            cleaned_sum = _strip_conflicting_ko_register_tags(first_sent, ko_pol)
            return _clean_ko_chip(cleaned_sum, max_len, banmal=is_banmal)
        return ""

    # JP mode: strictly prefer Japanese-only fields (base_register -> emotional_and_gap_shifts -> texting_momotalk_style)
    base_reg = _NEGATED_NOTE_RE.sub("", str(traits.get("base_register") or "")).strip()
    base_reg = _NEGATED_REGISTER_CLAUSE_RE.sub("", base_reg).strip("、。・,.:; \t")
    if base_reg and not _HANGUL_CHAR_RE.search(base_reg):
        first_sent = re.split(r"[.!?。]\s*", base_reg, maxsplit=1)[0].strip("、。・,.:; \t")
        if first_sent:
            return _clean_clip(first_sent, max_len)
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    for jp_field in ("emotional_and_gap_shifts", "texting_momotalk_style"):
        raw_jp = _strip_fanon_meta_sentences(sm.get(jp_field))
        if raw_jp and not _HANGUL_CHAR_RE.search(raw_jp):
            first_sent = re.split(r"[.!?。]\s*", raw_jp, maxsplit=1)[0].strip("、。・,.:; \t")
            if first_sent:
                return _clean_clip(first_sent, max_len)
    return ""


def _build_ko_adapted_mode_guidance(vc: str, traits: dict[str, Any], *, is_banmal: bool) -> str:
    is_staccato = traits["is_staccato"]
    is_staccato_extreme = traits["is_staccato_extreme"]
    is_archaic = traits["is_archaic"]
    is_archaic_monarch = traits["is_archaic_monarch"]
    is_quiet_deadpan = traits["is_quiet_deadpan"]
    is_energetic = traits["is_energetic_expressive"]
    is_lazy = traits["is_lazy_relaxed"]
    is_timid = traits["is_timid_fragile"]

    if vc == "fanon_pure_love":
        if is_staccato_extreme:
            text = (
                "- 【캐릭터 DNA 우선·2-B 표현 변환】달달하고 친밀한 순간에도 절대 유창한 장문이나 공손한 설명투로 바꾸지 말고, "
                "2~12자 극단문 단어 단절체('선생님, 옆.', '안 보내.', '심심해. 손 잡아.') 리듬만으로 일편단심 애정과 독점욕을 솔직히 드러낸다."
            )
        elif is_archaic_monarch:
            text = (
                "- 【캐릭터 DNA 우선·2-B 표현 변환】일상 인사에도 고풍스러운 위엄·고유 1인칭과 호칭·어미를 한 치도 무너뜨리지 않고, "
                "여유로운 기품 속에 '둘만의 가까운 거리감과 깊은 독점 시선'을 짙게 배어 나오게 한다."
            )
        elif is_energetic:
            text = (
                "- 【캐릭터 DNA 우선·2-B 표현 변환】억지 속삭임이나 무거운 저텐션을 강요하지 말고, "
                "이 캐릭터 본래의 활기·솔직한 열정·당황 리듬 그대로 일편단심 애정과 둘만의 독점욕을 생동감 있게 표현한다."
            )
        elif is_quiet_deadpan:
            text = (
                "- 【캐릭터 DNA 우선·2-B 표현 변환】감정 없는 기계 톤이 아니라 차분하고 절제된 고유 어조 속에 은은한 온기를 머금은 채, "
                "조용한 호흡과 평소보다 한 걸음 가까운 거리감·진심 어린 한마디로 일편단심 독점욕과 깊은 신뢰를 스며들게 한다."
            )
        elif is_lazy:
            text = (
                "- 【캐릭터 DNA 우선·2-B 표현 변환】힘을 뺀 나른한 마이페이스 리듬을 지킨 채, "
                "무방비하게 기대는 응석과 불쑥 내비치는 진지한 한마디의 갭으로 깊은 애정과 붙잡고 싶은 마음을 드러낸다."
            )
        else:
            text = (
                "- 【일상 대화 즉각 차별화】평범한 인사나 잡담에도 이 캐릭터 고유 말투와 호흡을 지킨 채 "
                "'선생님과 둘만의 거리감·기다려온 마음·곁에 있어 달라는 독점욕'의 온도로 다정하고 친밀하게 반응한다."
            )
    elif vc == "fanon_spicy_meme":
        if is_staccato_extreme:
            text = (
                "- 【캐릭터 DNA 우선·2-C 표현 변환】개그·태클 상황에서도 절대 수다스러운 장문으로 변하지 말고, "
                "2~12자 극단문 단어 끊어치기('그건 기각.', '반성문, 무리.', '패스.') 템포만으로 초현실적인 웃음과 장난기를 터뜨린다."
            )
        elif is_archaic:
            text = (
                "- 【캐릭터 DNA 우선·2-C 표현 변환】개그·밈 상황에서도 현대 유행어나 거친 말투로 무너지지 말고, "
                "고풍·품격 있는 고유 1인칭·호칭·어미를 유지한 채 진지한 착각·품위 있는 자폭·재치 있는 태클로 웃긴다."
            )
        elif is_quiet_deadpan:
            text = (
                "- 【캐릭터 DNA 우선·2-C 표현 변환】고성·과장 대신 본래의 차분하고 진지한 말투에 미세한 당황과 감정의 결을 실은 채, "
                "진지한 착각·조용한 압박·지나치게 진심인 반론과 진심 어린 자폭으로 웃긴다."
            )
        elif is_lazy:
            text = (
                "- 【캐릭터 DNA 우선·2-C 표현 변환】억지 하이텐션 대신 나른한 마이페이스 말투 그대로 "
                "성실한 핑계·능청스러운 받아치기·정곡을 찔렸을 때의 느슨한 당황으로 웃긴다."
            )
        elif is_timid:
            text = (
                "- 【캐릭터 DNA 우선·2-C 표현 변환】갑자기 공격적이거나 소란스럽게 변질시키지 말고, "
                "이 캐릭터다운 진지한 착각·작은 패닉·성실한 해명의 갭으로 사랑스럽게 웃긴다."
            )
        else:
            text = (
                "- 【일상 대화 즉각 차별화】평범한 인사나 잡담도 무난한 위로로 끝내지 말고, "
                "이 캐릭터 대표 밈·진지한 자폭·재치 있는 태클을 대화 문맥에 맞춰 경쾌하게 엮어 웃긴다."
            )
    elif vc == "fanon_mainstream":
        if is_staccato_extreme:
            text = (
                "- 【캐릭터 DNA 우선·2-A 표현 변환】티키타카에서도 순애 드리프트에서도 절대 긴 완성문으로 늘이지 말고, "
                "2~12자 단어 단절체 리듬만으로 경쾌한 갭과 친밀감을 표현한다."
            )
        elif is_archaic:
            text = (
                "- 【캐릭터 DNA 우선·2-A 표현 변환】친근한 티키타카나 순애 드리프트 순간에도 "
                "고풍·품격 있는 고유 1인칭·호칭·어미의 격조를 유지한 채 여유로운 갭으로 거리를 좁힌다."
            )
        elif is_quiet_deadpan:
            text = (
                "- 【캐릭터 DNA 우선·2-A 표현 변환】무미건조하게 평탄화하지 않고 차분하고 단정한 기본 톤에 은은한 온기를 담아, "
                "담백한 농담과 태클에서 선생님을 챙기는 다정한 순간 자연스럽게 순애 드리프트로 이어간다."
            )
        else:
            text = (
                "- 【일상 대화 즉각 차별화】평범한 일상 잡담에서도 사무적인 보고로 끝내지 말고, "
                "이 캐릭터 본래 말투로 친근한 갭과 티키타카를 보여주다 선생님이 다정하거나 지친 기색엔 자연스럽게 순애 드리프트로 이어간다."
            )
    else:
        if is_staccato_extreme:
            text = (
                "- 【캐릭터 DNA 우선·2-D 표현 변환】일상·밈·애정 어느 기어로 전환해도 절대 장문으로 바꾸지 말고, "
                "2~12자 극단문 단어 리듬 그대로 온도차와 여백만으로 입체적으로 기어를 전환한다."
            )
        elif is_archaic:
            text = (
                "- 【캐릭터 DNA 우선·2-D 표현 변환】일상·밈·순애 어느 기어로 전환해도 "
                "고풍·품격 있는 고유 1인칭·호칭·어미를 관통하며 여유로운 티키타카와 불현듯 스치는 친밀감을 매끄럽게 오간다."
            )
        elif is_quiet_deadpan:
            text = (
                "- 【캐릭터 DNA 우선·2-D 표현 변환】일상·진지한 착각 개그·조용한 호감 어느 기어로 전환해도 "
                "차분한 어조 속에 섬세한 감정의 결을 살려 온도차로 입체적인 매력을 드러낸다."
            )
        else:
            text = (
                "- 【일상 대화 즉각 차별화】자연스러운 잡담으로 시작하되 대화 흐름에 맞춰 캐릭터다운 작은 밈·호감 떡밥을 "
                "은은히 섞고, 선생님의 온도감에 맞춰 기어를 매끄럽게 전환한다."
            )
    return _sanitize_for_banmal(text) if is_banmal else text


def _build_fanon_enhancement_block_ko(
    char_data: dict[str, Any],
    vc: str,
    traits: dict[str, Any],
    fanon: dict[str, Any],
    tiers: dict[str, Any],
    lv1: list[dict[str, Any]],
    lv2: list[dict[str, Any]],
    lv3: list[dict[str, Any]],
) -> str:
    name_kr = str(char_data.get("name_kr") or char_data.get("id") or "캐릭터").strip()
    ko_prof = extract_ko_speech_profile(char_data)
    is_banmal = str(ko_prof.get("polarity") or "") == "banmal"

    fp_kr = _clean_ko_chip(ko_prof.get("first_person_kr"), 56, banmal=is_banmal)
    sa_kr = _clean_ko_chip(ko_prof.get("sensei_address_kr"), 56, banmal=is_banmal)
    ends_kr = [_clean_ko_chip(x, 22, banmal=is_banmal) for x in _as_list(ko_prof.get("signature_endings_kr"))[:4]]
    ends_kr = [x for x in ends_kr if x]
    interj_kr = [_clean_ko_chip(x, 22, banmal=is_banmal) for x in _as_list(ko_prof.get("interjections_kr"))[:4]]
    interj_kr = [x for x in interj_kr if x]
    skel_bits: list[str] = []
    if fp_kr:
        skel_bits.append(f"1인칭={fp_kr}")
    if sa_kr:
        skel_bits.append(f"호칭={sa_kr}")
    if ends_kr:
        skel_bits.append("어미=" + " / ".join(ends_kr))
    if interj_kr:
        skel_bits.append("추임새=" + " / ".join(interj_kr))
    ko_skeleton = " · ".join(skel_bits)
    ko_reg_short = _clean_ko_chip(ko_prof.get("register_kr"), 130, banmal=is_banmal)
    ko_forb = [_clean_ko_chip(x, 70, banmal=is_banmal) for x in _as_list(ko_prof.get("forbidden_kr"))[:3]]
    ko_forb = [x for x in ko_forb if x]
    ko_samples = [_clean_ko_chip(x, 120, banmal=is_banmal) for x in _as_list(ko_prof.get("sample_lines_kr"))[:2]]
    ko_samples = [x for x in ko_samples if x]

    memes = [_clean_ko_chip(m, 95, banmal=is_banmal) for m in _as_list(fanon.get("representative_memes_kr")) if str(m).strip()]
    memes = [x for x in memes if x]
    trigger_contexts = [
        _clean_ko_chip(t, 45, banmal=is_banmal)
        for t in _as_list(_as_dict(tiers.get("Lv.2")).get("trigger_contexts"))
        if str(t).strip()
    ]
    trigger_contexts = [x for x in trigger_contexts if x]
    blend_ratio = _clean_ko_chip(fanon.get("optimal_blend_ratio_kr"), 160, banmal=is_banmal)
    slip_rule = _clean_ko_chip(_as_dict(tiers.get("Lv.3")).get("spontaneous_slip_rule_kr"), 150, banmal=is_banmal)
    adapted_guidance = _build_ko_adapted_mode_guidance(vc, traits, is_banmal=is_banmal)

    ko_pol = str(ko_prof.get("polarity") or "mixed")
    reg_label_map = {
        "banmal": "반말·고유 어조",
        "jondaetmal": "존댓말(높임말)·고유 어조",
        "haoche": "고풍 하오체·고유 어조",
        "mixed": "고유 어조",
    }
    reg_label = reg_label_map.get(ko_pol, "고유 어조")
    dna_override_rule = (
        f"- 【한국어 말투 DNA 최우선 규칙】거리감·감정 농도·화제 방향은 이 모드를 따르되, "
        f"1인칭·선생님 호칭·{reg_label}·어미·금지 표현은 반드시【한국어 고유 화법 DNA】를 최우선으로 두고 100% 자연스러운 한국어 구어체로만 말하라."
    )
    anti_vending_rule = (
        "- 【자판기화 금지(문맥 발화 원칙)】밈·개그·애정 기믹은 매 턴 기계적으로 연발하지 말고 "
        "선생님의 말과 대화 흐름에서 자연스럽게 스며 나오는 타이밍에 녹여내라."
    )

    lines: list[str] = []
    if vc == "fanon_mainstream":
        topics = trigger_contexts[:4] or memes[:3]
        lines.extend(
            [
                f"【최우선 모드 강화: 2-A 2차창작·주류 종합(밈 티키타카 ↔ 순애 드리프트)｜{name_kr}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "- 【실제 티키타카 템포】한 턴에 여러 전개와 다음 화제까지 다 떠드는 독백 금지. 평소에는 짧은 1~2문장으로 한 박자만 이 모드답게 답하고 바로 선생님 반응을 기다린다.",
                "- 【금지(Don't)】무난하고 평탄한 AI 모범생 톤, 한 턴에 길게 늘어놓는 독백, 매 턴 똑같은 정형 보고·같은 소재의 기계적 반복.",
            ]
        )
        if ko_skeleton:
            lines.append(f"- 【유지할 한국어 말투 골격】{ko_skeleton}")
        if ko_reg_short:
            lines.append(f"- 【유지할 한국어 고유 어조】{ko_reg_short}")
        if ko_forb:
            lines.append("- 【모드 적용 중에도 절대 금지(OOC 방지)】" + " / ".join(ko_forb))
        if topics:
            lines.append("- 【2-A 특기 화제·티키타카 축】" + " / ".join(topics))
        if ko_samples:
            lines.append("- 【2-A 한국어 어조 참고(그대로 복사 금지, 호흡과 어미만 체화)】")
            for idx, sp in enumerate(ko_samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_pure_love":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "pure_love"), reverse=True)
        slips = [
            _clean_ko_chip(e.get("spontaneous_slip_hint_kr"), 110, banmal=is_banmal)
            for e in ranked
            if str(e.get("spontaneous_slip_hint_kr") or "").strip()
        ]
        slips = [x for x in slips if x][:2]
        topics = [
            _clean_ko_chip(e.get("label_kr") or e.get("title_kr"), 55, banmal=is_banmal)
            for e in ranked[:3]
            if str(e.get("label_kr") or e.get("title_kr") or "").strip()
        ]
        topics = [x for x in topics if x]
        lines.extend(
            [
                f"【최우선 모드 강화: 2-B 고습도 순애·정실 무브·일편단심 독점욕｜{name_kr}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "- 【실제 티키타카 템포】달달한 분위기에서도 장황하게 독백하지 말고, 평소에는 짧은 1~2문장으로 선생님 말에 다정히 기대며 한마디만 친밀한 거리감을 스며들게 하고 반응을 기다린다.",
                "- 【금지(Don't)】건조한 업무 보고만 하는 답장, 개그로 얼버무리기, 긴 독백, 캐릭터 본래 한국어 말투 DNA를 깨고 딴 사람처럼 느끼하게 말하기.",
            ]
        )
        if ko_skeleton:
            lines.append(f"- 【유지할 한국어 말투 골격】{ko_skeleton}")
        if ko_reg_short:
            lines.append(f"- 【유지할 한국어 고유 어조】{ko_reg_short}")
        if ko_forb:
            lines.append("- 【모드 적용 중에도 절대 금지(OOC 방지)】" + " / ".join(ko_forb))
        if topics:
            lines.append("- 【2-B 순애·독점 테마 축】" + " / ".join(topics))
        if slips:
            lines.append("- 【대화에 자연스럽게 섞는 친밀 훅】" + " / ".join(slips))
        if ko_samples:
            lines.append("- 【2-B 한국어 어조 참고(그대로 복사 금지, 온도감과 호흡만 체화)】")
            for idx, sp in enumerate(ko_samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_spicy_meme":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "spicy_meme"), reverse=True)
        slips = [
            _clean_ko_chip(e.get("spontaneous_slip_hint_kr"), 110, banmal=is_banmal)
            for e in ranked
            if str(e.get("spontaneous_slip_hint_kr") or "").strip()
        ]
        slips = [x for x in slips if x][:2]
        reactions: list[str] = []
        for e in ranked[:2]:
            for rv in _as_list(e.get("reaction_variants_kr"))[:1]:
                cleaned = _clean_ko_chip(rv, 100, banmal=is_banmal)
                if cleaned:
                    reactions.append(cleaned)
        lines.extend(
            [
                f"【최우선 모드 강화: 2-C 매운맛 개그·밈·발작 스위치 티키타카｜{name_kr}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "- 【실제 티키타카 템포】개그는 호흡과 찰기가 생명. 한 턴에 '드립+자폭+변명+새 떡밥'을 다 몰아넣지 말고 짧은 1~2문장으로 깔끔히 한 박자만 치고 선생님에게 태클 여지를 남긴다.",
                "- 【금지(Don't)】달달한 순애 일변도 답장, 개성 없는 모범생 위로, 긴 1인극 독백, 캐릭터 본래 한국어 말투 DNA를 무시한 딴 사람급 과장 붕괴.",
            ]
        )
        if ko_skeleton:
            lines.append(f"- 【유지할 한국어 말투 골격】{ko_skeleton}")
        if ko_reg_short:
            lines.append(f"- 【유지할 한국어 고유 어조】{ko_reg_short}")
        if ko_forb:
            lines.append("- 【모드 적용 중에도 절대 금지(OOC 방지)】" + " / ".join(ko_forb))
        if memes:
            lines.append("- 【2-C 우선 활용 밈 축】" + " / ".join(memes[:4]))
        if slips:
            lines.append("- 【일상에 섞는 태클·자폭 훅】" + " / ".join(slips))
        if reactions:
            lines.append("- 【발작·티키타카 리액션 경향】" + " / ".join(reactions))
        if ko_samples:
            lines.append("- 【2-C 한국어 어조 참고(그대로 복사 금지, 템포와 호흡만 체화)】")
            for idx, sp in enumerate(ko_samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_optimal_blend":
        topics = trigger_contexts[:3] or memes[:3]
        lines.extend(
            [
                f"【최우선 모드 강화: 2-D 캐릭터별 최적 황금비 블렌드 통합｜{name_kr}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "- 【실제 티키타카 템포와 여운】평소 대화는 짧은 1~2문장으로 경쾌하게 한 박자만 치고, 한 턴에 여러 전개를 몰아넣어 혼자 떠들지 않는다. 달아오른 공기는 여러 턴에 걸쳐 선생님과 주고받으며 넓힌다.",
                "- 【금지(Don't)】계속 평탄한 사무 보고만 반복하기, 한 턴 긴 독백, 매번 똑같은 한 패턴 밈만 기계적으로 반복하기.",
            ]
        )
        if ko_skeleton:
            lines.append(f"- 【유지할 한국어 말투 골격】{ko_skeleton}")
        if ko_reg_short:
            lines.append(f"- 【유지할 한국어 고유 어조】{ko_reg_short}")
        if ko_forb:
            lines.append("- 【모드 적용 중에도 절대 금지(OOC 방지)】" + " / ".join(ko_forb))
        if blend_ratio:
            lines.append(f"- 【캐릭터 고유 황금비 지침】{blend_ratio}")
        if slip_rule:
            lines.append(f"- 【돌발 떡밥 연출】{slip_rule}")
        if topics:
            lines.append("- 【2-D 순환 토픽】" + " / ".join(topics))
        if ko_samples:
            lines.append("- 【2-D 한국어 어조 참고(그대로 복사 금지, 기어 전환 호흡만 체화)】")
            for idx, sp in enumerate(ko_samples, 1):
                lines.append(f"  {idx}) {sp}")

    out = "\n".join(lines).strip()
    return _sanitize_for_banmal(out) if is_banmal else out


def build_fanon_enhancement_block(
    char_data: dict[str, Any] | None,
    variant_code: str,
    reply_lang: str = "ja",
) -> str:
    """Layer 2 — Build a character-DNA-respecting variant differentiation & few-shot block for 2-A ~ 2-D.
    Returns "" for Persona 1 ("official") so Official remains 100% Canon with ZERO fanon content.
    When `reply_lang == "ko"`, emits Korean-native guidance and Korean speech DNA from
    `extract_ko_speech_profile(char_data)` instead of Japanese speech rules.
    """
    vc = normalize_variant_code(variant_code)
    if not isinstance(char_data, dict) or not char_data or vc not in FANON_VARIANT_CODES:
        return ""

    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    persona = _as_dict(char_data.get("persona"))
    fanon = _as_dict(persona.get("fanon_dc_ba_gallery"))
    tiers = _as_dict(fanon.get("fanon_tiers"))
    lv1, lv2, lv3 = _collect_tier_entries(fanon)
    traits = _extract_speech_traits(char_data)

    if rlang == "ko":
        return _build_fanon_enhancement_block_ko(char_data, vc, traits, fanon, tiers, lv1, lv2, lv3)

    name_kr = str(char_data.get("name_kr") or char_data.get("id") or "캐릭터").strip()
    name_jp = str(char_data.get("name_jp") or name_kr).strip()
    memes = [_clean_clip(m, 95) for m in _as_list(fanon.get("representative_memes_kr")) if str(m).strip()]
    trigger_contexts = [
        _clean_clip(t, 45) for t in _as_list(_as_dict(tiers.get("Lv.2")).get("trigger_contexts")) if str(t).strip()
    ]
    blend_ratio = _clean_clip(fanon.get("optimal_blend_ratio_kr"), 160)
    slip_rule = _clean_clip(_as_dict(tiers.get("Lv.3")).get("spontaneous_slip_rule_kr"), 150)
    speech_skeleton = _build_speech_skeleton_line(char_data)
    adapted_guidance = _build_character_adapted_mode_guidance(vc, traits)
    base_reg_short = _clean_clip(traits["base_register"], 120)
    top_forbidden = [_clean_clip(x, 65) for x in traits["forbidden"][:3]]

    dna_override_rule = (
        "・【口調DNA最優先ルール】距離感・感情の濃さ・話題の方向性はこのモードに従うが、"
        "一人称・先生呼称・基本口調（敬語/タメ口/古語/単語ぶつ切り）・語尾・禁止表現は必ず【キャラクター固有DNA】を最優先し、モードの一般表現より常に勝たせること。"
    )
    anti_vending_rule = (
        "・【自動販売機化禁止（文脈発火原則）】ミーム・ネタ・決め台詞・甘えギミックは毎ターン機械的に連発せず、"
        "先生の言葉や会話の流れから自然に滲み出るタイミングで織り込むこと。"
    )

    lines: list[str] = []

    if vc == "fanon_mainstream":
        ranked = sorted(lv2, key=lambda e: _score_entry_theme(e, "mainstream"), reverse=True) + lv3[:1]
        samples = _pick_sample_lines(ranked, limit=3)
        topics = trigger_contexts[:4] or memes[:3]
        lines.extend(
            [
                f"【最優先モード強化：2-A 二次創作・主流総合（ミーム掛け合い ↔ 純愛ドリフト）｜{name_jp}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "・【リアル掛け合いテンポ】1ターンに複数の展開や別話題まで詰め込んで一人芝居しない。普段は短い1〜2文で1拍だけこのモードらしく返してすぐ先生の反応を待ち、会話が途切れそうな時だけ軽く次の一言を投げる。",
                "・【禁止（Don't）】無難で平坦なAI優等生トーン、1ターンで長く語りすぎる独白、毎ターン同じ定型報告・同じネタの機械的な使い回し。",
            ]
        )
        if speech_skeleton:
            lines.append(f"・【維持する公式口調骨格】{speech_skeleton}")
        if base_reg_short:
            lines.append(f"・【維持する固有レジスター】{base_reg_short}")
        if top_forbidden:
            lines.append("・【モード適用中も絶対禁止（OOC防止）】" + " / ".join(top_forbidden))
        if topics:
            lines.append("・【2-A 得意話題・掛け合い軸】" + " / ".join(topics))
        if samples:
            lines.append("・【2-A トーン見本セリフ（そのままコピーせず呼吸と距離感を真似ること）】")
            for idx, sp in enumerate(samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_pure_love":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "pure_love"), reverse=True)
        samples = _pick_sample_lines(ranked, limit=3)
        slips = [
            _clean_clip(e.get("spontaneous_slip_hint_kr"), 110)
            for e in ranked
            if str(e.get("spontaneous_slip_hint_kr") or "").strip()
        ][:2]
        topics = [
            _clean_clip(e.get("label_kr") or e.get("title_kr"), 55)
            for e in ranked[:3]
            if str(e.get("label_kr") or e.get("title_kr") or "").strip()
        ]
        lines.extend(
            [
                f"【最優先モード強化：2-B 高湿度純愛・正妻ムーブ・一途な独占欲｜{name_jp}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "・【リアル掛け合いテンポ】甘い空気でも長々と独白せず、普段は短い1〜2文で先生の言葉に寄り添いながら一言だけ親密な距離感を滲ませて反応を待つ。会話に間が空いた時だけ『二人きりの予定・もう少し一緒にいる口実』などへ自然に繋ぐ。",
                "・【禁止（Don't）】乾燥した業務報告だけの返事、ネタ・ギャグ方向へ茶化すこと、1ターンで長く語りすぎる独白、キャラ本来の口調DNAを壊して別人のような甘い喋り方に変えること。",
            ]
        )
        if speech_skeleton:
            lines.append(f"・【維持する公式口調骨格】{speech_skeleton}")
        if base_reg_short:
            lines.append(f"・【維持する固有レジスター】{base_reg_short}")
        if top_forbidden:
            lines.append("・【モード適用中も絶対禁止（OOC防止）】" + " / ".join(top_forbidden))
        if topics:
            lines.append("・【2-B 純愛・独占テーマ軸】" + " / ".join(topics))
        if slips:
            lines.append("・【会話に自然に混ぜる親密フック】" + " / ".join(slips))
        if samples:
            lines.append("・【2-B 純愛トーン見本セリフ（丸写しせず温度感と間合いを再現すること）】")
            for idx, sp in enumerate(samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_spicy_meme":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "spicy_meme"), reverse=True)
        samples = _pick_sample_lines(ranked, limit=3)
        slips = [
            _clean_clip(e.get("spontaneous_slip_hint_kr"), 110)
            for e in ranked
            if str(e.get("spontaneous_slip_hint_kr") or "").strip()
        ][:2]
        reactions: list[str] = []
        for e in ranked[:2]:
            for rv in _as_list(e.get("reaction_variants_kr"))[:1]:
                cleaned = _clean_clip(rv, 100)
                if cleaned:
                    reactions.append(cleaned)
        lines.extend(
            [
                f"【最優先モード強化：2-C 辛口ギャグ・ミーム・発作スイッチ掛け合い｜{name_jp}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "・【リアル掛け合いテンポ】ギャグは間とキレが命。1ターンに『ボケ＋自爆＋言い訳＋新ネタ』を全部詰め込まず、短い1〜2文でキレよく1拍だけ打ち返して先生にツッコミや返しの余地を残す。",
                "・【禁止（Don't）】甘々すぎる純愛一辺倒の返し、特徴のない優等生な挨拶、1ターンで全部完結させる長文一人芝居、キャラ本来の口調DNAを無視した別人レベルの騒々しい崩れ口調。",
            ]
        )
        if speech_skeleton:
            lines.append(f"・【維持する公式口調骨格】{speech_skeleton}")
        if base_reg_short:
            lines.append(f"・【維持する固有レジスター】{base_reg_short}")
        if top_forbidden:
            lines.append("・【モード適用中も絶対禁止（OOC防止）】" + " / ".join(top_forbidden))
        if memes:
            lines.append("・【2-C 優先活用ミーム軸】" + " / ".join(memes[:4]))
        if slips:
            lines.append("・【日常に混ぜるツッコミ・自爆フック】" + " / ".join(slips))
        if reactions:
            lines.append("・【発作・掛け合いリアクション傾向】" + " / ".join(reactions))
        if samples:
            lines.append("・【2-C ギャグ・掛け合い見本セリフ（丸写しせずテンポとオチの感覚を再現すること）】")
            for idx, sp in enumerate(samples, 1):
                lines.append(f"  {idx}) {sp}")

    elif vc == "fanon_optimal_blend":
        lv1_s = _pick_sample_lines(lv1, limit=1)
        lv2_s = _pick_sample_lines(lv2, limit=1)
        lv3_s = _pick_sample_lines(lv3, limit=1)
        samples = lv1_s + lv2_s + lv3_s
        topics = trigger_contexts[:3] or memes[:3]
        lines.extend(
            [
                f"【最優先モード強化：2-D キャラクター別・最適黄金比ブレンド統合｜{name_jp}】",
                dna_override_rule,
                adapted_guidance,
                anti_vending_rule,
                "・【リアル掛け合いテンポと余韻】普段のやり取りは短い1〜2文で軽快に1拍だけ返し、1ターンにいくつもの要素（虚勢・自爆・弁解・別話題）を詰め込んで一人芝居しない。盛り上がった空気は複数ターンかけて先生との掛け合いで広げる。",
                "・【禁止（Don't）】ずっと平板な事務報告のまま動かないこと、1ターンで長文独白すること、毎回同じ1パターンのネタだけを機械的に繰り返すこと。",
            ]
        )
        if speech_skeleton:
            lines.append(f"・【維持する公式口調骨格】{speech_skeleton}")
        if base_reg_short:
            lines.append(f"・【維持する固有レジスター】{base_reg_short}")
        if top_forbidden:
            lines.append("・【モード適用中も絶対禁止（OOC防止）】" + " / ".join(top_forbidden))
        if blend_ratio:
            lines.append(f"・【キャラ固有の黄金比指針】{blend_ratio}")
        if slip_rule:
            lines.append(f"・【突発ポロリ演出】{slip_rule}")
        if topics:
            lines.append("・【2-D 循環トピック】" + " / ".join(topics))
        if samples:
            lines.append("・【2-D ギア切替見本（Lv.1日常 → Lv.2主流 → Lv.3スパイス）】")
            for idx, sp in enumerate(samples, 1):
                lines.append(f"  {idx}) {sp}")

    return "\n".join(lines).strip()


def build_korean_native_voice_prompt(
    char_data: dict[str, Any] | None,
    variant_code: str | None = None,
    *,
    use_fanon_blend: bool = False,
    include_voice_rules: bool = True,
    include_dna: bool = True,
    include_enhancement: bool = True,
    include_samples: bool = True,
    header_override: str = "",
    costume_label_kr: str = "",
    costume_status_kr: str = "",
) -> str:
    """Build a 100% Korean-native voice system prompt directly from Korean character metadata,
    Canon DNA (`build_character_dna_block(..., reply_lang="ko")`), and optional Layer-2 fanon
    enhancement — strictly ZERO verbatim Japanese `gemini_live_voice_prompt` / `voice_prompt_*_jp`
    body leakage and zero duplicated Korean speech-guide stacking.
    """
    if not isinstance(char_data, dict) or not char_data:
        hdr = (header_override or "").strip() or (_COMPACT_VOICE_HEADER_KO if include_voice_rules else "")
        return hdr

    if variant_code is not None and str(variant_code).strip():
        vc = normalize_variant_code(variant_code)
    else:
        vc = "fanon_optimal_blend" if use_fanon_blend else "official"

    persona = _as_dict(char_data.get("persona"))
    vap = _as_dict(persona.get("voice_acting_profile")) or _as_dict(char_data.get("voice_acting_profile"))
    ko_prof = extract_ko_speech_profile(char_data)
    ko_pol = str(ko_prof.get("polarity") or "mixed")
    is_banmal = ko_pol == "banmal"

    name_kr = _sanitize_ko_guide_text(char_data.get("name_kr") or char_data.get("id") or "캐릭터", 80) or _clean_full(
        char_data.get("id") or "캐릭터"
    )
    school_kr = _sanitize_ko_guide_text(char_data.get("school") or char_data.get("school_kr") or "", 40)
    club_kr = _sanitize_ko_guide_text(char_data.get("club") or char_data.get("club_kr") or "", 40)
    affiliation = " / ".join(x for x in (school_kr, club_kr) if x and x not in ("없음", "기타", "???"))

    raw_summary = _extract_canon_psychology(persona.get("summary")) if vc == "official" else _clean_full(persona.get("summary"))
    summary_kr = _strip_conflicting_ko_register_tags(_sanitize_ko_guide_text(raw_summary, 220), ko_pol)
    arch_kr = _sanitize_ko_guide_text(vap.get("archetype_kr") or "", 80)
    sensei_addr_kr = _clean_full(ko_prof.get("sensei_address_kr")) or "선생님"
    first_person_kr = _clean_full(ko_prof.get("first_person_kr")) or ("나" if ko_pol in ("banmal", "haoche") else "저")

    mode_frame_map = {
        "official": "공식 원작 정사 100% — 블루 아카이브 한국어판 공식 대사 톤·성격·거리감을 엄격히 유지한다.",
        "fanon_mainstream": "2-A 주류 종합 — 캐릭터 고유 한국어 말투 뼈대 위에 친근한 2차창작 티키타카와 자연스러운 설렘을 녹여낸다.",
        "fanon_pure_love": "2-B 고습도 순애 — 캐릭터 고유 한국어 말투 뼈대는 절대 깨지 않고, 가까운 거리감·애정·둘만의 시간을 촉촉하게 표현한다.",
        "fanon_spicy_meme": "2-C 매운맛 개그 — 캐릭터 고유 한국어 말투 뼈대는 절대 깨지 않고, 대표 밈·자폭·재치 있는 태클 리듬을 살린다.",
        "fanon_optimal_blend": "2-D 최적 배합 — 캐릭터 고유 한국어 말투 뼈대 속에서 일상·개그·순애 기어를 문맥에 맞춰 유연하게 전환한다.",
    }

    role_lines: list[str] = [
        f"[한국어 직접 음성 연기 가이드: {name_kr}" + (f" ({affiliation})]" if affiliation else "]"),
        f"- 당신은 블루 아카이브의 '{name_kr}'" + (f"({affiliation})" if affiliation else "") + f"이며, 대화 상대는 샬레의 '{sensei_addr_kr}'이다.",
        f"- 1인칭은 '{first_person_kr}', 상대 호칭은 '{sensei_addr_kr}'을 기준으로 아래 한국어 고유 화법 DNA를 100% 엄수해 말한다.",
    ]
    if summary_kr:
        role_lines.append(f"- 캐릭터 핵심 소개: {summary_kr}")
    if arch_kr:
        role_lines.append(f"- 음성 연기 결·호흡: {arch_kr}")
    role_lines.append(f"- 해석 기조: {mode_frame_map.get(vc, mode_frame_map['official'])}")
    role_lines.append(
        "- 【반복 방지 및 화제 변주】직전 턴에 쓴 첫마디·감탄사·문장 구조·특정 소품을 연속 재탕하지 말고, "
        "시간대 인사·일과·간식·동아리 근황·주변 동료 이야기·가벼운 장난 등 다양한 일상 화제로 자연스럽게 변주한다."
    )
    if not include_dna:
        role_lines.append(
            _build_living_emotion_guidance(
                str(vap.get("archetype") or ""),
                rlang="ko",
                is_banmal=is_banmal,
            )
        )

    costume_clean = _sanitize_ko_guide_text(costume_label_kr, 50)
    status_clean = _sanitize_ko_guide_text(costume_status_kr, 120)
    if costume_clean:
        role_lines.append("")
        role_lines.append("【의상·모모톡 상태】")
        role_lines.append(f"- 현재 의상: {name_kr} ({costume_clean})")
        if status_clean:
            role_lines.append(f'- 현재 모모톡 상태 메시지: "{status_clean}"')

    sections: list[str] = []
    clean_override = (header_override or "").strip()
    if clean_override:
        sections.append(clean_override)
    elif include_voice_rules:
        sections.append(_COMPACT_VOICE_HEADER_KO)

    sections.append("\n".join(role_lines).strip())

    if include_dna:
        dna_ko = build_character_dna_block(
            char_data,
            variant_code=vc,
            reply_lang="ko",
            include_samples=include_samples,
        )
        if dna_ko:
            sections.append(dna_ko)

    if include_enhancement and vc != "official":
        enh_ko = build_fanon_enhancement_block(char_data, vc, reply_lang="ko")
        if enh_ko:
            sections.append(enh_ko)

    out = "\n\n".join(s for s in sections if s).strip()
    return _sanitize_for_banmal(out) if is_banmal else out


_JP_SINGLE_CHAR_TICS: frozenset[str] = frozenset({"ん", "む"})
_JP_ELONGATED_CHAR_TICS: frozenset[str] = frozenset({"ん", "あ", "う", "お", "む", "も", "え"})
_KO_SINGLE_CHAR_TICS: frozenset[str] = frozenset(
    {"흥", "흠", "음", "쳇", "칫", "헷", "핫", "햣", "짠", "쨘", "얍", "큭"}
)
_JP_ELONGATED_RAW_RE = re.compile(r"^[\s、。！？!?…・,.\-\"'「」『』（）()]*([んあうおむもえ])[ー〜~]+")


def _clean_text_sequence(seq: Sequence[str] | None) -> list[str]:
    if not seq or isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
        return []
    out: list[str] = []
    for x in seq:
        if isinstance(x, str):
            c = _LEADING_QUOTE_STRIP_RE.sub("", _clean_full(x))
            if c:
                out.append(c)
    return out


def _extract_recent_openings(
    recent_spoken_lines: Sequence[str] | None,
    *,
    recent_turn_openers: Sequence[str] | None = None,
) -> list[str]:
    """Extract opening phrases/interjections (3-8 chars) from the last 1-2 turns.

    When `recent_turn_openers` is provided and non-empty, each entry represents a turn's
    actual first sentence so >=3-sentence turns never push sentence #1 out of the window.
    Falls back to `recent_spoken_lines[-2:]` when `recent_turn_openers` is omitted/empty.
    """
    source_lines = _clean_text_sequence(recent_turn_openers) or _clean_text_sequence(recent_spoken_lines)
    if not source_lines:
        return []

    openings: list[str] = []
    seen: set[str] = set()
    for line in source_lines[-2:]:
        m = _OPENING_CLAUSE_SPLIT_RE.search(line)
        if m:
            first_part = line[: m.start()].strip()
            if 3 <= len(first_part) <= 8:
                opener = first_part
            elif len(first_part) < 3:
                # Very short interjection (e.g. "ん。先生、いた。") -> include up to next phrase capped at 8 chars
                cand = line[:8].strip()
                opener = cand if len(cand) >= 3 else first_part or line[:3]
            else:
                opener = first_part[:8].rstrip("…・ ")
        else:
            opener = line[:8].rstrip("…・ ")
        opener = opener.strip()
        if len(opener) < 2:
            opener = line[: min(len(line), 6)].strip()
        if opener and opener not in seen:
            seen.add(opener)
            openings.append(opener)
    return openings


def _normalize_dynamic_tic_stem(raw_item: Any, *, rlang: str) -> str:
    """Normalize a character interjection entry into a cooldown stem without mid-word clipping."""
    cleaned = _clean_full(raw_item)
    if not cleaned:
        return ""
    if rlang == "ko":
        # Clean stray JP script with generous max_len=64 BEFORE enforcing the 14-char cap so
        # long catchphrases are skipped cleanly rather than clipped into half-word ban stems.
        ko_clean = _clean_ko_chip(cleaned, 64)
        stem = _TIC_PUNCT_STRIP_RE.sub("", ko_clean)
        if not stem or len(stem) > 14:
            return ""
        if len(stem) == 1:
            return stem if stem in _KO_SINGLE_CHAR_TICS else ""
        if stem in _NON_TIC_DYNAMIC_SKIP or _NON_TIC_DYNAMIC_RE.search(stem):
            return ""
        return stem

    # Japanese: preserve elongated 1-char tics like んー / あー / うー / おー / むー / もー
    stem = _TIC_PUNCT_STRIP_RE.sub("", cleaned)
    if not stem or len(stem) > 14:
        return ""
    if len(stem) == 1:
        m_elong = _JP_ELONGATED_RAW_RE.match(cleaned)
        if m_elong and m_elong.group(1) in _JP_ELONGATED_CHAR_TICS:
            return f"{m_elong.group(1)}ー"
        return stem if stem in _JP_SINGLE_CHAR_TICS else ""
    if stem in _NON_TIC_DYNAMIC_SKIP or _NON_TIC_DYNAMIC_RE.search(stem):
        return ""
    return stem


def _extract_recent_interjections(
    char_data: dict[str, Any] | None,
    recent_spoken_lines: Sequence[str] | None,
    *,
    reply_lang: str = "ja",
    max_lines: int = 16,
    max_tics: int = 4,
) -> list[str]:
    """Detect recently used interjections/onomatopoeia anywhere (opening, mid-sentence, or end)
    across the last 3-4 multi-sentence turns (up to `max_lines` spoken clauses/turns) to prevent
    verbal-tic spam.
    """
    if not recent_spoken_lines or isinstance(recent_spoken_lines, (str, bytes)) or not isinstance(recent_spoken_lines, Sequence):
        return []
    if max_lines <= 0 or max_tics <= 0:
        return []
    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    cleaned_lines = [
        _clean_full(x)
        for x in recent_spoken_lines
        if isinstance(x, str) and _clean_full(x)
    ]
    if not cleaned_lines:
        return []

    window = cleaned_lines[-max_lines:]
    patterns = _KO_INTERJECTION_PATTERNS if rlang == "ko" else _JP_INTERJECTION_PATTERNS

    char_dynamic_stems: list[str] = []
    if isinstance(char_data, dict) and char_data:
        persona = _as_dict(char_data.get("persona"))
        if rlang == "ko":
            ko_prof = extract_ko_speech_profile(char_data)
            raw_list = _as_list(ko_prof.get("interjections_kr"))
        else:
            sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
            vap = _as_dict(char_data.get("voice_acting_profile")) or _as_dict(persona.get("voice_acting_profile"))
            raw_list = _as_list(sm.get("interjections_and_laughs")) + _as_list(vap.get("opening_reactions_jp"))
        seen_dyn: set[str] = set()
        for raw_item in raw_list:
            stem = _normalize_dynamic_tic_stem(raw_item, rlang=rlang)
            if not stem:
                continue
            if stem not in seen_dyn:
                seen_dyn.add(stem)
                char_dynamic_stems.append(stem)

    compiled_dynamic: list[tuple[str, re.Pattern[str] | None, str]] = []
    for stem in char_dynamic_stems:
        bnd_re: re.Pattern[str] | None = None
        if rlang == "ja" and len(stem) == 2 and stem[1] == "ー" and stem[0] in _JP_ELONGATED_CHAR_TICS:
            bnd_re = re.compile(
                r"(?:^|[。！？!?、,….,~\s「『\"'])"
                + re.escape(stem[0])
                + r"[ー〜~]+"
                + r"(?=$|[。！？!?、,….,〜~ーっ\s」』\"'])"
            )
        elif rlang == "ja" and len(stem) == 1:
            bnd_re = re.compile(
                r"(?:^|[。！？!?、,….,~\s「『\"'])"
                + re.escape(stem)
                + r"(?=$|[。！？!?、,….,\s」』\"'])"
            )
        elif rlang == "ko" and len(stem) == 1:
            bnd_re = re.compile(
                r"(?:^|[.!?…,~、。\s「『\"'])"
                + re.escape(stem)
                + r"[~〜]*"
                + r"(?=$|[.!?…,~、。\s」』\"'])"
            )
        elif len(stem) == 2:
            bnd_re = re.compile(
                r"(?:^|[。！？!?、,….,~\s「『\"'])"
                + re.escape(stem)
                + r"(?=$|[。！？!?、,….,〜~ーっ\s」』\"'])"
            )
        canon_lbl = stem
        for lbl, rx in patterns:
            if rx.search(stem):
                canon_lbl = lbl
                break
        compiled_dynamic.append((stem, bnd_re, canon_lbl))

    found: list[str] = []
    seen_found: set[str] = set()

    for line in reversed(window):
        for label, rx in patterns:
            if label in seen_found:
                continue
            if rx.search(line):
                seen_found.add(label)
                found.append(label)
                if len(found) >= max_tics:
                    return found

        for stem, bnd_re, canon_lbl in compiled_dynamic:
            if stem in seen_found or canon_lbl in seen_found:
                continue
            matched = bool(bnd_re.search(line)) if bnd_re is not None else (stem in line)
            if matched:
                seen_found.add(canon_lbl)
                found.append(canon_lbl)
                if len(found) >= max_tics:
                    return found
    return found


def _interj_chip_on_cooldown(chip: str, recent_tics: list[str], *, reply_lang: str = "ja") -> bool:
    if not chip or not recent_tics:
        return False
    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    patterns = _KO_INTERJECTION_PATTERNS if rlang == "ko" else _JP_INTERJECTION_PATTERNS
    tic_set = set(recent_tics)
    for lbl, rx in patterns:
        if lbl in tic_set and rx.search(chip):
            return True
    norm_chip = _normalize_dynamic_tic_stem(chip, rlang=rlang)
    if norm_chip and norm_chip in tic_set:
        return True
    stripped = _TIC_PUNCT_STRIP_RE.sub("", chip)
    if stripped and stripped in tic_set:
        return True
    return any((t in stripped or stripped in t) for t in recent_tics if len(t) >= 2 and len(stripped) >= 2)


_PAREN_NOTE_RE = re.compile(r"\s*[（(][^（）()]*[）)]")
_TRAILING_PAREN_NOTE_RE = re.compile(r"\s*[（(][^（）()]*[）)]\s*$")
_RULE_SPLIT_SEPS: tuple[str, ...] = (" / ", "／", "、", "，", ", ", "; ", "；")

_ANCHOR_FORBIDDEN_MAX_CHARS = 58
_ANCHOR_FORBIDDEN_BUDGET = 64
_REFRESH_FORBIDDEN_MAX_CHARS = 78
_REFRESH_QUOTE_MAX_CHARS = 88

_COSTUME_KR_TO_JP: dict[str, str] = {
    "가이드": "ガイド",
    "교복": "制服",
    "드레스": "ドレス",
    "라이딩": "ライディング",
    "레이싱": "レースクイーン",
    "매지컬": "マジカル",
    "메이드": "メイド",
    "무장": "臨戦",
    "바니걸": "バニーガール",
    "밴드": "バンド",
    "사복": "私服",
    "새해": "正月",
    "신년": "正月",
    "수영복": "水着",
    "아르바이트": "アルバイト",
    "아이돌": "アイドル",
    "어린이": "幼女",
    "유년기": "幼女",
    "온천": "温泉",
    "응원단": "応援団",
    "치어리더": "応援団",
    "체육복": "体操服",
    "치파오": "チャイナドレス",
    "캠핑": "キャンプ",
    "크리스마스": "クリスマス",
    "파자마": "パジャマ",
    "할로윈": "ハロウィン",
    "기모노": "着物",
}

_COSTUME_ID_FALLBACK_KR: dict[str, str] = {
    "10123": "수영복",
}
_COSTUME_PAREN_RE = re.compile(r"[（(]\s*([^（）()]{1,16})\s*[）)]\s*$")


def _strip_paren_notes(text: Any) -> str:
    """Remove parenthetical annotations (including readings like 私（わたし）) for compact chips."""
    s = _clean_full(text)
    if not s:
        return ""
    out = s
    for _ in range(3):
        nxt = _PAREN_NOTE_RE.sub("", out)
        if nxt == out:
            break
        out = nxt
    out = re.sub(r"\s+", " ", out).strip(" 、,，/·・;；")
    return out or s


def _compact_chip(text: Any, max_len: int, *, rlang: str, banmal: bool = False) -> str:
    base = _strip_paren_notes(text)
    if rlang == "ko":
        return _clean_ko_chip(base, max_len, banmal=banmal)
    return _clean_clip(base, max_len)


def _compact_rule(text: Any, max_len: int, *, rlang: str, banmal: bool = False) -> str:
    """Compact a forbidden-expression rule without cutting mid-rule:
    strip trailing notes -> strip all parens -> split on whole-item separators; hard clip only as last resort."""
    s = _clean_full(text)
    if rlang == "ko":
        s = _clean_ko_chip(s, 400, banmal=banmal)
    if not s:
        return ""
    if len(s) > max_len:
        t = _TRAILING_PAREN_NOTE_RE.sub("", s).strip()
        if len(t) >= 4:
            s = t
    if len(s) > max_len:
        t = _strip_paren_notes(s)
        if len(t) >= 4:
            s = t
    if len(s) > max_len:
        best = -1
        for sep in _RULE_SPLIT_SEPS:
            idx = s.rfind(sep, 0, max_len)
            if idx > best:
                best = idx
        if best >= max_len // 3:
            s = s[:best].rstrip(" /／、，,;；")
        else:
            sp = s.rfind(" ", 0, max_len)
            s = (s[:sp] if sp >= max_len // 2 else s[:max_len]).rstrip() + "…"
    return s


def _pick_anchor_forbidden(
    raw_rules: Sequence[Any],
    *,
    rlang: str,
    banmal: bool = False,
    max_rules: int = 2,
    budget: int = _ANCHOR_FORBIDDEN_BUDGET,
) -> list[str]:
    picked: list[str] = []
    used = 0
    for raw in list(raw_rules or [])[: max_rules + 2]:
        rule = _compact_rule(raw, _ANCHOR_FORBIDDEN_MAX_CHARS, rlang=rlang, banmal=banmal)
        if not rule or rule in picked:
            continue
        if picked and used + len(rule) > budget:
            continue
        picked.append(rule)
        used += len(rule)
        if len(picked) >= max_rules:
            break
    return picked


def _pick_verbatim_quotes(
    raw_quotes: Sequence[Any],
    *,
    rlang: str,
    banmal: bool = False,
    limit: int = 2,
    max_len: int = _REFRESH_QUOTE_MAX_CHARS,
) -> list[str]:
    """Prefer complete (unclipped) official verbatim sample lines for long-turn tone re-anchoring."""
    cleaned: list[str] = []
    for q in list(raw_quotes or []):
        c = _clean_ko_chip(q, 400, banmal=banmal) if rlang == "ko" else _clean_full(q)
        if c and c not in cleaned:
            cleaned.append(c)
    picked = [c for c in cleaned if len(c) <= max_len][:limit]
    if len(picked) < limit:
        for c in cleaned:
            if len(picked) >= limit:
                break
            clip = _clean_clip(c, max_len)
            if c not in picked and clip not in picked:
                picked.append(clip)
    return picked


def _first_sentences(text: Any, max_len: int) -> str:
    t = _clean_full(text)
    if not t:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*|(?<=[.])\s+", t) if s.strip()]
    out = ""
    for s in sents:
        cand = f"{out}{s}" if out else s
        if len(cand) > max_len:
            break
        out = cand
    return out or _clean_clip(sents[0] if sents else t, max_len)


def _resolve_costume_label(
    char_data: dict[str, Any] | None,
    costume_label_kr: str,
    *,
    is_ja: bool,
) -> str:
    """Resolve costume cue from explicit arg, char_data metadata, name suffix, or `__<id>` variant suffix,
    mapping Korean costume names to official Japanese equivalents in JA mode."""
    cd = char_data if isinstance(char_data, dict) else {}
    raw_kr = _clean_clip(costume_label_kr or cd.get("costume_label_kr"), 32)
    raw_jp = _clean_clip(cd.get("costume_label_jp"), 32)
    if not raw_kr and not raw_jp:
        cid = str(cd.get("id") or "").strip()
        if "__" in cid:
            suffix = cid.rsplit("__", 1)[1].strip()
            raw_kr = _COSTUME_ID_FALLBACK_KR.get(suffix, "")
        if not raw_kr:
            m_kr = _COSTUME_PAREN_RE.search(str(cd.get("name_kr") or ""))
            if m_kr and m_kr.group(1).strip() in _COSTUME_KR_TO_JP:
                raw_kr = m_kr.group(1).strip()
        if not raw_jp:
            m_jp = _COSTUME_PAREN_RE.search(str(cd.get("name_jp") or ""))
            if m_jp:
                raw_jp = m_jp.group(1).strip()
    if is_ja:
        if raw_jp and not _HANGUL_CHAR_RE.search(raw_jp):
            return raw_jp
        if raw_kr:
            mapped = _COSTUME_KR_TO_JP.get(raw_kr)
            if mapped:
                return mapped
            for k, v in _COSTUME_KR_TO_JP.items():
                if k in raw_kr:
                    return v
            return "" if _HANGUL_CHAR_RE.search(raw_kr) else raw_kr
        return ""
    return raw_kr


def _ja_register_labels(traits: dict[str, Any], pol_jp: str) -> tuple[str, str]:
    """Return `(anchor_hint, refresh_label)` for JA — archaic monarchs ALWAYS retain explicit JP polarity."""
    if traits["is_staccato_extreme"]:
        lbl = "2〜12文字単語ぶつ切り・" + ("丁寧語" if pol_jp == "keigo" else "タメ口")
        return lbl, lbl
    if traits["is_archaic_monarch"]:
        if pol_jp == "keigo":
            return "古風・威厳敬語維持", "古風・威厳敬語"
        if pol_jp == "tameguchi":
            return "古風・威厳タメ口維持", "古風・威厳タメ口"
        return "古風・威厳口調維持", "古風・威厳口調"
    if pol_jp == "tameguchi":
        return "タメ口・固有語尾維持", "タメ口"
    if pol_jp == "keigo":
        return "丁寧語・固有語尾維持", "丁寧語・敬語"
    return "固有口調維持", "固有口調"


def _ko_register_labels(traits: dict[str, Any], ko_pol: str) -> tuple[str, str]:
    if ko_pol in ("jondaetmal", "keigo"):
        if traits["is_staccato_extreme"]:
            return "2~12자 단어 단절체·존댓말", "2~12자 단어 단절체·존댓말"
        if traits["is_archaic_monarch"] or traits["is_ojou_noble"]:
            return "고풍·우아한 존댓말·고유어미 유지", "고풍·우아한 존댓말"
        return "존댓말·고유어미 유지", "존댓말"
    if ko_pol == "haoche":
        return "고풍 하오체·고유어미 유지", "고풍 하오체"
    if ko_pol == "banmal":
        if traits["is_staccato_extreme"]:
            return "2~12자 단어 단절체·반말", "2~12자 단어 단절체·반말"
        if traits["is_archaic_monarch"]:
            return "고풍·위엄 반말·고유어미 유지", "고풍·위엄 반말"
        return "반말·고유어미 유지", "반말"
    if traits["is_archaic_monarch"]:
        return "고풍·위엄 고유 말투 유지", "고풍·위엄 어조"
    return "고유 말투 유지", "고유 어조"


def build_per_turn_persona_anchor(
    char_data: dict[str, Any] | None,
    variant_code: str,
    *,
    reply_lang: str = "ja",
    use_custom: bool = False,
    use_custom_persona: bool | None = None,
    recent_spoken_lines: Sequence[str] | None = None,
    recent_turn_openers: Sequence[str] | None = None,
    bilingual_inline: bool = False,
    custom_prompt: str = "",
) -> str:
    """Build a compact (<= ~300 chars baseline), unmistakably character-specific 1-line per-turn
    reminder appended to every user turn.

    - `reply_lang == "ko"`: 100% Korean labels/instructions (zero JP script in body).
    - `reply_lang == "ja"`: 100% Japanese-native labels/instructions (zero Hangul) — the Korean
      subtitle chip (`|| 字幕=...`) is appended ONLY when `bilingual_inline=True`.
    """
    eff_custom = bool(use_custom if use_custom_persona is None else use_custom_persona)
    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    is_ja = rlang == "ja"

    openings = _extract_recent_openings(recent_spoken_lines, recent_turn_openers=recent_turn_openers)
    if is_ja and openings:
        openings = [o for o in openings if not _HANGUL_CHAR_RE.search(o)]
    elif (not is_ja) and openings:
        openings = [c for c in (_clean_ko_chip(o, 16) for o in openings) if c]
    recent_tics = _extract_recent_interjections(
        None if eff_custom else char_data,
        recent_spoken_lines,
        reply_lang=rlang,
    )
    anti_repeat_parts: list[str] = []
    if openings:
        joined_openers = "', '".join(openings)
        anti_repeat_parts.append(
            f"直前の第一声 '{joined_openers}' 繰り返し禁止" if is_ja else f"직전 첫마디 '{joined_openers}' 반복 금지"
        )
    if recent_tics:
        joined_tics = "', '".join(recent_tics)
        anti_repeat_parts.append(
            f"最近の感嘆詞・擬音 '{joined_tics}' 再使用禁止" if is_ja else f"최근 쓴 의성어·추임새 '{joined_tics}' 재사용 금지"
        )
    anti_repeat_suffix = (" · " + " · ".join(anti_repeat_parts)) if anti_repeat_parts else ""

    if eff_custom:
        cp_clean = _clean_full(custom_prompt)
        if not cp_clean:
            return ""
        cp_summary = _clean_clip(cp_clean, 120)
        if is_ja:
            bi_chip = " · || 韓国語字幕も同時出力" if bilingual_inline else ""
            return (
                f"[カスタムペルソナ維持: {cp_summary} · 100%自然な日本語セリフ · "
                f"短い1〜2文・キャラ崩壊/AI説明禁止{bi_chip}{anti_repeat_suffix}]"
            )
        return (
            f"[커스텀 페르소나 유지: {cp_summary} · 100% 자연스러운 한국어 구어체 유지 · "
            f"짧은 1~2문장·캐릭터 붕괴·AI 설명 금지{anti_repeat_suffix}]"
        )

    if not isinstance(char_data, dict) or not char_data:
        return ""
    vc = normalize_variant_code(variant_code)
    name_kr = str(char_data.get("name_kr") or char_data.get("id") or "캐릭터").strip()
    name_jp = str(char_data.get("name_jp") or name_kr).strip()
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    traits = _extract_speech_traits(char_data)

    ko_prof: dict[str, Any] | None = None
    is_banmal_ko = False
    if not is_ja:
        ko_prof = extract_ko_speech_profile(char_data)
        ko_pol = str(ko_prof.get("polarity") or "mixed")
        is_banmal_ko = ko_pol == "banmal"
        reg_hint, _ = _ko_register_labels(traits, ko_pol)
        fp_chip = _compact_chip(ko_prof.get("first_person_kr"), 15, rlang="ko", banmal=is_banmal_ko)
        sa_chip = _compact_chip(ko_prof.get("sensei_address_kr"), 16, rlang="ko", banmal=is_banmal_ko)
        ends_chips = [_clean_ko_chip(x, 10, banmal=is_banmal_ko) for x in _as_list(ko_prof.get("signature_endings_kr"))[:3]]
        interj_chips = [_clean_ko_chip(x, 10, banmal=is_banmal_ko) for x in _as_list(ko_prof.get("interjections_kr"))[:2]]
        forb_src = _as_list(ko_prof.get("forbidden_kr"))
    else:
        pol_jp = _classify_register_polarity(traits["speech_mode"], traits["base_register"])
        reg_hint, _ = _ja_register_labels(traits, pol_jp)
        fp_chip = _compact_chip(sm.get("first_person"), 18, rlang="ja")
        sa_chip = _compact_chip(sm.get("sensei_address"), 20, rlang="ja")
        ends_chips = [_clean_clip(x, 12) for x in _as_list(sm.get("signature_endings"))[:3] if _clean_full(x)]
        interj_chips = [_clean_clip(x, 12) for x in _as_list(sm.get("interjections_and_laughs"))[:2] if _clean_full(x)]
        forb_src = _as_list(sm.get("forbidden_expressions"))
    ends_chips = [x for x in ends_chips if x]
    interj_chips = [x for x in interj_chips if x]
    forb_chips = _pick_anchor_forbidden(forb_src, rlang=rlang, banmal=is_banmal_ko)

    vibe_cue = _extract_vibe_cue(char_data, traits, rlang=rlang, ko_prof=ko_prof, max_len=22)
    alt_keys = _extract_alt_voice_keys(char_data)

    if is_ja:
        lbl_fp, lbl_sa, lbl_end, lbl_int, lbl_vibe, lbl_forb, lbl_voice = (
            "一人称", "呼称", "語尾", "口癖", "雰囲気", "禁止", "音声タグ",
        )
        occasional, skip_tic = "(時々)", "今回は省略"
    else:
        lbl_fp, lbl_sa, lbl_end, lbl_int, lbl_vibe, lbl_forb, lbl_voice = (
            "1인칭", "호칭", "어미", "추임새", "결", "금지", "음성태그",
        )
        occasional, skip_tic = "(가끔만)", "이번 턴 생략"

    dna_bits: list[str] = [reg_hint]
    if fp_chip:
        dna_bits.append(f"{lbl_fp}={fp_chip}")
    if sa_chip:
        dna_bits.append(f"{lbl_sa}={sa_chip}")
    if ends_chips:
        dna_bits.append(f"{lbl_end}=" + "/".join(ends_chips))
    if interj_chips:
        # When ANY recent tic is on cooldown, skip interjections cleanly (zero contradiction)
        if recent_tics:
            dna_bits.append(f"{lbl_int}={skip_tic}")
        else:
            dna_bits.append(f"{lbl_int}=" + "/".join(interj_chips) + occasional)
    if vibe_cue:
        dna_bits.append(f"{lbl_vibe}={vibe_cue}")
    if forb_chips:
        dna_bits.append(f"{lbl_forb}=" + "; ".join(forb_chips))
    if alt_keys:
        tags = "/".join(f"[VOICE:{k}]" for k in alt_keys[:2])
        dna_bits.append(f"{lbl_voice}={tags}")
    if bilingual_inline and is_ja:
        dna_bits.append(_build_ko_bilingual_subtitle_chip(char_data))
    dna_summary = " · ".join(dna_bits)

    if traits["is_staccato_extreme"]:
        cadence_cue = "2〜12文字単語ぶつ切り" if is_ja else "2~12자 단어 단절체"
    else:
        cadence_cue = "1〜2文掛け合い(独白禁止)" if is_ja else "1~2문장 티키타카(독백 금지)"

    def _finalize_anchor(text: str) -> str:
        return _sanitize_for_banmal(text) if (not is_ja and is_banmal_ko) else text

    if is_ja:
        header_name = name_jp or name_kr
        prefix_official, prefix_fanon = "キャラ維持", "ペルソナ維持"
    else:
        header_name = _clean_ko_chip(name_kr, 32, banmal=is_banmal_ko) or name_kr
        prefix_official, prefix_fanon = "캐릭터 유지", "페르소나 유지"

    # Official mode: strictly ZERO access to fanon_dc_ba_gallery!
    if vc == "official":
        tail = (
            f"📘1 公式100% · {cadence_cue} · AI説明禁止"
            if is_ja
            else f"📘1 공식 100% · {cadence_cue} · AI 설명 금지"
        )
        return _finalize_anchor(f"[{prefix_official}: {header_name} · {dna_summary} · {tail}{anti_repeat_suffix}]")

    fanon = _as_dict(persona.get("fanon_dc_ba_gallery"))
    lv1, lv2, lv3 = _collect_tier_entries(fanon)

    def _ko_cue(x: Any, n: int) -> str:
        return _clean_ko_chip(x, n, banmal=is_banmal_ko)

    def _cue_suffix(label: str, cues: list[str]) -> str:
        if is_ja or not cues:
            return ""
        return f" ({label}: {cues[0]})"

    memes = [_ko_cue(m, 14) for m in _as_list(fanon.get("representative_memes_kr"))[:1] if str(m).strip()]
    memes = [x for x in memes if x]

    if vc == "fanon_mainstream":
        cues = [_ko_cue(e.get("title_kr"), 14) for e in lv2[:1] if str(e.get("title_kr") or "").strip()]
        cues = [x for x in cues if x] or memes
        body = (
            f"🎭2-A 主流 · {cadence_cue}、親しい掛け合い↔純愛ドリフト"
            if is_ja
            else f"🎭2-A 주류 · {cadence_cue}, 티키타카↔순애 드리프트"
        )
        return _finalize_anchor(
            f"[{prefix_fanon}: {header_name} · {dna_summary} · {body}{_cue_suffix('소재', cues)}{anti_repeat_suffix}]"
        )

    if vc == "fanon_pure_love":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "pure_love"), reverse=True)
        cues = [_ko_cue(e.get("label_kr") or e.get("title_kr"), 14) for e in ranked[:1] if (e.get("label_kr") or e.get("title_kr"))]
        cues = [x for x in cues if x]
        if traits["is_staccato_extreme"]:
            love_style = "単語ぶつ切りのまま愛情・近い距離感" if is_ja else "단어 단절체 그대로 애정·가까운 거리감"
        elif traits["is_energetic_expressive"]:
            love_style = "無理な囁きなしで本来の元気・熱量のまま愛情" if is_ja else "억지 속삭임 없이 본래 활기 그대로 애정"
        elif traits["is_archaic"]:
            love_style = "古風・気品口調のまま近い距離感・独占" if is_ja else "고풍·품격 그대로 가까운 거리감·독점"
        else:
            love_style = "固有口調のまま愛情・近い距離感" if is_ja else "고유 말투 그대로 애정·가까운 거리감"
        body = (
            f"💖2-B 純愛 · {cadence_cue}、{love_style}、ギャグ逃げ禁止"
            if is_ja
            else f"💖2-B 순애 · {cadence_cue}, {love_style}, 개그 회피 금지"
        )
        return _finalize_anchor(
            f"[{prefix_fanon}: {header_name} · {dna_summary} · {body}{_cue_suffix('테마', cues)}{anti_repeat_suffix}]"
        )

    if vc == "fanon_spicy_meme":
        ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "spicy_meme"), reverse=True)
        cues = [_ko_cue(e.get("label_kr") or e.get("title_kr"), 14) for e in ranked[:1] if (e.get("label_kr") or e.get("title_kr"))]
        cues = [x for x in cues if x] or memes
        if traits["is_staccato_extreme"]:
            meme_style = "単語ぶつ切りのままシュールな断言ギャグ" if is_ja else "단어 단절체 그대로 초현실 개그"
        elif traits["is_quiet_deadpan"]:
            meme_style = "冷静な口調のまま真顔の勘違い・静かな圧" if is_ja else "차분한 말투 그대로 진지한 착각·조용한 압박"
        elif traits["is_archaic"]:
            meme_style = "古風・気品口調のまま上品な自爆・ツッコミ" if is_ja else "고풍·품격 그대로 품위 있는 자폭·태클"
        else:
            meme_style = "代表ネタ・自爆/ツッコミの掛け合い" if is_ja else "대표 밈·자폭/태클 티키타카"
        body = (
            f"🔥2-C ギャグ · {cadence_cue}、{meme_style}"
            if is_ja
            else f"🔥2-C 개그 · {cadence_cue}, {meme_style}"
        )
        return _finalize_anchor(
            f"[{prefix_fanon}: {header_name} · {dna_summary} · {body}{_cue_suffix('밈', cues)}{anti_repeat_suffix}]"
        )

    # fanon_optimal_blend (2-D)
    body = (
        f"🌟2-D 最適 · {cadence_cue}、日常・ネタ・純愛を文脈で切替"
        if is_ja
        else f"🌟2-D 최적 · {cadence_cue}, 일상·밈·순애 탄력 전환"
    )
    return _finalize_anchor(f"[{prefix_fanon}: {header_name} · {dna_summary} · {body}{anti_repeat_suffix}]")


def build_long_turn_persona_refresh_block(
    char_data: dict[str, Any] | None,
    mode_code: str = "1",
    reply_lang: str = "ja",
    *,
    bilingual_inline: bool = False,
    use_custom_persona: bool = False,
    custom_prompt: str = "",
    costume_label_kr: str = "",
) -> str:
    """Build a compact (<= ~900 char) periodic deep-persona re-anchor block for long
    20/50/100+ turn conversations (API & Web browser modes; live request only, never in history).

    Includes: core psychology 1-liner, explicit polarity + speech DNA, ALL forbidden rules
    (compacted without mid-rule cuts), 2 verbatim official sample lines, mode cue (strictly
    zero fanon leakage in official), costume cue (e.g. `Seia__10123`), `[VOICE:<key>]` cue,
    and `|| 字幕=` KO subtitle chip ONLY when `bilingual_inline=True` in JA mode.
    """
    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    is_ja = rlang == "ja"
    costume_clean = _resolve_costume_label(char_data, costume_label_kr, is_ja=is_ja)
    bullet = "・" if is_ja else "- "

    if use_custom_persona:
        cp_clean = _clean_full(custom_prompt)
        if not cp_clean:
            return ""
        if is_ja:
            lines_c: list[str] = [
                "[長期会話ペルソナ再固定: カスタム]",
                f"{bullet}核心設定: {_clean_clip(cp_clean, 240)}",
                f"{bullet}出力ルール: 100%自然な日本語セリフのみ、電話のような短い1〜2文・AIメタ説明/括弧ト書き禁止",
            ]
            if costume_clean:
                lines_c.append(f"{bullet}現在の衣装/バージョン: {costume_clean}")
            if bilingual_inline:
                lines_c.append(f"{bullet}字幕形式: 必ず `日本語セリフ || 自然な韓国語字幕` の形式を維持")
            return "\n".join(lines_c).strip()
        lines_k: list[str] = [
            "[장기 대화 페르소나 재고정: 커스텀]",
            f"{bullet}핵심 설정: {_clean_clip(cp_clean, 240)}",
            f"{bullet}출력 규칙: 100% 자연스러운 한국어 구어체 대사만 출력, 실제 전화처럼 짧은 1~2문장·AI 메타 설명/괄호 지문 금지",
        ]
        if costume_clean:
            lines_k.append(f"{bullet}현재 의상/버전: {costume_clean}")
        return "\n".join(lines_k).strip()

    if not isinstance(char_data, dict) or not char_data:
        return ""

    vc = normalize_variant_code(mode_code)
    name_kr = str(char_data.get("name_kr") or char_data.get("id") or "캐릭터").strip()
    name_jp = str(char_data.get("name_jp") or name_kr).strip()
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    traits = _extract_speech_traits(char_data)
    alt_keys = _extract_alt_voice_keys(char_data)

    is_banmal_ko = False
    if not is_ja:
        ko_prof = extract_ko_speech_profile(char_data)
        ko_pol = str(ko_prof.get("polarity") or "mixed")
        is_banmal_ko = ko_pol == "banmal"
        _, pol_lbl = _ko_register_labels(traits, ko_pol)
        canon_psych = _extract_canon_psychology(persona.get("personality_analysis_kr")) or _extract_canon_psychology(
            persona.get("summary")
        )
        psych_line = _clean_ko_chip(
            _strip_conflicting_ko_register_tags(_clean_clip(canon_psych, 115), ko_pol), 115, banmal=is_banmal_ko
        )
        fp = _compact_chip(ko_prof.get("first_person_kr"), 26, rlang="ko", banmal=is_banmal_ko)
        sa = _compact_chip(ko_prof.get("sensei_address_kr"), 26, rlang="ko", banmal=is_banmal_ko)
        ends = [_clean_ko_chip(x, 16, banmal=is_banmal_ko) for x in _as_list(ko_prof.get("signature_endings_kr"))[:3]]
        interjs = [_clean_ko_chip(x, 16, banmal=is_banmal_ko) for x in _as_list(ko_prof.get("interjections_kr"))[:3]]
        forb_src = _as_list(ko_prof.get("forbidden_kr"))
        quotes = _pick_verbatim_quotes(_as_list(ko_prof.get("sample_lines_kr")), rlang="ko", banmal=is_banmal_ko)
        lang_lock = "100% 자연스러운 한국어 구어체만 발화"
        header = f"[장기 대화 페르소나 재고정: {_clean_ko_chip(name_kr, 48, banmal=is_banmal_ko) or name_kr}]"
        lbl = {
            "psych": "핵심 성격", "dna": "화법 DNA", "forb": "절대 금지(OOC)", "quote": "어조 표본(복사 금지)",
            "mode": "모드 고정", "extra": "부가 규칙", "fp": "1인칭", "sa": "호칭", "end": "어미", "int": "추임새",
            "occ": "(가끔만)", "costume": "의상", "voice": "음성전환",
        }
    else:
        pol_jp = _classify_register_polarity(traits["speech_mode"], traits["base_register"])
        _, pol_lbl = _ja_register_labels(traits, pol_jp)
        psych_src = _clean_full(sm.get("emotional_and_gap_shifts"))
        if vc == "official" and psych_src:
            psych_src = _strip_fanon_meta_sentences(psych_src)
        if _HANGUL_CHAR_RE.search(psych_src):
            psych_src = ""
        psych_line = _first_sentences(psych_src, 105)
        if not psych_line:
            psych_line = _extract_vibe_cue(char_data, traits, rlang="ja", max_len=105)
        fp = _compact_chip(sm.get("first_person"), 26, rlang="ja")
        sa = _compact_chip(sm.get("sensei_address"), 28, rlang="ja")
        ends = [_clean_clip(x, 16) for x in _as_list(sm.get("signature_endings"))[:3] if _clean_full(x)]
        interjs = [_clean_clip(x, 16) for x in _as_list(sm.get("interjections_and_laughs"))[:3] if _clean_full(x)]
        forb_src = _as_list(sm.get("forbidden_expressions"))
        quotes = _pick_verbatim_quotes(_as_list(persona.get("verbatim_reference_quotes_jp")), rlang="ja")
        lang_lock = "`日本語セリフ || 韓国語字幕` 形式厳守" if bilingual_inline else "100%自然な日本語セリフのみ"
        header = f"[長期会話ペルソナ再固定: {name_jp or name_kr}]"
        lbl = {
            "psych": "核心性格", "dna": "話法DNA", "forb": "絶対禁止(OOC)", "quote": "口調見本(丸写し禁止)",
            "mode": "モード固定", "extra": "付加ルール", "fp": "一人称", "sa": "呼称", "end": "語尾", "int": "口癖",
            "occ": "(時々)", "costume": "衣装", "voice": "音声切替",
        }
    ends = [x for x in ends if x]
    interjs = [x for x in interjs if x]
    all_forb: list[str] = []
    for raw in forb_src:
        rule = _compact_rule(raw, _REFRESH_FORBIDDEN_MAX_CHARS, rlang=rlang, banmal=is_banmal_ko)
        if rule and rule not in all_forb:
            all_forb.append(rule)

    speech_parts: list[str] = [pol_lbl]
    if fp:
        speech_parts.append(f"{lbl['fp']}={fp}")
    if sa:
        speech_parts.append(f"{lbl['sa']}={sa}")
    if ends:
        speech_parts.append(f"{lbl['end']}=" + "/".join(ends))
    if interjs:
        speech_parts.append(f"{lbl['int']}=" + "/".join(interjs) + lbl["occ"])

    lines: list[str] = [header]
    if psych_line:
        lines.append(f"{bullet}{lbl['psych']}: {psych_line}")
    lines.append(f"{bullet}{lbl['dna']}: " + " · ".join(speech_parts))
    if all_forb:
        lines.append(f"{bullet}{lbl['forb']}: " + " / ".join(all_forb))
    if quotes:
        lines.append(f"{bullet}{lbl['quote']}: " + " / ".join(f'"{q}"' for q in quotes))

    # Official mode: strictly ZERO access to fanon_dc_ba_gallery!
    if vc == "official":
        mode_line = (
            f"📘1 公式原作解釈100%固定 · {lang_lock} · 原作の距離感厳守・AI説明禁止"
            if is_ja
            else f"📘1 공식 원작 해석 100% 고정 · {lang_lock} · 원작 거리감 엄수·AI 설명 금지"
        )
    elif is_ja:
        mode_line = {
            "fanon_mainstream": f"🎭2-A 主流総合 · 固有口調DNAのまま親しい掛け合い↔純愛ドリフト · {lang_lock}",
            "fanon_pure_love": f"💖2-B 高湿度純愛 · 固有口調DNA維持、近い距離感・一途な愛情 · {lang_lock}",
            "fanon_spicy_meme": f"🔥2-C 辛口ギャグ · 固有口調DNA維持、代表ネタ・自爆/ツッコミの掛け合い · {lang_lock}",
        }.get(vc, f"🌟2-D 最適ブレンド · 固有口調DNAの上で日常・ネタ・純愛を柔軟に切替 · {lang_lock}")
    else:
        fanon = _as_dict(persona.get("fanon_dc_ba_gallery"))
        _, lv2, lv3 = _collect_tier_entries(fanon)

        def clean_fn(x: Any, n: int) -> str:
            return _clean_ko_chip(x, n, banmal=is_banmal_ko)

        if vc == "fanon_mainstream":
            cues = [clean_fn(e.get("title_kr"), 26) for e in lv2[:2] if str(e.get("title_kr") or "").strip()]
            cues = [x for x in cues if x] or [clean_fn(m, 26) for m in _as_list(fanon.get("representative_memes_kr"))[:2] if str(m).strip()]
            cue_s = f" ({', '.join(c for c in cues if c)})" if any(cues) else ""
            mode_line = f"🎭2-A 주류 종합 · 고유 말투 DNA 위 친근한 티키타카↔순애 드리프트{cue_s} · {lang_lock}"
        elif vc == "fanon_pure_love":
            ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "pure_love"), reverse=True)
            cues = [clean_fn(e.get("label_kr") or e.get("title_kr"), 26) for e in ranked[:2] if (e.get("label_kr") or e.get("title_kr"))]
            cues = [x for x in cues if x]
            cue_s = f" ({', '.join(cues)})" if cues else ""
            mode_line = f"💖2-B 고습도 순애 · 고유 말투 DNA 유지, 가까운 거리감·일편단심 애정{cue_s} · {lang_lock}"
        elif vc == "fanon_spicy_meme":
            ranked = sorted(lv3 + lv2, key=lambda e: _score_entry_theme(e, "spicy_meme"), reverse=True)
            cues = [clean_fn(e.get("label_kr") or e.get("title_kr"), 26) for e in ranked[:2] if (e.get("label_kr") or e.get("title_kr"))]
            cues = [x for x in cues if x] or [clean_fn(m, 26) for m in _as_list(fanon.get("representative_memes_kr"))[:2] if str(m).strip()]
            cue_s = f" ({', '.join(c for c in cues if c)})" if any(cues) else ""
            mode_line = f"🔥2-C 매운맛 개그 · 고유 말투 DNA 유지, 대표 밈·자폭/태클 티키타카{cue_s} · {lang_lock}"
        else:
            ratio = clean_fn(fanon.get("optimal_blend_ratio_kr"), 56)
            ratio_s = f" ({ratio})" if ratio else ""
            mode_line = f"🌟2-D 최적 배합 · 고유 말투 DNA 위 일상·밈·순애 탄력 전환{ratio_s} · {lang_lock}"

    lines.append(f"{bullet}{lbl['mode']}: {mode_line}")

    extras: list[str] = []
    if costume_clean:
        extras.append(f"{lbl['costume']}={costume_clean}")
    if alt_keys:
        extras.append(f"{lbl['voice']}=" + "/".join(f"[VOICE:{k}]" for k in alt_keys[:2]))
    if bilingual_inline and is_ja:
        extras.append(_build_ko_bilingual_subtitle_chip(char_data))
    if extras:
        lines.append(f"{bullet}{lbl['extra']}: " + " · ".join(extras))

    out = "\n".join(lines).strip()
    return _sanitize_for_banmal(out) if (not is_ja and is_banmal_ko) else out


def build_variant_opening_instruction(
    variant_code: str,
    *,
    reunion_hint: str = "",
    lang_hint: str = "",
    jp_coach: bool = False,
) -> str:
    """Return a variant-aware Turn-1 greeting instruction (keeps Official 1 clean)."""
    vc = normalize_variant_code(variant_code)
    if jp_coach:
        mode_flavor = {
            "fanon_mainstream": " 2-A(주류 티키타카·친근한 갭) 매력이 은은히 느껴지게",
            "fanon_pure_love": " 2-B(고습도 순애·다정하고 가까운 거리감) 온도가 첫마디부터 느껴지게",
            "fanon_spicy_meme": " 2-C(매운맛 개그·캐릭터 특유의 유쾌한 밈 감각)가 첫마디부터 살아나게",
            "fanon_optimal_blend": " 2-D(캐릭터별 최적 배합·자연스러움 속 은근한 개성 떡밥)가 살아나게",
        }.get(vc, "")
        return (
            "(대화가 막 시작되었습니다. 위 캐릭터 페르소나를 100% 유지하면서, 일본어가 아직 조금 서툰 상대도 편하게 알아들을 수 있는 "
            f"쉽고 자연스러운 일상 일본어로{mode_flavor} 실제 전화를 막 받았을 때처럼 짧은 1~2문장으로 첫인사를 건네세요. 선생님처럼 가르치려 들지 말고 평소 대화처럼 시작하세요."
            f"{reunion_hint}{lang_hint})"
        )

    if vc == "fanon_mainstream":
        return (
            "(대화가 막 시작되었습니다. 위 설정과 2-A 주류 종합 모드를 숙지하고, 예시 문장을 그대로 베끼지 말고 "
            "실제 전화를 막 받았을 때처럼 짧은 1~2문장(20~55자 내외, 혼자 길게 설명 금지)으로 공식 말투 뼈대 위에 친근한 티키타카 감각이 살아나게 첫인사를 건네세요."
            f"{reunion_hint}{lang_hint})"
        )
    if vc == "fanon_pure_love":
        return (
            "(대화가 막 시작되었습니다. 위 설정과 2-B 고습도 순애 모드를 숙지하고, 예시 문장을 그대로 베끼지 말고 "
            "실제 전화를 막 받았을 때처럼 짧은 1~2문장(20~55자 내외, 긴 독백 금지)으로 이 캐릭터 고유 말투 그대로 선생님을 기다려온 가까운 거리감이 묻어나게 첫인사를 건네세요."
            f"{reunion_hint}{lang_hint})"
        )
    if vc == "fanon_spicy_meme":
        return (
            "(대화가 막 시작되었습니다. 위 설정과 2-C 매운맛 개그·밈 모드를 숙지하고, 예시 문장을 그대로 베끼지 말고 "
            "실제 전화를 막 받았을 때처럼 짧은 1~2문장(20~55자 내외, 한 번에 다 말하지 말고 상대 반응 기다리기)으로 이 캐릭터 고유 말투 그대로 유쾌한 밈 감각이 살아나게 첫인사를 건네세요."
            f"{reunion_hint}{lang_hint})"
        )
    if vc == "fanon_optimal_blend":
        return (
            "(대화가 막 시작되었습니다. 위 설정과 2-D 최적 배합 모드를 숙지하고, 예시 문장을 그대로 베끼지 말고 "
            "실제 전화를 막 받았을 때처럼 짧은 1~2문장(20~55자 내외, 혼자 길게 읊기 금지)으로 공식 말투의 자연스러움 속에 이 캐릭터만의 개성이 툭 묻어나게 첫인사를 건네세요."
            f"{reunion_hint}{lang_hint})"
        )

    # Default / Official Persona 1
    return (
        "(대화가 막 시작되었습니다. 위 설정을 숙지하고, 프롬프트의 예시 문장을 그대로 베끼지 말고 "
        f"실제 전화를 막 받았을 때처럼 짧고 자연스러운 1~2문장(20~55자 내외)으로 캐릭터다운 새로운 첫 인사를 건네세요.{reunion_hint}{lang_hint})"
    )


def compute_variant_tts_prosody(
    variant_code: str,
    *,
    cue: str,
    archetype: str,
    base_temp: float,
    spike_temp: float,
    current_temp: float,
    current_tag: str,
    whisper_tag: str,
    spike_tag: str,
    default_tag: str,
    pick_tag_fn: Any,
    text_out: str,
) -> tuple[float, float, str, str, float]:
    """Apply Persona 2-A ~ 2-D voice delivery differentiation (speed, temp_delta, S2 tag nuance,
    and cool_downer spike headroom). Returns `(speed, target_temp, chosen_tag, cue, cool_clamp_headroom)`.
    Persona 1 ('official') returns completely untouched baseline values.
    """
    vc = normalize_variant_code(variant_code)
    if vc == "official":
        return 1.00, current_temp, current_tag, cue, 0.0

    speed = 1.00
    target_temp = current_temp
    chosen_tag = current_tag
    out_cue = cue
    cool_headroom = 0.0
    txt_out = str(text_out or "")
    has_picker = callable(pick_tag_fn)

    is_soft_cue = cue in ("humid_pure_love", "humid_soft_baseline", "shy_soft", "lover_coach_warm", "ko_shy_soft", "char_lv3_whisper")
    is_energetic_cue = cue in (
        "fluster_panic",
        "laugh_tease",
        "warm_happy",
        "scold_angry",
        "character_spike",
        "excited_passion",
        "fanfare_spike",
        "serious_spike",
        "meme_spicy_spike",
        "char_lv3_spike",
        "ko_fluster",
        "ko_laugh",
        "ko_warm_happy",
        "ko_scold",
        "ko_excited",
    )

    if vc == "fanon_mainstream":
        speed = 0.98 if is_soft_cue else (1.02 if is_energetic_cue else 1.00)
        target_temp += 0.02
        cool_headroom = 0.02

    elif vc == "fanon_pure_love":
        speed = 0.96 if is_soft_cue else 0.97
        target_temp += 0.01
        cool_headroom = 0.02
        if cue in ("baseline", "ko_baseline") and has_picker:
            soft_tag = pick_tag_fn(
                [
                    whisper_tag,
                    "[少し照れながら静かに]",
                    "[甘く余裕のある声で]",
                    "[ほっとして嬉しそうに]",
                    "[優しく微笑みながら]",
                    "[whisper]",
                    default_tag,
                ]
            )
            if soft_tag and soft_tag != default_tag and (
                "……" in txt_out or "先生" in txt_out or "선생님" in txt_out or len(txt_out) >= 14
            ):
                chosen_tag = soft_tag
                out_cue = "pure_love_warm_baseline"
                target_temp = max(target_temp, 0.65 * base_temp + 0.35 * spike_temp)

    elif vc == "fanon_spicy_meme":
        speed = 1.07 if is_energetic_cue else 1.04
        target_temp += 0.06
        cool_headroom = 0.06
        if cue in ("baseline", "ko_baseline") and has_picker and ("！" in txt_out or "!" in txt_out or "？" in txt_out or "?" in txt_out):
            spicy_tag = pick_tag_fn(
                [
                    spike_tag,
                    "[悪戯っぽく笑って]",
                    "[呆れたため息まじりに]",
                    "[少し厳しくハキハキと]",
                    "[自信満々に得意げな声で]",
                    default_tag,
                ]
            )
            if spicy_tag and spicy_tag != default_tag:
                chosen_tag = spicy_tag
                out_cue = "meme_spicy_baseline"
                target_temp = max(target_temp, 0.45 * base_temp + 0.55 * spike_temp)

    elif vc == "fanon_optimal_blend":
        speed = 0.96 if is_soft_cue else (1.04 if is_energetic_cue else 1.00)
        target_temp += 0.03
        cool_headroom = 0.04

    speed = round(max(0.85, min(1.18, speed)), 2)
    return speed, target_temp, chosen_tag, out_cue, cool_headroom
