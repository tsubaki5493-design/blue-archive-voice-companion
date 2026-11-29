"""
Deterministic, Conservative Speech-Register Drift Guard (KO & JP & Bilingual JA||KO)
------------------------------------------------------------------------------------
Detects strong speech-polarity or forbidden pronoun/address drift in LLM replies and
stored memory lines with zero external dependencies and microsecond-level runtime cost.

Exports:
  - `detect_register_drift(text, char_data, reply_lang, *, bilingual=False) -> dict`
  - `is_line_register_consistent(text, char_data, lang) -> bool`
  - `get_expected_polarities(char_data) -> tuple[str, str]`
  - `build_register_repair_cues(char_data, reply_lang, *, bilingual=False) -> dict`
"""

from __future__ import annotations

import re
from typing import Any

from src.controller.ko_speech_profiles import extract_ko_speech_profile

_RE_STUDY_VISUAL = re.compile(r"\[STUDY_VISUAL\][\s\S]*?(?:\[/STUDY_VISUAL\]|$)", re.IGNORECASE)
_RE_VOICE_TAG = re.compile(r"\[\s*VOICE\s*:\s*([A-Za-z0-9_-]+)\s*\]", re.IGNORECASE)
_RE_BILINGUAL_SEP = re.compile(r"\|\||｜｜")
_RE_STAGE_PARENS = re.compile(r"(?:\*[^*\n]{1,40}\*|（[^）]{1,36}）|\([^)]{1,36}\))")
_RE_SENTENCE_SPLIT = re.compile(r"(?:[。！？!?\n]+|(?<![0-9.])\.(?![0-9.]))+")
_RE_TRAILING_DECOR = re.compile(r"[\s\"'「」『』“”‘’()（）\[\].,!?。、！？…・~〜ー♪♡♥☆★]+$")
_RE_LEADING_DECOR = re.compile(r"^[\s\"'「」『』“”‘’()（）\[\].,!?。、！？…・~〜ー♪♡♥☆★]+")

_RE_KO_CHAR = re.compile(r"[\uac00-\ud7a3]")
_RE_JP_CHAR = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff々〆ヵヶ]")

# Trailing vocative strippers (handles "고마워, 선생님." / "大丈夫だよ、先生！")
_RE_KO_TRAILING_VOC = re.compile(
    r"(?:[,،·\s]+(?:선생님께서|선생님은|선생님이|선생님을|선생님|선생|센세|당신님|당신|주인님|주군|콤라드|어르신|교관님|지휘관님|그대|자네|오빠|형|누나|언니))+$"
)
_RE_JP_TRAILING_VOC = re.compile(
    r"(?:[、,\s]+(?:シャーレの先生|先生ったら|先生ってば|先生方|先生|せんせい|あなた様|あなた|ご主人様|マスター|カムラッド|君|其方|お前|あんた|お兄ちゃん|お姉ちゃん))+$"
)

# JP polarity classification helpers (mirrors persona_enhancer._classify_register_polarity)
_NEGATED_NOTE_RE = re.compile(r"[（(][^）)]*(?:禁止|厳禁|なし|しない|使わない)[^）)]*[）)]")
_NEGATED_REGISTER_CLAUSE_RE = re.compile(
    r"[^。、，,\n]*(?:敬語|丁寧語|です|ます|タメ口)[^。、，,\n]*(?:禁止|厳禁|使わない|用いない|ほとんど使わない|ほぼ使わない|NG)"
)
_SECONDARY_REGISTER_CLAUSE_RE = re.compile(
    r"[^。、，,\n]*(?:稀に|まれに|ごく稀に|時折|時々|たまに|崩れる|戻る|混じる|覗く)[^。、，,\n]*"
)

# ---------------------------------------------------------------------------
# Korean sentence-final polarity matchers (checked polite FIRST, then banmal)
# ---------------------------------------------------------------------------
_RE_KO_POLITE_END = re.compile(
    r"(?:"
    # 하십시오체 / 합쇼체 / 아가씨·고풍·체육계 존댓말
    r"습니다|읍니다|입니다|랍니다|답니다|옵니다|이옵니다|나이다|사옵니다|십니다|"
    r"겠습니다|였습니다|었습니다|았습니다|했습니다|됐습니다|봤습니다|왔습니다|갔습니다|"
    r"습니까|읍니까|입니까|옵니까|십니까|겠습니까|십시다|십시오|으십시오|주십시오|주시옵소서|하옵소서|"
    r"슴다|임다|슴까|임까|올시다|하옵니다|"
    r"감사합니다|고맙습니다|죄송합니다|미안합니다|실례합니다|부탁드립니다|부탁합니다|"
    r"안녕하세요|안녕하십니까|반갑습니다|괜찮습니다|알겠습니다|다행입니다|물론입니다|그렇습니다|맞습니다|"
    # 해요체 / 아가씨 해요체 / 부드러운 존댓말
    r"어요|아요|해요|예요|이에요|네요|죠|지요|까요|을까요|ㄹ까요|나요|군요|"
    r"거든요|잖아요|데요|는데요|던데요|세요|으세요|셔요|시어요|사와요|시와요|이어요|"
    r"래요|대요|재요|게요|을게요|ㄹ게요|올게요|볼게요|줄게요|드릴게요|할게요|될게요|먹을게요|있을게요|"
    r"걸요|인걸요|는걸요|은걸요|던걸요|다고요|라고요|냐고요|자고요|다구요|라구요|려구요|려고요|"
    r"마세요|주세요|드려요|할래요|갈래요|볼래요|올래요|인가요|은가요|는가요|던가요|"
    r"워요|여요|돼요|봐요|와요|가요|줘요|져요|쳐요|켜요|펴요|쏴요|놔요|"
    r"어용|아용|해용|예용|네용|세용|구용|잖아용|거든용|겠어요|겠네요|겠군요|겠어요|"
    r"여요|셔요|시오|소서|ㅂ니다|ㅂ니까"
    r")$"
)

# Explicit high-precision Korean 반말 endings (checked ONLY when polite did NOT match)
_RE_KO_BANMAL_END = re.compile(
    r"(?:"
    # 해체 어미 (compound / unambiguous verbal endings)
    r"잖아|거든|다구|다고|라고|냐고|자고|"
    r"할래|갈래|볼래|올래|줄래|먹을래|있을래|마실래|쉴래|놀래|잘래|"
    r"할게|갈게|볼게|올게|줄게|될게|먹을게|있을게|해줄게|도와줄게|기다릴게|"
    r"할까|갈까|볼까|올까|줄까|될까|먹을까|마실까|쉴까|놀까|일까|을까|ㄹ까|"
    r"인걸|는걸|은걸|던걸|는데|은데|던데|"
    r"구나|는구나|로구나|이로구나|였구나|었구나|았구나|했구나|겠구나|"
    r"겠지|겠어|겠네|겠니|겠냐|겠군|겠잖아|"
    r"였어|었어|았어|했어|됐어|봤어|왔어|갔어|줬어|졌어|쳤어|렸어|녔어|겼어|꼈어|폈어|켰어|웠어|"
    r"였지|었지|았지|했지|됐지|봤지|왔지|갔지|줬지|졌지|쳤지|렸지|웠지|"
    r"였네|었네|았네|했네|됐네|봤네|왔네|갔네|줬네|졌네|쳤네|렸네|웠네|"
    r"였냐|었냐|았냐|했냐|됐냐|봤냐|왔냐|갔냐|줬냐|"
    r"였니|었니|았니|했니|됐니|봤니|왔니|갔니|줬니|"
    r"였나|었나|았나|했나|됐나|봤나|왔나|갔나|줬나|"
    r"해줘|도와줘|알려줘|보여줘|기다려줘|들어줘|안아줘|"
    r"이야|거야|뭐야|누구야|바보야|진짜야|말이야|뿐이야|때문이야|편이야|셈이야|법이야|최고야|아니야|거짓말이야|장난이야|비밀이야|다행이야|당연이야|"
    r"고마워|미안해|괜찮아|반가워|재밌어|힘들어|피곤해|졸려|배고파|심심해|무서워|부끄러워|귀여워|예뻐|멋져|대단해|사랑해|좋아해|싫어해|부탁해|축하해|응원해|걱정해|조심해|기대해|기억해|약속해|이해해|생각해|말해|어때|어떡해|뭐해|잘해|"
    r"당연하지|물론이지|알겠어|알았어|몰라|몰랐어|있어|없어|맞아|그래|그치|그렇지|좋아|싫어|잘자|잘가|"
    # 해라체 / 하게체 / 청유형 / 고풍 반말
    r"한다|된다|간다|온다|본다|준다|먹는다|있는다|없는다|있다|없다|좋다|싫다|맞다|크다|작다|많다|적다|같다|다르다|싶다|"
    r"겠다|였다|었다|았다|했다|됐다|봤다|왔다|갔다|줬다|졌다|쳤다|렸다|녔다|겼다|웠다|"
    r"이다|란다|단다|거라|어라|아라|해라|여라|더라|느냐|으냐|이냐|"
    r"하군|되군|이군|있군|없군|좋군|싫군|맞군|같군|싶군|보군|오군|가군|는군|은군|던군|로군|"
    r"일세|을세|ㄹ세|주게|하게|있게|보게|오게|가게|노라|도다|으리라|로다|"
    r"하자|가자|보자|먹자|쉬자|놀자|마시자|걷자|앉자|자자|읽자|쓰자|듣자|풀자|찾자|만나자|떠나자|시작하자|얘기하자|이야기하자|산책하자|"
    r"하니|되니|있니|없니|보니|오니|가니|먹니|좋니|괜찮니|싶니|같니|맞니|"
    r"하네|되네|있네|없네|좋네|싫네|맞네|같네|싶네|보네|오네|가네|주네|먹네|크네|작네|많네|적네|"
    r"하지|되지|이지|있지|없지|맞지|좋지|싫지|그렇지|알지|모르지|싶지|같지|"
    r"인가|은가|는가|던가|있나|없나|되나|가나|오나|보나|주나|싶나|같나|맞나"
    r")$"
)

# Standalone short banmal sentences (exact whole-sentence match after stripping vocative/punct)
_KO_BANMAL_EXACT: frozenset[str] = frozenset(
    {
        "안녕",
        "잘 자",
        "잘 가",
        "고마워",
        "미안",
        "미안해",
        "알았어",
        "알겠어",
        "괜찮아",
        "그래",
        "아니야",
        "당연하지",
        "물론이지",
        "좋아",
        "싫어",
        "어때",
        "뭐야",
        "누구야",
        "가자",
        "하자",
        "쉬자",
        "놀자",
        "먹자",
    }
)

# ---------------------------------------------------------------------------
# Japanese sentence-final polarity matchers (checked keigo FIRST, then tameguchi)
# ---------------------------------------------------------------------------
_RE_JP_KEIGO_END = re.compile(
    r"(?:"
    r"ございます|ございました|ございません|"
    r"です|ます|ません|でした|ました|ませんでした|でしょう|ましょう|"
    r"おります|いたします|致します|くださいます|下さいませ|くださいませ|くださいまし|ください|下さい|"
    r"申し上げます|存じます|参ります|頂きます|いただきます|いらっしゃいます|"
    r"お願いします|お願いいたします|ありがとうございます|ありがとうございました|"
    r"すみません|申し訳ありません|失礼いたします|失礼します|お疲れ様です|お疲れさまでした|"
    r"おはようございます|よろしくお願いします|よろしくお願いいたします|"
    r"っす|んす|っすか|んすか|ですわ|ますわ|ですの|ますの"
    r")(?:ね|よ|よね|か|かね|かな|わ|わよ|わね|の|のよ|のね|って|けど|けれど|から|もの|もん|っ|ー|〜)*$"
)

_RE_JP_TAMEGUCHI_END = re.compile(
    r"(?:"
    r"だよ|だね|だねえ|だねぇ|だわ|だわよ|だぞ|だぜ|だな|だなあ|だなぁ|だろ|だろう|だろうね|"
    r"じゃん|じゃーん|なの|なのよ|なのね|なのさ|なのさー|なんだ|なんだよ|なんだね|なんだから|なんだけど|なんじゃない|"
    r"じゃないか|じゃないの|じゃないよ|じゃないね|じゃない|でしょ|でしょー|"
    r"わよ|わね|かしら|かな|かなあ|かなー|かもね|かもよ|かもな|かい|だい|たまえ|給え|"
    r"のじゃ|じゃよ|じゃぞ|じゃろう|であろう|じゃな|じゃ|"
    r"のだ|のだよ|のだね|のさ|のよ|のね|んだ|んだよ|んだね|んだぞ|んだぜ|んだから|"
    r"てるよ|てるね|てるの|てるんだ|てるぜ|てるぞ|てる|でるよ|でるね|でるの|でるんだ|"
    r"てない|てないよ|てないね|てくれ|てちょうだい|てよ|てね|てな|てみるよ|てみるね|てみよう|"
    r"しよう|しようか|しようよ|しようね|行こう|行こうか|いくよ|いくぞ|くるよ|みるよ|"
    r"するよ|するね|するんだ|するぞ|するぜ|するな|しないよ|しないね|しないの|しないんだ|"
    r"できるよ|できるね|できないよ|できないね|わかるよ|わかるね|わかった|わかったよ|わかったね|分かった|分かったよ|分かったね|"
    r"いいよ|いいね|いいの|いいんだ|いいかな|いいじゃん|いいぞ|いいぜ|悪いね|悪いよ|"
    r"すごいね|すごいよ|楽しいね|楽しいよ|嬉しいね|嬉しいよ|大丈夫だよ|大丈夫だね|"
    r"ごめんね|ごめん|おはよう|バイバイ|またね|じゃあね|じゃね|なさい|なさいよ|なさいね|ってば|だもん|なんだもん|"
    r"(?:かった|った|いた|した|んだ|ない|たい)(?:よ|ね|な|の|わ|ぞ|ぜ|さ|もん|かな|かも|かい)?"
    r")(?:っ|ー|〜)*$"
)

# ---------------------------------------------------------------------------
# Forbidden pronoun / address extraction from character metadata
# ---------------------------------------------------------------------------
_RE_KO_FORB_QUOTED = re.compile(r"['\"‘’“”]([^'\"‘’“”]{1,18})['\"‘’“”]")
_RE_JP_FORB_QUOTED = re.compile(r"[「『'\"]([^」』'\"]{1,16})[」』'\"]")
_KO_PRONOUN_HINT_RE = re.compile(r"(?:1인칭|호칭|자칭|부르기|부름)")
_JP_PRONOUN_HINT_RE = re.compile(r"(?:一人称|呼称|二人称|自称)")

# Unambiguous Korean 1-char first-person inflections (avoids substring hits like "하나", "언제")
_KO_1CHAR_PRONOUN_RE: dict[str, re.Pattern[str]] = {
    "나": re.compile(r"(?<![가-힣])(?:나는|내가|나를|나도|나한테|내게|나의|나랑|나와|난)(?![가-힣])"),
    "내": re.compile(r"(?<![가-힣])(?:내가|내게|내\s+(?:말|생각|마음|쪽|옆|손|앞|뒤|기분|방|자리|일|얘기|이야기))(?![가-힣])"),
    "저": re.compile(r"(?<![가-힣])(?:저는|제가|저를|저도|저한테|제게|저의|저랑|저와|전)(?![가-힣])"),
    "제": re.compile(r"(?<![가-힣])(?:제가|제게|제\s+(?:말|생각|마음|쪽|옆|손|앞|뒤|기분|방|자리|일|얘기|이야기))(?![가-힣])"),
}

# Unambiguous multi-char Korean forbidden tokens (particle-checked so e.g. "그대로" != "그대")
_KO_PARTICLE_SUFFIX = r"(?:는|은|가|이|도|를|을|의|에게|께|께서|한테|야|여|랑|이랑|와|과|마저|조차|부터|까지)?(?![가-힣])"

# Common non-pronoun meta words that may appear in quotes inside forbidden_kr — never treat as pronoun tokens
_KO_FORB_SKIP_TOKENS: frozenset[str] = frozenset(
    {
        "반말",
        "존댓말",
        "높임말",
        "경어",
        "하오체",
        "합쇼체",
        "해요체",
        "해체",
        "해라체",
        "하게체",
        "공식",
        "한섭",
        "일본어",
        "한국어",
        "원작",
        "금지",
        "사용",
        "어미",
        "말투",
        "호칭",
        "1인칭",
        "선생님",
        "선생",
        "콤라드",
        "아리스",
        "소녀",
    }
)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, (list, tuple)) else []


def _classify_jp_polarity(char_data: dict[str, Any] | None) -> str:
    """Return `'tameguchi'`, `'keigo'`, or `'other'` for `char_data`."""
    if not isinstance(char_data, dict) or not char_data:
        return "other"
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    speech_mode = str(sm.get("speech_mode") or "").strip().lower()
    if "tameguchi" in speech_mode:
        return "tameguchi"
    if "keigo" in speech_mode:
        return "keigo"
    base_reg = str(sm.get("base_register") or "")
    cleaned = _NEGATED_NOTE_RE.sub("", base_reg)
    cleaned = _NEGATED_REGISTER_CLAUSE_RE.sub("", cleaned)
    cleaned = _SECONDARY_REGISTER_CLAUSE_RE.sub("", cleaned)
    if "タメ口" in cleaned:
        return "tameguchi"
    if any(k in cleaned for k in ("敬語", "丁寧", "です", "ます")):
        return "keigo"
    return "other"


def get_expected_polarities(char_data: dict[str, Any] | None) -> tuple[str, str]:
    """Return `(expected_ko_polarity, expected_jp_polarity)` for `char_data`."""
    if not isinstance(char_data, dict) or not char_data:
        return "", ""
    try:
        ko_prof = extract_ko_speech_profile(char_data)
        ko_pol = str(ko_prof.get("polarity") or "mixed").strip().lower()
    except Exception:
        ko_pol = "mixed"
    jp_pol = _classify_jp_polarity(char_data)
    return ko_pol, jp_pol


def _has_alt_voice_override(text: str, char_data: dict[str, Any] | None) -> bool:
    """Return True if `text` carries an explicit alt-voice tag declared on `char_data` (e.g. `[VOICE:kiki]`)."""
    if not text or not isinstance(char_data, dict):
        return False
    alts = char_data.get("alt_voice_personas")
    if not isinstance(alts, dict) or not alts:
        return False
    alt_keys_low = {str(k).strip().lower() for k in alts.keys() if str(k).strip()}
    for m in _RE_VOICE_TAG.finditer(text):
        vk = m.group(1).strip().lower()
        if vk in alt_keys_low:
            return True
    return False


def _clean_text_for_analysis(text: str) -> str:
    s = str(text or "")
    s = _RE_STUDY_VISUAL.sub("", s)
    s = _RE_VOICE_TAG.sub(" ", s)
    s = _RE_STAGE_PARENS.sub(" ", s)
    return s.strip()


def _split_sentences(text: str, *, lang: str) -> list[str]:
    cleaned = _clean_text_for_analysis(text)
    if not cleaned:
        return []
    char_re = _RE_KO_CHAR if lang == "ko" else _RE_JP_CHAR
    out: list[str] = []
    for raw_seg in _RE_SENTENCE_SPLIT.split(cleaned):
        seg = _RE_LEADING_DECOR.sub("", raw_seg)
        seg = _RE_TRAILING_DECOR.sub("", seg).strip()
        if not seg:
            continue
        if char_re.search(seg):
            out.append(seg)
    return out


_KO_SS_BANMAL_SUFFIXES: tuple[str, ...] = (
    "구나",
    "잖아",
    "거든",
    "는데",
    "던데",
    "어",
    "지",
    "네",
    "냐",
    "니",
    "나",
    "다",
)


def _ends_with_ss_batchim_banmal(s_core: str) -> bool:
    """Return True if `s_core` ends with a Hangul `ㅆ`-batchim past/future stem + banmal ending (e.g. 지냈어, 보냈지)."""
    for suf in _KO_SS_BANMAL_SUFFIXES:
        if len(s_core) > len(suf) and s_core.endswith(suf):
            prev_ch = s_core[-len(suf) - 1]
            code = ord(prev_ch)
            if 0xAC00 <= code <= 0xD7A3 and (code - 0xAC00) % 28 == 20:
                return True
    return False


def _classify_ko_sentence(sentence: str) -> str:
    """Return `'jondaetmal'`, `'banmal'`, or `'neutral'` for a single Korean sentence."""
    s = _RE_TRAILING_DECOR.sub("", sentence or "").strip()
    if not s:
        return "neutral"
    # Strip trailing vocative (e.g. "고마워, 선생님" -> "고마워")
    s_core = _RE_KO_TRAILING_VOC.sub("", s)
    s_core = _RE_TRAILING_DECOR.sub("", s_core).strip()
    if not s_core:
        return "neutral"
    if _RE_KO_POLITE_END.search(s_core):
        return "jondaetmal"
    if s_core in _KO_BANMAL_EXACT or _RE_KO_BANMAL_END.search(s_core) or _ends_with_ss_batchim_banmal(s_core):
        return "banmal"
    return "neutral"


def _classify_jp_sentence(sentence: str) -> str:
    """Return `'keigo'`, `'tameguchi'`, or `'neutral'` for a single Japanese sentence."""
    s = _RE_TRAILING_DECOR.sub("", sentence or "").strip()
    if not s:
        return "neutral"
    s_core = _RE_JP_TRAILING_VOC.sub("", s)
    s_core = _RE_TRAILING_DECOR.sub("", s_core).strip()
    if not s_core:
        return "neutral"
    if _RE_JP_KEIGO_END.search(s_core):
        return "keigo"
    if _RE_JP_TAMEGUCHI_END.search(s_core):
        return "tameguchi"
    return "neutral"


def _extract_ko_forbidden_tokens(char_data: dict[str, Any]) -> list[str]:
    """Extract unambiguous forbidden 1st-person / Sensei-address tokens from `forbidden_kr`."""
    try:
        ko_prof = extract_ko_speech_profile(char_data)
    except Exception:
        return []
    allowed_blob = f"{ko_prof.get('first_person_kr', '')} {ko_prof.get('sensei_address_kr', '')}"
    tokens: list[str] = []
    seen: set[str] = set()
    for raw_rule in _as_list(ko_prof.get("forbidden_kr")):
        rule = str(raw_rule or "").strip()
        if not rule or not _KO_PRONOUN_HINT_RE.search(rule):
            continue
        # Only take the portion BEFORE explanatory parentheticals like "(공식 한국어판은 '저/제'와 '선생님')"
        head_rule = re.split(r"[（(]", rule, maxsplit=1)[0]
        # Skip "X 대신 Y 금지" positive target clauses before "대신"
        if "대신" in head_rule:
            head_rule = head_rule.split("대신", 1)[1]
        for qm in _RE_KO_FORB_QUOTED.finditer(head_rule):
            for part in re.split(r"[/·,]", qm.group(1)):
                tok = part.strip()
                if not tok or tok.startswith("~") or tok.startswith("〜"):
                    continue
                if tok in _KO_FORB_SKIP_TOKENS:
                    continue
                if tok in allowed_blob and len(tok) >= 2:
                    continue
                if not _RE_KO_CHAR.search(tok):
                    continue
                if tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
    return tokens


def _find_ko_forbidden_hits(text: str, char_data: dict[str, Any]) -> list[str]:
    tokens = _extract_ko_forbidden_tokens(char_data)
    if not tokens:
        return []
    cleaned = _clean_text_for_analysis(text)
    hits: list[str] = []
    for tok in tokens:
        if tok in _KO_1CHAR_PRONOUN_RE:
            if _KO_1CHAR_PRONOUN_RE[tok].search(cleaned):
                hits.append(f"forbidden_token:{tok}")
        elif len(tok) >= 2:
            pat = re.compile(r"(?<![가-힣])" + re.escape(tok) + _KO_PARTICLE_SUFFIX)
            if pat.search(cleaned):
                hits.append(f"forbidden_token:{tok}")
    return hits


def _extract_jp_forbidden_tokens(char_data: dict[str, Any]) -> list[str]:
    """Extract unambiguous forbidden 1st-person / Sensei-address tokens from `forbidden_expressions`."""
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))
    allowed_blob = f"{sm.get('first_person', '')} {sm.get('sensei_address', '')}"
    tokens: list[str] = []
    seen: set[str] = set()
    for raw_rule in _as_list(sm.get("forbidden_expressions")):
        rule = str(raw_rule or "").strip()
        if not rule or not _JP_PRONOUN_HINT_RE.search(rule):
            continue
        head_rule = re.split(r"[（(]", rule, maxsplit=1)[0]
        raw_cands: list[str] = []
        for qm in _RE_JP_FORB_QUOTED.finditer(head_rule):
            raw_cands.append(qm.group(1))
        if not raw_cands and "/" in head_rule:
            raw_cands.extend(head_rule.split("/"))
        for cand in raw_cands:
            for part in re.split(r"[/・、,]", cand):
                tok = part.strip()
                if not tok or tok.startswith("〜") or tok.startswith("~") or len(tok) > 8:
                    continue
                if tok in ("一人称", "二人称", "呼称", "自称", "先生", "禁止", "敬語", "タメ口"):
                    continue
                if tok in allowed_blob:
                    continue
                if not _RE_JP_CHAR.search(tok):
                    continue
                if tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
    return tokens


def _find_jp_forbidden_hits(text: str, char_data: dict[str, Any]) -> list[str]:
    tokens = _extract_jp_forbidden_tokens(char_data)
    if not tokens:
        return []
    cleaned = _clean_text_for_analysis(text)
    hits: list[str] = []
    for tok in tokens:
        if tok == "私":
            pat = re.compile(r"(?<![一-龥ぁ-んァ-ヶ])私(?=[はがもをのにてでへ、。！？!?\s]|たち|って)")
        elif tok in ("僕", "俺", "君"):
            pat = re.compile(r"(?<![一-龥ぁ-んァ-ヶ])" + re.escape(tok) + r"(?=[はがもをのにてでへ、。！？!?\s]|たち|って|ら)")
        else:
            pat = re.compile(r"(?<![一-龥ぁ-んァ-ヶ])" + re.escape(tok) + r"(?=[はがもをのにてでへ、。！？!?\s]|たち|って|ら|$)")
        if pat.search(cleaned):
            hits.append(f"forbidden_token:{tok}")
    return hits


def _evaluate_single_side(
    text: str,
    char_data: dict[str, Any],
    lang: str,
    *,
    min_sentences: int = 2,
    min_wrong_endings: int = 2,
) -> dict[str, Any]:
    """Evaluate one language side (`'ko'` or `'ja'`) conservatively."""
    ko_pol, jp_pol = get_expected_polarities(char_data)
    if lang == "ko":
        expected = ko_pol
        if expected not in ("jondaetmal", "banmal"):
            return {"drifted": False, "expected": expected, "observed": "", "evidence": [], "confidence": 0.0}
        opposite = "banmal" if expected == "jondaetmal" else "jondaetmal"
    else:
        expected = jp_pol
        if expected not in ("keigo", "tameguchi"):
            return {"drifted": False, "expected": expected, "observed": "", "evidence": [], "confidence": 0.0}
        opposite = "tameguchi" if expected == "keigo" else "keigo"

    if _has_alt_voice_override(text, char_data):
        return {"drifted": False, "expected": expected, "observed": "", "evidence": [], "confidence": 0.0}

    sentences = _split_sentences(text, lang=lang)
    if len(sentences) < min_sentences:
        return {"drifted": False, "expected": expected, "observed": "", "evidence": [], "confidence": 0.0}

    correct_cnt = 0
    wrong_items: list[str] = []
    classify_fn = _classify_ko_sentence if lang == "ko" else _classify_jp_sentence
    for sent in sentences:
        cls = classify_fn(sent)
        if cls == expected:
            correct_cnt += 1
        elif cls == opposite:
            wrong_items.append(sent[-14:])

    forb_hits = _find_ko_forbidden_hits(text, char_data) if lang == "ko" else _find_jp_forbidden_hits(text, char_data)

    # Strong evidence rule:
    # (a) >= min_wrong_endings wrong-polarity endings AND 0 correct-polarity endings, OR
    # (b) explicit forbidden first-person / Sensei-address token (when not overridden by alt voice)
    ending_drifted = len(wrong_items) >= min_wrong_endings and correct_cnt == 0
    token_drifted = bool(forb_hits)

    if not ending_drifted and not token_drifted:
        return {"drifted": False, "expected": expected, "observed": "", "evidence": [], "confidence": 0.0}

    evidence: list[str] = []
    if ending_drifted:
        evidence.extend(f"ending:{w}" for w in wrong_items[:4])
    if token_drifted:
        evidence.extend(forb_hits[:3])

    if ending_drifted and token_drifted:
        confidence = 0.98
    elif ending_drifted:
        confidence = min(0.95, 0.78 + 0.06 * min(len(wrong_items), 3))
    else:
        confidence = 0.88

    observed = opposite if ending_drifted else "forbidden_pronoun_or_address"
    return {
        "drifted": True,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "confidence": round(confidence, 2),
    }


def _split_bilingual_sides(text: str) -> tuple[str, str, bool]:
    """Split a `JP || KO` bilingual reply into `(jp_side_text, ko_side_text, has_separator)`."""
    raw = str(text or "").strip()
    if not raw or not _RE_BILINGUAL_SEP.search(raw):
        return "", "", False
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    sep_line_count = sum(1 for ln in lines if _RE_BILINGUAL_SEP.search(ln))
    # Single block `JP_line1\nJP_line2 || KO_line1\nKO_line2`
    if sep_line_count == 1 and len(lines) > 1:
        left, right = _RE_BILINGUAL_SEP.split(raw, 1)
        return left.strip(), right.strip(), True
    jp_parts: list[str] = []
    ko_parts: list[str] = []
    for ln in lines:
        if _RE_BILINGUAL_SEP.search(ln):
            left, right = _RE_BILINGUAL_SEP.split(ln, 1)
            if left.strip():
                jp_parts.append(left.strip())
            if right.strip():
                ko_parts.append(right.strip())
        else:
            ko_cnt = len(_RE_KO_CHAR.findall(ln))
            jp_cnt = len(_RE_JP_CHAR.findall(ln))
            if ko_cnt > jp_cnt:
                ko_parts.append(ln)
            elif jp_cnt > 0:
                jp_parts.append(ln)
    return "\n".join(jp_parts), "\n".join(ko_parts), True


def detect_register_drift(
    text: str,
    char_data: dict[str, Any] | None,
    reply_lang: str,
    *,
    bilingual: bool = False,
) -> dict[str, Any]:
    """
    Deterministically and conservatively detect speech-register or forbidden-pronoun/address drift.

    Returns:
      {
        "drifted": bool,
        "side": "ko" | "ja" | "both" | "",
        "expected": str,
        "observed": str,
        "evidence": list[str],
        "confidence": float,
      }
    """
    no_drift: dict[str, Any] = {
        "drifted": False,
        "side": "",
        "expected": "",
        "observed": "",
        "evidence": [],
        "confidence": 0.0,
    }
    if not text or not isinstance(char_data, dict) or not char_data:
        return no_drift

    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"

    if bilingual:
        jp_text, ko_text, has_sep = _split_bilingual_sides(text)
        if has_sep:
            ja_res = _evaluate_single_side(jp_text, char_data, "ja", min_sentences=2, min_wrong_endings=2) if jp_text else no_drift
            ko_res = _evaluate_single_side(ko_text, char_data, "ko", min_sentences=2, min_wrong_endings=2) if ko_text else no_drift
            ja_drifted = bool(ja_res.get("drifted"))
            ko_drifted = bool(ko_res.get("drifted"))
            if ja_drifted and ko_drifted:
                return {
                    "drifted": True,
                    "side": "both",
                    "expected": f"ja:{ja_res['expected']}|ko:{ko_res['expected']}",
                    "observed": f"ja:{ja_res['observed']}|ko:{ko_res['observed']}",
                    "evidence": [f"ja:{e}" for e in ja_res["evidence"]] + [f"ko:{e}" for e in ko_res["evidence"]],
                    "confidence": round(max(float(ja_res["confidence"]), float(ko_res["confidence"])), 2),
                }
            if ja_drifted:
                return {
                    "drifted": True,
                    "side": "ja",
                    "expected": str(ja_res["expected"]),
                    "observed": str(ja_res["observed"]),
                    "evidence": list(ja_res["evidence"]),
                    "confidence": float(ja_res["confidence"]),
                }
            if ko_drifted:
                return {
                    "drifted": True,
                    "side": "ko",
                    "expected": str(ko_res["expected"]),
                    "observed": str(ko_res["observed"]),
                    "evidence": list(ko_res["evidence"]),
                    "confidence": float(ko_res["confidence"]),
                }
            return no_drift
        # Bilingual requested without `||`: fall through and check JP side conservatively
        res = _evaluate_single_side(text, char_data, "ja", min_sentences=2, min_wrong_endings=2)
        if not res["drifted"]:
            return no_drift
        return {"side": "ja", **res}

    res = _evaluate_single_side(text, char_data, rlang, min_sentences=2, min_wrong_endings=2)
    if not res["drifted"]:
        return no_drift
    return {"side": rlang, **res}


def is_line_register_consistent(
    text: str,
    char_data: dict[str, Any] | None,
    lang: str,
) -> bool:
    """
    Return True when a stored assistant line is consistent with `char_data`'s register for `lang` (`'ko'` or `'ja'`).
    Used by `MemoryManager` when filtering `recent_turns` at prompt-build time; safely handles single-sentence
    legacy lines (e.g. Miyako KO 반말 `"고마워, 선생님."` when expected is `jondaetmal`).
    """
    if not text or not isinstance(char_data, dict) or not char_data:
        return True
    rlang = "ko" if str(lang or "ja").strip().lower() == "ko" else "ja"
    # First run the multi-sentence drift detector
    if detect_register_drift(text, char_data, rlang, bilingual=False)["drifted"]:
        return False
    # Also catch clear single-sentence wrong-register lines for memory-replay protection
    res = _evaluate_single_side(text, char_data, rlang, min_sentences=1, min_wrong_endings=1)
    return not bool(res.get("drifted"))


def build_register_repair_cues(
    char_data: dict[str, Any] | None,
    reply_lang: str,
    *,
    bilingual: bool = False,
) -> dict[str, Any]:
    """Extract compact character polarity, 1st-person, address, and endings for repair & next-turn correction notes."""
    rlang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    if not isinstance(char_data, dict) or not char_data:
        return {
            "name": "",
            "ko_polarity": "",
            "jp_polarity": "",
            "is_banmal_ko": False,
            "summary_line": "",
        }
    name_kr = str(char_data.get("name_kr") or char_data.get("id") or "").strip()
    name_jp = str(char_data.get("name_jp") or name_kr).strip()
    ko_pol, jp_pol = get_expected_polarities(char_data)
    ko_prof = extract_ko_speech_profile(char_data)
    persona = _as_dict(char_data.get("persona"))
    sm = _as_dict(char_data.get("speech_mechanics_jp")) or _as_dict(persona.get("speech_mechanics_jp"))

    ko_fp = str(ko_prof.get("first_person_kr") or "").split("(", 1)[0].strip()
    ko_sa = str(ko_prof.get("sensei_address_kr") or "").split("(", 1)[0].strip()
    ko_ends = [str(x).strip() for x in _as_list(ko_prof.get("signature_endings_kr"))[:3] if str(x).strip()]
    ko_pol_label = {"jondaetmal": "존댓말(높임말) 고정", "banmal": "반말 고정", "haoche": "하오체 고정"}.get(ko_pol, "고유 말투 고정")

    jp_fp = str(sm.get("first_person") or "").split("（", 1)[0].split("(", 1)[0].strip()
    jp_sa = str(sm.get("sensei_address") or "").split("（", 1)[0].split("(", 1)[0].strip()
    jp_ends = [str(x).strip() for x in _as_list(sm.get("signature_endings"))[:3] if str(x).strip()]
    jp_pol_label = {"keigo": "丁寧語・敬語固定", "tameguchi": "タメ口・常体固定(です・ます禁止)"}.get(jp_pol, "固有口調固定")

    if rlang == "ko":
        bits = [ko_pol_label]
        if ko_fp:
            bits.append(f"1인칭={ko_fp}")
        if ko_sa:
            bits.append(f"호칭={ko_sa}")
        if ko_ends:
            bits.append("어미=" + "/".join(ko_ends))
        summary = f"{name_kr}: " + " · ".join(bits)
    elif bilingual:
        ja_bits = [jp_pol_label]
        if jp_fp:
            ja_bits.append(f"一人称={jp_fp}")
        if jp_sa:
            ja_bits.append(f"呼称={jp_sa}")
        if jp_ends:
            ja_bits.append("語尾=" + "/".join(jp_ends))
        ko_bits = [ko_pol_label]
        if ko_fp:
            ko_bits.append(f"1인칭={ko_fp}")
        if ko_sa:
            ko_bits.append(f"호칭={ko_sa}")
        summary = f"{name_kr}({name_jp}) — 왼쪽 JP[{' · '.join(ja_bits)}] || 오른쪽 KO[{' · '.join(ko_bits)}]"
    else:
        ja_bits = [jp_pol_label]
        if jp_fp:
            ja_bits.append(f"一人称={jp_fp}")
        if jp_sa:
            ja_bits.append(f"呼称={jp_sa}")
        if jp_ends:
            ja_bits.append("語尾=" + "/".join(jp_ends))
        summary = f"{name_jp}: " + " · ".join(ja_bits)

    return {
        "name": name_kr,
        "name_jp": name_jp,
        "ko_polarity": ko_pol,
        "jp_polarity": jp_pol,
        "is_banmal_ko": ko_pol == "banmal",
        "summary_line": summary,
    }
