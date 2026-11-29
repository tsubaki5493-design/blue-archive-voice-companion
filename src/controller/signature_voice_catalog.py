"""
Curated Full-Roster Signature Voice Clip Catalog (KR & JP)
----------------------------------------------------------
Data-driven catalog of iconic Blue Archive character catchphrases, signature
laughs, and vocal sound effects that are cleanly isolated inside local Steam
`.molru` studio voice packs.

Every entry is verified against official KR & JP game transcripts and measured
silence boundaries so isolated studio takes blend seamlessly with Fish Audio /
Colab S2-Pro TTS without word cutoffs, neighbor bleed, or false positives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SignatureClipSource:
    molru_pack: str
    external_file: str
    window_sec: tuple[float, float]


@dataclass(frozen=True)
class SignatureClipSpec:
    clip_key: str
    label: str
    sources: tuple[SignatureClipSource, ...]
    pattern: re.Pattern[str]
    require_standalone_punct: bool = False

    @property
    def molru_pack(self) -> str:
        return self.sources[0].molru_pack

    @property
    def external_file(self) -> str:
        return self.sources[0].external_file

    @property
    def window_sec(self) -> tuple[float, float]:
        return self.sources[0].window_sec


def _src(pack: str, filename: str, start_s: float, end_s: float) -> SignatureClipSource:
    return SignatureClipSource(pack, filename, (float(start_s), float(end_s)))


def _spec(
    clip_key: str,
    label: str,
    sources: tuple[SignatureClipSource, ...] | list[SignatureClipSource],
    pattern: str,
    *,
    require_standalone_punct: bool = False,
) -> SignatureClipSpec:
    return SignatureClipSpec(
        clip_key=clip_key,
        label=label,
        sources=tuple(sources),
        pattern=re.compile(pattern),
        require_standalone_punct=require_standalone_punct,
    )


# Ordered per (char_id, lang) with longer / compound patterns listed BEFORE shorter ones.
CHARACTER_SIGNATURE_SPECS: dict[tuple[str, str], tuple[SignatureClipSpec, ...]] = {
    # =========================================================================
    # MILLENNIUM SCIENCE SCHOOL
    # =========================================================================
    ("Toki", "KR"): (
        _spec(
            "peace_peace",
            "피-스, 피-스",
            [_src("KR_CH0187", "CH0187_Battle_Victory_1.ogg", 2.75, 4.53)],
            r"피[이\-—~〜～]*스[\-—~〜～]*(?:[\s,，、\.。…]+피[이\-—~〜～]*스|피[이\-—~〜～]*스)[\-—~〜～]*",
        ),
        _spec(
            "v_v",
            "브-이, 브-이",
            [_src("KR_CH0187", "CH0187_Battle_Victory_2.ogg", 1.45, 2.88)],
            r"브[으\-—~〜～]*이[\-—~〜～]*(?:[\s,，、\.。…]+브[으\-—~〜～]*이|브[으\-—~〜～]*이)[\-—~〜～]*",
        ),
        _spec(
            "pyong_pyong",
            "뿅뿅",
            [_src("KR_CH0211", "CH0211_Battle_Victory_1.ogg", 2.35, 3.70)],
            r"뿅[\-—~〜～]*(?:[\s,，、\.。…]*뿅)[\-—~〜～]*",
        ),
        _spec(
            "clap_3",
            "짝짝짝",
            [_src("KR_CH0187", "CH0187_Season_Birthday_Player.ogg", 2.55, 4.25)],
            r"짝[\s,，、]*짝[\s,，、]*짝",
        ),
        _spec(
            "v_single",
            "브이-",
            [_src("KR_CH0333", "CH0333_Battle_Victory_2.ogg", 1.95, 2.80)],
            r"브[으\-—~〜～]*이[\-—~〜～]*",
            require_standalone_punct=True,
        ),
        _spec(
            "pyong",
            "뿅",
            [_src("KR_CH0187", "CH0187_Lobby_4.ogg", 2.55, 4.10)],
            r"뿅[\-—~〜～]*",
            require_standalone_punct=True,
        ),
    ),
    ("Toki", "JP"): (
        _spec(
            "peace_peace",
            "ピース、ピース",
            [_src("JP_CH0187", "CH0187_Battle_Victory_1.ogg", 2.30, 4.26)],
            r"(?:ピース|ぴーす|ピーッス)[ー〜～~]*(?:[\s、,。\.…・]*(?:ピース|ぴーす|ピーッス))[ー〜～~]*",
        ),
        _spec(
            "v_v",
            "ヴィー、ヴィー",
            [_src("JP_CH0187", "CH0187_Battle_Victory_2.ogg", 1.60, 2.95)],
            r"(?:ヴィー?|ヴイー|ブイ|ぶい)[ー〜～~]*(?:[\s、,。\.…・]*(?:ヴィー?|ヴイー|ブイ|ぶい))[ー〜～~]*",
        ),
        _spec(
            "pyong_pyong",
            "ぴょんぴょん",
            [_src("JP_CH0211", "CH0211_Battle_Victory_1.ogg", 2.55, 3.81)],
            r"(?:ぴょん|ピョン)[ー〜～~]*(?:[\s、,。\.…・]*(?:ぴょん|ピョン))[ー〜～~]*",
        ),
        _spec(
            "clap_3",
            "パチパチパチ",
            [_src("JP_CH0187", "CH0187_Season_Birthday_Player.ogg", 3.30, 5.55)],
            r"(?:パチ|ぱち)[\s、,・]*(?:パチ|ぱち)[\s、,・]*(?:パチ|ぱち)",
        ),
        _spec(
            "pyong",
            "ぴょん",
            [_src("JP_CH0187", "CH0187_Lobby_4.ogg", 2.75, 4.70)],
            r"(?:ぴょん|ピョン)[ー〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Aris", "KR"): (
        _spec(
            "panpakapan",
            "빠밤빠밤!",
            [
                _src("KR_CH0200", "CH0200_EventShop_Buy_1.ogg", 0.00, 1.45),
                _src("KR_CH0334", "CH0334_EventMission_Get_1.ogg", 0.00, 1.40),
                _src("KR_CH0334", "CH0334_Season_Xmas_1.ogg", 0.00, 1.45),
            ],
            r"(?:빠밤|뽜밤|빰빠|빠바|팡파)[\s,\-~—]*(?:빠밤|뽜밤|카밤|카판|밤|바밤)[!\-~—~〜～]*",
        ),
        _spec(
            "buff_on",
            "버프가 걸렸습니다!",
            [_src("KR_Aris", "Aris_Battle_Buffed_1.ogg", 0.00, 1.40)],
            r"버프가\s*걸렸습니다[!~]*",
        ),
        _spec(
            "level_up",
            "레벨 업!",
            [_src("KR_Aris", "Aris_Growup_1.ogg", 0.00, 1.05)],
            r"레벨\s*업[!~]+",
            require_standalone_punct=True,
        ),
        _spec(
            "light_yo",
            "빛이여!",
            [
                _src("KR_CH0200", "CH0200_ExSkill_Level_3.ogg", 1.65, 2.79),
                _src("KR_CH0334", "CH0334_ExSkill_1_3.ogg", 2.25, 3.41),
            ],
            r"빛이여[!~]+",
        ),
    ),
    ("Aris", "JP"): (
        _spec(
            "panpakapan",
            "パンパカパーン！",
            [
                _src("JP_CH0200", "CH0200_EventShop_Buy_1.ogg", 0.00, 1.75),
                _src("JP_CH0334", "CH0334_EventMission_Get_1.ogg", 0.00, 1.60),
                _src("JP_CH0334", "CH0334_Season_Xmas_1.ogg", 0.00, 1.75),
            ],
            r"(?:パンパカパーン|ぱんぱかぱーん|パンパカパン)[ー〜～~！!]*",
        ),
        _spec(
            "buff_on",
            "バフがかかりました！",
            [_src("JP_Aris", "Aris_Battle_Buffed_1.ogg", 0.00, 1.30)],
            r"バフがかかりました[！!]*",
        ),
        _spec(
            "level_up",
            "レベルアップ！",
            [_src("JP_Aris", "Aris_Growup_1.ogg", 0.00, 1.25)],
            r"レベルアップ[！!]+",
            require_standalone_punct=True,
        ),
        _spec(
            "light_yo",
            "光よ！",
            [
                _src("JP_CH0200", "CH0200_ExSkill_Level_3.ogg", 1.25, 2.31),
                _src("JP_CH0200", "CH0200_ExSkill_Level_1.ogg", 1.95, 3.12),
            ],
            r"光よ[！!]+",
        ),
    ),
    ("Koyuki", "KR"): (
        _spec(
            "nihaha",
            "니하하하!",
            [
                _src("KR_CH0198", "CH0198_CommonSkill.ogg", 0.00, 1.37),
                _src("KR_CH0198", "CH0198_Battle_Defense_1.ogg", 0.00, 1.15),
                _src("KR_CH0310", "CH0310_MemorialLobby_5_2.ogg", 0.00, 0.80),
            ],
            r"니하+하*[핫하]*[\-~—~〜～!]*",
        ),
        _spec(
            "bbangya",
            "빵야!",
            [
                _src("KR_CH0198", "CH0198_Battle_Victory_1.ogg", 1.90, 3.39),
                _src("KR_CH0198", "CH0198_Battle_Victory_2.ogg", 1.55, 2.63),
            ],
            r"(?:빵야|빠앙)[\-~—~〜～!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Koyuki", "JP"): (
        _spec(
            "nihaha",
            "にははは！",
            [
                _src("JP_CH0198", "CH0198_CommonSkill.ogg", 0.00, 1.83),
                _src("JP_CH0310", "CH0310_MemorialLobby_5_2.ogg", 0.00, 1.00),
                _src("JP_CH0310", "CH0310_MemorialLobby_5_3.ogg", 0.00, 1.15),
            ],
            r"(?:には+は*|ニハ+ハ*)[っッー〜～~！!]*",
        ),
        _spec(
            "bbangya",
            "バーン！",
            [_src("JP_CH0310", "CH0310_CommonSkill.ogg", 2.25, 3.15)],
            r"(?:バーン|ばーん)[ー〜～~！!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Yuuka", "KR"): (
        _spec(
            "gyesandaero",
            "계산대로예요!",
            [_src("KR_Yuuka", "Yuuka_Tactic_Victory_2.ogg", 2.75, 4.10)],
            r"계산대로(?:예요|입니다|야)[~!\.]*",
        ),
    ),
    ("Yuuka", "JP"): (
        _spec(
            "gyesandaero",
            "計算通り",
            [_src("JP_CH0184", "CH0184_Battle_Victory_1.ogg", 0.00, 1.15)],
            r"計算通り(?:です|よ|だ)?[〜～~！!。]*",
            require_standalone_punct=True,
        ),
    ),
    ("Neru", "KR"): (
        _spec(
            "aang",
            "아앙?!",
            [
                _src("KR_Neru", "Neru_ExSkill_1.ogg", 0.00, 0.70),
                _src("KR_Neru", "Neru_Formation_Select.ogg", 0.00, 0.65),
            ],
            r"아+앙[?!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Neru", "JP"): (
        _spec(
            "aang",
            "あぁん！？",
            [
                _src("JP_CH0101", "CH0101_Cafe_monolog_3.ogg", 0.00, 0.55),
                _src("JP_CH0101", "CH0101_Lobby_2.ogg", 0.00, 0.65),
            ],
            r"(?:あぁ?ん|あん)[？?！!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Rio", "JP"): (
        _spec(
            "giga",
            "却下。",
            [_src("JP_CH0158", "CH0158_Lobby_5_1.ogg", 2.00, 3.40)],
            r"却下[。！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Akane", "KR"): (
        _spec(
            "pyong_pyong",
            "뿅뿅!",
            [
                _src("KR_CH0099", "CH0099_Growup_3.ogg", 1.60, 2.95),
                _src("KR_CH0099", "CH0099_Relationship_Up_1.ogg", 3.30, 4.60),
            ],
            r"뿅[\s,]*뿅[!~]*",
        ),
    ),
    ("Akane", "JP"): (
        _spec(
            "pyong_pyong",
            "ぴょんぴょん！",
            [
                _src("JP_CH0099", "CH0099_Growup_3.ogg", 2.00, 3.15),
                _src("JP_CH0099", "CH0099_Relationship_Up_1.ogg", 4.00, 5.50),
            ],
            r"(?:ぴょん|ピョン)[、,\s]*(?:ぴょん|ピョン)[！!〜～~]*",
        ),
    ),
    ("Asuna", "KR"): (
        _spec(
            "yaho",
            "야호!",
            [_src("KR_CH0281", "CH0281_EventLogin_Season_1.ogg", 0.00, 0.98)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "lullu",
            "흥흥흥~",
            [_src("KR_Asuna", "Asuna_Cafe_monolog_3.ogg", 0.00, 1.95)],
            r"(?:룰루랄라|흥흥흥)[~!\-]*",
        ),
    ),
    ("Asuna", "JP"): (
        _spec(
            "jjajan",
            "じゃーん！",
            [
                _src("JP_CH0098", "CH0098_ExSkill_1.ogg", 0.00, 0.82),
                _src("JP_CH0098", "CH0098_Cardpickup_3.ogg", 0.00, 1.30),
            ],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
        ),
    ),
    ("Momoi", "KR"): (
        _spec(
            "kuyashii",
            "분해……. 분하다고!",
            [_src("KR_Momoi", "Momoi_ExSkill_Level_2.ogg", 0.00, 2.85)],
            r"분해[….!~\s]*분하다고[!~]*",
        ),
        _spec(
            "level_up",
            "레벨 업!",
            [_src("KR_Momoi", "Momoi_Growup_2.ogg", 0.00, 0.90)],
            r"레벨\s*업[!~]+",
            require_standalone_punct=True,
        ),
        _spec(
            "uhehe",
            "우헤헤…….",
            [_src("KR_CH0201", "CH0201_MemorialLobby_1_1.ogg", 0.00, 2.72)],
            r"우헤헤+[~….!]*",
        ),
    ),
    ("Momoi", "JP"): (
        _spec(
            "level_up",
            "レベルアップ！",
            [_src("JP_CH0201", "CH0201_Growup_1.ogg", 0.00, 1.72)],
            r"レベルアップ[！!]+",
            require_standalone_punct=True,
        ),
        _spec(
            "uhehe",
            "うへへ……",
            [_src("JP_CH0201", "CH0201_MemorialLobby_1_1.ogg", 0.00, 2.65)],
            r"うへへ+[〜～~…！!]*",
        ),
    ),
    ("Maki", "KR"): (
        _spec(
            "yaho",
            "야호!",
            [_src("KR_CH0235", "CH0235_Season_Halloween.ogg", 0.00, 0.88)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kotama", "KR"): (
        _spec(
            "shh",
            "쉿",
            [
                _src("KR_Kotama", "Kotama_ExSkill_2.ogg", 0.00, 0.55),
                _src("KR_CH0232", "CH0232_Battle_Covered_1.ogg", 0.00, 0.70),
            ],
            r"(?:쉬[\-~—]*잇|쉿)[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kotama", "JP"): (
        _spec(
            "shh",
            "しーっ",
            [_src("JP_Kotama", "Kotama_ExSkill_2.ogg", 0.00, 0.55)],
            r"(?:しーっ|シーッ)[。！!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kotori", "KR"): (
        _spec(
            "tehet",
            "데헷~",
            [_src("KR_Kotori", "Kotori_Battle_Victory_2.ogg", 8.95, 10.10)],
            r"(?:데헷|테헷)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kotori", "JP"): (
        _spec(
            "tehet",
            "てへっ",
            [_src("JP_Kotori", "Kotori_Battle_Victory_2.ogg", 7.10, 8.20)],
            r"(?:てへっ|てへぺろ|テヘッ)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Utaha", "KR"): (
        _spec(
            "gyesandaero",
            "계산대로야.",
            [_src("KR_Utaha", "Utaha_Lobby_2.ogg", 0.00, 1.50)],
            r"계산대로야[.!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "roman",
            "로망이야!",
            [_src("KR_CH0182", "CH0182_Tactic_Victory_1.ogg", 1.95, 3.20)],
            r"로망이야[.!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Utaha", "JP"): (
        _spec(
            "gyesandaero",
            "計算通りだ。",
            [_src("JP_Utaha", "Utaha_Lobby_2.ogg", 0.00, 1.50)],
            r"計算通りだ[。！!]*",
            require_standalone_punct=True,
        ),
        _spec(
            "roman",
            "ロマンだ！",
            [_src("JP_CH0182", "CH0182_Tactic_Victory_1.ogg", 1.55, 2.75)],
            r"ロマンだ[。！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hibiki", "KR"): (
        _spec(
            "roman",
            "로망이야.",
            [_src("KR_CH0181", "CH0181_EventLobby_4.ogg", 3.65, 5.10)],
            r"로망이야[.!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hibiki", "JP"): (
        _spec(
            "roman",
            "ロマンだね。",
            [_src("JP_CH0181", "CH0181_EventLobby_4.ogg", 3.70, 5.20)],
            r"ロマンだね[。！!]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # ABYDOS HIGH SCHOOL
    # =========================================================================
    ("Hoshino", "KR"): (
        _spec(
            "uhe",
            "으헤~",
            [
                _src("KR_Hoshino", "Hoshino_Battle_Move_1.ogg", 0.00, 1.58),
                _src("KR_CH0258", "CH0258_Growup_4.ogg", 0.00, 1.25),
                _src("KR_CH0258", "CH0258_Season_Halloween.ogg", 0.00, 1.55),
            ],
            r"(?:우|으)헤(?:헤+)?[\-~—~〜～!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hoshino", "JP"): (
        _spec(
            "uhe",
            "うへ〜",
            [
                _src("JP_Hoshino", "Hoshino_Relationship_Up_4.ogg", 0.00, 1.25),
                _src("JP_CH0258", "CH0258_Cafe_monolog_3.ogg", 0.00, 1.20),
                _src("JP_CH0258", "CH0258_Season_Halloween.ogg", 0.00, 1.00),
            ],
            r"うへ(?:へ+)?[ー〜～~！!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Nonomi", "KR"): (
        _spec(
            "eung_eung",
            "응응~!",
            [
                _src("KR_Nonomi", "Nonomi_ExSkill_1.ogg", 0.00, 0.95),
                _src("KR_Nonomi", "Nonomi_LogIn_1.ogg", 0.00, 1.78),
                _src("KR_Nonomi", "Nonomi_Gachaget.ogg", 0.00, 1.05),
            ],
            r"응응[~!]+",
            require_standalone_punct=True,
        ),
        _spec(
            "jjajan",
            "쨔안!",
            [_src("KR_CH0092", "CH0092_BoxShop_Login_1.ogg", 0.00, 1.30)],
            r"(?:짜잔|쨔안|짜자잔)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Nonomi", "JP"): (
        _spec(
            "eung_eung",
            "うんうん～！",
            [
                _src("JP_Nonomi", "Nonomi_ExSkill_1.ogg", 0.00, 1.34),
                _src("JP_Nonomi", "Nonomi_LogIn_1.ogg", 0.00, 1.78),
            ],
            r"うんうん[〜～~！!]+",
            require_standalone_punct=True,
        ),
        _spec(
            "jjajan",
            "じゃーん！",
            [_src("JP_CH0092", "CH0092_BoxShop_Login_1.ogg", 0.00, 1.15)],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Serika", "KR"): (
        _spec(
            "lullu",
            "룽룽~",
            [_src("KR_CH0189", "CH0189_Formation_Select.ogg", 0.00, 1.35)],
            r"(?:룽룽|룰루랄라)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Serika", "JP"): (
        _spec(
            "lullu",
            "るんるん～",
            [_src("JP_CH0189", "CH0189_Formation_Select.ogg", 0.00, 1.65)],
            r"(?:るんるん|ルンルン)[〜～~！!]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # GEHENNA ACADEMY
    # =========================================================================
    ("Mutsuki", "KR"): (
        _spec(
            "kuhuhu",
            "쿠후후~",
            [
                _src("KR_CH0246", "CH0246_Season_Xmas_2.ogg", 2.95, 4.30),
                _src("KR_CH0246", "CH0246_Relationship_Up_1.ogg", 3.90, 5.30),
            ],
            r"쿠후+후*[훗후]*[~!\-…]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kyahat",
            "꺄핫!",
            [_src("KR_Mutsuki", "Mutsuki_Relationship_Up_4.ogg", 8.95, 10.20)],
            r"꺄하*[핫하]+[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "jjajan",
            "짜잔!",
            [
                _src("KR_CH0246", "CH0246_ExSkill_3.ogg", 0.00, 1.10),
                _src("KR_Mutsuki", "Mutsuki_Battle_Victory_2.ogg", 0.00, 1.25),
            ],
            r"(?:짜자잔짠|짜자잔|짜잔)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Mutsuki", "JP"): (
        _spec(
            "kuhuhu",
            "くふふ〜",
            [
                _src("JP_Mutsuki", "Mutsuki_Cafe_monolog_3.ogg", 0.00, 1.25),
                _src("JP_CH0246", "CH0246_Growup_2.ogg", 6.85, 8.30),
            ],
            r"(?:くふふ+|クフフ+)[っッ〜～~！!…]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kyahat",
            "きゃはっ！",
            [_src("JP_Mutsuki", "Mutsuki_ExSkill_Level_2.ogg", 0.00, 0.60)],
            r"(?:きゃは+|キャハ+)[っッ〜～~！!]*",
            require_standalone_punct=True,
        ),
        _spec(
            "jjajan",
            "じゃーん！",
            [
                _src("JP_CH0246", "CH0246_ExSkill_3.ogg", 0.00, 0.92),
                _src("JP_MutsukiNewyear", "MutsukiNewyear_ExSkill_Level_2.ogg", 0.00, 0.98),
            ],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hina", "KR"): (
        _spec(
            "mendokusai",
            "하아, 귀찮아…",
            [_src("KR_Hina", "Hina_Battle_Move_1.ogg", 0.00, 1.95)],
            r"하아[.,\s…]*귀찮아[….!~]*",
        ),
    ),
    ("Hina", "JP"): (
        _spec(
            "mendokusai",
            "はあ、めんどくさい……",
            [_src("JP_Hina", "Hina_Battle_Move_1.ogg", 0.00, 1.73)],
            r"はぁ?[、,\s…]*めんどくさ[いー…]*",
        ),
    ),
    ("Makoto", "KR"): (
        _spec(
            "kikikit",
            "키키킷!",
            [
                _src("KR_CH0079", "CH0079_Growup_3.ogg", 6.70, 8.05),
                _src("KR_CH0079", "CH0079_Lobby_5_2.ogg", 7.65, 9.00),
            ],
            r"(?:키키킷|키키킥|키히힛)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Makoto", "JP"): (
        _spec(
            "kikikit",
            "キキキッ！",
            [
                _src("JP_CH0079", "CH0079_Growup_3.ogg", 9.20, 10.50),
                _src("JP_CH0079", "CH0079_EventShop_End.ogg", 12.30, 13.50),
            ],
            r"(?:キキキ|ききき)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kasumi", "KR"): (
        _spec(
            "wahaha",
            "와~핫핫핫!",
            [
                _src("KR_CH0089", "CH0089_Gachaget.ogg", 0.00, 2.22),
                _src("KR_CH0089", "CH0089_EventShop_Login_2.ogg", 3.75, 6.11),
            ],
            r"(?:와[~]*핫+핫*|와하+하*핫*|하[~]*핫+핫*)[!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kasumi", "JP"): (
        _spec(
            "wahaha",
            "ハーッハッハッハッ！",
            [
                _src("JP_CH0089", "CH0089_EventShop_Login_2.ogg", 4.35, 6.85),
                _src("JP_CH0089", "CH0089_Lobby_5.ogg", 5.80, 8.36),
            ],
            r"(?:ハーッ?ハッ?ハッ?ハッ?|ワハハ+|わはは+)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Megu", "KR"): (
        _spec(
            "wahaha",
            "아하하하하하!",
            [_src("KR_CH0088", "CH0088_ExSkill_1.ogg", 0.00, 1.50)],
            r"(?:와하하+하*|아하하하+)[!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "yaho",
            "야호~!",
            [_src("KR_CH0088", "CH0088_Gachaget.ogg", 0.00, 1.52)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Megu", "JP"): (
        _spec(
            "wahaha",
            "わはははははは！！！",
            [_src("JP_CH0088", "CH0088_ExSkill_1.ogg", 0.00, 1.50)],
            r"(?:わはは+|ワハハ+)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Iroha", "KR"): (
        _spec(
            "mendokusai",
            "귀찮아…",
            [_src("KR_CH0156", "CH0156_Cafe_monolog_2.ogg", 1.35, 3.10)],
            r"귀찮아[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Iroha", "JP"): (
        _spec(
            "mendokusai",
            "めんどくさい……",
            [_src("JP_CH0156", "CH0156_Cafe_monolog_2.ogg", 1.50, 3.50)],
            r"めんどくさ[いー…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Ibuki", "KR"): (
        _spec(
            "jjajan",
            "짠!",
            [_src("KR_Ibuki", "Ibuki_ExSkill_2.ogg", 2.80, 4.18)],
            r"(?:짜자?잔|짠)[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ehehet",
            "에헤헷!",
            [_src("KR_Ibuki", "Ibuki_EventShop_Login_1.ogg", 1.85, 3.16)],
            r"에헤+헷[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Ibuki", "JP"): (
        _spec(
            "jjajan",
            "じゃーん！",
            [_src("JP_Ibuki", "Ibuki_ExSkill_2.ogg", 1.82, 3.04)],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ehehet",
            "えへへっ！",
            [_src("JP_Ibuki", "Ibuki_EventShop_Login_1.ogg", 2.30, 3.81)],
            r"えへへ+[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Chiaki", "KR"): (
        _spec(
            "cheese",
            "치즈!",
            [_src("KR_CH0238", "CH0238_Growup_4.ogg", 10.95, 13.00)],
            r"치[\-~—]*즈[!~]+",
            require_standalone_punct=True,
        ),
    ),
    ("Chiaki", "JP"): (
        _spec(
            "cheese",
            "はい、チーズ！",
            [_src("JP_CH0238", "CH0238_Growup_4.ogg", 10.20, 11.80)],
            r"はい[、,\s]*チーズ[！!〜～~]*",
        ),
    ),
    ("Haruna", "KR"): (
        _spec(
            "gomenasobase",
            "평안하신지요, 선생님.",
            [_src("KR_CH0193", "CH0193_EventLogin_Season_End.ogg", 0.00, 2.02)],
            r"평안하신지요[,\s]*선생님[.!?~]*",
        ),
    ),
    ("Haruna", "JP"): (
        _spec(
            "gomenasobase",
            "ごめんあそばせ。",
            [_src("JP_Haruna", "Haruna_Battle_Covered_1.ogg", 0.00, 1.20)],
            r"ごめんあそばせ[。！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Izumi", "KR"): (
        _spec(
            "jjajan",
            "짜잔~!",
            [
                _src("KR_Izumi", "Izumi_Season_Birthday.ogg", 0.00, 1.35),
                _src("KR_IzumiSwimsuit", "IzumiSwimsuit_Season_Birthday.ogg", 0.00, 1.02),
            ],
            r"(?:짜자잔|짜잔)[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "yaho",
            "야호-!",
            [_src("KR_CH0197", "CH0197_ExSkill_Level_3.ogg", 0.00, 1.40)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Izumi", "JP"): (
        _spec(
            "jjajan",
            "じゃーん！",
            [
                _src("JP_Izumi", "Izumi_ExSkill_3.ogg", 0.00, 0.65),
                _src("JP_CH0197", "CH0197_ExSkill_Level_1.ogg", 0.00, 1.25),
            ],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Junko", "KR"): (
        _spec(
            "jjajan",
            "짜잔~",
            [_src("KR_Zunko", "Zunko_Battle_Victory_2.ogg", 0.00, 0.80)],
            r"짜자?잔[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "uwaaang",
            "우와아아앙!",
            [_src("KR_Zunko", "Zunko_ExSkill_1.ogg", 2.60, 4.70)],
            r"우와아+앙[!?~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Junko", "JP"): (
        _spec(
            "uwaaang",
            "うわあああん！",
            [_src("JP_Zunko", "Zunko_ExSkill_1.ogg", 2.05, 3.25)],
            r"うわああ+ん[！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    ("Juri", "KR"): (
        _spec(
            "hiing",
            "히잉……",
            [_src("KR_CH0286", "CH0286_EventLogin_Season_1.ogg", 0.00, 1.55)],
            r"히이*잉[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # TRINITY GENERAL SCHOOL
    # =========================================================================
    ("Mika", "KR"): (
        _spec(
            "yaho",
            "얏호-",
            [_src("KR_CH0294", "CH0294_EventLogin_1.ogg", 0.00, 0.90)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "wao",
            "와-오!",
            [_src("KR_CH0294", "CH0294_EventMission_Get_1.ogg", 0.00, 0.90)],
            r"와[\-~—]*오[!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ahaha",
            "아하핫!",
            [
                _src("KR_CH0069", "CH0069_Cafe_monolog_2.ogg", 0.00, 1.02),
                _src("KR_CH0294", "CH0294_Login_2_2.ogg", 0.00, 1.40),
            ],
            r"아하+하*[핫하]*[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Mika", "JP"): (
        _spec(
            "wao",
            "わーお！",
            [_src("JP_CH0294", "CH0294_EventMission_Get_1.ogg", 0.00, 1.62)],
            r"(?:わーお|わぁお)[！!〜～~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "yaho",
            "やっほー",
            [_src("JP_CH0294", "CH0294_EventLogin_1.ogg", 0.00, 1.00)],
            r"(?:やっほー|ヤッホー)[！!〜～~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ahaha",
            "あははっ！",
            [
                _src("JP_CH0069", "CH0069_Cafe_monolog_2.ogg", 0.00, 0.85),
                _src("JP_CH0294", "CH0294_Cafe_monolog_1.ogg", 0.00, 0.85),
            ],
            r"(?:あはは+|アハハ+)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Koharu", "KR"): (
        _spec(
            "echi_dame",
            "야한 건 안 돼!",
            [_src("KR_CH0205", "CH0205_Lobby_1.ogg", 7.45, 8.92)],
            r"야한\s*건\s*안\s*돼[!~]*",
        ),
        _spec(
            "hentai_sahyeong",
            "변태! 사형!",
            [_src("KR_CH0205", "CH0205_Season_Xmas.ogg", 9.60, 11.30)],
            r"변태[!,\s]+사형[!]*",
        ),
        _spec(
            "sahyeong",
            "사형!",
            [
                _src("KR_CH0205", "CH0205_Lobby_1.ogg", 8.92, 9.85),
                _src("KR_CH0205", "CH0205_Season_Xmas.ogg", 10.38, 11.25),
            ],
            r"사형[!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Koharu", "JP"): (
        _spec(
            "echi_dame",
            "エッチなのはダメ！",
            [_src("JP_Koharu", "Koharu_Relationship_Up_3.ogg", 0.00, 1.75)],
            r"エッチなのは(?:ダメ|駄目)[！!]*",
        ),
    ),
    ("Sakurako", "KR"): (
        _spec(
            "wapi",
            "뾰로롱~!",
            [_src("KR_CH0274", "CH0274_CommonSkill.ogg", 3.65, 5.25)],
            r"(?:뾰로롱|와피+|왓피+)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Sakurako", "JP"): (
        _spec(
            "wapi",
            "わっぴ～！",
            [_src("JP_CH0274", "CH0274_CommonSkill.ogg", 4.50, 6.81)],
            r"(?:わっぴー?|ワッピ[ーィ]*)[ー〜～~！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Tsurugi", "KR"): (
        _spec(
            "kikikit",
            "키히히…",
            [
                _src("KR_Tsurugi", "Tsurugi_Battle_Buffed_1.ogg", 0.00, 1.10),
                _src("KR_CH0060", "CH0060_Formation_In_1.ogg", 0.00, 1.60),
            ],
            r"(?:키히히+|키키킥|케헤헤+)[~\-….!]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kyahaha",
            "캬하하하하!!",
            [
                _src("KR_CH0060", "CH0060_Tactic_In_1.ogg", 0.00, 1.75),
                _src("KR_CH0060", "CH0060_Growup_1.ogg", 0.00, 2.25),
            ],
            r"(?:캬하하+|꺄하하+)[하핫!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "khahaha",
            "크하하하하!",
            [
                _src("KR_Tsurugi", "Tsurugi_ExSkill_Level_3.ogg", 0.00, 2.50),
                _src("KR_CH0060", "CH0060_Tactic_Victory_1.ogg", 2.10, 4.00),
            ],
            r"크하하+[하핫!\-~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kukuku",
            "크크크큭",
            [_src("KR_Tsurugi", "Tsurugi_Formation_In_2.ogg", 0.00, 2.08)],
            r"크크크+[큭크.\-~!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Tsurugi", "JP"): (
        _spec(
            "kikikit",
            "きひひ……",
            [
                _src("JP_Tsurugi", "Tsurugi_Battle_Buffed_1.ogg", 0.00, 1.00),
                _src("JP_Tsurugi", "Tsurugi_Formation_In_1.ogg", 0.00, 0.90),
            ],
            r"(?:きひひ+|キヒヒ+)[っッ〜～~…！!]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kyahaha",
            "きゃはははは！！",
            [
                _src("JP_CH0060", "CH0060_Tactic_In_1.ogg", 0.00, 1.75),
                _src("JP_CH0060", "CH0060_Growup_1.ogg", 0.00, 2.15),
            ],
            r"(?:きゃはは+|キャハハ+)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "khahaha",
            "くははははは～！",
            [_src("JP_Tsurugi", "Tsurugi_ExSkill_Level_3.ogg", 0.00, 2.40)],
            r"(?:くはは+|クハハ+)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kukuku",
            "くくくくっ",
            [_src("JP_Tsurugi", "Tsurugi_Formation_In_2.ogg", 0.00, 2.25)],
            r"(?:くくく+|ククク+)[っッ。…！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hanae", "KR"): (
        _spec(
            "pain_fly",
            "아픈 거, 아픈 거…… 다 날아가라~!",
            [_src("KR_Hanae", "Hanae_MemorialLobby_5_2.ogg", 1.10, 5.10)],
            r"아픈\s*거[,\s]*아픈\s*거[…,\s]*(?:다\s*)?날아가라[~!]*",
        ),
        _spec(
            "jjajan",
            "짜잔!",
            [_src("KR_CH0195", "CH0195_Formation_Select.ogg", 0.00, 1.10)],
            r"짜자?잔[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hanae", "JP"): (
        _spec(
            "pain_fly",
            "痛いの痛いの、飛んでいけ～",
            [_src("JP_Hanae", "Hanae_CommonSkill.ogg", 0.00, 3.00)],
            r"痛いの痛いの[、,\s]*飛んで(?:いけ|け)[〜～~！!]*",
        ),
    ),
    ("Reisa", "KR"): (
        _spec(
            "superstar",
            "모두의 슈퍼스타",
            [_src("KR_CH0167", "CH0167_Gachaget.ogg", 1.90, 4.05)],
            r"모두의\s*슈퍼스타[!~]*",
        ),
    ),
    ("Reisa", "JP"): (
        _spec(
            "superstar",
            "みんなのスーパースター",
            [_src("JP_CH0167", "CH0167_Gachaget.ogg", 3.30, 5.85)],
            r"みんなの\s*スーパースター[！!〜～~]*",
        ),
    ),
    ("Nagisa", "KR"): (
        _spec(
            "gomenasobase",
            "평안하신지요, 선생님.",
            [_src("KR_Nagisa", "Nagisa_LogIn_1.ogg", 0.00, 1.75)],
            r"평안하신지요[,\s]*선생님[.!?~]*",
        ),
    ),
    ("Nagisa", "JP"): (
        _spec(
            "gomenasobase",
            "ごきげんよう。",
            [
                _src("JP_Nagisa", "Nagisa_Cafe_monolog_1.ogg", 1.45, 2.75),
                _src("JP_Nagisa", "Nagisa_LogIn_1.ogg", 0.00, 0.90),
            ],
            r"ごきげんよう[。！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    ("Seia", "KR"): (
        _spec(
            "bbang",
            "……빵!",
            [_src("KR_CH0295", "CH0295_Battle_Victory_2.ogg", 0.00, 0.50)],
            r"(?:빵야|빵)[!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Ichika", "KR"): (
        _spec(
            "jjajan",
            "짜잔!",
            [_src("KR_CH0071", "CH0071_LogIn_2.ogg", 0.00, 1.40)],
            r"짜자?잔[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "yaho",
            "얏호~",
            [_src("KR_CH0071", "CH0071_Battle_Recovery_1.ogg", 0.00, 1.30)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Ichika", "JP"): (
        _spec(
            "jjajan",
            "じゃじゃーん！",
            [
                _src("JP_CH0071", "CH0071_LogIn_2.ogg", 0.00, 1.25),
                _src("JP_CH0292", "CH0292_Gachaget.ogg", 0.00, 1.52),
            ],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Airi", "KR"): (
        _spec(
            "jjajan",
            "짜잔~",
            [_src("KR_Airi", "Airi_Growup_3.ogg", 0.00, 1.05)],
            r"짜자?잔[~!\-]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ehet",
            "에헷",
            [_src("KR_Airi", "Airi_Relationship_Up_1.ogg", 0.00, 1.05)],
            r"에헷[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Yoshimi", "KR"): (
        _spec(
            "hiing",
            "히잉.",
            [_src("KR_Yoshimi", "Yoshimi_Cafe_Act_2.ogg", 0.00, 0.70)],
            r"히이*잉[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # HYAKKIYAKO ALLIANCE ACADEMY
    # =========================================================================
    ("Izuna", "KR"): (
        _spec(
            "ninnin",
            "닌닌!",
            [
                _src("KR_Izuna", "Izuna_LogIn_1.ogg", 4.82, 5.90),
                _src("KR_CH0179", "CH0179_Formation_Select.ogg", 4.08, 5.30),
            ],
            r"닌[\s,]*닌[~!\-]*",
        ),
        _spec(
            "shashashak",
            "샤샤샥!",
            [
                _src("KR_Izuna", "Izuna_Battle_TacticalAction_1.ogg", 0.00, 0.85),
                _src("KR_CH0179", "CH0179_Battle_TacticalAction_1.ogg", 0.00, 0.98),
            ],
            r"(?:샤샤샥|사사삭)[~!\-]*",
        ),
    ),
    ("Izuna", "JP"): (
        _spec(
            "ninnin",
            "ニンニン！",
            [
                _src("JP_Izuna", "Izuna_LogIn_1.ogg", 5.72, 6.80),
                _src("JP_CH0179", "CH0179_Formation_Select.ogg", 4.20, 5.30),
            ],
            r"(?:ニン|にん)[、,\s]*(?:ニン|にん)[！!〜～~]*",
        ),
        _spec(
            "shashashak",
            "サササッ！",
            [
                _src("JP_Izuna", "Izuna_Battle_TacticalAction_1.ogg", 0.00, 0.80),
                _src("JP_CH0179", "CH0179_Battle_TacticalAction_1.ogg", 0.00, 0.95),
            ],
            r"(?:サササッ|さささっ)[！!〜～~…]*",
        ),
    ),
    ("Michiru", "KR"): (
        _spec(
            "shubaba",
            "슈바바바밧!",
            [_src("KR_CH0113", "CH0113_Battle_TacticalAction_1.ogg", 0.00, 0.90)],
            r"슈바+바*[밧바]*[~!\-]*",
        ),
        _spec(
            "nyahaha",
            "냐하핫!",
            [_src("KR_CH0113", "CH0113_Growup_1.ogg", 9.25, 10.30)],
            r"냐하+[핫하]*[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Michiru", "JP"): (
        _spec(
            "shubaba",
            "シュババババッ！",
            [_src("JP_CH0113", "CH0113_Battle_TacticalAction_1.ogg", 0.00, 1.00)],
            r"(?:シュババ+|しゅばば+)[バッばっ！!〜～~]*",
        ),
    ),
    ("Tsukuyo", "KR"): (
        _spec(
            "shashashak",
            "샤샤샥",
            [_src("KR_CH0114", "CH0114_Battle_TacticalAction_1.ogg", 0.00, 0.95)],
            r"(?:샤샤샥|사사삭)[~!\-…]*",
        ),
    ),
    ("Tsukuyo", "JP"): (
        _spec(
            "shashashak",
            "サササッ",
            [_src("JP_CH0114", "CH0114_Battle_TacticalAction_1.ogg", 0.00, 0.95)],
            r"(?:サササッ|さささっ)[！!〜～~…]*",
        ),
    ),
    ("Wakamo", "KR"): (
        _spec(
            "ufufu",
            "우후후~",
            [
                _src("KR_Wakamo", "Wakamo_Formation_Select.ogg", 0.00, 0.70),
                _src("KR_Wakamo", "Wakamo_EventLobby_3_2.ogg", 0.00, 0.75),
            ],
            r"우후+후*[훗후]*[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Wakamo", "JP"): (
        _spec(
            "ufufu",
            "うふふ～",
            [_src("JP_Wakamo", "Wakamo_EventLobby_3_2.ogg", 0.00, 1.25)],
            r"うふふ+[っッ〜～~！!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Niya", "KR"): (
        _spec(
            "nyahaha",
            "냐하핫~!",
            [
                _src("KR_CH0109", "CH0109_Lobby_5_3.ogg", 3.65, 4.85),
                _src("KR_CH0109", "CH0109_Cafe_monolog_4.ogg", 9.50, 11.20),
            ],
            r"냐하+[핫하]*[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Niya", "JP"): (
        _spec(
            "nyahaha",
            "にゃはっ！",
            [
                _src("JP_CH0109", "CH0109_CommonSkill.ogg", 2.35, 3.30),
                _src("JP_CH0109", "CH0109_Lobby_5_3.ogg", 4.45, 5.00),
            ],
            r"(?:にゃは+|ニャハ+)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Tsubaki", "KR"): (
        _spec(
            "umnya",
            "음냐……",
            [
                _src("KR_CH0255", "CH0255_Lobby_1.ogg", 0.00, 1.65),
                _src("KR_Tsubaki", "Tsubaki_LogIn_2.ogg", 0.00, 1.55),
            ],
            r"(?:음냐|흐냐)[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Chise", "KR"): (
        _spec(
            "bbangya",
            "빵야-",
            [_src("KR_CH0178", "CH0178_ExSkill_Level_1.ogg", 6.20, 8.00)],
            r"빵야[\-~—~〜～!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Shizuko", "KR"): (
        _spec(
            "atsui",
            "더워어어…",
            [_src("KR_CH0180", "CH0180_LogIn_2.ogg", 0.00, 1.90)],
            r"더워어+[….!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "ehet",
            "에헷.",
            [_src("KR_Shizuko", "Shizuko_EventShop_1.ogg", 9.95, 10.90)],
            r"에헷[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Mimori", "KR"): (
        _spec(
            "gomenasobase",
            "평안하신지요, 선생님.",
            [_src("KR_Mimori", "Mimori_Gachaget.ogg", 1.15, 3.35)],
            r"평안하신지요[,\s]*선생님[.!?~]*",
        ),
    ),
    ("Mimori", "JP"): (
        _spec(
            "gomenasobase",
            "ごきげんよう。",
            [_src("JP_Mimori", "Mimori_Gachaget.ogg", 1.30, 3.40)],
            r"ごきげんよう[。！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    ("Pina", "KR"): (
        _spec(
            "gomenasobase",
            "평안하신지요?",
            [_src("KR_Pina", "Pina_Gachaget.ogg", 0.00, 1.65)],
            r"평안하신지요[.!?~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Pina", "JP"): (
        _spec(
            "gomenasobase",
            "ごきげんよう。",
            [
                _src("JP_Pina", "Pina_LogIn_1.ogg", 0.00, 1.18),
                _src("JP_Pina", "Pina_Gachaget.ogg", 0.00, 1.22),
            ],
            r"ごきげんよう[。！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # HIGHLANDER RAILROAD ACADEMY
    # =========================================================================
    ("Nozomi", "KR"): (
        _spec(
            "pahyaha",
            "파햐햐!",
            [
                _src("KR_CH0243", "CH0243_EventLobby_3_3.ogg", 2.58, 3.65),
                _src("KR_CH0243", "CH0243_Formation_Select.ogg", 3.30, 4.43),
                _src("KR_CH0243", "CH0243_EventLogin_1_1.ogg", 0.00, 0.98),
            ],
            r"파햐+[햐햣하]*[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Nozomi", "JP"): (
        _spec(
            "pahyaha",
            "パヒャヒャッ！",
            [
                _src("JP_CH0243", "CH0243_EventShop_Login_2_2.ogg", 2.75, 3.80),
                _src("JP_CH0243", "CH0243_Formation_Select.ogg", 4.44, 5.82),
                _src("JP_CH0243", "CH0243_EventLogin_1_1.ogg", 0.00, 1.02),
            ],
            r"(?:パヒャヒャ|ぱひゃひゃ)[っッ！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hikari", "KR"): (
        _spec(
            "shubaba",
            "슈바바바-",
            [_src("KR_CH0242", "CH0242_ExSkill_1.ogg", 0.00, 1.65)],
            r"슈바+바*[밧바\-~—]*",
        ),
        _spec(
            "v_v",
            "브이브이-",
            [_src("KR_CH0242", "CH0242_Battle_Victory_1.ogg", 1.65, 3.25)],
            r"브[으\-—~〜～]*이[\s,]*브[으\-—~〜～]*이[\-~—~〜～]*",
        ),
        _spec(
            "jjajan",
            "쨔안!",
            [_src("KR_CH0242", "CH0242_Season_Birthday_Player_1.ogg", 5.20, 6.90)],
            r"(?:쨔안|짜잔)[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Hikari", "JP"): (
        _spec(
            "jjajan",
            "じゃーん！",
            [_src("JP_CH0242", "CH0242_Season_Birthday_Player_1.ogg", 4.30, 5.90)],
            r"(?:じゃじゃーん|じゃーん|ジャジャーン)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Aoba", "KR"): (
        _spec(
            "uwaaang",
            "으아아앙~!!",
            [_src("KR_CH0288", "CH0288_ExSkill_2.ogg", 1.65, 3.40)],
            r"으,?아아+앙[~!?]*",
            require_standalone_punct=True,
        ),
    ),
    ("Aoba", "JP"): (
        _spec(
            "uwaaang",
            "うわあああん！！",
            [_src("JP_CH0288", "CH0288_ExSkill_2.ogg", 1.32, 3.40)],
            r"うわああ+ん[！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # WILD HUNT ACADEMY OF ARTS
    # =========================================================================
    ("Kanoe", "KR"): (
        _spec(
            "ihihit",
            "이히힛",
            [
                _src("KR_CH0306", "CH0306_Battle_Buffed_1.ogg", 0.00, 1.15),
                _src("KR_CH0306", "CH0306_Battle_Victory_1.ogg", 0.00, 1.20),
                _src("KR_CH0306", "CH0306_EventMission_2.ogg", 8.10, 9.80),
            ],
            r"(?:이히+힛?|히힛|히히+)[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Kanoe", "JP"): (
        _spec(
            "ihihit",
            "イヒッ",
            [
                _src("JP_CH0306", "CH0306_Battle_Buffed_1.ogg", 0.00, 1.00),
                _src("JP_CH0306", "CH0306_EventMission_2.ogg", 6.70, 8.25),
                _src("JP_CH0306", "CH0306_EventMission_Get_2.ogg", 5.35, 6.66),
            ],
            r"(?:イヒ+ッ?|いひ+っ?)[…！!。]*",
            require_standalone_punct=True,
        ),
    ),
    ("Eri", "KR"): (
        _spec(
            "nyuhuhu",
            "뉴후후!",
            [
                _src("KR_CH0304", "CH0304_Battle_TacticalAction_1.ogg", 0.00, 0.85),
                _src("KR_CH0304", "CH0304_Tactic_Victory_2.ogg", 2.25, 3.30),
            ],
            r"뉴후+후*[훗후]*[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Eri", "JP"): (
        _spec(
            "nyuhuhu",
            "にゅふふ！",
            [
                _src("JP_CH0304", "CH0304_Battle_TacticalAction_1.ogg", 0.00, 0.90),
                _src("JP_CH0304", "CH0304_Season_Birthday_2.ogg", 5.10, 6.40),
            ],
            r"(?:にゅっ?ふっ?ふ|ニュッ?フッ?フ)[っッ！!〜～~。]*",
            require_standalone_punct=True,
        ),
    ),
    ("Fuyu", "KR"): (
        _spec(
            "shh",
            "쉬-잇",
            [_src("KR_CH0318", "CH0318_ExSkill_1.ogg", 0.00, 1.05)],
            r"(?:쉬[\-~—]*잇|쉿)[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Fuyu", "JP"): (
        _spec(
            "shh",
            "しーっ",
            [_src("JP_CH0318", "CH0318_ExSkill_1.ogg", 0.00, 0.85)],
            r"(?:しーっ|シーッ)[。！!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Ritsu", "KR"): (
        _spec(
            "yaho",
            "얏호~",
            [_src("KR_CH0319", "CH0319_LogIn_1.ogg", 0.00, 0.82)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Ritsu", "JP"): (
        _spec(
            "eieio",
            "えいえいおー！",
            [_src("JP_CH0319", "CH0319_ExSkill_Level_2.ogg", 2.40, 3.40)],
            r"(?:えいえいおー|エイエイオー)[！!〜～~]*",
        ),
    ),
    # =========================================================================
    # RED WINTER FEDERAL ACADEMY
    # =========================================================================
    ("Cherino", "KR"): (
        _spec(
            "sukcheong",
            "숙청이다!",
            [_src("KR_Cherino", "Cherino_ExSkill_Level_3.ogg", 1.75, 3.25)],
            r"숙청(?:이다|이야|하라)[!~]*",
            require_standalone_punct=True,
        ),
        _spec(
            "kyahaha",
            "꺄하하하하-",
            [_src("KR_Cherino", "Cherino_MemorialLobby_1.ogg", 0.00, 1.95)],
            r"꺄하+하+[\-~—!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Cherino", "JP"): (
        _spec(
            "sukcheong",
            "粛清だ！",
            [_src("JP_Cherino", "Cherino_ExSkill_Level_3.ogg", 1.55, 3.15)],
            r"粛清だ[！!]*",
            require_standalone_punct=True,
        ),
    ),
    ("Shigure", "KR"): (
        _spec(
            "yaho",
            "야호~",
            [
                _src("KR_Shigure", "Shigure_EventMission_Login_1.ogg", 0.00, 0.88),
                _src("KR_CH0123", "CH0123_Gachaget.ogg", 0.00, 0.85),
            ],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Shigure", "JP"): (
        _spec(
            "yaho",
            "やっほー",
            [_src("JP_Shigure", "Shigure_EventMission_Login_1.ogg", 0.00, 0.72)],
            r"(?:やっほー|ヤッホー)[！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Nodoka", "KR"): (
        _spec(
            "uhehe",
            "으헤, 으헤헤……",
            [_src("KR_CH0165", "CH0165_Lobby_3_1.ogg", 0.00, 2.95)],
            r"(?:으헤|우헤)[,\s]*(?:으헤헤|우헤헤)[….!~]*",
        ),
    ),
    ("Nodoka", "JP"): (
        _spec(
            "uhehe",
            "うへ、うぇへへ……",
            [_src("JP_CH0165", "CH0165_Lobby_3_1.ogg", 0.00, 3.25)],
            r"うへ[、,\s]*うぇ?へへ[…！!〜～~]*",
        ),
    ),
    ("Meru", "KR"): (
        _spec(
            "yaho",
            "야호~!",
            [_src("KR_CH0124", "CH0124_Gachaget.ogg", 0.00, 1.32)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Takane", "KR"): (
        _spec(
            "gomenasobase",
            "평안하셨는지요, 선생님.",
            [_src("KR_CH0229", "CH0229_LogIn_1_1.ogg", 0.00, 1.85)],
            r"평안하셨?는지요[,\s]*선생님[.!?~]*",
        ),
    ),
    ("Takane", "JP"): (
        _spec(
            "gomenasobase",
            "ごきげんよう。",
            [_src("JP_CH0229", "CH0229_Tactic_In_2.ogg", 0.00, 1.02)],
            r"ごきげんよう[。！!？?]*",
            require_standalone_punct=True,
        ),
    ),
    ("Yakumo", "KR"): (
        _spec(
            "muhuhu",
            "음후후~",
            [_src("KR_CH0228", "CH0228_EventShop_Login_2_2.ogg", 0.00, 0.95)],
            r"(?:음후후+|무후후+)[~!\-….]*",
            require_standalone_punct=True,
        ),
    ),
    ("Yakumo", "JP"): (
        _spec(
            "muhuhu",
            "ムフフ",
            [
                _src("JP_CH0228", "CH0228_ExSkill_1.ogg", 3.10, 4.35),
                _src("JP_CH0228", "CH0228_EventShop_Login_2_2.ogg", 0.00, 1.25),
            ],
            r"(?:ムフフ+|むふふ+)[っッ…！!。]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # SHANHAIJING SENIOR SECONDARY SCHOOL
    # =========================================================================
    ("Kokona", "KR"): (
        _spec(
            "hanamaru",
            "참 잘했어요!",
            [_src("KR_CH0137", "CH0137_ExSkill_Level_1.ogg", 0.00, 1.40)],
            r"참\s*잘했어요[!~]*",
        ),
    ),
    ("Kokona", "JP"): (
        _spec(
            "hanamaru",
            "よくできました！",
            [_src("JP_CH0137", "CH0137_ExSkill_Level_1.ogg", 0.00, 1.50)],
            r"よくできました[！!〜～~]*",
        ),
    ),
    ("Shun", "KR"): (
        _spec(
            "iiko",
            "착하다, 착해~",
            [_src("KR_Shun", "Shun_Lobby_4.ogg", 0.00, 1.95)],
            r"착하다[,\s]*착해[~!]*",
        ),
        _spec(
            "hanamaru",
            "모두, 참 잘했어요!",
            [_src("KR_Shun", "Shun_Tactic_Victory_1.ogg", 2.10, 4.65)],
            r"모두[,\s]*참\s*잘했어요[!~]*",
        ),
        _spec(
            "meet",
            "떽",
            [_src("KR_Shun", "Shun_ExSkill_Level_1.ogg", 0.00, 0.65)],
            r"(?:떽|메엣)[~!]*",
            require_standalone_punct=True,
        ),
        _spec(
            "shh",
            "쉿",
            [_src("KR_Shun", "Shun_Season_Xmas.ogg", 0.00, 0.68)],
            r"쉿[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Shun", "JP"): (
        _spec(
            "iiko",
            "いい子、いい子～",
            [_src("JP_Shun", "Shun_Lobby_4.ogg", 0.00, 2.30)],
            r"いい子[、,\s]*いい子[〜～~！!]*",
        ),
        _spec(
            "bbangya",
            "バーン！",
            [_src("JP_Shun", "Shun_ExSkill_Level_3.ogg", 0.00, 1.05)],
            r"(?:バーン|ばーん)[ー〜～~！!]+",
            require_standalone_punct=True,
        ),
    ),
    ("Saya", "KR"): (
        _spec(
            "wahaha",
            "음-하-하-핫!",
            [
                _src("KR_SayaCasual", "SayaCasual_Relationship_Up_2.ogg", 6.90, 9.45),
                _src("KR_SayaCasual", "SayaCasual_Season_Halloween.ogg", 8.90, 11.00),
            ],
            r"음[\-~—]*하[\-~—]*하[\-~—]*핫[!~]*",
        ),
        _spec(
            "uhehe",
            "우헤헤…",
            [_src("KR_SayaCasual", "SayaCasual_Relationship_Up_2.ogg", 0.00, 1.35)],
            r"우헤헤+[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Saya", "JP"): (
        _spec(
            "uhehe",
            "うへへ……",
            [_src("JP_SayaCasual", "SayaCasual_Relationship_Up_2.ogg", 0.00, 1.08)],
            r"うへへ+[…！!〜～~]*",
            require_standalone_punct=True,
        ),
    ),
    # =========================================================================
    # VALKYRIE / SRT / ARIUS / GSC / OTHER
    # =========================================================================
    ("Fubuki", "KR"): (
        _spec(
            "mendokusai",
            "귀찮아…….",
            [_src("KR_CH0141", "CH0141_Formation_In_2.ogg", 0.00, 1.45)],
            r"귀찮아[….!~]*",
            require_standalone_punct=True,
        ),
    ),
    ("Fubuki", "JP"): (
        _spec(
            "mendokusai",
            "めんどくさ……",
            [_src("JP_CH0141", "CH0141_Formation_In_2.ogg", 0.00, 1.35)],
            r"めんどくさ[いー…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Otogi", "KR"): (
        _spec(
            "shh",
            "쉿",
            [_src("KR_CH0174", "CH0174_LogIn_2.ogg", 0.00, 1.02)],
            r"쉿[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Otogi", "JP"): (
        _spec(
            "shh",
            "シーッ",
            [_src("JP_CH0174", "CH0174_LogIn_2.ogg", 0.00, 1.18)],
            r"(?:シーッ|しーっ)[。！!…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Miyako", "KR"): (
        _spec(
            "pyong_pyong",
            "깡총, 깡총",
            [_src("KR_Miyako", "Miyako_Lobby_3.ogg", 0.00, 2.55)],
            r"깡총[,\s]*깡총[….!~]*",
        ),
    ),
    ("Miyako", "JP"): (
        _spec(
            "pyong_pyong",
            "ぴょん、ぴょん",
            [_src("JP_Miyako", "Miyako_Lobby_3.ogg", 0.00, 1.40)],
            r"(?:ぴょん|ピョン)[、,\s]*(?:ぴょん|ピョン)[…！!〜～~]*",
        ),
    ),
    ("Atsuko", "KR"): (
        _spec(
            "cheese",
            "자, 치-즈.",
            [_src("KR_CH0267", "CH0267_ExSkill_Level_2.ogg", 0.00, 2.25)],
            r"자아?[,\s]*치[\-~—]*즈[.!~]*",
        ),
    ),
    ("Atsuko", "JP"): (
        _spec(
            "cheese",
            "はい、チーズ。",
            [_src("JP_CH0267", "CH0267_ExSkill_Level_2.ogg", 0.00, 1.55)],
            r"はい[、,\s]*チーズ[。！!]*",
        ),
    ),
    ("Kurumi", "KR"): (
        _spec(
            "cheese",
            "치즈!",
            [_src("KR_CH0173", "CH0173_ExSkill_1.ogg", 1.40, 2.55)],
            r"(?:자[,\s]*치즈|치즈)[!~]+",
            require_standalone_punct=True,
        ),
    ),
    ("Rabu", "KR"): (
        _spec(
            "yaho",
            "얏호-.",
            [_src("KR_CH0166", "CH0166_LogIn_1_1.ogg", 1.90, 2.95)],
            r"(?:야|얏)호[~!\-]*",
            require_standalone_punct=True,
        ),
    ),
    ("Arona", "KR"): (
        _spec(
            "lullu",
            "흥흥~",
            [_src("KR_Arona", "Arona_Work_Sit_In_1.ogg", 0.00, 1.50)],
            r"(?:흥흥+|룰루랄라|룽룽)[~!\-…]*",
            require_standalone_punct=True,
        ),
    ),
    ("Arona", "JP"): (
        _spec(
            "lullu",
            "ルンルン～",
            [_src("JP_Arona", "Arona_Work_Sit_In_1.ogg", 0.00, 1.50)],
            r"(?:ルンルン|るんるん)[〜～~！!]*",
        ),
    ),
}


def get_signature_reference_sources(
    char_id: str,
    lang: str,
) -> list[tuple[str, str, SignatureClipSource]]:
    """
    Return deduplicated `(clip_key, label, SignatureClipSource)` entries for `(char_id, lang)`
    in catalog priority order, used by `build_fish_reference.py` to guarantee iconic signature
    catchphrases are baked directly into each student's Fish Audio voice clone reference set.
    """
    cid = str(char_id or "").strip()
    nlang = "KR" if str(lang or "").strip().upper() in ("KO", "KR") else "JP"
    specs = CHARACTER_SIGNATURE_SPECS.get((cid, nlang), ())
    if not specs:
        return []
    out: list[tuple[str, str, SignatureClipSource]] = []
    seen: set[tuple[str, str]] = set()
    for sp in specs:
        for src in sp.sources:
            dedup_key = (src.molru_pack.upper(), src.external_file.lower())
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            out.append((sp.clip_key, sp.label, src))
    return out


def get_signature_reference_packs(char_id: str, lang: str) -> list[str]:
    """Return sorted unique `.molru` pack names containing curated signature clips for `(char_id, lang)`."""
    sources = get_signature_reference_sources(char_id, lang)
    return sorted({src.molru_pack for _, _, src in sources})

