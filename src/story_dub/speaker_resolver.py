"""
Blue Archive Scenario Speaker -> Voice Source Resolver
------------------------------------------------------
Resolves any Korean/Japanese scenario speaker name (and favor `student_id`) to:
  1. `source="saved_model"`: Registered Japanese Fish Audio model link (`saved_voices[cid]`),
     including costume-variant fallback to the base student's registered voice and
     alt voice personas (e.g. `Kisaki_Kiki`).
  2. `source="steam_zeroshot"`: Unregistered voiced character whose Steam `VOC_JP` `.molru`
     pack(s) exist locally (works for all configured characters AND any newer Steam
     characters discovered via `CharacterExcel.json` + `schale_kr/jp_students.json`).
  3. `source="none"`: Non-voiced mobs, generic NPCs, narration, or choice menus
     (overlay subtitle shown, TTS skipped).
"""

from __future__ import annotations

import json
import re
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.controller.bridge_directing import extract_model_id
from src.extractor.ba_molru_extractor import discover_steam_blue_archive_dir
from src.extractor.build_fish_reference import build_alt_voice_char_data
from src.utils.app_paths import get_app_root

_COSTUME_PARENS_RE = re.compile(r"\s*[\(（][^\)）]*[\)）]\s*$")
_INNER_PARENS_RE = re.compile(r"[\(（]([^\)）]{1,24})[\)）]")
_SPACE_PUNCT_RE = re.compile(r"[\s·•・\-_'\"<>＜＞]+")
_TRAILING_SPRITE_CODE_RE = re.compile(r"(?:ND|NF)$", re.IGNORECASE)
_TRAILING_HANGUL_N_RE = re.compile(r"(?<=[가-힣])N$")
_SPINE_PREFIX_RE = re.compile(r"^CharacterSpine_(.+)$", re.IGNORECASE)
_SPINE_VARIANT_TAIL_RE = re.compile(
    r"(?:ND|NF|_noweapon|_mask|_robber|_swimsuit|_ridingsuit|_shibaseki|_default)$",
    re.IGNORECASE,
)

# Special characters whose voice tone differs from their base persona (must stay separate)
_DISTINCT_VARIANT_ALIASES: dict[str, str] = {
    "시로코*테러": "Shiroko_Terror",
    "시로코＊테러": "Shiroko_Terror",
    "시로코테러": "Shiroko_Terror",
    "쿠로코": "Shiroko_Terror",
    "シロコ*テラー": "Shiroko_Terror",
    "シロコ＊テラー": "Shiroko_Terror",
    "シロコテラー": "Shiroko_Terror",
    "クロコ": "Shiroko_Terror",
    "슌(어린이)": "Shun_Small",
    "슌(유녀)": "Shun_Small",
    "어린슌": "Shun_Small",
    "꼬마슌": "Shun_Small",
    "슈에링": "Shun_Small",
    "シュエリン": "Shun_Small",
    "シュン(幼女)": "Shun_Small",
    "シュン（幼女）": "Shun_Small",
    "텐도케이": "Kei",
    "케이": "Kei",
    "ケイ": "Kei",
    "key": "Kei",
    "kei": "Kei",
    "아로나": "Arona",
    "アロナ": "Arona",
    "프라나": "Plana",
    "プラナ": "Plana",
    "a.r.o.n.a": "Plana",
    "블랙아로나": "Plana",
    "검은아로나": "Plana",
    "키키": "Kisaki_Kiki",
    "キキ": "Kisaki_Kiki",
    "키사키(키키)": "Kisaki_Kiki",
    "키사키키키": "Kisaki_Kiki",
    "kisakikiki": "Kisaki_Kiki",
    "총학생회장": "GSC_President",
    "連邦生徒会長": "GSC_President",
    "호시노(무장)": "Hoshino",
    "호시노(임전)": "Hoshino",
    "파우스트": "Hifumi",
    "ファウスト": "Hifumi",
    # Railgun collab family-name references used in scenarios
    "미사카": "Misaka_Mikoto",
    "御坂": "Misaka_Mikoto",
    "쇼쿠호": "Shokuhou_Misaki",
    "食蜂": "Shokuhou_Misaki",
    "사텐": "Saten_Ruiko",
    "佐天": "Saten_Ruiko",
}

# Canonical ScenarioCharacterName spine token overrides (case-insensitive normalized key)
_CANONICAL_SPINE_TO_CID: dict[str, str] = {
    "ch0066": "Shun_Small",
    "np0288": "Shun_Small",
    "ch0263": "Shiroko_Terror",
    "ch0199": "Shiroko_Terror",
    "np0125": "Shiroko_Terror",
    "np0232": "Shiroko_Terror",
    "np0035": "Plana",
    "np0040": "GSC_President",
    "np0290": "GSC_President",
    "np0269": "Kei",
    "np0241": "Kei",
    "ch0335": "Kei",
    "ch0258": "Hoshino",
    "ch0241": "Hoshino",
    "np0198": "Hoshino",
    "np0197": "Hoshino",
    "np0196": "Hoshino",
    "np0179": "Hoshino",
    "np0173": "Hoshino",
    "np0167": "Hoshino",
    "np0186": "Hoshino",
    "np0204": "Hoshino",
    "np0267": "Momoi",
    "np0268": "Midori",
    "ch0329": "Megu",
    "ch0355": "Shun",
    "ch0356": "Kisaki",
    "zunko": "Junko",
    "hihumi": "Hifumi",
    "reizyo": "Reijo",
}

_ADULT_SHUN_SPINES: frozenset[str] = frozenset({"shun", "ch0355"})
_REGULAR_SHIROKO_SPINES: frozenset[str] = frozenset(
    {"shiroko", "ch0188", "np0124", "np0172", "np0046", "np0064"}
)

# Known non-voiced speaker labels to skip immediately (NEVER include empty string ""!)
_UNVOICED_SPEAKER_LABELS: frozenset[str] = frozenset(
    {
        "???",
        "？？？",
        "선생님",
        "선생",
        "先生",
        "나레이션",
        "내레이션",
        "ナレーション",
        "학생",
        "학생들",
        "生徒",
        "生徒たち",
        "모브",
        "불량배",
        "불량배들",
        "チンピラ",
        "스케반",
        "スケバン",
        "헬멧단",
        "ヘルメット団",
        "시민",
        "市民",
        "점원",
        "店員",
        "행인",
        "通行人",
        "방송",
        "아나운서",
        "アナウンス",
        "통신",
        "라디오",
        "목소리",
        "声",
        "누군가",
        "誰か",
        "로봇",
        "ロボット",
        "일동",
        "一同",
        "모두",
        "전원",
    }
)

# Leading scenario-script prefixes attached to student names (e.g. "통신아야네", "알바세리카", "복면호시노")
_LEADING_SCENARIO_PREFIXES: tuple[str, ...] = (
    "인형탈을 쓴 ",
    "인형탈 ",
    "통신 ",
    "통신",
    "알바 ",
    "알바",
    "복면 ",
    "복면",
    "무소속 ",
    "무소속",
    "학생회 ",
    "학생회",
)

# Trailing costume / state words used in Blue Archive scenario slot keys
_TRAILING_COSTUME_STATE_WORDS: frozenset[str] = frozenset(
    {
        "수영복", "드레스", "새해", "정월", "바니걸", "바니", "온천", "메이드",
        "체조복", "체육복", "응원단", "캠프", "캠핑", "파자마", "잠옷", "아이돌",
        "밴드", "라이딩", "자전거", "크리스마스", "산타", "할로윈", "사복", "교복",
        "동복", "방한복", "무장", "임전", "비무장", "결전", "가이드", "매지컬",
        "치파오", "기모노", "유카타", "수트", "정장", "위장", "헬멧", "부상",
        "마스크", "스탠딩", "아르바이트", "반짝부", "귀가부", "무녀", "승무원",
        "변장", "과거", "언노운", "실루엣", "물음표", "소속", "무소속", "유치원",
        "중학생", "1학년", "2학년", "학교", "hws", "amas", "프로토", "케이프오프",
        "장식off", "마스크off", "목도리", "off", "드럼통", "배역",
    }
)

_NUMBERED_STATE_TAILS: frozenset[str] = frozenset({"모드", "변장", "황혼"})


@dataclass
class VoiceSpeakerResolution:
    has_voice: bool
    source: str                     # 'saved_model' | 'steam_zeroshot' | 'none'
    char_id: str = ""
    reference_id: str = ""
    display_name_kr: str = ""
    display_name_jp: str = ""
    char_data: dict[str, Any] = field(default_factory=dict)
    molru_packs: tuple[str, ...] = ()
    reason: str = ""


def _xxhash32(data: bytes, seed: int = 0) -> int:
    """Pure-Python XXHash32 (seed=0) matching Blue Archive `ScenarioCharacterNameExcel.character_name`."""
    p1 = 2654435761
    p2 = 2246822519
    p3 = 3266489917
    p4 = 668265263
    p5 = 374761393
    mask = 0xFFFFFFFF

    def _rotl32(x: int, r: int) -> int:
        return ((x << r) | (x >> (32 - r))) & mask

    n = len(data)
    pos = 0
    if n >= 16:
        v1 = (seed + p1 + p2) & mask
        v2 = (seed + p2) & mask
        v3 = seed & mask
        v4 = (seed - p1) & mask
        limit = n - 16
        while pos <= limit:
            k1, k2, k3, k4 = struct.unpack_from("<IIII", data, pos)
            v1 = (_rotl32((v1 + k1 * p2) & mask, 13) * p1) & mask
            v2 = (_rotl32((v2 + k2 * p2) & mask, 13) * p1) & mask
            v3 = (_rotl32((v3 + k3 * p2) & mask, 13) * p1) & mask
            v4 = (_rotl32((v4 + k4 * p2) & mask, 13) * p1) & mask
            pos += 16
        h32 = (_rotl32(v1, 1) + _rotl32(v2, 7) + _rotl32(v3, 12) + _rotl32(v4, 18)) & mask
    else:
        h32 = (seed + p5) & mask

    h32 = (h32 + n) & mask
    while pos + 4 <= n:
        k1 = struct.unpack_from("<I", data, pos)[0]
        h32 = (_rotl32((h32 + k1 * p3) & mask, 17) * p4) & mask
        pos += 4
    while pos < n:
        h32 = (_rotl32((h32 + data[pos] * p5) & mask, 11) * p1) & mask
        pos += 1

    h32 ^= h32 >> 15
    h32 = (h32 * p2) & mask
    h32 ^= h32 >> 13
    h32 = (h32 * p3) & mask
    h32 ^= h32 >> 16
    return h32


def _norm_key(text: str) -> str:
    s = str(text or "").strip().lower()
    s = _SPACE_PUNCT_RE.sub("", s)
    return s


def _extract_spine_token(spine_prefab: str) -> str:
    leaf = str(spine_prefab or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not leaf:
        return ""
    m = _SPINE_PREFIX_RE.match(leaf)
    body = m.group(1) if m else leaf
    # Strip trailing variant qualifiers iteratively (e.g. "CH0179ND" -> "CH0179", "hihumi_robber" -> "hihumi")
    prev = None
    cur = body
    while cur != prev:
        prev = cur
        cur = _SPINE_VARIANT_TAIL_RE.sub("", cur)
    return _norm_key(cur)


def _strip_costume_suffix(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    # Preserve distinct-voice characters like 슌(어린이) / 시로코*테러 / 꼬마 슌 / 블랙 아로나
    if any(tok in s for tok in ("어린이", "유녀", "幼女", "꼬마", "블랙 아로나", "블랙아로나")):
        return s
    if ("테러" in s or "テラー" in s) and ("시로코" in s or "シロコ" in s):
        return "시로코*테러"

    s = _COSTUME_PARENS_RE.sub("", s).strip()
    s = _TRAILING_SPRITE_CODE_RE.sub("", s).strip()
    s = _TRAILING_HANGUL_N_RE.sub("", s).strip()

    # Iteratively strip trailing costume/state tokens (e.g. "호시노 무장 모드 4", "사오리 드레스 비무장")
    parts = s.split()
    while len(parts) >= 2:
        last_raw = parts[-1]
        last_clean = _TRAILING_SPRITE_CODE_RE.sub("", last_raw)
        last_low = last_clean.lower()
        if last_low in _TRAILING_COSTUME_STATE_WORDS:
            parts.pop()
            continue
        if len(parts) >= 3 and last_raw.isdigit() and parts[-2].lower() in _NUMBERED_STATE_TAILS:
            parts.pop()
            parts.pop()
            continue
        break
    s = " ".join(parts).strip()
    s = _TRAILING_SPRITE_CODE_RE.sub("", s).strip()
    s = _TRAILING_HANGUL_N_RE.sub("", s).strip()

    # Strip known leading scenario prefixes (e.g. "통신아야네" -> "아야네", "알바세리카" -> "세리카")
    for pfx in _LEADING_SCENARIO_PREFIXES:
        if s.startswith(pfx) and len(s) > len(pfx):
            rem = s[len(pfx) :].strip()
            if rem:
                s = rem
                break
    return s


def _exact_name_tokens(name_kr: str, name_jp: str) -> set[str]:
    """Build exact normalized full/given/family tokens for safe `favor_student_id` matching."""
    tokens: set[str] = set()
    for raw in (name_kr, name_jp):
        s = str(raw or "").strip()
        if not s:
            continue
        base = _COSTUME_PARENS_RE.sub("", s).strip()
        for cand in (s, base):
            nk = _norm_key(cand)
            if len(nk) >= 2:
                tokens.add(nk)
        for part in base.split():
            pk = _norm_key(part)
            if len(pk) >= 2:
                tokens.add(pk)
    # Katakana tail of JP full name (e.g. "陸八魔アル" -> "アル")
    base_jp = _COSTUME_PARENS_RE.sub("", str(name_jp or "").strip()).strip()
    m_kata = re.search(r"([ァ-ヶー]{2,})$", base_jp)
    if m_kata:
        tokens.add(_norm_key(m_kata.group(1)))
    return tokens


class SpeakerVoiceResolver:
    """
    Maps Blue Archive scenario speakers to registered Fish Audio JP models or
    local Steam `.molru` (`VOC_JP`) voice packs for highest-quality Zero-Shot synthesis.
    """

    def __init__(
        self,
        *,
        saved_voices_getter: Callable[[], dict[str, str]] | None = None,
        characters_dir: Path | None = None,
        gamedata_dir: Path | None = None,
        steam_game_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._saved_voices_getter = saved_voices_getter
        self._characters_dir = characters_dir or (get_app_root() / "config" / "characters")
        self._gamedata_dir = gamedata_dir
        self._steam_game_dir = Path(steam_game_dir) if steam_game_dir else None

        # Lookup tables populated lazily under self._lock
        self._loaded = False
        self._chars_by_id: dict[str, dict[str, Any]] = {}
        self._name_to_cid: dict[str, str] = {}
        self._student_id_to_cid: dict[int, str] = {}
        self._spine_code_to_cid: dict[str, str] = {}
        # Steam VOC_JP packs: normalized token -> actual stem (e.g. "aru" -> "JP_Aru", "ch0240" -> "JP_CH0240")
        self._steam_jp_packs: dict[str, list[str]] = {}
        self._steam_pack_stems: set[str] = set()
        # CharacterExcel & ScenarioCharacterNameExcel tables
        self._sid_to_dev: dict[int, str] = {}
        self._sid_to_sc: dict[int, str] = {}
        self._scn_by_hash: dict[int, tuple[str, str, str, str]] = {}
        # SchaleDB / CharacterExcel fallback metadata for characters not in config/characters/*.json
        self._dynamic_name_to_meta: dict[str, dict[str, Any]] = {}
        self._dynamic_sid_to_meta: dict[int, dict[str, Any]] = {}
        self._resolution_cache: dict[tuple[str, str, int, str], VoiceSpeakerResolution] = {}

    def invalidate_cache(self) -> None:
        with self._lock:
            self._resolution_cache.clear()

    def reload(
        self,
        *,
        gamedata_dir: Path | None = None,
        steam_game_dir: Path | str | None = None,
    ) -> None:
        with self._lock:
            if gamedata_dir is not None:
                self._gamedata_dir = gamedata_dir
            if steam_game_dir is not None:
                self._steam_game_dir = Path(steam_game_dir)
            self._loaded = False
            self._resolution_cache.clear()
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load_voice_change_characters()
            self._scan_steam_jp_molru_packs()
            self._load_gamedata_character_tables()
            self._loaded = True

    def _register_name_alias(self, alias: str, cid: str) -> None:
        k = _norm_key(alias)
        if k and k not in self._name_to_cid:
            self._name_to_cid[k] = cid

    def _register_spine_code(self, code: str, cid: str, *, overwrite: bool = False) -> None:
        k = _norm_key(code)
        if not k or not cid:
            return
        if overwrite or k not in self._spine_code_to_cid:
            self._spine_code_to_cid[k] = cid

    def _load_voice_change_characters(self) -> None:
        self._chars_by_id.clear()
        self._name_to_cid.clear()
        self._student_id_to_cid.clear()
        self._spine_code_to_cid.clear()

        # Priority distinct aliases first
        for alias, cid in _DISTINCT_VARIANT_ALIASES.items():
            self._name_to_cid[_norm_key(alias)] = cid
        for sp_code, cid in _CANONICAL_SPINE_TO_CID.items():
            self._spine_code_to_cid[_norm_key(sp_code)] = cid

        if self._characters_dir.is_dir():
            for fp in sorted(self._characters_dir.glob("*.json")):
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                cid = str(data.get("id") or "").strip()
                if not cid:
                    continue
                self._chars_by_id[cid] = data

                try:
                    sid = int(data.get("character_id") or 0)
                    if sid > 0:
                        self._student_id_to_cid.setdefault(sid, cid)
                except (TypeError, ValueError):
                    pass

                # Register ID, full name, given name (last space token), JP name
                self._register_name_alias(cid, cid)
                name_kr = str(data.get("name_kr") or "").strip()
                name_jp = str(data.get("name_jp") or "").strip()
                if name_kr:
                    self._register_name_alias(name_kr, cid)
                    base_kr = _strip_costume_suffix(name_kr)
                    self._register_name_alias(base_kr, cid)
                    # Register given name (e.g. "리쿠하치마 아루" -> "아루")
                    kr_tokens = base_kr.split()
                    if len(kr_tokens) >= 2:
                        self._register_name_alias(kr_tokens[-1], cid)
                if name_jp:
                    self._register_name_alias(name_jp, cid)
                    base_jp = _strip_costume_suffix(name_jp)
                    self._register_name_alias(base_jp, cid)
                    # Katakana tail of JP full name (e.g. "陸八魔アル" -> "アル")
                    m_kata = re.search(r"([ァ-ヶー]{2,})$", base_jp)
                    if m_kata:
                        self._register_name_alias(m_kata.group(1), cid)

                # Register spine/pack codes -> cid
                self._register_spine_code(cid, cid)
                molru_pfx = str(data.get("molru_prefix") or "").strip()
                if molru_pfx:
                    self._register_spine_code(molru_pfx, cid)
                lvp = data.get("local_voice_packs")
                if isinstance(lvp, dict):
                    for p in lvp.get("jp") or []:
                        code = re.sub(r"^JP_", "", str(p or "").strip(), flags=re.IGNORECASE)
                        if code:
                            self._register_spine_code(code, cid)

                # Also register declared `alt_voice_personas` (e.g. Kisaki -> Kisaki_Kiki)
                alts = data.get("alt_voice_personas")
                if isinstance(alts, dict):
                    for alt_key, spec in alts.items():
                        if not isinstance(spec, dict):
                            continue
                        alt_data = build_alt_voice_char_data(data, str(alt_key))
                        if not alt_data:
                            continue
                        alt_cid = str(alt_data.get("id") or "").strip()
                        if not alt_cid:
                            continue
                        self._chars_by_id[alt_cid] = alt_data
                        self._register_name_alias(alt_cid, alt_cid)
                        for fld in ("name_kr", "name_jp"):
                            val = str(alt_data.get(fld) or "").strip()
                            if val:
                                self._register_name_alias(val, alt_cid)
                        for kw in spec.get("auto_detect_keywords") or []:
                            kws = str(kw or "").strip()
                            if kws:
                                self._register_name_alias(kws, alt_cid)

        # Also pull short names & costume mappings from momotalk_profiles.json
        momo_p = get_app_root() / "config" / "momotalk_profiles.json"
        if momo_p.is_file():
            try:
                raw = json.loads(momo_p.read_text(encoding="utf-8"))
                for ent in raw.get("entries", []):
                    base_cid = str(ent.get("base_cid") or ent.get("entry_id") or "").strip()
                    if base_cid not in self._chars_by_id:
                        continue
                    try:
                        sid = int(ent.get("ba_character_id") or 0)
                        if sid > 0:
                            self._student_id_to_cid.setdefault(sid, base_cid)
                    except (TypeError, ValueError):
                        pass
                    for field_k in ("entry_id", "name_kr", "full_name_kr"):
                        val = str(ent.get(field_k) or "").strip()
                        if val:
                            self._register_name_alias(val, base_cid)
                            self._register_name_alias(_strip_costume_suffix(val), base_cid)
            except Exception:
                pass

    def _scan_steam_jp_molru_packs(self) -> None:
        self._steam_jp_packs.clear()
        self._steam_pack_stems.clear()
        if self._steam_game_dir is not None:
            gdir = self._steam_game_dir if self._steam_game_dir.is_dir() else None
        else:
            gdir = discover_steam_blue_archive_dir()
        if gdir is None:
            return
        res_root = gdir / "BlueArchive_Data" / "StreamingAssets" / "PUB" / "Resource"
        if not res_root.is_dir():
            return
        for sub in ("GameData", "Preload"):
            voc_dir = res_root / sub / "MediaResources" / "Audio" / "VOC_JP"
            if not voc_dir.is_dir():
                continue
            try:
                for fp in voc_dir.glob("JP_*.molru"):
                    stem = fp.stem  # e.g. JP_Aru, JP_AruNewyear, JP_CH0240
                    self._steam_pack_stems.add(stem)
                    body = stem[3:]  # strip "JP_"
                    key = _norm_key(body)
                    self._steam_jp_packs.setdefault(key, [])
                    if stem not in self._steam_jp_packs[key]:
                        self._steam_jp_packs[key].append(stem)
            except OSError:
                continue

    def _load_gamedata_character_tables(self) -> None:
        self._dynamic_name_to_meta.clear()
        self._dynamic_sid_to_meta.clear()
        self._sid_to_dev.clear()
        self._sid_to_sc.clear()
        self._scn_by_hash.clear()
        gd = self._gamedata_dir
        if gd is None or not gd.is_dir():
            return

        # 1. Map character_id -> dev_name & scenario_character from CharacterExcel.json
        ce_p = gd / "CharacterExcel.json"
        if ce_p.is_file():
            try:
                for row in json.loads(ce_p.read_text(encoding="utf-8")).get("data_list", []):
                    sid = int(row.get("id") or 0)
                    dev = str(row.get("dev_name") or "").strip()
                    sc = str(row.get("scenario_character") or "").strip()
                    if sid > 0 and dev:
                        dev_clean = re.sub(r"_default$", "", dev, flags=re.IGNORECASE)
                        self._sid_to_dev[sid] = dev_clean
                    if sid > 0 and sc:
                        self._sid_to_sc[sid] = sc
            except Exception:
                pass

        # 2. Load ScenarioCharacterNameExcel.json (XXHash32 lookup for all internal script_kr slot keys)
        scn_p = gd / "ScenarioCharacterNameExcel.json"
        if scn_p.is_file():
            try:
                for row in json.loads(scn_p.read_text(encoding="utf-8")).get("data_list", []):
                    h_raw = row.get("character_name")
                    if h_raw is None:
                        continue
                    try:
                        h_int = int(h_raw)
                    except (TypeError, ValueError):
                        continue
                    n_kr = str(row.get("name_kr") or "").strip()
                    n_jp = str(row.get("name_jp") or "").strip()
                    n_en = str(row.get("name_en") or "").strip()
                    spine = str(row.get("spine_prefab_name") or "").strip()
                    self._scn_by_hash[h_int] = (n_kr, n_jp, n_en, spine)
            except Exception:
                pass

        # 3. Load SchaleDB KR/JP student tables
        sk_p = gd / "schale_kr_students.json"
        sj_p = gd / "schale_jp_students.json"
        if not (sk_p.is_file() and sj_p.is_file()):
            # Still register spine mappings for known CharacterExcel IDs even if schale files are absent
            for sid, cid in list(self._student_id_to_cid.items()):
                if sid in self._sid_to_dev:
                    self._register_spine_code(self._sid_to_dev[sid], cid)
                if sid in self._sid_to_sc:
                    self._register_spine_code(self._sid_to_sc[sid], cid)
            return
        try:
            sk = json.loads(sk_p.read_text(encoding="utf-8"))
            sj = json.loads(sj_p.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(sk, dict) or not isinstance(sj, dict):
            return

        # Group all costume packs by base student name so unregistered students also get full pack sets
        base_name_packs: dict[str, list[str]] = {}
        stu_records: list[dict[str, Any]] = []
        for sid_str, kr_obj in sk.items():
            jp_obj = sj.get(sid_str)
            if not isinstance(kr_obj, dict) or not isinstance(jp_obj, dict):
                continue
            try:
                sid = int(sid_str)
            except ValueError:
                continue
            name_kr = str(kr_obj.get("Name") or "").strip()
            name_jp = str(jp_obj.get("Name") or "").strip()
            dev_name = str(kr_obj.get("DevName") or self._sid_to_dev.get(sid) or "").strip()
            dev_clean = re.sub(r"_default$", "", dev_name, flags=re.IGNORECASE)
            base_kr = _strip_costume_suffix(name_kr)
            base_jp = _strip_costume_suffix(name_jp)

            # Find matching Steam JP_*.molru pack(s) for this student
            packs: list[str] = []
            for cand_tok in (
                dev_clean,
                re.sub(r"_\d+$", "", dev_clean),
                self._sid_to_dev.get(sid, ""),
                self._sid_to_sc.get(sid, ""),
                str(kr_obj.get("PathName") or ""),
            ):
                nk = _norm_key(cand_tok)
                if nk in self._steam_jp_packs:
                    for st in self._steam_jp_packs[nk]:
                        if st not in packs:
                            packs.append(st)
            if dev_clean and f"JP_{dev_clean}" in self._steam_pack_stems and f"JP_{dev_clean}" not in packs:
                packs.append(f"JP_{dev_clean}")

            for p in packs:
                base_name_packs.setdefault(_norm_key(base_kr), [])
                if p not in base_name_packs[_norm_key(base_kr)]:
                    base_name_packs[_norm_key(base_kr)].append(p)

            stu_records.append(
                {
                    "student_id": sid,
                    "name_kr": name_kr,
                    "base_kr": base_kr,
                    "name_jp": name_jp,
                    "base_jp": base_jp,
                    "dev_name": dev_clean,
                    "packs": packs,
                }
            )

        for rec in stu_records:
            sid = rec["student_id"]
            bkey = _norm_key(rec["base_kr"])
            # Link costume student_id to base voice_change char_id if known
            base_cid = (
                self._name_to_cid.get(_norm_key(rec["name_kr"]))
                or self._name_to_cid.get(bkey)
                or self._name_to_cid.get(_norm_key(rec["base_jp"]))
            )
            if base_cid and sid not in self._student_id_to_cid:
                self._student_id_to_cid[sid] = base_cid
            eff_cid = self._student_id_to_cid.get(sid) or base_cid
            if eff_cid:
                for sp_cand in (
                    rec["dev_name"],
                    re.sub(r"_\d+$", "", rec["dev_name"]),
                    self._sid_to_dev.get(sid, ""),
                    self._sid_to_sc.get(sid, ""),
                ):
                    if sp_cand:
                        self._register_spine_code(sp_cand, eff_cid)

            merged_packs = list(dict.fromkeys(rec["packs"] + base_name_packs.get(bkey, [])))
            meta = {
                "student_id": sid,
                "name_kr": rec["name_kr"],
                "name_jp": rec["name_jp"],
                "dev_name": rec["dev_name"],
                "packs": merged_packs,
            }
            self._dynamic_sid_to_meta[sid] = meta
            for alias in (rec["name_kr"], rec["base_kr"], rec["name_jp"], rec["base_jp"]):
                ak = _norm_key(alias)
                if ak and ak not in self._dynamic_name_to_meta:
                    self._dynamic_name_to_meta[ak] = meta

    def _get_saved_voices_jp(self) -> dict[str, str]:
        if self._saved_voices_getter is None:
            return {}
        try:
            raw = self._saved_voices_getter()
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _packs_for_char_data(self, char_data: dict[str, Any]) -> tuple[str, ...]:
        if not self._steam_pack_stems:
            return ()
        packs: list[str] = []

        def _add_pack(stem: str) -> None:
            ps = str(stem or "").strip()
            if not ps:
                return
            if ps in self._steam_pack_stems:
                if ps not in packs:
                    packs.append(ps)
                return
            # Case-insensitive fallback (e.g. "JP_Erika" vs actual "JP_erika")
            body = re.sub(r"^JP_", "", ps, flags=re.IGNORECASE)
            for actual in self._steam_jp_packs.get(_norm_key(body), ()):
                if actual not in packs:
                    packs.append(actual)

        lvp = char_data.get("local_voice_packs")
        if isinstance(lvp, dict):
            for p in lvp.get("jp") or []:
                _add_pack(str(p or ""))

        cand_tokens: list[str] = []
        pfx = str(char_data.get("molru_prefix") or "").strip()
        if pfx:
            cand_tokens.append(pfx)
        cid = str(char_data.get("id") or "").strip()
        is_alt_persona = bool(char_data.get("alt_voice_key"))
        if cid and not is_alt_persona:
            cand_tokens.append(cid)

        try:
            sid = int(char_data.get("character_id") or 0)
        except (TypeError, ValueError):
            sid = 0
        if sid > 0 and not is_alt_persona:
            if sid in self._sid_to_dev:
                cand_tokens.append(self._sid_to_dev[sid])
            if sid in self._sid_to_sc:
                cand_tokens.append(self._sid_to_sc[sid])

        for tok in cand_tokens:
            nk = _norm_key(tok)
            for ps in self._steam_jp_packs.get(nk, ()):
                if ps not in packs:
                    packs.append(ps)
            _add_pack(f"JP_{tok}")

        if sid > 0 and not is_alt_persona and not packs:
            dyn_m = self._dynamic_sid_to_meta.get(sid)
            if isinstance(dyn_m, dict):
                for ps in dyn_m.get("packs") or ():
                    _add_pack(str(ps))

        return tuple(packs)

    def _lookup_scn(self, *candidates: str) -> tuple[str, str, str, str]:
        if not self._scn_by_hash:
            return ("", "", "", "")
        for cand in candidates:
            s = str(cand or "").strip()
            if not s:
                continue
            row = self._scn_by_hash.get(_xxhash32(s.encode("utf-8")))
            if row is not None:
                return row
        return ("", "", "", "")

    def _detect_distinct_variant_cid(
        self,
        *,
        spk_raw: str,
        spk_kr: str,
        spk_jp: str,
        scn_kr: str,
        scn_jp: str,
        spine_tok: str,
    ) -> str:
        raw_blob = f"{spk_raw} {spk_kr} {spk_jp}"
        # 1. Shun_Small vs adult Shun
        if (
            spine_tok in ("ch0066", "np0288")
            or any(t in raw_blob for t in ("슈에링", "シュエリン", "꼬마 슌", "꼬마슌", "어린 슌", "어린슌", "幼女"))
            or (("슌" in raw_blob or "シュン" in raw_blob) and any(t in raw_blob for t in ("어린이", "유녀", "유치원")))
        ):
            return "Shun_Small"

        # 2. Shiroko_Terror vs regular Shiroko
        if (
            spine_tok in ("ch0263", "ch0199", "np0125", "np0232")
            or any(t in raw_blob for t in ("쿠로코", "クロコ"))
            or (("시로코" in raw_blob or "シロコ" in raw_blob) and ("테러" in raw_blob or "テラー" in raw_blob))
        ):
            return "Shiroko_Terror"

        # 3. Plana (including Vol. F "블랙 아로나" / "A.R.O.N.A")
        if (
            spine_tok == "np0035"
            or scn_kr.lower() == "a.r.o.n.a"
            or spk_kr.lower() == "a.r.o.n.a"
            or "블랙 아로나" in raw_blob
            or "블랙아로나" in raw_blob
            or "검은 아로나" in raw_blob
        ):
            return "Plana"

        # 4. Kisaki_Kiki ("키키" / "키키 수영복" / "キキ")
        if (
            scn_kr == "키키"
            or scn_jp == "キキ"
            or _norm_key(spk_kr) in ("키키", "키키수영복", "키사키(키키)", "키사키키키", "kisakikiki")
            or _norm_key(spk_jp) == "キキ"
        ):
            return "Kisaki_Kiki"

        # 5. Kei ("<Key>", "Key", "케이", "ケイ" — must precede spine fallback because Vol.2 <Key> uses Aris spine!)
        if (
            scn_kr in ("케이", "Key", "<Key>")
            or scn_jp in ("ケイ", "Key", "<Key>")
            or _norm_key(spk_kr) in ("케이", "텐도케이", "key", "kei")
            or _norm_key(spk_jp) in ("ケイ", "key", "kei")
            or _norm_key(spk_raw) in ("케이", "텐도케이", "key", "kei")
        ):
            return "Kei"

        return ""

    def _refresh_cached_saved_voice(
        self,
        cached: VoiceSpeakerResolution,
        saved_jp: dict[str, str],
    ) -> VoiceSpeakerResolution:
        if not cached.char_id:
            return cached
        mid = extract_model_id(str(saved_jp.get(cached.char_id) or ""))
        if mid:
            if cached.source != "saved_model" or cached.reference_id != mid:
                return VoiceSpeakerResolution(
                    has_voice=True,
                    source="saved_model",
                    char_id=cached.char_id,
                    reference_id=mid,
                    display_name_kr=cached.display_name_kr,
                    display_name_jp=cached.display_name_jp,
                    char_data=cached.char_data,
                    molru_packs=cached.molru_packs,
                    reason="saved_model_updated",
                )
            return cached

        # Saved model link was REMOVED at runtime -> downgrade cleanly to steam_zeroshot or none!
        if cached.source == "saved_model":
            if cached.molru_packs:
                return VoiceSpeakerResolution(
                    has_voice=True,
                    source="steam_zeroshot",
                    char_id=cached.char_id,
                    reference_id="",
                    display_name_kr=cached.display_name_kr,
                    display_name_jp=cached.display_name_jp,
                    char_data=cached.char_data,
                    molru_packs=cached.molru_packs,
                    reason="saved_model_removed_fallback_zeroshot",
                )
            # Check parent_char_id fallback for alt personas (e.g. Kisaki_Kiki -> Kisaki)
            parent_cid = str((cached.char_data or {}).get("parent_char_id") or "").strip()
            if parent_cid and parent_cid in self._chars_by_id:
                parent_mid = extract_model_id(str(saved_jp.get(parent_cid) or ""))
                if parent_mid:
                    return VoiceSpeakerResolution(
                        has_voice=True,
                        source="saved_model",
                        char_id=parent_cid,
                        reference_id=parent_mid,
                        display_name_kr=cached.display_name_kr,
                        display_name_jp=cached.display_name_jp,
                        char_data=self._chars_by_id[parent_cid],
                        molru_packs=self._packs_for_char_data(self._chars_by_id[parent_cid]),
                        reason="parent_registered_jp_model",
                    )
            return VoiceSpeakerResolution(
                has_voice=False,
                source="none",
                char_id=cached.char_id,
                reference_id="",
                display_name_kr=cached.display_name_kr,
                display_name_jp=cached.display_name_jp,
                char_data=cached.char_data,
                molru_packs=(),
                reason="saved_model_removed",
            )
        return cached

    def resolve(
        self,
        speaker_kr: str,
        *,
        speaker_jp: str = "",
        favor_student_id: int = 0,
        speaker_raw: str = "",
    ) -> VoiceSpeakerResolution:
        """Resolve a scenario speaker to a saved Fish Audio JP model or Steam Zero-Shot pack."""
        spk_kr = str(speaker_kr or "").strip()
        spk_jp = str(speaker_jp or "").strip()
        spk_raw = str(speaker_raw or "").strip()
        sid = int(favor_student_id or 0)

        if not spk_kr and not spk_jp and not spk_raw:
            return VoiceSpeakerResolution(has_voice=False, source="none", reason="empty_speaker")

        # Read user's live saved voices BEFORE acquiring self._lock to avoid lock-order issues
        saved_jp = self._get_saved_voices_jp()

        with self._lock:
            self._ensure_loaded()
            cache_key = (spk_kr, spk_jp, sid, spk_raw)
            cached = self._resolution_cache.get(cache_key)
            if cached is not None:
                if cached.reason.startswith("parent_") or (
                    cached.source == "none" and bool((cached.char_data or {}).get("parent_char_id"))
                ):
                    res = self._resolve_uncached_locked(spk_kr, spk_jp, sid, spk_raw, saved_jp)
                    self._resolution_cache[cache_key] = res
                    return res
                refreshed = self._refresh_cached_saved_voice(cached, saved_jp)
                if refreshed is not cached:
                    self._resolution_cache[cache_key] = refreshed
                return refreshed

            res = self._resolve_uncached_locked(spk_kr, spk_jp, sid, spk_raw, saved_jp)
            if len(self._resolution_cache) >= 1024:
                self._resolution_cache.clear()
            self._resolution_cache[cache_key] = res
            return res

    def _build_char_resolution(
        self,
        cid: str,
        cdata: dict[str, Any],
        saved_jp: dict[str, str],
        disp_kr: str,
        disp_jp: str,
        *,
        reason_saved: str = "registered_jp_model",
        reason_zs: str = "unregistered_steam_molru",
        reason_none: str = "no_model_and_no_steam_pack",
    ) -> VoiceSpeakerResolution:
        ref_id = extract_model_id(str(saved_jp.get(cid) or ""))
        packs = self._packs_for_char_data(cdata)
        out_kr = disp_kr or str(cdata.get("name_kr") or cid)
        out_jp = disp_jp or str(cdata.get("name_jp") or cid)
        if ref_id:
            return VoiceSpeakerResolution(
                has_voice=True,
                source="saved_model",
                char_id=cid,
                reference_id=ref_id,
                display_name_kr=out_kr,
                display_name_jp=out_jp,
                char_data=cdata,
                molru_packs=packs,
                reason=reason_saved,
            )
        if packs:
            return VoiceSpeakerResolution(
                has_voice=True,
                source="steam_zeroshot",
                char_id=cid,
                reference_id="",
                display_name_kr=out_kr,
                display_name_jp=out_jp,
                char_data=cdata,
                molru_packs=packs,
                reason=reason_zs,
            )
        # Alt voice persona fallback to parent character (e.g. Kisaki_Kiki -> Kisaki if Kiki has no link/pack)
        parent_cid = str(cdata.get("parent_char_id") or "").strip()
        if parent_cid and parent_cid in self._chars_by_id and parent_cid != cid:
            return self._build_char_resolution(
                parent_cid,
                self._chars_by_id[parent_cid],
                saved_jp,
                out_kr,
                out_jp,
                reason_saved="parent_registered_jp_model",
                reason_zs="parent_steam_molru",
                reason_none="parent_no_model_and_no_steam_pack",
            )
        return VoiceSpeakerResolution(
            has_voice=False,
            source="none",
            char_id=cid,
            display_name_kr=out_kr,
            display_name_jp=out_jp,
            char_data=cdata,
            reason=reason_none,
        )

    def _resolve_uncached_locked(
        self,
        spk_kr: str,
        spk_jp: str,
        favor_student_id: int,
        spk_raw: str,
        saved_jp: dict[str, str],
    ) -> VoiceSpeakerResolution:
        # 0. Exact XXHash32 lookup into ScenarioCharacterNameExcel (if gamedata loaded)
        raw_scn = self._lookup_scn(spk_raw) if spk_raw else ("", "", "", "")
        raw_spine_tok = _extract_spine_token(raw_scn[3]) if raw_scn[3] else ""
        scn_kr, scn_jp, scn_en, scn_spine = raw_scn if any(raw_scn) else self._lookup_scn(spk_kr)
        spine_tok = _extract_spine_token(scn_spine)
        spine_cid = self._spine_code_to_cid.get(spine_tok, "") if spine_tok else ""

        # Compute clean display names (preferring official SCN names over raw internal sprite tags)
        disp_kr = scn_kr if (scn_kr and scn_kr not in ("???", "？？？")) else spk_kr
        if scn_jp and scn_jp not in ("???", "？？？"):
            disp_jp = scn_jp
        elif spk_jp and spk_jp != spk_kr:
            disp_jp = spk_jp
        else:
            disp_jp = spk_jp

        # Multi-speaker unison labels (e.g. "모모이&미도리", "아인&소프&오르", "C&C부원") -> skip
        if any(sep in (disp_kr or spk_kr) for sep in ("&", "＆")):
            return VoiceSpeakerResolution(
                has_voice=False,
                source="none",
                display_name_kr=disp_kr or spk_kr,
                display_name_jp=disp_jp or spk_jp,
                reason="multi_speaker_label",
            )

        # Unvoiced generic label guard (NEVER skips if a known playable spine identifies a disguised/silhouette student!)
        check_labels = [x for x in (spk_kr, spk_jp, scn_kr, scn_jp) if x]
        if not spine_cid and any(lbl in _UNVOICED_SPEAKER_LABELS for lbl in check_labels):
            return VoiceSpeakerResolution(
                has_voice=False,
                source="none",
                display_name_kr=disp_kr or spk_kr,
                display_name_jp=disp_jp or spk_jp,
                reason="unvoiced_label",
            )

        # 1. Check distinct-voice personas FIRST (Shun_Small, Shiroko_Terror, Plana, Kisaki_Kiki, Kei)
        cid = self._detect_distinct_variant_cid(
            spk_raw=spk_raw,
            spk_kr=spk_kr,
            spk_jp=spk_jp,
            scn_kr=scn_kr,
            scn_jp=scn_jp,
            spine_tok=spine_tok,
        )

        # Build prioritized lookup keys
        raw_candidates: list[str] = []
        for s in (scn_kr, scn_jp, scn_en, spk_kr, spk_jp, spk_raw):
            if s and s not in raw_candidates:
                raw_candidates.append(s)
            stripped = _strip_costume_suffix(s) if s else ""
            if stripped and stripped not in raw_candidates:
                raw_candidates.append(stripped)
            # Handle Japanese/Korean parenthesized wearer names like "着ぐるみ（ユズ）" / "ペロロの着ぐるみ（ノドカ）"
            if s:
                m_in = _INNER_PARENS_RE.search(s)
                if m_in:
                    inner = m_in.group(1).strip()
                    if inner and inner not in raw_candidates:
                        raw_candidates.append(inner)

        lookup_keys: list[str] = []
        for c in raw_candidates:
            if c in _UNVOICED_SPEAKER_LABELS:
                continue
            nk = _norm_key(c)
            if nk and nk not in lookup_keys:
                lookup_keys.append(nk)

        # 2. Try matching a known voice_change character ID
        if not cid:
            for k in lookup_keys:
                if k in self._name_to_cid:
                    cid = self._name_to_cid[k]
                    break

        # 3. Disambiguate Shun vs Shun_Small and Shiroko vs Shiroko_Terror inside their favor stories
        if cid == "Shun" and favor_student_id > 0:
            if (
                self._student_id_to_cid.get(favor_student_id) == "Shun_Small"
                and raw_spine_tok not in _ADULT_SHUN_SPINES
            ):
                cid = "Shun_Small"
        elif cid == "Shiroko" and favor_student_id > 0:
            if (
                self._student_id_to_cid.get(favor_student_id) == "Shiroko_Terror"
                and raw_spine_tok not in _REGULAR_SHIROKO_SPINES
            ):
                cid = "Shiroko_Terror"

        # 4. Spine-based identity recovery for disguised/silhouette/unknown playable students
        # (e.g. "세이아 수영복 언노운" -> Seia, "노점 아르바이트 학생" (CH0172) -> Niko, "차가워보이는 소녀 무소속ND" -> Nagusa)
        if not cid and spine_cid:
            cid = spine_cid

        # 5. Safe exact-token `favor_student_id` fallback (NEVER unanchored substring `in`!)
        if not cid and favor_student_id > 0:
            stu_cid = self._student_id_to_cid.get(favor_student_id)
            if stu_cid and stu_cid in self._chars_by_id:
                cdata_cand = self._chars_by_id[stu_cid]
                exact_toks = _exact_name_tokens(
                    str(cdata_cand.get("name_kr") or ""),
                    str(cdata_cand.get("name_jp") or ""),
                )
                if any(k in exact_toks for k in lookup_keys):
                    cid = stu_cid

        if cid and cid in self._chars_by_id:
            cdata = self._chars_by_id[cid]
            # If disp_jp still looks like an untranslated raw KR sprite key, fall back to character's canonical JP name
            final_jp = disp_jp
            if not final_jp or (final_jp == spk_kr and re.search(r"[가-힣]", final_jp)):
                final_jp = str(cdata.get("name_jp") or cid)
            return self._build_char_resolution(cid, cdata, saved_jp, disp_kr, final_jp)

        # 6. Dynamic lookup for newer Steam students / voiced NPCs not yet in config/characters/*.json
        dyn_meta: dict[str, Any] | None = None
        for k in lookup_keys:
            if k in self._dynamic_name_to_meta:
                dyn_meta = self._dynamic_name_to_meta[k]
                break
        if dyn_meta is None and favor_student_id > 0 and favor_student_id in self._dynamic_sid_to_meta:
            cand_m = self._dynamic_sid_to_meta[favor_student_id]
            exact_toks = _exact_name_tokens(
                str(cand_m.get("name_kr") or ""),
                str(cand_m.get("name_jp") or ""),
            )
            if any(k in exact_toks for k in lookup_keys):
                dyn_meta = cand_m

        if dyn_meta is not None:
            dev = str(dyn_meta.get("dev_name") or f"Stu_{dyn_meta.get('student_id', 0)}")
            safe_cid = re.sub(r"[^A-Za-z0-9_]", "_", dev).strip("_") or "Unknown"
            packs = tuple(p for p in (dyn_meta.get("packs") or ()) if p in self._steam_pack_stems)
            ref_id = extract_model_id(str(saved_jp.get(safe_cid) or ""))
            dyn_char_data: dict[str, Any] = {
                "id": safe_cid,
                "character_id": int(dyn_meta.get("student_id") or 0),
                "name_kr": str(dyn_meta.get("name_kr") or disp_kr or spk_kr),
                "name_jp": str(dyn_meta.get("name_jp") or disp_jp or spk_jp),
                "molru_prefix": dev,
                "local_voice_packs": {"jp": list(packs), "kr": []},
                "persona": {
                    "voice_acting_profile": {
                        "archetype": "balanced_natural",
                        "base_temperature": 0.72,
                        "top_p": 0.80,
                        "repetition_penalty": 1.12,
                    },
                },
            }
            out_kr = disp_kr or dyn_char_data["name_kr"]
            out_jp = disp_jp if (disp_jp and not re.search(r"[가-힣]", disp_jp)) else dyn_char_data["name_jp"]
            if ref_id:
                return VoiceSpeakerResolution(
                    has_voice=True,
                    source="saved_model",
                    char_id=safe_cid,
                    reference_id=ref_id,
                    display_name_kr=out_kr,
                    display_name_jp=out_jp,
                    char_data=dyn_char_data,
                    molru_packs=packs,
                    reason="dynamic_registered_model",
                )
            if packs:
                return VoiceSpeakerResolution(
                    has_voice=True,
                    source="steam_zeroshot",
                    char_id=safe_cid,
                    reference_id="",
                    display_name_kr=out_kr,
                    display_name_jp=out_jp,
                    char_data=dyn_char_data,
                    molru_packs=packs,
                    reason="dynamic_steam_molru",
                )

        # 7. Direct NPC Steam pack fallback (e.g. Rin, Momoka, Sora, Ayumu, Aoi)
        npc_kr_to_pack: dict[str, tuple[str, tuple[str, ...]]] = {
            "린": ("Rin", ("JP_Rin", "JP_NP0097")),
            "나나가미린": ("Rin", ("JP_Rin", "JP_NP0097")),
            "リン": ("Rin", ("JP_Rin", "JP_NP0097")),
            "모모카": ("Momoka", ("JP_Momoka", "JP_NP0098")),
            "유라기모모카": ("Momoka", ("JP_Momoka", "JP_NP0098")),
            "モモカ": ("Momoka", ("JP_Momoka", "JP_NP0098")),
            "소라": ("Sora", ("JP_Sora",)),
            "ソラ": ("Sora", ("JP_Sora",)),
            "아유무": ("Ayumu", ("JP_Ayumu", "JP_NP0013", "JP_NP0099")),
            "アユム": ("Ayumu", ("JP_Ayumu", "JP_NP0013", "JP_NP0099")),
            "아오이": ("Aoi", ("JP_Aoi", "JP_NP0032")),
            "アオイ": ("Aoi", ("JP_Aoi", "JP_NP0032")),
        }
        for k in lookup_keys:
            if k in npc_kr_to_pack:
                npc_id, pack_cands = npc_kr_to_pack[k]
                ref_id = extract_model_id(str(saved_jp.get(npc_id) or ""))
                found_packs = tuple(p for p in pack_cands if p in self._steam_pack_stems)
                if ref_id or found_packs:
                    npc_data = self._chars_by_id.get(npc_id) or {
                        "id": npc_id,
                        "name_kr": disp_kr or spk_kr,
                        "name_jp": disp_jp or spk_jp,
                        "molru_prefix": npc_id,
                        "local_voice_packs": {"jp": list(found_packs), "kr": []},
                        "persona": {
                            "voice_acting_profile": {"archetype": "balanced_natural"},
                        },
                    }
                    return VoiceSpeakerResolution(
                        has_voice=True,
                        source="saved_model" if ref_id else "steam_zeroshot",
                        char_id=npc_id,
                        reference_id=ref_id,
                        display_name_kr=disp_kr or spk_kr,
                        display_name_jp=disp_jp or spk_jp,
                        char_data=npc_data,
                        molru_packs=found_packs,
                        reason="npc_voice_match",
                    )

        return VoiceSpeakerResolution(
            has_voice=False,
            source="none",
            display_name_kr=disp_kr or spk_kr,
            display_name_jp=disp_jp or spk_jp,
            reason="unvoiced_character",
        )
