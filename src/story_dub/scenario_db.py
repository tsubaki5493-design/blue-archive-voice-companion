r"""
Blue Archive Authentic Japanese Scenario Database & Fast Korean-OCR Matcher
---------------------------------------------------------------------------
Builds and queries a lightweight SQLite index under:
  %LOCALAPPDATA%\VoiceCompanionData\cache\story_dub\scenarios_v4.sqlite3

Data sources (strictly read-only; never touches Steam game files):
  1. Auto-discovered local gamedata + gamedata_jp (e.g. app-managed copy under
     %LOCALAPPDATA%\VoiceCompanionData\story_gamedata or BA_STORY_GAMEDATA_DIR)
  2. Automatic / one-click online refresh from `arisu-archive/bluearchive-data`
     (`global` + `japan` branches) + SchaleDB student name tables.

Key guarantees:
  - Always prefers genuine Japanese-server original text (`gamedata_jp`) over
    global-branch `text_jp`, falling back cleanly only for rows absent in JP.
  - Parses multi-line Blue Archive `script_kr` blocks accurately (slot dialogue,
    out-of-frame `#na;speaker;text`, narration `#na;text`, choice menus `[s1]...`,
    expression codes, and emote/animation cues like `#3;em;[///]`, `#3;shake`).
  - Sub-10ms fuzzy n-gram matching from live Korean OCR text + ultra-fast
    sequential/prefix lock-on inside the active episode.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sqlite3
import struct
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from src.story_dub.furigana_engine import clean_ba_jp_text, clean_jp_for_tts
from src.utils.app_paths import get_app_root, get_cache_dir, get_user_data_dir

SCHEMA_VERSION = 4
REPO_DATA = "arisu-archive/bluearchive-data"

_SLOT_DIALOGUE_RE = re.compile(r"^([1-5]);([^;\n]+);([^;\n]*);(.+)$")
_SLOT_3PART_RE = re.compile(r"^([1-5]);([^;\n]+);(.+)$")
_SLOT_EXPR_ONLY_RE = re.compile(r"^(?:S\d+_)?\d{1,3}$", re.IGNORECASE)
_SLOT_EXPR_PREFIX_RE = re.compile(r"^((?:S\d+_)?\d{2,3})([^\d\s].+|…….+)$", re.IGNORECASE)
_SLOT_SPK_TRAILING_EXPR_RE = re.compile(r"^(.+?[가-힣A-Za-z\)])(\d{2})$")
_NA_SPEAKER_RE = re.compile(r"^#na;([^;\n]{1,32});(.+)$", re.IGNORECASE)
_NA_PLAIN_RE = re.compile(r"^#na;(.+)$", re.IGNORECASE)
_SELECTION_LINE_RE = re.compile(r"^\[(n?s)(\d*)\]\s*(.+?)\s*$", re.IGNORECASE)
_TITLE_RE = re.compile(r"^#title;(.+)$", re.IGNORECASE)
_PLACE_RE = re.compile(r"^#place;(.+)$", re.IGNORECASE)
_EMOTE_RE = re.compile(r"^#[1-5];em;(.+)$", re.IGNORECASE)
_ACTION_RE = re.compile(r"^#[1-5];(shake|hophop|stiff|jump|greeting|falldownL|falldownR|d|a|al|ar|dl|dr)\b", re.IGNORECASE)
_FONTSIZE_RE = re.compile(r"^#fontsize;(\d+)", re.IGNORECASE)
_JP_CMD_ONLY_RE = re.compile(
    r"^#(?:clearst|wait|all|st|stm|str|timeline\w*|zmc|bg|bgm|se|hide|show|nextepisode|ending|video)\b",
    re.IGNORECASE,
)
_COLOR_TAG_RE = re.compile(
    r"\[(?:wa:\d+|c|ns|log(?:=[^\]]*)?|/log|[0-9a-fA-F]{6}|[0-9a-fA-F]{8}|-|[bBiIuUsS]|/[bBiIuUsS])\]",
    re.IGNORECASE,
)
_KR_NORM_KEEP_RE = re.compile(r"[가-힣a-zA-Z0-9]+")
_SPEAKER_PUNCT_RE = re.compile(r"[.!?…,()\"'<>「」『』\[\]]")
_RUBY_TAG_RE = re.compile(r"\[ruby=[^\]]+?\](.*?)\[/ruby\]", re.DOTALL)
_STRAY_RUBY_TAG_RE = re.compile(r"\[/?ruby(?:=[^\]]*)?\]", re.IGNORECASE)


def _xxh32(data: bytes, seed: int = 0) -> int:
    """Zero-dependency XXH32 (seed=0) matching Blue Archive `ScenarioCharacterNameExcel.character_name`."""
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
        (k1,) = struct.unpack_from("<I", data, pos)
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

# Scope constants
SCOPE_FAVOR = "favor"
SCOPE_FAVOR_AND_MAIN = "favor_and_main"
SCOPE_ALL = "all"


@dataclass(frozen=True)
class ChoiceItem:
    tag: str
    text_kr: str
    text_jp: str


@dataclass(frozen=True)
class ScenarioLine:
    line_id: int
    group_id: int
    line_idx: int
    category: str           # 'favor' | 'main' | 'other'
    student_id: int         # >0 for favor stories
    episode_title_kr: str
    episode_title_jp: str
    selection_group: int    # 0 = common trunk, 1/2/3/4 = choice branch
    kind: str               # 'dialogue' | 'narration' | 'selection' | 'title' | 'place'
    speaker_kr: str
    speaker_jp: str
    expression: str
    emotes: tuple[str, ...]
    text_kr: str
    text_kr_norm: str
    text_jp_raw: str
    text_jp_clean: str
    voice_id: int
    choices: tuple[ChoiceItem, ...] = ()
    speaker_raw: str = ""
    speaker_club_jp: str = ""

    @property
    def is_memorial_scene(self) -> bool:
        return self.kind == "memorial"

    @property
    def has_official_voice(self) -> bool:
        # Both explicit voice_id != 0 AND Memorial Lobby `#st;`/`#stm;` scenes carry in-game voice!
        return int(self.voice_id or 0) != 0 or self.kind == "memorial"

    def tts_text_jp(self, *, username_replacement: str = "先生") -> str:
        return clean_jp_for_tts(self.text_jp_raw, username_replacement=username_replacement)

    def display_text_jp(self, *, username_replacement: str = "先生") -> str:
        return clean_ba_jp_text(
            self.text_jp_raw,
            username_replacement=username_replacement,
            keep_ruby_tags=True,
        )


@dataclass(frozen=True)
class MatchResult:
    line: ScenarioLine
    score: float
    method: str  # 'seq_exact' | 'seq_prefix' | 'seq_fuzzy' | 'global_ngram' | 'selection'


def normalize_kr_for_match(text: str) -> str:
    """Normalize Korean dialogue/OCR text for fast resilient matching."""
    s = str(text or "")
    if not s:
        return ""
    s = s.replace("#n", " ")
    s = _COLOR_TAG_RE.sub("", s)
    s = _RUBY_TAG_RE.sub(r"\1", s)
    s = _STRAY_RUBY_TAG_RE.sub("", s)
    # `[USERNAME] 선생님` or `[USERNAME]` -> drop placeholder tokens so player's custom in-game name doesn't break match
    s = re.sub(r"\[USERNAME\]", "", s, flags=re.IGNORECASE)
    # Strip trailing/leading speaker prefixes if OCR accidentally merged them
    s = "".join(_KR_NORM_KEEP_RE.findall(s)).lower()
    return s


def clean_kr_display(text: str) -> str:
    s = str(text or "").replace("#n", "\n")
    s = _COLOR_TAG_RE.sub("", s)
    s = _RUBY_TAG_RE.sub(r"\1", s)
    s = _STRAY_RUBY_TAG_RE.sub("", s)
    lines = [ln.strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def extract_ngrams(norm_text: str, n: int = 3, max_grams: int = 12) -> list[str]:
    """Extract evenly spread unique n-grams from normalized text for SQLite inverted index."""
    s = str(norm_text or "")
    L = len(s)
    if L < n:
        return [s] if len(s) >= 2 else []
    total = L - n + 1
    if total <= max_grams:
        grams = [s[i : i + n] for i in range(total)]
    else:
        # Spread evenly across head, middle, and tail so OCR errors anywhere still hit multiple grams
        step = (total - 1) / float(max_grams - 1)
        grams = [s[int(round(k * step)) : int(round(k * step)) + n] for k in range(max_grams)]
    seen: set[str] = set()
    uniq: list[str] = []
    for g in grams:
        if g not in seen:
            seen.add(g)
            uniq.append(g)
    return uniq


def _strip_choice_delims(raw: str) -> str:
    s = str(raw or "").strip()
    if s.endswith(";"):
        s = s[:-1].rstrip()
    if len(s) >= 2 and s[0] in ('"', "\u201c", "\u201d") and s[-1] in ('"', "\u201c", "\u201d"):
        s = s[1:-1].strip()
    elif s.startswith(('"', "\u201c")) and '"' not in s[1:] and "\u201d" not in s[1:]:
        s = s[1:].strip()
    return s


def _parse_choices(kr_raw: str, jp_raw: str) -> list[ChoiceItem]:
    kr_items: list[tuple[str, str]] = []
    for ln in str(kr_raw or "").splitlines():
        m = _SELECTION_LINE_RE.match(ln.strip())
        if m:
            norm_tag = f"s{m.group(2)}"
            kr_items.append((norm_tag, clean_kr_display(_strip_choice_delims(m.group(3)))))

    jp_map: dict[str, str] = {}
    jp_list: list[tuple[str, str]] = []
    for ln in str(jp_raw or "").splitlines():
        m = _SELECTION_LINE_RE.match(ln.strip())
        if m:
            norm_tag = f"s{m.group(2)}"
            val = _strip_choice_delims(m.group(3))
            jp_map[norm_tag] = val
            jp_list.append((norm_tag, val))

    out: list[ChoiceItem] = []
    for idx, (tag, ktxt) in enumerate(kr_items):
        jtxt = jp_map.get(tag)
        if jtxt is None and idx < len(jp_list):
            jtxt = jp_list[idx][1]
        if ktxt or jtxt:
            out.append(ChoiceItem(tag=tag, text_kr=ktxt, text_jp=str(jtxt or "")))
    return out


def _is_valid_na_speaker(cand_spk: str) -> bool:
    if not cand_spk or cand_spk.startswith("["):
        return False
    if cand_spk == "???":
        return True
    if re.fullmatch(r"<[^<>;]{1,20}>", cand_spk):
        return True
    chk = cand_spk[:-1] if (cand_spk.endswith("?") and len(cand_spk) <= 12) else cand_spk
    return bool(chk) and not _SPEAKER_PUNCT_RE.search(chk)


def parse_script_kr_row(
    script_kr: str,
    text_jp: str,
) -> dict[str, Any] | None:
    """
    Parse a Blue Archive `ScenarioScriptExcel` row into structured fields.
    Returns None for pure stage-direction rows that have no visible dialogue/text.
    """
    kr_raw = str(script_kr or "").strip()
    jp_raw = str(text_jp or "").strip()
    if not jp_raw or _JP_CMD_ONLY_RE.match(jp_raw):
        return None

    lines = [ln.strip() for ln in kr_raw.splitlines() if ln.strip()]
    if not lines:
        return None

    # 1. Selection choices block (`[s]`, `[s1]`, `[ns]`, `[ns1]`, ...)?
    if any(_SELECTION_LINE_RE.match(ln) for ln in lines):
        choices = _parse_choices(kr_raw, jp_raw)
        if not choices:
            return None
        joined_kr = "\n".join(c.text_kr for c in choices)
        return {
            "kind": "selection",
            "speaker_kr": "",
            "expression": "",
            "emotes": (),
            "text_kr": joined_kr,
            "choices": choices,
        }

    # 2. Extract emotes, actions, title, place, dialogue, or narration across all lines
    emotes: list[str] = []
    speaker_kr = ""
    expression = ""
    text_kr = ""
    kind = ""

    for ln in lines:
        m_title = _TITLE_RE.match(ln)
        if m_title:
            return {
                "kind": "title",
                "speaker_kr": "",
                "expression": "",
                "emotes": (),
                "text_kr": clean_kr_display(m_title.group(1)),
                "choices": [],
            }
        m_place = _PLACE_RE.match(ln)
        if m_place:
            return {
                "kind": "place",
                "speaker_kr": "",
                "expression": "",
                "emotes": (),
                "text_kr": clean_kr_display(m_place.group(1)),
                "choices": [],
            }
        m_em = _EMOTE_RE.match(ln)
        if m_em:
            emotes.append(f"em:{m_em.group(1).strip()}")
            continue
        m_act = _ACTION_RE.match(ln)
        if m_act:
            act = m_act.group(1).strip().lower()
            if act in ("shake", "hophop", "stiff", "jump", "falldownl", "falldownr"):
                emotes.append(f"act:{act}")
            continue
        if ln.lower().startswith("#bgshake"):
            emotes.append("act:bgshake")
            continue
        m_fs = _FONTSIZE_RE.match(ln)
        if m_fs:
            try:
                if int(m_fs.group(1)) >= 65:
                    emotes.append("act:shout_font")
            except ValueError:
                pass
            continue

        # Slot dialogue: `<1..5>;<speaker>;<expr>;<dialogue>`
        m_slot = _SLOT_DIALOGUE_RE.match(ln)
        if m_slot:
            speaker_kr = m_slot.group(2).strip()
            expression = m_slot.group(3).strip()
            text_kr = clean_kr_display(m_slot.group(4))
            kind = "dialogue"
            continue

        # Malformed official 3-part slot dialogue missing one semicolon:
        #   a) `3;아카네;01전황 자체가...` / `3;와카모 수영복ND;S2_11……!`
        #   b) `3;슌 수영복02;저, 선생님?` / `3;미치루01;알았어...`
        m_slot3 = _SLOT_3PART_RE.match(ln)
        if m_slot3:
            p2 = m_slot3.group(2).strip()
            p3 = m_slot3.group(3).strip()
            if p3 and not _SLOT_EXPR_ONLY_RE.fullmatch(p3):
                m_ep = _SLOT_EXPR_PREFIX_RE.match(p3)
                if m_ep:
                    speaker_kr = p2
                    expression = m_ep.group(1)
                    text_kr = clean_kr_display(m_ep.group(2))
                    kind = "dialogue"
                    continue
                m_se = _SLOT_SPK_TRAILING_EXPR_RE.match(p2)
                if m_se and not p3.startswith("#"):
                    speaker_kr = m_se.group(1).strip()
                    expression = m_se.group(2)
                    text_kr = clean_kr_display(p3)
                    kind = "dialogue"
                    continue
            continue

        # Out-of-frame character or narration: `#na;speaker;text` vs `#na;text` (case-insensitive)
        m_na_spk = _NA_SPEAKER_RE.match(ln)
        if m_na_spk:
            cand_spk = m_na_spk.group(1).strip()
            cand_txt = m_na_spk.group(2).strip()
            if _is_valid_na_speaker(cand_spk):
                speaker_kr = cand_spk
                text_kr = clean_kr_display(cand_txt)
                kind = "dialogue"
                continue
        m_na_plain = _NA_PLAIN_RE.match(ln)
        if m_na_plain:
            text_kr = clean_kr_display(m_na_plain.group(1))
            if not kind:
                kind = "narration"
            continue

        # Screen text overlay (`#st;[x,y];mode;fontsize;text`, `#stm;...`, `#str;...`) — Memorial/cutscene voiced text!
        if ln.lower().startswith(("#st;", "#stm;", "#str;")):
            parts = ln.split(";", 4)
            if len(parts) >= 5:
                text_kr = clean_kr_display(parts[4])
                kind = "memorial"
            elif len(parts) == 4:
                text_kr = clean_kr_display(parts[3])
                kind = "memorial"
            elif len(parts) >= 2:
                text_kr = clean_kr_display(parts[-1])
                kind = "memorial"
            continue

    if not text_kr and not kind:
        # Fallback for plain non-# text lines (e.g. legacy narration rows)
        plain_lines = [ln for ln in lines if not ln.startswith("#") and not re.match(r"^[1-5];[^;]+;[^;]*$", ln)]
        if plain_lines:
            text_kr = clean_kr_display("\n".join(plain_lines))
            kind = "narration"
        else:
            return None

    if not text_kr:
        return None

    return {
        "kind": kind or ("dialogue" if speaker_kr else "narration"),
        "speaker_kr": speaker_kr,
        "expression": expression,
        "emotes": tuple(dict.fromkeys(emotes)),
        "text_kr": text_kr,
        "choices": [],
    }


def discover_story_gamedata_dirs(
    explicit_dir: Path | str | None = None,
) -> tuple[Path | None, Path | None]:
    r"""
    Locate `(global_gamedata_dir, jp_gamedata_dir)` automatically.
    Priority:
      1. Explicit argument
      2. `%LOCALAPPDATA%\VoiceCompanionData\story_gamedata` (app-managed refreshed copy)
      3. `BA_STORY_GAMEDATA_DIR` / `BA_GAMEDATA_DIR` env vars
      4. Workspace / user_data `gamedata` folders
    """
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))

    user_data = get_user_data_dir()
    app_root = get_app_root()
    candidates.append(user_data / "story_gamedata")

    for env_key in ("BA_STORY_GAMEDATA_DIR", "BA_GAMEDATA_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))

    candidates.append(user_data / "gamedata")
    candidates.append(app_root / "config" / "gamedata")
    candidates.append(app_root.parent / "gamedata")

    for cand in candidates:
        try:
            if cand.is_dir() and (cand / "ScenarioScriptExcel_0.json").is_file():
                jp_cand = cand.parent / "gamedata_jp"
                if cand.name == "story_gamedata":
                    jp_alt = user_data / "story_gamedata_jp"
                    if jp_alt.is_dir() and (jp_alt / "ScenarioScriptExcel_0.json").is_file():
                        jp_cand = jp_alt
                return cand, (jp_cand if (jp_cand.is_dir() and (jp_cand / "ScenarioScriptExcel_0.json").is_file()) else None)
        except OSError:
            continue
    return None, None


def compute_gamedata_fingerprint(global_dir: Path, jp_dir: Path | None) -> str:
    """Fast deterministic fingerprint of ScenarioScriptExcel + metadata files."""
    items: list[list[Any]] = [SCHEMA_VERSION]
    for label, d in (("global", global_dir), ("jp", jp_dir)):
        if d is None or not d.is_dir():
            continue
        for fp in sorted(d.glob("*.json")):
            name = fp.name
            if not (
                name.startswith("ScenarioScriptExcel_")
                or name in (
                    "CharacterExcel.json",
                    "ScenarioCharacterNameExcel.json",
                    "schale_kr_students.json",
                    "schale_jp_students.json",
                    "source.json",
                )
            ):
                continue
            try:
                st = fp.stat()
                items.append([label, name, int(st.st_size), int(st.st_mtime_ns)])
            except OSError:
                continue
    raw = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def get_default_story_db_path() -> Path:
    d = get_cache_dir() / "story_dub"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"scenarios_v{SCHEMA_VERSION}.sqlite3"


def _http_get_bytes(url: str, timeout: int = 180) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BlueArchiveVoiceCompanion-StoryDub/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def refresh_gamedata_from_github(
    *,
    progress_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, Path]:
    r"""
    Download latest `global` + `japan` scenario tables from `arisu-archive/bluearchive-data`
    and SchaleDB student name tables into `%LOCALAPPDATA%\VoiceCompanionData\story_gamedata[_jp]`.
    """
    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    user_data = get_user_data_dir()
    out_global = user_data / "story_gamedata"
    out_jp = user_data / "story_gamedata_jp"
    out_global.mkdir(parents=True, exist_ok=True)
    out_jp.mkdir(parents=True, exist_ok=True)

    def _fetch_branch(outdir: Path, ref: str, extra_tables: list[str], label: str) -> str:
        _emit(f"[{label}] 최신 커밋 확인 중...")
        info = json.loads(_http_get_bytes(f"https://api.github.com/repos/{REPO_DATA}/commits/{ref}", timeout=45))
        sha = str(info["sha"])
        man_path = outdir / "_manifest.json"
        manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
        base_raw = f"https://raw.githubusercontent.com/{REPO_DATA}/{sha}/ExcelDB/{{}}.json"

        def _save(name: str, url: str) -> bool:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("원문 DB 업데이트가 취소되었습니다.")
            target = outdir / f"{name}.json"
            if manifest.get(name) == sha and target.is_file():
                return True
            try:
                _emit(f"[{label}] {name}.json 다운로드 중...")
                blob = _http_get_bytes(url, timeout=180)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return False
                raise
            part = target.with_suffix(".part")
            part.write_bytes(blob)
            os.replace(part, target)
            manifest[name] = sha
            man_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            return True

        for tbl in extra_tables:
            _save(tbl, base_raw.format(tbl))
        part_idx = 0
        while _save(f"ScenarioScriptExcel_{part_idx}", base_raw.format(f"ScenarioScriptExcel_{part_idx}")):
            part_idx += 1
        # Remove stale split files from older schema
        for old_fp in outdir.glob("ScenarioScriptExcel_*.json"):
            try:
                idx_num = int(old_fp.stem.rsplit("_", 1)[1])
                if idx_num >= part_idx:
                    old_fp.unlink(missing_ok=True)
            except Exception:
                pass
        (outdir / "source.json").write_text(
            json.dumps(
                {
                    "repo": REPO_DATA,
                    "ref": ref,
                    "sha": sha,
                    "commit_date": info.get("commit", {}).get("committer", {}).get("date", ""),
                    "scenario_parts": part_idx,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return sha

    _fetch_branch(
        out_global,
        "global",
        ["CharacterExcel", "ScenarioCharacterNameExcel"],
        "글로벌",
    )
    _fetch_branch(out_jp, "japan", [], "일본 서버")

    for fname, url in (
        ("schale_kr_students.json", "https://schaledb.com/data/kr/students.min.json"),
        ("schale_jp_students.json", "https://schaledb.com/data/jp/students.min.json"),
    ):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("원문 DB 업데이트가 취소되었습니다.")
        _emit(f"[SchaleDB] {fname} 다운로드 중...")
        blob = _http_get_bytes(url, timeout=60)
        target = out_global / fname
        part = target.with_suffix(".part")
        part.write_bytes(blob)
        os.replace(part, target)

    _emit("원문 테이블 다운로드 완료!")
    return out_global, out_jp


def _build_speaker_jp_lookup(
    global_dir: Path,
) -> tuple[dict[str, str], dict[int, tuple[str, str]], dict[int, tuple[str, str, str]]]:
    """
    Build:
      - `kr_to_jp_name`: Korean speaker name -> canonical Japanese speaker name
      - `student_id_names`: student_id -> (name_kr, name_jp)
      - `scn_hash_map`: XXH32(raw_slot_key, 0) -> (name_kr, name_jp, nickname_jp)
    """
    kr_to_jp: dict[str, str] = {}
    student_id_names: dict[int, tuple[str, str]] = {}
    scn_hash_map: dict[int, tuple[str, str, str]] = {}

    # 1. SchaleDB KR/JP students
    schale_kr_p = global_dir / "schale_kr_students.json"
    schale_jp_p = global_dir / "schale_jp_students.json"
    if schale_kr_p.is_file() and schale_jp_p.is_file():
        try:
            sk = json.loads(schale_kr_p.read_text(encoding="utf-8"))
            sj = json.loads(schale_jp_p.read_text(encoding="utf-8"))
            if isinstance(sk, dict) and isinstance(sj, dict):
                for sid_str, kr_obj in sk.items():
                    jp_obj = sj.get(sid_str)
                    if not isinstance(kr_obj, dict) or not isinstance(jp_obj, dict):
                        continue
                    try:
                        sid = int(sid_str)
                    except ValueError:
                        continue
                    n_kr = str(kr_obj.get("Name") or "").strip()
                    n_jp = str(jp_obj.get("Name") or "").strip()
                    if n_kr and n_jp:
                        student_id_names[sid] = (n_kr, n_jp)
                        kr_to_jp.setdefault(n_kr, n_jp)
                        # Also map base name without costume suffix e.g. "아루(새해)" -> "아루"
                        base_kr = re.sub(r"\s*\([^)]*\)\s*$", "", n_kr).strip()
                        base_jp = re.sub(r"\s*[（(][^）)]*[）)]\s*$", "", n_jp).strip()
                        if base_kr and base_jp:
                            kr_to_jp.setdefault(base_kr, base_jp)
        except Exception:
            pass

    # 2. ScenarioCharacterNameExcel (covers all NPCs, mobs, costumes, nicknames via XXH32 hash + name)
    scn_p = global_dir / "ScenarioCharacterNameExcel.json"
    if scn_p.is_file():
        try:
            rows = json.loads(scn_p.read_text(encoding="utf-8")).get("data_list", [])
            for r in rows:
                n_kr = str(r.get("name_kr") or "").strip()
                n_jp = str(r.get("name_jp") or "").strip()
                nick_jp = str(r.get("nickname_jp") or "").strip()
                if n_kr and n_jp:
                    kr_to_jp.setdefault(n_kr, n_jp)
                cname = r.get("character_name")
                if cname is not None:
                    try:
                        scn_hash_map[int(cname)] = (n_kr, n_jp, nick_jp)
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass

    return kr_to_jp, student_id_names, scn_hash_map


def _classify_group_id(group_id: int, student_ids: set[int]) -> tuple[str, int]:
    """Classify a ScenarioScriptExcel `group_id` into ('favor'|'main'|'other', student_id)."""
    if 1_000_000 <= group_id < 3_000_000:
        cand_sid = group_id // 100
        if cand_sid in student_ids:
            return ("favor", cand_sid)
    # Main stories: 5-digit Vol/Ch IDs (11000..59999), prologue/Vol.F (101000..199999),
    # and newer main story 8-digit series (90000000..99999999)
    if (11_000 <= group_id < 70_000) or (100_000 <= group_id < 200_000) or (90_000_000 <= group_id < 100_000_000):
        return ("main", 0)
    return ("other", 0)


def _jp_plain_for_align(text_jp: str) -> str:
    s = _COLOR_TAG_RE.sub("", str(text_jp or "")).replace("#n", "")
    s = _RUBY_TAG_RE.sub(r"\1", s)
    s = _STRAY_RUBY_TAG_RE.sub("", s)
    return re.sub(r"\s+", "", s)


def _merge_jp_server_rows(
    global_rows: list[dict[str, Any]],
    jp_rows: list[dict[str, Any]] | None,
) -> list[str]:
    """
    Align global valid rows with genuine JP-server valid rows for the same `group_id`.
    Returns a list of authoritative `text_jp` strings matching `global_rows` 1:1.
    """
    if not jp_rows:
        return [str(r.get("text_jp") or "") for r in global_rows]

    if len(global_rows) == len(jp_rows):
        # Fast exact 1:1 alignment (covers >99% of favor & main episodes)
        out: list[str] = []
        for gr, jr in zip(global_rows, jp_rows):
            jtxt = str(jr.get("text_jp") or "").strip()
            out.append(jtxt if jtxt else str(gr.get("text_jp") or ""))
        return out

    # Fallback: monotonic windowed similarity alignment when global/JP row counts differ slightly
    out = []
    jp_cursor = 0
    jp_len = len(jp_rows)
    for gr in global_rows:
        g_jp = str(gr.get("text_jp") or "")
        g_sel = int(gr.get("selection_group") or 0)
        g_vid = int(gr.get("voice_id") or 0)
        g_norm = _jp_plain_for_align(g_jp)

        best_idx = -1
        best_sim = 0.0
        lo = max(0, jp_cursor - 2)
        hi = min(jp_len, jp_cursor + 12)
        for j in range(lo, hi):
            jr = jp_rows[j]
            if int(jr.get("selection_group") or 0) != g_sel:
                continue
            j_jp = str(jr.get("text_jp") or "")
            if g_vid != 0 and int(jr.get("voice_id") or 0) == g_vid:
                best_idx = j
                best_sim = 1.0
                break
            j_norm = _jp_plain_for_align(j_jp)
            if not g_norm or not j_norm:
                continue
            if g_norm == j_norm:
                best_idx = j
                best_sim = 1.0
                break
            sim = difflib.SequenceMatcher(None, g_norm[:48], j_norm[:48]).ratio()
            if sim > best_sim:
                best_sim = sim
                best_idx = j

        if best_idx >= 0 and best_sim >= 0.55:
            out.append(str(jp_rows[best_idx].get("text_jp") or g_jp))
            jp_cursor = best_idx + 1
        else:
            out.append(g_jp)
    return out


class ScenarioDatabase:
    """SQLite-backed Blue Archive authentic Japanese scenario database & OCR matcher."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        gamedata_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.db_path: Path = Path(db_path) if db_path is not None else get_default_story_db_path()
        self._explicit_gamedata = Path(gamedata_dir) if gamedata_dir else None
        self.global_gamedata_dir: Path | None = None
        self.jp_gamedata_dir: Path | None = None
        self._conn: sqlite3.Connection | None = None
        self._episode_cache: dict[int, list[ScenarioLine]] = {}
        self._line_cache: dict[int, ScenarioLine] = {}
        self._stats_cache: dict[str, int] = {}
        self._speaker_club_jp_map: dict[str, str] | None = None
        self._speaker_club_hash_map: dict[int, str] | None = None

    def __enter__(self) -> "ScenarioDatabase":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self._episode_cache.clear()
            self._line_cache.clear()
            self._speaker_club_jp_map = None
            self._speaker_club_hash_map = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-32000")
            self._conn = conn
        return self._conn

    def ensure_ready(
        self,
        *,
        force_rebuild: bool = False,
        auto_download: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, int]:
        """Ensure SQLite scenario index exists and matches current gamedata fingerprint."""
        def _emit(msg: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(msg)
                except Exception:
                    pass

        with self._lock:
            gdir, jdir = discover_story_gamedata_dirs(self._explicit_gamedata)
            self.global_gamedata_dir = gdir
            self.jp_gamedata_dir = jdir

            if gdir is None:
                # If an existing DB is already cached, still allow querying it
                if not force_rebuild and self.db_path.is_file():
                    self._stats_cache = self._read_stats()
                    return dict(self._stats_cache)
                if auto_download and self._explicit_gamedata is None:
                    _emit("최초 1회 일본어 원문 시나리오 데이터 자동 다운로드 중... (GitHub · 약 10~20초)")
                    refresh_gamedata_from_github(progress_cb=_emit, cancel_event=cancel_event)
                    gdir, jdir = discover_story_gamedata_dirs(self._explicit_gamedata)
                    self.global_gamedata_dir = gdir
                    self.jp_gamedata_dir = jdir
                if gdir is None:
                    raise FileNotFoundError(
                        "블루아카이브 시나리오 원문 테이블(ScenarioScriptExcel_0.json)을 찾을 수 없습니다. "
                        "'원문 DB 최신화' 버튼을 눌러 최신 일본어 원문 데이터를 받아 주세요."
                    )

            fp = compute_gamedata_fingerprint(gdir, jdir)
            if not force_rebuild and self.db_path.is_file():
                try:
                    conn = self._connect()
                    row = conn.execute(
                        "SELECT value FROM meta WHERE key = 'fingerprint'"
                    ).fetchone()
                    ver = conn.execute(
                        "SELECT value FROM meta WHERE key = 'schema_version'"
                    ).fetchone()
                    if row and row[0] == fp and ver and str(ver[0]) == str(SCHEMA_VERSION):
                        self._stats_cache = self._read_stats()
                        return dict(self._stats_cache)
                except sqlite3.Error:
                    pass

            _emit("일본어 원문 시나리오 인덱스(SQLite) 생성 중... (최초 1회 약 5~10초)")
            self._rebuild_sqlite(gdir, jdir, fp, progress_cb=_emit)
            self._episode_cache.clear()
            self._line_cache.clear()
            self._speaker_club_jp_map = None
            self._speaker_club_hash_map = None
            self._stats_cache = self._read_stats()
            _emit(
                f"원문 DB 준비 완료! (인연스토리 {self._stats_cache.get('favor_episodes', 0)}화 · "
                f"메인스토리 {self._stats_cache.get('main_episodes', 0)}화 · "
                f"총 {self._stats_cache.get('total_lines', 0):,}줄)"
            )
            return dict(self._stats_cache)

    def _read_stats(self) -> dict[str, int]:
        conn = self._connect()
        stats: dict[str, int] = {}
        try:
            for cat, cnt in conn.execute("SELECT category, COUNT(*) FROM episodes GROUP BY category"):
                stats[f"{cat}_episodes"] = int(cnt)
            row = conn.execute("SELECT COUNT(*) FROM lines").fetchone()
            stats["total_lines"] = int(row[0]) if row else 0
            row_ep = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()
            stats["total_episodes"] = int(row_ep[0]) if row_ep else 0
        except sqlite3.Error:
            pass
        return stats

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            if not self._stats_cache and self.db_path.is_file():
                self._stats_cache = self._read_stats()
            return dict(self._stats_cache)

    def get_speaker_club_jp(
        self,
        speaker_kr: str,
        speaker_jp: str = "",
        speaker_raw: str = "",
    ) -> str:
        """Return authentic Japanese club/affiliation subtitle (e.g. `便利屋68`, `C&C`) for a speaker."""
        with self._lock:
            if self._speaker_club_jp_map is None or self._speaker_club_hash_map is None:
                self._speaker_club_jp_map, self._speaker_club_hash_map = self._load_speaker_club_jp_maps()
            mp = self._speaker_club_jp_map
            hmp = self._speaker_club_hash_map
        raw_k = str(speaker_raw or "").strip()
        if raw_k:
            h = _xxh32(raw_k.encode("utf-8"), 0)
            if h in hmp:
                return hmp[h]
        for key in (str(speaker_kr or "").strip(), str(speaker_jp or "").strip()):
            if key and key in mp:
                return mp[key]
        # Strip costume suffix e.g. "아루(새해)" -> "아루"
        base_kr = re.sub(r"\s*[\(（][^\)）]*[\)）]\s*$", "", str(speaker_kr or "").strip()).strip()
        if base_kr and base_kr in mp:
            return mp[base_kr]
        return ""

    def _load_speaker_club_jp_maps(self) -> tuple[dict[str, str], dict[int, str]]:
        mp: dict[str, str] = {}
        hmp: dict[int, str] = {}
        gdir = self.global_gamedata_dir
        if gdir is None:
            gdir, _ = discover_story_gamedata_dirs(self._explicit_gamedata)
        if gdir is None:
            return mp, hmp
        scn_p = gdir / "ScenarioCharacterNameExcel.json"
        if not scn_p.is_file():
            return mp, hmp
        try:
            rows = json.loads(scn_p.read_text(encoding="utf-8")).get("data_list", [])
            for r in rows:
                n_kr = str(r.get("name_kr") or "").strip()
                n_jp = str(r.get("name_jp") or "").strip()
                club_jp = str(r.get("nickname_jp") or "").strip()
                cname = r.get("character_name")
                if cname is not None:
                    try:
                        hmp[int(cname)] = club_jp
                    except (TypeError, ValueError):
                        pass
                if not club_jp:
                    continue
                if n_kr and n_kr not in mp:
                    mp[n_kr] = club_jp
                if n_jp and n_jp not in mp:
                    mp[n_jp] = club_jp
        except Exception:
            pass
        return mp, hmp

    def _rebuild_sqlite(
        self,
        global_dir: Path,
        jp_dir: Path | None,
        fingerprint: str,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> None:
        def _emit(msg: str) -> None:
            if progress_cb is not None:
                progress_cb(msg)

        # Close existing connection before atomic replacement
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

        # 1. Load student IDs & speaker KR->JP lookup
        student_ids: set[int] = set()
        char_excel_p = global_dir / "CharacterExcel.json"
        if char_excel_p.is_file():
            for c in json.loads(char_excel_p.read_text(encoding="utf-8")).get("data_list", []):
                cid = int(c.get("id") or 0)
                if c.get("is_playable") or (10000 <= cid < 30000):
                    student_ids.add(cid)
        kr_to_jp, student_id_names, scn_hash_map = _build_speaker_jp_lookup(global_dir)
        student_ids.update(student_id_names.keys())

        # 2. Load JP-server rows grouped by group_id (only rows with non-empty text_jp)
        jp_by_gid: dict[int, list[dict[str, Any]]] = {}
        if jp_dir is not None and jp_dir.is_dir():
            _emit("일본 서버 원문 테이블 로드 중...")
            idx = 0
            while True:
                fp = jp_dir / f"ScenarioScriptExcel_{idx}.json"
                if not fp.is_file():
                    break
                rows = json.loads(fp.read_text(encoding="utf-8")).get("data_list", [])
                for r in rows:
                    if str(r.get("text_jp") or "").strip():
                        gid = int(r["group_id"])
                        jp_by_gid.setdefault(gid, []).append(
                            {
                                "selection_group": int(r.get("selection_group") or 0),
                                "voice_id": int(r.get("voice_id") or 0),
                                "text_jp": str(r.get("text_jp") or ""),
                            }
                        )
                idx += 1

        # 3. Load Global rows grouped by group_id (only rows with non-empty text_jp)
        _emit("글로벌 시나리오 테이블 파싱 및 일본 원문 병합 중...")
        global_by_gid: dict[int, list[dict[str, Any]]] = {}
        idx = 0
        while True:
            fp = global_dir / f"ScenarioScriptExcel_{idx}.json"
            if not fp.is_file():
                break
            rows = json.loads(fp.read_text(encoding="utf-8")).get("data_list", [])
            for r in rows:
                if str(r.get("text_jp") or "").strip():
                    gid = int(r["group_id"])
                    global_by_gid.setdefault(gid, []).append(r)
            idx += 1

        # 4. Build temporary SQLite DB and atomically replace target
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_db = self.db_path.with_suffix(".building.sqlite3")
        tmp_db.unlink(missing_ok=True)

        conn = sqlite3.connect(str(tmp_db))
        build_ok = False
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.executescript(
                """
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE episodes (
                    group_id INTEGER PRIMARY KEY,
                    category TEXT NOT NULL,
                    student_id INTEGER NOT NULL,
                    student_name_kr TEXT NOT NULL,
                    student_name_jp TEXT NOT NULL,
                    title_kr TEXT NOT NULL,
                    title_jp TEXT NOT NULL,
                    line_count INTEGER NOT NULL
                );
                CREATE TABLE lines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    group_id INTEGER NOT NULL,
                    line_idx INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    selection_group INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    speaker_kr TEXT NOT NULL,
                    speaker_jp TEXT NOT NULL,
                    speaker_raw TEXT NOT NULL,
                    speaker_club_jp TEXT NOT NULL,
                    expression TEXT NOT NULL,
                    emotes_json TEXT NOT NULL,
                    text_kr TEXT NOT NULL,
                    text_kr_norm TEXT NOT NULL,
                    text_jp_raw TEXT NOT NULL,
                    text_jp_clean TEXT NOT NULL,
                    voice_id INTEGER NOT NULL,
                    choices_json TEXT NOT NULL
                );
                CREATE TABLE kr_ngrams (
                    gram TEXT NOT NULL,
                    category TEXT NOT NULL,
                    line_id INTEGER NOT NULL
                );
                """
            )

            ep_batch: list[tuple[Any, ...]] = []
            ngram_batch: list[tuple[str, str, int]] = []
            cur = conn.cursor()

            for gid in sorted(global_by_gid.keys()):
                g_rows = global_by_gid[gid]
                merged_jps = _merge_jp_server_rows(g_rows, jp_by_gid.get(gid))
                category, sid = _classify_group_id(gid, student_ids)
                stu_kr, stu_jp = student_id_names.get(sid, ("", ""))
                title_kr = ""
                title_jp = ""
                line_idx = 0

                for gr, auth_jp in zip(g_rows, merged_jps):
                    parsed = parse_script_kr_row(gr.get("script_kr", ""), auth_jp)
                    if parsed is None:
                        continue
                    kind = parsed["kind"]
                    if kind == "title":
                        title_kr = parsed["text_kr"]
                        title_jp = clean_ba_jp_text(auth_jp, keep_ruby_tags=False)
                        # Still store title row so title screens don't cause false alarms
                    spk_raw = parsed["speaker_kr"]
                    spk_kr = spk_raw
                    spk_jp = ""
                    spk_club_jp = ""
                    if spk_raw:
                        scn_hit = scn_hash_map.get(_xxh32(spk_raw.encode("utf-8"), 0))
                        if scn_hit is not None:
                            scn_kr, scn_jp, scn_club = scn_hit
                            if scn_kr:
                                spk_kr = scn_kr
                            if scn_jp:
                                spk_jp = scn_jp
                            spk_club_jp = scn_club
                        if not spk_jp:
                            spk_jp = kr_to_jp.get(spk_kr, "") or kr_to_jp.get(spk_raw, "")
                        if not spk_jp and sid > 0 and stu_kr and spk_kr == re.sub(r"\s*\([^)]*\)$", "", stu_kr).strip():
                            spk_jp = re.sub(r"\s*[（(][^）)]*[）)]$", "", stu_jp).strip()
                        if not spk_jp:
                            spk_jp = spk_kr  # fallback for rare unnamed mobs

                    text_kr = parsed["text_kr"]
                    text_kr_norm = normalize_kr_for_match(text_kr)
                    if kind == "selection" and parsed["choices"]:
                        clean_jp_choices = [
                            clean_ba_jp_text(c.text_jp, keep_ruby_tags=False)
                            for c in parsed["choices"]
                            if c.text_jp
                        ]
                        text_jp_clean = " / ".join(x for x in clean_jp_choices if x) or clean_ba_jp_text(
                            auth_jp, keep_ruby_tags=False
                        )
                    else:
                        text_jp_clean = clean_ba_jp_text(auth_jp, keep_ruby_tags=False)
                    choices_list = [
                        {"tag": c.tag, "kr": c.text_kr, "jp": c.text_jp}
                        for c in parsed["choices"]
                    ]
                    cur.execute(
                        """
                        INSERT INTO lines (
                            group_id, line_idx, category, selection_group, kind,
                            speaker_kr, speaker_jp, speaker_raw, speaker_club_jp,
                            expression, emotes_json,
                            text_kr, text_kr_norm, text_jp_raw, text_jp_clean,
                            voice_id, choices_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            gid,
                            line_idx,
                            category,
                            int(gr.get("selection_group") or 0),
                            kind,
                            spk_kr,
                            spk_jp,
                            spk_raw,
                            spk_club_jp,
                            parsed["expression"],
                            json.dumps(list(parsed["emotes"]), ensure_ascii=False),
                            text_kr,
                            text_kr_norm,
                            auth_jp,
                            text_jp_clean,
                            int(gr.get("voice_id") or 0),
                            json.dumps(choices_list, ensure_ascii=False),
                        ),
                    )
                    line_id = int(cur.lastrowid)
                    line_idx += 1

                    # Index dialogue, narration & memorial subtitle lines for fast global OCR lock-on
                    if kind in ("dialogue", "narration", "memorial") and len(text_kr_norm) >= 3:
                        for gram in extract_ngrams(text_kr_norm, n=3, max_grams=10):
                            ngram_batch.append((gram, category, line_id))
                        if len(ngram_batch) >= 50000:
                            cur.executemany(
                                "INSERT INTO kr_ngrams (gram, category, line_id) VALUES (?, ?, ?)",
                                ngram_batch,
                            )
                            ngram_batch.clear()

                if line_idx > 0:
                    ep_batch.append((gid, category, sid, stu_kr, stu_jp, title_kr, title_jp, line_idx))

            if ngram_batch:
                cur.executemany(
                    "INSERT INTO kr_ngrams (gram, category, line_id) VALUES (?, ?, ?)",
                    ngram_batch,
                )
                ngram_batch.clear()
            if ep_batch:
                cur.executemany(
                    """
                    INSERT INTO episodes (
                        group_id, category, student_id, student_name_kr, student_name_jp,
                        title_kr, title_jp, line_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ep_batch,
                )

            _emit("검색 인덱스 최적화 중...")
            conn.executescript(
                """
                CREATE INDEX idx_lines_group ON lines (group_id, line_idx);
                CREATE INDEX idx_ngrams_lookup ON kr_ngrams (gram, category, line_id);
                """
            )
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [
                    ("schema_version", str(SCHEMA_VERSION)),
                    ("fingerprint", fingerprint),
                    ("built_at", time.strftime("%Y-%m-%d %H:%M:%S")),
                    ("global_dir", str(global_dir)),
                    ("jp_dir", str(jp_dir) if jp_dir else ""),
                ],
            )
            conn.commit()
            build_ok = True
        finally:
            conn.close()
            if not build_ok:
                tmp_db.unlink(missing_ok=True)

        # Swap into place atomically
        for sidecar in (self.db_path.with_name(self.db_path.name + "-wal"), self.db_path.with_name(self.db_path.name + "-shm")):
            sidecar.unlink(missing_ok=True)
        os.replace(tmp_db, self.db_path)

    def _row_to_line(self, row: tuple[Any, ...]) -> ScenarioLine:
        (
            line_id,
            group_id,
            line_idx,
            category,
            selection_group,
            kind,
            speaker_kr,
            speaker_jp,
            speaker_raw,
            speaker_club_jp,
            expression,
            emotes_json,
            text_kr,
            text_kr_norm,
            text_jp_raw,
            text_jp_clean,
            voice_id,
            choices_json,
            student_id,
            title_kr,
            title_jp,
        ) = row
        try:
            emotes = tuple(str(x) for x in json.loads(emotes_json or "[]"))
        except Exception:
            emotes = ()
        choices_out: list[ChoiceItem] = []
        if choices_json and choices_json != "[]":
            try:
                for obj in json.loads(choices_json):
                    choices_out.append(
                        ChoiceItem(
                            tag=str(obj.get("tag") or ""),
                            text_kr=str(obj.get("kr") or ""),
                            text_jp=str(obj.get("jp") or ""),
                        )
                    )
            except Exception:
                pass
        return ScenarioLine(
            line_id=int(line_id),
            group_id=int(group_id),
            line_idx=int(line_idx),
            category=str(category),
            student_id=int(student_id or 0),
            episode_title_kr=str(title_kr or ""),
            episode_title_jp=str(title_jp or ""),
            selection_group=int(selection_group or 0),
            kind=str(kind),
            speaker_kr=str(speaker_kr or ""),
            speaker_jp=str(speaker_jp or ""),
            expression=str(expression or ""),
            emotes=emotes,
            text_kr=str(text_kr or ""),
            text_kr_norm=str(text_kr_norm or ""),
            text_jp_raw=str(text_jp_raw or ""),
            text_jp_clean=str(text_jp_clean or ""),
            voice_id=int(voice_id or 0),
            choices=tuple(choices_out),
            speaker_raw=str(speaker_raw or ""),
            speaker_club_jp=str(speaker_club_jp or ""),
        )

    def get_episode_lines(self, group_id: int) -> list[ScenarioLine]:
        """Return all ordered `ScenarioLine`s in a given `group_id` (cached in RAM)."""
        gid = int(group_id)
        with self._lock:
            cached = self._episode_cache.get(gid)
            if cached is not None:
                return list(cached)
            conn = self._connect()
            rows = conn.execute(
                """
                SELECT
                    l.id, l.group_id, l.line_idx, l.category, l.selection_group, l.kind,
                    l.speaker_kr, l.speaker_jp, l.speaker_raw, l.speaker_club_jp,
                    l.expression, l.emotes_json,
                    l.text_kr, l.text_kr_norm, l.text_jp_raw, l.text_jp_clean,
                    l.voice_id, l.choices_json,
                    COALESCE(e.student_id, 0), COALESCE(e.title_kr, ''), COALESCE(e.title_jp, '')
                FROM lines l
                LEFT JOIN episodes e ON e.group_id = l.group_id
                WHERE l.group_id = ?
                ORDER BY l.line_idx ASC
                """,
                (gid,),
            ).fetchall()
            lines = [self._row_to_line(r) for r in rows]
            if len(self._episode_cache) >= 48:
                self._episode_cache.clear()
                self._line_cache.clear()
            self._episode_cache[gid] = lines
            for ln in lines:
                self._line_cache[ln.line_id] = ln
            return list(lines)

    @staticmethod
    def _find_line_pos(ep_lines: list[ScenarioLine], target_line_idx: int) -> int:
        """Fast O(1) lookup with linear fallback for non-contiguous synthetic episodes."""
        n = len(ep_lines)
        if 0 <= target_line_idx < n and ep_lines[target_line_idx].line_idx == target_line_idx:
            return target_line_idx
        for i, ln in enumerate(ep_lines):
            if ln.line_idx == target_line_idx:
                return i
        return -1

    def get_lookahead_lines(
        self,
        group_id: int,
        current_line_idx: int,
        *,
        count: int = 3,
    ) -> list[ScenarioLine]:
        """
        Return upcoming dialogue lines after `current_line_idx` for smart prefetching.
        When a selection choice block is upcoming, includes the first dialogue lines of
        EACH branch (`selection_group` > 0) so clicking any choice plays instantly!
        """
        lines = self.get_episode_lines(group_id)
        if not lines:
            return []
        cur_sel = 0
        cur_is_selection = False
        for ln in lines:
            if ln.line_idx == current_line_idx:
                cur_sel = int(ln.selection_group or 0)
                cur_is_selection = (ln.kind == "selection")
                break

        upcoming: list[ScenarioLine] = []
        seen_ids: set[int] = set()
        in_choice_block = cur_is_selection
        saw_branch_after_sel = False
        branch_first_seen: dict[int, int] = {}

        for ln in lines:
            if ln.line_idx <= current_line_idx:
                continue
            sg = int(ln.selection_group or 0)

            # If currently inside a choice branch (and not yet in a nested selection),
            # skip sibling branches (`sg > 0 and sg != cur_sel`) until trunk resumes (`sg == 0`).
            if not in_choice_block and cur_sel > 0 and sg not in (0, cur_sel):
                continue

            if ln.kind == "selection":
                in_choice_block = True
                saw_branch_after_sel = False
                branch_first_seen.clear()
                continue

            if in_choice_block:
                if sg > 0:
                    saw_branch_after_sel = True
                    if ln.kind == "dialogue":
                        seen_cnt = branch_first_seen.get(sg, 0)
                        if seen_cnt < 2:
                            branch_first_seen[sg] = seen_cnt + 1
                            if ln.line_id not in seen_ids:
                                upcoming.append(ln)
                                seen_ids.add(ln.line_id)
                        if len(upcoming) >= count + 6:
                            break
                    continue
                elif saw_branch_after_sel:
                    # Common trunk (`sg == 0`) resumed after all branches of this choice block
                    in_choice_block = False
                    cur_sel = 0

            if ln.kind != "dialogue":
                continue

            if ln.line_id not in seen_ids:
                upcoming.append(ln)
                seen_ids.add(ln.line_id)
            if len(upcoming) >= count:
                break

        return upcoming

    @staticmethod
    def _speaker_similarity(ocr_speaker: str, cand_speaker: str) -> float:
        a = normalize_kr_for_match(ocr_speaker)
        b = normalize_kr_for_match(cand_speaker)
        if not a or not b:
            return 0.0
        if a == b or a in b or b in a:
            return 1.0
        return difflib.SequenceMatcher(None, a, b).ratio()

    @staticmethod
    def _kr_jamo_ratio(a: str, b: str) -> float:
        """Compare Korean strings decomposed into NFD jamo (catches 1-stroke OCR confusions like '뭘요' vs '월요')."""
        if not a or not b:
            return 0.0
        ja = unicodedata.normalize("NFD", a)
        jb = unicodedata.normalize("NFD", b)
        return difflib.SequenceMatcher(None, ja, jb).ratio()

    @staticmethod
    def _score_dialogue_pair(
        ocr_norm: str,
        cand_norm: str,
        *,
        ocr_speaker: str = "",
        cand_speaker: str = "",
        allow_prefix: bool = False,
        allow_short_jamo: bool = False,
    ) -> tuple[float, bool]:
        """Return `(score, is_prefix_match)` in [0.0, 1.15]."""
        if not ocr_norm or not cand_norm:
            return (0.0, False)
        if ocr_norm == cand_norm:
            base = 1.0
            is_pfx = False
        else:
            len_o = len(ocr_norm)
            len_c = len(cand_norm)
            # Check prefix match for in-progress typewriter animation
            is_pfx = False
            pfx_score = 0.0
            if allow_prefix and len_o >= 6 and len_o < len_c:
                head = cand_norm[:len_o]
                pfx_ratio = difflib.SequenceMatcher(None, ocr_norm, head).ratio()
                if pfx_ratio >= 0.88:
                    pfx_score = 0.88 + 0.08 * ((pfx_ratio - 0.88) / 0.12)
                    is_pfx = True

            # Full similarity
            full_ratio = difflib.SequenceMatcher(None, ocr_norm, cand_norm).ratio()
            # Short-line Hangul jamo similarity (locked-on sequential stage only):
            # catches 1-stroke WinRT OCR typos on 1-6 char lines (e.g. '뭘요'->'월요', '후우'->'후위', 'l흑'->'흑')
            if allow_short_jamo and len_o <= 6 and len_c <= 6 and abs(len_o - len_c) <= 2:
                jamo_sim = ScenarioDatabase._kr_jamo_ratio(ocr_norm, cand_norm)
                if jamo_sim >= 0.74:
                    full_ratio = max(full_ratio, jamo_sim * 0.88)
            # Substring rescue when OCR missed trailing characters or picked up small UI noise
            sub_ratio = 0.0
            if len_o >= 7 and (ocr_norm in cand_norm or cand_norm in ocr_norm):
                min_l = min(len_o, len_c)
                max_l = max(len_o, len_c)
                if min_l / max(1, max_l) >= 0.55:
                    sub_ratio = 0.84 + 0.12 * (min_l / max(1, max_l))

            if pfx_score > max(full_ratio, sub_ratio):
                base = pfx_score
                is_pfx = True
            else:
                base = max(full_ratio, sub_ratio)
                is_pfx = False

        # Speaker agreement bonus / mild mismatch penalty
        if ocr_speaker and cand_speaker:
            spk_sim = ScenarioDatabase._speaker_similarity(ocr_speaker, cand_speaker)
            if spk_sim >= 0.80:
                base += 0.10
            elif spk_sim < 0.35 and len(normalize_kr_for_match(ocr_speaker)) >= 2:
                base -= 0.08
        return (base, is_pfx)

    def match_ocr_text(
        self,
        ocr_body_kr: str,
        *,
        ocr_speaker_kr: str = "",
        active_group_id: int | None = None,
        active_line_idx: int | None = None,
        scope: str = SCOPE_FAVOR,
        allow_early_prefix: bool = False,
        after_selection: bool = False,
        prefer_stay: bool = False,
    ) -> MatchResult | None:
        """
        Match live Korean OCR text to the exact `ScenarioLine`.
        1) Ultra-fast sequential window check inside `active_group_id` (supports early prefix
           matching while text is still typing out on screen, arbitrarily long multi-branch
           choice entries, trunk rejoin after sibling branches, and 1-char exclamations).
        2) Global inverted 3-gram SQLite lookup across allowed categories.
        """
        ocr_norm = normalize_kr_for_match(ocr_body_kr)
        if not ocr_norm:
            return None
        if len(ocr_norm) < 2 and active_group_id is None:
            return None

        # --- Stage 1: Sequential window inside locked-on episode ---
        if active_group_id is not None:
            ep_lines = self.get_episode_lines(active_group_id)
            if ep_lines:
                cur_idx = int(active_line_idx) if active_line_idx is not None else -1
                cur_pos = self._find_line_pos(ep_lines, cur_idx) if cur_idx >= 0 else -1
                cur_sel = int(ep_lines[cur_pos].selection_group or 0) if cur_pos >= 0 else 0
                next_playable_idx = -1
                if cur_pos >= 0:
                    for p in range(cur_pos + 1, min(len(ep_lines), cur_pos + 8)):
                        cand_p = ep_lines[p]
                        if cand_p.kind == "selection":
                            break
                        if cand_p.kind not in ("dialogue", "narration", "memorial"):
                            continue
                        sg_p = int(cand_p.selection_group or 0)
                        if not after_selection and cur_sel > 0 and sg_p > 0 and sg_p != cur_sel:
                            continue
                        next_playable_idx = cand_p.line_idx
                        break

                # While deciding on a choice menu, Blue Archive keeps the pre-choice dialogue visible at the bottom.
                # Detect that pre-choice line explicitly so we return None immediately instead of falling through
                # to Stage 2 Global Lookup (which could falsely match the pre-choice line or another episode!).
                if after_selection and cur_pos > 0:
                    pre_lo = max(0, cur_pos - 3)
                    for pre_ln in ep_lines[pre_lo:cur_pos]:
                        if pre_ln.kind not in ("dialogue", "narration", "memorial"):
                            continue
                        pre_score, _ = self._score_dialogue_pair(
                            ocr_norm,
                            pre_ln.text_kr_norm,
                            ocr_speaker=ocr_speaker_kr,
                            cand_speaker=pre_ln.speaker_kr,
                            allow_prefix=False,
                        )
                        if pre_score >= 0.85:
                            # Make sure an actual post-choice line isn't ALSO an exact match before rejecting
                            has_post_exact = False
                            for post_ln in ep_lines[cur_pos + 1 : min(len(ep_lines), cur_pos + 120)]:
                                if post_ln.kind in ("dialogue", "narration", "memorial") and post_ln.text_kr_norm == ocr_norm:
                                    has_post_exact = True
                                    break
                            if not has_post_exact:
                                return None

                # Build dynamic candidate set:
                #   1. Local sequential window [cur_pos - 2 .. cur_pos + 36]
                #   2. Every branch entry (`sg > 0`) & trunk rejoin (`sg == 0`) up to +150 lines
                #      (covers arbitrarily long 100+ line multi-choice branches cleanly!)
                window_lo = max(0, cur_pos - 2) if cur_pos >= 0 else 0
                window_hi = min(len(ep_lines), max((cur_pos if cur_pos >= 0 else -1) + 36, 20))
                scan_hi = min(len(ep_lines), max(window_hi, (cur_pos if cur_pos >= 0 else 0) + 150))

                branch_entry_indices: set[int] = set()
                extra_positions: list[int] = []
                if after_selection or cur_pos >= 0:
                    seen_sgs: set[int] = set()
                    trunk_added = 0
                    for p in range(max(0, cur_pos + 1), scan_hi):
                        cand_ln = ep_lines[p]
                        if cand_ln.kind not in ("dialogue", "narration", "memorial"):
                            continue
                        sg = int(cand_ln.selection_group or 0)
                        if sg > 0:
                            if sg not in seen_sgs:
                                seen_sgs.add(sg)
                                branch_entry_indices.add(cand_ln.line_idx)
                                if p >= window_hi:
                                    extra_positions.append(p)
                            elif after_selection and p >= window_hi and len(extra_positions) < 40:
                                # Include first few lines of long branches beyond window_hi
                                prev_same = sum(
                                    1 for ep_i in extra_positions if int(ep_lines[ep_i].selection_group or 0) == sg
                                )
                                if prev_same < 3:
                                    extra_positions.append(p)
                        elif sg == 0 and (seen_sgs or cur_sel > 0):
                            # Common trunk resumed after branches
                            if trunk_added == 0:
                                branch_entry_indices.add(cand_ln.line_idx)
                            if p >= window_hi:
                                extra_positions.append(p)
                            trunk_added += 1
                            if trunk_added >= 5:
                                break

                candidate_lines: list[ScenarioLine] = list(ep_lines[window_lo:window_hi])
                seen_pos = set(range(window_lo, window_hi))
                for p in extra_positions:
                    if p not in seen_pos:
                        seen_pos.add(p)
                        candidate_lines.append(ep_lines[p])

                # Dedicated exact match for genuine 1-char Korean lines (e.g. '음?', '냠.', '응?', '어?', '네!')
                if len(ocr_norm) == 1:
                    def _match_cur_1char() -> MatchResult | None:
                        if not after_selection and cur_pos >= 0:
                            cur_ln = ep_lines[cur_pos]
                            if cur_ln.kind in ("dialogue", "narration", "memorial") and cur_ln.text_kr_norm == ocr_norm:
                                if not (ocr_speaker_kr and cur_ln.speaker_kr) or self._speaker_similarity(
                                    ocr_speaker_kr, cur_ln.speaker_kr
                                ) >= 0.45:
                                    return MatchResult(line=cur_ln, score=0.95, method="seq_short_exact")
                        return None

                    if prefer_stay:
                        cur_hit = _match_cur_1char()
                        if cur_hit is not None:
                            return cur_hit

                    short_cands: list[ScenarioLine] = []
                    near_hi = min(len(ep_lines), max(0, cur_pos + 1) + 10)
                    near_ids: set[int] = set()
                    for ln in ep_lines[max(0, cur_pos + 1) : near_hi]:
                        short_cands.append(ln)
                        near_ids.add(ln.line_id)
                    for ln in candidate_lines:
                        if ln.line_idx in branch_entry_indices and ln.line_id not in near_ids:
                            short_cands.append(ln)
                            near_ids.add(ln.line_id)
                    for ln in short_cands:
                        if ln.kind not in ("dialogue", "narration", "memorial"):
                            continue
                        if ln.text_kr_norm != ocr_norm:
                            continue
                        # Never jump to unreachable sibling branch on a 1-char match unless after_selection
                        sg = int(ln.selection_group or 0)
                        if not after_selection and cur_sel > 0 and sg > 0 and sg != cur_sel:
                            continue
                        if ocr_speaker_kr and ln.speaker_kr:
                            if self._speaker_similarity(ocr_speaker_kr, ln.speaker_kr) < 0.45:
                                continue
                        return MatchResult(line=ln, score=0.96, method="seq_short_exact")
                    # Stay on current 1-char line cleanly instead of losing lock
                    if not prefer_stay:
                        cur_hit = _match_cur_1char()
                        if cur_hit is not None:
                            return cur_hit
                        # Single-char Hangul jamo typo rescue strictly on immediate next playable line
                        # or post-choice branch entry WITH confirmed speaker match (e.g. '흑'->'혹', '냠'->'남')
                        if ocr_speaker_kr:
                            jamo_cands: list[ScenarioLine] = []
                            for ln in short_cands:
                                if ln.kind not in ("dialogue", "narration", "memorial"):
                                    continue
                                if (
                                    (ln.line_idx == cur_idx + 1)
                                    or (ln.line_idx == next_playable_idx)
                                    or (after_selection and ln.line_idx in branch_entry_indices)
                                ):
                                    jamo_cands.append(ln)
                            for ln in jamo_cands:
                                if len(ln.text_kr_norm) != 1 or not ln.speaker_kr:
                                    continue
                                if self._speaker_similarity(ocr_speaker_kr, ln.speaker_kr) < 0.80:
                                    continue
                                jsim = self._kr_jamo_ratio(ocr_norm, ln.text_kr_norm)
                                if jsim >= 0.65:
                                    return MatchResult(line=ln, score=min(0.92, 0.78 + 0.14 * jsim), method="seq_short_jamo")
                    return None

                best_line: ScenarioLine | None = None
                best_score = 0.0
                best_method = ""
                best_is_pfx = False
                second_score = 0.0

                for ln in candidate_lines:
                    if ln.kind not in ("dialogue", "narration", "memorial"):
                        continue
                    dist = ln.line_idx - cur_idx
                    # Right after a choice menu, never let pre-choice line beat post-choice lines
                    if after_selection and dist <= 0:
                        continue
                    is_branch_entry = ln.line_idx in branch_entry_indices
                    sg = int(ln.selection_group or 0)
                    is_sibling_branch = (not after_selection) and cur_sel > 0 and sg > 0 and sg != cur_sel
                    # Allow early prefix matching on immediate next lines (+1..+5) AND every branch entry after a choice
                    is_immediate_next = ((0 < dist <= 5) and not is_sibling_branch) or (
                        after_selection and is_branch_entry
                    )
                    score, is_pfx = self._score_dialogue_pair(
                        ocr_norm,
                        ln.text_kr_norm,
                        ocr_speaker=ocr_speaker_kr,
                        cand_speaker=ln.speaker_kr,
                        allow_prefix=(allow_early_prefix and is_immediate_next),
                        allow_short_jamo=True,
                    )
                    if is_sibling_branch:
                        # Penalize unreachable sibling branch so identical replies across sg=1/sg=2
                        # never bounce from current line into the unchosen sibling branch, while still
                        # allowing recovery if user was on an ambiguous shared entry line.
                        score -= 0.04
                    elif dist == 0:
                        score += 0.05 if prefer_stay else 0.03
                    elif (
                        dist == 1
                        or ln.line_idx == next_playable_idx
                        or (after_selection and is_branch_entry)
                        or (cur_sel > 0 and sg == 0 and is_branch_entry)
                    ):
                        score += 0.045
                    elif 2 <= dist <= 4:
                        score += 0.02

                    if score > best_score:
                        second_score = best_score
                        best_score = score
                        best_line = ln
                        best_is_pfx = is_pfx
                        if ocr_norm == ln.text_kr_norm:
                            best_method = "seq_exact"
                        elif is_pfx:
                            best_method = "seq_prefix"
                        else:
                            best_method = "seq_fuzzy"
                    elif score > second_score:
                        second_score = score

                min_seq_thresh = 0.72 if len(ocr_norm) >= 5 else 0.78
                if best_line is not None and best_score >= min_seq_thresh:
                    # Ambiguous early-prefix guard: if two distinct candidates tie closely via
                    # early prefix while still typing out, wait ~80ms for stable OCR instead of guessing!
                    if allow_early_prefix and best_is_pfx and (best_score - second_score) < 0.025:
                        return None
                    return MatchResult(line=best_line, score=min(1.0, best_score), method=best_method)

        # Avoid noisy global lookup while text is still half-typed and very short
        if allow_early_prefix and len(ocr_norm) < 8:
            return None
        if len(ocr_norm) < 4:
            return None

        # --- Stage 2: Global SQLite n-gram lookup ---
        allowed_cats = self._allowed_categories(scope)
        grams = extract_ngrams(ocr_norm, n=3, max_grams=10)
        if not grams:
            return None

        with self._lock:
            conn = self._connect()
            gram_ph = ",".join("?" for _ in grams)
            cat_ph = ",".join("?" for _ in allowed_cats)
            cand_rows = conn.execute(
                f"""
                SELECT line_id, COUNT(*) AS hits
                FROM kr_ngrams
                WHERE gram IN ({gram_ph})
                  AND category IN ({cat_ph})
                GROUP BY line_id
                ORDER BY hits DESC
                LIMIT 80
                """,
                (*grams, *allowed_cats),
            ).fetchall()

            if not cand_rows:
                return None

            cand_ids = [int(r[0]) for r in cand_rows]
            id_ph = ",".join("?" for _ in cand_ids)
            full_rows = conn.execute(
                f"""
                SELECT
                    l.id, l.group_id, l.line_idx, l.category, l.selection_group, l.kind,
                    l.speaker_kr, l.speaker_jp, l.speaker_raw, l.speaker_club_jp,
                    l.expression, l.emotes_json,
                    l.text_kr, l.text_kr_norm, l.text_jp_raw, l.text_jp_clean,
                    l.voice_id, l.choices_json,
                    COALESCE(e.student_id, 0), COALESCE(e.title_kr, ''), COALESCE(e.title_jp, '')
                FROM lines l
                LEFT JOIN episodes e ON e.group_id = l.group_id
                WHERE l.id IN ({id_ph})
                """,
                cand_ids,
            ).fetchall()

        best_global: ScenarioLine | None = None
        best_global_score = 0.0
        for row in full_rows:
            ln = self._row_to_line(row)
            score, _ = self._score_dialogue_pair(
                ocr_norm,
                ln.text_kr_norm,
                ocr_speaker=ocr_speaker_kr,
                cand_speaker=ln.speaker_kr,
                allow_prefix=False,
            )
            # Slight preference for favor stories when identical generic line appears in both
            if ln.category == "favor":
                score += 0.025
            if score > best_global_score:
                best_global_score = score
                best_global = ln

        # Stricter threshold for short global queries to prevent accidental episode switches
        min_global_thresh = 0.78 if len(ocr_norm) >= 8 else 0.90
        if best_global is not None and best_global_score >= min_global_thresh:
            return MatchResult(line=best_global, score=min(1.0, best_global_score), method="global_ngram")
        return None

    def match_selection_ocr(
        self,
        ocr_center_kr: str,
        *,
        active_group_id: int,
        active_line_idx: int,
    ) -> MatchResult | None:
        """Detect whether an upcoming choice menu (`kind=='selection'`) is currently displayed."""
        ocr_norm = normalize_kr_for_match(ocr_center_kr)
        if not ocr_norm:
            return None
        ep_lines = self.get_episode_lines(active_group_id)
        if not ep_lines:
            return None

        cur_pos = self._find_line_pos(ep_lines, int(active_line_idx))
        if cur_pos < 0:
            cur_pos = max(0, min(len(ep_lines) - 1, int(active_line_idx)))

        # Collect nearby selections [cur_pos .. cur_pos + 8] plus nested selections starting a branch
        cands: list[ScenarioLine] = []
        seen_ids: set[int] = set()
        hi = min(len(ep_lines), cur_pos + 8)
        for ln in ep_lines[cur_pos:hi]:
            if ln.kind == "selection" and ln.choices:
                cands.append(ln)
                seen_ids.add(ln.line_id)

        if cur_pos < len(ep_lines) and ep_lines[cur_pos].kind == "selection":
            seen_sgs: set[int] = set()
            for ln in ep_lines[cur_pos + 1 : min(len(ep_lines), cur_pos + 60)]:
                sg = int(ln.selection_group or 0)
                if sg > 0 and sg not in seen_sgs:
                    seen_sgs.add(sg)
                    if ln.kind == "selection" and ln.choices and ln.line_id not in seen_ids:
                        cands.append(ln)
                        seen_ids.add(ln.line_id)
                elif sg == 0 and seen_sgs:
                    break

        best_match: MatchResult | None = None
        best_rank = -1.0
        for ln in cands:
            hits = 0
            best_sim = 0.0
            matched_chars = 0
            for ch in ln.choices:
                cn = normalize_kr_for_match(ch.text_kr)
                if not cn:
                    continue
                if len(cn) == 1:
                    if ocr_norm == cn or (len(ocr_norm) <= 3 and cn in ocr_norm):
                        hits += 1
                        matched_chars += len(cn)
                        best_sim = max(best_sim, 0.90)
                    continue
                if len(ocr_norm) < 2:
                    continue
                if cn in ocr_norm:
                    # Guard against a tiny 2-3 char upcoming choice (e.g. '미요……?' -> '미요')
                    # falsely matching as a random substring inside a much longer current choice
                    # (e.g. '아니그러면사실상미요가다하는')!
                    if len(cn) <= 3 and len(ocr_norm) > (len(cn) * 2 + 2):
                        continue
                    hits += 1
                    matched_chars += len(cn)
                    cov = min(1.0, len(cn) / float(max(1, len(ocr_norm))))
                    best_sim = max(best_sim, 0.88 + 0.12 * cov)
                else:
                    sim = difflib.SequenceMatcher(None, cn, ocr_norm).ratio()
                    # Also check partial overlap for multi-button center OCR
                    if len(cn) >= 4:
                        for i in range(0, max(1, len(ocr_norm) - len(cn) + 1), max(1, len(cn) // 3)):
                            sub = ocr_norm[i : i + len(cn) + 2]
                            sim = max(sim, difflib.SequenceMatcher(None, cn, sub).ratio())
                    elif len(cn) <= 3 and len(ocr_norm) <= 6:
                        jsim = self._kr_jamo_ratio(cn, ocr_norm)
                        if jsim >= 0.78:
                            sim = max(sim, jsim * 0.88)
                    best_sim = max(best_sim, sim)
                    if sim >= 0.72:
                        hits += 1
                        matched_chars += min(len(cn), len(ocr_norm))
            if hits >= 1 and best_sim >= 0.75:
                total_cov = min(1.0, matched_chars / float(max(1, len(ocr_norm))))
                # Rank primarily by similarity + OCR text coverage + button hit count.
                # Only use a tiny forward tie-breaker (0.002) when coverage & similarity truly tie
                # (so consecutive identical/near-identical selections advance cleanly without letting
                # a short future choice ever hijack a longer current choice!).
                rank = best_sim + 0.12 * total_cov + 0.04 * min(hits, 3) + (
                    0.002 if ln.line_idx > int(active_line_idx) else 0.0
                )
                if rank > best_rank:
                    best_rank = rank
                    best_match = MatchResult(line=ln, score=min(1.0, best_sim), method="selection")
        return best_match

    @staticmethod
    def _allowed_categories(scope: str) -> tuple[str, ...]:
        s = str(scope or SCOPE_FAVOR).strip().lower()
        if s == SCOPE_ALL:
            return ("favor", "main", "other")
        if s == SCOPE_FAVOR_AND_MAIN:
            return ("favor", "main")
        return ("favor",)
