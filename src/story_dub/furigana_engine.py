"""
Japanese Yomigana (Furigana) Engine for Blue Archive Story Text
---------------------------------------------------------------
Combines:
  1. Official Blue Archive inline ruby tags (`[ruby=よみ]漢字[/ruby]` and `｜漢字《よみ》`),
     with sanity-guards for known malformed official ruby spans.
  2. SchaleDB Japanese student family/personal name readings (`FamilyNameRuby` /
     `PersonalNameRuby`) so character names (e.g. 陸八魔→りくはちま, 杏山→きょうやま)
     always get authentic canonical readings.
  3. Curated reading overrides (`reading_overrides.json` + built-in Blue Archive terms).
  4. SudachiPy (SplitMode.C long-unit tokenizer + core dictionary) with okurigana
     alignment so furigana sits strictly above kanji runs (e.g. `食べる` -> `食[た]べる`).

Returns structured `RubySegment(surface, reading)` lists for direct pixel-accurate
Canvas ruby rendering, plus plain-text and bracket helpers.
"""

from __future__ import annotations

import json
import re
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

KANJI_CLASS = r"\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff々〆ヵヶ"
_KANJI_RE = re.compile(f"[{KANJI_CLASS}]")
_RUN_RE = re.compile(f"[{KANJI_CLASS}]+|[^{KANJI_CLASS}]+")

# Game tags: [ruby=reading]surface[/ruby], ｜surface《reading》, [RRGGBB]color[-], [USERNAME]
_GAME_RUBY_RE = re.compile(r"\[ruby=([^\]]+?)\](.*?)\[/ruby\]", re.DOTALL)
_STRAY_RUBY_TAG_RE = re.compile(r"\[/?ruby(?:=[^\]]*)?\]", re.IGNORECASE)
_OFFICIAL_PIPE_RUBY_RE = re.compile(r"｜([^｜《》]+)《([^《》]+)》")
_GAME_CTRL_TAG_RE = re.compile(
    r"\[(?:wa:\d+|c|ns|log(?:=[^\]]*)?|/log|[0-9a-fA-F]{6}|[0-9a-fA-F]{8}|-|[bBiIuUsS]|/[bBiIuUsS])\]",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"</?(?:color|size|b|i|u|ruby|rt|rp|br)[^>]*>", re.IGNORECASE)
_RUBY_EDGE_PUNCT_RE = re.compile(r"^([…・、。！？「」『』\s　]+)?(.+?)([…・、。！？「」『』\s　]+)?$")
_TRAILING_PROLONG_RE = re.compile(r"([ーっッ]+)$")

# Built-in curated readings (Blue Archive domain + common Sudachi pitfalls)
DEFAULT_READING_OVERRIDES: dict[str, str] = {
    "私": "わたし",
    "一発": "いっぱつ",
    "何曜日": "なんようび",
    "明日": "あした",
    "身体": "からだ",
    "二人": "ふたり",
    "一人": "ひとり",
    "貴方": "あなた",
    "何故": "なぜ",
    "生徒会長": "せいとかいちょう",
    "連邦生徒会": "れんぽうせいとかい",
    "風紀委員会": "ふうきいいんかい",
    "風紀委員長": "ふうきいいんちょう",
    "便利屋": "べんりや",
    "美食研究会": "びしょくけんきゅうかい",
    "補習授業部": "ほしゅうじゅぎょうぶ",
    "対策委員会": "たいさくいいんかい",
    "給食部": "きゅうしょくぶ",
    "万魔殿": "パンデモニウム・ソサエティー",
    "百鬼夜行": "ひゃっきやこう",
    "山海経": "さんかいきょう",
    "赤冬": "あかふゆ",
    "先生": "せんせい",
    "大人": "おとな",
    "今日": "きょう",
    "昨日": "きのう",
    "今夜": "こんや",
    "今年": "ことし",
    "本当": "ほんとう",
    "大丈夫": "だいじょうぶ",
    "一日": "いちにち",
    "一生懸命": "いっしょうけんめい",
    "放課後": "ほうかご",
    "夏休み": "なつやすみ",
    "学園": "がくえん",
}


@dataclass(frozen=True)
class RubySegment:
    """Single visual unit: either plain text (`reading == ""`) or kanji with ruby."""

    surface: str
    reading: str = ""

    @property
    def is_newline(self) -> bool:
        return self.surface == "\n"


def kata2hira(text: str) -> str:
    """Convert Katakana characters (ァ-ヶ) to Hiragana."""
    return "".join(
        chr(ord(ch) - 0x60) if "\u30a1" <= ch <= "\u30f6" else ch
        for ch in str(text or "")
    )


def has_kanji(text: str) -> bool:
    return bool(_KANJI_RE.search(str(text or "")))


def clean_ba_jp_text(
    raw_text: str,
    *,
    username_replacement: str = "先生",
    keep_ruby_tags: bool = True,
) -> str:
    """Normalize raw Blue Archive `text_jp` string for display or TTS."""
    s = str(raw_text or "")
    if not s:
        return ""
    # Line breaks encoded as `#n`
    s = s.replace("#n", "\n")
    # Strip Unity/NGUI hex color, timing `[wa:800]`, and control tags FIRST (even inside [ruby=...])
    s = _GAME_CTRL_TAG_RE.sub("", s)
    s = _HTML_TAG_RE.sub("", s)
    # Replace [USERNAME] placeholder cleanly (case-insensitive, avoiding "先生先生" / "〇〇先生先生")
    uname = str(username_replacement or "先生").strip() or "先生"
    if uname.endswith("先生"):
        s = re.sub(r"\[USERNAME\]\s*先生", lambda _m: uname, s, flags=re.IGNORECASE)
    s = re.sub(r"\[USERNAME\]", lambda _m: uname, s, flags=re.IGNORECASE)

    if not keep_ruby_tags:
        s = _GAME_RUBY_RE.sub(r"\2", s)
        s = _OFFICIAL_PIPE_RUBY_RE.sub(r"\1", s)
        s = _STRAY_RUBY_TAG_RE.sub("", s)

    # Collapse spaces around explicit newlines while keeping line breaks
    lines = [ln.strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def clean_jp_for_tts(raw_text: str, *, username_replacement: str = "先生") -> str:
    """Produce clean spoken Japanese text for Fish Audio TTS (no ruby tags, no markup)."""
    s = clean_ba_jp_text(raw_text, username_replacement=username_replacement, keep_ruby_tags=False)
    # Convert line breaks to gentle spoken pauses if not already punctuated
    parts = [p.strip() for p in s.splitlines() if p.strip()]
    out = ""
    for part in parts:
        if not out:
            out = part
        elif out[-1] in "。！？…—―ー、,.!?」』）)":
            out += " " + part
        else:
            out += "、" + part
    return out.strip()


def _normalize_ruby_key(reading: str) -> str:
    return re.sub(r"[・･\s　]+", "", kata2hira(str(reading or "").strip()))


def _sanitize_official_ruby(
    surface: str,
    reading: str,
    *,
    reading_to_terms: dict[str, list[str]] | None = None,
) -> list[tuple[str, str]]:
    """
    Guard against occasional malformed game ruby tags such as:
      - `今[ruby=パンデモニウムソサエティー]日は「万魔殿」のや[/ruby]つら`
      - `[ruby=パンデモニウム・ソサエティー]況なのに万魔殿のマコト[/ruby]`
      - `[ruby=すなおおかみ]  砂狼シ[/ruby]ロコ`
    where Unity NGUI scripts widened the ruby span beyond the target kanji term.
    """
    surf = str(surface or "")
    rd = str(reading or "").strip()
    if not surf or not rd:
        return [(surf, "")]

    # 1. Detect malformed span wrapping a quoted term + stray text outside quotes
    m = re.match(r"^([^「『]*)([「『])([^」』]+)([」』])(.*)$", surf)
    if m and (m.group(1) or m.group(5)) and has_kanji(m.group(3)):
        out: list[tuple[str, str]] = []
        if m.group(1):
            out.append((m.group(1), ""))
        out.append((m.group(2), ""))
        out.append((m.group(3), rd))
        out.append((m.group(4), ""))
        if m.group(5):
            out.append((m.group(5), ""))
        return out

    # 2. Detect widened NGUI span containing a known fixed-reading term whose reading matches `rd`
    #    (e.g. `万魔殿` inside `況なのに万魔殿のマコト` or `砂狼` inside `  砂狼シ`)
    if reading_to_terms:
        rd_key = _normalize_ruby_key(rd)
        terms = reading_to_terms.get(rd_key)
        if terms:
            for term in terms:
                if term != surf and term in surf:
                    idx = surf.find(term)
                    out_t: list[tuple[str, str]] = []
                    if idx > 0:
                        out_t.append((surf[:idx], ""))
                    out_t.append((term, rd))
                    end_idx = idx + len(term)
                    if end_idx < len(surf):
                        out_t.append((surf[end_idx:], ""))
                    return out_t

    # 3. Peel stray leading/trailing punctuation/spaces from a word-level ruby span
    #    (skip emphasis dots like `・` and full-sentence glosses containing spaces/sentence punctuation)
    is_emphasis_dots = set(rd).issubset({"・", "･", ".", "。", " ", "　", "●", "•"})
    if not is_emphasis_dots and not any(ch in rd for ch in ("。", "？", "！", "?", "!")):
        em = _RUBY_EDGE_PUNCT_RE.match(surf)
        if em and (em.group(1) or em.group(3)) and has_kanji(em.group(2)):
            # Only peel if the quotes are balanced or punctuation is strictly outside
            lead = em.group(1) or ""
            core = em.group(2)
            trail = em.group(3) or ""
            # Don't split intentional quoted title glosses like `「RULE BOOK」` or `「全ては虚しいものである」`
            # unless there's non-quote punctuation/whitespace around them.
            if not (lead in ("「", "『") and trail in ("」", "』")):
                out_p: list[tuple[str, str]] = []
                if lead:
                    out_p.append((lead, ""))
                out_p.append((core, rd))
                if trail:
                    out_p.append((trail, ""))
                return out_p

    return [(surf, rd)]


def align_okurigana(surface: str, reading: str) -> list[RubySegment]:
    """
    Split `('食べる', 'たべる')` -> `[RubySegment('食', 'た'), RubySegment('べる', '')]`.
    Handles trailing prolonged vowels/sokuon dropped by Sudachi (`頑張れー` / `がんばれ`).
    Falls back to a single segment over the whole surface if alignment is ambiguous.
    """
    if not surface:
        return []
    rd = str(reading or "").strip()
    if not has_kanji(surface) or not rd or rd == "*":
        return [RubySegment(surface, "")]
    # If reading is identical in hiragana, no ruby needed
    if kata2hira(surface) == kata2hira(rd):
        return [RubySegment(surface, "")]

    parts = _RUN_RE.findall(surface)
    if len(parts) == 1:
        return [RubySegment(surface, rd)]

    rd_hira = kata2hira(rd)
    pat = "".join(
        "(.+?)" if _KANJI_RE.match(p) else "(" + re.escape(kata2hira(p)) + ")"
        for p in parts
    )
    m = re.fullmatch(pat, rd_hira)
    if m:
        segs: list[RubySegment] = []
        for p, g in zip(parts, m.groups()):
            if _KANJI_RE.match(p):
                segs.append(RubySegment(p, g))
            else:
                segs.append(RubySegment(p, ""))
        return segs

    # Handle trailing `ー`/`っ`/`ッ` dropped by Sudachi reading_form() (e.g. `頑張れー` -> `がんばれ`)
    m_trail = _TRAILING_PROLONG_RE.search(surface)
    if m_trail and not rd_hira.endswith(kata2hira(m_trail.group(1))):
        stem = surface[: m_trail.start()]
        suffix = m_trail.group(1)
        if stem and has_kanji(stem):
            stem_segs = align_okurigana(stem, rd)
            if stem_segs:
                if not stem_segs[-1].reading:
                    stem_segs[-1] = RubySegment(stem_segs[-1].surface + suffix, "")
                else:
                    stem_segs.append(RubySegment(suffix, ""))
                return stem_segs

    # Fallback: peel matching non-kanji prefix/suffix from outer edges (only if pure kana match)
    if not _KANJI_RE.match(parts[0]):
        p0 = kata2hira(parts[0])
        if rd_hira.startswith(p0) and len(rd_hira) > len(p0):
            return [RubySegment(parts[0], "")] + align_okurigana(surface[len(parts[0]) :], rd[len(p0) :])
    if not _KANJI_RE.match(parts[-1]):
        pn = kata2hira(parts[-1])
        if rd_hira.endswith(pn) and len(rd_hira) > len(pn):
            return align_okurigana(surface[: -len(parts[-1])], rd[: -len(pn)]) + [RubySegment(parts[-1], "")]

    return [RubySegment(surface, rd)]


def load_fixed_readings(
    *,
    gamedata_dirs: Iterable[Path] = (),
    override_files: Iterable[Path] = (),
) -> dict[str, str]:
    """Build combined fixed reading dictionary from defaults, SchaleDB JP students, and overrides."""
    fixed: dict[str, str] = dict(DEFAULT_READING_OVERRIDES)

    for gd in gamedata_dirs:
        if not gd:
            continue
        gd_p = Path(gd)
        if not gd_p.is_dir():
            continue
        schale_jp = gd_p / "schale_jp_students.json"
        if schale_jp.is_file():
            try:
                raw = json.loads(schale_jp.read_text(encoding="utf-8"))
                items = raw.values() if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                for stu in items:
                    if not isinstance(stu, dict):
                        continue
                    for min_len, base, ruby in (
                        (1, stu.get("FamilyName"), stu.get("FamilyNameRuby")),
                        (2, stu.get("PersonalName"), stu.get("PersonalNameRuby")),
                    ):
                        b = str(base or "").strip()
                        r = str(ruby or "").strip()
                        if b and r and has_kanji(b) and len(b) >= min_len:
                            fixed[b] = kata2hira(r)
            except Exception:
                pass

    for ov_path in override_files:
        if not ov_path:
            continue
        ov_p = Path(ov_path)
        if not ov_p.is_file():
            continue
        try:
            ov = json.loads(ov_p.read_text(encoding="utf-8"))
            if isinstance(ov, dict):
                for k, v in ov.items():
                    if not str(k).startswith("_") and str(k).strip() and str(v).strip():
                        fixed[str(k).strip()] = str(v).strip()
        except Exception:
            pass

    return fixed


class FuriganaEngine:
    """Thread-safe Japanese furigana annotator powered by SudachiPy + BA reading tables."""

    def __init__(
        self,
        *,
        fixed_readings: dict[str, str] | None = None,
        gamedata_dirs: Iterable[Path] = (),
        override_files: Iterable[Path] = (),
    ) -> None:
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._split_mode: Any = None
        self._sudachi_failed = False

        merged = load_fixed_readings(
            gamedata_dirs=gamedata_dirs,
            override_files=override_files,
        )
        if fixed_readings:
            merged.update(fixed_readings)
        self._single: dict[str, str] = {k: v for k, v in merged.items() if len(k) == 1}
        self._multi: dict[str, str] = dict(
            sorted(((k, v) for k, v in merged.items() if len(k) > 1), key=lambda kv: -len(kv[0]))
        )
        self._multi_re = (
            re.compile("|".join(re.escape(k) for k in self._multi))
            if self._multi
            else None
        )
        # Reverse lookup (normalized reading -> multi-char kanji terms, longest first)
        # for splitting widened official NGUI ruby spans like `況なのに万魔殿のマコト` -> `万魔殿`.
        r2t: dict[str, list[str]] = {}
        for term, rd_val in self._multi.items():
            if not has_kanji(term):
                continue
            rk = _normalize_ruby_key(rd_val)
            if rk:
                r2t.setdefault(rk, []).append(term)
        for rk in r2t:
            r2t[rk].sort(key=len, reverse=True)
        self._reading_to_terms: dict[str, list[str]] = r2t
        self._cache: dict[str, tuple[RubySegment, ...]] = {}

    def _ensure_tokenizer(self) -> tuple[Any, Any]:
        if self._tokenizer is not None or self._sudachi_failed:
            return self._tokenizer, self._split_mode
        with self._lock:
            if self._tokenizer is not None or self._sudachi_failed:
                return self._tokenizer, self._split_mode
            try:
                from sudachipy import dictionary, tokenizer

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._tokenizer = dictionary.Dictionary(dict="core").create()
                self._split_mode = tokenizer.Tokenizer.SplitMode.C
            except Exception:
                self._sudachi_failed = True
        return self._tokenizer, self._split_mode

    @property
    def is_sudachi_available(self) -> bool:
        tok, _ = self._ensure_tokenizer()
        return tok is not None

    def _annotate_plain_mecab(self, text: str) -> list[RubySegment]:
        if not text:
            return []
        if not has_kanji(text):
            return [RubySegment(text, "")]
        tok, mode = self._ensure_tokenizer()
        if tok is None:
            return [RubySegment(text, "")]

        out: list[RubySegment] = []
        with self._lock:
            morphemes = list(tok.tokenize(text, mode))
        for m in morphemes:
            surf = m.surface()
            if not surf:
                continue
            if not has_kanji(surf):
                out.append(RubySegment(surf, ""))
                continue
            if surf in self._single:
                reading = self._single[surf]
            else:
                reading = kata2hira(m.reading_form() or "")
            out.extend(align_okurigana(surf, reading))
        return out

    def _annotate_plain(self, text: str) -> list[RubySegment]:
        if not text:
            return []
        if not has_kanji(text):
            return [RubySegment(text, "")]
        if self._multi_re is None:
            return self._annotate_plain_mecab(text)

        out: list[RubySegment] = []
        pos = 0
        for m in self._multi_re.finditer(text):
            if m.start() > pos:
                out.extend(self._annotate_plain_mecab(text[pos:m.start()]))
            matched = m.group(0)
            out.extend(align_okurigana(matched, self._multi[matched]))
            pos = m.end()
        if pos < len(text):
            out.extend(self._annotate_plain_mecab(text[pos:]))
        return out

    def _annotate_line(self, line: str) -> list[RubySegment]:
        """Annotate a single line (no newlines), preserving official game ruby tags first."""
        if not line:
            return []
        # Combine both [ruby=r]s[/ruby] and ｜s《r》 spans in order of appearance
        spans: list[tuple[int, int, str, str]] = []
        for m in _GAME_RUBY_RE.finditer(line):
            spans.append((m.start(), m.end(), m.group(2), m.group(1)))
        for m in _OFFICIAL_PIPE_RUBY_RE.finditer(line):
            spans.append((m.start(), m.end(), m.group(1), m.group(2)))
        spans.sort(key=lambda x: x[0])

        out: list[RubySegment] = []
        pos = 0
        for start, end, surf, rd in spans:
            if start < pos:
                continue
            if start > pos:
                plain_chunk = _STRAY_RUBY_TAG_RE.sub("", line[pos:start])
                out.extend(self._annotate_plain(plain_chunk))
            for sub_surf, sub_rd in _sanitize_official_ruby(
                surf,
                rd,
                reading_to_terms=self._reading_to_terms,
            ):
                if sub_rd:
                    out.append(RubySegment(sub_surf, sub_rd))
                else:
                    plain_sub = _STRAY_RUBY_TAG_RE.sub("", sub_surf)
                    out.extend(self._annotate_plain(plain_sub))
            pos = end
        if pos < len(line):
            tail_chunk = _STRAY_RUBY_TAG_RE.sub("", line[pos:])
            out.extend(self._annotate_plain(tail_chunk))

        # Coalesce adjacent plain segments (reading == "") for cleaner rendering
        merged: list[RubySegment] = []
        for seg in out:
            if not seg.surface:
                continue
            if merged and not merged[-1].reading and not seg.reading and not seg.is_newline and not merged[-1].is_newline:
                merged[-1] = RubySegment(merged[-1].surface + seg.surface, "")
            else:
                merged.append(seg)
        return merged

    def annotate_segments(
        self,
        raw_jp_text: str,
        *,
        username_replacement: str = "先生",
    ) -> list[RubySegment]:
        """Convert raw Blue Archive Japanese text into a list of `RubySegment`s."""
        cleaned = clean_ba_jp_text(
            raw_jp_text,
            username_replacement=username_replacement,
            keep_ruby_tags=True,
        )
        if not cleaned:
            return []
        with self._lock:
            cached = self._cache.get(cleaned)
            if cached is not None:
                return list(cached)

        result: list[RubySegment] = []
        lines = cleaned.splitlines()
        for idx, ln in enumerate(lines):
            if idx > 0:
                result.append(RubySegment("\n", ""))
            result.extend(self._annotate_line(ln))

        with self._lock:
            if len(self._cache) >= 2048:
                self._cache.clear()
            self._cache[cleaned] = tuple(result)
        return result

    def annotate_inline_brackets(
        self,
        raw_jp_text: str,
        *,
        username_replacement: str = "先生",
    ) -> str:
        """Format annotated text as `漢字(かんじ)` for logs, tests, or plain fallbacks."""
        segs = self.annotate_segments(raw_jp_text, username_replacement=username_replacement)
        parts: list[str] = []
        for seg in segs:
            if seg.is_newline:
                parts.append("\n")
            elif seg.reading:
                parts.append(f"{seg.surface}({seg.reading})")
            else:
                parts.append(seg.surface)
        return "".join(parts)
