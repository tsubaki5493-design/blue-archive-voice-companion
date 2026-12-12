r"""
Gemini Web Subscription Japanese -> Korean Story Batch Translator & Persistent Cache
------------------------------------------------------------------------------------
Translates authentic Blue Archive Japanese scenario lines (`text_jp`) into faithful,
1:1-aligned Korean subtitles using the user's already-logged-in MomoTalk Gemini Web
subscription session (`BrowserGeminiBackend.run_background_prompt` on a hidden CDP tab,
$0 extra API billing).

Design highlights:
  - Quota-smart episode batching: instead of 1 request per line (~60-80 requests/ep),
    translates an urgent front window (~16 items from current line) first for rapid
    ~5-10s arrival, then translates the rest of the episode in ~32-item chunks (~2-3
    requests per full episode, >95% quota savings while preserving full story context).
  - Never feeds official Korean localization (`text_kr`) into the prompt, preventing
    localized drift from leaking into the Japanese-aligned translation.
  - Permanent SQLite cache under:
      %LOCALAPPDATA%\VoiceCompanionData\cache\story_dub\gemini_kr_cache.sqlite3
    Re-reading any cached episode uses 0 Gemini quota and 0ms latency.
  - Strictly non-intrusive: boots the hidden browser off-screen with
    `show_if_ready=False, allow_interactive_login=False` so Steam Blue Archive never
    loses focus, and falls back gracefully to official Korean on any error.
"""

from __future__ import annotations

import hashlib
import inspect
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.story_dub.furigana_engine import clean_ba_jp_text
from src.story_dub.scenario_db import ScenarioLine
from src.utils.app_paths import get_cache_dir

KR_SOURCE_GEMINI_FAITHFUL = "gemini_faithful"
KR_SOURCE_GEMINI_LITERAL = "gemini_literal"
KR_SOURCE_OFFICIAL = "official_kr"

VALID_KR_SOURCES: tuple[str, ...] = (
    KR_SOURCE_GEMINI_FAITHFUL,
    KR_SOURCE_GEMINI_LITERAL,
    KR_SOURCE_OFFICIAL,
)

KR_SOURCE_LABELS: tuple[tuple[str, str], ...] = (
    (KR_SOURCE_GEMINI_FAITHFUL, "✨ Gemini 일본어 원문 밀착 번역 (구독 · 추천)"),
    (KR_SOURCE_GEMINI_LITERAL, "📖 Gemini 일본어 학습용 직역 (구독)"),
    (KR_SOURCE_OFFICIAL, "📜 게임 공식 한국어 원문 (번역 미사용 · 지연 0초)"),
)

STORY_GEMINI_MODEL_FOLLOW_APP = "follow_app"

STORY_GEMINI_MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    (STORY_GEMINI_MODEL_FOLLOW_APP, "🔗 모모톡 모델 따름"),
    ("auto", "✨ Auto (자동)"),
    ("hydrogen", "💬 4 Hydrogen (빠름)"),
    ("neon_4", "⚡ 4 Neon (Pro/Ultra)"),
    ("carbon_4", "🏆 4 카본 (Ultra)"),
)

VALID_STORY_GEMINI_MODELS: tuple[str, ...] = tuple(code for code, _ in STORY_GEMINI_MODEL_CHOICES)

STORY_GEMINI_THINKING_CHOICES: tuple[tuple[str, str], ...] = (
    ("low", "⚡ 낮음 (빠름·추천)"),
    ("medium", "⚖️ 보통 (균형)"),
    ("high", "💎 높음 (꼼꼼)"),
)

VALID_STORY_GEMINI_THINKING_LEVELS: tuple[str, ...] = tuple(
    code for code, _ in STORY_GEMINI_THINKING_CHOICES
)

_FIRST_CHUNK_ITEMS = 16
_NEXT_CHUNK_ITEMS = 32
_CONTEXT_LOOKBACK_LINES = 3
_ERROR_COOLDOWN_SEC = 45.0
_MAX_REPAIR_PASSES = 1

_TRANS_EARLY_END_SENTINEL: dict[str, Any] = {
    "start_re": r"^\s*===+\s*번역\s*시작\s*===+\s*$",
    "end_re": r"^\s*===+\s*번역\s*끝\s*===+\s*$",
    "min_chars": 8,
}

_RE_BLOCK_EXTRACT = re.compile(
    r"===+\s*번역\s*시작\s*===+\s*(.*?)\s*===+\s*번역\s*끝\s*===+",
    re.DOTALL,
)
_RE_BLOCK_START = re.compile(r"===+\s*번역\s*시작\s*===+")
_RE_BLOCK_END = re.compile(r"===+\s*번역\s*끝\s*===+")
_RE_LINE_ITEM = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|`)?[\[\［【](\d+(?::\d+)?)[\]\］】](?:\*\*|`)?(?:\s*[:：]\s*|\s+-\s+|\s*)(.*)$"
)
_RE_HANGUL = re.compile(r"[가-힣]")
_RE_JP_KANA = re.compile(r"[\u3040-\u309f\u30a1-\u30fc]")
_RE_JP_HIRAGANA = re.compile(r"[\u3040-\u309f]")
_RE_JP_KANJI = re.compile(r"[\u4e00-\u9fff]")
_RE_CODE_FENCE_LINE = re.compile(r"^\s*```")
_RE_HR_LINE = re.compile(r"^\s*[-*_]{3,}\s*$")
_RE_NOTE_LINE = re.compile(r"^\s*(?:참고|주석|메모|노트|Note|※)\s*[:：]", re.IGNORECASE)
_RE_LOG_TAG = re.compile(r"\[/?log(?:=[^\]]*)?\]", re.IGNORECASE)
_RE_SAFE_MODEL_CODE = re.compile(r"^[A-Za-z0-9._:@/-]{1,64}$")
_NON_GEMINI_MODEL_PREFIXES = ("claude", "sonnet", "opus", "haiku", "gpt", "chatgpt", "o1", "o3", "o4")

_BA_GLOSSARY_HINT = (
    "先生=선생님, キヴォトス=키보토스, シャーレ=샬레, 連邦生徒会=총학생회, "
    "アビドス=아비도스, ゲヘナ=게헨나, トリニティ=트리니티, ミレニアム=밀레니엄, "
    "百鬼夜行=백귀야행, 山海経=산해경, レッドウィンター=붉은겨울, ヴァルキューレ=발키리, アリウス=아리우스, "
    "便利屋68=흥신소 68, 対策委員会=대책위원회, 風紀委員会=선도부, 美食研究会=미식연구회, "
    "給食部=급양부, 万魔殿=만마전, ティーパーティー=티파티, 正義実現委員会=정의실현부, "
    "補習授業部=보충수업부, シスターフッド=시스터후드, セミナー=세미나, ゲーム開発部=게임개발부, "
    "ヴェリタス=베리타스, エンジニア部=엔지니어부, C&C=C&C"
)


def is_gemini_kr_source(source: str) -> bool:
    return str(source or "").strip() in (KR_SOURCE_GEMINI_FAITHFUL, KR_SOURCE_GEMINI_LITERAL)


def is_safe_story_gemini_model_code(code: str) -> bool:
    c = str(code or "").strip()
    if not c:
        return False
    if c in VALID_STORY_GEMINI_MODELS:
        return True
    if not _RE_SAFE_MODEL_CODE.match(c):
        return False
    low = c.lower()
    if any(low.startswith(p) for p in _NON_GEMINI_MODEL_PREFIXES):
        return False
    return True


def get_story_gemini_model_choices(app_cfg: dict[str, Any] | None = None) -> list[tuple[str, str]]:
    """Return built-in Gemini Web model choices plus any custom synced `app.cfg['web_models']`."""
    choices: list[tuple[str, str]] = list(STORY_GEMINI_MODEL_CHOICES)
    seen: set[str] = {code for code, _ in choices}
    raw_web = (app_cfg or {}).get("web_models") or []
    if isinstance(raw_web, (list, tuple)):
        for entry in raw_web:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            code = str(entry[0] or "").strip()
            label = str(entry[1] or "").strip()
            if not code or not label or code in seen:
                continue
            if not is_safe_story_gemini_model_code(code):
                continue
            seen.add(code)
            choices.append((code, label))
    return choices


def _normalize_legacy_gemini_web_model(code: str, level: str) -> tuple[str, str]:
    """Normalize legacy combined Gemini browser model codes cleanly."""
    clean_code = str(code or "hydrogen").strip() or "hydrogen"
    clean_lvl = str(level or "low").strip().lower()
    if clean_lvl == "xhigh":
        clean_lvl = "high"
    try:
        from src.controller.llm_stream_parsers import split_legacy_browser_model

        norm_m, norm_l = split_legacy_browser_model(clean_code, clean_lvl or "low")
        if norm_l == "xhigh":
            norm_l = "high"
        return norm_m, norm_l if norm_l in VALID_STORY_GEMINI_THINKING_LEVELS else "low"
    except Exception:
        return clean_code, clean_lvl if clean_lvl in VALID_STORY_GEMINI_THINKING_LEVELS else "low"


def resolve_story_gemini_model_and_thinking(
    selected_model: str,
    selected_thinking: str,
    app_cfg: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Resolve effective `(model_code, thinking_level)` honoring `follow_app` and custom `web_models`."""
    cfg = app_cfg if isinstance(app_cfg, dict) else {}
    sel_m = str(selected_model or STORY_GEMINI_MODEL_FOLLOW_APP).strip()
    valid_codes = {code for code, _ in get_story_gemini_model_choices(cfg)}

    if sel_m == STORY_GEMINI_MODEL_FOLLOW_APP or not sel_m or (
        sel_m not in valid_codes and not is_safe_story_gemini_model_code(sel_m)
    ):
        raw_model = str(cfg.get("gemini_browser_model") or "hydrogen").strip() or "hydrogen"
    else:
        raw_model = sel_m

    t_level = str(selected_thinking or "").strip().lower()
    if t_level == "xhigh":
        t_level = "high"
    if t_level not in VALID_STORY_GEMINI_THINKING_LEVELS:
        t_level = str(cfg.get("gemini_thinking_level") or "low").strip().lower()
        if t_level == "xhigh":
            t_level = "high"
        if t_level not in VALID_STORY_GEMINI_THINKING_LEVELS:
            t_level = "low"

    model_code, norm_lvl = _normalize_legacy_gemini_web_model(raw_model, t_level)
    if t_level in VALID_STORY_GEMINI_THINKING_LEVELS:
        eff_level = t_level
    else:
        eff_level = norm_lvl
    return model_code, eff_level


def clean_jp_for_translation(text_jp_raw: str, *, username_jp: str = "先生") -> str:
    """Normalize official Japanese text cleanly for translation & deterministic cache hashing."""
    pre = _RE_LOG_TAG.sub("", str(text_jp_raw or ""))
    s = clean_ba_jp_text(
        pre,
        username_replacement=(username_jp or "先生").strip() or "先生",
        keep_ruby_tags=False,
    )
    s = _RE_LOG_TAG.sub("", s)
    # Collapse excess spaces while keeping intentional line breaks compact
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def compute_jp_hash(style: str, jp_clean: str) -> str:
    payload = f"{style.strip()}|{jp_clean}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def get_default_translation_cache_path() -> Path:
    d = get_cache_dir() / "story_dub"
    d.mkdir(parents=True, exist_ok=True)
    return d / "gemini_kr_cache.sqlite3"


@dataclass(frozen=True)
class TranslationItem:
    group_id: int
    line_idx: int
    sub_idx: int          # -1 for main dialogue/narration/memorial, 0..N for choice items
    key: str              # e.g. "14" or "15:0"
    kind: str             # 'dialogue' | 'narration' | 'memorial' | 'selection'
    speaker_jp: str
    speaker_kr: str
    jp_clean: str
    jp_hash: str


class StoryTranslationCache:
    """Thread-safe persistent SQLite cache for Gemini JP->KR story translations."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else get_default_translation_cache_path()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    group_id INTEGER NOT NULL,
                    line_idx INTEGER NOT NULL,
                    sub_idx INTEGER NOT NULL,
                    style TEXT NOT NULL,
                    jp_hash TEXT NOT NULL,
                    text_kr TEXT NOT NULL,
                    model_used TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (group_id, line_idx, sub_idx, style, jp_hash)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trans_ep_style ON translations(group_id, style)"
            )
            conn.commit()
            self._conn = conn
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def __enter__(self) -> "StoryTranslationCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_episode_map(self, group_id: int, style: str) -> dict[tuple[int, int, str], str]:
        """Return `{(line_idx, sub_idx, jp_hash): text_kr}` for an episode+style."""
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                """
                SELECT line_idx, sub_idx, jp_hash, text_kr
                FROM translations
                WHERE group_id = ? AND style = ?
                """,
                (int(group_id), str(style)),
            ).fetchall()
            return {(int(r[0]), int(r[1]), str(r[2])): str(r[3]) for r in rows}

    def get_one(self, group_id: int, line_idx: int, sub_idx: int, style: str, jp_hash: str) -> str | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                """
                SELECT text_kr FROM translations
                WHERE group_id = ? AND line_idx = ? AND sub_idx = ? AND style = ? AND jp_hash = ?
                LIMIT 1
                """,
                (int(group_id), int(line_idx), int(sub_idx), str(style), str(jp_hash)),
            ).fetchone()
            return str(row[0]) if row else None

    def put_many(
        self,
        entries: list[tuple[int, int, int, str, str, str]],
        *,
        model_used: str = "",
    ) -> int:
        """
        Upsert `[(group_id, line_idx, sub_idx, style, jp_hash, text_kr), ...]`.
        Returns number of rows written.
        """
        if not entries:
            return 0
        now = time.time()
        rows = [
            (int(gid), int(lidx), int(sidx), str(st), str(jh), str(kr), str(model_used), now)
            for gid, lidx, sidx, st, jh, kr in entries
            if str(kr or "").strip()
        ]
        if not rows:
            return 0
        with self._lock:
            conn = self._connect()
            conn.executemany(
                """
                INSERT OR REPLACE INTO translations
                    (group_id, line_idx, sub_idx, style, jp_hash, text_kr, model_used, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def clear_episode(self, group_id: int, style: str | None = None) -> int:
        with self._lock:
            conn = self._connect()
            if style:
                cur = conn.execute(
                    "DELETE FROM translations WHERE group_id = ? AND style = ?",
                    (int(group_id), str(style)),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM translations WHERE group_id = ?",
                    (int(group_id),),
                )
            conn.commit()
            return int(cur.rowcount or 0)

    def count_episode_cached(self, group_id: int, style: str) -> int:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT COUNT(*) FROM translations WHERE group_id = ? AND style = ?",
                (int(group_id), str(style)),
            ).fetchone()
            return int(row[0]) if row else 0


def extract_translatable_items(
    episode_lines: list[ScenarioLine],
    *,
    style: str,
    username_jp: str = "先生",
) -> list[TranslationItem]:
    """Flatten episode lines into cacheable translation items (dialogue/narration/memorial/choices)."""
    items: list[TranslationItem] = []
    for ln in episode_lines:
        if ln.kind in ("dialogue", "narration", "memorial"):
            jp_clean = clean_jp_for_translation(ln.text_jp_raw, username_jp=username_jp)
            if not jp_clean:
                continue
            items.append(
                TranslationItem(
                    group_id=ln.group_id,
                    line_idx=ln.line_idx,
                    sub_idx=-1,
                    key=str(ln.line_idx),
                    kind=ln.kind,
                    speaker_jp=ln.speaker_jp or "",
                    speaker_kr=ln.speaker_kr or "",
                    jp_clean=jp_clean,
                    jp_hash=compute_jp_hash(style, jp_clean),
                )
            )
        elif ln.kind == "selection" and ln.choices:
            for c_idx, ch in enumerate(ln.choices):
                jp_clean = clean_jp_for_translation(ch.text_jp, username_jp=username_jp)
                if not jp_clean:
                    continue
                items.append(
                    TranslationItem(
                        group_id=ln.group_id,
                        line_idx=ln.line_idx,
                        sub_idx=c_idx,
                        key=f"{ln.line_idx}:{c_idx}",
                        kind="selection",
                        speaker_jp="先生(選択肢)",
                        speaker_kr="선생님(선택지)",
                        jp_clean=jp_clean,
                        jp_hash=compute_jp_hash(style, jp_clean),
                    )
                )
    return items


def build_story_batch_prompt(
    *,
    episode_title_jp: str,
    items: list[TranslationItem],
    context_items: list[TranslationItem],
    style: str,
) -> str:
    """
    Build a compact, high-fidelity JP->KR batch translation prompt.
    NEVER includes official `text_kr` so Gemini translates directly from the authentic JP text.
    """
    # Collect speaker JP->KR canonical name hints appearing in this chunk/context
    speaker_pairs: list[str] = []
    seen_spk: set[str] = set()
    for it in (*context_items, *items):
        sjp = (it.speaker_jp or "").strip()
        skr = (it.speaker_kr or "").strip()
        if sjp and skr and sjp not in seen_spk and "選択肢" not in sjp:
            seen_spk.add(sjp)
            speaker_pairs.append(f"{sjp}={skr}")

    if style == KR_SOURCE_GEMINI_LITERAL:
        style_rule = (
            "번역 스타일: [일본어 학습용 직역]\n"
            "- 일본어 원문의 단어·표현·어순·문법 구조가 한국어와 1:1로 최대한 대응되도록 직역 위주로 번역해라.\n"
            "- 의역·축약·생략·임의 각색을 피하고, 일본어 대사를 들으며 한자와 표현 뜻을 바로 매칭할 수 있게 옮겨라.\n"
            "- 화자의 반말/존댓말과 감탄사(あっ, なっ, えっ 등)의 뉘앙스도 원문 그대로 살려라."
        )
    else:
        style_rule = (
            "번역 스타일: [일본어 원문 밀착 자연 번역]\n"
            "- 일본어 원문의 의미·뉘앙스·감탄사·어순 흐름과 각 캐릭터의 말투(존댓말/반말/성격·말버릇)를 1:1로 충실하게 반영하되, 한국어로 어색하지 않고 자연스럽게 읽히는 구어체 자막으로 번역해라.\n"
            "- 원문에 없는 내용을 멋대로 덧붙이거나, 반대로 원문의 표현·농담·어미를 크게 바꾸는 과도한 의역/생략을 절대 하지 마라.\n"
            "- 게임 한국어판의 의역이 아닌, 지금 눈앞의 '일본어 원문'을 그대로 들으면서 읽어도 완벽히 일치하는 번역을 작성해라."
        )

    lines_out: list[str] = [
        "너는 '블루 아카이브(Blue Archive)' 일본어 시나리오 원문 전문 번역가다.",
        "아래 일본어 시나리오 대사들을 빠짐없이 한국어로 번역해라.",
        "",
        style_rule,
        f"- 블루 아카이브 공식 용어 표기: {_BA_GLOSSARY_HINT}",
    ]
    if speaker_pairs:
        lines_out.append(f"- 등장 화자 표기(JP=KR): {', '.join(speaker_pairs[:16])}")
    if episode_title_jp:
        lines_out.append(f"- 에피소드 제목(JP): {episode_title_jp}")

    lines_out.extend(
        [
            "",
            "[엄격한 출력 형식 — 반드시 준수]",
            "- 설명, 인사말, 주석, 마크다운 기호(**, ```), 화자 이름 접두어(예: '아루:')를 절대 붙이지 마라.",
            "- 반드시 아래 시작/끝 구분선 사이에 모든 번호 `[번호]`를 빠짐없이 한 줄씩 출력해라.",
            "- 각 줄은 `[번호] 번역된 한국어 문장` 형식으로만 작성해라(원문 내 줄바꿈이 있어도 1줄로 깔끔하게 이어서 작성).",
            "",
            "=== 번역 시작 ===",
            "[번호] 한국어 번역",
            "=== 번역 끝 ===",
        ]
    )

    if context_items:
        lines_out.append("")
        lines_out.append("[직전 문맥 참고용 — 이 부분은 출력하지 마라]")
        for ctx in context_items[-_CONTEXT_LOOKBACK_LINES:]:
            spk = f"{ctx.speaker_jp}({ctx.speaker_kr})" if (ctx.speaker_jp and ctx.speaker_kr) else (ctx.speaker_jp or ctx.kind)
            one_line_jp = ctx.jp_clean.replace("\n", " ")
            lines_out.append(f"- ({spk}) {one_line_jp}")

    lines_out.append("")
    lines_out.append("[번역 대상 일본어 원문]")
    kind_kr_map = {
        "dialogue": "대사",
        "narration": "지문",
        "memorial": "메모리얼",
        "selection": "선택지",
    }
    for it in items:
        one_line_jp = it.jp_clean.replace("\n", " ")
        if it.kind == "dialogue":
            spk = it.speaker_jp or it.speaker_kr or "화자"
            if it.speaker_jp and it.speaker_kr and it.speaker_jp != it.speaker_kr:
                spk = f"{it.speaker_jp}/{it.speaker_kr}"
            tag = f"{spk}"
        else:
            tag = kind_kr_map.get(it.kind, it.kind)
        lines_out.append(f"[{it.key}] ({tag}) {one_line_jp}")

    return "\n".join(lines_out)


def _unwrap_outer_markdown(text: str) -> str:
    """Safely strip a single outer `**...**` or `` `...` `` wrapper without breaking internal emphasis."""
    s = (text or "").strip()
    for marker in ("**", "`"):
        if s.startswith(marker) and s.endswith(marker) and len(s) > len(marker) * 2:
            inner = s[len(marker) : -len(marker)]
            if marker not in inner:
                s = inner.strip()
    return s


def _strip_accidental_speaker_prefix(text_kr: str, item: TranslationItem) -> str:
    """Remove accidental `아루: `, `(아루) `, `(アル/아루) `, or `(선택지)` prefix if LLM echoed the tag."""
    s = _unwrap_outer_markdown(text_kr)
    if not s:
        return ""

    # Strip accidental `(대사)` / `(지문)` / `(선택지)` / `(메모리얼)` echo (with or without colon)
    s = re.sub(r"^\((?:대사|지문|선택지|메모리얼)\)\s*[:：]?\s*", "", s).strip()
    if item.kind == "selection":
        s = re.sub(r"^(?:\(선생님\(선택지\)\)|\(선택지\)|선택지)\s*[:：]?\s*", "", s).strip()

    # Guard: don't strip `<speaker>:` if the source JP line itself literally started with `<speaker_jp>:`
    jp_self_prefixed = False
    if item.speaker_jp:
        if re.match(rf"^{re.escape(item.speaker_jp)}\s*[:：]", item.jp_clean.strip()):
            jp_self_prefixed = True

    if not jp_self_prefixed:
        candidates = [c.strip() for c in (item.speaker_kr, item.speaker_jp) if c and c.strip()]
        if item.speaker_jp and item.speaker_kr:
            pair_variants = [
                f"{item.speaker_jp}/{item.speaker_kr}",
                f"{item.speaker_kr}/{item.speaker_jp}",
            ]
            for pv in pair_variants:
                esc_pv = re.escape(pv)
                s = re.sub(rf"^\({esc_pv}\)\s*[:：]?\s*", "", s).strip()
        for spk in candidates:
            esc = re.escape(spk)
            # Parenthesized speaker tag echoed from prompt: `(아루) ...`, `(アル/아루) ...`, `(아루): ...`
            s = re.sub(rf"^\({esc}(?:/[^)]+)?\)\s*[:：]?\s*", "", s).strip()
            # Plain/bold colon speaker prefix: `아루: ...`, `**아루:** ...`, `**아루**: ...`
            s = re.sub(rf"^(?:\*\*)?{esc}(?:\*\*)?\s*[:：](?:\*\*)?\s*", "", s).strip()

    # Re-run safe outer unwrap in case speaker prefix sat outside `**...**`
    return _unwrap_outer_markdown(s)


def _is_valid_kr_translation(text_kr: str, jp_clean: str) -> bool:
    """Reject empty strings, untranslated Japanese echoes, or bogus non-Korean outputs."""
    s = (text_kr or "").strip()
    if not s:
        return False

    jp_has_kana = bool(_RE_JP_KANA.search(jp_clean))
    jp_has_kanji = bool(_RE_JP_KANJI.search(jp_clean))
    s_kana_cnt = len(_RE_JP_KANA.findall(s))
    s_kanji_cnt = len(_RE_JP_KANJI.findall(s))
    s_hangul_cnt = len(_RE_HANGUL.findall(s))

    # 1. Original JP was pure punctuation/ellipsis/numbers/ASCII (e.g. `……`, `！？`, `100%`, `OK!`)
    if not jp_has_kana and not jp_has_kanji:
        return s_kana_cnt == 0

    # 2. Output contains Hangul: reject if it's predominantly untranslated Japanese kana echo
    if s_hangul_cnt > 0:
        if s == jp_clean.strip() and (s_kana_cnt > 0 or s_kanji_cnt > 0):
            return False
        if s_kana_cnt >= 3 and s_kana_cnt >= s_hangul_cnt:
            return False
        return True

    # 3. Output has NO Hangul: reject any Japanese kana/kanji echo
    if s_kana_cnt > 0 or s_kanji_cnt > 0:
        return False

    # Allow pure exclamation/ellipsis/ASCII loanword outputs (e.g. `……!`, `?!`, `OK!`, `C&C`)
    # when JP was very short (<=2 kana/kanji) or katakana/ASCII-only (no hiragana & no kanji)
    jp_letters = re.findall(r"[\u3040-\u309f\u30a1-\u30fc\u4e00-\u9fff]", jp_clean)
    if len(jp_letters) <= 2:
        return True
    if not _RE_JP_HIRAGANA.search(jp_clean) and not jp_has_kanji:
        return True
    return False


def _parse_block_body(body: str, item_by_key: dict[str, TranslationItem]) -> dict[str, str]:
    candidates: dict[str, list[list[str]]] = {}
    current_key: str | None = None

    for raw_ln in body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            # Blank line closes active item once it already has text, preventing trailing notes from attaching
            if current_key is not None and candidates.get(current_key) and candidates[current_key][-1]:
                current_key = None
            continue
        if _RE_CODE_FENCE_LINE.match(ln):
            continue
        if _RE_HR_LINE.match(ln):
            current_key = None
            continue
        if _RE_BLOCK_START.match(ln) or _RE_BLOCK_END.match(ln):
            current_key = None
            continue

        m = _RE_LINE_ITEM.match(ln)
        if m:
            key = m.group(1).strip()
            val = m.group(2).strip()
            if key in item_by_key:
                current_key = key
                candidates.setdefault(key, []).append([val] if val else [])
            else:
                current_key = None
            continue

        # Multi-line continuation for the active item (stop before obvious meta-notes)
        if current_key is not None and current_key in candidates:
            if _RE_NOTE_LINE.match(ln):
                current_key = None
                continue
            candidates[current_key][-1].append(ln)

    results: dict[str, str] = {}
    for key, cand_list in candidates.items():
        it = item_by_key[key]
        # Prefer the latest valid candidate for `key` (guards against accidental duplicate/empty tag)
        for parts in reversed(cand_list):
            joined = " ".join(p for p in parts if p).strip()
            cleaned = _strip_accidental_speaker_prefix(joined, it)
            if _is_valid_kr_translation(cleaned, it.jp_clean):
                results[key] = cleaned
                break
    return results


def parse_story_batch_response(
    raw_text: str,
    items: list[TranslationItem],
) -> dict[str, str]:
    """Parse `[key] Korean translation` entries robustly from Gemini's raw response."""
    if not raw_text or not items:
        return {}

    item_by_key = {it.key: it for it in items}

    # 1. Complete sentinel blocks (`=== 번역 시작 === ... === 번역 끝 ===`)
    blocks = _RE_BLOCK_EXTRACT.findall(raw_text)
    if blocks:
        merged: dict[str, str] = {}
        for blk in blocks:
            blk_res = _parse_block_body(blk, item_by_key)
            if blk_res:
                merged.update(blk_res)
        if merged:
            return merged

    # 2. Partial/truncated sentinel (e.g. `=== 번역 시작 ===` present, closing sentinel cut off on timeout)
    starts = list(_RE_BLOCK_START.finditer(raw_text))
    if starts:
        body = raw_text[starts[-1].end() :]
        m_end = _RE_BLOCK_END.search(body)
        if m_end:
            body = body[: m_end.start()]
        res = _parse_block_body(body, item_by_key)
        if res:
            return res

    # 3. Only closing sentinel present, or raw unframed `[key] ...` lines
    body = raw_text
    m_end = _RE_BLOCK_END.search(body)
    if m_end:
        body = body[: m_end.start()]
    return _parse_block_body(body, item_by_key)


class StoryGeminiTranslator:
    """
    Async background episode batch translator backed by MomoTalk's logged-in Gemini Web
    subscription session (`BrowserGeminiBackend`) + persistent SQLite cache.
    """

    def __init__(
        self,
        *,
        browser_backend_getter: Callable[[], Any | None],
        app_cfg_getter: Callable[[], dict[str, Any]],
        kr_source_getter: Callable[[], str],
        model_getter: Callable[[], str],
        thinking_level_getter: Callable[[], str] | None = None,
        username_getter: Callable[[], str] | None = None,
        cache: StoryTranslationCache | None = None,
        on_chunk_ready: Callable[[int, str, set[int]], None] | None = None,
        on_status_changed: Callable[[str, str], None] | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self._browser_backend_getter = browser_backend_getter
        self._app_cfg_getter = app_cfg_getter
        self._kr_source_getter = kr_source_getter
        self._model_getter = model_getter
        self._thinking_level_getter = thinking_level_getter or (lambda: "low")
        self._username_getter = username_getter or (lambda: "先生")
        self.cache = cache or StoryTranslationCache()
        self._on_chunk_ready = on_chunk_ready
        self._on_status_changed = on_status_changed
        self._log_cb = log_cb

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._active_cancel_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._job_gen: int = 0

        # Pending job slot (always prioritizes the latest requested episode/focus line)
        # (group_id, start_idx, style, ep_title_jp, episode_lines, model_code, thinking_level, uname, job_gen)
        self._pending_job: tuple[int, int, str, str, list[ScenarioLine], str, str, str, int] | None = None
        self._active_key: tuple[int, str] | None = None
        self._active_sig: tuple[int, str, str, str, str] | None = None
        self._cooldown_until: dict[tuple[int, str], float] = {}
        self._global_cooldown_until: float = 0.0
        self._last_error_msg: str = ""
        self._status_code: str = "idle"
        self._status_text: str = "대기 중"

    @property
    def status(self) -> tuple[str, str]:
        with self._lock:
            return (self._status_code, self._status_text)

    def _log(self, msg: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _set_status(self, code: str, text: str) -> None:
        with self._lock:
            self._status_code = code
            self._status_text = text
        if self._on_status_changed is not None:
            try:
                self._on_status_changed(code, text)
            except Exception:
                pass

    def clear_cooldowns(self) -> None:
        """Clear error cooldowns (e.g. after user changes model/thinking/source settings)."""
        with self._lock:
            self._cooldown_until.clear()
            self._global_cooldown_until = 0.0

    def start(self) -> None:
        with self._lock:
            if (
                self._worker is not None
                and self._worker.is_alive()
                and not self._stop_event.is_set()
            ):
                return
            stop_ev = threading.Event()
            self._stop_event = stop_ev
            self._worker = threading.Thread(
                target=self._run_loop,
                args=(stop_ev,),
                name="StoryGeminiTranslator",
                daemon=True,
            )
            self._worker.start()

    def cancel_active_job(self) -> None:
        """Cancel any currently queued or running translation job without stopping the worker."""
        with self._lock:
            self._job_gen += 1
            self._pending_job = None
            if self._active_cancel_event is not None:
                self._active_cancel_event.set()
            self._cond.notify_all()

    def stop(self) -> None:
        with self._lock:
            self._job_gen += 1
            self._stop_event.set()
            if self._active_cancel_event is not None:
                self._active_cancel_event.set()
            self._pending_job = None
            self._cond.notify_all()
            w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout=2.5)
        with self._lock:
            if self._worker is w and (w is None or not w.is_alive()):
                self._worker = None

    def shutdown(self) -> None:
        self.stop()
        self.cache.close()

    def get_cached_line_translation(
        self,
        line: ScenarioLine,
        *,
        style: str | None = None,
        username_jp: str | None = None,
    ) -> tuple[str | None, list[str | None]]:
        """
        Look up cached Gemini translation for a single ScenarioLine.
        Returns `(body_kr_or_none, choice_kr_list_with_nones)`.
        """
        eff_style = str(style or self._kr_source_getter() or KR_SOURCE_GEMINI_FAITHFUL).strip()
        if not is_gemini_kr_source(eff_style):
            return None, []
        uname = (username_jp if username_jp is not None else self._username_getter()) or "先生"

        if line.kind == "selection" and line.choices:
            out_choices: list[str | None] = []
            for c_idx, ch in enumerate(line.choices):
                jp_clean = clean_jp_for_translation(ch.text_jp, username_jp=uname)
                if not jp_clean:
                    out_choices.append(None)
                    continue
                jh = compute_jp_hash(eff_style, jp_clean)
                out_choices.append(self.cache.get_one(line.group_id, line.line_idx, c_idx, eff_style, jh))
            return None, out_choices

        if line.kind in ("dialogue", "narration", "memorial"):
            jp_clean = clean_jp_for_translation(line.text_jp_raw, username_jp=uname)
            if not jp_clean:
                return None, []
            jh = compute_jp_hash(eff_style, jp_clean)
            return self.cache.get_one(line.group_id, line.line_idx, -1, eff_style, jh), []

        return None, []

    def request_episode_translation(
        self,
        group_id: int,
        current_line_idx: int,
        episode_lines: list[ScenarioLine],
        *,
        force: bool = False,
    ) -> str:
        """
        Queue background batch translation for `group_id` starting from `current_line_idx`.
        Returns quick status: 'disabled' | 'cached' | 'cooldown' | 'queued' | 'in_progress'.
        """
        style = str(self._kr_source_getter() or KR_SOURCE_GEMINI_FAITHFUL).strip()
        if not is_gemini_kr_source(style):
            return "disabled"
        if not episode_lines:
            return "cached"

        gid = int(group_id)
        uname = (self._username_getter() or "先生").strip() or "先生"
        all_items = extract_translatable_items(episode_lines, style=style, username_jp=uname)
        if not all_items:
            return "cached"

        model_code, thinking_level = self._resolve_model_and_thinking()
        req_sig = (gid, style, model_code, thinking_level, uname)
        ep_title_jp = ""
        for ln in episode_lines:
            if ln.episode_title_jp:
                ep_title_jp = ln.episode_title_jp
                break

        now = time.monotonic()
        with self._lock:
            if force:
                # Cancel any running job FIRST under lock before clearing cache so no stale write can race in!
                self._job_gen += 1
                if self._active_cancel_event is not None:
                    self._active_cancel_event.set()
                self._cooldown_until.pop((gid, style), None)
                self._global_cooldown_until = 0.0
                self.cache.clear_episode(gid, style=style)
            else:
                cached_map = self.cache.get_episode_map(gid, style)
                missing = [it for it in all_items if (it.line_idx, it.sub_idx, it.jp_hash) not in cached_map]
                if not missing:
                    self._set_status("cached", f"Gemini 번역 캐시 적용 완료 ({len(all_items)}줄)")
                    return "cached"

                cd = max(self._global_cooldown_until, self._cooldown_until.get((gid, style), 0.0))
                if cd > now:
                    return "cooldown"

                if self._pending_job is not None:
                    p_gid, _p_idx, p_style, _p_t, _p_lines, p_mod, p_thk, p_un, _p_gen = self._pending_job
                    if (p_gid, p_style, p_mod, p_thk, p_un) == req_sig:
                        return "queued"
                elif (
                    self._active_sig == req_sig
                    and self._active_cancel_event is not None
                    and not self._active_cancel_event.is_set()
                ):
                    return "in_progress"

                # Different episode, style, model, thinking level, username, or overriding another pending job -> supersede!
                self._job_gen += 1
                if self._active_cancel_event is not None:
                    self._active_cancel_event.set()

            job_gen = self._job_gen
            self._pending_job = (
                gid,
                int(current_line_idx),
                style,
                ep_title_jp,
                list(episode_lines),
                model_code,
                thinking_level,
                uname,
                job_gen,
            )
            self._cond.notify_all()
        self.start()
        return "queued"

    def _resolve_model_and_thinking(self) -> tuple[str, str]:
        selected = str(self._model_getter() or STORY_GEMINI_MODEL_FOLLOW_APP).strip()
        selected_think = str(self._thinking_level_getter() or "").strip()
        app_cfg = self._app_cfg_getter() or {}
        return resolve_story_gemini_model_and_thinking(selected, selected_think, app_cfg)

    def _invoke_gemini_browser(
        self,
        prompt: str,
        *,
        model_code: str,
        thinking_level: str,
        cancel_event: threading.Event,
    ) -> str:
        """
        Execute one stateless batch translation prompt on MomoTalk's hidden Gemini Web
        subscription browser tab (never steals focus or pops up windows).
        """
        app_cfg = self._app_cfg_getter() or {}
        cfg_provider = str(app_cfg.get("ai_provider") or "").strip().lower()
        if cfg_provider and cfg_provider != "gemini":
            raise RuntimeError(
                f"[SESSION_ERR] 현재 모모톡 AI 제공자가 '{cfg_provider}'입니다. 설정에서 AI 제공자를 Gemini로 선택해 주세요."
            )

        backend = self._browser_backend_getter()
        if backend is None:
            raise RuntimeError("[SESSION_ERR] Gemini 전용 브라우저가 초기화되지 않았습니다.")

        provider = str(getattr(backend, "provider", "gemini") or "gemini").strip().lower()
        if provider != "gemini":
            raise RuntimeError(
                f"[SESSION_ERR] 현재 모모톡 웹 브라우저가 '{provider}' 모드입니다. 설정에서 AI 제공자를 Gemini로 선택해 주세요."
            )
        if bool(getattr(backend, "login_mode_active", False)):
            raise RuntimeError(
                "[LOGIN_REQUIRED] Gemini 전용 브라우저 로그인 창이 열려 있습니다. 로그인을 완료해 주세요."
            )

        # Silently boot off-screen browser if not already running (ZERO popup / ZERO focus steal)
        is_running_fn = getattr(backend, "is_running", None)
        running = bool(is_running_fn()) if callable(is_running_fn) else True
        if not running:
            cfg_backend = str(app_cfg.get("gemini_backend") or "").strip().lower()
            if cfg_backend == "api":
                raise RuntimeError(
                    "[SESSION_ERR] 모모톡이 공식 API 모드이며 Gemini 전용 브라우저가 꺼져 있습니다. "
                    "(스토리 번역은 무료 구독용 전용 브라우저 사용 · 공식 한국어 유지)"
                )
            ensure_fn = getattr(backend, "ensure_ready_and_check_login", None)
            if callable(ensure_fn):
                self._set_status("translating", "숨김 Gemini 웹 구독 세션 연결 중...")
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
                    if "CANCEL" in reason_s.upper() or cancel_event.is_set():
                        raise RuntimeError("TRANSLATOR_CANCELLED")
                    if "LOGIN" in reason_s.upper() or "CHALLENGE" in reason_s.upper():
                        raise RuntimeError(
                            "[LOGIN_REQUIRED] Gemini 웹 로그인이 필요합니다. 모모톡 메인 창에서 [전용 브라우저 창 열기]로 Google 로그인을 완료해 주세요."
                        )
                    raise RuntimeError(f"[SESSION_ERR] Gemini 웹 세션 준비 실패 ({reason_s})")

        if cancel_event.is_set():
            raise RuntimeError("TRANSLATOR_CANCELLED")

        run_bg = getattr(backend, "run_background_prompt", None)
        if not callable(run_bg):
            raise RuntimeError("[SESSION_ERR] Gemini 브라우저 백엔드가 run_background_prompt를 지원하지 않습니다.")

        timeout_sec = {"low": 55.0, "medium": 85.0, "high": 120.0}.get(thinking_level, 55.0)
        all_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "model_code": model_code,
            "thinking_level": thinking_level,
            "timeout_sec": timeout_sec,
            "fresh_chat": True,
            "settle_idle_ms": 900,
            "min_stable_polls": 2,
            "raise_on_partial_timeout": False,
            "cancel_event": cancel_event,
            "early_end_sentinel": _TRANS_EARLY_END_SENTINEL,
            "raise_on_error": True,
            "use_worker_pool": False,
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
                "model_code": model_code,
                "thinking_level": thinking_level,
                "timeout_sec": timeout_sec,
                "fresh_chat": True,
            }

        return str(run_bg(**call_kwargs) or "").strip()

    def _plan_priority_chunks(
        self,
        all_items: list[TranslationItem],
        missing_keys: set[str],
        current_line_idx: int,
    ) -> list[list[TranslationItem]]:
        """
        Order missing items so lines right in front of the player arrive FIRST in a compact
        16-item chunk, followed by 32-item chunks for the rest of the episode.
        """
        forward = [it for it in all_items if it.key in missing_keys and it.line_idx >= current_line_idx]
        earlier = [it for it in all_items if it.key in missing_keys and it.line_idx < current_line_idx]

        chunks: list[list[TranslationItem]] = []
        if forward:
            chunks.append(forward[:_FIRST_CHUNK_ITEMS])
            rem = forward[_FIRST_CHUNK_ITEMS:]
            for i in range(0, len(rem), _NEXT_CHUNK_ITEMS):
                chunks.append(rem[i : i + _NEXT_CHUNK_ITEMS])
        if earlier:
            for i in range(0, len(earlier), _NEXT_CHUNK_ITEMS):
                chunks.append(earlier[i : i + _NEXT_CHUNK_ITEMS])
        return chunks

    def _run_loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            with self._lock:
                while self._pending_job is None and not stop_ev.is_set():
                    self._cond.wait(timeout=0.5)
                if stop_ev.is_set():
                    break
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    continue
                group_id, start_idx, style, ep_title_jp, episode_lines, model_code, thinking_level, uname, job_gen = job
                if job_gen != self._job_gen:
                    continue
                job_cancel = threading.Event()
                self._active_cancel_event = job_cancel
                self._active_key = (group_id, style)
                self._active_sig = (group_id, style, model_code, thinking_level, uname)

            try:
                self._process_episode_job(
                    group_id=group_id,
                    start_idx=start_idx,
                    style=style,
                    ep_title_jp=ep_title_jp,
                    episode_lines=episode_lines,
                    model_code=model_code,
                    thinking_level=thinking_level,
                    uname=uname,
                    job_gen=job_gen,
                    stop_ev=stop_ev,
                    job_cancel=job_cancel,
                )
            finally:
                with self._lock:
                    if self._active_cancel_event is job_cancel:
                        self._active_cancel_event = None
                        self._active_key = None
                        self._active_sig = None

    def _is_job_cancelled(self, stop_ev: threading.Event, job_cancel: threading.Event, job_gen: int) -> bool:
        if stop_ev.is_set() or job_cancel.is_set():
            return True
        with self._lock:
            return job_gen != self._job_gen

    def _run_single_chunk(
        self,
        *,
        group_id: int,
        style: str,
        ep_title_jp: str,
        all_items: list[TranslationItem],
        pos_by_key: dict[str, int],
        chunk: list[TranslationItem],
        label: str,
        model_code: str,
        thinking_level: str,
        job_gen: int,
        stop_ev: threading.Event,
        job_cancel: threading.Event,
        is_repair: bool = False,
    ) -> tuple[bool, list[TranslationItem]]:
        """
        Translate one chunk, persist atomically if not superseded, and notify callback.
        Returns `(ok, missed_items)`. On fatal/cancelled error returns `(False, [])`.
        """
        if self._is_job_cancelled(stop_ev, job_cancel, job_gen):
            return False, []

        self._set_status("translating", f"Gemini 구독 번역 중 ({label} · {len(chunk)}줄)...")
        first_pos = pos_by_key.get(chunk[0].key, 0)
        ctx_items = all_items[max(0, first_pos - _CONTEXT_LOOKBACK_LINES) : first_pos]
        prompt = build_story_batch_prompt(
            episode_title_jp=ep_title_jp,
            items=chunk,
            context_items=ctx_items,
            style=style,
        )

        t0 = time.monotonic()
        try:
            raw_out = self._invoke_gemini_browser(
                prompt,
                model_code=model_code,
                thinking_level=thinking_level,
                cancel_event=job_cancel,
            )
        except Exception as exc:
            err_s = str(exc).strip()
            if "CANCEL" in err_s.upper() or self._is_job_cancelled(stop_ev, job_cancel, job_gen):
                return False, []
            is_session_err = ("[LOGIN_REQUIRED]" in err_s) or ("[SESSION_ERR]" in err_s)
            clean_err = re.sub(r"^\[(?:LOGIN_REQUIRED|SESSION_ERR)\]\s*", "", err_s).strip()
            until = time.monotonic() + _ERROR_COOLDOWN_SEC
            with self._lock:
                self._cooldown_until[(group_id, style)] = until
                if is_session_err:
                    self._global_cooldown_until = until
                self._last_error_msg = clean_err
            if "[LOGIN_REQUIRED]" in err_s:
                self._set_status("error", "Gemini 웹 로그인 필요 (공식 한국어 유지)")
            else:
                self._set_status("error", f"Gemini 번역 일시 실패 (공식 한국어 유지): {clean_err[:55]}")
            self._log(f"⚠️ [스토리 Gemini 번역 실패] {clean_err}")
            return False, []

        elapsed = time.monotonic() - t0
        if self._is_job_cancelled(stop_ev, job_cancel, job_gen):
            return False, []

        parsed = parse_story_batch_response(raw_out, chunk)
        if not parsed:
            self._log(
                f"⚠️ [스토리 Gemini 번역] {label} 응답 파싱 실패 ({elapsed:.1f}s) — 공식 한국어 유지"
            )
            if is_repair:
                # Don't abort remaining chunks just because an optional repair pass couldn't parse
                return True, list(chunk)
            with self._lock:
                self._cooldown_until[(group_id, style)] = time.monotonic() + _ERROR_COOLDOWN_SEC
            self._set_status("error", "Gemini 번역 형식 파싱 실패 (공식 한국어 유지)")
            return False, []

        entries_to_save: list[tuple[int, int, int, str, str, str]] = []
        translated_line_indices: set[int] = set()
        missed: list[TranslationItem] = []
        for it in chunk:
            tr_kr = parsed.get(it.key)
            if tr_kr:
                entries_to_save.append((it.group_id, it.line_idx, it.sub_idx, style, it.jp_hash, tr_kr))
                translated_line_indices.add(it.line_idx)
            else:
                missed.append(it)

        # Atomic guard under lock so a cancelled/superseded job can NEVER write into a freshly cleared cache
        with self._lock:
            if stop_ev.is_set() or job_cancel.is_set() or job_gen != self._job_gen:
                return False, []
            written = self.cache.put_many(entries_to_save, model_used=f"{model_code}/{thinking_level}")

        self._log(
            f"✅ [스토리 Gemini 번역] #{group_id} {label} 완료 "
            f"({written}/{len(chunk)}줄 저장 · {elapsed:.1f}s)"
        )

        if self._on_chunk_ready is not None and translated_line_indices and not self._is_job_cancelled(
            stop_ev, job_cancel, job_gen
        ):
            try:
                self._on_chunk_ready(group_id, style, translated_line_indices)
            except Exception:
                pass
        return True, missed

    def _process_episode_job(
        self,
        *,
        group_id: int,
        start_idx: int,
        style: str,
        ep_title_jp: str,
        episode_lines: list[ScenarioLine],
        model_code: str,
        thinking_level: str,
        uname: str,
        job_gen: int,
        stop_ev: threading.Event,
        job_cancel: threading.Event,
    ) -> None:
        all_items = extract_translatable_items(episode_lines, style=style, username_jp=uname)
        if not all_items:
            return

        cached_map = self.cache.get_episode_map(group_id, style)
        missing_keys = {
            it.key for it in all_items if (it.line_idx, it.sub_idx, it.jp_hash) not in cached_map
        }
        if not missing_keys:
            self._set_status("cached", f"Gemini 번역 캐시 적용 완료 ({len(all_items)}줄)")
            return

        chunks = self._plan_priority_chunks(all_items, missing_keys, start_idx)
        total_chunks = len(chunks)

        self._log(
            f"✨ [스토리 Gemini 번역] 에피소드 #{group_id} ({len(missing_keys)}줄 → {total_chunks}묶음 · "
            f"모델 {model_code}/{thinking_level} · 스타일 {style}) 백그라운드 번역 시작"
        )

        # Index position of each item in `all_items` for preceding context lookup
        pos_by_key = {it.key: idx for idx, it in enumerate(all_items)}
        deferred_missed: list[TranslationItem] = []
        retried_keys: set[str] = set()

        for c_num, chunk in enumerate(chunks, start=1):
            ok, missed = self._run_single_chunk(
                group_id=group_id,
                style=style,
                ep_title_jp=ep_title_jp,
                all_items=all_items,
                pos_by_key=pos_by_key,
                chunk=chunk,
                label=f"{c_num}/{total_chunks}묶음",
                model_code=model_code,
                thinking_level=thinking_level,
                job_gen=job_gen,
                stop_ev=stop_ev,
                job_cancel=job_cancel,
            )
            if not ok:
                return
            if missed:
                # If chunk 1 missed the active line right in front of the player, repair immediately!
                if c_num == 1 and any(it.line_idx == start_idx for it in missed) and _MAX_REPAIR_PASSES > 0:
                    to_retry = [it for it in missed if it.key not in retried_keys]
                    if to_retry:
                        retried_keys.update(it.key for it in to_retry)
                        self._log(
                            f"🔁 [스토리 Gemini 번역] #{group_id} 현재 줄 포함 누락 {len(to_retry)}줄 즉시 보강 재시도"
                        )
                        rep_ok, _still = self._run_single_chunk(
                            group_id=group_id,
                            style=style,
                            ep_title_jp=ep_title_jp,
                            all_items=all_items,
                            pos_by_key=pos_by_key,
                            chunk=to_retry,
                            label="누락 보강",
                            model_code=model_code,
                            thinking_level=thinking_level,
                            job_gen=job_gen,
                            stop_ev=stop_ev,
                            job_cancel=job_cancel,
                            is_repair=True,
                        )
                        if not rep_ok:
                            return
                else:
                    deferred_missed.extend(missed)

        # Single consolidated repair pass for any remaining missed items across chunks (max 1 retry per item)
        if deferred_missed and _MAX_REPAIR_PASSES > 0 and not self._is_job_cancelled(stop_ev, job_cancel, job_gen):
            repair_list = [it for it in deferred_missed if it.key not in retried_keys]
            if repair_list:
                retried_keys.update(it.key for it in repair_list)
                self._log(f"🔁 [스토리 Gemini 번역] #{group_id} 누락 {len(repair_list)}줄 보강 재번역 실행")
                for i in range(0, len(repair_list), _NEXT_CHUNK_ITEMS):
                    sub = repair_list[i : i + _NEXT_CHUNK_ITEMS]
                    rep_ok, _still = self._run_single_chunk(
                        group_id=group_id,
                        style=style,
                        ep_title_jp=ep_title_jp,
                        all_items=all_items,
                        pos_by_key=pos_by_key,
                        chunk=sub,
                        label="누락 보강",
                        model_code=model_code,
                        thinking_level=thinking_level,
                        job_gen=job_gen,
                        stop_ev=stop_ev,
                        job_cancel=job_cancel,
                        is_repair=True,
                    )
                    if not rep_ok:
                        return

        if self._is_job_cancelled(stop_ev, job_cancel, job_gen):
            return

        # Count exact coverage against current `all_items` (immune to stale old-username hashes)
        final_map = self.cache.get_episode_map(group_id, style)
        cached_count = sum(1 for it in all_items if (it.line_idx, it.sub_idx, it.jp_hash) in final_map)
        if cached_count < len(all_items):
            # Guard against quota-burning loops if Gemini persistently skips an untranslatable item
            with self._lock:
                self._cooldown_until[(group_id, style)] = time.monotonic() + _ERROR_COOLDOWN_SEC
            self._set_status(
                "partial",
                f"Gemini 번역 부분 완료 ({cached_count}/{len(all_items)}줄 · 누락분 공식 한국어)",
            )
        else:
            self._set_status(
                "cached",
                f"Gemini 번역 완료 · 영구 캐시됨 ({cached_count}/{len(all_items)}줄)",
            )
