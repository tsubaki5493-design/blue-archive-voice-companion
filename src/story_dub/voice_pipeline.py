r"""
Blue Archive Story S3-Pro-Free Hybrid Voice Pipeline & Smart Lookahead Prefetcher
----------------------------------------------------------------------------------
Features:
  1. Model Priority:
     - 1st: Registered Japanese Fish Audio model link (`reference_id`) via `s3-pro-free`.
     - 2nd: Unregistered voiced characters -> automatic Studio v6 highest-quality
       extraction (`plus200`) from Steam `.molru` (`VOC_JP`) + official verbatim JP
       transcripts -> adaptive highest-quality multi-clip Zero-Shot (`references` msgpack)
       with automatic payload down-scaling on HTTP 400/413/422.
  2. Scenario Emote Directing:
     - Combines `direct_character_emotion_and_prosody` (character archetype & forbidden tag
       guard) with Blue Archive scenario emotes (`[///]`, `[?!]`, `[음표]`, `shake`, etc.),
       togglable ON/OFF at runtime.
  3. Smart Lookahead Prefetch & Persistent Disk Cache:
     - Prefetches the next upcoming lines (and first lines of upcoming choice branches) in a
       background worker with in-flight deduplication (never duplicates API requests!).
     - Adaptive HTTP 429 backoff (honors `Retry-After`, automatically widens prefetch gap
       on 429 and smoothly recovers on sustained success).
     - Persistent lossless FLAC disk cache under `%LOCALAPPDATA%\VoiceCompanionData\cache\story_dub\audio_cache\`.
  4. Instant-Interrupt Low-Latency Audio Player:
     - Plays mono float32 PCM via a single serialized `sounddevice` playback worker with
       WASAPI 48kHz/stereo/multi-channel compatibility, gentle fade-in/out, and deadlock-free
       instant interruption when the player advances to the next dialogue line.
"""

from __future__ import annotations

import concurrent.futures
import email.utils
import io
import json
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import msgpack
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.controller.bridge_directing import (
    FISH_PCM_SR,
    MAX_ZEROSHOT_WAV_BYTES,
    _resample_pcm_1d,
    direct_character_emotion_and_prosody,
)
from src.controller.tts_cache import TtsDiskCache, make_tts_cache_key
from src.extractor.ba_molru_extractor import discover_steam_blue_archive_dir
from src.extractor.build_fish_reference import (
    build_character_fish_reference,
    select_upload_samples_with_transcript_lock,
)
from src.story_dub.scenario_db import ScenarioLine
from src.story_dub.speaker_resolver import SpeakerVoiceResolver, VoiceSpeakerResolution
from src.utils.app_paths import get_app_root, get_cache_dir, get_user_models_dir

FISH_TTS_URL = "https://api.fish.audio/v1/tts"
DEFAULT_STORY_MODEL_HEADER = "s3-pro-free"
STORY_AUDIO_CACHE_MAX_BYTES = 600 * 1024 * 1024  # 600 MB LRU disk cache
_SPEAKABLE_TEXT_RE = re.compile(r"[ぁ-んァ-ヶ一-龥々A-Za-z0-9가-힣]")

# Adaptive Zero-Shot clip ladder (highest quality multi-clip -> conservative fallback)
_ZEROSHOT_CLIP_LADDER: tuple[tuple[int, float, int], ...] = (
    # (max_clips, max_total_sec, max_total_bytes)
    (6, 48.0, 9 * 1024 * 1024),
    (4, 34.0, 6 * 1024 * 1024),
    (3, 24.0, 4 * 1024 * 1024),
    (2, 16.0, 3 * 1024 * 1024),
    (1, 10.0, 2 * 1024 * 1024),
)

_QUIET_ARCHETYPES: frozenset[str] = frozenset({"cool_downer", "kuudere_deadpan", "lazy_my_pace"})
_HIGH_TENSION_TAGS: frozenset[str] = frozenset(
    {
        "[excited]",
        "[screaming]",
        "[びっくりして声を上げて]",
        "[大慌てでパニックになりながら]",
        "[うわあああっと声が裏返るほど大慌てで]",
        "[びっくりして大慌てでパニックになりながら]",
    }
)

# Priority-ordered Blue Archive scenario emote/action map (most specific first)
# tuple: (substrings, cue_name, normal_tags, quiet_tags, short_tag, temp_delta, speed_mult, top_p_delta)
_EMOTE_DIRECTING_RULES: tuple[tuple[tuple[str, ...], str, list[str], list[str], str, float, float, float], ...] = (
    (
        ("///", "하트", "부끄"),
        "story_shy",
        ["[恥ずかしそうに慌てながら]", "[少し照れながら静かに]", "[不意を突かれて照れながら]"],
        ["[少し照れながら静かに]", "[不意を突かれて照れながら]", "[whisper]"],
        "[soft]",
        0.05,
        0.96,
        0.02,
    ),
    (
        ("훌쩍", "세로선", "속상함", "눈물", "우울"),
        "story_sad_cry",
        ["[少し寂しそうに静かに]", "[crying]", "[whisper]"],
        ["[少し寂しそうに静かに]", "[落ち着いた低い声で]", "[whisper]"],
        "[crying]",
        -0.05,
        0.90,
        -0.02,
    ),
    (
        ("?!", "！？", "bgshake", "shout_font"),
        "story_shock",
        ["[びっくりして声を上げて]", "[大慌てでパニックになりながら]", "[surprised]", "[excited]"],
        ["[少し戸惑いながら静かに]", "[不意を突かれて少し慌てながら]", "[surprised]"],
        "[surprised]",
        0.09,
        1.08,
        0.03,
    ),
    (
        ("빠직", "스팀", "화남", "분노"),
        "story_angry",
        ["[少し厳しくハキハキと]", "[真剣に鋭く静かな圧を込めて]", "[angry]", "[呆れたため息まじりに]"],
        ["[真剣に鋭く静かな圧を込めて]", "[落ち着いた低い声で]", "[少し厳しくハキハキと]"],
        "[angry]",
        0.06,
        1.04,
        0.02,
    ),
    (
        ("한숨", "zzz"),
        "story_sigh",
        ["[sigh]", "[呆れたため息まじりに]", "[気だるそうに]"],
        ["[sigh]", "[気だるそうに]", "[落ち着いた低い声で]"],
        "[sigh]",
        -0.04,
        0.91,
        -0.02,
    ),
    (
        ("shake", "땀", "stiff"),
        "story_fluster",
        ["[焦って慌てながら]", "[びっくりして慌てながら]", "[不意を突かれて少し慌てながら]"],
        ["[少し戸惑いながら静かに]", "[不意を突かれて少し慌てながら]", "[落ち着いた低い声で]"],
        "[surprised]",
        0.06,
        1.05,
        0.02,
    ),
    (
        ("음표", "반짝", "전구", "재잘", "hophop", "jump"),
        "story_cheerful",
        ["[ほっとして嬉しそうに]", "[明るく弾む声で]", "[happy]", "[excited]"],
        ["[微笑みながら静かに]", "[ほっとして嬉しそうに]", "[happy]"],
        "[happy]",
        0.05,
        1.04,
        0.02,
    ),
    (
        ("[?]", "em:?"),
        "story_curious",
        ["[少し戸惑いながら静かに]", "[ほっとして嬉しそうに]"],
        ["[少し戸惑いながら静かに]", "[落ち着いた低い声で]"],
        "",
        0.04,
        1.01,
        0.01,
    ),
    (
        ("em:…", "[...]", "[…]"),
        "story_quiet",
        ["[少し寂しそうに静かに]", "[落ち着いた低い声で]", "[whisper]"],
        ["[落ち着いた低い声で]", "[気だるそうに]", "[whisper]"],
        "[whisper]",
        -0.04,
        0.93,
        -0.02,
    ),
)

_INNER_MONOLOGUE_RE = re.compile(r"^\s*(?:（([^（）]+)）|\(([^()]+)\))\s*$")
_STUTTER_CAND_RE = re.compile(r"(?:^|[…―\s「『（])([ぁ-んァ-ヶ])([っッ]?)、([ぁ-んァ-ヶ一-龥])")
_PANIC_GLOTTAL_MORAE = frozenset("なそひど")
# Reading-matched kana + kanji stutter pairs (first kana is the reading of the following kanji, e.g. わ、私 / け、契約書).
# Intentionally excludes casual interjection starters like あ、/え、/お、 so calm lines (`あ、先生。`, `お、終わった。`) never false-positive.
_KANJI_STUTTER_PAIRS: dict[str, str] = {
    "わ": "私分忘悪",
    "な": "何仲泣",
    "ち": "違近力",
    "せ": "先責世",
    "け": "契結決警",
    "だ": "大誰騙",
    "た": "大助確楽立",
    "す": "好凄少済",
    "ほ": "本当欲褒",
    "べ": "別勉",
    "む": "無難向",
    "し": "知死信仕失静",
    "か": "勘考帰書買隠可愛変",
    "は": "恥話始早離",
    "い": "痛違言今急嫌委",
    "ま": "待間負守真面",
    "み": "見皆認",
    "も": "問題戻持",
    "ゆ": "許夢指",
    "や": "優約束休",
    "じ": "自実時準",
    "ざ": "残罪",
    "ご": "誤五",
    "こ": "怖困心今答声殺",
    "そ": "存相",
    "て": "手伝敵照",
    "と": "止特別飛届",
    "に": "逃似",
    "ふ": "普通不安触",
    "へ": "変平返",
    "り": "理立",
    "れ": "連練恋",
    "う": "嘘動嬉歌",
    "く": "来暗苦口",
    "き": "気聞来切嫌急",
    "さ": "最先触避",
    "つ": "次強疲連作",
    "ぬ": "抜盗",
    "ね": "願寝狙",
    "ひ": "酷人必秘光",
    "ぶ": "無部",
}


def _to_hiragana_char(ch: str) -> str:
    code = ord(ch)
    if 0x30A1 <= code <= 0x30F6:
        return chr(code - 0x60)
    return ch


def _is_jp_stutter(text: str) -> bool:
    """Detect genuine Japanese speech stutters without false-matching calm interjections (`あ、先生。`, `え、特に何も？`)."""
    for m in _STUTTER_CAND_RE.finditer(text):
        c1 = _to_hiragana_char(m.group(1))
        glottal = bool(m.group(2))
        c2 = m.group(3)
        c2_h = _to_hiragana_char(c2)
        # 1. Exact same-mora repeat across hiragana/katakana (e.g. そ、それ / ま、まだ / なっ、なでなで / あ、アヤネ)
        if c1 == c2_h:
            return True
        # 2. Reading-matched kana + kanji stutter (e.g. わ、私 / な、何 / ち、違 / け、契約書 / せ、先生)
        if c2 in _KANJI_STUTTER_PAIRS.get(c1, ""):
            return True
        # 3. Genuine panicked glottal stutter (`なっ、`, `そっ、`, `ひっ、`, `どっ、`)
        if glottal and c1 in _PANIC_GLOTTAL_MORAE:
            return True
    return False
_JP_CRY_RE = re.compile(r"(?:ぐすっ|しくしく|ひっく|うぅ+[っッ]?|泣い|涙が|涙を|ごめんなさい……|無理ですよね)")
_JP_LAUGH_RE = re.compile(r"(?:ふふふ|ふふっ|ふふ、|あはは|えへへ|くふふ|うはは|にひひ|くすっ|わはは|きゃは)")
_JP_SIGH_RE = re.compile(r"(?:^|[…―\s])(?:はあ|はぁ|ふぅ|ふう|やれやれ|ふーっ)(?:[…\.。、\s]|$)")
_JP_SERIOUS_RE = re.compile(r"(?:詐欺|覚悟|許さない|警告|真実|命令|黙れ|やめてください|最低|裏切|手口)")
_JP_DRAMATIC_DROP_RE = re.compile(r"^(?:――|──).*[。\.]$")
_CTX_SAD_RE = re.compile(r"(?:ぐすっ|しくしく|うぅ|涙|泣|悲し|寂し|無理|ダメ|ごめん|つらい|苦し|훌쩍|세로선|속상함|눈물|우울)")
_CTX_SHY_RE = re.compile(r"(?:なでなで|好き|可愛い|デート|恥ずかし|照れ|結婚|恋人|秘密|///|하트|부끄)")
_CTX_COMFORT_RE = re.compile(r"(?:大丈夫|信じて|味方|間違った道|頑張|ありがとう|誇り|褒め|一人じゃない|素敵)")
_CTX_TEASE_RE = re.compile(r"(?:なでなで|稼いだ|買える|デート|可愛い|プロデビュー|秘密|ご褒美|！？)")
_CTX_TENSE_RE = re.compile(r"(?:詐欺|投資|契約書|敵|攻撃|危ない|許さない|覚悟|爆発|逃|빠직|스팀|bgshake|shout_font)")

_CONCISE_S3_TAG_BY_CUE: dict[str, str] = {
    "story_shy": "[soft]",
    "story_sad_cry": "[crying]",
    "story_shock": "[surprised]",
    "story_angry": "[angry]",
    "story_sigh": "[sigh]",
    "story_fluster": "[surprised]",
    "story_stutter_fluster": "[surprised]",
    "story_cheerful": "[happy]",
    "story_quiet": "[whisper]",
    "story_inner_monologue": "[whisper]",
    "story_serious": "[soft]",
    "story_ctx_sad": "[soft]",
    "story_ctx_tender": "[whisper]",
    "fluster_panic": "[surprised]",
    "laugh_tease": "[laughs]",
    "sigh_tired": "[sigh]",
    "scold_angry": "[angry]",
    "shy_soft": "[soft]",
    "excited_passion": "[happy]",
    "warm_happy": "[happy]",
    "humid_soft_baseline": "[whisper]",
}


def extract_story_context_lines(
    episode_lines: list[ScenarioLine] | tuple[ScenarioLine, ...] | None,
    target: ScenarioLine,
    max_context: int = 4,
) -> list[ScenarioLine]:
    """
    Extract up to `max_context` branch-consistent preceding lines for `target`
    (`dialogue`/`narration`/`selection`/`memorial` with `selection_group in (0, target.selection_group)`).
    Shared by live playback, replay, and lookahead prefetch so cache keys match 100%.
    """
    if not episode_lines or max_context <= 0:
        return []
    t_idx = int(target.line_idx)
    t_sg = int(target.selection_group)
    cand = [
        ln
        for ln in episode_lines
        if ln.line_idx < t_idx
        and ln.kind in ("dialogue", "narration", "selection", "memorial")
        and ln.selection_group in (0, t_sg)
    ]
    if not cand:
        return []
    cand.sort(key=lambda x: x.line_idx)
    return cand[-max_context:]


@dataclass
class SynthesisResult:
    audio_f32: np.ndarray
    sample_rate: int
    from_cache: bool
    voice_source: str  # 'saved_model' | 'steam_zeroshot'
    mode_tag: str
    char_id: str
    elapsed_ms: float


def _has_speakable_text(text: str) -> bool:
    s = str(text or "").strip()
    return bool(s and _SPEAKABLE_TEXT_RE.search(s))


def _sanitize_pcm_f32(audio_f32: np.ndarray) -> np.ndarray:
    """Convert arbitrary audio array into finite contiguous 1D float32 mono PCM."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _parse_retry_after(headers: Any, default: float = 2.5) -> float:
    """Parse HTTP `Retry-After` header (numeric seconds or RFC 7231 HTTP-date) safely."""
    raw = ""
    if headers is not None:
        try:
            raw = str(headers.get("Retry-After") or headers.get("retry-after") or "").strip()
        except Exception:
            raw = ""
    if not raw:
        return default
    try:
        val = float(raw)
        if math.isfinite(val):
            return max(1.0, min(15.0, val))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            delta = dt.timestamp() - time.time()
            if math.isfinite(delta):
                return max(1.0, min(15.0, delta))
    except Exception:
        pass
    return default


def _analyze_story_context(
    context_lines: list[ScenarioLine] | tuple[ScenarioLine, ...] | None,
    *,
    speaker_kr: str = "",
    speaker_jp: str = "",
) -> dict[str, Any]:
    """Summarize active story mood, recent speaker contrast, and choice/memorial cues from prior lines."""
    if not context_lines:
        return {
            "mood": "",
            "prev_was_selection": False,
            "selection_tone": "",
            "has_recent_memorial": False,
            "same_speaker_was_calm": False,
        }

    recent = list(context_lines)[-4:]
    mood = ""
    prev_was_selection = recent[-1].kind == "selection"
    selection_tone = ""
    has_recent_memorial = any(ln.kind == "memorial" for ln in recent)
    same_speaker_was_calm = False

    if prev_was_selection:
        sel_blob = f"{recent[-1].text_jp_clean} {recent[-1].text_kr}"
        if _CTX_TEASE_RE.search(sel_blob):
            selection_tone = "tease"
        elif _CTX_COMFORT_RE.search(sel_blob):
            selection_tone = "comfort"
        elif "！？" in sel_blob or "?!" in sel_blob or "大丈夫" in sel_blob:
            selection_tone = "urgent"

    # Walk newest -> oldest to capture immediate active emotional arc
    for ln in reversed(recent):
        blob = " ".join(
            [
                str(ln.text_jp_clean or ""),
                str(ln.text_kr or ""),
                " ".join(ln.emotes or ()),
            ]
        )
        is_same_spk = bool(
            (speaker_kr and ln.speaker_kr == speaker_kr)
            or (speaker_jp and ln.speaker_jp == speaker_jp)
        )
        if is_same_spk and not same_speaker_was_calm:
            em_str = " ".join(ln.emotes or ()).lower()
            if not any(k in em_str for k in ("?!", "shake", "땀", "///", "빠직", "훌쩍", "세로선", "속상함")) and "！？" not in (
                ln.text_jp_clean or ""
            ):
                same_speaker_was_calm = True

        if not mood:
            if _CTX_SAD_RE.search(blob):
                mood = "sad"
            elif _CTX_SHY_RE.search(blob):
                mood = "shy"
            elif _CTX_TENSE_RE.search(blob):
                mood = "tense"

    return {
        "mood": mood,
        "prev_was_selection": prev_was_selection,
        "selection_tone": selection_tone,
        "has_recent_memorial": has_recent_memorial,
        "same_speaker_was_calm": same_speaker_was_calm,
    }


def build_story_directing(
    char_data: dict[str, Any],
    tts_text_jp: str,
    *,
    emotes: tuple[str, ...] = (),
    expression: str = "",
    emotion_directing_enabled: bool = True,
    model_header: str = DEFAULT_STORY_MODEL_HEADER,
    context_lines: list[ScenarioLine] | tuple[ScenarioLine, ...] | None = None,
    speaker_kr: str = "",
    speaker_jp: str = "",
) -> dict[str, Any]:
    """
    Compute expressive Fish Audio S3-Pro-Free text and prosody parameters for a Blue Archive
    scenario line, combining:
      1. Character's `persona.voice_acting_profile` (archetype, bespoke spike/whisper/default tags,
         forbidden tags, base/spike temperature & tempo)
      2. Story-flow context (`context_lines`: previous 1-4 lines, choices, memorial transitions,
         emotional carryover & comedic/dramatic contrast escalation)
      3. In-game Blue Archive `emotes`/`actions` & `expression` codes
      4. Japanese linguistic delivery cues (inner monologue `（…）`, stutters, crying, laughs,
         sighs, dramatic drops, double-exclamation emphasis, inquisitive questions)
      5. Ultra-short utterance tag discipline (1-4 char lines stay crisp & artifact-free on S3)
    """
    clean_jp = str(tts_text_jp or "").strip()
    if not emotion_directing_enabled:
        return {
            "tts_text": clean_jp,
            "s2_tag": "",
            "cue": "neutral_plain",
            "temperature": 0.70,
            "top_p": 0.78,
            "repetition_penalty": 1.12,
            "speed": 1.00,
        }

    # Detect full-line inner monologue `(…)` / `（…）` before base directing
    m_mono = _INNER_MONOLOGUE_RE.match(clean_jp)
    is_inner_monologue = bool(m_mono)
    spoken_jp = (m_mono.group(1) or m_mono.group(2) or "").strip() if m_mono else clean_jp
    if not spoken_jp:
        spoken_jp = clean_jp

    dir_info = direct_character_emotion_and_prosody(
        char_data or {},
        spoken_jp,
        clause_rms=0.0,
        auto_direct=True,
        boost_offset=0.0,
        model_hdr=model_header,
        persona_variant="official",
        jp_beginner_coach=False,
        credit_saver=False,
    )

    persona = char_data.get("persona") if isinstance(char_data, dict) else None
    vap = persona.get("voice_acting_profile") if isinstance(persona, dict) else None
    vap = vap if isinstance(vap, dict) else {}
    arch = str(vap.get("archetype") or dir_info.get("archetype") or "gentle_earnest_passion")
    quiet_arch = arch in _QUIET_ARCHETYPES
    forbidden = set(vap.get("forbidden_s2_tags") or ())
    default_tag = str(vap.get("default_s2_tag") or "")
    spike_tag = str(vap.get("spike_directing") or vap.get("spike_s2_tag") or "")
    whisper_tag = str(vap.get("whisper_directing") or vap.get("whisper_s2_tag") or "")

    try:
        base_temp = float(vap.get("base_temperature", 0.72) or 0.72)
    except (TypeError, ValueError):
        base_temp = 0.72
    try:
        spike_temp = float(vap.get("spike_temperature", 0.84) or 0.84)
    except (TypeError, ValueError):
        spike_temp = 0.84

    cur_cue = str(dir_info.get("cue") or "baseline")
    cur_tag = str(dir_info.get("s2_tag") or "")
    cur_temp = float(dir_info.get("temperature", base_temp) or base_temp)
    cur_top_p = float(dir_info.get("top_p", 0.84) or 0.84)
    cur_speed = float(dir_info.get("speed", 1.00) or 1.00)
    base_clean = str(dir_info.get("clean_text") or spoken_jp).strip() or spoken_jp

    spoken_len = len(_SPEAKABLE_TEXT_RE.findall(base_clean))
    is_ultra_short = 0 < spoken_len <= 4
    has_stutter = _is_jp_stutter(base_clean)
    has_double_bang = ("！？" in base_clean) or ("?!" in base_clean) or ("！！" in base_clean) or ("!!" in base_clean)
    emote_blob = " ".join(emotes or ()).lower()
    expr_code = str(expression or "").strip()
    ctx = _analyze_story_context(context_lines, speaker_kr=speaker_kr, speaker_jp=speaker_jp)

    def _pick_safe(cands: list[str], *, allow_empty: bool = False) -> str:
        for tag in cands:
            if not tag:
                continue
            if tag in forbidden:
                continue
            if quiet_arch and tag in _HIGH_TENSION_TAGS:
                continue
            return tag
        if allow_empty:
            return ""
        if default_tag and default_tag not in forbidden:
            return default_tag
        return ""

    def _apply_override(
        new_cue: str,
        tag_cands: list[str],
        *,
        short_tag: str = "",
        temp_delta: float = 0.0,
        target_temp: float | None = None,
        speed_mult: float = 1.0,
        top_p_delta: float = 0.0,
    ) -> None:
        nonlocal cur_cue, cur_tag, cur_temp, cur_top_p, cur_speed
        cur_cue = new_cue
        if is_ultra_short and short_tag:
            picked = _pick_safe([short_tag] + tag_cands, allow_empty=True)
        else:
            picked = _pick_safe(tag_cands, allow_empty=True)
        if picked:
            cur_tag = picked
        if target_temp is not None:
            cur_temp = target_temp
        else:
            cur_temp = cur_temp + temp_delta
        cur_speed = cur_speed * speed_mult
        cur_top_p = cur_top_p + top_p_delta

    override_applied = False

    # Layer A: Full-line inner monologue `（…）` -> hushed soft inner voice
    if is_inner_monologue:
        _apply_override(
            "story_inner_monologue",
            ["[whisper]", whisper_tag, "[静かに心の声でつぶやくように]", "[落ち着いた低い声で]"],
            short_tag="[whisper]",
            temp_delta=-0.06,
            speed_mult=0.92,
            top_p_delta=-0.03,
        )
        override_applied = True

    # Layer B: Explicit Blue Archive scenario emotes/actions (higher priority than generic `！` or `……`!)
    if not override_applied and emote_blob:
        for keys, cue_name, normal_tags, quiet_tags, short_tag, t_delta, spd_mult, tp_delta in _EMOTE_DIRECTING_RULES:
            if not any(k in emote_blob for k in keys):
                continue
            # Special case: `act:hophop` paired with a flustered stutter (e.g. "そ、それは……！") is fluster, not cheerful!
            if cue_name == "story_cheerful" and has_stutter and not any(k in emote_blob for k in ("음표", "반짝", "전구")):
                cands = ([spike_tag] if (spike_tag and not quiet_arch and arch in ("bluff_gap_comic", "timid_fragile")) else []) + (
                    ["[少し戸惑いながら静かに]", "[不意を突かれて少し慌てながら]"]
                    if quiet_arch
                    else ["[恥ずかしそうに慌てながら]", "[焦って慌てながら]", "[びっくりして慌てながら]"]
                )
                _apply_override(
                    "story_stutter_fluster",
                    cands,
                    short_tag="[surprised]",
                    target_temp=(spike_temp if not quiet_arch else min(spike_temp, base_temp + 0.06)),
                    speed_mult=(1.06 if not quiet_arch else 1.01),
                    top_p_delta=0.02,
                )
                override_applied = True
                break
            # `act:stiff` alone shouldn't clobber an explicit laugh/sigh/scold detected in text
            if cue_name == "story_fluster" and "stiff" in emote_blob and not any(k in emote_blob for k in ("shake", "땀")):
                if cur_cue in ("laugh_tease", "sigh_tired", "scold_angry"):
                    continue
            # `em:…` shouldn't clobber explicit laugh/scold/fluster
            if cue_name == "story_quiet" and cur_cue in ("laugh_tease", "scold_angry", "fluster_panic"):
                continue

            base_cands = list(quiet_tags if quiet_arch else normal_tags)
            if cue_name == "story_shy" and whisper_tag:
                base_cands = [whisper_tag] + base_cands
            elif cue_name == "story_shock" and spike_tag and not quiet_arch:
                base_cands = [spike_tag] + base_cands
            elif cue_name == "story_fluster" and spike_tag and not quiet_arch and arch in ("bluff_gap_comic", "timid_fragile", "sharp_tsundere"):
                base_cands = [spike_tag] + base_cands
            elif cue_name == "story_sad_cry" and _JP_CRY_RE.search(base_clean):
                base_cands = ["[crying]"] + base_cands

            eff_spd = spd_mult
            if quiet_arch and eff_spd > 1.02:
                eff_spd = 1.02
            if cue_name == "story_shy" and has_stutter:
                eff_spd = 1.03 if not quiet_arch else 0.99

            eff_target_t: float | None = None
            if cue_name == "story_shock":
                eff_target_t = (spike_temp + 0.03) if not quiet_arch else min(spike_temp + 0.01, base_temp + 0.08)

            _apply_override(
                cue_name,
                base_cands,
                short_tag=short_tag,
                temp_delta=t_delta,
                target_temp=eff_target_t,
                speed_mult=eff_spd,
                top_p_delta=tp_delta,
            )
            override_applied = True
            break

    # Layer C: Linguistic delivery cues (crying, stutter, shout, serious drop, laugh, sigh, question)
    if not override_applied:
        if _JP_CRY_RE.search(base_clean):
            _apply_override(
                "story_sad_cry",
                ["[crying]", "[少し寂しそうに静かに]", "[whisper]"],
                short_tag="[crying]",
                temp_delta=-0.05,
                speed_mult=0.90,
                top_p_delta=-0.02,
            )
            override_applied = True
        elif has_stutter and cur_cue not in ("sigh_tired", "laugh_tease") and not _JP_LAUGH_RE.search(base_clean):
            cands = (
                ["[少し戸惑いながら静かに]", "[不意を突かれて少し慌てながら]"]
                if quiet_arch
                else ([spike_tag] if (spike_tag and arch in ("bluff_gap_comic", "timid_fragile")) else [])
                + ["[焦って慌てながら]", "[恥ずかしそうに慌てながら]", "[びっくりして慌てながら]"]
            )
            _apply_override(
                "story_stutter_fluster",
                cands,
                short_tag="[surprised]",
                target_temp=(spike_temp if not quiet_arch else min(spike_temp, base_temp + 0.06)),
                speed_mult=(1.06 if not quiet_arch else 1.01),
                top_p_delta=0.02,
            )
            override_applied = True
        elif has_double_bang and cur_cue in ("baseline", "excited_passion", "fluster_panic"):
            cands = (
                ["[真剣に鋭く静かな圧を込めて]", "[少し戸惑いながら静かに]"]
                if quiet_arch
                else ([spike_tag] if spike_tag else []) + ["[びっくりして声を上げて]", "[excited]", "[大慌てでパニックになりながら]"]
            )
            _apply_override(
                "story_shock",
                cands,
                short_tag="[surprised]",
                target_temp=((spike_temp + 0.03) if not quiet_arch else min(spike_temp + 0.01, base_temp + 0.07)),
                speed_mult=(1.06 if not quiet_arch else 1.02),
                top_p_delta=0.03,
            )
            override_applied = True
        elif (_JP_SERIOUS_RE.search(base_clean) or (_JP_DRAMATIC_DROP_RE.search(base_clean) and expr_code == "05")) and cur_cue in (
            "baseline",
            "humid_soft_baseline",
        ):
            _apply_override(
                "story_serious",
                ["[真剣に鋭く静かな圧を込めて]", "[落ち着いた低い声で]", "[少し厳しくハキハキと]"],
                short_tag="[soft]",
                temp_delta=-0.04,
                speed_mult=0.94,
                top_p_delta=-0.02,
            )
            override_applied = True
        elif _JP_LAUGH_RE.search(base_clean) and cur_cue in ("baseline", "laugh_tease", "warm_happy", "excited_passion"):
            laugh_cands = (
                ["[自信満々に得意げな声で]", "[悪戯っぽく笑って]", "[laughs]"]
                if arch == "bluff_gap_comic"
                else (
                    ["[微笑みながら静かに]", "[悪戯っぽく緩い声で]", "[laughs]"]
                    if quiet_arch
                    else ["[悪戯っぽく笑って]", "[laughs]", "[明るく弾む声で]", "[happy]"]
                )
            )
            _apply_override(
                "laugh_tease",
                laugh_cands,
                short_tag="[laughs]",
                temp_delta=0.02 if cur_cue == "excited_passion" else 0.04,
                speed_mult=0.98,
                top_p_delta=0.02,
            )
            override_applied = True
        elif _JP_SIGH_RE.search(base_clean) and cur_cue in ("baseline", "sigh_tired", "humid_soft_baseline"):
            _apply_override(
                "story_sigh",
                ["[sigh]", "[呆れたため息まじりに]", "[気だるそうに]"],
                short_tag="[sigh]",
                temp_delta=-0.04,
                speed_mult=0.91,
                top_p_delta=-0.02,
            )
            override_applied = True

    # Layer D: Story-flow context carryover (prevents flat baseline collapse in emotional scenes!)
    if not override_applied and cur_cue in ("baseline", "question", "humid_soft_baseline"):
        if ctx["mood"] == "sad":
            _apply_override(
                "story_ctx_sad",
                ["[少し寂しそうに静かに]", "[落ち着いた低い声で]", "[whisper]"],
                short_tag="[soft]",
                temp_delta=-0.05,
                speed_mult=0.91,
                top_p_delta=-0.02,
            )
            override_applied = True
        elif ctx["has_recent_memorial"] or ctx["mood"] == "shy":
            _apply_override(
                "story_ctx_tender",
                [whisper_tag, "[少し照れながら静かに]", "[ほっとして嬉しそうに]", "[whisper]"],
                short_tag="[soft]",
                temp_delta=-0.02,
                speed_mult=0.94,
                top_p_delta=0.0,
            )
            override_applied = True
        elif ctx["selection_tone"] == "comfort":
            _apply_override(
                "story_ctx_relieved",
                ["[ほっとして嬉しそうに]", "[微笑みながら静かに]", "[少し照れながら静かに]"],
                short_tag="[soft]",
                temp_delta=0.02,
                speed_mult=0.96,
                top_p_delta=0.01,
            )
            override_applied = True
        elif ctx["selection_tone"] == "tease":
            _apply_override(
                "story_ctx_reactive",
                ["[少し戸惑いながら静かに]", "[少し照れながら静かに]"]
                if quiet_arch
                else ["[不意を突かれて少し慌てながら]", "[少し照れながら静かに]", "[恥ずかしそうに慌てながら]"],
                short_tag="[soft]",
                temp_delta=0.04,
                speed_mult=(1.03 if not quiet_arch else 0.99),
                top_p_delta=0.02,
            )
            override_applied = True
        elif ctx["mood"] == "tense":
            _apply_override(
                "story_ctx_tense",
                ["[真剣に鋭く静かな圧を込めて]", "[落ち着いた低い声で]", "[少し厳しくハキハキと]"],
                short_tag="[soft]",
                temp_delta=0.02,
                speed_mult=0.98,
                top_p_delta=0.0,
            )
            override_applied = True

    # Layer E: Blue Archive universal `expression` soft hint when still neutral baseline
    if not override_applied and cur_cue == "baseline" and expr_code:
        if expr_code == "99":
            _apply_override(
                "story_expr_calm",
                ["[落ち着いた低い声で]", "[気だるそうに]", whisper_tag],
                short_tag="[soft]",
                temp_delta=-0.03,
                speed_mult=0.94,
            )
        elif expr_code == "05":
            _apply_override(
                "story_expr_firm",
                ["[落ち着いた低い声で]", "[少し厳しくハキハキと]"],
                short_tag="",
                temp_delta=-0.02,
                speed_mult=0.96,
            )
        elif expr_code == "03":
            _apply_override(
                "story_expr_warm",
                ["[微笑みながら静かに]", "[ほっとして嬉しそうに]"],
                short_tag="",
                temp_delta=0.02,
                speed_mult=1.00,
            )

    # Layer F: Story-flow comedic/dramatic contrast amplification (calm/smug -> abrupt panic/shock/shy flip!)
    if ctx["same_speaker_was_calm"] and cur_cue in (
        "story_shock",
        "story_fluster",
        "story_stutter_fluster",
        "story_shy",
        "fluster_panic",
    ):
        if not quiet_arch:
            cur_temp += 0.03
            cur_speed *= 1.03
            cur_top_p += 0.02

    # Subtle dynamic prosody polish on base cues from bridge_directing that weren't overridden
    if not override_applied:
        if cur_cue == "question":
            cur_temp += 0.02
            cur_speed *= 1.01
        elif cur_cue == "fluster_panic":
            cur_speed *= (1.06 if not quiet_arch else 1.01)
            cur_top_p += 0.02
        elif cur_cue == "scold_angry":
            cur_speed *= 1.03
        elif cur_cue in ("sigh_tired", "humid_soft_baseline", "shy_soft"):
            cur_speed *= 0.93
        elif cur_cue == "excited_passion":
            cur_speed *= (1.04 if not quiet_arch else 1.00)

    # Ultra-short utterance tag discipline (1-4 spoken chars like "うん？", "パクッ。", "いいえ。"):
    # Avoid prepending verbose 12+ char narrative tags to tiny utterances on S3-pro-free.
    if is_ultra_short:
        concise = _CONCISE_S3_TAG_BY_CUE.get(cur_cue, "")
        if concise and concise not in forbidden and not (quiet_arch and concise in _HIGH_TENSION_TAGS):
            cur_tag = concise
        elif cur_cue in ("baseline", "question", "story_curious", "story_expr_warm", "story_expr_firm", "story_expr_calm"):
            cur_tag = ""
        elif len(cur_tag) > 12:
            cur_tag = ""

    # Clamp final prosody safely within character-faithful bounds
    temp_hi = min(0.84, spike_temp + 0.04) if quiet_arch else 0.94
    cur_temp = round(max(0.54, min(temp_hi, cur_temp)), 2)
    cur_top_p = round(max(0.72, min(0.95, cur_top_p)), 2)
    cur_speed = round(max(0.85, min(1.15, cur_speed)), 2)

    use_tags = bool(cur_tag) and str(model_header or "").strip().lower().startswith(("s2", "s3"))
    final_tts = f"{cur_tag} {base_clean}".strip() if use_tags else base_clean
    if not final_tts:
        final_tts = clean_jp

    dir_info["clean_text"] = base_clean
    dir_info["s2_tag"] = cur_tag if use_tags else ""
    dir_info["cue"] = cur_cue
    dir_info["temperature"] = cur_temp
    dir_info["top_p"] = cur_top_p
    dir_info["speed"] = cur_speed
    dir_info["tts_text"] = final_tts
    return dir_info


def _pcm_to_flac_bytes(audio_f32: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    arr = np.clip(_sanitize_pcm_f32(audio_f32), -1.0, 1.0)
    sf.write(buf, arr, int(sr), format="FLAC", subtype="PCM_16")
    return buf.getvalue()


class InterruptibleAudioPlayer:
    """
    Thread-safe low-latency `sounddevice` player with WASAPI 48kHz/stereo/multi-channel
    support and deadlock-free instant interruption.

    All PortAudio stream lifecycle calls (`OutputStream`, `start`, `write`, `abort`,
    `stop`, `close`) execute strictly on ONE serialized playback worker thread so
    cross-thread `abort()`/`close()` deadlocks or overlapping WASAPI opens never occur
    during rapid dialogue skipping.
    """

    def __init__(
        self,
        *,
        output_device_getter: Callable[[], int | None] | None = None,
        volume_getter: Callable[[], float] | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._output_device_getter = output_device_getter
        self._volume_getter = volume_getter
        self._log_cb = log_cb
        self._play_seq = 0
        self._stream: Any = None
        self._is_playing = False
        self._closed = False
        self._pending: tuple[int, np.ndarray, int, int | None, Callable[[], None] | None, Callable[[bool], None] | None] | None = None
        self._play_thread: threading.Thread | None = None

    def _log(self, msg: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    @staticmethod
    def _open_compatible_output_stream(
        dev_idx: int | None,
        src_sr: int,
    ) -> tuple[Any, int, int]:
        """
        Open and start a `sounddevice.OutputStream` compatible with WASAPI/DirectSound/MME.
        On Windows WASAPI (typically locked to 48kHz stereo or 6/8ch surround), opens at the
        device's native sample rate and channel layout, falling back to Windows default output
        if the configured device index shifted or was unplugged.
        """
        dev_candidates: list[int | None] = [dev_idx] if dev_idx is not None else [None]
        if dev_idx is not None:
            dev_candidates.append(None)  # Safe fallback to Windows default output if configured index vanished

        last_exc: Exception | None = None
        for cand_dev in dev_candidates:
            dev_sr = src_sr
            max_ch = 2
            is_wasapi = False
            try:
                info = sd.query_devices(cand_dev, "output") if cand_dev is not None else sd.query_devices(kind="output")
                if isinstance(info, dict):
                    raw_sr = float(info.get("default_samplerate") or src_sr)
                    if math.isfinite(raw_sr) and raw_sr > 0:
                        dev_sr = max(8000, int(round(raw_sr)))
                    raw_ch = int(info.get("max_output_channels") or 2)
                    max_ch = max(1, raw_ch)
                    hapi = sd.query_hostapis(int(info.get("hostapi", 0)))
                    is_wasapi = "wasapi" in str((hapi or {}).get("name") or "").lower()
            except Exception:
                pass

            raw_srs = (dev_sr, src_sr, 48000, 44100) if is_wasapi else (src_sr, dev_sr, 48000, 44100)
            sr_candidates: list[int] = []
            for s in raw_srs:
                si = max(8000, int(s))
                if si not in sr_candidates:
                    sr_candidates.append(si)

            ch_candidates: list[int] = [2, 1] if max_ch >= 2 else [1]
            if 2 < max_ch <= 16 and max_ch not in ch_candidates:
                ch_candidates.append(max_ch)

            for out_sr in sr_candidates:
                for out_ch in ch_candidates:
                    for bs in (1024, 0):
                        stream = None
                        try:
                            stream = sd.OutputStream(
                                samplerate=out_sr,
                                channels=out_ch,
                                dtype="float32",
                                device=cand_dev,
                                blocksize=bs,
                            )
                            stream.start()
                            return stream, out_sr, out_ch
                        except Exception as exc:
                            last_exc = exc
                            if stream is not None:
                                try:
                                    stream.close()
                                except Exception:
                                    pass
        raise last_exc or RuntimeError("사용 가능한 오디오 출력 장치를 열지 못했습니다.")

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    def _ensure_worker_locked(self) -> None:
        if self._play_thread is None or not self._play_thread.is_alive():
            self._closed = False
            t = threading.Thread(target=self._worker_loop, name="StoryDubAudioPlay", daemon=True)
            self._play_thread = t
            t.start()

    def stop(self) -> None:
        cancelled_cb: Callable[[bool], None] | None = None
        with self._lock:
            self._play_seq += 1
            if self._pending is not None:
                cancelled_cb = self._pending[5]
                self._pending = None
            self._is_playing = False
            self._cond.notify_all()
        if cancelled_cb is not None:
            try:
                cancelled_cb(False)
            except Exception:
                pass

    def shutdown(self) -> None:
        """Stop playback and cleanly terminate the serialized audio worker thread."""
        cancelled_cb: Callable[[bool], None] | None = None
        with self._lock:
            self._play_seq += 1
            self._closed = True
            if self._pending is not None:
                cancelled_cb = self._pending[5]
                self._pending = None
            self._is_playing = False
            t = self._play_thread
            self._cond.notify_all()
        if cancelled_cb is not None:
            try:
                cancelled_cb(False)
            except Exception:
                pass
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        with self._lock:
            if self._play_thread is t and (t is None or not t.is_alive()):
                self._play_thread = None

    def play_async(
        self,
        audio_f32: np.ndarray,
        sample_rate: int,
        *,
        on_start: Callable[[], None] | None = None,
        on_finish: Callable[[bool], None] | None = None,
    ) -> int:
        """Interrupt any current playback immediately and enqueue `audio_f32` on the audio worker."""
        arr = _sanitize_pcm_f32(audio_f32)
        if arr.size == 0:
            self.stop()
            with self._lock:
                my_seq = self._play_seq
            if on_finish is not None:
                try:
                    on_finish(False)
                except Exception:
                    pass
            return my_seq

        vol = 1.0
        if self._volume_getter is not None:
            try:
                raw_v = float(self._volume_getter())
                vol = max(0.0, min(2.0, raw_v)) if math.isfinite(raw_v) else 1.0
            except Exception:
                vol = 1.0

        # Apply volume + soft limiter + 8ms anti-click fades
        scaled = arr * np.float32(vol)
        if not np.all(np.isfinite(scaled)):
            scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        peak = float(np.max(np.abs(scaled))) if scaled.size > 0 else 0.0
        if peak > 0.96:
            scaled = (np.tanh(scaled * np.float32(0.95)) * np.float32(0.96)).astype(np.float32, copy=False)
        scaled = np.ascontiguousarray(scaled, dtype=np.float32)

        try:
            sr_val = int(sample_rate or FISH_PCM_SR)
        except (TypeError, ValueError):
            sr_val = FISH_PCM_SR
        sr = max(8000, min(384000, sr_val))

        fade_n = min(int(sr * 0.008), scaled.size // 4)
        if fade_n > 1:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            scaled[:fade_n] *= ramp
            scaled[-fade_n:] *= ramp[::-1]

        dev_idx: int | None = None
        if self._output_device_getter is not None:
            try:
                dev_idx = self._output_device_getter()
            except Exception:
                dev_idx = None

        superseded_cb: Callable[[bool], None] | None = None
        with self._lock:
            self._play_seq += 1
            my_seq = self._play_seq
            if self._pending is not None:
                superseded_cb = self._pending[5]
            self._pending = (my_seq, scaled, sr, dev_idx, on_start, on_finish)
            self._ensure_worker_locked()
            self._cond.notify_all()

        if superseded_cb is not None:
            try:
                superseded_cb(False)
            except Exception:
                pass
        return my_seq

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while self._pending is None and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed:
                    return
                job = self._pending
                self._pending = None
            if job is None:
                continue

            my_seq, scaled, sr, dev_idx, on_start, on_finish = job
            completed = False
            interrupted = False
            stream = None
            try:
                with self._lock:
                    if my_seq != self._play_seq or self._closed:
                        interrupted = True
                    else:
                        self._is_playing = True
                if interrupted:
                    continue

                if on_start is not None:
                    try:
                        on_start()
                    except Exception:
                        pass

                stream, out_sr, out_ch = self._open_compatible_output_stream(dev_idx, sr)
                with self._lock:
                    if my_seq != self._play_seq or self._closed:
                        interrupted = True
                    else:
                        self._stream = stream
                if interrupted:
                    continue

                play_1d = scaled
                if out_sr != sr and play_1d.size > 1:
                    g = math.gcd(out_sr, sr)
                    play_1d = _resample_pcm_1d(play_1d, out_sr // g, sr // g)
                    play_1d = np.clip(_sanitize_pcm_f32(play_1d), -1.0, 1.0)

                if play_1d.size == 0:
                    completed = True
                    continue

                # Gentle WASAPI startup & endpoint-drain zero padding (35ms lead + 140ms tail)
                # prevents Windows WASAPI/DAC unmute & stream.stop() from swallowing short 1-4 char clips
                # (e.g. "うん？", "パクッ。", "いいえ。") while keeping <20ms chunked interruption!
                lead_n = max(0, int(round(out_sr * 0.035)))
                tail_n = max(0, int(round(out_sr * 0.140)))
                if lead_n > 0 or tail_n > 0:
                    padded = np.zeros(lead_n + play_1d.size + tail_n, dtype=np.float32)
                    padded[lead_n : lead_n + play_1d.size] = play_1d
                    play_1d = padded

                if out_ch <= 1:
                    play_buf = np.ascontiguousarray(play_1d.reshape(-1, 1), dtype=np.float32)
                elif out_ch == 2:
                    play_buf = np.ascontiguousarray(np.column_stack((play_1d, play_1d)), dtype=np.float32)
                else:
                    # Multi-channel (e.g. 6ch/8ch WASAPI): route mono cleanly to Front-Left & Front-Right only
                    play_buf = np.zeros((play_1d.size, out_ch), dtype=np.float32)
                    play_buf[:, 0] = play_1d
                    play_buf[:, 1] = play_1d

                # Small ~20ms chunks keep interruption instantaneous without cross-thread PortAudio abort()
                chunk = max(256, min(1024, out_sr // 45))
                pos = 0
                total = play_buf.shape[0]
                while pos < total:
                    with self._lock:
                        if my_seq != self._play_seq or self._closed:
                            interrupted = True
                            break
                    end = min(total, pos + chunk)
                    stream.write(play_buf[pos:end])
                    pos = end
                else:
                    completed = True
            except Exception as exc:
                completed = False
                with self._lock:
                    was_cancelled = (my_seq != self._play_seq) or self._closed
                if not was_cancelled:
                    self._log(f"⚠️ [스토리 음성 재생 오류] {exc}")
            finally:
                with self._lock:
                    if self._stream is stream:
                        self._stream = None
                    if my_seq == self._play_seq:
                        self._is_playing = False
                if stream is not None:
                    # Always stop/abort and close strictly on THIS owning worker thread!
                    try:
                        if interrupted or not completed:
                            stream.abort()
                        else:
                            stream.stop()
                    except Exception:
                        try:
                            stream.stop()
                        except Exception:
                            pass
                    try:
                        stream.close()
                    except Exception:
                        pass
                if on_finish is not None:
                    try:
                        on_finish(completed)
                    except Exception:
                        pass


class StoryVoicePipeline:
    """
    S3-Pro-Free hybrid synthesizer + smart lookahead prefetcher + adaptive HTTP 429 guard.
    """

    def __init__(
        self,
        *,
        api_key_getter: Callable[[], str],
        speaker_resolver: SpeakerVoiceResolver,
        model_header_getter: Callable[[], str] | None = None,
        emotion_directing_getter: Callable[[], bool] | None = None,
        username_getter: Callable[[], str] | None = None,
        steam_game_dir_getter: Callable[[], Path | None] | None = None,
        gamedata_dir_getter: Callable[[], Path | None] | None = None,
        output_device_getter: Callable[[], int | None] | None = None,
        volume_getter: Callable[[], float] | None = None,
        log_cb: Callable[[str], None] | None = None,
        status_cb: Callable[[str, str], None] | None = None,
    ) -> None:
        self._api_key_getter = api_key_getter
        self._resolver = speaker_resolver
        self._model_header_getter = model_header_getter
        self._emotion_directing_getter = emotion_directing_getter
        self._username_getter = username_getter
        self._steam_game_dir_getter = steam_game_dir_getter
        self._gamedata_dir_getter = gamedata_dir_getter
        self._log_cb = log_cb
        self._status_cb = status_cb

        cache_dir = get_cache_dir() / "story_dub" / "audio_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_cache = TtsDiskCache(cache_dir=cache_dir, max_bytes=STORY_AUDIO_CACHE_MAX_BYTES)
        self.player = InterruptibleAudioPlayer(
            output_device_getter=output_device_getter,
            volume_getter=volume_getter,
            log_cb=self._log,
        )

        self._lock = threading.RLock()
        self._http_client: httpx.Client | None = None
        # Zero-Shot reference extraction & adaptive ladder state
        self._zeroshot_extract_locks: dict[str, threading.Lock] = {}
        self._zeroshot_wav_cache: dict[str, tuple[int, bytes]] = {}
        self._zeroshot_fail_until: dict[str, float] = {}
        self._zeroshot_ladder_idx: int = 0  # starts at max quality (6 clips / 48s)

        # In-flight synthesis deduplication: cache_key -> (Future[SynthesisResult | None], is_prefetch)
        self._inflight: dict[str, tuple[concurrent.futures.Future[SynthesisResult | None], bool]] = {}
        self._pool: concurrent.futures.ThreadPoolExecutor | None = concurrent.futures.ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="StoryTTS",
        )
        self._shutdown_ev = threading.Event()

        # Ordered upcoming prefetch list (always drops passed lines & runs strictly in forward order!)
        self._prefetch_cond = threading.Condition(self._lock)
        self._prefetch_targets: list[ScenarioLine] = []
        self._episode_lines_by_group: dict[int, list[ScenarioLine]] = {}
        self._prefetch_stop: threading.Event = threading.Event()
        self._prefetch_thread: threading.Thread | None = None
        self._rate_limit_until: float = 0.0
        self._prefetch_gap_sec: float = 0.25
        self._consecutive_ok: int = 0
        self._active_request_seq: int = 0
        self._started = False

    def _log(self, msg: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def _set_status(self, state: str, detail: str = "") -> None:
        if self._status_cb is not None:
            try:
                self._status_cb(state, detail)
            except Exception:
                pass

    def _set_status_if_active(self, req_seq: int, state: str, detail: str = "") -> None:
        with self._lock:
            if req_seq != self._active_request_seq:
                return
        self._set_status(state, detail)

    def _ensure_pool_locked(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix="StoryTTS",
            )
        return self._pool

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._shutdown_ev.clear()
            self._zeroshot_fail_until.clear()
            self._ensure_pool_locked()
            # Fresh per-generation stop event so a slow exiting old prefetch thread can NEVER resurrect!
            stop_ev = threading.Event()
            self._prefetch_stop = stop_ev
            self._started = True
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_loop,
                args=(stop_ev,),
                name="StoryDubPrefetch",
                daemon=True,
            )
            self._prefetch_thread.start()

    def stop(self) -> None:
        self.player.stop()
        with self._lock:
            self._active_request_seq += 1
            self._prefetch_stop.set()
            self._started = False
            self._prefetch_targets.clear()
            self._prefetch_cond.notify_all()
            th = self._prefetch_thread
            self._prefetch_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)

    def shutdown(self) -> None:
        self._shutdown_ev.set()
        self.stop()
        self.player.shutdown()
        with self._lock:
            client = self._http_client
            self._http_client = None
            pool = self._pool
            self._pool = None
            pending_futs = [pair[0] for pair in self._inflight.values()]
            self._inflight.clear()
        for fut in pending_futs:
            if not fut.done():
                try:
                    fut.set_result(None)
                except Exception:
                    pass
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def _get_http_client(self) -> httpx.Client:
        with self._lock:
            if self._http_client is None:
                # HTTP/1.1 pooled sockets guarantee dedicated per-thread connections without h2 multiplexing races
                self._http_client = httpx.Client(
                    http2=False,
                    timeout=httpx.Timeout(connect=10.0, read=65.0, write=30.0, pool=10.0),
                    limits=httpx.Limits(max_connections=8, max_keepalive_connections=6),
                )
            return self._http_client

    def _model_header(self) -> str:
        try:
            ctrl_dir = get_app_root() / "src" / "controller"
            if not (
                (ctrl_dir / "colab_s2pro_backend.py").is_file()
                or (ctrl_dir / "colab_drama3_backend.py").is_file()
            ):
                return DEFAULT_STORY_MODEL_HEADER
        except Exception:
            pass
        if self._model_header_getter is not None:
            try:
                v = str(self._model_header_getter() or "").strip()
                if v:
                    return v
            except Exception:
                pass
        return DEFAULT_STORY_MODEL_HEADER

    def _emotion_enabled(self) -> bool:
        if self._emotion_directing_getter is not None:
            try:
                return bool(self._emotion_directing_getter())
            except Exception:
                pass
        return True

    def _username_jp(self) -> str:
        if self._username_getter is not None:
            try:
                u = str(self._username_getter() or "").strip()
                if u:
                    return u
            except Exception:
                pass
        return "先生"

    def _steam_game_dir(self) -> Path | None:
        if self._steam_game_dir_getter is not None:
            try:
                p = self._steam_game_dir_getter()
                if p is not None and Path(p).is_dir():
                    return Path(p)
            except Exception:
                pass
        return discover_steam_blue_archive_dir()

    def _resolve_line_voice(self, line: ScenarioLine) -> VoiceSpeakerResolution:
        # Never dub Memorial Lobby scenes, officially voiced lines, narration, or choices!
        if line.kind != "dialogue" or line.has_official_voice or line.is_memorial_scene:
            return VoiceSpeakerResolution(has_voice=False, source="none", reason="skip_non_dub_line")
        return self._resolver.resolve(
            line.speaker_kr,
            speaker_jp=line.speaker_jp,
            favor_student_id=line.student_id,
            speaker_raw=str(getattr(line, "speaker_raw", "") or ""),
        )

    def _cache_key_for(
        self,
        res: VoiceSpeakerResolution,
        dir_info: dict[str, Any],
        model_hdr: str,
    ) -> str:
        slot = res.reference_id if res.source == "saved_model" else f"zs:{','.join(res.molru_packs)}"
        backend_tag = f"story:{model_hdr}:{res.source}:{dir_info.get('cue', '')}"
        raw_spd = dir_info.get("speed")
        if raw_spd is not None:
            try:
                spd = round(max(0.85, min(1.18, float(raw_spd))), 2)
                if abs(spd - 1.0) >= 0.005:
                    backend_tag = f"{backend_tag}:spd={spd:.2f}"
            except (TypeError, ValueError):
                pass
        return make_tts_cache_key(
            res.char_id or "unknown",
            slot,
            backend_tag,
            str(dir_info.get("tts_text") or ""),
        )

    def _remember_episode_lines(
        self,
        group_id: int,
        episode_lines: list[ScenarioLine] | tuple[ScenarioLine, ...] | None,
    ) -> None:
        if not episode_lines or group_id <= 0:
            return
        with self._lock:
            if len(self._episode_lines_by_group) >= 4 and group_id not in self._episode_lines_by_group:
                oldest_k = next(iter(self._episode_lines_by_group))
                self._episode_lines_by_group.pop(oldest_k, None)
            self._episode_lines_by_group[int(group_id)] = list(episode_lines)

    def _get_context_for_line(
        self,
        line: ScenarioLine,
        explicit_context: list[ScenarioLine] | tuple[ScenarioLine, ...] | None = None,
    ) -> list[ScenarioLine]:
        if explicit_context is not None:
            return list(explicit_context)
        with self._lock:
            ep_lines = self._episode_lines_by_group.get(int(line.group_id))
        if not ep_lines:
            return []
        return extract_story_context_lines(ep_lines, line, max_context=4)

    def speak_line_async(
        self,
        line: ScenarioLine,
        *,
        lookahead_lines: list[ScenarioLine] | None = None,
        context_lines: list[ScenarioLine] | None = None,
        episode_lines: list[ScenarioLine] | None = None,
    ) -> VoiceSpeakerResolution:
        """
        Interrupt any previous speech, synthesize/play `line` if its speaker is voiced
        (and has no in-game official voice), and enqueue smart lookahead prefetches.
        """
        if episode_lines:
            self._remember_episode_lines(line.group_id, episode_lines)
        # Keep lingering character speech playing naturally when a silent choice menu pops up;
        # interrupt immediately on any new dialogue, narration, or Memorial Lobby transition!
        if line.kind != "selection":
            self.player.stop()
        with self._lock:
            self._active_request_seq += 1
            req_seq = self._active_request_seq

        res = self._resolve_line_voice(line)
        if not res.has_voice:
            if line.is_memorial_scene:
                self._set_status_if_active(req_seq, "memorial", "메모리얼 로비 (공식 성우 음성 유지)")
            elif line.has_official_voice:
                self._set_status_if_active(req_seq, "official", "공식 성우 음성 유지")
            else:
                self._set_status_if_active(req_seq, "subtitle", "자막 전용")
            if lookahead_lines:
                self.enqueue_prefetch(lookahead_lines, episode_lines=episode_lines)
            return res

        tts_text_jp = line.tts_text_jp(username_replacement=self._username_jp())
        if not _has_speakable_text(tts_text_jp):
            self._set_status_if_active(req_seq, "subtitle", "발화 텍스트 없음")
            if lookahead_lines:
                self.enqueue_prefetch(lookahead_lines, episode_lines=episode_lines)
            return res

        eff_ctx = self._get_context_for_line(line, explicit_context=context_lines)

        # Fast 0ms disk-cache path: play immediately without ever waiting behind slow network tasks in `_pool`!
        model_hdr = self._model_header()
        dir_info_fast = build_story_directing(
            res.char_data,
            tts_text_jp,
            emotes=line.emotes,
            expression=line.expression,
            emotion_directing_enabled=self._emotion_enabled(),
            model_header=model_hdr,
            context_lines=eff_ctx,
            speaker_kr=line.speaker_kr,
            speaker_jp=line.speaker_jp,
        )
        fast_key = self._cache_key_for(res, dir_info_fast, model_hdr)
        cached_fast = self.disk_cache.get_pcm(fast_key)

        def _start_playback(synth: SynthesisResult) -> None:
            with self._lock:
                if req_seq != self._active_request_seq:
                    return

            def _on_start() -> None:
                tag = "캐시" if synth.from_cache else ("링크" if synth.voice_source == "saved_model" else "조합")
                self._set_status_if_active(req_seq, "playing", f"{res.display_name_jp or res.display_name_kr} · {tag}")

            def _on_done(_ok: bool) -> None:
                self._set_status_if_active(req_seq, "synced", "동기화 대기")

            self.player.play_async(
                synth.audio_f32,
                synth.sample_rate,
                on_start=_on_start,
                on_finish=_on_done,
            )

        if cached_fast is not None:
            pcm_fast, sr_fast = cached_fast
            if pcm_fast.size > 0:
                _start_playback(
                    SynthesisResult(
                        audio_f32=pcm_fast,
                        sample_rate=sr_fast,
                        from_cache=True,
                        voice_source=res.source,
                        mode_tag="cache",
                        char_id=res.char_id,
                        elapsed_ms=0.0,
                    )
                )
                if lookahead_lines:
                    self.enqueue_prefetch(lookahead_lines, episode_lines=episode_lines)
                return res

        def _play_task() -> None:
            try:
                with self._lock:
                    if req_seq != self._active_request_seq or self._shutdown_ev.is_set():
                        return  # Already superseded before network call even started
                self._set_status_if_active(
                    req_seq,
                    "synthesizing",
                    f"{res.display_name_jp or res.display_name_kr} ({'링크' if res.source == 'saved_model' else '최대품질 조합'})",
                )
                synth = self.synthesize_line(line, resolution=res, is_prefetch=False, context_lines=eff_ctx)
                with self._lock:
                    if req_seq != self._active_request_seq or self._shutdown_ev.is_set():
                        return  # User already advanced to a newer line!
                if synth is None or synth.audio_f32.size == 0:
                    self._set_status_if_active(req_seq, "idle", "합성 건너뜀")
                    return
                _start_playback(synth)
            except Exception as exc:
                with self._lock:
                    if req_seq != self._active_request_seq or self._shutdown_ev.is_set():
                        return
                self._log(f"⚠️ [스토리 더빙 오류] {res.display_name_kr}: {exc}")
                self._set_status_if_active(req_seq, "error", str(exc)[:60])

        with self._lock:
            if not self._shutdown_ev.is_set():
                pool = self._ensure_pool_locked()
                try:
                    pool.submit(_play_task)
                except RuntimeError:
                    pass

        if lookahead_lines:
            self.enqueue_prefetch(lookahead_lines, episode_lines=episode_lines)
        return res

    def _is_line_cached(
        self,
        line: ScenarioLine,
        res: VoiceSpeakerResolution,
        *,
        context_lines: list[ScenarioLine] | None = None,
    ) -> bool:
        tts_text_jp = line.tts_text_jp(username_replacement=self._username_jp())
        if not _has_speakable_text(tts_text_jp):
            return True
        eff_ctx = self._get_context_for_line(line, explicit_context=context_lines)
        model_hdr = self._model_header()
        dir_info = build_story_directing(
            res.char_data,
            tts_text_jp,
            emotes=line.emotes,
            expression=line.expression,
            emotion_directing_enabled=self._emotion_enabled(),
            model_header=model_hdr,
            context_lines=eff_ctx,
            speaker_kr=line.speaker_kr,
            speaker_jp=line.speaker_jp,
        )
        cache_key = self._cache_key_for(res, dir_info, model_hdr)
        # Fast O(1) stat-only existence check without decoding FLAC audio
        return self.disk_cache.has_key(cache_key)

    def enqueue_prefetch(
        self,
        lines: list[ScenarioLine],
        *,
        episode_lines: list[ScenarioLine] | None = None,
    ) -> None:
        if self._shutdown_ev.is_set():
            return
        if episode_lines and lines:
            self._remember_episode_lines(lines[0].group_id, episode_lines)
        elif episode_lines:
            self._remember_episode_lines(episode_lines[0].group_id, episode_lines)
        if not self._started:
            self.start()
        fresh: list[ScenarioLine] = []
        seen_ids: set[int] = set()
        for ln in lines[:16]:
            if ln.kind != "dialogue" or ln.has_official_voice or ln.is_memorial_scene:
                continue
            if ln.line_id in seen_ids:
                continue
            seen_ids.add(ln.line_id)
            fresh.append(ln)
        with self._lock:
            # Always replace stale passed targets with the exact upcoming lines in forward order!
            self._prefetch_targets = fresh
            self._prefetch_cond.notify_all()

    def _prefetch_loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set() and not self._shutdown_ev.is_set():
            ln: ScenarioLine | None = None
            with self._lock:
                while not self._prefetch_targets and not stop_ev.is_set() and not self._shutdown_ev.is_set():
                    self._prefetch_cond.wait(timeout=0.35)
                if stop_ev.is_set() or self._shutdown_ev.is_set():
                    break
                if self._prefetch_targets:
                    ln = self._prefetch_targets.pop(0)
            if ln is None or stop_ev.is_set() or self._shutdown_ev.is_set():
                continue

            # Skip network prefetch silently if API key isn't configured yet
            try:
                if not str(self._api_key_getter() or "").strip():
                    continue
            except Exception:
                continue

            eff_ctx = self._get_context_for_line(ln)
            try:
                res = self._resolve_line_voice(ln)
                if not res.has_voice:
                    continue
                # Instant 0ms skip if already cached on disk or non-speakable (never waste gap sleeps!)
                if self._is_line_cached(ln, res, context_lines=eff_ctx):
                    continue
            except Exception:
                continue

            # Honor adaptive 429/auth cooldown + polite pacing gap before network synthesis
            with self._lock:
                wait_sec = max(0.0, self._rate_limit_until - time.monotonic(), self._prefetch_gap_sec)
            if wait_sec > 0.0:
                stop_ev.wait(timeout=min(wait_sec, 15.0))
            if stop_ev.is_set() or self._shutdown_ev.is_set():
                break

            try:
                self.synthesize_line(ln, resolution=res, is_prefetch=True, context_lines=eff_ctx)
            except Exception:
                # Prefetch failures are completely silent and never interrupt gameplay
                pass

    def synthesize_line(
        self,
        line: ScenarioLine,
        *,
        resolution: VoiceSpeakerResolution | None = None,
        is_prefetch: bool = False,
        context_lines: list[ScenarioLine] | None = None,
    ) -> SynthesisResult | None:
        """
        Synthesize (or retrieve from disk cache / in-flight future) one `ScenarioLine`.
        Guarantees zero duplicate concurrent Fish Audio requests for the same line, and
        unconditionally blocks Memorial Lobby, official-voiced, and non-dialogue lines.
        """
        # Unconditional Memorial Lobby / official-voice / non-dialogue safety barrier
        if line.kind != "dialogue" or line.has_official_voice or line.is_memorial_scene:
            return None

        res = resolution or self._resolve_line_voice(line)
        if not res.has_voice:
            return None

        tts_text_jp = line.tts_text_jp(username_replacement=self._username_jp())
        if not _has_speakable_text(tts_text_jp):
            return None

        eff_ctx = self._get_context_for_line(line, explicit_context=context_lines)
        model_hdr = self._model_header()
        dir_info = build_story_directing(
            res.char_data,
            tts_text_jp,
            emotes=line.emotes,
            expression=line.expression,
            emotion_directing_enabled=self._emotion_enabled(),
            model_header=model_hdr,
            context_lines=eff_ctx,
            speaker_kr=line.speaker_kr,
            speaker_jp=line.speaker_jp,
        )
        cache_key = self._cache_key_for(res, dir_info, model_hdr)

        for _join_pass in range(2):
            # 1. Instant disk cache hit
            cached = self.disk_cache.get_pcm(cache_key)
            if cached is not None:
                pcm, sr = cached
                if pcm.size > 0:
                    return SynthesisResult(
                        audio_f32=pcm,
                        sample_rate=sr,
                        from_cache=True,
                        voice_source=res.source,
                        mode_tag="cache",
                        char_id=res.char_id,
                        elapsed_ms=0.0,
                    )

            # 2. In-flight deduplication (join ongoing prefetch or current synthesis)
            created_future: concurrent.futures.Future[SynthesisResult | None] | None = None
            existing_fut: concurrent.futures.Future[SynthesisResult | None] | None = None
            existing_is_prefetch = False
            with self._lock:
                pair = self._inflight.get(cache_key)
                if pair is None or pair[0].done():
                    created_future = concurrent.futures.Future()
                    self._inflight[cache_key] = (created_future, bool(is_prefetch))
                else:
                    existing_fut, existing_is_prefetch = pair

            if existing_fut is not None:
                try:
                    joined = existing_fut.result(timeout=65.0)
                    if joined is not None:
                        return joined
                    # If a background prefetch silently returned None (e.g. 429 bailout),
                    # let a foreground caller try once cleanly on the next pass!
                    if not is_prefetch and existing_is_prefetch and not self._shutdown_ev.is_set():
                        continue
                    return None
                except Exception:
                    if not is_prefetch and existing_is_prefetch and not self._shutdown_ev.is_set():
                        continue
                    if is_prefetch:
                        return None
                    raise

            # 3. Perform Fish Audio S3-Pro-Free API request
            t0 = time.perf_counter()
            result: SynthesisResult | None = None

            def _pop_inflight() -> None:
                with self._lock:
                    cur_pair = self._inflight.get(cache_key)
                    if cur_pair is not None and cur_pair[0] is created_future:
                        self._inflight.pop(cache_key, None)

            try:
                result = self._call_fish_api_with_retry(
                    res=res,
                    dir_info=dir_info,
                    model_hdr=model_hdr,
                    cache_key=cache_key,
                    is_prefetch=is_prefetch,
                )
                if result is not None:
                    result.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                # Pop from `_inflight` BEFORE waking waiters so a retrying foreground caller never re-joins a done future!
                _pop_inflight()
                if created_future is not None and not created_future.done():
                    created_future.set_result(result)
                return result
            except Exception as exc:
                _pop_inflight()
                if created_future is not None and not created_future.done():
                    created_future.set_exception(exc)
                raise
            finally:
                # Guarantee `_inflight` is cleared and waiters NEVER deadlock on abnormal exits (e.g. BaseException/cancel)
                _pop_inflight()
                if created_future is not None and not created_future.done():
                    try:
                        created_future.set_result(None)
                    except Exception:
                        pass

        return None

    def _ensure_zeroshot_references(
        self,
        res: VoiceSpeakerResolution,
        ladder_idx: int,
    ) -> tuple[list[dict[str, Any]], str]:
        """
        Build highest-quality multi-clip Zero-Shot references from Steam `.molru` (`VOC_JP`),
        using Studio v6 `plus200` mastering and 100% verbatim official transcripts.
        """
        cid = res.char_id
        with self._lock:
            fail_until = self._zeroshot_fail_until.get(cid, 0.0)
            if fail_until > time.monotonic():
                raise RuntimeError(f"Zero-Shot 참조 음성 추출 대기 중 ({cid}/JP).")
            char_lock = self._zeroshot_extract_locks.setdefault(cid, threading.Lock())

        with char_lock:
            base_dir = get_user_models_dir() / cid / "JP"
            samples_dir = base_dir / "fish_samples"
            comb_wav = base_dir / f"{cid}_JP_FishAudio_Reference.wav"
            sample_wavs = sorted(samples_dir.glob("*.wav")) if samples_dir.is_dir() else []

            if not sample_wavs and not comb_wav.is_file():
                gdir = self._steam_game_dir()
                gd_dir = self._gamedata_dir_getter() if self._gamedata_dir_getter is not None else None
                self._log(f"🎙️ [미등록 캐릭터 최대품질 추출] {res.display_name_kr} ({cid}) 스팀 JP 원음 마스터링 중...")
                try:
                    ext_res = build_character_fish_reference(
                        res.char_data,
                        lang="JP",
                        game_dir=gdir,
                        gamedata_dir=gd_dir,
                        quality_profile="plus200",
                    )
                except Exception:
                    with self._lock:
                        self._zeroshot_fail_until[cid] = time.monotonic() + 60.0
                    raise
                sample_wavs = [Path(p) for p in (ext_res.get("sample_files") or []) if p]
                raw_comb = ext_res.get("combined_wav")
                if raw_comb:
                    comb_wav = Path(raw_comb)

            transcript_map: dict[str, str] = {}
            tr_json = samples_dir / "transcripts.json"
            if tr_json.is_file():
                try:
                    raw_tr = json.loads(tr_json.read_text(encoding="utf-8"))
                    if isinstance(raw_tr, dict):
                        transcript_map = raw_tr
                except Exception:
                    transcript_map = {}

        # Prefer clips with 100% verbatim official JP transcripts
        if sample_wavs and transcript_map:
            locked_wavs, _matched_texts, _used_lock = select_upload_samples_with_transcript_lock(
                sample_wavs,
                transcript_map,
            )
            ordered_wavs = locked_wavs if locked_wavs else sample_wavs
        else:
            ordered_wavs = sample_wavs

        max_clips, max_sec, max_bytes = _ZEROSHOT_CLIP_LADDER[
            max(0, min(ladder_idx, len(_ZEROSHOT_CLIP_LADDER) - 1))
        ]

        refs_payload: list[dict[str, Any]] = []
        total_sec = 0.0
        total_bytes = 0

        for wpath in ordered_wavs:
            if len(refs_payload) >= max_clips:
                break
            try:
                if not wpath.is_file() or wpath.is_symlink():
                    continue
                st = wpath.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_size > MAX_ZEROSHOT_WAV_BYTES:
                continue
            if total_bytes > 0 and (total_bytes + st.st_size) > max_bytes:
                continue
            # Estimate duration safely via soundfile header (fast, no full decode)
            try:
                info = sf.info(str(wpath))
                dur = float(info.duration or 0.0)
            except Exception:
                dur = 5.0
            if refs_payload and (total_sec + dur) > max_sec:
                continue

            try:
                wav_bytes = self._read_cached_wav(wpath, int(st.st_mtime_ns))
            except OSError:
                continue
            ref_txt = str(transcript_map.get(wpath.name) or transcript_map.get(wpath.stem) or "").strip()
            refs_payload.append({"audio": wav_bytes, "text": ref_txt})
            total_sec += dur
            total_bytes += len(wav_bytes)

        # Fallback to stitched studio master WAV if individual clips were unavailable
        try:
            if (
                not refs_payload
                and comb_wav.is_file()
                and not comb_wav.is_symlink()
                and 0 < comb_wav.stat().st_size <= MAX_ZEROSHOT_WAV_BYTES
            ):
                st = comb_wav.stat()
                refs_payload.append({"audio": self._read_cached_wav(comb_wav, int(st.st_mtime_ns)), "text": ""})
                return refs_payload, "ZS:stitched"
        except OSError:
            pass

        if not refs_payload:
            with self._lock:
                self._zeroshot_fail_until[cid] = time.monotonic() + 60.0
            raise RuntimeError(f"Zero-Shot 참조 음성을 준비할 수 없습니다 ({cid}/JP).")
        return refs_payload, f"ZS:{len(refs_payload)}clip/{total_sec:.0f}s"

    def _read_cached_wav(self, wav_path: Path, mtime_ns: int) -> bytes:
        key = str(wav_path)
        with self._lock:
            hit = self._zeroshot_wav_cache.get(key)
            if hit is not None and hit[0] == mtime_ns:
                return hit[1]
        data = wav_path.read_bytes()
        with self._lock:
            if len(self._zeroshot_wav_cache) >= 48:
                self._zeroshot_wav_cache.clear()
            self._zeroshot_wav_cache[key] = (mtime_ns, data)
        return data

    def _call_fish_api_with_retry(
        self,
        *,
        res: VoiceSpeakerResolution,
        dir_info: dict[str, Any],
        model_hdr: str,
        cache_key: str,
        is_prefetch: bool,
    ) -> SynthesisResult | None:
        api_key = str(self._api_key_getter() or "").strip()
        if not api_key:
            raise RuntimeError("Fish Audio API 키가 설정되지 않았습니다. 설정에서 API 키를 입력해 주세요.")

        tts_text = str(dir_info.get("tts_text") or "").strip()
        tts_speed = round(max(0.85, min(1.18, float(dir_info.get("speed", 1.00) or 1.00))), 2)
        hdr_low = model_hdr.strip().lower()
        s3_lang = "ja" if hdr_low.startswith("s3") else ""

        max_transient_retries = 1 if not is_prefetch else 0
        transient_retries = 0
        with self._lock:
            ladder_idx = self._zeroshot_ladder_idx
        last_zs_sig: tuple[int, int] | None = None
        max_loops = len(_ZEROSHOT_CLIP_LADDER) + max_transient_retries + 2

        for _loop in range(max_loops):
            if self._shutdown_ev.is_set():
                return None

            client = self._get_http_client()
            headers: dict[str, str] = {
                "Authorization": f"Bearer {api_key}",
                "model": model_hdr,
            }

            if res.source == "saved_model" and res.reference_id:
                headers["Content-Type"] = "application/json"
                payload_obj: dict[str, Any] = {
                    "text": tts_text,
                    "reference_id": res.reference_id,
                    "format": "pcm",
                    "sample_rate": FISH_PCM_SR,
                    "chunk_length": 200,
                    "normalize": True,
                    "latency": "balanced",
                    "temperature": float(dir_info.get("temperature", 0.72) or 0.72),
                    "top_p": float(dir_info.get("top_p", 0.80) or 0.80),
                    "repetition_penalty": float(dir_info.get("repetition_penalty", 1.12) or 1.12),
                }
                if s3_lang:
                    payload_obj["language"] = s3_lang
                if abs(tts_speed - 1.0) >= 0.005:
                    payload_obj["prosody"] = {"speed": tts_speed, "volume": 0.0}
                body_bytes = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
                mode_tag = f"ID:{res.reference_id[:8]}"
            else:
                refs_payload, mode_tag = self._ensure_zeroshot_references(res, ladder_idx)
                # If downscaling yielded the exact same clip set, step down further until payload actually shrinks
                while last_zs_sig is not None and ladder_idx + 1 < len(_ZEROSHOT_CLIP_LADDER):
                    cur_sig = (len(refs_payload), sum(len(x.get("audio") or b"") for x in refs_payload))
                    if cur_sig != last_zs_sig:
                        break
                    ladder_idx += 1
                    refs_payload, mode_tag = self._ensure_zeroshot_references(res, ladder_idx)
                last_zs_sig = (len(refs_payload), sum(len(x.get("audio") or b"") for x in refs_payload))
                headers["Content-Type"] = "application/msgpack"
                zs_obj: dict[str, Any] = {
                    "text": tts_text,
                    "references": refs_payload,
                    "format": "pcm",
                    "sample_rate": FISH_PCM_SR,
                    "chunk_length": 200,
                    "normalize": True,
                    "latency": "balanced",
                    "temperature": float(dir_info.get("temperature", 0.72) or 0.72),
                    "top_p": float(dir_info.get("top_p", 0.80) or 0.80),
                    "repetition_penalty": float(dir_info.get("repetition_penalty", 1.12) or 1.12),
                }
                if s3_lang:
                    zs_obj["language"] = s3_lang
                if abs(tts_speed - 1.0) >= 0.005:
                    zs_obj["prosody"] = {"speed": tts_speed, "volume": 0.0}
                body_bytes = msgpack.packb(zs_obj, use_bin_type=True)

            try:
                resp = client.post(FISH_TTS_URL, headers=headers, content=body_bytes)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                if self._shutdown_ev.is_set():
                    return None
                if is_prefetch:
                    return None
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    self._shutdown_ev.wait(timeout=0.5)
                    continue
                raise RuntimeError(f"Fish Audio 네트워크 오류: {exc}") from exc

            if resp.status_code == 200:
                raw_audio = resp.content
                if not raw_audio:
                    return None
                resp_ct = str((resp.headers or {}).get("content-type") or (resp.headers or {}).get("Content-Type") or "").lower()
                if resp_ct.startswith(("application/json", "text/html", "text/plain")):
                    snippet = raw_audio[:160].decode("utf-8", errors="ignore").strip()
                    raise RuntimeError(f"Fish Audio 비정상 응답({resp_ct}): {snippet}")
                # Fish `format="pcm"` returns raw 16-bit signed little-endian mono PCM
                if raw_audio[:4] in (b"RIFF", b"fLaC", b"OggS", b"ID3") or (
                    len(raw_audio) >= 2 and raw_audio[0] == 0xFF and (raw_audio[1] & 0xE0) == 0xE0
                ):
                    data_arr, sr = sf.read(io.BytesIO(raw_audio), dtype="float32", always_2d=False)
                    audio_f32 = _sanitize_pcm_f32(data_arr)
                else:
                    usable = len(raw_audio) - (len(raw_audio) % 2)
                    if usable < 2:
                        return None
                    pcm_i16 = np.frombuffer(raw_audio[:usable], dtype="<i2")
                    audio_f32 = _sanitize_pcm_f32(pcm_i16.astype(np.float32) / 32768.0)
                    sr = FISH_PCM_SR

                if audio_f32.size == 0:
                    return None

                # Trim excessive leading/trailing dead silence (> -48 dBFS) gently
                audio_f32 = _trim_edge_silence(audio_f32, sr)
                if audio_f32.size == 0:
                    return None

                # Persist losslessly to disk cache as FLAC
                try:
                    flac_bytes = _pcm_to_flac_bytes(audio_f32, sr)
                    self.disk_cache.put_audio_bytes(cache_key, flac_bytes, ext=".flac")
                except Exception:
                    pass

                # Smoothly recover prefetch speed on sustained success
                with self._lock:
                    self._consecutive_ok += 1
                    if self._consecutive_ok >= 5 and self._prefetch_gap_sec > 0.35:
                        self._prefetch_gap_sec = max(0.35, round(self._prefetch_gap_sec * 0.75, 2))
                        self._consecutive_ok = 0

                return SynthesisResult(
                    audio_f32=audio_f32,
                    sample_rate=sr,
                    from_cache=False,
                    voice_source=res.source,
                    mode_tag=mode_tag,
                    char_id=res.char_id,
                    elapsed_ms=0.0,
                )

            # Adaptive Zero-Shot payload down-scaling on 400 / 413 / 422
            if res.source != "saved_model" and resp.status_code in (400, 413, 422):
                if ladder_idx + 1 < len(_ZEROSHOT_CLIP_LADDER):
                    ladder_idx += 1
                    with self._lock:
                        self._zeroshot_ladder_idx = max(self._zeroshot_ladder_idx, ladder_idx)
                    self._log(
                        f"🔧 [Zero-Shot 조합 자동 조정] HTTP {resp.status_code} → "
                        f"클립 상한 {_ZEROSHOT_CLIP_LADDER[ladder_idx][0]}개로 재시도"
                    )
                    continue

            # Adaptive HTTP 429 rate-limit backoff
            if resp.status_code == 429:
                retry_after = _parse_retry_after(resp.headers, default=2.5)
                with self._lock:
                    self._consecutive_ok = 0
                    self._prefetch_gap_sec = min(4.0, max(1.5, self._prefetch_gap_sec * 1.8))
                    self._rate_limit_until = max(self._rate_limit_until, time.monotonic() + retry_after)
                    gap_now = self._prefetch_gap_sec
                if is_prefetch:
                    return None
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    self._log(f"⏳ [Fish 429 속도 제한] {retry_after:.1f}초 후 재시도 (프리페치 간격 {gap_now:.1f}초로 완화)")
                    if self._shutdown_ev.wait(timeout=retry_after):
                        return None
                    continue
                raise RuntimeError("Fish Audio 무료 호출 한도(HTTP 429) — 잠시 후 자동 복구됩니다.")

            if resp.status_code in (401, 403):
                with self._lock:
                    self._rate_limit_until = max(self._rate_limit_until, time.monotonic() + 15.0)
                    self._prefetch_targets.clear()
                raise RuntimeError(f"Fish Audio API 인증 오류 (HTTP {resp.status_code}). API 키를 확인해 주세요.")
            if resp.status_code == 402:
                with self._lock:
                    self._rate_limit_until = max(self._rate_limit_until, time.monotonic() + 15.0)
                    self._prefetch_targets.clear()
                raise RuntimeError("Fish Audio 크레딧/요금제 한도 (HTTP 402). s3-pro-free 설정을 확인해 주세요.")

            if resp.status_code >= 500:
                if is_prefetch:
                    return None
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    if self._shutdown_ev.wait(timeout=0.8):
                        return None
                    continue

            snippet = (resp.text or "")[:160].strip()
            raise RuntimeError(f"Fish Audio HTTP {resp.status_code}: {snippet}")

        return None


def _trim_edge_silence(audio_f32: np.ndarray, sr: int) -> np.ndarray:
    arr = _sanitize_pcm_f32(audio_f32)
    # Never aggressively trim short exclamations/breaths (< 0.50s)
    if arr.size < int(sr * 0.50):
        return arr
    thr = 10.0 ** (-54.0 / 20.0)
    nz = np.flatnonzero(np.abs(arr) > thr)
    if nz.size == 0:
        return arr
    pad_l = int(sr * 0.04)
    pad_r = int(sr * 0.10)
    start = max(0, int(nz[0]) - pad_l)
    end = min(arr.size, int(nz[-1]) + pad_r)
    trimmed = arr[start:end]
    if trimmed.size < int(sr * 0.15):
        return arr
    return np.ascontiguousarray(trimmed, dtype=np.float32)
