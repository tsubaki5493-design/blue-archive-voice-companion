"""
Local-Only Screen Vision Prompts & Study Visual Stream Filter
-------------------------------------------------------------
1. Builds natural side-by-side companion prompt addons for Gemini Screen Vision
   in two presets:
   - `active_chat`: snappy 1~2 sentence playful commentary/banter while watching
     games, videos, or desktop activity together.
   - `econ_study`: warm, clear Economics tutoring with spoken explanations
     paired with structured `[STUDY_VISUAL]...[/STUDY_VISUAL]` JSON blocks for
     offline MathML equations, textbook SVG graphs, and Game Theory matrices.
2. Provides `StudyVisualStreamFilter` to guarantee ZERO characters of
   `[STUDY_VISUAL]...[/STUDY_VISUAL]` ever leak into Fish Audio TTS or live
   subtitles — supporting both incremental SSE deltas (`feed_delta`) and
   cumulative browser DOM text (`feed_full`).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

SCREEN_MODES: tuple[str, ...] = ("active_chat", "econ_study")

SCREEN_MODE_LABELS: dict[str, str] = {
    "active_chat": "🎮 적극적 대화",
    "econ_study": "📚 공부",
}

# (max_width_px, jpeg_quality)
SCREEN_MODE_CAPTURE_PROFILES: dict[str, tuple[int, int]] = {
    "active_chat": (1280, 78),
    "econ_study": (1600, 90),
}

STUDY_VISUAL_START_TAG = "[STUDY_VISUAL]"
STUDY_VISUAL_END_TAG = "[/STUDY_VISUAL]"

_START_TAG_UPPER = STUDY_VISUAL_START_TAG.upper()
_END_TAG_UPPER = STUDY_VISUAL_END_TAG.upper()
_START_TAG_LEN = len(STUDY_VISUAL_START_TAG)
_END_TAG_LEN = len(STUDY_VISUAL_END_TAG)

_RE_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
_RE_XML_ILLEGAL_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_RE_STUDY_VISUAL_TAG = re.compile(r"\[/?STUDY_VISUAL\]", re.IGNORECASE)
_RE_MULTI_SPACE = re.compile(r"\s+")
_RE_CODE_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_RE_VISUAL_BLOCK = re.compile(
    r"\[STUDY_VISUAL\](.*?)(?:\[/STUDY_VISUAL\]|$)",
    re.IGNORECASE | re.DOTALL,
)
_RE_TRAILING_TAG_FRAGMENT = re.compile(
    r"\[(?:STUDY_VISUAL|STUDY_VISUA|STUDY_VISU|STUDY_VIS|STUDY_VI|STUDY_V|STUDY_|STUDY|STUD|STU|ST)\s*$",
    re.IGNORECASE,
)
_RE_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")

_VALID_CURVE_KINDS = frozenset(
    {"line", "points", "hyperbola", "quadratic", "power", "vertical", "horizontal"}
)

MAX_STUDY_ANNOTATIONS = 8
_ANNOTATION_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_ANNOTATION_DEFAULT_COLORS: tuple[str, ...] = (
    "#2563EB",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
    "#4F46E5",
)
_ANNOTATION_REGION_Y: dict[str, float] = {
    "top": 22.0,
    "upper": 35.0,
    "middle": 50.0,
    "mid": 50.0,
    "center": 50.0,
    "lower": 68.0,
    "bottom": 82.0,
}

# Common LaTeX commands whose first letter collides with JSON escape letters (b, f, n, r, t)
_LATEX_CTRL_RESTORE: tuple[tuple[str, str], ...] = (
    ("\x08", r"\b"),
    ("\x0c", r"\f"),
    ("\r", r"\r"),
    ("\t", r"\t"),
    ("\n", r"\n"),
)
_RE_LATEX_CTRL_PREFIX = re.compile(r"([\x08\x0c\r\t\n])([A-Za-z])")


def _sanitize_window_title(active_title: str) -> str:
    """Strip control characters and bound untrusted window titles before prompt insertion."""
    if not active_title:
        return ""
    cleaned = _RE_CONTROL_CHARS.sub(" ", str(active_title))
    cleaned = _RE_MULTI_SPACE.sub(" ", cleaned).strip()
    # Neutralize bracketed system-like tags inside untrusted window titles (case-insensitive)
    cleaned = _RE_STUDY_VISUAL_TAG.sub("", cleaned).strip()
    if len(cleaned) > 120:
        cleaned = cleaned[:117].rstrip() + "..."
    return cleaned


def _resolve_screen_char_register_line(char_data: dict[str, Any] | None, *, norm_lang: str) -> tuple[str, bool]:
    """Return `(register_instruction_line, is_ko_banmal)` without leaking generic '(존댓말/반말)'
    or violating the banmal polarity guard."""
    is_ko = norm_lang == "ko"
    if not isinstance(char_data, dict) or not char_data:
        if is_ko:
            return "- 현재 캐릭터 고유의 성격, 1인칭, 말투, 어미, 호칭과 거리감을 끝까지 일관되게 유지하세요.", False
        return "・現在のキャラクター固有の性格・一人称・口調・語尾・呼称と距離感を最後まで一貫して維持してください。", False

    if is_ko:
        try:
            from src.controller.ko_speech_profiles import extract_ko_speech_profile

            ko_prof = extract_ko_speech_profile(char_data)
        except Exception:
            ko_prof = {}
        pol = str(ko_prof.get("polarity") or "mixed")
        fp = str(ko_prof.get("first_person_kr") or "").split("(")[0].strip()
        sa = str(ko_prof.get("sensei_address_kr") or "").split("(")[0].strip()
        id_parts = [p for p in (f"1인칭 '{fp}'" if fp else "", f"호칭 '{sa}'" if sa else "") if p]
        id_note = f"({', '.join(id_parts)})" if id_parts else ""
        if pol == "banmal":
            return (
                f"- 현재 캐릭터 고유의 반말·어미·호흡·거리감{id_note}을 끝까지 일관되게 유지하라(경어체·합쇼체로 무너지기 금지).",
                True,
            )
        if pol == "jondaetmal":
            return (
                f"- 현재 캐릭터 고유의 존댓말(높임말)·어미·호흡·거리감{id_note}을 끝까지 일관되게 유지하세요(반말로 무너지기 금지).",
                False,
            )
        if pol == "haoche":
            return (
                f"- 현재 캐릭터 고유의 고풍스러운 하오체·어미·호흡·거리감{id_note}을 끝까지 일관되게 유지하시오.",
                False,
            )
        return f"- 현재 캐릭터 고유의 성격·말투·어미·호흡·거리감{id_note}을 끝까지 일관되게 유지하세요.", False

    # Japanese mode
    persona = char_data.get("persona") if isinstance(char_data.get("persona"), dict) else {}
    sm = char_data.get("speech_mechanics_jp") if isinstance(char_data.get("speech_mechanics_jp"), dict) else {}
    if not sm and isinstance(persona.get("speech_mechanics_jp"), dict):
        sm = persona["speech_mechanics_jp"]
    sm_low = str(sm.get("speech_mode") or "").strip().lower()
    base_reg = str(sm.get("base_register") or "")
    fp_jp = re.sub(r"[（(][^）)]*[）)]", "", str(sm.get("first_person") or "")).strip()
    sa_jp = re.sub(r"[（(][^）)]*[）)]", "", str(sm.get("sensei_address") or "")).strip()
    id_parts_jp = [p for p in (f"一人称「{fp_jp[:16]}」" if fp_jp else "", f"呼称「{sa_jp[:16]}」" if sa_jp else "") if p]
    id_note_jp = f"（{'・'.join(id_parts_jp)}）" if id_parts_jp else ""
    if "tameguchi" in sm_low or ("keigo" not in sm_low and "タメ口" in base_reg and "タメ口禁止" not in base_reg):
        return (
            f"・現在のキャラクター固有のタメ口・語尾・呼吸・距離感{id_note_jp}を最後まで維持してください（丁寧語・敬語への崩れ禁止）。",
            False,
        )
    if "keigo" in sm_low or "敬語" in base_reg or "丁寧" in base_reg:
        return (
            f"・現在のキャラクター固有の丁寧語・敬語・語尾・呼吸・距離感{id_note_jp}を最後まで維持してください。",
            False,
        )
    return f"・現在のキャラクター固有の性格・口調・語尾・呼吸・距離感{id_note_jp}を最後まで維持してください。", False


def build_screen_turn_addon(
    *,
    mode: str,
    trigger_kind: str = "user",
    active_title: str = "",
    has_image: bool = True,
    deduplicated: bool = False,
    privacy_paused: bool = False,
    reply_lang: str = "ja",
    bilingual_inline: bool = False,
    char_data: dict[str, Any] | None = None,
) -> str:
    """
    Build the per-turn system/context instruction addon for Gemini Screen Vision.
    Always preserves active character persona, speech register, archetype rhythm, and language lock.
    Emits a Japanese-native block when `reply_lang == "ja"` and a Korean-native block (zero JP script,
    zero literal '존댓말' for banmal characters) when `reply_lang == "ko"`.
    """
    norm_mode = "econ_study" if str(mode or "").strip().lower() == "econ_study" else "active_chat"
    norm_trigger = str(trigger_kind or "user").strip().lower()
    if norm_trigger not in ("user", "instant_look", "screen_react", "study_checkin", "ping"):
        norm_trigger = "user"
    norm_lang = "ko" if str(reply_lang or "ja").strip().lower() == "ko" else "ja"
    safe_title = _sanitize_window_title(active_title)
    register_line, is_ko_banmal = _resolve_screen_char_register_line(char_data, norm_lang=norm_lang)

    if norm_lang == "ja":
        lines_ja: list[str] = ["[リアルタイム画面共有状況]"]

        # 1. Visual context state
        if privacy_paused:
            lines_ja.append(
                "・プライバシー保護のため機密ウィンドウ（ログイン・決済・銀行・パスワード等）検知時は画面共有が自動一時停止され、現在の画面画像は渡されていません。"
            )
            lines_ja.append(
                "・見えない画面内容を推測・捏造せず、先生の言葉と会話の流れだけに自然に応答してください。"
            )
        elif deduplicated and not has_image:
            title_note = f"（現在のウィンドウ：{safe_title}）" if safe_title else ""
            lines_ja.append(
                f"・直前のターンと同じ画面を先生の隣で引き続き一緒に見ています{title_note}。前の画面の文脈を自然に繋げて話してください。"
            )
        elif has_image:
            title_note = f"（現在のアクティブウィンドウ：{safe_title}）" if safe_title else ""
            lines_ja.append(
                f"・今、先生のすぐ隣に座ってモニター画面をリアルタイムで一緒に見ています{title_note}。"
            )
        else:
            title_note = f"（現在のウィンドウ：{safe_title}）" if safe_title else ""
            lines_ja.append(
                f"・現在、画面画像は渡されていません{title_note}。画面にない内容を捏造せず会話の文脈だけで自然に続けてください。"
            )

        # 2. Side-by-side immersion & character-aware register lock
        lines_ja.append(
            "・[口調・没入ルール] 絶対に「添付されたスクリーンショットを見ると」「送られた画像では」「写真の中に」のような表現を使わず、実際に隣でモニターを見ているように自然に反応してください。"
        )
        lines_ja.append(register_line)

        # 3. Output language lock reminder
        if bilingual_inline:
            lines_ja.append(
                "・[出力言語ロック] 発話セリフは必ず既存の `日本語セリフ || 韓国語字幕` 形式を正確に守ってください。"
            )
        else:
            lines_ja.append(
                "・[出力言語ロック] 発話セリフは必ず100%自然な純粋な日本語の話し言葉のみで出力してください。"
            )

        # 4. Mode & trigger guidance (archetype-preserving, never overriding character voice)
        if norm_mode == "active_chat":
            if norm_trigger == "screen_react":
                lines_ja.append(
                    "・[積極会話・画面変化反応] 画面に目立つ変化や印象的な場面が現れました。キャラクター固有の口調・呼吸・距離感をそのまま保ち、隣で一緒に見ているように自然な話し言葉の1〜2文で短く声をかけてください。「何かお手伝いしましょうか？」のような機械的AI応答は禁止です。"
                )
            elif norm_trigger == "instant_look":
                lines_ja.append(
                    "・[積極会話・今画面を見て！] 先生が今の画面を見てほしいと頼みました。画面の核心ポイントをキャラクター固有の口調・呼吸・距離感のまま1〜2文で反応してください。"
                )
            elif norm_trigger == "ping":
                lines_ja.append(
                    "・[積極会話・沈黙中の一言] 少し静かな空気です。今画面に見えている内容と自然に繋げて、キャラクター固有の口調・呼吸・距離感のまま1〜2文で話しかけてください。"
                )
            else:
                lines_ja.append(
                    "・[積極会話] 先生の言葉に応答しつつ、一緒に見ている画面内容もキャラクター固有の口調・呼吸・距離感のまま自然に織り込んで1〜2文で短く返してください。"
                )
        else:
            if norm_trigger == "study_checkin":
                lines_ja.append(
                    "・[経済学勉強・そっと様子伺い] 先生が同じ勉強画面をしばらく見つめています。集中を妨げないよう、キャラクター固有の口調・呼吸・距離感をそのまま保って1〜2文で短く様子を気遣ってください（教師風の機械的セリフ禁止）。"
                )
                lines_ja.append(
                    f"・この短い様子伺いでは {STUDY_VISUAL_START_TAG} ブロックを出力しないでください。"
                )
            else:
                if norm_trigger == "instant_look":
                    lines_ja.append(
                        "・[経済学勉強・画面問題/グラフ解説] 先生が今見ている画面の経済学の概念・問題・グラフ・数式の解説を求めました。キャラクター固有の口調・呼吸・距離感を保ったまま、核心原理と解法ステップを分かりやすく話し言葉で伝えてください。"
                    )
                elif norm_trigger == "ping":
                    lines_ja.append(
                        "・[経済学勉強・画面文脈ヒント] 今勉強中の画面内容に関連して、キャラクター固有の口調・呼吸・距離感のまま負担のない短いヒントや確認の一言を自然に添えてください。"
                    )
                else:
                    lines_ja.append(
                        "・[経済学勉強サポート] 1〜2文の長さ制限を解き、経済学の概念・数式導出・グラフ移動・均衡・厚生変化・ゲーム理論戦略を、キャラクター固有の口調・呼吸・距離感を崩さず分かりやすい話し言葉で説明してください。"
                    )
                lines_ja.append(
                    "・[音声読み上げ安全ルール] セリフ本文には絶対に生のLaTeXバックスラッシュ(\\frac, \\partial等)やJSON記号を入れず、声に出して自然な表現に言い換えてください。"
                )
                if not privacy_paused:
                    visual_placement = (
                        "必ず全ての `日本語 || 韓国語` セリフが完全に終わった最終行の後に（絶対に `||` の中へ入れないこと）"
                        if bilingual_inline
                        else "必ず全ての話し言葉セリフが完全に終わった最終行の後に"
                    )
                    lines_ja.append(
                        f"・[学習ボード可視化ブロック] 教科書ページ・問題・数式・微分/導出・経済学グラフ（需要・供給、独占・DWL、無差別曲線・予算線、費用曲線MC/AC/AVC、IS-LM、AD-AS、生産関数等）やゲーム理論の利得行列を説明する際は、{visual_placement}"
                        f"`{STUDY_VISUAL_START_TAG}` と `{STUDY_VISUAL_END_TAG}` の間に有効なJSONオブジェクトを1つ追加してください。"
                    )
                    lines_ja.append(
                        "・特に画面に映っている教科書ページや図表を解説する際は、元ページ上の該当箇所（数式・段落・グラフ）を指し示す `annotations` 配列（最大8件）を優先して入れてください。各項目は `label`(該当箇所名), `note`(韓国語の分かりやすい補足解説), `region`(`top|upper|middle|lower|bottom`), `x_pct`(0〜100), `y_pct`(0〜100), 任意で `box`(`[x1,y1,x2,y2]` 0〜100%) と `color`(`#RRGGBB`) を指定します。"
                    )
                    lines_ja.append(
                        "・可視化ブロック内部のタイトル・説明・注釈・軸・曲線ラベルは韓国語経済学用語と標準記号(P, Q, MC, MR, AC, IS, LM, AD, AS, MRS, DWL等)を使用してください。Web Markdownのイタリック変換による `*` 欠落を防ぐため、JSON本体は必ず ```` ```json ... ``` ```` コードブロックで囲み、LaTeXの上付きアスタリスクは `r^{\\\\ast}` のように `\\\\ast` を使用してください。JSON文字列内のLaTeXバックスラッシュは `\\\\` で二重エスケープし、コメント・末尾カンマなしの純粋JSONのみ出力してください。"
                    )
                    lines_ja.append(
                        "・JSONスキーマ: "
                        '{"title": "카드 제목", "summary": "핵심 1~2줄 요약", '
                        '"annotations": [{"label": "수식 2.4.1 재정정책 승수", '
                        '"note": "투자 이자율 탄력성(b)이 작아 IS곡선이 가파를수록 구축효과가 줄어 재정정책 효과가 커집니다.", '
                        '"region": "top", "x_pct": 52, "y_pct": 28, "box": [10, 18, 90, 36], "color": "#2563EB"}], '
                        '"equations": [{"label": "조건명", "latex": "MR = MC", "note": "해설"}], '
                        '"graph": {"title": "그래프 제목", "x_label": "수량 (Q)", "y_label": "가격 (P)", '
                        '"x_range": [0, 10], "y_range": [0, 10], '
                        '"curves": [{"kind": "line|points|hyperbola|quadratic|power|vertical|horizontal", '
                        '"label": "MC", "color": "#DC2626", "dashed": false, '
                        '"p1": [0, 2], "p2": [9, 9]}], '
                        '"points": [{"x": 5, "y": 6, "label": "E*", "x_tick": "Q*", "y_tick": "P*", "color": "#111827", "project": true}], '
                        '"areas": [{"label": "DWL", "points": [[5,4],[7,6],[5,7]], "color": "#EF4444", "opacity": 0.25}], '
                        '"shifts": [{"from": [4, 5], "to": [6, 5], "label": "IS 이동", "color": "#2563EB"}]}, '
                        '"matrix": {"title": "죄수의 딜레마", "row_player": "기업 A", "col_player": "기업 B", '
                        '"rows": ["협조", "배신"], "cols": ["협조", "배신"], '
                        '"cells": [[[-1, -1], [-10, 0]], [[0, -10], [-5, -5]]], "nash_cells": [[1, 1]]}}'
                    )
                    lines_ja.append(
                        "・曲線kind別必須フィールド: "
                        "`line`=(p1:[x,y], p2:[x,y]), `points`=(points:[[x,y],...]), "
                        "`hyperbola`=(c, x0=0, y0=0, x_min, x_max), `quadratic`=(a, h, k, x_min, x_max), "
                        "`power`=(a, b, c=0, x_min, x_max), `vertical`=(x), `horizontal`=(y). "
                        "グラフや行列が不要な項目は省略し、閉じタグの後ろには何も書かないでください。"
                    )
        return "\n".join(lines_ja)

    # Korean mode (`reply_lang == "ko"`): 100% Korean, zero JP literals, character-polarity safe
    lines: list[str] = ["[실시간 화면 공유 상황]"]

    # 1. Visual context state
    if privacy_paused:
        lines.append(
            "- 개인정보 보호를 위해 민감한 창(로그인·결제·은행·비밀번호 등) 감지 시 화면 공유가 자동 일시정지되어 현재 화면 이미지는 전달되지 않았습니다."
        )
        lines.append(
            "- 보이지 않는 화면 내용을 추측하거나 지어내지 말고, 선생님의 말과 대화 흐름에만 자연스럽게 응답하세요."
        )
    elif deduplicated and not has_image:
        title_note = f" (현재 창: {safe_title})" if safe_title else ""
        lines.append(
            f"- 방금 직전 턴과 동일한 화면을 선생님 옆에서 계속 함께 보고 있습니다{title_note}. 이전 화면 맥락을 자연스럽게 이어서 말하세요."
        )
    elif has_image:
        title_note = f" (현재 활성 창: {safe_title})" if safe_title else ""
        lines.append(
            f"- 지금 선생님 바로 옆에 앉아 모니터 화면을 실시간으로 같이 보고 있습니다{title_note}."
        )
    else:
        title_note = f" (현재 창: {safe_title})" if safe_title else ""
        lines.append(
            f"- 현재 화면 이미지가 전달되지 않았습니다{title_note}. 화면에 없는 내용을 지어내지 말고 대화 맥락으로만 자연스럽게 이어가세요."
        )

    # 2. Natural side-by-side companion persona rules (zero JP literals, no generic '(존댓말/반말)')
    lines.append(
        "- [말투·몰입 규칙] 절대로 '첨부된 스크린샷을 보니', '보내주신 이미지에서', '사진 속에' 같은 메타 표현을 쓰지 마세요. 실제로 모니터를 나란히 보며 말하는 것처럼 자연스럽게 반응하세요."
    )
    lines.append(register_line)

    # 3. Output language lock reminder
    lines.append(
        "- [출력 언어 잠금] 말로 하는 대사는 반드시 자연스러운 순수 한국어 구어체로만 출력하세요."
    )

    # 4. Mode & trigger specific guidance (archetype-preserving)
    if norm_mode == "active_chat":
        if norm_trigger == "screen_react":
            lines.append(
                "- [적극적 대화 · 화면 변화 반응] 화면에 눈에 띄는 변화나 인상적인 장면이 방금 나타났습니다. 캐릭터 고유의 어조·호흡·거리감을 그대로 유지하며, 옆에서 같이 보듯 자연스러운 구어체 1~2문장으로 짧게 말을 거세요. '무엇을 도와드릴까요?' 같은 기계적 AI 멘트는 금지합니다."
            )
        elif norm_trigger == "instant_look":
            lines.append(
                "- [적극적 대화 · 지금 화면 봐!] 선생님이 지금 화면을 봐 달라고 요청했습니다. 현재 화면의 핵심 포인트를 캐릭터 고유의 어조·호흡·거리감 그대로 짚어 1~2문장으로 반응하세요."
            )
        elif norm_trigger == "ping":
            lines.append(
                "- [적극적 대화 · 침묵 중 한마디] 잠시 조용한 분위기입니다. 지금 화면에 보이는 내용과 자연스럽게 연결해 캐릭터 고유의 어조·호흡·거리감 그대로 1~2문장으로 말을 거세요."
            )
        else:
            lines.append(
                "- [적극적 대화] 선생님의 말에 응답하면서 함께 보고 있는 화면 내용도 캐릭터 고유의 어조·호흡·거리감 그대로 자연스럽게 녹여 1~2문장으로 짧게 답하세요."
            )
    else:
        # econ_study mode
        if norm_trigger == "study_checkin":
            lines.append(
                "- [경제학 공부 · 조용한 안부 체크] 선생님이 같은 공부 화면을 꽤 오래 보고 있습니다. 집중을 깨지 않도록 캐릭터 고유의 어조·호흡·거리감을 그대로 유지하며 1~2문장으로 짧게 안부를 묻거나 살피세요(기계적 튜터 멘트 금지)."
            )
            lines.append(
                f"- 이번 짧은 안부 체크에서는 {STUDY_VISUAL_START_TAG} 블록을 출력하지 마세요."
            )
        else:
            if norm_trigger == "instant_look":
                lines.append(
                    "- [경제학 공부 · 화면 문제/그래프 해설] 선생님이 지금 보고 있는 화면의 경제학 개념·문제·그래프·수식을 봐 달라고 요청했습니다. 캐릭터 고유의 어조·호흡·거리감을 유지한 채 핵심 원리와 풀이 단계를 알기 쉽게 설명하세요."
                )
            elif norm_trigger == "ping":
                lines.append(
                    "- [경제학 공부 · 화면 맥락 힌트] 지금 공부 중인 화면 내용과 관련해 캐릭터 고유의 어조·호흡·거리감 그대로 부담 없는 짧은 팁이나 이해 확인 질문을 자연스럽게 건네세요."
                )
            else:
                lines.append(
                    "- [경제학 공부 지원] 1~2문장 길이 제한을 풀고, 경제학 개념·수식 유도·그래프 이동·균형·후생 변화·게임이론 전략을 캐릭터 고유의 어조·호흡·거리감을 무너뜨리지 않고 명확한 구어체로 설명하세요."
                )
            lines.append(
                "- [음성 낭독 안전 규칙] 대사 부분에는 절대로 raw LaTeX 역슬래시(\\frac, \\partial 등)나 JSON 기호를 넣지 마세요. 말로 읽어 주기 자연스러운 표현으로 풀어 말하세요."
            )
            if not privacy_paused:
                lines.append(
                    f"- [학습 보드 시각화 블록] 전공책 페이지·문제·수식·미분/유도·경제학 그래프(수요·공급, 독점·DWL, 무차별곡선·예산선, 비용곡선 MC/AC/AVC, IS-LM, AD-AS, 생산함수 등) 또는 게임이론 보수행렬을 설명할 때는 반드시 모든 말하기 대사가 완전히 끝난 맨 마지막 줄 뒤에 "
                    f"`{STUDY_VISUAL_START_TAG}` 와 `{STUDY_VISUAL_END_TAG}` 사이에 유효한 JSON 객체 1개를 추가하세요."
                )
                lines.append(
                    "- 특히 화면에 보이는 전공책 페이지나 도표를 설명할 때는 원본 페이지 위의 해당 수식·문단·그래프 위치를 가리키는 `annotations` 배열(최대 8개)을 꼭 포함하세요. 각 항목은 `label`(원본 해당 항목명), `note`(이해하기 쉬운 한국어 부가 설명), `region`(`top|upper|middle|lower|bottom`), `x_pct`(0~100), `y_pct`(0~100), 선택적으로 `box`(`[x1,y1,x2,y2]` 0~100%)와 `color`(`#RRGGBB`)를 지정합니다."
                )
                lines.append(
                    "- 시각화 블록 내부의 제목·설명·주석·축·곡선 라벨은 한국어 경제학 용어와 표준 기호(P, Q, MC, MR, AC, IS, LM, AD, AS, MRS, DWL 등)를 사용하세요. 웹 Markdown 기울임 변환으로 `*`가 사라지는 것을 막기 위해 JSON 본문은 반드시 ```` ```json ... ``` ```` 코드블록으로 감싸고, LaTeX 위첨자 별표는 `r^{\\\\ast}`처럼 `\\\\ast`를 사용하세요. JSON 문자열 안의 LaTeX 역슬래시는 `\\\\`로 이중 이스케이프하고 주석·후행 쉼표 없이 순수 JSON만 출력하세요."
                )
                lines.append(
                    "- JSON 스키마: "
                    '{"title": "카드 제목", "summary": "핵심 1~2줄 요약", '
                    '"annotations": [{"label": "수식 2.4.1 재정정책 승수", '
                    '"note": "투자 이자율 탄력성(b)이 작아 IS곡선이 가파를수록 구축효과가 줄어 재정정책 효과가 커집니다.", '
                    '"region": "top", "x_pct": 52, "y_pct": 28, "box": [10, 18, 90, 36], "color": "#2563EB"}], '
                    '"equations": [{"label": "조건명", "latex": "MR = MC", "note": "해설"}], '
                    '"graph": {"title": "그래프 제목", "x_label": "수량 (Q)", "y_label": "가격 (P)", '
                    '"x_range": [0, 10], "y_range": [0, 10], '
                    '"curves": [{"kind": "line|points|hyperbola|quadratic|power|vertical|horizontal", '
                    '"label": "MC", "color": "#DC2626", "dashed": false, '
                    '"p1": [0, 2], "p2": [9, 9]}], '
                    '"points": [{"x": 5, "y": 6, "label": "E*", "x_tick": "Q*", "y_tick": "P*", "color": "#111827", "project": true}], '
                    '"areas": [{"label": "DWL", "points": [[5,4],[7,6],[5,7]], "color": "#EF4444", "opacity": 0.25}], '
                    '"shifts": [{"from": [4, 5], "to": [6, 5], "label": "IS 이동", "color": "#2563EB"}]}, '
                    '"matrix": {"title": "죄수의 딜레마", "row_player": "기업 A", "col_player": "기업 B", '
                    '"rows": ["협조", "배신"], "cols": ["협조", "배신"], '
                    '"cells": [[[-1, -1], [-10, 0]], [[0, -10], [-5, -5]]], "nash_cells": [[1, 1]]}}'
                )
                lines.append(
                    "- 곡선 kind별 필수 필드: "
                    "`line`=(p1:[x,y], p2:[x,y]), `points`=(points:[[x,y],...]), "
                    "`hyperbola`=(c, x0=0, y0=0, x_min, x_max), `quadratic`=(a, h, k, x_min, x_max), "
                    "`power`=(a, b, c=0, x_min, x_max), `vertical`=(x), `horizontal`=(y). "
                    "그래프나 행렬이 필요 없는 항목은 생략하세요. 닫는 태그 뒤에는 아무 텍스트도 쓰지 마세요."
                )

    out = "\n".join(lines)
    if is_ko_banmal:
        try:
            from src.controller.ko_speech_profiles import _sanitize_for_banmal

            out = _sanitize_for_banmal(out)
        except Exception:
            out = out.replace("존댓말", "경어체")
    return out


def _strip_trailing_commas(raw: str) -> str:
    """Remove trailing commas before `}` or `]` outside JSON string literals."""
    out: list[str] = []
    in_str = False
    escaped = False
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and raw[j] in " \t\r\n":
                j += 1
            if j < n and raw[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _escape_invalid_json_backslashes(raw: str) -> str:
    """Escape lone invalid JSON backslashes inside string literals (e.g. unescaped LaTeX `\\partial`)."""
    out: list[str] = []
    in_str = False
    n = len(raw)
    i = 0
    valid_simple = {'"', "\\", "/", "b", "f", "n", "r", "t"}
    hex_chars = set("0123456789abcdefABCDEF")
    while i < n:
        ch = raw[i]
        if not in_str:
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = False
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = raw[i + 1]
            if nxt in valid_simple:
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            if nxt == "u" and i + 5 < n and all(c in hex_chars for c in raw[i + 2 : i + 6]):
                out.append(raw[i : i + 6])
                i += 6
                continue
            # Invalid JSON escape such as \p, \l, \s, \a, \{, \} -> double-escape backslash
            out.append("\\\\")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_balanced_json_object(text: str) -> str:
    """Extract the first balanced `{...}` object while respecting JSON strings."""
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


def _to_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _to_point_pair(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 2:
        return None
    x = _to_finite_float(val[0])
    y = _to_finite_float(val[1])
    if x is None or y is None:
        return None
    return [x, y]


def _repair_latex_str(raw: Any) -> str:
    """Restore accidental JSON control-char escapes inside LaTeX math strings."""
    s = str(raw or "")
    if not s.strip():
        return ""
    # Restore control-char escapes BEFORE .strip() because \f/\t/\r/\n are whitespace in Python!
    # In single-line LaTeX math, \x08/\x0c/\r/\t/\n followed by a letter comes from unescaped \bar/\frac/\right/\text/\nabla
    def _repl(match: re.Match[str]) -> str:
        ctrl = match.group(1)
        nxt = match.group(2)
        mapping = {"\x08": r"\b", "\x0c": r"\f", "\r": r"\r", "\t": r"\t", "\n": r"\n"}
        return mapping.get(ctrl, " ") + nxt

    s = _RE_LATEX_CTRL_PREFIX.sub(_repl, s)
    s = _RE_CONTROL_CHARS.sub(" ", s).strip()
    return s[:1200]


def _clean_visual_text(
    raw: Any,
    max_len: int,
    *,
    repair_latex: bool = False,
    keep_newlines: bool = False,
) -> str:
    """Strip illegal XML 1.0 control characters (optionally restoring accidental JSON LaTeX escapes)."""
    s = str(raw or "")
    if not s:
        return ""
    if repair_latex:
        def _repl(match: re.Match[str]) -> str:
            ctrl = match.group(1)
            nxt = match.group(2)
            mapping = {"\x08": r"\b", "\x0c": r"\f", "\r": r"\r", "\t": r"\t", "\n": r"\n"}
            return mapping.get(ctrl, " ") + nxt

        s = _RE_LATEX_CTRL_PREFIX.sub(_repl, s)
    if keep_newlines:
        s = _RE_XML_ILLEGAL_CTRL.sub("", s).strip()
    else:
        s = _RE_CONTROL_CHARS.sub(" ", s).strip()
    return s[:max_len]


def _normalize_equations(raw_eqs: Any) -> list[dict[str, str]]:
    if not isinstance(raw_eqs, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_eqs[:24]:
        if isinstance(item, str):
            latex = _repair_latex_str(item)
            if latex:
                out.append({"label": "", "latex": latex, "note": ""})
        elif isinstance(item, dict):
            latex = _repair_latex_str(item.get("latex") or item.get("formula") or item.get("expr") or "")
            label = _clean_visual_text(item.get("label"), 120)
            note = _clean_visual_text(item.get("note"), 400)
            if latex:
                out.append({"label": label, "latex": latex, "note": note})
    return out


def _normalize_graph(raw_graph: Any) -> dict[str, Any] | None:
    if not isinstance(raw_graph, dict):
        return None

    title = _clean_visual_text(raw_graph.get("title"), 160, repair_latex=True)
    x_label = _clean_visual_text(raw_graph.get("x_label") or "Q", 80, repair_latex=True) or "Q"
    y_label = _clean_visual_text(raw_graph.get("y_label") or "P", 80, repair_latex=True) or "P"

    def _norm_range(rng: Any) -> list[float] | None:
        pair = _to_point_pair(rng)
        if pair is None or pair[1] <= pair[0]:
            return None
        return pair

    x_range = _norm_range(raw_graph.get("x_range"))
    y_range = _norm_range(raw_graph.get("y_range"))

    curves: list[dict[str, Any]] = []
    raw_curves = raw_graph.get("curves")
    if isinstance(raw_curves, list):
        for c in raw_curves[:24]:
            if not isinstance(c, dict):
                continue
            kind = str(c.get("kind") or c.get("type") or "").strip().lower()
            if kind not in _VALID_CURVE_KINDS:
                continue
            entry: dict[str, Any] = {
                "kind": kind,
                "label": _clean_visual_text(c.get("label"), 60, repair_latex=True),
                "dashed": bool(c.get("dashed", False)),
            }
            if c.get("color"):
                entry["color"] = str(c.get("color")).strip()[:32]
            if kind == "line":
                p1 = _to_point_pair(c.get("p1"))
                p2 = _to_point_pair(c.get("p2"))
                if (p1 is None or p2 is None) and isinstance(c.get("points"), list) and len(c["points"]) >= 2:
                    p1 = _to_point_pair(c["points"][0])
                    p2 = _to_point_pair(c["points"][-1])
                if p1 is None or p2 is None:
                    continue
                entry["p1"] = p1
                entry["p2"] = p2
            elif kind == "points":
                raw_pts = c.get("points")
                if not isinstance(raw_pts, list):
                    continue
                pts = [pt for pt in (_to_point_pair(p) for p in raw_pts[:300]) if pt is not None]
                if len(pts) < 2:
                    continue
                entry["points"] = pts
            elif kind == "hyperbola":
                coef = _to_finite_float(c.get("c"))
                if coef is None:
                    continue
                entry["c"] = coef
                entry["x0"] = _to_finite_float(c.get("x0")) or 0.0
                entry["y0"] = _to_finite_float(c.get("y0")) or 0.0
                xmin_c = _to_finite_float(c.get("x_min"))
                xmax_c = _to_finite_float(c.get("x_max"))
                if xmin_c is not None:
                    entry["x_min"] = xmin_c
                if xmax_c is not None:
                    entry["x_max"] = xmax_c
            elif kind == "quadratic":
                a_val = _to_finite_float(c.get("a"))
                if a_val is None:
                    continue
                entry["a"] = a_val
                if "h" in c or "k" in c or "b" not in c:
                    entry["h"] = _to_finite_float(c.get("h")) or 0.0
                    entry["k"] = _to_finite_float(c.get("k")) or 0.0
                else:
                    entry["b"] = _to_finite_float(c.get("b")) or 0.0
                    entry["c"] = _to_finite_float(c.get("c")) or 0.0
                xmin_c = _to_finite_float(c.get("x_min"))
                xmax_c = _to_finite_float(c.get("x_max"))
                if xmin_c is not None:
                    entry["x_min"] = xmin_c
                if xmax_c is not None:
                    entry["x_max"] = xmax_c
            elif kind == "power":
                a_val = _to_finite_float(c.get("a"))
                b_val = _to_finite_float(c.get("b"))
                if a_val is None or b_val is None:
                    continue
                entry["a"] = a_val
                entry["b"] = b_val
                entry["c"] = _to_finite_float(c.get("c")) or 0.0
                xmin_c = _to_finite_float(c.get("x_min"))
                xmax_c = _to_finite_float(c.get("x_max"))
                if xmin_c is not None:
                    entry["x_min"] = xmin_c
                if xmax_c is not None:
                    entry["x_max"] = xmax_c
            elif kind == "vertical":
                xv = _to_finite_float(c.get("x"))
                if xv is None:
                    continue
                entry["x"] = xv
                ymin_c = _to_finite_float(c.get("y_min"))
                ymax_c = _to_finite_float(c.get("y_max"))
                if ymin_c is not None:
                    entry["y_min"] = ymin_c
                if ymax_c is not None:
                    entry["y_max"] = ymax_c
            elif kind == "horizontal":
                yv = _to_finite_float(c.get("y"))
                if yv is None:
                    continue
                entry["y"] = yv
                xmin_c = _to_finite_float(c.get("x_min"))
                xmax_c = _to_finite_float(c.get("x_max"))
                if xmin_c is not None:
                    entry["x_min"] = xmin_c
                if xmax_c is not None:
                    entry["x_max"] = xmax_c
            curves.append(entry)

    points: list[dict[str, Any]] = []
    raw_points = raw_graph.get("points")
    if isinstance(raw_points, list):
        for p in raw_points[:32]:
            if not isinstance(p, dict):
                continue
            px = _to_finite_float(p.get("x"))
            py = _to_finite_float(p.get("y"))
            if px is None or py is None:
                continue
            pt_entry: dict[str, Any] = {
                "x": px,
                "y": py,
                "label": _clean_visual_text(p.get("label"), 48, repair_latex=True),
                "x_tick": _clean_visual_text(p.get("x_tick"), 32, repair_latex=True),
                "y_tick": _clean_visual_text(p.get("y_tick"), 32, repair_latex=True),
                "project": bool(p.get("project", True)),
            }
            if p.get("color"):
                pt_entry["color"] = str(p.get("color")).strip()[:32]
            points.append(pt_entry)

    areas: list[dict[str, Any]] = []
    raw_areas = raw_graph.get("areas")
    if isinstance(raw_areas, list):
        for a in raw_areas[:16]:
            if not isinstance(a, dict):
                continue
            raw_apts = a.get("points")
            if not isinstance(raw_apts, list):
                continue
            apts = [pt for pt in (_to_point_pair(p) for p in raw_apts[:100]) if pt is not None]
            if len(apts) < 3:
                continue
            op = _to_finite_float(a.get("opacity"))
            area_entry: dict[str, Any] = {
                "label": _clean_visual_text(a.get("label"), 48, repair_latex=True),
                "points": apts,
                "opacity": max(0.06, min(0.75, op if op is not None else 0.24)),
            }
            if a.get("color"):
                area_entry["color"] = str(a.get("color")).strip()[:32]
            areas.append(area_entry)

    shifts: list[dict[str, Any]] = []
    raw_shifts = raw_graph.get("shifts")
    if isinstance(raw_shifts, list):
        for sh in raw_shifts[:16]:
            if not isinstance(sh, dict):
                continue
            p_from = _to_point_pair(sh.get("from"))
            p_to = _to_point_pair(sh.get("to"))
            if p_from is None or p_to is None:
                continue
            sh_entry: dict[str, Any] = {
                "from": p_from,
                "to": p_to,
                "label": _clean_visual_text(sh.get("label"), 48, repair_latex=True),
            }
            if sh.get("color"):
                sh_entry["color"] = str(sh.get("color")).strip()[:32]
            shifts.append(sh_entry)

    if not (curves or points or areas or shifts):
        return None

    out: dict[str, Any] = {
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "curves": curves,
        "points": points,
        "areas": areas,
        "shifts": shifts,
    }
    if x_range is not None:
        out["x_range"] = x_range
    if y_range is not None:
        out["y_range"] = y_range
    return out


def _normalize_matrix(raw_matrix: Any) -> dict[str, Any] | None:
    if not isinstance(raw_matrix, dict):
        return None
    raw_rows = raw_matrix.get("rows")
    raw_cols = raw_matrix.get("cols")
    raw_cells = raw_matrix.get("cells")
    if not isinstance(raw_rows, list) or not isinstance(raw_cols, list) or not isinstance(raw_cells, list):
        return None
    rows = [cleaned for r in raw_rows[:12] if (cleaned := _clean_visual_text(r, 48))]
    cols = [cleaned for c in raw_cols[:12] if (cleaned := _clean_visual_text(c, 48))]
    if not rows or not cols:
        return None

    cells: list[list[list[Any]]] = []
    for ri in range(len(rows)):
        row_raw = raw_cells[ri] if ri < len(raw_cells) and isinstance(raw_cells[ri], list) else []
        norm_row: list[list[Any]] = []
        for ci in range(len(cols)):
            cell_val = row_raw[ci] if ci < len(row_raw) else ["-", "-"]
            if isinstance(cell_val, (list, tuple)) and len(cell_val) >= 2:
                norm_row.append([cell_val[0], cell_val[1]])
            elif isinstance(cell_val, (list, tuple)) and len(cell_val) == 1:
                norm_row.append([cell_val[0], "-"])
            else:
                norm_row.append([str(cell_val), "-"])
        cells.append(norm_row)

    nash_cells: list[list[int]] = []
    raw_nash = raw_matrix.get("nash_cells")
    if isinstance(raw_nash, list):
        seen_nash: set[tuple[int, int]] = set()
        for pair in raw_nash[:64]:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                try:
                    ri_i = int(pair[0])
                    ci_i = int(pair[1])
                except (TypeError, ValueError):
                    continue
                if 0 <= ri_i < len(rows) and 0 <= ci_i < len(cols) and (ri_i, ci_i) not in seen_nash:
                    seen_nash.add((ri_i, ci_i))
                    nash_cells.append([ri_i, ci_i])

    return {
        "title": _clean_visual_text(raw_matrix.get("title"), 160),
        "row_player": _clean_visual_text(raw_matrix.get("row_player"), 60) or "행 플레이어",
        "col_player": _clean_visual_text(raw_matrix.get("col_player"), 60) or "열 플레이어",
        "rows": rows,
        "cols": cols,
        "cells": cells,
        "nash_cells": nash_cells,
    }


def _clamp_pct(val: float) -> float:
    return round(max(0.0, min(100.0, float(val))), 2)


def _normalize_annotation_hex_color(raw: Any, fallback: str) -> str:
    s = str(raw or "").strip()
    if not _ANNOTATION_HEX_COLOR_RE.fullmatch(s):
        return fallback
    if len(s) == 4:
        return "#" + "".join(ch * 2 for ch in s[1:]).upper()
    return s.upper()


def _parse_region_hint(raw_region: Any) -> tuple[str, float | None, float | None]:
    """Return `(normalized_region, fallback_x_pct, fallback_y_pct)` from a region string."""
    s = _clean_visual_text(raw_region, 32).lower().replace("_", "-").replace(" ", "-")
    if not s:
        return "", None, None
    y_val: float | None = None
    for key, y_pct in _ANNOTATION_REGION_Y.items():
        if key in s:
            y_val = y_pct
            break
    x_val: float | None = None
    if "left" in s:
        x_val = 14.0
    elif "right" in s:
        x_val = 88.0
    elif "center" in s:
        x_val = 50.0
    return s, x_val, y_val


def _normalize_annotations(raw_annotations: Any) -> list[dict[str, Any]]:
    """Strictly validate, clamp, and normalize optional page-anchored annotations (max 8)."""
    if not isinstance(raw_annotations, list):
        return []

    staged: list[dict[str, Any]] = []
    for raw in raw_annotations:
        if len(staged) >= MAX_STUDY_ANNOTATIONS:
            break
        if isinstance(raw, str):
            txt = _clean_visual_text(raw, 500, keep_newlines=True)
            if not txt:
                continue
            item: dict[str, Any] = {"label": "", "note": txt}
        elif isinstance(raw, dict):
            item = raw
        else:
            continue

        label = _clean_visual_text(
            item.get("label") or item.get("title") or item.get("target"),
            120,
        )
        note = _clean_visual_text(
            item.get("note") or item.get("text") or item.get("explanation"),
            500,
            keep_newlines=True,
        )
        if not (label or note):
            continue

        idx = len(staged)
        default_color = _ANNOTATION_DEFAULT_COLORS[idx % len(_ANNOTATION_DEFAULT_COLORS)]
        color = _normalize_annotation_hex_color(item.get("color"), default_color)
        region_norm, reg_x, reg_y = _parse_region_hint(item.get("region"))

        # Optional [x1, y1, x2, y2] highlight box in 0..100%
        box_norm: list[float] | None = None
        raw_box = item.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
            vals = [_to_finite_float(raw_box[i]) for i in range(4)]
            if all(v is not None for v in vals):
                bx1, by1, bx2, by2 = (_clamp_pct(v) for v in vals)  # type: ignore[arg-type]
                if bx2 < bx1:
                    bx1, bx2 = bx2, bx1
                if by2 < by1:
                    by1, by2 = by2, by1
                if (bx2 - bx1) >= 2.0 and (by2 - by1) >= 1.5:
                    box_norm = [bx1, by1, bx2, by2]

        x_raw = _to_finite_float(item.get("x_pct"))
        y_raw = _to_finite_float(item.get("y_pct"))
        x_pct = _clamp_pct(x_raw) if x_raw is not None else None
        y_pct = _clamp_pct(y_raw) if y_raw is not None else None

        staged.append(
            {
                "label": label,
                "note": note,
                "region": region_norm,
                "x_pct": x_pct,
                "y_pct": y_pct,
                "box": box_norm,
                "color": color,
                "_reg_x": reg_x,
                "_reg_y": reg_y,
            }
        )

    total = len(staged)
    out: list[dict[str, Any]] = []
    placed: list[tuple[float, float]] = []
    for idx, entry in enumerate(staged):
        x_pct = entry["x_pct"]
        y_pct = entry["y_pct"]
        box = entry["box"]
        reg_x = entry["_reg_x"]
        reg_y = entry["_reg_y"]

        explicit_coords = (x_pct is not None) and (y_pct is not None)
        if x_pct is None:
            if box is not None:
                x_pct = _clamp_pct(box[0])
            elif reg_x is not None:
                x_pct = _clamp_pct(reg_x)
            else:
                x_pct = 90.0
        if y_pct is None:
            if box is not None:
                y_pct = _clamp_pct((box[1] + box[3]) / 2.0)
            elif reg_y is not None:
                y_pct = _clamp_pct(reg_y)
            else:
                if total == 1:
                    y_pct = 26.0
                else:
                    y_pct = _clamp_pct(18.0 + (66.0 * idx / max(1, total - 1)))

        # Gently separate overlapping auto-placed pins so numbers never stack invisibly
        if not explicit_coords:
            for _ in range(6):
                if any(abs(x_pct - px) < 4.5 and abs(y_pct - py) < 5.0 for px, py in placed):
                    y_pct = _clamp_pct(y_pct + 7.5 if y_pct <= 86.0 else y_pct - 7.5)
                else:
                    break
        placed.append((x_pct, y_pct))

        clean_entry: dict[str, Any] = {
            "label": entry["label"],
            "note": entry["note"],
            "x_pct": x_pct,
            "y_pct": y_pct,
            "color": entry["color"],
        }
        if entry["region"]:
            clean_entry["region"] = entry["region"]
        if box is not None:
            clean_entry["box"] = box
        out.append(clean_entry)
    return out


def parse_study_visual_json(raw_json: str) -> dict[str, Any] | None:
    """
    Parse and normalize a `[STUDY_VISUAL]` JSON payload cleanly without ever raising.
    Tolerates markdown code fences, surrounding prose, single trailing commas, and
    unescaped LaTeX backslashes inside JSON strings.
    """
    if not isinstance(raw_json, str):
        return None
    candidate = raw_json.strip()
    if not candidate:
        return None

    m_fence = _RE_CODE_FENCE.match(candidate)
    if m_fence:
        candidate = m_fence.group(1).strip()

    extracted = _extract_balanced_json_object(candidate)
    if not extracted:
        return None

    parsed: Any = None
    attempts = [
        (extracted, True),
        (_strip_trailing_commas(extracted), True),
        (_strip_trailing_commas(_escape_invalid_json_backslashes(extracted)), False),
    ]
    for attempt, is_strict in attempts:
        try:
            obj = json.loads(attempt, strict=is_strict)
            if isinstance(obj, dict):
                parsed = obj
                break
        except Exception:
            continue

    if not isinstance(parsed, dict):
        return None

    title = _clean_visual_text(parsed.get("title"), 200)
    summary = _clean_visual_text(parsed.get("summary"), 1200, keep_newlines=True)
    annotations = _normalize_annotations(parsed.get("annotations"))
    equations = _normalize_equations(parsed.get("equations"))
    graph = _normalize_graph(parsed.get("graph"))
    matrix = _normalize_matrix(parsed.get("matrix"))

    if not (title or summary or annotations or equations or graph or matrix):
        return None

    result: dict[str, Any] = {
        "title": title or "학습 핵심 정리",
        "summary": summary,
        "equations": equations,
    }
    if annotations:
        result["annotations"] = annotations
    if graph is not None:
        result["graph"] = graph
    if matrix is not None:
        result["matrix"] = matrix
    return result


def strip_study_visual_blocks(text: str) -> tuple[str, list[dict[str, Any]]]:
    """
    Strip all `[STUDY_VISUAL]...[/STUDY_VISUAL]` blocks (plus any unclosed trailing
    `[STUDY_VISUAL]...` to EOF) from `text`.
    Returns `(clean_spoken_text, parsed_visual_dicts)`.
    """
    if not isinstance(text, str) or not text:
        return "", []

    visuals: list[dict[str, Any]] = []

    def _collect(match: re.Match[str]) -> str:
        vis = parse_study_visual_json(match.group(1))
        if vis is not None:
            visuals.append(vis)
        return ""

    cleaned = _RE_VISUAL_BLOCK.sub(_collect, text)
    # Also trim an incomplete truncated start tag at EOF if any
    cleaned = _RE_TRAILING_TAG_FRAGMENT.sub("", cleaned)
    cleaned = _RE_EXCESS_BLANK_LINES.sub("\n\n", cleaned).strip()
    return cleaned, visuals


def _longest_start_tag_suffix(text: str) -> int:
    """
    Return the length (0 .. _START_TAG_LEN - 1) of the longest suffix of `text`
    that is a case-insensitive prefix of `[STUDY_VISUAL]`.
    """
    if not text:
        return 0
    upper = text.upper()
    max_k = min(len(upper), _START_TAG_LEN - 1)
    for k in range(max_k, 0, -1):
        if _START_TAG_UPPER.startswith(upper[-k:]):
            return k
    return 0


class StudyVisualStreamFilter:
    """
    Zero-leak stream filter preventing `[STUDY_VISUAL]...[/STUDY_VISUAL]` blocks
    (or partial prefixes of `[STUDY_VISUAL]`) from ever reaching TTS or subtitles.

    Supports both:
    - Incremental SSE delta mode: `feed_delta(delta)` -> safe delta chunk, then `finalize()`
    - Cumulative DOM full-text mode: `feed_full(full_text)` -> safe cumulative spoken prefix, then `finalize()`
    """

    def __init__(self) -> None:
        self._in_block: bool = False
        self._pending: str = ""
        self._block_buf: str = ""
        self._visuals: list[dict[str, Any]] = []
        self._mode: str = ""  # "" | "delta" | "full"
        self._last_full_text: str = ""
        self._full_held_tail: str = ""
        self._finalized: bool = False

    def reset(self) -> None:
        """Reset all streaming state (safe to reuse across retry attempts)."""
        self._in_block = False
        self._pending = ""
        self._block_buf = ""
        self._visuals.clear()
        self._mode = ""
        self._last_full_text = ""
        self._full_held_tail = ""
        self._finalized = False

    def feed_delta(self, delta: str) -> str:
        """
        Process an incremental SSE text chunk.
        Buffers any trailing partial prefix of `[STUDY_VISUAL]` until disambiguated,
        and swallows all bytes from `[STUDY_VISUAL]` through `[/STUDY_VISUAL]`.
        """
        if not isinstance(delta, str) or not delta:
            return ""
        self._mode = "delta"
        self._finalized = False

        safe_parts: list[str] = []
        buf = delta

        while buf:
            if self._in_block:
                self._block_buf += buf
                buf = ""
                end_idx = self._block_buf.upper().find(_END_TAG_UPPER)
                if end_idx >= 0:
                    raw_block = self._block_buf[:end_idx]
                    vis = parse_study_visual_json(raw_block)
                    if vis is not None:
                        self._visuals.append(vis)
                    rest = self._block_buf[end_idx + _END_TAG_LEN :]
                    self._block_buf = ""
                    self._in_block = False
                    buf = rest
                continue

            combined = self._pending + buf
            self._pending = ""
            buf = ""

            start_idx = combined.upper().find(_START_TAG_UPPER)
            if start_idx >= 0:
                if start_idx > 0:
                    safe_parts.append(combined[:start_idx])
                self._in_block = True
                self._block_buf = ""
                buf = combined[start_idx + _START_TAG_LEN :]
                continue

            hold_len = _longest_start_tag_suffix(combined)
            if hold_len > 0:
                emit_part = combined[:-hold_len]
                if emit_part:
                    safe_parts.append(emit_part)
                self._pending = combined[-hold_len:]
            else:
                safe_parts.append(combined)

        return "".join(safe_parts)

    def feed_full(self, full_text: str) -> str:
        """
        Process cumulative full DOM text (Gemini Web MutationObserver mode).
        Returns the monotonic safe visible spoken prefix with all `[STUDY_VISUAL]`
        blocks and any trailing partial `[STUDY_VISUAL]` prefix removed.
        """
        if not isinstance(full_text, str) or not full_text:
            return ""
        self._mode = "full"
        self._finalized = False
        self._last_full_text = full_text
        self._full_held_tail = ""

        safe_parts: list[str] = []
        parsed_here: list[dict[str, Any]] = []
        upper = full_text.upper()
        pos = 0
        n = len(full_text)

        while pos < n:
            start_idx = upper.find(_START_TAG_UPPER, pos)
            if start_idx < 0:
                tail = full_text[pos:]
                hold_len = _longest_start_tag_suffix(tail)
                if hold_len > 0:
                    safe_parts.append(tail[:-hold_len])
                    self._full_held_tail = tail[-hold_len:]
                else:
                    safe_parts.append(tail)
                break

            if start_idx > pos:
                safe_parts.append(full_text[pos:start_idx])

            block_start = start_idx + _START_TAG_LEN
            end_idx = upper.find(_END_TAG_UPPER, block_start)
            if end_idx < 0:
                # Currently inside an open [STUDY_VISUAL] block — stop emitting spoken text
                break

            vis = parse_study_visual_json(full_text[block_start:end_idx])
            if vis is not None:
                parsed_here.append(vis)
            pos = end_idx + _END_TAG_LEN

        self._visuals = parsed_here
        return "".join(safe_parts)

    def finalize(self) -> tuple[str, list[dict[str, Any]]]:
        """
        Flush any safe remaining spoken tail and return `(tail_safe, parsed_visual_dicts)`.
        Idempotent if called more than once without new input.
        """
        if self._finalized:
            return "", list(self._visuals)
        self._finalized = True

        if self._mode == "full":
            _, parsed_all = strip_study_visual_blocks(self._last_full_text)
            self._visuals = parsed_all
            held = self._full_held_tail
            self._full_held_tail = ""
            # Release tiny benign trailing bracket suffix (`[`, `[S`) outside an open block (parity with delta mode)
            tail_safe = held if len(held) <= 2 else ""
            return tail_safe, list(self._visuals)

        tail_safe = ""
        if self._in_block:
            if self._block_buf.strip():
                vis = parse_study_visual_json(self._block_buf)
                if vis is not None:
                    self._visuals.append(vis)
            self._block_buf = ""
            self._in_block = False
            self._pending = ""
        elif self._pending:
            # Release tiny benign brackets (`[`, `[S`) at EOF, drop unmistakable truncated tags (`[ST...`)
            if len(self._pending) <= 2:
                tail_safe = self._pending
            self._pending = ""

        return tail_safe, list(self._visuals)
