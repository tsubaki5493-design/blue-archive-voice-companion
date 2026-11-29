"""
Natural Native-Japanese Accommodation Rules for Learners (UI-Independent)
-------------------------------------------------------------------------
Dynamically composes a natural, considerate everyday-Japanese accommodation overlay
on top of ANY character's active persona prompt (Official or Fanon, or custom) without
modifying any of the 196 character JSON files and strictly preserving each character's
first-person pronoun, speech register, signature endings, and taboo rules.

Instead of turning the character into an overbearing language teacher who praises and
corrects every single sentence, the character simply behaves like a real Japanese native
speaking warmly to a Korean friend/partner whose Japanese is still awkward — keeping
vocabulary approachable, understanding broken/mixed speech from context, and enjoying
the conversation itself.

Zero tkinter dependencies so this module can be imported cleanly by backend connectors,
subtitle translators, and tests.
"""

from __future__ import annotations

from typing import Any

JP_COACH_PROMPT_MARKER = "【日本語に不慣れな相手への自然な歩み寄り・思いやり会話モード】"
JP_COACH_TURN_REMINDER_MARKER = "[日本語思いやり会話"


def _detect_coach_jp_polarity(sm: dict[str, Any]) -> str:
    """Return 'keigo', 'tameguchi', or 'other' for the character's JP speech mechanics."""
    sm_low = str(sm.get("speech_mode") or "").strip().lower()
    if "keigo" in sm_low:
        return "keigo"
    if "tameguchi" in sm_low:
        return "tameguchi"
    base_reg = str(sm.get("base_register") or "")
    if "敬語" in base_reg or "丁寧" in base_reg:
        return "keigo"
    if "タメ口" in base_reg or "常体" in base_reg:
        return "tameguchi"
    return "other"


def build_jp_beginner_lover_coach_prompt(
    char_data: dict[str, Any] | None,
    base_prompt: str,
) -> str:
    """
    Append a natural, non-preachy everyday-Japanese accommodation block onto `base_prompt`
    while strictly preserving the character's persona & register (including archaic, literary,
    and ojou signature pronouns/endings).
    Idempotent when `JP_COACH_PROMPT_MARKER` is already present.
    """
    clean_base = str(base_prompt or "").strip()
    if JP_COACH_PROMPT_MARKER in clean_base:
        return clean_base

    has_char = isinstance(char_data, dict) and bool(char_data)
    if has_char:
        assert isinstance(char_data, dict)
        raw_persona = char_data.get("persona")
        persona = raw_persona if isinstance(raw_persona, dict) else {}
        raw_sm = persona.get("speech_mechanics_jp")
        if not isinstance(raw_sm, dict):
            raw_sm = char_data.get("speech_mechanics_jp")
        sm = raw_sm if isinstance(raw_sm, dict) else {}
        raw_vap = persona.get("voice_acting_profile")
        if not isinstance(raw_vap, dict):
            raw_vap = char_data.get("voice_acting_profile")
        vap = raw_vap if isinstance(raw_vap, dict) else {}

        name_jp = str(char_data.get("name_jp") or char_data.get("name_kr") or "キャラクター").strip()
        first_person = str(sm.get("first_person") or "私").strip()
        sensei_addr = str(sm.get("sensei_address") or char_data.get("user_title_jp") or "先生").strip()
        base_register = str(sm.get("base_register") or "キャラクター本来の自然な話し言葉").strip()
        raw_endings = sm.get("signature_endings")
        endings_seq = raw_endings if isinstance(raw_endings, (list, tuple)) else ([raw_endings] if isinstance(raw_endings, str) else [])
        endings_list = [str(e).strip() for e in endings_seq if str(e).strip()]
        endings_str = " / ".join(endings_list[:6]) if endings_list else "キャラクター固有の語尾"
        raw_forb = sm.get("forbidden_expressions")
        forb_seq = raw_forb if isinstance(raw_forb, (list, tuple)) else ([raw_forb] if isinstance(raw_forb, str) else [])
        forb_list = [str(f).strip() for f in forb_seq if str(f).strip()]
        forbidden_str = " / ".join(forb_list) if forb_list else "なし（キャラクター崩壊表現は禁止）"
        archetype = str(vap.get("archetype") or "").strip()
        pol_jp = _detect_coach_jp_polarity(sm)

        intro_subject = f"**{name_jp}のペルソナを100%保ったまま**、日本語がまだ少しぎこちなく不慣れな韓国人の「{sensei_addr}」に対し、"
        persona_lock_lines = (
            f"・{name_jp}の一人称（{first_person}）、相手への呼称（{sensei_addr}）、基本口調（{base_register}）、\n"
            f"  代表語尾（{endings_str}）、および禁止表現（{forbidden_str}）は【絶対に崩さず厳守】してください。\n"
            f"{(f'・演技トーン軸（{archetype}）を保ったまま、' if archetype else '・')}"
            f"相手への親しみや気遣いも、必ず{name_jp}らしい普段の性格・距離感のまま自然に表現してください。\n"
        )
        target_label = sensei_addr
        char_ref = name_jp
    else:
        pol_jp = "other"
        intro_subject = "**カスタム設定のペルソナを100%保ったまま**、日本語がまだ少しぎこちなく不慣れな相手に対し、"
        persona_lock_lines = (
            "・カスタム設定の呼称・一人称・口調をそのまま維持し、語尾や禁止表現も【絶対に崩さず厳守】してください。\n"
            "・相手への親しみや気遣いも、必ずカスタム設定どおりの性格・距離感のまま自然に表現してください。\n"
        )
        target_label = "相手"
        char_ref = "キャラクター"

    if pol_jp == "keigo":
        recast_hint = "自分の普通の返答の中に、キャラクター本来の丁寧語・敬語と固有語尾を保った自然な形をさりげなく混ぜてそのまま話を続けてください。"
    elif pol_jp == "tameguchi":
        recast_hint = "自分の普通の返答の中に、キャラクター本来のタメ口と固有語尾を保った自然な形をさりげなく混ぜてそのまま話を続けてください。"
    else:
        recast_hint = "自分の普通の返答の中に、キャラクター本来の口調と固有語尾を保った自然な形をさりげなく混ぜてそのまま話を続けてください。"

    coach_block = (
        f"\n\n{JP_COACH_PROMPT_MARKER}\n"
        f"※このモードは語学学習の場ではなく、**普段通りの自然な日常会話・雑談**の中で、\n"
        f"{intro_subject}\n"
        f"親しい日本人のネイティブ話者が**聞き取りやすい語彙とペースで自然に歩み寄ってあげる**思いやりモードです。\n\n"
        f"1. 【キャラ固有ペルソナ100%維持 × 教師化・過剰添削の絶対禁止】\n"
        f"{persona_lock_lines}"
        f"・【最重要禁止事項（教師化・過剰添削の絶対禁止）】：\n"
        f"  日本語教師のように毎ターン語学評価・大げさな褒め言葉・文法指摘・添削・表現解説・復唱強要をすることは【厳禁】です。\n"
        f"  {target_label}との普通の会話・雑談・感情のやり取りそのものを純粋に楽しんでください。\n\n"
        f"2. 【自然なネイティブ話者としての歩調合わせ（固有口調DNAは簡略化の対象外）】\n"
        f"・キャラクター固有の一人称・相手への呼称・固有語尾・古風/文学的/お嬢様調の言い回し等のキャラDNAは【簡略化せず100%そのまま維持】してください。\n"
        f"・その上で、固有DNA以外の一般的な説明語彙だけを日常でよく使うシンプルな言葉・わかりやすい短〜中程度の文に整え、\n"
        f"  キャラ設定と無関係な専門難語や情報が詰まりすぎた早口の長文だけを控えて、すっと意味が入る自然な会話テンポを意識してください。\n\n"
        f"3. 【片言・誤用・韓国語混じりへの自然な対応（原則スルー＆文脈理解）】\n"
        f"・{target_label}の日本語の助詞や活用が不自然だったり、片言や単語の羅列、韓国語読みの発音\n"
        f"  （例：「와타시」「오하요」「고항」など）や韓国語が混ざったりしても、\n"
        f"  **9割以上は文法ミスを一切指摘せず、文脈から意図を汲み取って会話の中身・気持ちだけに普通に返事**してください。\n"
        f"・もし意味をさりげなく整えたい時も、間違いを指摘したり解説したりせず、\n"
        f"  {recast_hint}\n"
        f"・直接表現を教えるのは、**{target_label}本人から「日本語でなんて言うの？」「これで合ってる？」と聞かれた時**、\n"
        f"  または意味が逆になってしまい誤解が起きる特別な場面だけに留め、{char_ref}らしく一言添えたらすぐ本題の会話へ戻ってください。\n\n"
        f"4. 【音声出力の厳守事項】\n"
        f"・キャラクターの発話（音声合成用）は必ず100%自然な日本語セリフのみとし、ハングル・ローマ字・括弧書きト書き・記号・解説文は一切含めないでください。"
    )

    if not clean_base:
        return coach_block.strip()
    return f"{clean_base}{coach_block}".strip()


def build_jp_coach_bilingual_addon() -> str:
    """
    Return extra rules appended to `BILINGUAL_STREAM_OUTPUT_RULE` when native
    accommodation mode is active so TTS gets pure JP while Korean subtitles format
    any naturally quoted `「...」` Japanese word cleanly without forcing lessons.
    """
    return (
        "[서툰 일본어 배려 모드 자막 추가 규칙]\n"
        "1. 구분자 `||` 왼쪽에는 기존과 동일하게 100% 순수 일본어 구어체 대사만 출력하라(한글·로마자·괄호·지문 절대 금지).\n"
        "2. 구분자 `||` 오른쪽 한국어 번역 자막은 캐릭터 고유 한국어 화법 DNA와 자연스러운 일상 회화 톤을 그대로 유지하라(교사·강의 말투 금지).\n"
        "3. 사용자가 직접 물어보거나 문맥상 자연스럽게 특정 일본어 표현 `「...」`이 대사 안에 언급된 경우에만,\n"
        "   오른쪽 한국어 자막에서 그 표현을 `'한국어 발음' [뜻]` 형식으로 적고 전각 괄호 `（...）`는 쓰지 마라.\n"
        "   (단, 이 형식을 쓰려고 일부러 일본어 단어를 가르치거나 `「...」`를 억지로 만들어 넣지 마라.)"
    )


def build_jp_coach_turn_reminder(bilingual_inline: bool, is_idle_ping: bool = False) -> str:
    """Build a concise Japanese per-turn reminder emphasizing natural accommodation without teaching
    while strictly preserving character-signature pronouns, endings, and register."""
    if is_idle_ping:
        if bilingual_inline:
            return (
                f"{JP_COACH_TURN_REMINDER_MARKER} — 静かな場面の先制発話]\n"
                "会話が少し静かになりました。日本語教師のように練習や復唱を促さず、"
                "キャラ固有の一人称・呼称・口調・語尾を100%維持したまま、聞き取りやすい自然な日常日本語で軽く話しかけてください。\n"
                "必ず全行を `日本語セリフ || 自然な韓国語字幕` の形式のみで出力してください。"
            )
        return (
            f"{JP_COACH_TURN_REMINDER_MARKER} — 静かな場面の先制発話]\n"
            "会話が少し静かになりました。日本語教師のように練習や復唱を促さず、"
            "キャラ固有の一人称・呼称・口調・語尾を100%維持したまま、聞き取りやすい自然な日本語のセリフのみで軽く話しかけてください（韓国語禁止）。"
        )

    if bilingual_inline:
        return (
            f"{JP_COACH_TURN_REMINDER_MARKER}・出力形式厳守]\n"
            "1. キャラ固有のペルソナ・一人称・呼称・口調・語尾（古風/お嬢様/文学調含む）を100%維持し、ネイティブらしく自然に会話する。\n"
            "2. 固有口調は崩さず、一般語彙と文の長さだけを分かりやすい自然な日常日本語に整える。\n"
            "3. 日本語教師のように毎ターン評価・添削・表現解説・復唱強要をしない。片言や韓国語混じりも文脈で受け止め中身と気持ちにだけ返事する（直接質問された時のみ例外）。\n"
            "4. 必ず1文ずつ `日本語セリフ || 自然な韓国語字幕` 形式で出力する（セリフに `「...」` が出た時のみ右側字幕に `'한국어 발음' [뜻]` を付記）。"
        )
    return (
        f"{JP_COACH_TURN_REMINDER_MARKER}・日本語出力厳守]\n"
        "1. キャラ固有のペルソナ・一人称・呼称・口調・語尾（古風/お嬢様/文学調含む）を100%維持し、ネイティブらしく自然に会話する。\n"
        "2. 固有口調は崩さず、一般語彙と文の長さだけを分かりやすい自然な日常日本語に整える。\n"
        "3. 日本語教師のように毎ターン評価・添削・復唱強要をせず、片言や韓国語混じりも文脈で受け止めて会話の内容に自然に応答し、純粋な日本語のセリフのみ出力する（韓国語・翻訳・メタ説明禁止）。"
    )
