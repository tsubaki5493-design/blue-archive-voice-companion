"""
Canonical Inline Acting-Tag & Drama 3 Word-Tag Definitions
----------------------------------------------------------
Single source of truth for bracket acting-tag and Drama 3 XML-like word-tag
patterns shared by `script_persona_adapter.py`, `voice_reader_studio.py`, and
real-time voice directing helpers.
"""

from __future__ import annotations

import re

# Fish Audio Drama 3 rich paired word-level & non-verbal tags
DRAMA3_WORD_TAGS: tuple[str, ...] = (
    "whisper",
    "emphasis",
    "soft",
    "fast",
    "slow",
    "stress",
    "forceful",
)
DRAMA3_WORD_TAG_SET: frozenset[str] = frozenset(DRAMA3_WORD_TAGS)
DRAMA3_NONVERBAL_TAGS: tuple[str, ...] = ("[laughs]", "[sighs]", "[breath]", "[pause]")
DRAMA3_NONVERBAL_TAG_SET: frozenset[str] = frozenset(DRAMA3_NONVERBAL_TAGS)
DRAMA3_INLINE_CUE_TAGS: tuple[str, ...] = (
    "laugh",
    "laughs",
    "laughing",
    "sigh",
    "sighs",
    "giggle",
    "chuckle",
    "breath",
    "pause",
    "gasp",
)
AUTO_SAFE_ANGLE_CUES: frozenset[str] = frozenset(DRAMA3_INLINE_CUE_TAGS)
KNOWN_HTML_TAG_SET: frozenset[str] = frozenset({
    "b", "i", "em", "strong", "br", "div", "span", "p",
    "script", "style", "a", "u", "s",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "li", "pre", "code", "font", "img", "hr",
})
MATH_CONNECTOR_TOKENS: frozenset[str] = frozenset({
    "and", "or", "if", "then", "when", "where", "while", "not", "in", "is",
})

INLINE_ACTING_TAG_RE = re.compile(r"\[[^\[\]\r\n]{1,160}\]")
CITATION_LIKE_BRACKET_RE = re.compile(r"^(?:\d+[a-zA-Z]?|\d{4}년?|\d+쪽|\d+페이지)$")

DRAMA3_SPEAKER_MARKER_RE = re.compile(r"<\|speaker:(\d{1,2})\|>")
DRAMA3_WORD_TAG_RE = re.compile(
    r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>",
    re.IGNORECASE,
)
DRAMA3_WORD_TAG_TOKEN_RE = re.compile(
    r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)\b[^<>\r\n]*>",
    re.IGNORECASE,
)
DRAMA3_UNCLOSED_WORD_TAG_RE = re.compile(
    r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)(?=\s|$)(?!\b[^<>\r\n]*>)",
    re.IGNORECASE,
)
DRAMA3_PAIRED_WORD_TAG_RE = re.compile(
    r"<(whisper|emphasis|soft|fast|slow|stress|forceful)>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_KNOWN_DRAMA3_OR_HTML_ALT = (
    r"whisper|emphasis|soft|fast|slow|stress|forceful|"
    r"laugh|laughs|laughing|sigh|sighs|giggle|chuckle|breath|pause|gasp|"
    r"b|i|em|strong|br|div|span|p|script|style|a|u|s|h[1-6]|ul|ol|li|pre|code|font|img|hr"
)
_ANGLE_KV_ATTR = (
    r"\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*\s*=\s*(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s\"'<>=\r\n]+)"
)
_ANGLE_BOOL_ATTR = (
    r"\s+(?!(?:and|or|if|then|when|where|while|not|in|is)\b)[a-zA-Z_:][a-zA-Z0-9_.:-]*(?!\s*=)"
)
_ANGLE_ATTRS_PATTERN = rf"(?:(?:{_ANGLE_KV_ATTR}|{_ANGLE_BOOL_ATTR})*\s*/?)"

DRAMA3_ANGLE_TOKEN_RE = re.compile(
    r"(<\|speaker:(\d+)\|>)|"
    r"(?:"
    r"(?=</)"
    rf"|(?=(?i:<(?:{_KNOWN_DRAMA3_OR_HTML_ALT})(?=[\s/>])))"
    rf"|(?=<[a-zA-Z][a-zA-Z0-9_-]*(?:{_ANGLE_BOOL_ATTR})*{_ANGLE_KV_ATTR})"
    r"|(?=<[a-zA-Z][a-zA-Z0-9_-]*[^<>\r\n]*/>)"
    r"|(?<![A-Za-z0-9)\]}])"
    r")"
    rf"<(/?)([a-zA-Z][a-zA-Z0-9_-]*)({_ANGLE_ATTRS_PATTERN})>"
)


def is_likely_math_angle_match(line: str, match: re.Match[str], tag_name: str = "", attrs: str = "") -> bool:
    """Return True when a non-Drama-3 angle match looks like a math inequality (`MC<MR and P>AC`, `f(x)<g>0`, `a<b>c`)."""
    tname = (tag_name or (match.group(4) if match.lastindex and match.lastindex >= 4 else "") or "").lower()
    if tname in DRAMA3_WORD_TAG_SET or tname in AUTO_SAFE_ANGLE_CUES:
        return False
    is_close = bool(match.group(3)) if (match.lastindex and match.lastindex >= 3) else False
    if is_close:
        return False
    raw_attrs = str(attrs if attrs else (match.group(5) if match.lastindex and match.lastindex >= 5 else "") or "")
    attrs_s = raw_attrs.strip()
    if "=" in attrs_s or attrs_s.endswith("/"):
        return False
    attr_tokens = [tok.lower() for tok in attrs_s.split() if tok != "/"]
    if any(tok in MATH_CONNECTOR_TOKENS for tok in attr_tokens):
        return True
    start = match.start()
    end = match.end()
    prev_ch = line[start - 1] if start > 0 else ""
    next_ch = line[end] if end < len(line) else ""
    if tname in KNOWN_HTML_TAG_SET:
        if len(tname) >= 2:
            return False
        if f"</{tname}>" in line[end:].lower():
            return False
        prev_is_op = bool(prev_ch) and ((prev_ch.isascii() and prev_ch.isalnum()) or prev_ch in ")]}")
        next_is_op = bool(next_ch) and ((next_ch.isascii() and next_ch.isalnum()) or next_ch in "([{")
        if prev_is_op and (next_is_op or bool(attr_tokens)):
            return True
        return False
    if prev_ch and ((prev_ch.isascii() and prev_ch.isalnum()) or prev_ch in ")]}"):
        return True
    if attr_tokens and next_ch:
        if next_ch in "([{" or next_ch.isdigit() or (len(attr_tokens) >= 2 and next_ch.isascii() and next_ch.isalnum()):
            return True
    return False


def is_non_citation_bracket_tag(raw_bracket: str) -> bool:
    """Return True for valid `[...]` acting/stage directions, excluding numeric citations like `[1]`."""
    s = str(raw_bracket or "")
    if not (s.startswith("[") and s.endswith("]")):
        return False
    inner = s[1:-1].strip()
    if not inner:
        return False
    if CITATION_LIKE_BRACKET_RE.match(inner):
        return False
    return True


def strip_drama3_word_tag_wrappers(text: str) -> str:
    """
    Strip Drama 3 word-level tag wrappers (`<whisper>`, `</whisper>`, `<emphasis>`,
    `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`) and `<|speaker:N|>` markers
    while keeping ALL spoken words inside the tags intact.
    """
    raw = str(text or "")
    if not raw or "<" not in raw:
        return raw
    cleaned = DRAMA3_SPEAKER_MARKER_RE.sub("", raw)
    cleaned = DRAMA3_WORD_TAG_TOKEN_RE.sub("", cleaned)
    cleaned = DRAMA3_UNCLOSED_WORD_TAG_RE.sub("", cleaned)
    return cleaned


def find_drama3_word_tag_spans(text: str) -> list[tuple[int, int, str]]:
    """Return `[(start, end, full_match), ...]` spans for paired Drama 3 word tags (`<whisper>...</whisper>`)."""
    raw = str(text or "")
    if "<" not in raw:
        return []
    return [(m.start(), m.end(), m.group(0)) for m in DRAMA3_PAIRED_WORD_TAG_RE.finditer(raw)]


def find_drama3_word_tag_wrapper_spans(text: str) -> list[tuple[int, int, str]]:
    """Return `[(start, end, tag_text), ...]` spans for `<whisper>` / `</whisper>` wrapper tokens."""
    raw = str(text or "")
    if "<" not in raw:
        return []
    return [(m.start(), m.end(), m.group(0)) for m in DRAMA3_WORD_TAG_RE.finditer(raw)]


_DRAMA3_BROWSER_SAFE_BRACKET_RE = re.compile(
    r"(\[\[)\s*(/?)\s*(whisper|emphasis|soft|fast|slow|stress|forceful)\s*\]\]"
    r"|(?<!\[)(\[)\s*(/?)\s*(whisper|emphasis|soft|fast|slow|stress|forceful)\s*\](?!\])",
    re.IGNORECASE,
)
_DRAMA3_ANGLE_TO_BROWSER_RE = re.compile(
    r"<\s*(/?)\s*(whisper|emphasis|soft|fast|slow|stress|forceful)\s*>",
    re.IGNORECASE,
)


def encode_drama3_word_tags_for_browser(text: str) -> str:
    """
    Encode paired Drama 3 word-level tags (`<forceful>...</forceful>`, `<emphasis>...</emphasis>`,
    etc.) into HTML-safe double-bracket tokens (`[[forceful]]...[[/forceful]]`) before sending
    a script into Gemini Web browser prompts so the browser Markdown/HTML sanitizer never strips them.
    Math inequalities (`MC<MR and P>AC`) and `<|speaker:N|>` markers are left untouched.
    """
    raw = str(text or "")
    if not raw or "<" not in raw:
        return raw

    def _enc(m: re.Match[str]) -> str:
        slash = "/" if m.group(1) else ""
        tag = m.group(2).lower()
        return f"[[{slash}{tag}]]"

    return _DRAMA3_ANGLE_TO_BROWSER_RE.sub(_enc, raw)


def _restore_browser_safe_drama3_word_tags_on_line(line: str) -> str:
    if "[" not in line:
        return line

    # Tokenize into ("lit", text) or ("tok", kind, is_close, tag, raw)
    tokens: list[tuple] = []
    pos = 0
    for m in _DRAMA3_BROWSER_SAFE_BRACKET_RE.finditer(line):
        if m.start() > pos:
            tokens.append(("lit", line[pos : m.start()]))
        if m.group(1) is not None:
            tokens.append(("tok", "dbl", bool(m.group(2)), m.group(3).lower(), m.group(0)))
        else:
            tokens.append(("tok", "sgl", bool(m.group(5)), m.group(6).lower(), m.group(0)))
        pos = m.end()
    if pos == 0:
        return line
    if pos < len(line):
        tokens.append(("lit", line[pos:]))

    # Decide final string representation for each token using a linear-time stack.
    # - Paired `[[tag]]...[[/tag]]` and paired `[tag]...[/tag]` -> `<tag>...</tag>`
    # - Unmatched `[[tag]]`, `[[/tag]]`, or orphaned closing `[/tag]` -> dropped (`""`)
    # - Unmatched standalone single-bracket open `[whisper]` / `[soft]` -> preserved literally
    #   so non-Drama-3 Fish/S2-Pro standalone `[whisper]` tags are never disturbed.
    rendered: list[str] = [
        t[1] if t[0] == "lit" else (t[4] if (t[1] == "sgl" and not t[2]) else "")
        for t in tokens
    ]
    is_open_angle = [False] * len(tokens)
    is_close_angle = [False] * len(tokens)
    stack: list[tuple[int, str, str]] = []  # (token_idx, kind, tag)

    for idx, tok in enumerate(tokens):
        if tok[0] != "tok":
            continue
        _t, kind, is_close, tag, _raw = tok
        if not is_close:
            # Avoid nested duplicate of the exact same tag
            if not any(s_tag == tag for _, _, s_tag in stack):
                stack.append((idx, kind, tag))
            elif kind == "dbl":
                rendered[idx] = ""
        else:
            match_pos = -1
            for s_idx in range(len(stack) - 1, -1, -1):
                if stack[s_idx][2] == tag:
                    match_pos = s_idx
                    break
            if match_pos < 0:
                # Orphaned closing tag (`[[/soft]]` or `[/soft]`) -> drop cleanly
                rendered[idx] = ""
                continue
            open_idx, _open_kind, _open_tag = stack[match_pos]
            # Discard any unclosed inner `dbl` tags above match_pos; keep inner standalone `sgl` opens literal
            for inner_idx, inner_kind, _inner_tag in stack[match_pos + 1 :]:
                if inner_kind == "dbl":
                    rendered[inner_idx] = ""
            del stack[match_pos:]

            inner_text = "".join(rendered[k] for k in range(open_idx + 1, idx))
            if inner_text.strip():
                rendered[open_idx] = f"<{tag}>"
                rendered[idx] = f"</{tag}>"
                is_open_angle[open_idx] = True
                is_close_angle[idx] = True
            else:
                # Empty paired tag (`[[soft]]   [[/soft]]` / `[soft] [/soft]`) -> drop both
                rendered[open_idx] = ""
                rendered[idx] = ""

    # Trim superfluous horizontal whitespace right inside newly restored `<tag> ... </tag>`
    for idx in range(len(tokens)):
        if is_open_angle[idx] and idx + 1 < len(tokens) and tokens[idx + 1][0] == "lit":
            rendered[idx + 1] = rendered[idx + 1].lstrip(" \t")
        if is_close_angle[idx] and idx - 1 >= 0 and tokens[idx - 1][0] == "lit":
            rendered[idx - 1] = rendered[idx - 1].rstrip(" \t")

    out = "".join(rendered)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+([,.;:!?。！？、])", r"\1", out)
    return out.strip()


def restore_browser_safe_drama3_word_tags(text: str) -> str:
    """
    Restore browser-safe Drama 3 word-level tags (`[[forceful]]...[[/forceful]]`,
    `[[emphasis]]...[[/emphasis]]`, etc., plus paired `[soft]...[/soft]`) back into canonical
    Drama 3 angle tags (`<forceful>...</forceful>`, `<emphasis>...</emphasis>`, `<soft>...</soft>`).
    Standalone single-bracket tags like `[whisper]` (without `[/whisper]`) are left untouched.
    """
    raw = str(text or "")
    if not raw or "[" not in raw:
        return raw
    return "\n".join(_restore_browser_safe_drama3_word_tags_on_line(ln) for ln in raw.split("\n"))

