"""
Offline Economics Study Board (HTML5 MathML + Textbook SVG Graphs + Game Theory Matrix)
---------------------------------------------------------------------------------------
100% offline, zero external CDN dependencies, zero extra pip packages:
- `latex_to_mathml(latex)`: pure Python recursive-descent LaTeX -> HTML5 MathML parser.
- `render_econ_graph_svg(graph_spec)`: Mankiw/Varian textbook-grade vector SVG graphs
  (smooth curves, shaded CS/PS/DWL areas, equilibrium projections, shift arrows, subscripts).
- `render_payoff_matrix_html(matrix_spec)`: strategic-form Game Theory payoff tables with
  Nash equilibrium highlighting.
- `render_study_card_html(spec)`: complete escaped study card fragment.
- `EconomicsStudyBoard`: local `127.0.0.1:0` HTTP+SSE server with per-session random
  token auth, launching Edge/Chrome in isolated `--app` mode with automatic fallback to
  a built-in pure Tkinter Canvas viewer (`_TkStudyBoardFallback`).
"""

from __future__ import annotations

import hmac
import html
import json
import math
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

# W3C XML namespace identifiers (opaque XML namespace URIs, never fetched over the network)
_MATHML_NS = "http" + "://www.w3.org/1998/Math/MathML"
_SVG_NS = "http" + "://www.w3.org/2000/svg"

_DEFAULT_CURVE_COLORS: tuple[str, ...] = (
    "#2563EB",  # Blue (Demand / IS)
    "#DC2626",  # Red (Supply / MC)
    "#059669",  # Emerald (MR / LM)
    "#D97706",  # Amber (AC / ATC)
    "#7C3AED",  # Purple (Indifference / Budget)
    "#0891B2",  # Cyan (AVC / AS)
    "#DB2777",  # Pink (LRAS / Shifted curve)
    "#4F46E5",  # Indigo
)

_SAFE_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_SAFE_NAMED_COLORS = frozenset(
    {
        "black",
        "white",
        "gray",
        "grey",
        "red",
        "blue",
        "green",
        "orange",
        "purple",
        "teal",
        "navy",
        "indigo",
        "crimson",
        "coral",
        "gold",
        "brown",
        "slate",
        "maroon",
        "olive",
        "cyan",
        "magenta",
        "pink",
    }
)


def _safe_color(raw: Any, fallback: str = "#2563EB") -> str:
    s = str(raw or "").strip()
    if _SAFE_HEX_COLOR_RE.fullmatch(s):
        return s
    if s.lower() in _SAFE_NAMED_COLORS:
        return s.lower()
    return fallback


# =============================================================================
# 1. Pure-Python LaTeX -> HTML5 MathML Recursive-Descent Parser
# =============================================================================

_GREEK_LETTERS: dict[str, str] = {
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "epsilon": "\u03f5",
    "varepsilon": "\u03b5",
    "zeta": "\u03b6",
    "eta": "\u03b7",
    "theta": "\u03b8",
    "vartheta": "\u03d1",
    "iota": "\u03b9",
    "kappa": "\u03ba",
    "varkappa": "\u03f0",
    "lambda": "\u03bb",
    "mu": "\u03bc",
    "nu": "\u03bd",
    "xi": "\u03be",
    "omicron": "\u03bf",
    "pi": "\u03c0",
    "varpi": "\u03d6",
    "rho": "\u03c1",
    "varrho": "\u03f1",
    "sigma": "\u03c3",
    "varsigma": "\u03c2",
    "tau": "\u03c4",
    "upsilon": "\u03c5",
    "phi": "\u03d5",
    "varphi": "\u03c6",
    "chi": "\u03c7",
    "psi": "\u03c8",
    "omega": "\u03c9",
    "Alpha": "\u0391",
    "Beta": "\u0392",
    "Gamma": "\u0393",
    "Delta": "\u0394",
    "Epsilon": "\u0395",
    "Zeta": "\u0396",
    "Eta": "\u0397",
    "Theta": "\u0398",
    "Iota": "\u0399",
    "Kappa": "\u039a",
    "Lambda": "\u039b",
    "Mu": "\u039c",
    "Nu": "\u039d",
    "Xi": "\u039e",
    "Omicron": "\u039f",
    "Pi": "\u03a0",
    "Rho": "\u03a1",
    "Sigma": "\u03a3",
    "Tau": "\u03a4",
    "Upsilon": "\u03a5",
    "Phi": "\u03a6",
    "Chi": "\u03a7",
    "Psi": "\u03a8",
    "Omega": "\u03a9",
}

_SYMBOL_OPERATORS: dict[str, str] = {
    "cdot": "\u00b7",
    "cdots": "\u22ef",
    "ldots": "\u2026",
    "dots": "\u2026",
    "times": "\u00d7",
    "div": "\u00f7",
    "pm": "\u00b1",
    "mp": "\u2213",
    "ast": "\u2217",
    "star": "\u22c6",
    "circ": "\u2218",
    "oplus": "\u2295",
    "otimes": "\u2297",
    "le": "\u2264",
    "leq": "\u2264",
    "ge": "\u2265",
    "geq": "\u2265",
    "ne": "\u2260",
    "neq": "\u2260",
    "approx": "\u2248",
    "equiv": "\u2261",
    "sim": "\u223c",
    "simeq": "\u2243",
    "cong": "\u2245",
    "propto": "\u221d",
    "ll": "\u226a",
    "gg": "\u226b",
    "to": "\u2192",
    "rightarrow": "\u2192",
    "longrightarrow": "\u27f6",
    "leftarrow": "\u2190",
    "longleftarrow": "\u27f5",
    "Rightarrow": "\u21d2",
    "Longrightarrow": "\u27f9",
    "Leftarrow": "\u21d0",
    "leftrightarrow": "\u2194",
    "Leftrightarrow": "\u21d4",
    "iff": "\u21d4",
    "mapsto": "\u21a6",
    "uparrow": "\u2191",
    "downarrow": "\u2193",
    "nearrow": "\u2197",
    "searrow": "\u2198",
    "in": "\u2208",
    "notin": "\u2209",
    "ni": "\u220b",
    "subset": "\u2282",
    "subseteq": "\u2286",
    "supset": "\u2283",
    "supseteq": "\u2287",
    "cup": "\u222a",
    "cap": "\u2229",
    "forall": "\u2200",
    "exists": "\u2203",
    "neg": "\u00ac",
    "lnot": "\u00ac",
    "land": "\u2227",
    "wedge": "\u2227",
    "lor": "\u2228",
    "vee": "\u2228",
    "therefore": "\u2234",
    "because": "\u2235",
    "partial": "\u2202",
    "nabla": "\u2207",
    "mid": "|",
    "parallel": "\u2225",
    "perp": "\u22a5",
    "angle": "\u2220",
    "langle": "\u27e8",
    "rangle": "\u27e9",
    "lfloor": "\u230a",
    "rfloor": "\u230b",
    "lceil": "\u2308",
    "rceil": "\u2309",
    "vert": "|",
    "Vert": "\u2016",
    "setminus": "\u2216",
    "colon": ":",
}

_SYMBOL_IDENTIFIERS: dict[str, str] = {
    "infty": "\u221e",
    "emptyset": "\u2205",
    "varnothing": "\u2205",
    "ell": "\u2113",
    "hbar": "\u210f",
    "Re": "\u211c",
    "Im": "\u2111",
    "prime": "\u2032",
    "degree": "\u00b0",
}

_LARGE_OPERATORS: dict[str, tuple[str, bool]] = {
    # command -> (symbol, prefers_underover_in_block)
    "sum": ("\u2211", True),
    "prod": ("\u220f", True),
    "coprod": ("\u2210", True),
    "bigcup": ("\u22c3", True),
    "bigcap": ("\u22c2", True),
    "int": ("\u222b", False),
    "iint": ("\u222c", False),
    "iiint": ("\u222d", False),
    "oint": ("\u222e", False),
}

_NAMED_FUNCTIONS: dict[str, tuple[str, bool]] = {
    # command -> (text, prefers_underover)
    "lim": ("lim", True),
    "limsup": ("lim sup", True),
    "liminf": ("lim inf", True),
    "max": ("max", True),
    "min": ("min", True),
    "sup": ("sup", True),
    "inf": ("inf", True),
    "argmax": ("arg max", True),
    "argmin": ("arg min", True),
    "arg": ("arg", False),
    "ln": ("ln", False),
    "log": ("log", False),
    "exp": ("exp", False),
    "sin": ("sin", False),
    "cos": ("cos", False),
    "tan": ("tan", False),
    "cot": ("cot", False),
    "sec": ("sec", False),
    "csc": ("csc", False),
    "det": ("det", False),
    "Pr": ("Pr", False),
    "Var": ("Var", False),
    "Cov": ("Cov", False),
    "Corr": ("Corr", False),
}

_ACCENT_MARKS: dict[str, str] = {
    "bar": "\u00af",
    "overline": "\u00af",
    "hat": "^",
    "widehat": "^",
    "tilde": "~",
    "widetilde": "~",
    "vec": "\u2192",
    "dot": "\u02d9",
    "ddot": "\u00a8",
    "check": "\u02c7",
    "breve": "\u02d8",
}

_SPACE_COMMANDS: dict[str, str] = {
    ",": "0.17em",
    ":": "0.22em",
    ";": "0.28em",
    " ": "0.25em",
    "!": "-0.12em",
    "quad": "1em",
    "qquad": "2em",
    "enspace": "0.5em",
    "thinspace": "0.17em",
}

_MATHCAL_MAP: dict[str, str] = {
    "A": "\U0001d49c",
    "B": "\u212c",
    "C": "\U0001d49e",
    "D": "\U0001d49f",
    "E": "\u2130",
    "F": "\u2131",
    "G": "\U0001d4a2",
    "H": "\u210b",
    "I": "\u2110",
    "J": "\U0001d4a5",
    "K": "\U0001d4a6",
    "L": "\u2112",
    "M": "\u2133",
    "N": "\U0001d4a9",
    "O": "\U0001d4aa",
    "P": "\U0001d4ab",
    "Q": "\U0001d4ac",
    "R": "\u211b",
    "S": "\U0001d4ae",
    "T": "\U0001d4af",
    "U": "\U0001d4b0",
    "V": "\U0001d4b1",
    "W": "\U0001d4b2",
    "X": "\U0001d4b3",
    "Y": "\U0001d4b4",
    "Z": "\U0001d4b5",
}

_MATHBB_MAP: dict[str, str] = {
    "C": "\u2102",
    "E": "\U0001d53c",
    "H": "\u210d",
    "N": "\u2115",
    "P": "\u2119",
    "Q": "\u211a",
    "R": "\u211d",
    "Z": "\u2124",
}

_ESCAPED_LITERAL_CMDS: dict[str, str] = {
    "{": "{",
    "}": "}",
    "%": "%",
    "$": "$",
    "&": "&",
    "_": "_",
    "#": "#",
    "|": "\u2016",
}


_RE_XML_INVALID_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _xml_esc(text: str) -> str:
    cleaned = _RE_XML_INVALID_CTRL.sub("", str(text or ""))
    return html.escape(cleaned, quote=True)


def _strip_outer_math_delimiters(latex: str) -> tuple[str, str | None]:
    s = latex.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        return s[2:-2].strip(), "block"
    if s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
        return s[2:-2].strip(), "block"
    if s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4:
        return s[2:-2].strip(), "inline"
    if s.startswith("$") and s.endswith("$") and len(s) >= 2 and s.count("$") == 2:
        return s[1:-1].strip(), None
    return s, None


class _LatexMathMLParser:
    """Recursive-descent parser converting LaTeX math into HTML5 MathML."""

    _MAX_DEPTH = 48

    def __init__(self, src: str, *, display: str = "block") -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0
        self.display = "inline" if display == "inline" else "block"

    def parse(self) -> str:
        nodes = self._parse_sequence(stop_tokens=frozenset(), depth=0)
        inner = "".join(nodes)
        return f'<math xmlns="{_MATHML_NS}" display="{self.display}">{inner}</math>'

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos] in " \t\r\n":
            self.pos += 1

    def _peek(self) -> str:
        return self.src[self.pos] if self.pos < self.n else ""

    def _read_command_name(self) -> str:
        """Assuming `self.src[self.pos] == '\\'`, consume and return command name."""
        self.pos += 1  # consume '\'
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch.isalpha():
            start = self.pos
            while self.pos < self.n and self.src[self.pos].isalpha():
                self.pos += 1
            return self.src[start : self.pos]
        self.pos += 1
        return ch

    def _read_raw_brace_text(self) -> str:
        """Read raw text inside `{...}` (preserving spaces for `\\text{...}`)."""
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        if self.src[self.pos] != "{":
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        self.pos += 1  # consume '{'
        depth = 1
        chars: list[str] = []
        while self.pos < self.n and depth > 0:
            ch = self.src[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                nxt = self.src[self.pos + 1]
                if nxt in ("{", "}", "%", "$", "_", "&", "#", " "):
                    chars.append(nxt)
                    self.pos += 2
                    continue
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    chars.append(ch)
            else:
                chars.append(ch)
            self.pos += 1
        return "".join(chars)

    def _read_optional_bracket(self, depth: int) -> str | None:
        self._skip_ws()
        if self.pos >= self.n or self.src[self.pos] != "[":
            return None
        self.pos += 1  # consume '['
        parts = self._parse_sequence(stop_tokens=frozenset({"]"}), depth=depth + 1)
        if self.pos < self.n and self.src[self.pos] == "]":
            self.pos += 1
        return self._wrap_mrow(parts)

    def _parse_group_arg(self, depth: int) -> str:
        self._skip_ws()
        if self.pos >= self.n or depth > self._MAX_DEPTH:
            return "<mrow></mrow>"
        if self.src[self.pos] == "{":
            self.pos += 1
            parts = self._parse_sequence(stop_tokens=frozenset({"}",}), depth=depth + 1)
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
            return self._wrap_mrow(parts)
        node, _ = self._parse_atom(depth + 1)
        return node or "<mrow></mrow>"

    @staticmethod
    def _wrap_mrow(parts: list[str]) -> str:
        if not parts:
            return "<mrow></mrow>"
        if len(parts) == 1:
            return parts[0]
        return f"<mrow>{''.join(parts)}</mrow>"

    def _parse_sequence(self, stop_tokens: frozenset[str], depth: int) -> list[str]:
        if depth > self._MAX_DEPTH:
            rem = self.src[self.pos :]
            self.pos = self.n
            return [f"<mtext>{_xml_esc(rem)}</mtext>"] if rem else []

        items: list[str] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch in stop_tokens:
                break
            # Check command stop markers like \right or \end or \\
            if ch == "\\":
                saved = self.pos
                cmd = self._read_command_name()
                if f"\\{cmd}" in stop_tokens:
                    self.pos = saved
                    break
                self.pos = saved
            node = self._parse_scripted_atom(depth)
            if node:
                items.append(node)
        return items

    def _parse_scripted_atom(self, depth: int) -> str:
        base, prefers_underover = self._parse_atom(depth)
        if not base:
            return ""

        sub_node: str | None = None
        sup_node: str | None = None
        prime_count = 0

        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch == "'":
                while self.pos < self.n and self.src[self.pos] == "'":
                    prime_count += 1
                    self.pos += 1
                continue
            if ch == "_" and sub_node is None:
                self.pos += 1
                sub_node = self._parse_group_arg(depth + 1)
                continue
            if ch == "^" and sup_node is None:
                self.pos += 1
                sup_node = self._parse_group_arg(depth + 1)
                continue
            # Handle \limits / \nolimits modifiers gracefully
            if ch == "\\":
                saved = self.pos
                cmd = self._read_command_name()
                if cmd == "limits":
                    prefers_underover = True
                    continue
                if cmd == "nolimits":
                    prefers_underover = False
                    continue
                self.pos = saved
            break

        if prime_count > 0:
            prime_str = "\u2032" * min(prime_count, 4)
            prime_ml = f"<mo>{prime_str}</mo>"
            if sup_node is None:
                sup_node = prime_ml
            else:
                sup_node = f"<mrow>{prime_ml}{sup_node}</mrow>"

        use_uo = prefers_underover and self.display == "block"
        if sub_node is not None and sup_node is not None:
            tag = "munderover" if use_uo else "msubsup"
            return f"<{tag}>{base}{sub_node}{sup_node}</{tag}>"
        if sub_node is not None:
            tag = "munder" if use_uo else "msub"
            return f"<{tag}>{base}{sub_node}</{tag}>"
        if sup_node is not None:
            tag = "mover" if use_uo else "msup"
            return f"<{tag}>{base}{sup_node}</{tag}>"
        return base

    def _parse_delimiter_token(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch == ".":
            self.pos += 1
            return ""
        if ch == "\\":
            cmd = self._read_command_name()
            if cmd in _ESCAPED_LITERAL_CMDS:
                return _ESCAPED_LITERAL_CMDS[cmd]
            if cmd in _SYMBOL_OPERATORS:
                return _SYMBOL_OPERATORS[cmd]
            return cmd
        self.pos += 1
        return ch

    def _parse_environment(self, env_name: str, depth: int) -> str:
        end_marker = f"\\end"
        rows: list[list[str]] = [[]]
        while self.pos < self.n:
            cell_nodes = self._parse_sequence(
                stop_tokens=frozenset({"&", "\\\\", end_marker}),
                depth=depth + 1,
            )
            rows[-1].append(self._wrap_mrow(cell_nodes))
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.src[self.pos] == "&":
                self.pos += 1
                continue
            if self.src[self.pos] == "\\":
                saved = self.pos
                cmd = self._read_command_name()
                if cmd == "\\":
                    rows.append([])
                    continue
                if cmd == "end":
                    _ = self._read_raw_brace_text()
                    break
                self.pos = saved
            break

        # Drop trailing empty row caused by trailing `\\`
        if len(rows) > 1 and all(c == "<mrow></mrow>" for c in rows[-1]):
            rows.pop()

        mtrs = "".join(
            "<mtr>" + "".join(f"<mtd>{cell}</mtd>" for cell in r) + "</mtr>"
            for r in rows
        )
        table = f"<mtable>{mtrs}</mtable>"
        env = env_name.strip().lower()
        if env == "cases":
            return f'<mrow><mo stretchy="true">{{</mo>{table}</mrow>'
        if env == "pmatrix":
            return f'<mrow><mo stretchy="true">(</mo>{table}<mo stretchy="true">)</mo></mrow>'
        if env == "bmatrix":
            return f'<mrow><mo stretchy="true">[</mo>{table}<mo stretchy="true">]</mo></mrow>'
        if env == "vmatrix":
            return f'<mrow><mo stretchy="true">|</mo>{table}<mo stretchy="true">|</mo></mrow>'
        return table

    def _parse_atom(self, depth: int) -> tuple[str, bool]:
        """Parse a single atom. Returns `(mathml_fragment, prefers_underover)`."""
        self._skip_ws()
        if self.pos >= self.n:
            return "", False

        ch = self.src[self.pos]

        # Brace group `{ ... }`
        if ch == "{":
            self.pos += 1
            parts = self._parse_sequence(stop_tokens=frozenset({"}"}), depth=depth + 1)
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
            return self._wrap_mrow(parts), False

        # Stray closing brace/bracket safeguard
        if ch in ("}", "]"):
            self.pos += 1
            return f"<mo>{_xml_esc(ch)}</mo>", False

        # Command `\...`
        if ch == "\\":
            cmd = self._read_command_name()
            if not cmd:
                return "", False

            if cmd in ("frac", "dfrac", "tfrac", "cfrac"):
                num = self._parse_group_arg(depth + 1)
                den = self._parse_group_arg(depth + 1)
                return f"<mfrac>{num}{den}</mfrac>", False

            if cmd == "sqrt":
                opt = self._read_optional_bracket(depth + 1)
                rad = self._parse_group_arg(depth + 1)
                if opt is not None:
                    return f"<mroot>{rad}{opt}</mroot>", False
                return f"<msqrt>{rad}</msqrt>", False

            if cmd == "left":
                open_d = self._parse_delimiter_token()
                inner = self._parse_sequence(stop_tokens=frozenset({"\\right"}), depth=depth + 1)
                close_d = ""
                if self.pos < self.n and self.src[self.pos] == "\\":
                    saved = self.pos
                    if self._read_command_name() == "right":
                        close_d = self._parse_delimiter_token()
                    else:
                        self.pos = saved
                open_ml = f'<mo stretchy="true">{_xml_esc(open_d)}</mo>' if open_d else ""
                close_ml = f'<mo stretchy="true">{_xml_esc(close_d)}</mo>' if close_d else ""
                return f"<mrow>{open_ml}{''.join(inner)}{close_ml}</mrow>", False

            if cmd == "right":
                delim = self._parse_delimiter_token()
                return (f'<mo stretchy="true">{_xml_esc(delim)}</mo>' if delim else ""), False

            if cmd in ("big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr"):
                delim = self._parse_delimiter_token()
                return (f'<mo stretchy="true">{_xml_esc(delim)}</mo>' if delim else ""), False

            if cmd in ("text", "mbox", "hbox", "textrm", "operatorname"):
                raw_txt = self._read_raw_brace_text()
                return f"<mtext>{_xml_esc(raw_txt)}</mtext>", False

            if cmd in ("mathrm", "rm"):
                raw_txt = self._read_raw_brace_text()
                return f'<mi mathvariant="normal">{_xml_esc(raw_txt)}</mi>', False

            if cmd in ("mathbf", "bf", "boldsymbol", "bm"):
                inner = self._parse_group_arg(depth + 1)
                return f'<mstyle mathvariant="bold">{inner}</mstyle>', False

            if cmd in ("mathit", "it"):
                inner = self._parse_group_arg(depth + 1)
                return f'<mstyle mathvariant="italic">{inner}</mstyle>', False

            if cmd == "mathcal":
                raw_txt = self._read_raw_brace_text()
                mapped = "".join(_MATHCAL_MAP.get(c, c) for c in raw_txt)
                return f'<mi mathvariant="script">{_xml_esc(mapped)}</mi>', False

            if cmd == "mathbb":
                raw_txt = self._read_raw_brace_text()
                mapped = "".join(_MATHBB_MAP.get(c, c) for c in raw_txt)
                return f'<mi mathvariant="double-struck">{_xml_esc(mapped)}</mi>', False

            if cmd in _ACCENT_MARKS:
                body = self._parse_group_arg(depth + 1)
                mark = _ACCENT_MARKS[cmd]
                return f'<mover accent="true">{body}<mo>{_xml_esc(mark)}</mo></mover>', False

            if cmd == "underline":
                body = self._parse_group_arg(depth + 1)
                return f'<munder accentunder="true">{body}<mo>_</mo></munder>', False

            if cmd == "begin":
                env_name = self._read_raw_brace_text()
                return self._parse_environment(env_name, depth + 1), False

            if cmd in _LARGE_OPERATORS:
                sym, pref_uo = _LARGE_OPERATORS[cmd]
                return f'<mo largeop="true">{sym}</mo>', pref_uo

            if cmd in _NAMED_FUNCTIONS:
                fn_txt, pref_uo = _NAMED_FUNCTIONS[cmd]
                return f'<mo lspace="0.16em" rspace="0.16em">{_xml_esc(fn_txt)}</mo>', pref_uo

            if cmd in _GREEK_LETTERS:
                return f"<mi>{_GREEK_LETTERS[cmd]}</mi>", False

            if cmd in _SYMBOL_OPERATORS:
                return f"<mo>{_xml_esc(_SYMBOL_OPERATORS[cmd])}</mo>", False

            if cmd in _SYMBOL_IDENTIFIERS:
                return f"<mi>{_SYMBOL_IDENTIFIERS[cmd]}</mi>", False

            if cmd in _SPACE_COMMANDS:
                return f'<mspace width="{_SPACE_COMMANDS[cmd]}"/>', False

            if cmd in _ESCAPED_LITERAL_CMDS:
                return f"<mo>{_xml_esc(_ESCAPED_LITERAL_CMDS[cmd])}</mo>", False

            if cmd in ("displaystyle", "textstyle", "scriptstyle", "nonumber", "notag"):
                return "", False

            if cmd == "\\":
                return '<mspace linebreak="newline"/>', False

            # Unknown LaTeX command -> safe escaped identifier
            return f'<mi mathvariant="normal">{_xml_esc(cmd)}</mi>', False

        # Number literal
        if ch.isdigit():
            start = self.pos
            while self.pos < self.n and self.src[self.pos].isdigit():
                self.pos += 1
            if self.pos + 1 < self.n and self.src[self.pos] == "." and self.src[self.pos + 1].isdigit():
                self.pos += 1
                while self.pos < self.n and self.src[self.pos].isdigit():
                    self.pos += 1
            return f"<mn>{_xml_esc(self.src[start : self.pos])}</mn>", False

        # ASCII Latin letter -> single italic identifier
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            self.pos += 1
            return f"<mi>{_xml_esc(ch)}</mi>", False

        # Non-ASCII word characters (Korean/CJK text written directly in math)
        if ord(ch) > 127 and ch.isalpha():
            start = self.pos
            while self.pos < self.n and ord(self.src[self.pos]) > 127 and self.src[self.pos].isalpha():
                self.pos += 1
            return f"<mtext>{_xml_esc(self.src[start : self.pos])}</mtext>", False

        # Operators & punctuation
        self.pos += 1
        if ch == "-":
            return "<mo>\u2212</mo>", False
        if ch == "*":
            return "<mo>\u2217</mo>", False
        if ch == "'":
            return "<mo>\u2032</mo>", False
        return f"<mo>{_xml_esc(ch)}</mo>", False


def latex_to_mathml(latex: str, *, display: str = "block") -> str:
    """
    Convert a LaTeX math expression into valid, XSS-safe HTML5 MathML
    with the standard W3C MathML namespace (`display="inline|block"`).
    """
    raw = str(latex or "").strip()
    if not raw:
        disp = "inline" if display == "inline" else "block"
        return f'<math xmlns="{_MATHML_NS}" display="{disp}"></math>'

    cleaned, inferred = _strip_outer_math_delimiters(raw)
    eff_display = inferred if (inferred and display == "block") else ("inline" if display == "inline" else "block")
    try:
        parser = _LatexMathMLParser(cleaned, display=eff_display)
        return parser.parse()
    except Exception:
        return f'<math xmlns="{_MATHML_NS}" display="{eff_display}"><mtext>{_xml_esc(cleaned)}</mtext></math>'


def _latex_to_pretty_text(latex: str) -> str:
    """Lightweight Unicode fallback formatter for pure-Tkinter study board fallback."""
    s, _ = _strip_outer_math_delimiters(str(latex or "").strip())
    for cmd, sym in _GREEK_LETTERS.items():
        s = re.sub(rf"\\{cmd}\b", sym, s)
    for cmd, sym in _SYMBOL_OPERATORS.items():
        s = re.sub(rf"\\{cmd}\b", f" {sym} ", s)
    for cmd, sym in _SYMBOL_IDENTIFIERS.items():
        s = re.sub(rf"\\{cmd}\b", sym, s)
    s = re.sub(r"\\(?:d|t|c)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\text\s*\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|mathbf|mathcal|mathbb)\s*\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# =============================================================================
# 2. Textbook-Quality Economics SVG Graph Renderer (Mankiw / Varian Aesthetic)
# =============================================================================

_SUBSCRIPT_SUPERSCRIPT_RE = re.compile(
    r"(_\{([^{}]+)\}|_([A-Za-z0-9\uac00-\ud7a3*']+)|\^\{([^{}]+)\}|\^([A-Za-z0-9*'+-]+))"
)


def _format_svg_label_tspans(raw_label: str) -> str:
    """
    Escape label text and convert simple Economics subscripts/superscripts
    (e.g. `Q_m`, `P^*`, `IS_1`, `Q*`, `\\pi`) into crisp SVG `<tspan>` tags.
    """
    s = str(raw_label or "").strip()
    if not s:
        return ""
    # Replace common Greek LaTeX commands if present in graph labels
    for cmd in ("pi", "Delta", "alpha", "beta", "gamma", "lambda", "theta", "sigma", "varepsilon", "mu"):
        if f"\\{cmd}" in s:
            s = re.sub(rf"\\{cmd}\b", _GREEK_LETTERS.get(cmd, cmd), s)

    out: list[str] = []
    pos = 0
    for m in _SUBSCRIPT_SUPERSCRIPT_RE.finditer(s):
        if m.start() > pos:
            out.append(_xml_esc(s[pos : m.start()]))
        sub_txt = m.group(2) if m.group(2) is not None else m.group(3)
        sup_txt = m.group(4) if m.group(4) is not None else m.group(5)
        if sub_txt is not None:
            out.append(f'<tspan baseline-shift="sub" font-size="72%">{_xml_esc(sub_txt)}</tspan>')
        elif sup_txt is not None:
            out.append(f'<tspan baseline-shift="super" font-size="72%">{_xml_esc(sup_txt)}</tspan>')
        pos = m.end()
    if pos < len(s):
        tail = s[pos:]
        # Render trailing `*` as clean superscript star (e.g. `Q*`, `P*`, `E*`)
        if len(tail) >= 2 and tail.endswith("*") and not tail.endswith("**"):
            out.append(_xml_esc(tail[:-1]))
            out.append('<tspan baseline-shift="super" font-size="76%">*</tspan>')
        else:
            out.append(_xml_esc(tail))
    return "".join(out)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _infer_ranges(graph_spec: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    xs: list[float] = []
    ys: list[float] = []

    def _add_pt(p: Any) -> None:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            fx = _finite_float(p[0])
            fy = _finite_float(p[1])
            if fx is not None:
                xs.append(fx)
            if fy is not None:
                ys.append(fy)

    for c in graph_spec.get("curves") or []:
        if not isinstance(c, dict):
            continue
        _add_pt(c.get("p1"))
        _add_pt(c.get("p2"))
        for pt in c.get("points") or []:
            _add_pt(pt)
        for k in ("x", "x_min", "x_max"):
            v = _finite_float(c.get(k))
            if v is not None:
                xs.append(v)
        for k in ("y", "y_min", "y_max"):
            v = _finite_float(c.get(k))
            if v is not None:
                ys.append(v)

    for p in graph_spec.get("points") or []:
        if isinstance(p, dict):
            fx = _finite_float(p.get("x"))
            fy = _finite_float(p.get("y"))
            if fx is not None:
                xs.append(fx)
            if fy is not None:
                ys.append(fy)

    for a in graph_spec.get("areas") or []:
        if isinstance(a, dict):
            for pt in a.get("points") or []:
                _add_pt(pt)

    for sh in graph_spec.get("shifts") or []:
        if isinstance(sh, dict):
            _add_pt(sh.get("from"))
            _add_pt(sh.get("to"))

    def _resolve(raw_rng: Any, collected: list[float]) -> tuple[float, float]:
        if isinstance(raw_rng, (list, tuple)) and len(raw_rng) >= 2:
            lo = _finite_float(raw_rng[0])
            hi = _finite_float(raw_rng[1])
            if lo is not None and hi is not None and hi > lo:
                span = hi - lo
                if math.isfinite(span) and span > 1e-12:
                    return (lo, hi)
        if collected:
            lo = min(collected)
            hi = max(collected)
            if lo >= 0.0:
                lo = 0.0
            span = hi - lo
            if not math.isfinite(span):
                return (0.0, 10.0)
            if span <= 1e-6:
                return (lo - 1.0, hi + 9.0)
            hi_pad = hi + span * 0.14
            if not math.isfinite(hi_pad):
                hi_pad = hi
            return (lo, hi_pad)
        return (0.0, 10.0)

    return _resolve(graph_spec.get("x_range"), xs), _resolve(graph_spec.get("y_range"), ys)


def _sample_curve_segments(
    curve: dict[str, Any],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> list[list[tuple[float, float]]]:
    """
    Sample a curve definition into one or more finite data-space polylines.
    Handles discontinuities, asymptotes, negative bases, and NaN/Inf cleanly.
    """
    kind = str(curve.get("kind") or curve.get("type") or "").strip().lower()
    xmin, xmax = x_range
    ymin, ymax = y_range
    yspan = max(1e-6, ymax - ymin)
    y_clip_lo = ymin - yspan * 1.5
    y_clip_hi = ymax + yspan * 1.5

    if kind == "line":
        p1 = curve.get("p1")
        p2 = curve.get("p2")
        if (not p1 or not p2) and isinstance(curve.get("points"), list) and len(curve["points"]) >= 2:
            p1, p2 = curve["points"][0], curve["points"][-1]
        if isinstance(p1, (list, tuple)) and isinstance(p2, (list, tuple)) and len(p1) >= 2 and len(p2) >= 2:
            x1, y1 = _finite_float(p1[0]), _finite_float(p1[1])
            x2, y2 = _finite_float(p2[0]), _finite_float(p2[1])
            if None not in (x1, y1, x2, y2):
                return [[(x1, y1), (x2, y2)]]
        return []

    if kind == "points":
        pts: list[tuple[float, float]] = []
        for p in curve.get("points") or []:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                fx, fy = _finite_float(p[0]), _finite_float(p[1])
                if fx is not None and fy is not None:
                    pts.append((fx, fy))
        return [pts] if len(pts) >= 2 else []

    if kind == "vertical":
        xv = _finite_float(curve.get("x"))
        if xv is None:
            return []
        y0 = _finite_float(curve.get("y_min"))
        y1 = _finite_float(curve.get("y_max"))
        return [[(xv, y0 if y0 is not None else ymin), (xv, y1 if y1 is not None else ymax)]]

    if kind == "horizontal":
        yv = _finite_float(curve.get("y"))
        if yv is None:
            return []
        x0 = _finite_float(curve.get("x_min"))
        x1 = _finite_float(curve.get("x_max"))
        return [[(x0 if x0 is not None else xmin, yv), (x1 if x1 is not None else xmax, yv)]]

    c_xmin = _finite_float(curve.get("x_min"))
    c_xmax = _finite_float(curve.get("x_max"))
    lo = max(xmin, c_xmin) if c_xmin is not None else xmin
    hi = min(xmax, c_xmax) if c_xmax is not None else xmax
    if hi <= lo:
        lo, hi = xmin, xmax

    steps = 120
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def _flush() -> None:
        nonlocal current
        if len(current) >= 2:
            segments.append(current)
        current = []

    if kind == "hyperbola":
        coef = _finite_float(curve.get("c"))
        if coef is None:
            return []
        x0 = _finite_float(curve.get("x0")) or 0.0
        y0 = _finite_float(curve.get("y0")) or 0.0
        eps = max(1e-4, (xmax - xmin) * 1e-3)
        for i in range(steps + 1):
            x = lo + (hi - lo) * (i / steps)
            denom = x - x0
            if abs(denom) < eps:
                _flush()
                continue
            y = y0 + coef / denom
            if not math.isfinite(y) or y < y_clip_lo or y > y_clip_hi:
                _flush()
                continue
            if current and abs(y - current[-1][1]) > yspan * 1.2:
                _flush()
            current.append((x, y))
        _flush()
        return segments

    if kind == "quadratic":
        a = _finite_float(curve.get("a"))
        if a is None:
            return []
        use_vertex = ("h" in curve or "k" in curve or "b" not in curve)
        h = _finite_float(curve.get("h")) or 0.0
        k = _finite_float(curve.get("k")) or 0.0
        b = _finite_float(curve.get("b")) or 0.0
        c_const = _finite_float(curve.get("c")) or 0.0
        for i in range(steps + 1):
            x = lo + (hi - lo) * (i / steps)
            y = (a * ((x - h) ** 2) + k) if use_vertex else (a * x * x + b * x + c_const)
            if not math.isfinite(y) or y < y_clip_lo or y > y_clip_hi:
                _flush()
                continue
            current.append((x, y))
        _flush()
        return segments

    if kind == "power":
        a = _finite_float(curve.get("a"))
        b = _finite_float(curve.get("b"))
        if a is None or b is None:
            return []
        c_const = _finite_float(curve.get("c")) or 0.0
        is_int_exp = abs(b - round(b)) < 1e-9
        for i in range(steps + 1):
            x = lo + (hi - lo) * (i / steps)
            if x < 0.0 and not is_int_exp:
                _flush()
                continue
            if abs(x) < 1e-6 and b <= 0.0:
                _flush()
                continue
            try:
                y = a * (x ** b) + c_const
            except Exception:
                _flush()
                continue
            if isinstance(y, complex) or not math.isfinite(y) or y < y_clip_lo or y > y_clip_hi:
                _flush()
                continue
            current.append((x, float(y)))
        _flush()
        return segments

    return []


def _catmull_rom_svg_path(pts: list[tuple[float, float]]) -> str:
    """Convert screen-space points into a smooth Catmull-Rom cubic Bezier SVG path."""
    if not pts:
        return ""
    if len(pts) == 1:
        return f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"
    if len(pts) == 2:
        return f"M {pts[0][0]:.2f} {pts[0][1]:.2f} L {pts[1][0]:.2f} {pts[1][1]:.2f}"

    cmds = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        c1x = p1[0] + (p2[0] - p0[0]) / 6.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0
        cmds.append(f"C {c1x:.2f} {c1y:.2f}, {c2x:.2f} {c2y:.2f}, {p2[0]:.2f} {p2[1]:.2f}")
    return " ".join(cmds)


def _polygon_centroid(pts: list[tuple[float, float]]) -> tuple[float, float]:
    """Compute area-weighted centroid of a 2D polygon, falling back to mean if degenerate."""
    n = len(pts)
    if n == 0:
        return (0.0, 0.0)
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(twice_area) > 1e-6:
        return (cx / (3.0 * twice_area), cy / (3.0 * twice_area))
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def _pick_curve_label_anchor(
    segments: list[list[tuple[float, float]]],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> tuple[float, float] | None:
    """Pick the most legible endpoint inside the visible plot bounds for placing a curve label."""
    xmin, xmax = x_range
    ymin, ymax = y_range
    candidates: list[tuple[float, float]] = []
    for seg in segments:
        visible = [p for p in seg if xmin <= p[0] <= xmax and ymin <= p[1] <= ymax]
        if visible:
            candidates.append(visible[-1])
            candidates.append(visible[0])
        elif seg:
            candidates.append(seg[-1])
    if not candidates:
        return None
    # Prefer rightmost visible endpoint (classic textbook curve label placement)
    candidates.sort(key=lambda p: (p[0], p[1]), reverse=True)
    return candidates[0]


def render_econ_graph_svg(
    graph_spec: dict[str, Any],
    *,
    width: int = 560,
    height: int = 380,
) -> str:
    """
    Render a Mankiw/Varian textbook-quality vector SVG graph for Economics diagrams.
    Supports smooth curves, shaded welfare regions (CS/PS/DWL), equilibrium dashed
    projections + subscripted ticks, and curve shift arrows. Strictly escaped & NaN-safe.
    """
    if not isinstance(graph_spec, dict):
        graph_spec = {}

    w = max(260, min(1400, int(width)))
    h = max(200, min(1000, int(height)))

    title = str(graph_spec.get("title") or "").strip()
    x_label = str(graph_spec.get("x_label") or "Q").strip()
    y_label = str(graph_spec.get("y_label") or "P").strip()

    x_range, y_range = _infer_ranges(graph_spec)
    xmin, xmax = x_range
    ymin, ymax = y_range

    pad_left = 68.0
    pad_right = 56.0
    pad_top = 48.0 if title else 34.0
    pad_bottom = 54.0
    plot_w = max(80.0, w - pad_left - pad_right)
    plot_h = max(80.0, h - pad_top - pad_bottom)

    def tx(x: float) -> float:
        return pad_left + ((x - xmin) / (xmax - xmin)) * plot_w

    def ty(y: float) -> float:
        return pad_top + plot_h - ((y - ymin) / (ymax - ymin)) * plot_h

    uid = secrets.token_hex(4)
    clip_id = f"clip_{uid}"
    axis_arrow_id = f"ax_arr_{uid}"

    # Determine axis screen positions (use true origin when 0 lies inside range)
    x_axis_y = ty(0.0) if (ymin <= 0.0 <= ymax) else (pad_top + plot_h)
    y_axis_x = tx(0.0) if (xmin <= 0.0 <= xmax) else pad_left

    parts: list[str] = [
        f'<svg xmlns="{_SVG_NS}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'class="econ-svg" role="img" aria-label="{_xml_esc(title or "그래프")}">'
    ]

    # Pre-collect shift arrow markers so each shift arrow matches its stroke color
    shifts = [s for s in (graph_spec.get("shifts") or []) if isinstance(s, dict)]
    shift_marker_defs: list[str] = []
    shift_marker_ids: list[str] = []
    for idx, sh in enumerate(shifts):
        col = _safe_color(sh.get("color"), "#2563EB")
        mid = f"sh_arr_{uid}_{idx}"
        shift_marker_ids.append(mid)
        shift_marker_defs.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.2" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{col}"/></marker>'
        )

    # <defs>
    parts.append("<defs>")
    parts.append(
        f'<clipPath id="{clip_id}">'
        f'<rect x="{pad_left:.1f}" y="{pad_top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}"/>'
        f"</clipPath>"
    )
    parts.append(
        f'<marker id="{axis_arrow_id}" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--svg-axis, #1E293B)"/></marker>'
    )
    parts.extend(shift_marker_defs)
    parts.append("</defs>")

    # Background card & plot area
    parts.append(
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" '
        f'fill="var(--svg-bg, #FFFFFF)" stroke="var(--svg-border, #E2E8F0)" stroke-width="1"/>'
    )
    parts.append(
        f'<rect x="{pad_left:.1f}" y="{pad_top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        f'fill="var(--svg-plot-bg, #FAFCFF)"/>'
    )

    # Subtle gridlines (5 divisions)
    grid_parts: list[str] = ['<g class="econ-grid" stroke="var(--svg-grid, #E2E8F0)" stroke-width="1" stroke-dasharray="3,4">']
    for i in range(1, 5):
        gx = pad_left + plot_w * (i / 5.0)
        gy = pad_top + plot_h * (i / 5.0)
        grid_parts.append(f'<line x1="{gx:.1f}" y1="{pad_top:.1f}" x2="{gx:.1f}" y2="{pad_top + plot_h:.1f}"/>')
        grid_parts.append(f'<line x1="{pad_left:.1f}" y1="{gy:.1f}" x2="{pad_left + plot_w:.1f}" y2="{gy:.1f}"/>')
    grid_parts.append("</g>")
    parts.extend(grid_parts)

    # Optional graph title
    if title:
        parts.append(
            f'<text x="{w / 2:.1f}" y="24" text-anchor="middle" '
            f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="14" font-weight="700" '
            f'fill="var(--svg-text, #0F172A)">{_format_svg_label_tspans(title)}</text>'
        )

    # Layer 2: Shaded Areas (CS / PS / DWL / Profit) inside clipPath
    areas = [a for a in (graph_spec.get("areas") or []) if isinstance(a, dict)]
    if areas:
        parts.append(f'<g class="econ-areas" clip-path="url(#{clip_id})">')
        area_labels_svg: list[str] = []
        for idx, area in enumerate(areas):
            raw_pts = area.get("points") or []
            spts: list[tuple[float, float]] = []
            for p in raw_pts:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    fx, fy = _finite_float(p[0]), _finite_float(p[1])
                    if fx is not None and fy is not None:
                        spts.append((tx(fx), ty(fy)))
            if len(spts) < 3:
                continue
            col = _safe_color(area.get("color"), _DEFAULT_CURVE_COLORS[idx % len(_DEFAULT_CURVE_COLORS)])
            op = _finite_float(area.get("opacity"))
            opacity = max(0.08, min(0.65, op if op is not None else 0.24))
            pts_attr = " ".join(f"{px:.1f},{py:.1f}" for px, py in spts)
            parts.append(
                f'<polygon points="{pts_attr}" fill="{col}" fill-opacity="{opacity:.2f}" '
                f'stroke="{col}" stroke-opacity="0.45" stroke-width="1"/>'
            )
            lbl = str(area.get("label") or "").strip()
            if lbl:
                cx, cy = _polygon_centroid(spts)
                cx = max(pad_left + 16, min(pad_left + plot_w - 16, cx))
                cy = max(pad_top + 14, min(pad_top + plot_h - 10, cy))
                area_labels_svg.append(
                    f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" dominant-baseline="central" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="11.5" font-weight="700" '
                    f'fill="{col}" stroke="var(--svg-bg, #FFFFFF)" stroke-width="3.5" paint-order="stroke">'
                    f"{_format_svg_label_tspans(lbl)}</text>"
                )
        parts.extend(area_labels_svg)
        parts.append("</g>")

    # Layer 3: Projection lines from equilibrium/key points (drawn below curves so dots pop cleanly)
    points = [p for p in (graph_spec.get("points") or []) if isinstance(p, dict)]
    proj_parts: list[str] = []
    for pt in points:
        if not bool(pt.get("project", True)):
            continue
        fx, fy = _finite_float(pt.get("x")), _finite_float(pt.get("y"))
        if fx is None or fy is None:
            continue
        sx, sy = tx(fx), ty(fy)
        if not (pad_left - 2 <= sx <= pad_left + plot_w + 2 and pad_top - 2 <= sy <= pad_top + plot_h + 2):
            continue
        proj_parts.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{sx:.1f}" y2="{x_axis_y:.1f}" '
            f'stroke="var(--svg-proj, #64748B)" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )
        proj_parts.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{y_axis_x:.1f}" y2="{sy:.1f}" '
            f'stroke="var(--svg-proj, #64748B)" stroke-width="1.2" stroke-dasharray="4,3"/>'
        )
    if proj_parts:
        parts.append('<g class="econ-projections">' + "".join(proj_parts) + "</g>")

    # Layer 4: Curves (clipped strictly to plot area) + curve labels with collision avoidance
    curves = [c for c in (graph_spec.get("curves") or []) if isinstance(c, dict)]
    placed_labels: list[tuple[float, float]] = []
    curve_paths_svg: list[str] = []
    curve_labels_svg: list[str] = []

    for idx, curve in enumerate(curves):
        kind = str(curve.get("kind") or curve.get("type") or "").strip().lower()
        col = _safe_color(curve.get("color"), _DEFAULT_CURVE_COLORS[idx % len(_DEFAULT_CURVE_COLORS)])
        dashed = bool(curve.get("dashed", False))
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        stroke_w = "2.4"

        segments = _sample_curve_segments(curve, x_range, y_range)
        if not segments:
            continue

        for seg in segments:
            spts = [(tx(px), ty(py)) for px, py in seg]
            if kind == "points" and len(spts) >= 3:
                d_attr = _catmull_rom_svg_path(spts)
            else:
                d_attr = "M " + " L ".join(f"{sx:.2f} {sy:.2f}" for sx, sy in spts)
            curve_paths_svg.append(
                f'<path d="{d_attr}" fill="none" stroke="{col}" stroke-width="{stroke_w}" '
                f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
            )

        lbl = str(curve.get("label") or "").strip()
        if lbl:
            anchor = _pick_curve_label_anchor(segments, x_range, y_range)
            if anchor is not None:
                lx = tx(anchor[0]) + 6.0
                ly = ty(anchor[1])
                if kind == "vertical":
                    lx = tx(anchor[0])
                    ly = pad_top + 14.0
                elif kind == "horizontal":
                    lx = pad_left + plot_w + 5.0
                    ly = ty(anchor[1]) + 4.0
                # Keep inside SVG right margin cleanly
                lx = max(pad_left + 8.0, min(w - 14.0, lx))
                ly = max(pad_top + 12.0, min(pad_top + plot_h - 6.0, ly))
                text_anchor = "end" if lx > w - 42.0 else ("middle" if kind == "vertical" else "start")

                # Simple collision avoidance against previously placed curve labels
                for _ in range(6):
                    collided = False
                    for ox, oy in placed_labels:
                        if abs(lx - ox) < 48.0 and abs(ly - oy) < 16.0:
                            ly = ly - 17.0 if ly > pad_top + 30.0 else ly + 17.0
                            collided = True
                            break
                    if not collided:
                        break
                ly = max(pad_top + 12.0, min(pad_top + plot_h - 6.0, ly))
                placed_labels.append((lx, ly))
                curve_labels_svg.append(
                    f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{text_anchor}" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="12" font-weight="700" '
                    f'fill="{col}" stroke="var(--svg-bg, #FFFFFF)" stroke-width="3.2" paint-order="stroke">'
                    f"{_format_svg_label_tspans(lbl)}</text>"
                )

    if curve_paths_svg:
        parts.append(f'<g class="econ-curves" clip-path="url(#{clip_id})">' + "".join(curve_paths_svg) + "</g>")

    # Layer 5: Crisp X / Y Axes with Arrowheads & Axis Titles
    parts.append('<g class="econ-axes">')
    # Y-axis (bottom -> slightly above top)
    parts.append(
        f'<line x1="{y_axis_x:.1f}" y1="{pad_top + plot_h + 2:.1f}" '
        f'x2="{y_axis_x:.1f}" y2="{pad_top - 10:.1f}" '
        f'stroke="var(--svg-axis, #1E293B)" stroke-width="1.8" marker-end="url(#{axis_arrow_id})"/>'
    )
    # X-axis (left -> slightly past right)
    parts.append(
        f'<line x1="{pad_left - 2:.1f}" y1="{x_axis_y:.1f}" '
        f'x2="{pad_left + plot_w + 12:.1f}" y2="{x_axis_y:.1f}" '
        f'stroke="var(--svg-axis, #1E293B)" stroke-width="1.8" marker-end="url(#{axis_arrow_id})"/>'
    )
    # Origin "0" when first-quadrant origin is on boundary
    if abs(xmin) < 1e-6 and abs(ymin) < 1e-6:
        parts.append(
            f'<text x="{pad_left - 8:.1f}" y="{x_axis_y + 16:.1f}" text-anchor="end" '
            f'font-family="Segoe UI, sans-serif" font-size="11" fill="var(--svg-muted, #64748B)">0</text>'
        )
    # Y-axis label (clean horizontal above top of Y-axis arrow, textbook style)
    parts.append(
        f'<text x="{max(12.0, y_axis_x - 4.0):.1f}" y="{max(16.0, pad_top - 16.0):.1f}" '
        f'text-anchor="start" font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="12" font-weight="700" '
        f'fill="var(--svg-text, #0F172A)">{_format_svg_label_tspans(y_label)}</text>'
    )
    # X-axis label (centered below X-axis)
    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{h - 12:.1f}" text-anchor="middle" '
        f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="12" font-weight="700" '
        f'fill="var(--svg-text, #0F172A)">{_format_svg_label_tspans(x_label)}</text>'
    )
    parts.append("</g>")

    # Curve labels rendered above axes so nothing hides them
    if curve_labels_svg:
        parts.append('<g class="econ-curve-labels">' + "".join(curve_labels_svg) + "</g>")

    # Layer 6: Shift Arrows
    if shifts:
        shift_parts: list[str] = ['<g class="econ-shifts">']
        for idx, sh in enumerate(shifts):
            p_from = sh.get("from")
            p_to = sh.get("to")
            if not (isinstance(p_from, (list, tuple)) and isinstance(p_to, (list, tuple)) and len(p_from) >= 2 and len(p_to) >= 2):
                continue
            x1, y1 = _finite_float(p_from[0]), _finite_float(p_from[1])
            x2, y2 = _finite_float(p_to[0]), _finite_float(p_to[1])
            if None in (x1, y1, x2, y2):
                continue
            sx1, sy1, sx2, sy2 = tx(x1), ty(y1), tx(x2), ty(y2)
            col = _safe_color(sh.get("color"), "#2563EB")
            mid = shift_marker_ids[idx]
            shift_parts.append(
                f'<line x1="{sx1:.1f}" y1="{sy1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" '
                f'stroke="{col}" stroke-width="2.2" marker-end="url(#{mid})"/>'
            )
            sh_lbl = str(sh.get("label") or "").strip()
            if sh_lbl:
                mx = (sx1 + sx2) / 2.0
                my = (sy1 + sy2) / 2.0 - 9.0
                shift_parts.append(
                    f'<text x="{mx:.1f}" y="{my:.1f}" text-anchor="middle" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="11" font-weight="700" '
                    f'fill="{col}" stroke="var(--svg-bg, #FFFFFF)" stroke-width="3" paint-order="stroke">'
                    f"{_format_svg_label_tspans(sh_lbl)}</text>"
                )
        shift_parts.append("</g>")
        parts.extend(shift_parts)

    # Layer 7: Key / Equilibrium Points + Axis Tick Labels
    if points:
        pt_parts: list[str] = ['<g class="econ-points">']
        placed_x_ticks: list[float] = []
        placed_y_ticks: list[float] = []
        for pt in points:
            fx, fy = _finite_float(pt.get("x")), _finite_float(pt.get("y"))
            if fx is None or fy is None:
                continue
            sx, sy = tx(fx), ty(fy)
            if not (pad_left - 2 <= sx <= pad_left + plot_w + 2 and pad_top - 2 <= sy <= pad_top + plot_h + 2):
                continue
            col = _safe_color(pt.get("color"), "#0F172A")
            pt_parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4.6" fill="{col}" '
                f'stroke="var(--svg-bg, #FFFFFF)" stroke-width="2"/>'
            )
            lbl = str(pt.get("label") or "").strip()
            if lbl:
                lx = sx + 8.0 if sx < pad_left + plot_w - 36.0 else sx - 8.0
                anchor = "start" if sx < pad_left + plot_w - 36.0 else "end"
                ly = sy - 8.0 if sy > pad_top + 22.0 else sy + 16.0
                pt_parts.append(
                    f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="12" font-weight="700" '
                    f'fill="{col}" stroke="var(--svg-bg, #FFFFFF)" stroke-width="3" paint-order="stroke">'
                    f"{_format_svg_label_tspans(lbl)}</text>"
                )
            x_tick = str(pt.get("x_tick") or "").strip()
            if x_tick:
                xt_y = x_axis_y + 16.0
                if any(abs(sx - prev_x) < 26.0 for prev_x in placed_x_ticks):
                    xt_y += 12.0
                placed_x_ticks.append(sx)
                pt_parts.append(
                    f'<line x1="{sx:.1f}" y1="{x_axis_y - 3:.1f}" x2="{sx:.1f}" y2="{x_axis_y + 3:.1f}" '
                    f'stroke="var(--svg-axis, #1E293B)" stroke-width="1.4"/>'
                )
                pt_parts.append(
                    f'<text x="{sx:.1f}" y="{min(h - 24.0, xt_y):.1f}" text-anchor="middle" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="11.5" font-weight="600" '
                    f'fill="var(--svg-text, #0F172A)">{_format_svg_label_tspans(x_tick)}</text>'
                )
            y_tick = str(pt.get("y_tick") or "").strip()
            if y_tick:
                yt_y = sy + 4.0
                if any(abs(yt_y - prev_y) < 13.0 for prev_y in placed_y_ticks):
                    yt_y -= 11.0
                placed_y_ticks.append(yt_y)
                pt_parts.append(
                    f'<line x1="{y_axis_x - 3:.1f}" y1="{sy:.1f}" x2="{y_axis_x + 3:.1f}" y2="{sy:.1f}" '
                    f'stroke="var(--svg-axis, #1E293B)" stroke-width="1.4"/>'
                )
                pt_parts.append(
                    f'<text x="{y_axis_x - 8:.1f}" y="{yt_y:.1f}" text-anchor="end" '
                    f'font-family="Malgun Gothic, Segoe UI, sans-serif" font-size="11.5" font-weight="600" '
                    f'fill="var(--svg-text, #0F172A)">{_format_svg_label_tspans(y_tick)}</text>'
                )
        pt_parts.append("</g>")
        parts.extend(pt_parts)

    parts.append("</svg>")
    return "".join(parts)


# =============================================================================
# 3. Game Theory Strategic-Form Payoff Matrix HTML Renderer
# =============================================================================

def render_payoff_matrix_html(matrix_spec: dict[str, Any]) -> str:
    """
    Render a strategic-form Game Theory payoff matrix table with row/col player
    headers, color-coded `(row_payoff, col_payoff)` values, and Nash highlights.
    """
    if not isinstance(matrix_spec, dict):
        return ""
    rows = [str(r).strip() for r in (matrix_spec.get("rows") or []) if str(r).strip()]
    cols = [str(c).strip() for c in (matrix_spec.get("cols") or []) if str(c).strip()]
    cells = matrix_spec.get("cells") or []
    if not rows or not cols:
        return ""

    title = str(matrix_spec.get("title") or "").strip()
    row_player = str(matrix_spec.get("row_player") or "행 플레이어").strip()
    col_player = str(matrix_spec.get("col_player") or "열 플레이어").strip()

    nash_set: set[tuple[int, int]] = set()
    for pair in matrix_spec.get("nash_cells") or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                nash_set.add((int(pair[0]), int(pair[1])))
            except (TypeError, ValueError):
                continue

    out: list[str] = ['<div class="pm-wrap">']
    if title:
        out.append(f'<div class="pm-title">{_xml_esc(title)}</div>')
    out.append('<table class="pm-table">')
    out.append("<thead>")
    out.append(
        f'<tr><th class="pm-corner" colspan="2" rowspan="2">'
        f'<span class="pm-legend-r">{_xml_esc(row_player)}</span> / '
        f'<span class="pm-legend-c">{_xml_esc(col_player)}</span></th>'
        f'<th class="pm-col-player" colspan="{len(cols)}">{_xml_esc(col_player)}</th></tr>'
    )
    out.append(
        "<tr>"
        + "".join(f'<th class="pm-col-strat">{_xml_esc(c)}</th>' for c in cols)
        + "</tr>"
    )
    out.append("</thead><tbody>")

    for ri, row_name in enumerate(rows):
        out.append("<tr>")
        if ri == 0:
            out.append(
                f'<th class="pm-row-player" rowspan="{len(rows)}">{_xml_esc(row_player)}</th>'
            )
        out.append(f'<th class="pm-row-strat">{_xml_esc(row_name)}</th>')
        row_cells = cells[ri] if ri < len(cells) and isinstance(cells[ri], list) else []
        for ci in range(len(cols)):
            cell = row_cells[ci] if ci < len(row_cells) else ["-", "-"]
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                r_val = str(cell[0])
                c_val = str(cell[1])
            else:
                r_val = str(cell)
                c_val = "-"
            is_nash = (ri, ci) in nash_set
            cls = "pm-cell pm-nash" if is_nash else "pm-cell"
            badge = '<span class="pm-nash-badge">★ Nash</span>' if is_nash else ""
            out.append(
                f'<td class="{cls}">'
                f'<div class="pm-payoff">(<span class="pm-r">{_xml_esc(r_val)}</span>, '
                f'<span class="pm-c">{_xml_esc(c_val)}</span>)</div>'
                f"{badge}</td>"
            )
        out.append("</tr>")

    out.append("</tbody></table></div>")
    return "".join(out)


# =============================================================================
# 4. Complete Economics Study Card HTML Renderer
# =============================================================================

def render_study_card_html(
    spec: dict[str, Any],
    *,
    character_name: str = "",
    timestamp: str = "",
) -> str:
    """Render a full escaped `<article class="study-card">` for the Study Board."""
    if not isinstance(spec, dict):
        return ""
    title = str(spec.get("title") or "학습 핵심 정리").strip()
    summary = str(spec.get("summary") or "").strip()
    equations = spec.get("equations") if isinstance(spec.get("equations"), list) else []
    graph = spec.get("graph") if isinstance(spec.get("graph"), dict) else None
    matrix = spec.get("matrix") if isinstance(spec.get("matrix"), dict) else None

    card_id = f"card_{secrets.token_hex(4)}"
    out: list[str] = [f'<article class="study-card" id="{card_id}">']

    # Header
    meta_bits: list[str] = ['<span class="card-badge">📚 학습 카드</span>']
    if character_name:
        meta_bits.append(f'<span class="card-char">{_xml_esc(character_name)}</span>')
    if timestamp:
        meta_bits.append(f'<span class="card-time">{_xml_esc(timestamp)}</span>')

    out.append('<header class="card-header">')
    out.append('<div class="card-meta">' + "".join(meta_bits) + "</div>")
    if graph is not None:
        out.append(
            f'<button type="button" class="btn-mini" onclick="exportCardSvg(\'{card_id}\')" '
            f'title="이 그래프를 SVG 벡터 파일로 저장">💾 SVG 저장</button>'
        )
    out.append("</header>")

    out.append(f'<h2 class="card-title">{_xml_esc(title)}</h2>')

    if summary:
        summary_html = "<br/>".join(_xml_esc(line) for line in summary.splitlines())
        out.append(f'<p class="card-summary">{summary_html}</p>')

    # Equations section
    if equations:
        out.append('<section class="card-section"><div class="section-label">핵심 수식</div><div class="eq-list">')
        for eq in equations:
            if isinstance(eq, str):
                eq_label, eq_latex, eq_note = "", eq, ""
            elif isinstance(eq, dict):
                eq_label = str(eq.get("label") or "").strip()
                eq_latex = str(eq.get("latex") or "").strip()
                eq_note = str(eq.get("note") or "").strip()
            else:
                continue
            if not eq_latex:
                continue
            mathml = latex_to_mathml(eq_latex, display="block")
            out.append('<div class="eq-item">')
            if eq_label:
                out.append(f'<div class="eq-label">{_xml_esc(eq_label)}</div>')
            out.append(f'<div class="eq-math">{mathml}</div>')
            if eq_note:
                out.append(f'<div class="eq-note">{_xml_esc(eq_note)}</div>')
            out.append("</div>")
        out.append("</div></section>")

    # Graph section
    if graph is not None:
        svg_markup = render_econ_graph_svg(graph)
        out.append('<section class="card-section"><div class="section-label">그래프</div>')
        out.append(f'<div class="graph-box">{svg_markup}</div></section>')

    # Game theory payoff matrix section
    if matrix is not None:
        matrix_html = render_payoff_matrix_html(matrix)
        if matrix_html:
            out.append('<section class="card-section"><div class="section-label">게임이론 보수행렬</div>')
            out.append(matrix_html)
            out.append("</section>")

    out.append("</article>")
    return "".join(out)


# =============================================================================
# 5. Offline Academic HTML Shell (Zero CDN, Strict CSP)
# =============================================================================

def _build_study_board_page_html(token: str, initial_cards_html: list[str]) -> str:
    tok_js = json.dumps(token)
    cards_joined = "\n".join(reversed(initial_cards_html))
    empty_style = ' style="display:none"' if initial_cards_html else ""

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>📚 학습 보드 · Blue Archive AI Companion</title>
<style>
:root {{
  --bg: #F1F5F9;
  --surface: #FFFFFF;
  --surface-alt: #F8FAFC;
  --border: #CBD5E1;
  --border-soft: #E2E8F0;
  --text: #0F172A;
  --text-muted: #475569;
  --accent: #2563EB;
  --accent-soft: #EFF6FF;
  --accent-text: #1D4ED8;
  --nash-bg: #ECFDF5;
  --nash-border: #10B981;
  --nash-badge: #059669;
  --row-color: #2563EB;
  --col-color: #DC2626;
  --svg-bg: #FFFFFF;
  --svg-plot-bg: #FAFCFF;
  --svg-border: #E2E8F0;
  --svg-grid: #E2E8F0;
  --svg-axis: #1E293B;
  --svg-text: #0F172A;
  --svg-muted: #64748B;
  --svg-proj: #64748B;
  --shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
}}
[data-theme="dark"] {{
  --bg: #0B1120;
  --surface: #131C31;
  --surface-alt: #1A2540;
  --border: #334155;
  --border-soft: #24324D;
  --text: #F1F5F9;
  --text-muted: #94A3B8;
  --accent: #60A5FA;
  --accent-soft: #1E3A5F;
  --accent-text: #93C5FD;
  --nash-bg: #064E3B;
  --nash-border: #34D399;
  --nash-badge: #10B981;
  --row-color: #60A5FA;
  --col-color: #F87171;
  --svg-bg: #131C31;
  --svg-plot-bg: #0F172A;
  --svg-border: #334155;
  --svg-grid: #24324D;
  --svg-axis: #E2E8F0;
  --svg-text: #F8FAFC;
  --svg-muted: #94A3B8;
  --svg-proj: #94A3B8;
  --shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
}}
* {{ box-sizing: border-box; }}
html {{
  scroll-behavior: smooth;
  --font-scale: 1;
}}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: "Malgun Gothic", "Segoe UI", system-ui, sans-serif;
  line-height: 1.6;
  font-size: calc(14px * var(--font-scale));
}}
::-webkit-scrollbar {{
  width: 10px;
  height: 10px;
}}
::-webkit-scrollbar-track {{
  background: transparent;
}}
::-webkit-scrollbar-thumb {{
  background: var(--border);
  border-radius: 999px;
  border: 2px solid transparent;
  background-clip: content-box;
}}
::-webkit-scrollbar-thumb:hover {{
  background: var(--text-muted);
  border: 2px solid transparent;
  background-clip: content-box;
}}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px 12px;
  padding: 10px 18px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}}
.brand {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-weight: 800;
  font-size: 15.5px;
}}
.live-pill, .count-pill {{
  font-size: 11.5px;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-text);
}}
.count-pill {{
  background: var(--surface-alt);
  color: var(--text-muted);
  border: 1px solid var(--border-soft);
}}
.live-pill.offline {{
  background: #FEF2F2;
  color: #B91C1C;
}}
.actions {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}}
.search-input {{
  width: 175px;
  max-width: 42vw;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  border-radius: 8px;
  padding: 5px 10px;
  font-family: inherit;
  font-size: 12.5px;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}}
.search-input:focus {{
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-soft);
}}
.btn, .btn-mini {{
  border: 1px solid var(--border);
  background: var(--surface-alt);
  color: var(--text);
  border-radius: 8px;
  padding: 6px 11px;
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}}
.btn:hover, .btn-mini:hover {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.btn-mini {{
  padding: 4px 9px;
  font-size: 11.5px;
}}
.container {{
  max-width: 920px;
  margin: 20px auto 76px;
  padding: 0 18px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}}
.scroll-top-btn {{
  position: fixed;
  right: 20px;
  bottom: 20px;
  z-index: 30;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 999px;
  padding: 8px 14px;
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
  box-shadow: var(--shadow);
  opacity: 0;
  pointer-events: none;
  transform: translateY(8px);
  transition: opacity 0.18s, transform 0.18s, border-color 0.15s;
}}
.scroll-top-btn.visible {{
  opacity: 1;
  pointer-events: auto;
  transform: translateY(0);
}}
.scroll-top-btn:hover {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.filter-empty {{
  background: var(--surface);
  border: 1px dashed var(--border);
  border-radius: 12px;
  padding: 20px;
  text-align: center;
  color: var(--text-muted);
  font-size: 13.5px;
  display: none;
}}
.study-card.is-active {{
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-soft), var(--shadow);
}}
.empty-state {{
  background: var(--surface);
  border: 1.5px dashed var(--border);
  border-radius: 16px;
  padding: 36px 28px;
  text-align: center;
  color: var(--text-muted);
}}
.empty-state h3 {{
  margin: 0 0 8px;
  color: var(--text);
  font-size: 17px;
}}
.empty-chips {{
  margin-top: 14px;
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}}
.empty-chip {{
  font-size: 12px;
  padding: 4px 11px;
  border-radius: 999px;
  background: var(--surface-alt);
  border: 1px solid var(--border-soft);
  color: var(--text);
}}
.study-card {{
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 16px;
  padding: 20px 22px;
  box-shadow: var(--shadow);
  animation: fadeSlide 0.24s ease-out;
}}
@keyframes fadeSlide {{
  from {{ opacity: 0; transform: translateY(-8px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}
.card-header {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 10px;
}}
.card-meta {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}}
.card-badge {{
  font-size: 11.5px;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-text);
}}
.card-char {{
  font-size: 12px;
  font-weight: 700;
  color: var(--text);
}}
.card-time {{
  font-size: 11.5px;
  color: var(--text-muted);
}}
.card-title {{
  margin: 0 0 8px;
  font-size: 19px;
  font-weight: 800;
  letter-spacing: -0.01em;
}}
.card-summary {{
  margin: 0 0 14px;
  padding: 10px 14px;
  background: var(--surface-alt);
  border-left: 3.5px solid var(--accent);
  border-radius: 8px;
  font-size: 13.5px;
  color: var(--text);
}}
.card-section {{
  margin-top: 16px;
}}
.section-label {{
  font-size: 12px;
  font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 8px;
}}
.eq-list {{
  display: flex;
  flex-direction: column;
  gap: 10px;
}}
.eq-item {{
  background: var(--surface-alt);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  padding: 10px 14px;
}}
.eq-label {{
  font-size: 12px;
  font-weight: 700;
  color: var(--accent-text);
  margin-bottom: 4px;
}}
.eq-math {{
  overflow-x: auto;
  padding: 4px 2px;
  font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif;
  font-size: 18px;
}}
.eq-note {{
  margin-top: 4px;
  font-size: 12.5px;
  color: var(--text-muted);
}}
.graph-box {{
  display: flex;
  justify-content: center;
  overflow-x: auto;
  padding: 6px 0;
}}
.econ-svg {{
  max-width: 100%;
  height: auto;
}}
.pm-wrap {{
  overflow-x: auto;
}}
.pm-title {{
  font-size: 13.5px;
  font-weight: 700;
  margin-bottom: 8px;
}}
.pm-table {{
  border-collapse: collapse;
  min-width: 340px;
  width: 100%;
  font-size: 13.5px;
  background: var(--surface);
}}
.pm-table th, .pm-table td {{
  border: 1px solid var(--border);
  padding: 10px 12px;
  text-align: center;
}}
.pm-corner {{
  background: var(--surface-alt);
  font-size: 12px;
  font-weight: 700;
}}
.pm-legend-r {{ color: var(--row-color); }}
.pm-legend-c {{ color: var(--col-color); }}
.pm-col-player, .pm-row-player {{
  background: var(--accent-soft);
  color: var(--accent-text);
  font-weight: 800;
}}
.pm-col-strat, .pm-row-strat {{
  background: var(--surface-alt);
  font-weight: 700;
}}
.pm-cell {{
  font-weight: 600;
}}
.pm-payoff {{
  font-size: 15px;
  font-family: "Segoe UI", sans-serif;
}}
.pm-r {{ color: var(--row-color); font-weight: 700; }}
.pm-c {{ color: var(--col-color); font-weight: 700; }}
.pm-nash {{
  background: var(--nash-bg);
  box-shadow: inset 0 0 0 2px var(--nash-border);
}}
.pm-nash-badge {{
  display: inline-block;
  margin-top: 4px;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  background: var(--nash-badge);
  color: #FFFFFF;
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span>📚 학습 보드</span>
    <span id="live-pill" class="live-pill">● 연결 중…</span>
    <span id="card-count" class="count-pill">0장</span>
  </div>
  <div class="actions">
    <input type="search" class="search-input" id="search-input" placeholder="카드 검색 (/)…" aria-label="학습 카드 검색"/>
    <button type="button" class="btn" id="btn-font-dec" title="글자 작게">A-</button>
    <button type="button" class="btn" id="btn-font-inc" title="글자 크게">A+</button>
    <button type="button" class="btn" id="btn-theme" title="다크/라이트 테마 전환 (T)">🌓 테마</button>
    <button type="button" class="btn" id="btn-clear" title="모든 카드 비우기">🗑️ 모두 지우기</button>
  </div>
</header>
<main class="container">
  <section id="empty-state" class="empty-state"{empty_style}>
    <h3>선생님과 함께 보는 실시간 학습 보드</h3>
    <div>화면 공유를 <strong>📚 공부</strong> 모드로 켜고 문제·그래프·수식을 물어보면<br/>여기에 MathML 수식, 교과서 벡터 그래프, 게임이론 보수행렬이 실시간으로 정리됩니다.</div>
    <div class="empty-chips">
      <span class="empty-chip">∑ 미시경제학 (독점·DWL·무차별곡선)</span>
      <span class="empty-chip">📈 거시경제학 (IS-LM · AD-AS)</span>
      <span class="empty-chip">♟️ 게임이론 (내쉬 균형 보수행렬)</span>
      <span class="empty-chip">🔒 100% 로컬 오프라인 렌더링</span>
    </div>
  </section>
  <div id="filter-empty" class="filter-empty">검색어와 일치하는 학습 카드가 없습니다. (Esc로 검색 초기화)</div>
  <div id="cards-root">{cards_joined}</div>
</main>
<button type="button" id="btn-scroll-top" class="scroll-top-btn" title="맨 위로 이동 (Home)">↑ 맨 위로</button>
<script>
(function() {{
  const TOKEN = {tok_js};
  const cardsRoot = document.getElementById("cards-root");
  const emptyState = document.getElementById("empty-state");
  const filterEmpty = document.getElementById("filter-empty");
  const livePill = document.getElementById("live-pill");
  const cardCount = document.getElementById("card-count");
  const searchInput = document.getElementById("search-input");
  const btnFontDec = document.getElementById("btn-font-dec");
  const btnFontInc = document.getElementById("btn-font-inc");
  const btnTheme = document.getElementById("btn-theme");
  const btnClear = document.getElementById("btn-clear");
  const btnScrollTop = document.getElementById("btn-scroll-top");
  let fontScale = 1.0;
  let activeCardIndex = -1;

  function applyFontScale(next) {{
    fontScale = Math.max(0.85, Math.min(1.35, Math.round(next * 100) / 100));
    document.documentElement.style.setProperty("--font-scale", String(fontScale));
    try {{ localStorage.setItem("econ_board_font_scale", String(fontScale)); }} catch (e) {{}}
  }}

  try {{
    const saved = localStorage.getItem("econ_board_theme");
    if (saved === "dark") document.documentElement.setAttribute("data-theme", "dark");
    const savedScale = parseFloat(localStorage.getItem("econ_board_font_scale") || "1");
    if (Number.isFinite(savedScale)) applyFontScale(savedScale);
  }} catch (e) {{}}

  function getCards() {{
    return Array.prototype.slice.call(cardsRoot.querySelectorAll(".study-card"));
  }}

  function getVisibleCards() {{
    return getCards().filter(function(el) {{ return el.style.display !== "none"; }});
  }}

  function refreshCardState() {{
    const cards = getCards();
    const q = (searchInput.value || "").trim().toLowerCase();
    let visible = 0;
    cards.forEach(function(card) {{
      const match = !q || (card.textContent || "").toLowerCase().indexOf(q) !== -1;
      card.style.display = match ? "" : "none";
      if (match) visible += 1;
    }});
    if (cards.length === 0) {{
      emptyState.style.display = "";
      filterEmpty.style.display = "none";
      cardCount.textContent = "0장";
    }} else {{
      emptyState.style.display = "none";
      filterEmpty.style.display = (visible === 0 && q) ? "block" : "none";
      cardCount.textContent = q ? (visible + " / " + cards.length + "장") : (cards.length + "장");
    }}
  }}

  function toggleTheme() {{
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try {{ localStorage.setItem("econ_board_theme", next); }} catch (e) {{}}
  }}

  btnTheme.addEventListener("click", toggleTheme);
  btnFontDec.addEventListener("click", function() {{ applyFontScale(fontScale - 0.1); }});
  btnFontInc.addEventListener("click", function() {{ applyFontScale(fontScale + 0.1); }});
  searchInput.addEventListener("input", refreshCardState);

  btnClear.addEventListener("click", function() {{
    fetch("/clear?token=" + encodeURIComponent(TOKEN), {{ method: "POST" }}).catch(function() {{}});
    cardsRoot.innerHTML = "";
    searchInput.value = "";
    activeCardIndex = -1;
    refreshCardState();
  }});

  btnScrollTop.addEventListener("click", function() {{
    window.scrollTo({{ top: 0, behavior: "smooth" }});
  }});

  window.addEventListener("scroll", function() {{
    if (window.scrollY > 220) {{
      btnScrollTop.classList.add("visible");
    }} else {{
      btnScrollTop.classList.remove("visible");
    }}
  }}, {{ passive: true }});

  document.addEventListener("keydown", function(ev) {{
    const inInput = document.activeElement === searchInput;
    if (inInput) {{
      if (ev.key === "Escape") {{
        searchInput.value = "";
        searchInput.blur();
        refreshCardState();
      }}
      return;
    }}
    if (ev.key === "/") {{
      ev.preventDefault();
      searchInput.focus();
      return;
    }}
    if (ev.key === "t" || ev.key === "T") {{
      toggleTheme();
      return;
    }}
    if (ev.key === "Home") {{
      window.scrollTo({{ top: 0, behavior: "smooth" }});
      return;
    }}
    if (ev.key === "j" || ev.key === "J" || ev.key === "k" || ev.key === "K") {{
      const vis = getVisibleCards();
      if (!vis.length) return;
      const step = (ev.key === "j" || ev.key === "J") ? 1 : -1;
      activeCardIndex = Math.max(0, Math.min(vis.length - 1, activeCardIndex + step));
      vis.forEach(function(c, i) {{ c.classList.toggle("is-active", i === activeCardIndex); }});
      vis[activeCardIndex].scrollIntoView({{ behavior: "smooth", block: "start" }});
    }}
  }});

  window.exportCardSvg = function(cardId) {{
    const card = document.getElementById(cardId);
    if (!card) return;
    const svg = card.querySelector("svg");
    if (!svg) return;
    const clone = svg.cloneNode(true);
    const serializer = new XMLSerializer();
    const xml = '<?xml version="1.0" encoding="UTF-8"?>\\n' + serializer.serializeToString(clone);
    const blob = new Blob([xml], {{ type: "image/svg+xml;charset=utf-8" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = cardId + ".svg";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function() {{ URL.revokeObjectURL(url); }}, 1500);
  }};

  function connectSSE() {{
    const es = new EventSource("/events?token=" + encodeURIComponent(TOKEN));
    es.onopen = function() {{
      livePill.textContent = "● 실시간 연결됨";
      livePill.classList.remove("offline");
    }};
    es.onerror = function() {{
      livePill.textContent = "○ 재연결 중…";
      livePill.classList.add("offline");
    }};
    es.addEventListener("card", function(ev) {{
      try {{
        const payload = JSON.parse(ev.data);
        if (!payload || !payload.html) return;
        const wrap = document.createElement("div");
        wrap.innerHTML = payload.html;
        const node = wrap.firstElementChild;
        if (node) {{
          cardsRoot.insertBefore(node, cardsRoot.firstChild);
          activeCardIndex = 0;
          refreshCardState();
          window.scrollTo({{ top: 0, behavior: "smooth" }});
        }}
      }} catch (e) {{}}
    }});
    es.addEventListener("clear", function() {{
      cardsRoot.innerHTML = "";
      activeCardIndex = -1;
      refreshCardState();
    }});
  }}
  refreshCardState();
  connectSSE();
}})();
</script>
</body>
</html>"""


# =============================================================================
# 6. Pure-Tkinter Canvas Fallback Viewer (Zero-Browser Emergency Fallback)
# =============================================================================

class _TkStudyBoardFallback:
    """Built-in pure-Tkinter study board viewer used only if Edge/Chrome cannot launch.

    Thread-safety guarantees:
    - If a Tk root already exists and `open()` is called on the main thread, opens a
      `tk.Toplevel(root)` directly on the main thread (never spawns a second `tk.Tk()`).
    - Otherwise (background thread or headless parent), spawns an isolated child Python
      subprocess running `--tk-fallback` so Tcl/Tk stays strictly single-threaded per process.
    """

    def __init__(self, on_log: Callable[[str], None] | None = None) -> None:
        self._on_log = on_log
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._subproc: subprocess.Popen[str] | None = None
        self._subproc_lock = threading.Lock()
        self._toplevel_close_cb: Callable[[], None] | None = None
        self._alive = threading.Event()
        self._stop_req = threading.Event()

    def _log(self, msg: str) -> None:
        if callable(self._on_log):
            try:
                self._on_log(msg)
            except Exception:
                pass

    def is_open(self) -> bool:
        with self._subproc_lock:
            proc = self._subproc
            if proc is not None:
                if proc.poll() is None:
                    return True
                self._subproc = None
                self._alive.clear()
        return self._alive.is_set()

    def _send_subproc_cmd(self, payload: dict[str, Any]) -> bool:
        with self._subproc_lock:
            proc = self._subproc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                return True
            except Exception:
                return False

    def _open_subprocess(self, initial_specs: list[tuple[dict[str, Any], str, str]]) -> bool:
        repo_root = str(Path(__file__).resolve().parents[2])
        cmd = [sys.executable, "-m", "src.screen_vision.study_board", "--tk-fallback"]
        kwargs: dict[str, Any] = {
            "cwd": repo_root,
            "shell": False,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except Exception as exc:
            self._log(f"⚠️ [학습 보드] 기본 Tkinter 뷰어 프로세스 실행 실패: {type(exc).__name__}: {exc}")
            return False

        ready_evt = threading.Event()
        ready_ok = [False]

        def _wait_ready() -> None:
            try:
                if proc.stdout is not None:
                    line = proc.stdout.readline()
                    if line and "READY" in line:
                        ready_ok[0] = True
            except Exception:
                pass
            finally:
                ready_evt.set()

        t_wait = threading.Thread(target=_wait_ready, name="StudyBoardTkReady", daemon=True)
        t_wait.start()
        ready_evt.wait(timeout=3.5)

        if not ready_ok[0] or proc.poll() is not None:
            err_tail = ""
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    err_tail = (proc.stderr.read() or "").strip()[:200]
            except Exception:
                pass
            for st in (proc.stdin, proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass
            suffix = f" ({err_tail})" if err_tail else ""
            self._log(f"⚠️ [학습 보드] 기본 Tkinter 뷰어 초기화에 실패했습니다{suffix}")
            return False

        with self._subproc_lock:
            self._subproc = proc
        self._alive.set()
        for spec, char_name, ts in initial_specs:
            self._send_subproc_cmd(
                {"kind": "card", "spec": spec, "character_name": char_name, "timestamp": ts}
            )
        return True

    def open(self, initial_specs: list[tuple[dict[str, Any], str, str]]) -> bool:
        if self.is_open():
            return True
        self._stop_req.clear()

        has_default_root = False
        default_root: Any = None
        is_main = threading.current_thread() is threading.main_thread()
        try:
            import tkinter as tk

            dr = getattr(tk, "_default_root", None)
            if dr is not None:
                if is_main:
                    try:
                        if dr.winfo_exists():
                            has_default_root = True
                            default_root = dr
                    except Exception:
                        has_default_root = False
                else:
                    has_default_root = True
        except Exception:
            pass

        # 1. Main thread with live Tk root -> attach a safe Toplevel on the main thread (no 2nd Tk())
        if is_main and default_root is not None:
            for spec, char_name, ts in initial_specs:
                self._queue.put(("card", (spec, char_name, ts)))
            try:
                import tkinter as tk

                win = tk.Toplevel(default_root)
                self._attach_tk_window(win, start_mainloop=False)
                return self._alive.is_set()
            except Exception as exc:
                self._log(f"⚠️ [학습 보드] 기본 Tkinter 창 생성 오류: {type(exc).__name__}: {exc}")
                self._alive.clear()
                return False

        # 2. Background thread or no Tk root -> isolated child subprocess (single Tk per OS process)
        if not getattr(sys, "frozen", False) and sys.executable:
            return self._open_subprocess(initial_specs)

        # 3. Frozen executable guard: NEVER create a 2nd tk.Tk() on a background thread
        if has_default_root:
            self._log(
                "⚠️ [학습 보드] 백그라운드에서는 기본 Tkinter 뷰어를 열 수 없습니다. "
                "메인 창의 [📊 보드] 버튼을 눌러 열어 주세요."
            )
            return False

        for spec, char_name, ts in initial_specs:
            self._queue.put(("card", (spec, char_name, ts)))
        self._thread = threading.Thread(
            target=self._run_tk_loop,
            name="EconStudyBoardTkFallback",
            daemon=True,
        )
        self._thread.start()
        return self._alive.wait(timeout=3.0)

    def push_card(self, spec: dict[str, Any], character_name: str, timestamp: str) -> None:
        if not self.is_open():
            return
        if self._subproc is not None:
            self._send_subproc_cmd(
                {"kind": "card", "spec": spec, "character_name": character_name, "timestamp": timestamp}
            )
            return
        self._queue.put(("card", (spec, character_name, timestamp)))

    def clear(self) -> None:
        if not self.is_open():
            return
        if self._subproc is not None:
            self._send_subproc_cmd({"kind": "clear"})
            return
        self._queue.put(("clear", None))

    def close(self) -> None:
        self._stop_req.set()
        with self._subproc_lock:
            proc = self._subproc
            self._subproc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write('{"kind":"close"}\n')
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass
            for st in (proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass

        close_cb = self._toplevel_close_cb
        if close_cb is not None and threading.current_thread() is threading.main_thread():
            try:
                close_cb()
            except Exception:
                pass
        else:
            self._queue.put(("close", None))
            if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
                self._thread.join(timeout=1.5)
        self._alive.clear()

    def _run_tk_loop(self) -> None:
        import gc

        try:
            import tkinter as tk

            win = tk.Tk()
            self._attach_tk_window(win, start_mainloop=True)
        except Exception as exc:
            self._log(f"⚠️ [학습 보드] 기본 Tkinter 뷰어 루프 오류: {type(exc).__name__}: {exc}")
        finally:
            self._alive.clear()
            # Reclaim thread-owned Tk/Tcl references on THIS thread so Tcl_AsyncDelete never fires cross-thread
            try:
                gc.collect()
            except Exception:
                pass

    def _attach_tk_window(
        self,
        win: Any,
        *,
        start_mainloop: bool,
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk
        except Exception as exc:
            self._log(f"⚠️ [학습 보드] Tkinter 로드 실패: {type(exc).__name__}: {exc}")
            return
        try:
            from src.utils.ui_scroll import (
                ScrollableFrame,
                bind_responsive_wrap,
                fit_window_to_screen,
                make_pinned_footer,
            )
        except Exception:
            ScrollableFrame = None  # type: ignore[assignment]
            bind_responsive_wrap = None  # type: ignore[assignment]
            fit_window_to_screen = None  # type: ignore[assignment]
            make_pinned_footer = None  # type: ignore[assignment]

        try:
            win.title("📚 학습 보드 (기본 뷰어)")
            win.configure(bg="#F1F5F9")

            # Card history stored newest-last; current_idx points to active card
            cards: list[tuple[dict[str, Any], str, str]] = []
            current_idx: list[int] = [-1]
            redraw_job: list[str | None] = [None]
            poll_job: list[str | None] = [None]
            hint_job: list[str | None] = [None]
            closing = [False]

            # === Pinned Top Header ===
            header = tk.Frame(win, bg="#FFFFFF", bd=0, highlightthickness=1, highlightbackground="#CBD5E1")
            header.pack(side="top", fill="x")

            hdr_inner = tk.Frame(header, bg="#FFFFFF", padx=12, pady=8)
            hdr_inner.pack(fill="x")

            nav_right = tk.Frame(hdr_inner, bg="#FFFFFF")
            nav_right.pack(side="right", padx=(8, 0))

            tk.Label(
                hdr_inner,
                text="📚 학습 보드",
                bg="#FFFFFF",
                fg="#0F172A",
                font=("Malgun Gothic", 11, "bold"),
            ).pack(side="left")

            counter_lbl = tk.Label(
                hdr_inner,
                text="0 / 0",
                bg="#EFF6FF",
                fg="#1D4ED8",
                padx=8,
                pady=2,
                font=("Malgun Gothic", 8, "bold"),
            )
            counter_lbl.pack(side="left", padx=(8, 0))

            def _mk_hdr_btn(txt: str, cmd: Callable[[], None], bg: str = "#F1F5F9", fg: str = "#0F172A") -> tk.Button:
                return tk.Button(
                    nav_right,
                    text=txt,
                    command=cmd,
                    bg=bg,
                    fg=fg,
                    activebackground="#DBEAFE",
                    relief="flat",
                    padx=8,
                    pady=3,
                    cursor="hand2",
                    font=("Malgun Gothic", 8, "bold"),
                )

            # === Pinned Bottom Footer (ALWAYS reachable outside scroll area) ===
            if make_pinned_footer is not None:
                footer = make_pinned_footer(win, bg="#E2E8F0", border_color="#CBD5E1", padx=12, pady=(7, 8))
            else:
                footer = tk.Frame(win, bg="#E2E8F0", padx=12, pady=8)
                footer.pack(side="bottom", fill="x")

            def _on_close() -> None:
                if closing[0]:
                    return
                closing[0] = True
                if self._toplevel_close_cb is _on_close:
                    self._toplevel_close_cb = None
                for jref in (poll_job, redraw_job, hint_job):
                    if jref[0] is not None:
                        try:
                            win.after_cancel(jref[0])
                        except Exception:
                            pass
                        jref[0] = None
                self._alive.clear()
                try:
                    if hasattr(win, "_ui_scroll_wheel_router"):
                        delattr(win, "_ui_scroll_wheel_router")
                except Exception:
                    pass
                try:
                    if win.winfo_exists():
                        win.destroy()
                except Exception:
                    pass

            tk.Button(
                footer,
                text="✕ 닫기",
                command=_on_close,
                bg="#334155",
                fg="#FFFFFF",
                activebackground="#1E293B",
                relief="flat",
                padx=12,
                pady=4,
                cursor="hand2",
                font=("Malgun Gothic", 9, "bold"),
            ).pack(side="right", padx=(8, 0))

            default_footer_hint = "←/→ 카드 이동 · PageUp/Dn 스크롤 · Ctrl+C 복사 · Esc 닫기"
            footer_hint_lbl = tk.Label(
                footer,
                text=default_footer_hint,
                bg="#E2E8F0",
                fg="#475569",
                font=("Malgun Gothic", 8),
                anchor="w",
            )
            footer_hint_lbl.pack(side="left", fill="x", expand=True)

            # === Scrollable Main Body ===
            if ScrollableFrame is not None:
                sf = ScrollableFrame(
                    win,
                    bg="#F1F5F9",
                    padx=14,
                    pady=10,
                    bottom_pad=24,
                    yscrollincrement=24,
                    wheel_units=3,
                    enable_keyboard=True,
                )
                sf.pack(fill="both", expand=True)
                body = sf.inner
            else:
                sf = None
                body = tk.Frame(win, bg="#F1F5F9", padx=14, pady=10)
                body.pack(fill="both", expand=True)

            meta_lbl = tk.Label(
                body,
                text="오프라인 학습 카드 대기 중",
                bg="#F1F5F9",
                fg="#475569",
                font=("Malgun Gothic", 8, "bold"),
                anchor="w",
            )
            meta_lbl.pack(fill="x", pady=(0, 2))

            title_lbl = tk.Label(
                body,
                text="공부 중 질문 시 수식·그래프·보수행렬이 여기에 표시됩니다.",
                bg="#F1F5F9",
                fg="#0F172A",
                font=("Malgun Gothic", 13, "bold"),
                anchor="w",
                justify="left",
                wraplength=680,
                pady=4,
            )
            title_lbl.pack(fill="x", pady=(0, 8))
            if bind_responsive_wrap is not None:
                bind_responsive_wrap(title_lbl, pad=32, min_wrap=260, container=body)

            # Notes / Equations / Matrix card with real vertical scrollbar
            notes_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", highlightbackground="#CBD5E1")
            notes_card.pack(fill="x", pady=(0, 12))

            tk.Label(
                notes_card,
                text="핵심 정리 · 수식 · 보수행렬",
                bg="#F8FAFC",
                fg="#475569",
                font=("Malgun Gothic", 8, "bold"),
                anchor="w",
                padx=10,
                pady=4,
            ).pack(fill="x")

            text_wrap = tk.Frame(notes_card, bg="#FFFFFF")
            text_wrap.pack(fill="both", expand=True)

            text_scroll = ttk.Scrollbar(text_wrap, orient="vertical")
            text_scroll.pack(side="right", fill="y")

            text_box = tk.Text(
                text_wrap,
                height=11,
                bg="#FFFFFF",
                fg="#0F172A",
                font=("Malgun Gothic", 10),
                wrap="word",
                relief="flat",
                bd=0,
                padx=10,
                pady=8,
                yscrollcommand=text_scroll.set,
            )
            text_box.pack(side="left", fill="both", expand=True)
            text_scroll.configure(command=text_box.yview)
            text_box.configure(state="disabled")

            # Graph card (shown whenever active card has a graph; redraws cleanly on resize)
            graph_card = tk.Frame(body, bg="#FFFFFF", bd=1, relief="solid", highlightbackground="#CBD5E1")
            graph_card.pack(fill="x", pady=(0, 8))

            graph_hdr_lbl = tk.Label(
                graph_card,
                text="그래프",
                bg="#F8FAFC",
                fg="#475569",
                font=("Malgun Gothic", 8, "bold"),
                anchor="w",
                padx=10,
                pady=4,
            )
            graph_hdr_lbl.pack(fill="x")

            canvas = tk.Canvas(
                graph_card,
                height=360,
                bg="#FFFFFF",
                highlightthickness=0,
                bd=0,
            )
            canvas.pack(fill="x", expand=True, padx=6, pady=6)

            def _format_card_lines(spec: dict[str, Any]) -> list[str]:
                lines: list[str] = []
                summary = str(spec.get("summary") or "").strip()
                if summary:
                    lines.append(summary)
                    lines.append("")
                for eq in spec.get("equations") or []:
                    if isinstance(eq, dict) and eq.get("latex"):
                        lbl = str(eq.get("label") or "").strip()
                        pretty = _latex_to_pretty_text(str(eq.get("latex")))
                        note = str(eq.get("note") or "").strip()
                        lines.append(f"• {lbl + ': ' if lbl else ''}{pretty}")
                        if note:
                            lines.append(f"    {note}")
                    elif isinstance(eq, str) and eq.strip():
                        lines.append(f"• {_latex_to_pretty_text(eq)}")
                matrix = spec.get("matrix")
                if isinstance(matrix, dict):
                    raw_rows = matrix.get("rows")
                    raw_cols = matrix.get("cols")
                    if isinstance(raw_rows, (list, tuple)) and isinstance(raw_cols, (list, tuple)) and raw_rows and raw_cols:
                        lines.append("")
                        m_title = str(matrix.get("title") or "").strip()
                        rp = str(matrix.get("row_player") or "행").strip()
                        cp = str(matrix.get("col_player") or "열").strip()
                        lines.append(f"[게임이론] {m_title} ({rp} vs {cp})".strip())
                        nash: set[tuple[int, int]] = set()
                        raw_nash = matrix.get("nash_cells")
                        if isinstance(raw_nash, (list, tuple)):
                            for p in raw_nash:
                                if isinstance(p, (list, tuple)) and len(p) >= 2:
                                    try:
                                        nash.add((int(p[0]), int(p[1])))
                                    except (TypeError, ValueError):
                                        continue
                        raw_cells = matrix.get("cells")
                        cells_list = raw_cells if isinstance(raw_cells, (list, tuple)) else []
                        for ri, rname in enumerate(raw_rows):
                            rc_raw = cells_list[ri] if ri < len(cells_list) else []
                            row_cells = rc_raw if isinstance(rc_raw, (list, tuple)) else []
                            vals = []
                            for ci, cname in enumerate(raw_cols):
                                cell = row_cells[ci] if ci < len(row_cells) else ["-", "-"]
                                if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                                    c_txt = f"({cell[0]}, {cell[1]})"
                                else:
                                    c_txt = f"({cell})"
                                star = " ★Nash" if (ri, ci) in nash else ""
                                vals.append(f"{cname}:{c_txt}{star}")
                            lines.append(f"  {rname} → " + " | ".join(vals))
                return lines

            def _draw_graph(graph: dict[str, Any] | None) -> None:
                canvas.delete("all")
                if not isinstance(graph, dict):
                    return
                cw = max(340, int(canvas.winfo_width() or 680))
                ch = max(260, int(canvas.winfo_height() or 360))
                pl, pr, pt_m, pb = 62.0, 52.0, 36.0, 48.0
                pw, ph = max(80.0, cw - pl - pr), max(80.0, ch - pt_m - pb)
                xr, yr = _infer_ranges(graph)
                tx = lambda x: pl + ((x - xr[0]) / (xr[1] - xr[0])) * pw
                ty = lambda y: pt_m + ph - ((y - yr[0]) / (yr[1] - yr[0])) * ph

                # Plot background & subtle gridlines
                canvas.create_rectangle(pl, pt_m, pl + pw, pt_m + ph, fill="#FAFCFF", outline="#E2E8F0")
                for gi in range(1, 5):
                    gx = pl + pw * (gi / 5.0)
                    gy = pt_m + ph * (gi / 5.0)
                    canvas.create_line(gx, pt_m, gx, pt_m + ph, fill="#E2E8F0", dash=(2, 4))
                    canvas.create_line(pl, gy, pl + pw, gy, fill="#E2E8F0", dash=(2, 4))

                # Shaded areas + centroid labels
                for idx, area in enumerate(graph.get("areas") or []):
                    if not isinstance(area, dict):
                        continue
                    pts_xy: list[tuple[float, float]] = []
                    pts_flat: list[float] = []
                    for p in area.get("points") or []:
                        if isinstance(p, (list, tuple)) and len(p) >= 2:
                            fx, fy = _finite_float(p[0]), _finite_float(p[1])
                            if fx is not None and fy is not None:
                                sx, sy = tx(fx), ty(fy)
                                pts_xy.append((sx, sy))
                                pts_flat.extend([sx, sy])
                    if len(pts_flat) >= 6:
                        col = _safe_color(area.get("color"), _DEFAULT_CURVE_COLORS[idx % len(_DEFAULT_CURVE_COLORS)])
                        canvas.create_polygon(*pts_flat, fill=col, stipple="gray25", outline=col)
                        lbl = str(area.get("label") or "").strip()
                        if lbl:
                            cx, cy = _polygon_centroid(pts_xy)
                            cx = max(pl + 16, min(pl + pw - 16, cx))
                            cy = max(pt_m + 14, min(pt_m + ph - 12, cy))
                            canvas.create_text(cx, cy, text=lbl, fill=col, font=("Malgun Gothic", 9, "bold"))

                # Axes
                canvas.create_line(pl, pt_m + ph, pl, pt_m - 8, arrow="last", width=2, fill="#1E293B")
                canvas.create_line(pl, pt_m + ph, pl + pw + 10, pt_m + ph, arrow="last", width=2, fill="#1E293B")
                canvas.create_text(pl - 2, pt_m - 18, text=str(graph.get("y_label") or "P"), anchor="w", fill="#0F172A", font=("Malgun Gothic", 9, "bold"))
                canvas.create_text(pl + pw / 2, ch - 12, text=str(graph.get("x_label") or "Q"), fill="#0F172A", font=("Malgun Gothic", 9, "bold"))

                # Curves
                for idx, curve in enumerate(graph.get("curves") or []):
                    if not isinstance(curve, dict):
                        continue
                    col = _safe_color(curve.get("color"), _DEFAULT_CURVE_COLORS[idx % len(_DEFAULT_CURVE_COLORS)])
                    dash = (5, 3) if curve.get("dashed") else None
                    segs = _sample_curve_segments(curve, xr, yr)
                    for seg in segs:
                        coords: list[float] = []
                        for px, py in seg:
                            coords.extend([tx(px), ty(py)])
                        if len(coords) >= 4:
                            canvas.create_line(*coords, fill=col, width=2.2, dash=dash, smooth=(curve.get("kind") == "points"))
                    lbl = str(curve.get("label") or "").strip()
                    anc = _pick_curve_label_anchor(segs, xr, yr)
                    if lbl and anc is not None:
                        lx = min(cw - 14, max(pl + 8, tx(anc[0]) + 6))
                        ly = min(pt_m + ph - 8, max(pt_m + 12, ty(anc[1])))
                        anc_mode = "e" if lx > cw - 42 else "w"
                        canvas.create_text(lx, ly, text=lbl, fill=col, anchor=anc_mode, font=("Malgun Gothic", 9, "bold"))

                # Shift arrows
                for sh in graph.get("shifts") or []:
                    if not isinstance(sh, dict):
                        continue
                    pf, pt = sh.get("from"), sh.get("to")
                    if not (isinstance(pf, (list, tuple)) and isinstance(pt, (list, tuple)) and len(pf) >= 2 and len(pt) >= 2):
                        continue
                    x1, y1 = _finite_float(pf[0]), _finite_float(pf[1])
                    x2, y2 = _finite_float(pt[0]), _finite_float(pt[1])
                    if None in (x1, y1, x2, y2):
                        continue
                    col = _safe_color(sh.get("color"), "#2563EB")
                    sx1, sy1, sx2, sy2 = tx(x1), ty(y1), tx(x2), ty(y2)
                    canvas.create_line(sx1, sy1, sx2, sy2, arrow="last", width=2.2, fill=col)
                    sh_lbl = str(sh.get("label") or "").strip()
                    if sh_lbl:
                        canvas.create_text((sx1 + sx2) / 2, (sy1 + sy2) / 2 - 10, text=sh_lbl, fill=col, font=("Malgun Gothic", 8, "bold"))

                # Key points, projections & axis ticks
                for p in graph.get("points") or []:
                    if not isinstance(p, dict):
                        continue
                    fx, fy = _finite_float(p.get("x")), _finite_float(p.get("y"))
                    if fx is None or fy is None:
                        continue
                    sx, sy = tx(fx), ty(fy)
                    if not (pl - 2 <= sx <= pl + pw + 2 and pt_m - 2 <= sy <= pt_m + ph + 2):
                        continue
                    if bool(p.get("project", True)):
                        canvas.create_line(sx, sy, sx, pt_m + ph, dash=(3, 3), fill="#64748B")
                        canvas.create_line(sx, sy, pl, sy, dash=(3, 3), fill="#64748B")
                    col = _safe_color(p.get("color"), "#0F172A")
                    canvas.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, fill=col, outline="#FFFFFF", width=1.5)
                    if p.get("label"):
                        canvas.create_text(sx + 8, sy - 8, text=str(p["label"]), fill=col, anchor="w", font=("Malgun Gothic", 9, "bold"))
                    x_tick = str(p.get("x_tick") or "").strip()
                    if x_tick:
                        canvas.create_line(sx, pt_m + ph - 3, sx, pt_m + ph + 3, fill="#1E293B")
                        canvas.create_text(sx, pt_m + ph + 13, text=x_tick, fill="#0F172A", font=("Malgun Gothic", 8, "bold"))
                    y_tick = str(p.get("y_tick") or "").strip()
                    if y_tick:
                        canvas.create_line(pl - 3, sy, pl + 3, sy, fill="#1E293B")
                        canvas.create_text(pl - 7, sy, text=y_tick, anchor="e", fill="#0F172A", font=("Malgun Gothic", 8, "bold"))

            def _update_nav_buttons() -> None:
                n = len(cards)
                if n == 0 or current_idx[0] < 0:
                    counter_lbl.configure(text="0 / 0")
                    btn_prev.configure(state="disabled")
                    btn_next.configure(state="disabled")
                    return
                idx = max(0, min(n - 1, current_idx[0]))
                counter_lbl.configure(text=f"{idx + 1} / {n}")
                btn_prev.configure(state="normal" if idx > 0 else "disabled")
                btn_next.configure(state="normal" if idx < n - 1 else "disabled")

            def _render_active_card(*, reset_scroll: bool = True) -> None:
                _update_nav_buttons()
                if not cards or current_idx[0] < 0 or current_idx[0] >= len(cards):
                    meta_lbl.configure(text="오프라인 학습 카드 대기 중")
                    title_lbl.configure(text="보드가 비어 있습니다.")
                    text_box.configure(state="normal")
                    text_box.delete("1.0", "end")
                    text_box.configure(state="disabled")
                    graph_card.pack_forget()
                    canvas.delete("all")
                    if sf is not None:
                        sf.refresh_scrollregion(defer=True)
                    return

                spec, char_name, ts = cards[current_idx[0]]
                title = str(spec.get("title") or "학습 핵심 정리")
                meta_parts = [p for p in (char_name, ts) if p]
                meta_lbl.configure(text=" · ".join(meta_parts) if meta_parts else "학습 카드")
                title_lbl.configure(text=title)

                lines = _format_card_lines(spec)
                text_box.configure(state="normal")
                text_box.delete("1.0", "end")
                text_box.insert("1.0", "\n".join(lines) if lines else "(요약/수식 없음)")
                est_rows = max(5, min(14, len(lines) + 2))
                text_box.configure(height=est_rows, state="disabled")

                graph = spec.get("graph")
                if isinstance(graph, dict):
                    g_title = str(graph.get("title") or "").strip()
                    graph_hdr_lbl.configure(text=f"그래프 — {g_title}" if g_title else "그래프")
                    if not graph_card.winfo_manager():
                        graph_card.pack(fill="x", pady=(0, 8))
                    win.update_idletasks()
                    _draw_graph(graph)
                else:
                    if graph_card.winfo_manager():
                        graph_card.pack_forget()
                    canvas.delete("all")

                if sf is not None:
                    sf.refresh_scrollregion(defer=False)
                    if reset_scroll:
                        sf.scroll_to_top()

            def _step_card(delta: int) -> None:
                if not cards:
                    return
                nxt = max(0, min(len(cards) - 1, current_idx[0] + int(delta)))
                if nxt != current_idx[0]:
                    current_idx[0] = nxt
                    _render_active_card(reset_scroll=True)

            def _copy_active_card() -> None:
                if not cards or current_idx[0] < 0 or current_idx[0] >= len(cards):
                    return
                spec, char_name, ts = cards[current_idx[0]]
                title = str(spec.get("title") or "학습 핵심 정리")
                lines = [f"[{char_name} · {ts}] {title}" if char_name else title, ""] + _format_card_lines(spec)
                try:
                    win.clipboard_clear()
                    win.clipboard_append("\n".join(lines))
                    footer_hint_lbl.configure(text="📋 현재 학습 카드 내용을 클립보드에 복사했습니다")
                    if hint_job[0] is not None:
                        try:
                            win.after_cancel(hint_job[0])
                        except Exception:
                            pass
                    def _restore_hint() -> None:
                        hint_job[0] = None
                        if not closing[0]:
                            try:
                                footer_hint_lbl.configure(text=default_footer_hint)
                            except Exception:
                                pass
                    hint_job[0] = win.after(2200, _restore_hint)
                except Exception:
                    pass

            def _clear_local_cards() -> None:
                cards.clear()
                current_idx[0] = -1
                _render_active_card(reset_scroll=True)

            btn_prev = _mk_hdr_btn("◀ 이전", lambda: _step_card(-1))
            btn_prev.pack(side="left", padx=2)
            btn_next = _mk_hdr_btn("다음 ▶", lambda: _step_card(1))
            btn_next.pack(side="left", padx=2)
            _mk_hdr_btn("📋 복사", _copy_active_card).pack(side="left", padx=(6, 2))
            _mk_hdr_btn("🗑️ 비우기", _clear_local_cards).pack(side="left", padx=2)

            def _on_canvas_resize(_event: Any = None) -> None:
                if closing[0]:
                    return
                if redraw_job[0] is not None:
                    try:
                        win.after_cancel(redraw_job[0])
                    except Exception:
                        pass
                def _do_redraw() -> None:
                    redraw_job[0] = None
                    if not closing[0] and cards and 0 <= current_idx[0] < len(cards):
                        _draw_graph(cards[current_idx[0]][0].get("graph"))
                try:
                    redraw_job[0] = win.after(45, _do_redraw)
                except Exception:
                    redraw_job[0] = None

            canvas.bind("<Configure>", _on_canvas_resize, add="+")

            def _on_ctrl_c(_event: Any = None) -> str | None:
                try:
                    if text_box.tag_ranges("sel"):
                        return None  # Let native Text selection copy proceed
                except Exception:
                    pass
                _copy_active_card()
                return "break"

            win.bind("<Left>", lambda _e: _step_card(-1))
            win.bind("<Right>", lambda _e: _step_card(1))
            win.bind("<Control-c>", _on_ctrl_c)
            win.bind("<Control-C>", _on_ctrl_c)
            win.bind("<Escape>", lambda _e: _on_close())

            if fit_window_to_screen is not None:
                fit_window_to_screen(win, preferred_w=820, preferred_h=740, min_w=540, min_h=440, max_screen_ratio=0.88)
            else:
                win.geometry("760x660")
                win.minsize(540, 440)

            _update_nav_buttons()

            def _poll() -> None:
                poll_job[0] = None
                if closing[0] or self._stop_req.is_set():
                    _on_close()
                    return
                updated = False
                try:
                    while True:
                        kind, payload = self._queue.get_nowait()
                        if kind == "close":
                            _on_close()
                            return
                        if kind == "clear":
                            cards.clear()
                            current_idx[0] = -1
                            updated = True
                        elif kind == "card":
                            spec, cname, ts = payload
                            cards.append((spec, cname, ts))
                            if len(cards) > 60:
                                del cards[:-60]
                            current_idx[0] = len(cards) - 1
                            updated = True
                except queue.Empty:
                    pass
                if updated:
                    _render_active_card(reset_scroll=True)
                if not closing[0]:
                    poll_job[0] = win.after(140, _poll)

            def _on_win_destroy(ev: Any) -> None:
                if getattr(ev, "widget", None) is not win:
                    return
                closing[0] = True
                if self._toplevel_close_cb is _on_close:
                    self._toplevel_close_cb = None
                self._alive.clear()

            win.bind("<Destroy>", _on_win_destroy, add="+")
            win.protocol("WM_DELETE_WINDOW", _on_close)
            if not start_mainloop:
                self._toplevel_close_cb = _on_close
            self._alive.set()
            if callable(on_ready):
                try:
                    on_ready()
                except Exception:
                    pass
            poll_job[0] = win.after(80, _poll)
            if start_mainloop:
                win.mainloop()
        except Exception as exc:
            self._log(f"⚠️ [학습 보드] 기본 Tkinter 뷰어 오류: {type(exc).__name__}: {exc}")
            self._alive.clear()
            if win is not None:
                try:
                    if win.winfo_exists():
                        win.destroy()
                except Exception:
                    pass
        finally:
            if start_mainloop:
                self._alive.clear()
                if win is not None:
                    try:
                        if hasattr(win, "_ui_scroll_wheel_router"):
                            delattr(win, "_ui_scroll_wheel_router")
                    except Exception:
                        pass
                    try:
                        if win.winfo_exists():
                            win.destroy()
                    except Exception:
                        pass
                    win = None


# =============================================================================
# 7. Local HTTP + SSE Economics Study Board Controller
# =============================================================================

def _compute_board_browser_window_size(preferred_w: int = 940, preferred_h: int = 820) -> tuple[int, int]:
    """Clamp Study Board browser `--window-size` to usable desktop work area."""
    try:
        from src.utils.ui_scroll import get_work_area

        _wl, _wt, ww, wh = get_work_area(None)
        w = max(640, min(int(preferred_w), int(ww * 0.88)))
        h = max(480, min(int(preferred_h), int(wh * 0.88)))
        return (w, h)
    except Exception:
        return (min(preferred_w, 900), min(preferred_h, 700))


def _find_study_board_browser_exe() -> Path | None:
    """Locate Edge or Chrome safely (resistant to CWD planting)."""
    try:
        from src.controller.gemini_connector import find_system_browser_exe

        found = find_system_browser_exe()
        if found is not None and found.is_file():
            return found
    except Exception:
        pass

    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates = [
        Path(prog_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(prog_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(prog_files) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(prog_x86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    cwd_res = Path.cwd().resolve()
    safe_entries: list[str] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip()
        if not entry or entry in (".", ".."):
            continue
        try:
            if Path(entry).resolve() == cwd_res:
                continue
        except OSError:
            continue
        safe_entries.append(entry)
    sanitized = os.pathsep.join(safe_entries)
    if not sanitized:
        return None
    for name in ("msedge.exe" if os.name == "nt" else "msedge", "chrome.exe" if os.name == "nt" else "chrome"):
        hit = shutil.which(name, path=sanitized)
        if hit:
            p = Path(hit).resolve()
            if p.is_file():
                return p
    return None


def _get_study_board_profile_dir() -> Path:
    try:
        from src.utils.app_paths import get_user_data_dir, harden_user_data_acl

        profile_dir = get_user_data_dir() / "StudyBoardProfile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        harden_user_data_acl(profile_dir)
        return profile_dir
    except Exception:
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) / "VoiceCompanionData" if local_app else Path.home() / "VoiceCompanionData"
        profile_dir = base / "StudyBoardProfile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        return profile_dir


class _StudyBoardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def __init__(self, server_address: tuple[str, int], board: EconomicsStudyBoard) -> None:
        self.board = board
        super().__init__(server_address, _StudyBoardRequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)


class _StudyBoardRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy stderr access logs
        return

    def _send_security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data: blob:;",
        )

    def _check_token(self) -> tuple[bool, str]:
        parsed = urllib.parse.urlsplit(self.path)
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
        provided = (params.get("token") or [""])[0]
        board: EconomicsStudyBoard = self.server.board  # type: ignore[attr-defined]
        if not provided or not hmac.compare_digest(provided, board.token):
            body = b"Forbidden"
            self.send_response(HTTPStatus.FORBIDDEN)
            self._send_security_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass
            return False, parsed.path
        return True, parsed.path

    def do_GET(self) -> None:
        ok, route = self._check_token()
        if not ok:
            return
        board: EconomicsStudyBoard = self.server.board  # type: ignore[attr-defined]

        if route in ("/", "/index.html"):
            page = board._render_index_html().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            try:
                self.wfile.write(page)
            except OSError:
                pass
            return

        if route == "/health":
            payload = json.dumps({"ok": True, "cards": board.card_count}, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except OSError:
                pass
            return

        if route == "/events":
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            client_q = board._register_sse_client()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while not board._closed:
                    try:
                        msg = client_q.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if msg is None:
                        break
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                board._unregister_sse_client(client_q)
            return

        body = b"Not Found"
        self.send_response(HTTPStatus.NOT_FOUND)
        self._send_security_headers()
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def _drain_post_body(self) -> None:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            return
        try:
            cl = int(raw_cl)
        except (TypeError, ValueError):
            self.close_connection = True
            return
        if cl <= 0:
            return
        if cl > 4096:
            self.close_connection = True
            return
        try:
            self.rfile.read(cl)
        except OSError:
            self.close_connection = True

    def do_POST(self) -> None:
        self._drain_post_body()
        ok, route = self._check_token()
        if not ok:
            return
        board: EconomicsStudyBoard = self.server.board  # type: ignore[attr-defined]
        if route == "/clear":
            board.clear()
            payload = b'{"ok":true}'
            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except OSError:
                pass
            return

        body = b"Not Found"
        self.send_response(HTTPStatus.NOT_FOUND)
        self._send_security_headers()
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass


class EconomicsStudyBoard:
    """
    Local-only, token-authenticated HTTP+SSE Economics Study Board window.
    Binds strictly to `127.0.0.1:0` with a random per-session token and renders
    100% offline MathML equations, textbook SVG graphs, and Game Theory matrices.
    """

    _MAX_CARDS = 60

    def __init__(self, on_log: Callable[[str], None] | None = None) -> None:
        self._on_log = on_log
        self._token: str = secrets.token_urlsafe(24)
        self._lock = threading.RLock()
        self._server: _StudyBoardHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._port: int = 0
        self._cards: list[tuple[dict[str, Any], str, str, str]] = []  # (spec, char, ts, html)
        self._sse_clients: list[queue.Queue[str | None]] = []
        self._browser_proc: subprocess.Popen[Any] | None = None
        self._tk_fallback: _TkStudyBoardFallback | None = None
        self._ever_opened: bool = False
        self._closed: bool = False

    def _log(self, msg: str) -> None:
        if callable(self._on_log):
            try:
                self._on_log(msg)
            except Exception:
                pass

    @property
    def token(self) -> str:
        return self._token

    @property
    def port(self) -> int:
        with self._lock:
            return self._port

    @property
    def url(self) -> str:
        with self._lock:
            if not self._port:
                return ""
            return f"http://127.0.0.1:{self._port}/?token={urllib.parse.quote(self._token, safe='')}"

    @property
    def card_count(self) -> int:
        with self._lock:
            return len(self._cards)

    def ensure_server(self) -> tuple[int, str]:
        """Start the local `127.0.0.1:0` HTTP+SSE server idempotently and return `(port, token)`."""
        with self._lock:
            if self._server is not None and self._port > 0 and not self._closed:
                return self._port, self._token
            self._closed = False
            srv = _StudyBoardHTTPServer(("127.0.0.1", 0), self)
            self._server = srv
            self._port = int(srv.server_address[1])
            t = threading.Thread(
                target=srv.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="EconStudyBoardServer",
                daemon=True,
            )
            self._server_thread = t
            t.start()
            self._log(f"📊 [학습 보드] 로컬 서버 시작 (127.0.0.1:{self._port})")
            return self._port, self._token

    def _register_sse_client(self) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            self._sse_clients.append(q)
        return q

    def _unregister_sse_client(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            try:
                self._sse_clients.remove(q)
            except ValueError:
                pass

    def _broadcast_sse(self, event_name: str, data_obj: dict[str, Any]) -> None:
        payload = f"event: {event_name}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
        with self._lock:
            clients = list(self._sse_clients)
        for q in clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def _render_index_html(self) -> str:
        with self._lock:
            cards_html = [entry[3] for entry in self._cards]
        return _build_study_board_page_html(self._token, cards_html)

    def is_open(self) -> bool:
        with self._lock:
            if self._browser_proc is not None and self._browser_proc.poll() is None:
                return True
            if self._tk_fallback is not None and self._tk_fallback.is_open():
                return True
            if self._ever_opened and bool(self._sse_clients):
                return True
            return False

    def open(self) -> bool:
        """Open the Study Board in an isolated Edge/Chrome `--app` window (or Tkinter fallback)."""
        self.ensure_server()
        if self.is_open():
            return True

        target_url = self.url
        browser_exe = _find_study_board_browser_exe()
        if browser_exe is not None:
            try:
                profile_dir = _get_study_board_profile_dir()
                win_w, win_h = _compute_board_browser_window_size(940, 820)
                cmd = [
                    str(browser_exe),
                    f"--app={target_url}",
                    f"--user-data-dir={profile_dir}",
                    f"--window-size={win_w},{win_h}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-extensions",
                    "--disable-sync",
                    "--new-window",
                ]
                proc = subprocess.Popen(
                    cmd,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    self._browser_proc = proc
                    self._ever_opened = True
                self._log("📊 [학습 보드] 오프라인 앱 창을 열었습니다.")
                return True
            except Exception as exc:
                self._log(f"⚠️ [학습 보드] 브라우저 실행 실패({type(exc).__name__}), 기본 뷰어로 전환합니다.")

        # Pure Tkinter fallback when Edge/Chrome is unavailable
        with self._lock:
            if self._tk_fallback is None:
                self._tk_fallback = _TkStudyBoardFallback(on_log=self._on_log)
            initial = [(e[0], e[1], e[2]) for e in self._cards]
            fb = self._tk_fallback
        ok = fb.open(initial)
        if ok:
            with self._lock:
                self._ever_opened = True
            self._log("📊 [학습 보드] 기본 Tkinter 뷰어로 열었습니다.")
        return ok

    def push_visual(
        self,
        spec: dict[str, Any],
        *,
        character_name: str = "",
        auto_open: bool = False,
    ) -> None:
        """Render and push a new Economics Study Card to all connected board views."""
        if not isinstance(spec, dict):
            return
        ts = time.strftime("%H:%M:%S")
        card_html = render_study_card_html(spec, character_name=character_name, timestamp=ts)
        if not card_html:
            return

        with self._lock:
            self._cards.append((dict(spec), str(character_name or ""), ts, card_html))
            if len(self._cards) > self._MAX_CARDS:
                self._cards = self._cards[-self._MAX_CARDS :]
            fb = self._tk_fallback

        self._broadcast_sse("card", {"html": card_html, "timestamp": ts})
        if fb is not None and fb.is_open():
            fb.push_card(spec, str(character_name or ""), ts)

        if auto_open and not self.is_open():
            self.open()

    def clear(self) -> None:
        """Clear all stored cards and notify live connected views."""
        with self._lock:
            self._cards.clear()
            fb = self._tk_fallback
        self._broadcast_sse("clear", {})
        if fb is not None and fb.is_open():
            fb.clear()

    def close(self) -> None:
        """Shut down the local HTTP server, SSE streams, and Study Board window cleanly."""
        with self._lock:
            self._closed = True
            self._ever_opened = False
            clients = list(self._sse_clients)
            self._sse_clients.clear()
            proc = self._browser_proc
            self._browser_proc = None
            fb = self._tk_fallback
            self._tk_fallback = None
            srv = self._server
            self._server = None
            srv_thread = self._server_thread
            self._server_thread = None
            self._port = 0

        for q in clients:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except Exception:
                    pass
            except Exception:
                pass

        if fb is not None:
            try:
                fb.close()
            except Exception:
                pass

        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except Exception:
                pass

        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass

        if srv_thread is not None and srv_thread.is_alive():
            srv_thread.join(timeout=2.0)


def _run_tk_fallback_cli() -> None:
    """Entry point for isolated child subprocess `--tk-fallback` viewer (single Tk on main thread)."""
    import tkinter as tk

    fb = _TkStudyBoardFallback(on_log=lambda m: print(m, file=sys.stderr, flush=True))

    def _stdin_reader() -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue
                kind = str(msg.get("kind") or "")
                if kind == "close":
                    fb._stop_req.set()
                    fb._queue.put(("close", None))
                    break
                if kind == "clear":
                    fb._queue.put(("clear", None))
                elif kind == "card":
                    spec = msg.get("spec")
                    if isinstance(spec, dict):
                        fb._queue.put(
                            (
                                "card",
                                (
                                    spec,
                                    str(msg.get("character_name") or ""),
                                    str(msg.get("timestamp") or ""),
                                ),
                            )
                        )
        except Exception:
            pass
        finally:
            fb._stop_req.set()
            fb._queue.put(("close", None))

    t_in = threading.Thread(target=_stdin_reader, name="StudyBoardTkStdin", daemon=True)
    t_in.start()
    win = tk.Tk()
    fb._attach_tk_window(
        win,
        start_mainloop=True,
        on_ready=lambda: print("READY", flush=True),
    )


if __name__ == "__main__":
    if "--tk-fallback" in sys.argv[1:]:
        _run_tk_fallback_cli()
