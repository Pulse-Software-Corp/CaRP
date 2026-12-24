from __future__ import annotations

import re
import unicodedata
from typing import Final

SYNONYMS: Final[dict[str, str]] = {
    r"\geq": r"\ge",
    r"\leq": r"\le",
    r"\neq": r"\ne",
    r"\rightarrow": r"\to",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\ast": "*",
    r"\vert": "|",
    r"\mid": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\widetilde": r"\tilde",
    r"\widehat": r"\hat",
    r"\overline": r"\bar",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\Vert": r"\|",
    r"\colon": ":",
    r"\dots": r"\ldots",
    r"\cdots": r"\ldots",
    r"\lt": "<",
    r"\gt": ">",
    r"\land": r"\wedge",
    r"\lor": r"\vee",
    r"\intercal": r"\top",
    r"\leqslant": r"\le",
    r"\geqslant": r"\ge",
    r"\varepsilon": r"\epsilon",
    r"\varphi": r"\phi",
    r"\vartheta": r"\theta",
    r"\varrho": r"\rho",
    r"\dbinom": r"\binom",
    r"\tbinom": r"\binom",
    r"\longrightarrow": r"\to",
    r"\gets": r"\leftarrow",
    r"\lbrack": "[",
    r"\rbrack": "]",
    r"\langle": r"\langle",
    r"\ne": r"\ne",
    r"\bmod": r"\mod",
    r"\pmod": r"\mod",
    r"\emptyset": r"\varnothing",
}
SPACING: Final = frozenset(
    {
        r"\ ",
        r"\!",
        r"\,",
        r"\:",
        r"\;",
        r"\displaystyle",
        r"\enspace",
        r"\hfill",
        r"\limits",
        r"\nolimits",
        r"\nonumber",
        r"\notag",
        r"\qquad",
        r"\quad",
        r"\scriptstyle",
        r"\textstyle",
        r"\thinspace",
        "~",
    }
)
FONTS: Final = frozenset(
    {
        r"\bf",
        r"\bm",
        r"\boldsymbol",
        r"\hbox",
        r"\it",
        r"\mathbf",
        r"\mathit",
        r"\mathnormal",
        r"\mathrm",
        r"\mathsf",
        r"\mathtt",
        r"\mbox",
        r"\operatorname",
        r"\rm",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textnormal",
        r"\textrm",
        r"\texttt",
    }
)
SIZING: Final = frozenset(
    {
        r"\Big",
        r"\Bigg",
        r"\Bigl",
        r"\Bigr",
        r"\big",
        r"\bigg",
        r"\biggl",
        r"\biggr",
        r"\bigl",
        r"\bigr",
        r"\left",
        r"\middle",
        r"\right",
    }
)
GRID: Final[dict[str, str]] = {
    "matrix": "matrix",
    "pmatrix": "pmatrix",
    "bmatrix": "bmatrix",
    "Bmatrix": "Bmatrix",
    "vmatrix": "vmatrix",
    "Vmatrix": "Vmatrix",
    "smallmatrix": "matrix",
    "array": "matrix",
    "cases": "cases",
    "dcases": "cases",
    "rcases": "rcases",
}
UNICODE: Final[dict[str, str]] = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\epsilon",
    "ϵ": r"\epsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "κ": r"\kappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "µ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\phi",
    "ϕ": r"\phi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Σ": r"\Sigma",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
    "×": r"\times",
    "·": r"\cdot",
    "⋅": r"\cdot",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "±": r"\pm",
    "∓": r"\mp",
    "→": r"\to",
    "←": r"\leftarrow",
    "⇌": r"\rightleftharpoons",
    "∞": r"\infty",
    "∈": r"\in",
    "∉": r"\notin",
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∂": r"\partial",
    "∇": r"\nabla",
    "√": r"\sqrt",
    "−": "-",
    "–": "-",
    "∗": "*",
    "∣": "|",
    "∥": r"\|",
    "ℝ": r"\mathbb R",
    "ℕ": r"\mathbb N",
    "ℤ": r"\mathbb Z",
    "ℂ": r"\mathbb C",
    "ℚ": r"\mathbb Q",
    "…": r"\ldots",
    "⋯": r"\ldots",
    "′": "'",
    "°": r"^\circ",
    "∝": r"\propto",
    "≡": r"\equiv",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "∪": r"\cup",
    "∩": r"\cap",
    "∀": r"\forall",
    "∃": r"\exists",
    "¬": r"\neg",
    "∧": r"\wedge",
    "∨": r"\vee",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
}
FUNCTIONS: Final = frozenset(
    {
        "Pr",
        "arccos",
        "arcsin",
        "arctan",
        "arg",
        "argmax",
        "argmin",
        "cos",
        "cosh",
        "cot",
        "csc",
        "deg",
        "det",
        "dim",
        "exp",
        "gcd",
        "inf",
        "ker",
        "lim",
        "ln",
        "log",
        "max",
        "min",
        "sec",
        "sin",
        "sinh",
        "sup",
        "tan",
        "tanh",
    }
)
ARGUMENTS: Final[dict[str, int]] = {
    r"\frac": 2,
    r"\sqrt": 1,
    r"\root": 2,
    r"\bar": 1,
    r"\hat": 1,
    r"\tilde": 1,
    r"\vec": 1,
    r"\dot": 1,
    r"\ddot": 1,
    r"\binom": 2,
    r"\mathbb": 1,
    r"\mathcal": 1,
    r"\mathfrak": 1,
    r"\underline": 1,
    r"\overset": 2,
    r"\underset": 2,
    r"\stackrel": 2,
    "^": 1,
    "_": 1,
}
SYMBOLS: Final[dict[str, str]] = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Sigma": "Σ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
    r"\times": "×",
    r"\cdot": "·",
    r"\le": "≤",
    r"\ge": "≥",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\pm": "±",
    r"\mp": "∓",
    r"\to": "→",
    r"\leftarrow": "←",
    r"\rightleftharpoons": "⇌",
    r"\infty": "∞",
    r"\in": "∈",
    r"\notin": "∉",
    r"\sum": "∑",
    r"\prod": "∏",
    r"\int": "∫",
    r"\partial": "∂",
    r"\nabla": "∇",
    r"\sqrt": "√",
    r"\|": "‖",
    r"\ldots": "...",
    r"\propto": "∝",
    r"\equiv": "≡",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\forall": "∀",
    r"\exists": "∃",
    r"\neg": "¬",
    r"\wedge": "∧",
    r"\vee": "∨",
    r"\Rightarrow": "⇒",
    r"\Leftrightarrow": "⇔",
    r"\mathbb": "",
    r"\mathcal": "",
    r"\{": "{",
    r"\}": "}",
    r"\%": "%",
    r"\$": "$",
    r"\&": "&",
    r"\_": "_",
    r"\#": "#",
    r"\circ": "°",
}
_OVER: Final = {r"\over": r"\frac", r"\choose": r"\binom"}
PRIME: Final = ("^", "{", r"\prime", "}")
TRAILING: Final = frozenset({".", ",", ";"})
_LINE_BREAK: Final = "\\\\"
_DELIMITERS: Final = re.compile(r"^\s*(\$\$|\\\[|\\\(|\$)|(\$\$|\\\]|\\\)|\$)\s*$")
_LABEL: Final = re.compile(r"\\(?:tag|label)\s*\*?\s*\{[^}]*\}")
_EQUATION_NUMBER: Final = re.compile(
    r"(?:\\qquad|\\quad|\\hfill)(?:\s|\\[,;:!]|\\qquad|\\quad|\\left|\\right)*\(\s*[0-9A-Za-z][0-9A-Za-z.\-]*\s*(?:\\right)?\)\s*$"
)
_OPERATOR_NAME: Final = re.compile(r"\\operatorname\s*\*?\s*\{\s*([A-Za-z]+)\s*\}")
_ROOT_INDEX: Final = re.compile(r"\\sqrt\s*\[([^\]]*)\]")
_ENVIRONMENT: Final = re.compile(r"\\(begin|end)\s*\{\s*([a-zA-Z]+\*?)\s*\}")
_COLUMN_LETTERS: Final = re.compile(r"(\\begin\{matrix\})\s*\{[lcr|\s]*\}")
_TOKEN: Final = re.compile(r"\\begin\{[A-Za-z]+\}|\\end\{[A-Za-z]+\}|\\[A-Za-z]+|\\.|[A-Za-z0-9]|\S")
_LETTER_OR_DIGIT: Final = re.compile(r"[A-Za-z0-9]")
_BEGIN: Final = r"\begin{"
_END: Final = r"\end{"


def lines(latex: str) -> list[list[str]]:
    rows: list[list[str]] = [[]]
    depth = 0
    for token in _TOKEN.findall(_prepared(latex)):
        depth = _grid_depth(depth, token)
        if token == _LINE_BREAK and not depth:
            rows.append([])
        else:
            rows[-1].append(token)
    canonical = [_canonical(row) for row in rows]
    return [row for row in canonical if any(_LETTER_OR_DIGIT.search(token) for token in row)]


def as_text(latex: str) -> str:
    return "".join(_printed_row(row) for row in lines(latex))


def _printed_row(row: list[str]) -> str:
    out = []
    i = 0
    while i < len(row):
        token = row[i]
        if token == r"\tilde" and i + 3 < len(row) and row[i + 1] == "{" and row[i + 3] == "}":
            base = _printed(row[i + 2])
            if len(base) == 1 and base.isalpha():
                out.append(unicodedata.normalize("NFC", base + "\N{COMBINING TILDE}"))
                i += 4
                continue
        out.append(_printed(token))
        i += 1
    return "".join(out)


def strip_delimiters(latex: str) -> str:
    inner = _DELIMITERS.sub("", latex.strip())
    return _DELIMITERS.sub("", inner.strip()).strip()


def _prepared(latex: str) -> str:
    text = "".join(f" {UNICODE[char]} " if char in UNICODE else char for char in strip_delimiters(latex))
    text = _EQUATION_NUMBER.sub(" ", _LABEL.sub(" ", text).strip())
    text = _ROOT_INDEX.sub(r"\\root{\1}", _OPERATOR_NAME.sub(_operator, text))
    return _COLUMN_LETTERS.sub(r"\1", _ENVIRONMENT.sub(_environment, text))


def _operator(found: re.Match[str]) -> str:
    name = found.group(1)
    return f"\\{name} " if name in FUNCTIONS else name


def _environment(found: re.Match[str]) -> str:
    kind = GRID.get(found.group(2))
    return f" \\{found.group(1)}{{{kind}}} " if kind else " "


def _grid_depth(depth: int, token: str) -> int:
    if token.startswith(_BEGIN):
        return depth + 1
    return max(0, depth - 1) if token.startswith(_END) else depth


def _canonical(tokens: list[str]) -> list[str]:
    braced = _brace_arguments(_fold_over(_meaningful(tokens)))
    return _subscript_first(_drop_other_braces(braced))


def _meaningful(tokens: list[str]) -> list[str]:
    kept: list[str] = []
    at = depth = 0
    while at < len(tokens):
        token = SYNONYMS.get(tokens[at], tokens[at])
        at += 1
        depth = _grid_depth(depth, token)
        if token in SIZING:
            at += at < len(tokens) and tokens[at] == "."
        elif token == "'":
            kept += PRIME
        elif not _says_nothing(token, depth):
            kept.append(token)
    while kept and kept[-1] in TRAILING:
        kept.pop()
    return kept


def _says_nothing(token: str, depth: int) -> bool:
    return token in SPACING or token in FONTS or (token in ("&", _LINE_BREAK) and not depth)


def _group_end(tokens: list[str], start: int) -> int:
    if start < len(tokens) and tokens[start] == "{":
        depth = 0
        for at in range(start, len(tokens)):
            depth += (tokens[at] == "{") - (tokens[at] == "}")
            if depth == 0:
                return at + 1
        return len(tokens)
    return min(len(tokens), start + 1)


def _fold_over(tokens: list[str]) -> list[str]:
    folded: list[str] = []
    at = 0
    while at < len(tokens):
        if tokens[at] == "{":
            end = _group_end(tokens, at)
            folded += ["{", *_fold_over(tokens[at + 1 : end - 1]), "}"]
            at = end
        else:
            folded.append(tokens[at])
            at += 1
    depth = 0
    for at, token in enumerate(folded):
        depth += (token == "{") - (token == "}")
        if depth == 0 and token in _OVER:
            return [_OVER[token], "{", *folded[:at], "}", "{", *folded[at + 1 :], "}"]
    return folded


def _brace_arguments(tokens: list[str]) -> list[str]:
    braced: list[str] = []
    at = 0
    while at < len(tokens):
        token = tokens[at]
        braced.append(token)
        at += 1
        for _ in range(ARGUMENTS.get(token, 0)):
            end = _group_end(tokens, at)
            argument = tokens[at:end]
            inner = argument[1:-1] if argument and argument[0] == "{" else argument
            braced += ["{", *_brace_arguments(inner), "}"]
            at = end
    return braced


def _drop_other_braces(tokens: list[str]) -> list[str]:
    kept: list[str] = []
    wanted, opened = [0], []
    for token in tokens:
        if token == "{":
            opened.append(wanted[-1] > 0)
            if opened[-1]:
                wanted[-1] -= 1
                kept.append(token)
            wanted.append(0)
        elif token == "}":
            if opened:
                wanted.pop()
                if opened.pop():
                    kept.append(token)
        else:
            kept.append(token)
            wanted[-1] = ARGUMENTS.get(token, 0)
    return kept


def _subscript_first(tokens: list[str]) -> list[str]:
    ordered: list[str] = []
    at = 0
    while at < len(tokens):
        if tokens[at] == "^":
            raised = _group_end(tokens, at + 1)
            if raised < len(tokens) and tokens[raised] == "_":
                lowered = _group_end(tokens, raised + 1)
                ordered += tokens[raised:lowered] + tokens[at:raised]
                at = lowered
                continue
        ordered.append(tokens[at])
        at += 1
    return ordered


def _printed(token: str) -> str:
    if token in ("{", "}"):
        return ""
    if token in SYMBOLS:
        return SYMBOLS[token]
    return token[1:] if token.startswith("\\") and len(token) > 2 else token
