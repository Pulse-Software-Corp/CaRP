from __future__ import annotations

import re
import unicodedata
from typing import Final

from carp.scoring.pulse.edit_distance import OTHER, aligned, codes
from carp.scoring.pulse.text.latex import as_text
from carp.scoring.pulse.text.styles import HIGHLIGHT, Written, write_marked
from carp.scoring.pulse.text.tokens import BOX_MARKS, EMPTY, TICKED

LIST_ITEM: Final = "List-item"
_BROKEN_WORD: Final = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-zß-ÿ])")
_UNDERLINED_SPAN: Final = re.compile(r"<span\b[^<>]*underline[^<>]*>(.*?)</span>", re.IGNORECASE | re.DOTALL)
_HIGHLIGHT: Final = re.compile(r"==(?=\S)([^=\n]+?)(?<=\S)==")
_MARK_TAG: Final = re.compile(r"<(/?)mark\b[^<>]*>", re.IGNORECASE)
OPENS: Final = "\ue000"
CLOSES: Final = "\ue001"
END_TO_END: Final = "NW"
_STEP: Final = re.compile(r"(\d+)([=XID])")
PAIRED: Final = "=X"
TEXT_ALONE: Final = "I"
READ_ALONE: Final = "D"
_UNDERSCORE_BOLD: Final = re.compile(r"(?<![\w_])__(?=[^\s_])((?:\\[^\n]|[^_\\\n])+?)(?<=\S)__(?![\w_])")
_UNDERSCORE_ITALIC: Final = re.compile(r"(?<![\w_])_(?=[^\s_])((?:\\[^\n]|[^_\\\n])+?)(?<=\S)_(?![\w_])")
_INLINE_TAGS: Final = re.compile(
    r"</?(?:span|font|small|big|a|mark|code|kbd|tt|abbr|cite|q|label)\b[^<>]*>", re.IGNORECASE
)
_BLOCK_TAGS: Final = re.compile(
    r"</?(?:p|div|li|ul|ol|hr|h[1-6]|blockquote|pre|center|img)\b[^<>]*>", re.IGNORECASE
)
_HEADING_MARK: Final = re.compile(r"^\s*#{1,6}\s+")
_BULLET: Final = re.compile(r"^\s*(?:[-*•·▪◦‣]\s+)")
_CLOSED_NUMBER: Final = re.compile(r"(?m)^\s*(\d{1,3})\)\s+")
_MATH: Final = re.compile(
    r"\$\$(.+?)\$\$|\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\d)|\$([^$\n]*[\\^_{][^$\n]*)\$", re.DOTALL
)
INLINE_PRIME: Final = "^prime"
_LINE_BREAK_TAG: Final = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SCRIPT_TAG: Final = re.compile(
    r"<(sup|sub)(?:\s+[^<>]*)?>((?:[^<]|<(?!/?su[bp]\b))*)</\1\s*>", re.IGNORECASE
)
_SCRIPT_STARS: Final = re.compile(r"\\.|(\*{1,3})[^*\n]+?\1|\*")
_FOOTNOTE_WORD: Final = re.compile(r"(?:<(?:b|i|u|strong|em)>|\*)*[^\W\d_]", re.IGNORECASE)
RAISED: Final[dict[str, str]] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
    "⁼": "=",
    "⁽": "(",
    "⁾": ")",
    "ⁿ": "n",
    "ⁱ": "i",
}
LOWERED: Final[dict[str, str]] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "₊": "+",
    "₋": "-",
    "₌": "=",
    "₍": "(",
    "₎": ")",
    "ₐ": "a",
    "ₑ": "e",
    "ₒ": "o",
    "ₓ": "x",
    "ₕ": "h",
    "ᵢ": "i",
    "ₖ": "k",
    "ₗ": "l",
    "ₘ": "m",
    "ₙ": "n",
    "ₚ": "p",
    "ₛ": "s",
    "ₜ": "t",
}
_MODIFIERS: Final = "ᵃᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
_RAISED_RUN: Final = re.compile(f"[{''.join(RAISED)}{_MODIFIERS}]+")
_LOWERED_RUN: Final = re.compile(f"[{''.join(LOWERED)}]+")
_RAISED_ORDINAL: Final = re.compile(r"(\d)\^(st|nd|rd|th)\b")
_INVISIBLE: Final = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_DOUBLE_QUOTE: Final = re.compile(r"(?<!['‘’])(?:‘‘|’’)(?!['‘’])")
FOLDED: Final[dict[str, str]] = {
    "‘": "'",
    "’": "'",
    "‚": "'",
    "′": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "″": '"',
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",
    "—": "-",
    "−": "-",
    "﹣": "-",
    "－": "-",
    "…": "...",
    "\xa0": " ",
    "\xad": "",
    "☒": "☑",
    "✓": "✓",
    "✔": "✓",
    "□": "☐",
    "▢": "☐",
    "■": "☑",
    "•": "•",
}
_TICKED_BOX: Final = re.compile(r"\[\s*[xX✓]\s*\]")
_EMPTY_BOX: Final = re.compile(r"\[\s{0,3}\]")
_TICK: Final = re.compile(r"[✓✔]|√(?![\dA-Za-z(\[{\\])")
_CURRENCY_GAP: Final = re.compile(r"([$€£¥₹฿])[ \t]+(?=\d)")
_PERCENT_GAP: Final = re.compile(r"(?<=\d)[ \t]+%")
_FLORIN_AMOUNT: Final = re.compile(
    r"""(?<![^\s([{“‘'":;])ƒ[^\S\r\n]*(?:"""
    r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{2})?"
    r"|[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]{2})?"
    r"|[0-9]+(?:[.,][0-9]{2})?"
    r")(?:[.,][^\S\r\n]*[-—–=])?"
    r"""(?=$|\s|[)\]}”’'":;!?]|[.,](?![\w.,=+-]))"""
)
_FLORIN_EXPRESSION: Final = frozenset("=+−-×*·÷/%^_≤≥≠≈±→⇌<>∑∫√\\")
_FLORIN_PROTECTED: Final = re.compile(r"\$|\\[([]|\x60|<(?:code|pre|kbd|tt|math)\b", re.IGNORECASE)

_WRITING_LINE: Final = re.compile(r"_{3,}")
_LEADER_DOTS: Final = re.compile(r"(?:\.\s?){4,}")
NORMAL_FORM: Final = "NFKC"
_MEASURE: Final = re.compile("[℔½]")
_HALF: Final = re.compile(r"(?<!\d)1⁄2(?!\d)")
OPERATORS: Final = frozenset("=+×·≤≥≠≈±→⇌<>")
SCRIPT_MARKS: Final = frozenset("^_")
_WHITESPACE: Final = re.compile(r"\s+")
SIGN: Final = "+"
_SET_APART: Final = re.compile(
    "|".join(
        f"(?<=[^ ]){re.escape(mark)}(?=[^ ])" if mark == SIGN else re.escape(mark)
        for mark in (*sorted(OPERATORS), *BOX_MARKS)
    )
)
_SPACES: Final = re.compile(" {2,}")
_SCRIPT_MARK: Final = f"[{re.escape(''.join(sorted(SCRIPT_MARKS)))}]"
_BESIDE_SCRIPT: Final = re.compile(f"(?<={_SCRIPT_MARK}) | (?={_SCRIPT_MARK})")


def normalize_florin(value: str) -> str:
    if "ƒ" not in value or _FLORIN_PROTECTED.search(value):
        return value
    result = list(value)
    for amount in _FLORIN_AMOUNT.finditer(value):
        left, right = amount.start(), amount.end()
        while left and value[left - 1] in " \t\xa0":
            left -= 1
        while right < len(value) and value[right] in " \t\xa0":
            right += 1
        if (left and value[left - 1] in _FLORIN_EXPRESSION) or (
            right < len(value) and value[right] in _FLORIN_EXPRESSION
        ):
            continue
        result[amount.start()] = "f"
    return "".join(result)


def cleaned(content: str, category: str, *, box: str = "") -> tuple[str, bytes]:
    spelt, styles = _read(content, category, box, marked=False)
    if not (_HIGHLIGHT.search(content) or _MARK_TAG.search(content)):
        return spelt, styles
    return spelt, _highlighted(spelt, styles, _read(content, category, box, marked=True)[0])


def text(content: str, category: str = "Text") -> str:
    return _read(content, category, "", marked=False)[0]


def _read(content: str, category: str, box: str, *, marked: bool) -> tuple[str, bytes]:
    florin = (
        "ƒ" in content
        and category.casefold() not in {"code", "math", "formula", "equation"}
        and not _FLORIN_PROTECTED.search(content)
    )
    if florin:
        content = normalize_florin(content)
    content = _BROKEN_WORD.sub("", content)
    content = _HEADING_MARK.sub("", _markup_off(content, marked))
    if category == LIST_ITEM:
        content = _bullets_off(content)
    if box:
        content = f"{box} {content}"
    if category == LIST_ITEM:
        content = _CLOSED_NUMBER.sub(r"\1. ", content)
    while "<" in content:
        content, count = _SCRIPT_TAG.subn(_script_markup, content)
        if not count:
            break
    written = _written(content)
    value = written.text()
    if florin and "ƒ" in value:
        value = normalize_florin(value)
    if "½" in value or "℔" in value:
        value = _expand_measures(value, written.styles)
    if "⁄" in value:
        value = _HALF.sub("1/2", value)
    if "^" in value:
        for match in reversed(list(_RAISED_ORDINAL.finditer(value))):
            del written.styles[match.end(1)]
        value = _RAISED_ORDINAL.sub(r"\1\2", value)
    return _spaced(value, written.styles)


def _highlighted(spelt: str, styles: bytes, marked: str) -> bytes:
    chars: list[str] = []
    lit: list[bool] = []
    depth = 0
    for char in marked:
        if char in (OPENS, CLOSES):
            depth = depth + 1 if char == OPENS else max(0, depth - 1)
        else:
            chars.append(char)
            lit.append(depth > 0)
    if "".join(chars) != spelt:
        lit = _carried(spelt, "".join(chars), lit)
    marks = zip(styles, lit, spelt, strict=True)
    return bytes(style | (HIGHLIGHT if on and char != " " else 0) for style, on, char in marks)


def _carried(spelt: str, read: str, lit: list[bool]) -> list[bool]:
    numbered = codes(spelt)
    query = "".join(numbered[char] for char in spelt)
    target = "".join(numbered.get(char, OTHER) for char in read)
    path = aligned(query, target, mode=END_TO_END, task="path").cigar
    moved, ours, theirs = [False] * len(spelt), 0, 0
    for count, step in _STEP.findall(path):
        for _ in range(int(count)):
            if step in PAIRED:
                moved[ours] = lit[theirs]
            ours += step != READ_ALONE
            theirs += step != TEXT_ALONE
    return moved


def _markup_off(content: str, marked: bool) -> str:
    highlight = rf"{OPENS}\1{CLOSES}" if marked else r"\1"
    content = _HIGHLIGHT.sub(highlight, _UNDERLINED_SPAN.sub(r"<u>\1</u>", content))
    content = _UNDERSCORE_BOLD.sub(lambda found: _underscore_style(found, "**"), content)
    content = _UNDERSCORE_ITALIC.sub(lambda found: _underscore_style(found, "*"), content)
    if marked:
        content = _MARK_TAG.sub(lambda found: CLOSES if found.group(1) else OPENS, content)
    return _BLOCK_TAGS.sub(" ", _INLINE_TAGS.sub("", content))


def _underscore_style(found: re.Match[str], mark: str) -> str:
    for boundary in (found.start(), found.end() - len(mark)):
        start = boundary
        while start and found.string[start - 1] == "\\":
            start -= 1
        if (boundary - start) % 2:
            return found.group()
    return f"{mark}{found.group(1)}{mark}"


def _bullets_off(content: str) -> str:
    return "\n".join(_BULLET.sub("", line) for line in content.split("\n"))


def _script_markup(found: re.Match[str]) -> str:
    tag, body = found.groups()
    prefix = "^" if tag.lower() == "sup" else "_"
    body = _SCRIPT_STARS.sub(lambda m: r"\*" if m[0] == "*" else m[0], body)
    if prefix == "^" and re.fullmatch(r"(?:\\\*)+", body) and _FOOTNOTE_WORD.match(found.string, found.end()):
        body += " "
    if body.endswith("*") and found.string.startswith("*", found.end()):
        body += "\u200b"
    return prefix + body


def _written(content: str) -> Written:
    written = Written()
    last = 0
    for math in _MATH.finditer(content):
        write_marked(written, content[last : math.start()], _fold)
        latex = math.group(1) or math.group(2) or math.group(3)
        written.write(as_text(latex).replace(INLINE_PRIME, "'"))
        last = math.end()
    write_marked(written, content[last:], _fold)
    return written


def fold_quotes(text: str, *, double: str = '"') -> str:
    if "’’" in text or "‘‘" in text:
        text = _DOUBLE_QUOTE.sub(double, text)
    return text


def _fold(text: str) -> str:
    text = _scripts(_LINE_BREAK_TAG.sub(" ", text))
    text = fold_quotes(_INVISIBLE.sub("", text))
    text = "".join(FOLDED.get(char, char) for char in text)
    text = _TICK.sub(TICKED, _EMPTY_BOX.sub(EMPTY, _TICKED_BOX.sub(TICKED, text)))
    text = _PERCENT_GAP.sub("%", _CURRENCY_GAP.sub(r"\1", text))
    text = _LEADER_DOTS.sub(" ", _WRITING_LINE.sub(" ", text))
    if "½" in text:
        return "½".join(unicodedata.normalize(NORMAL_FORM, piece) for piece in text.split("½"))
    return unicodedata.normalize(NORMAL_FORM, text)


def _expand_measures(text: str, styles: bytearray) -> str:
    pieces = []
    expanded = bytearray()
    last = 0
    for match in _MEASURE.finditer(text):
        i, end = match.span()
        pieces.append(text[last:i])
        expanded.extend(styles[last:i])
        value = "lb"
        if match[0] == "½":
            prefix = " " if i and text[i - 1].isdecimal() else ""
            suffix = " " if text[end : end + 1].isdecimal() or text[end : end + 1] == "½" else ""
            value = prefix + "1/2" + suffix
        pieces.append(value)
        expanded.extend(bytes([styles[i]]) * len(value))
        last = end
    pieces.append(text[last:])
    expanded.extend(styles[last:])
    styles[:] = expanded
    return "".join(pieces)


def _scripts(text: str) -> str:
    def raised(run):
        chars = run.group()
        if not any(char in RAISED for char in chars):
            return chars
        return "^" + "".join(RAISED.get(char) or unicodedata.normalize("NFKC", char) for char in chars)

    text = _RAISED_RUN.sub(raised, text)
    text = _LOWERED_RUN.sub(lambda run: "_" + "".join(LOWERED[char] for char in run.group()), text)
    return text


def _spaced(text: str, styles: bytearray) -> tuple[str, bytes]:
    spaced = _WHITESPACE.sub(" ", text).lstrip(" ")
    spaced = _SPACES.sub(" ", _SET_APART.sub(lambda found: f" {found.group()} ", spaced))
    spaced = _BESIDE_SCRIPT.sub("", spaced).strip(" ")
    kept = iter(bytes(style for char, style in zip(text, styles, strict=True) if not char.isspace()))
    return spaced, bytes(0 if char == " " else next(kept) for char in spaced)
