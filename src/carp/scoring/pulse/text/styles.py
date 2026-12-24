from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

BOLD: Final = 1
ITALIC: Final = 2
UNDERLINE: Final = 4
STRIKETHROUGH: Final = 8
HIGHLIGHT: Final = 16
TAGS: Final = {
    "u": UNDERLINE,
    "ins": UNDERLINE,
    "b": BOLD,
    "strong": BOLD,
    "i": ITALIC,
    "em": ITALIC,
    "s": STRIKETHROUGH,
    "del": STRIKETHROUGH,
    "strike": STRIKETHROUGH,
}
ASTERISKS: Final = {1: ITALIC, 2: BOLD, 3: BOLD | ITALIC}
STRIKE_MARK: Final = "~~"
DROPPED_MARK: Final = "`"
_MARK: Final = re.compile(
    r"(\\[\\*_~`]|\*{1,3}|~~|</?(?:u|b|strong|i|em|s|del|strike|ins)\s*>|`)", re.IGNORECASE
)
_TAG_LETTERS: Final = re.compile(r"[</>\s]")


_OPERAND: Final = r"(?:\d+(?:[.,]\d+)?|[A-Za-z])"
_FACTOR: Final = re.compile(rf"(?:^|[\s(=+*/−-]){_OPERAND}\Z")
_PRODUCT: Final = rf"{_OPERAND}(?:\*{_OPERAND})*"
_MULTIPLIER: Final = re.compile(rf"{_PRODUCT}(?![.,;:]\*)(?=$|[\s),.;:=+/−^⁻⁺-])")
_STYLED_FACTORS: Final = re.compile(_PRODUCT)
_STYLED_MULTIPLIER: Final = re.compile(rf"{_PRODUCT}\*+(?!\w)")


class Written:
    def __init__(self) -> None:
        self._pieces: list[str] = []
        self.styles = bytearray()
        self.open = 0
        self.last = ""

    def write(self, text: str) -> None:
        if text:
            self._pieces.append(text)
            self.styles += bytes((self.open,)) * len(text)
            self.last = text[-1]

    def text(self) -> str:
        return "".join(self._pieces)


def write_marked(written: Written, text: str, fold: Callable[[str], str]) -> None:
    last = 0
    for found in _MARK.finditer(text):
        before = text[last : found.start()]
        mark = found.group(1)
        if mark.startswith("\\"):
            written.write(fold(before))
            written.write(fold(mark[1:]))
            last = found.end()
            continue
        styles = _after_mark(written, mark, before, text[found.end() :])
        if styles is None:
            continue
        written.write(fold(before))
        written.open = styles
        last = found.end()
    written.write(fold(text[last:]))


def _after_mark(written: Written, mark: str, before: str, after: str) -> int | None:
    if mark.startswith("*"):
        return _after_asterisks(written, ASTERISKS[len(mark)], before, after)
    if mark == STRIKE_MARK:
        return written.open ^ STRIKETHROUGH
    if mark == DROPPED_MARK:
        return written.open
    style = TAGS[_TAG_LETTERS.sub("", mark).lower()]
    return written.open & ~style if mark.startswith("</") else written.open | style


def _after_asterisks(written: Written, style: int, before: str, after: str) -> int | None:
    if style == ITALIC:
        if not written.open & ITALIC and _FACTOR.search(before) and _MULTIPLIER.match(after):
            return None
        if (
            written.open & (ITALIC | BOLD)
            and not written.last.isalnum()
            and _STYLED_FACTORS.fullmatch(before)
            and _STYLED_MULTIPLIER.match(after)
        ):
            return None
    opening = bool(after) and not after[0].isspace()
    preceding = before[-1:] or written.last or " "
    closing = not preceding.isspace()
    if not (opening or closing) or (not written.open & style and not opening):
        return None
    if written.open & style == style and closing:
        return written.open & ~style
    return written.open | style
