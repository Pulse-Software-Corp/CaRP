from __future__ import annotations

import re
from typing import Final

WORDS: Final = "words"
NUMBERS: Final = "numbers"
CHECKBOXES: Final = "checkboxes"
TICKED: Final = "☑"
EMPTY: Final = "☐"
BOX_MARKS: Final = (TICKED, EMPTY)
CJK: Final = (
    "\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
    "\u0e01-\u0e3a\u0e40-\u0e4e"
)
THAI_MARKS: Final = "\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
AFTER_NUMBER: Final = ".,;:!?"
BEFORE_NUMBER: Final = ",;:!?"
_PIECES: Final = re.compile(f"[{CJK}]|[^{CJK}]+")

BESIDE_CHARACTER: Final = re.compile(f"(?<=[{CJK}]) | (?=[{CJK}])")

_ALONE: Final = f"[^\\w {CJK}]*[{CJK}][^\\w {CJK}]*"
LETTER_SPACED: Final = re.compile(f"(?<![^ ]){_ALONE}(?: {_ALONE})+(?![^ ])")

Word = tuple[str, str]


def unlettered(text: str) -> str:
    if " " not in text:
        return text
    return LETTER_SPACED.sub(lambda run: run.group().replace(" ", ""), text)


def closed_up(text: str) -> str:
    return BESIDE_CHARACTER.sub("", text) if " " in text else text


def words(text: str) -> list[Word]:
    return [_owned(piece) for word in text.split() for piece in _PIECES.findall(word)]


def _owned(word: str) -> Word:
    if word in BOX_MARKS:
        return word, CHECKBOXES
    if any(char.isdigit() for char in word):
        return word.rstrip(AFTER_NUMBER).lstrip(BEFORE_NUMBER) or word, NUMBERS
    return word, WORDS
