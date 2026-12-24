from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from carp.scoring.pulse.text.cells import (
    CELL_TAGS,
    ROW_TAG,
    TABLE_TAG,
    compared,
    each_cell_text,
)
from carp.scoring.pulse.text.tokens import Word, words

CELLS_AT_ONCE: Final = 256
_TABLE_OF: Final = "<table><tr>{}</tr></table>"
_TAG: Final = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9-]*)([^<>]*)>")
_ATTRIBUTES: Final = re.compile(
    r"""(?:[\t\n\r\f ]+[^\t\n\r\f "'<>/=]+"""
    r"""(?:[\t\n\r\f ]*=[\t\n\r\f ]*(?:"[^"<>]*"|'[^'<>]*'|[^\t\n\r\f "'<>=`]+))?)*"""
    r"""[\t\n\r\f ]*/?"""
)
_AFTER_END_NAME: Final = re.compile(r"[\t\n\r\f ]*")
_BROKEN_REFERENCE: Final = re.compile(r"&#(?!(?:[0-9]+|[xX][0-9a-fA-F]+)[^0-9a-fA-F])")
_MARKUP: Final = re.compile(r"<[a-zA-Z/!?]")
_OPEN_BRACKET: Final = re.compile("<")
_RAW_TEXT: Final = frozenset(
    {"script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "noscript"}
    | {"plaintext"}
)
_BEFORE, _TABLE, _ROW, _CELL, _AFTER, _IRREGULAR = range(6)
_SECTIONS: Final = ("thead", "tbody", "tfoot")
_STRUCTURE: Final = frozenset({TABLE_TAG, ROW_TAG, *CELL_TAGS, *_SECTIONS})
_NOT_IN_A_CELL: Final = _STRUCTURE
_MOVES: Final = {
    (_BEFORE, False, TABLE_TAG): _TABLE,
    (_TABLE, False, ROW_TAG): _ROW,
    (_TABLE, True, TABLE_TAG): _AFTER,
    **{(_TABLE, closing, name): _TABLE for name in _SECTIONS for closing in (False, True)},
    **{(_ROW, False, name): _CELL for name in CELL_TAGS},
    (_ROW, True, ROW_TAG): _TABLE,
}


class _Irregular(Exception):
    pass


def cell_words(content: str) -> Iterator[Word]:
    for piece in _pieces(content):
        for text in each_cell_text(compared(piece)):
            yield from words(text)


def _pieces(content: str) -> Iterator[str]:
    try:
        for _ in _cells(content):
            pass
    except _Irregular:
        yield content
        return
    held: list[str] = []
    for start, end in _cells(content):
        held.append(content[start:end])
        if len(held) == CELLS_AT_ONCE:
            yield _TABLE_OF.format("".join(held))
            held = []
    if held:
        yield _TABLE_OF.format("".join(held))


def _cells(content: str) -> Iterator[tuple[int, int]]:
    if _BROKEN_REFERENCE.search(content):
        raise _Irregular
    state, cell, start = _BEFORE, "", 0
    for opened in _OPEN_BRACKET.finditer(content):
        found = _tag(content, opened.start())
        if found is None:
            continue
        closing, name, end = found
        if state == _CELL and closing and name == cell:
            yield start, end
            state = _ROW
        elif state == _CELL:
            if name in _NOT_IN_A_CELL:
                raise _Irregular
        else:
            state = _MOVES.get((state, closing, name), _IRREGULAR)
            if state == _IRREGULAR:
                raise _Irregular
            cell, start = name, opened.start()
    if state != _AFTER:
        raise _Irregular


def _tag(content: str, at: int) -> tuple[bool, str, int] | None:
    found = _TAG.match(content, at)
    if found is None:
        if _MARKUP.match(content, at):
            raise _Irregular
        return None
    closing, name, rest = found.group(1) == "/", found.group(2).lower(), found.group(3)
    plain = _AFTER_END_NAME if closing else _ATTRIBUTES
    shut = not closing and rest.rstrip().endswith("/")
    if name in _RAW_TEXT or not plain.fullmatch(rest) or (shut and name in _STRUCTURE):
        raise _Irregular
    return closing, name, found.end()
