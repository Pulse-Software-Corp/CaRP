from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from carp.scoring.pulse.geometry import Rectangle, rectangle
from carp.scoring.pulse.interfaces import GradedElement
from carp.scoring.pulse.text.cells import (
    CAPTION,
    element_parts,
    pipe_pieces,
    ticked_cells,
)
from carp.scoring.pulse.text.clean import LIST_ITEM, cleaned
from carp.scoring.pulse.text.tokens import BOX_MARKS, EMPTY, TICKED

TITLE: Final = "Title"
SECTION_HEADER: Final = "Section-header"
TEXT: Final = "Text"
TABLE: Final = "Table"
FORMULA: Final = "Formula"
FIGURE: Final = "Figure"
HEADINGS: Final = (TITLE, SECTION_HEADER)
BODY: Final = (*HEADINGS, TEXT, LIST_ITEM, CAPTION, "Footnote")
FURNITURE: Final = ("Page-header", "Page-footer", "Page-number")
TYPES: Final = {
    TITLE: "heading",
    SECTION_HEADER: "heading",
    TEXT: "text",
    LIST_ITEM: "list",
    CAPTION: "caption",
    "Footnote": "footnote",
    **dict.fromkeys(FURNITURE, "furniture"),
}
APART: Final = (TABLE, FORMULA, FIGURE)
_LEVEL: Final = re.compile(r"\s*(#{1,6})\s")


@dataclass(frozen=True)
class Block:
    index: int
    category: str
    raw: str
    page: int
    box: Rectangle | None
    text: str = ""
    styles: bytes = b""
    level: int = 0
    ticked: str | None = None
    with_marks: int = 0


@dataclass(frozen=True)
class GradedDocument:
    blocks: tuple[Block, ...]


def block(index: int, element: GradedElement) -> Block:
    category = _category(element.category)
    box = rectangle(element.bbox)
    return _block(index, category, element.content or "", element.page, box, element.selected)


def _category(category: str) -> str:
    return category if category in TYPES or category in APART else TEXT


def blocks(element: GradedElement, selected_cells: bytes | None) -> tuple[Block, ...]:
    if element.category != TABLE:
        return _text_blocks(element)
    raw, page = element.content or "", element.page
    captions, tables, rest = element_parts(raw)
    ticked = ticked_cells(raw, selected_cells)
    marked = element_parts(ticked)[1] if ticked != raw else tables
    made = [_block(0, CAPTION, caption, page, None, None) for caption in captions]
    for at, table in enumerate(tables):
        mark = marked[at] if len(marked) == len(tables) else table
        box = rectangle(element.bbox) if at == 0 else None
        made.append(Block(0, TABLE, table, page, box, ticked=None if mark == table else mark))
    if rest:
        made.append(_block(0, TEXT, rest, page, None, None))
    return tuple(made)


def _text_blocks(element: GradedElement) -> tuple[Block, ...]:
    category = _category(element.category)
    pieces = pipe_pieces(element.content or "", category) if category in TYPES else None
    if not pieces:
        return (block(0, element),)
    box, selected = rectangle(element.bbox), element.selected
    made: list[Block] = []
    for piece in pieces:
        if piece.table:
            made.append(Block(0, TABLE, piece.content, element.page, box))
            continue
        made.append(_block(0, category, piece.content, element.page, box, selected))
        selected = None
    return tuple(made)


def _block(
    index: int, category: str, raw: str, page: int, box: Rectangle | None, selected: bool | None
) -> Block:
    if category in APART:
        return Block(index, category, raw, page, box)
    text, styles = cleaned(raw, category)
    if selected is not None and text and not any(mark in text for mark in BOX_MARKS):
        text, styles = cleaned(raw, category, box=TICKED if selected else EMPTY)
    return Block(index, category, raw, page, box, text, styles, _level(raw, category))


def _level(raw: str, category: str) -> int:
    if category not in HEADINGS:
        return 0
    mark = _LEVEL.match(raw)
    return len(mark.group(1)) if mark else int(category == TITLE)
