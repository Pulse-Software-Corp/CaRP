from __future__ import annotations

import html
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from bs4 import BeautifulSoup, PageElement, Tag

from carp.scoring.pulse.elements import FLAGGED_FALSE, FLAGGED_TRUE
from carp.scoring.pulse.text.clean import cleaned, text
from carp.scoring.pulse.text.tokens import BOX_MARKS, CJK, EMPTY, TICKED

PARSER: Final = "html.parser"
CELL_TAGS: Final = ("td", "th")
TABLE_TAG: Final = "table"
ROW_TAG: Final = "tr"
ROW_SPAN: Final = "rowspan"
COLUMN_SPAN: Final = "colspan"
UNSPANNED: Final = 1
_WRAPPERS: Final = re.compile(r"</?(?:p|span|div)[^>]*>")
_WRAP: Final = re.compile(f"(?<=[{CJK}]) | (?=[{CJK}])")
CAPTION_TAG: Final = "caption"
CAPTION: Final = "Caption"
_TABLE_TAGS: Final = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|colgroup|col)\b[^<>]*>", re.I)
_CELL_TAGS: Final = re.compile(r"</?(?:td|th)\b[^<>]*>", re.I)
_PIPE_RULE: Final = re.compile(r"^\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?$")
_PIPE: Final = re.compile(r"(?<!\\)\|")
PIPE: Final = "|"
ESCAPED_PIPE: Final = "\\|"
RUNNING_TEXT: Final = "Text"
_FLAG_MARKS: Final = {FLAGGED_TRUE: TICKED, FLAGGED_FALSE: EMPTY}


def cell(inner: str) -> str:
    return _WRAP.sub("", text(_WRAPPERS.sub(" ", inner)))


def cleaned_table(content: str) -> str:
    soup = BeautifulSoup(content, PARSER)
    for node in soup.find_all(CELL_TAGS):
        if isinstance(node, Tag):
            value = cell(html.unescape(node.decode_contents()))
            node.clear()
            node.append(value)
    table = soup.find(TABLE_TAG)
    return str(table) if table else content


def each_cell_text(table: str) -> Iterator[str]:
    for node in BeautifulSoup(table, PARSER).find_all(CELL_TAGS):
        if isinstance(node, Tag):
            yield node.get_text(" ", strip=True)


def _in_a_cell(node: Tag) -> bool:
    return any(parent.name in CELL_TAGS for parent in node.parents)


def styled_cells(content: str) -> Iterator[tuple[str, bytes]]:
    soup = BeautifulSoup(content, PARSER)
    try:
        table = soup.find(TABLE_TAG)
        found = (table if isinstance(table, Tag) else soup).find_all(CELL_TAGS)
        nodes = [node for node in found if isinstance(node, Tag)]
        for node in (node for node in nodes if not _in_a_cell(node)):
            yield cleaned(html.unescape(node.decode_contents()), RUNNING_TEXT)
    finally:
        _destroyed([soup])


def cell_texts(table: str) -> list[str]:
    return list(each_cell_text(table))


def span(node: Tag, name: str) -> int:
    try:
        return int(str(node.get(name, str(UNSPANNED))).strip().rstrip(">"))
    except ValueError:
        return UNSPANNED


def _blank(node: Tag) -> bool:
    return not node.get_text(strip=True)


def _after_empty_rows(table: str) -> str:
    soup = BeautifulSoup(table, PARSER)
    for row in soup.find_all(ROW_TAG):
        if not isinstance(row, Tag):
            continue
        cells = [node for node in row.find_all(CELL_TAGS) if isinstance(node, Tag)]
        empty = cells and all(_blank(node) for node in cells)
        if empty and not any(span(node, ROW_SPAN) > UNSPANNED for node in cells):
            row.decompose()
            continue
        while len(cells) > 1 and _blank(cells[-1]) and _alone(cells[-1]):
            cells.pop().decompose()
    found = soup.find(TABLE_TAG)
    return str(found) if found else table


def _alone(node: Tag) -> bool:
    return span(node, ROW_SPAN) == UNSPANNED and span(node, COLUMN_SPAN) == UNSPANNED


def compared(content: str) -> str:
    return _after_empty_rows(cleaned_table(content))


def element_parts(content: str) -> tuple[list[str], list[str], str]:
    soup = BeautifulSoup(content, PARSER)
    removed: list[PageElement] = []
    try:
        return _parts(soup, content, removed)
    finally:
        _destroyed([soup, *removed])


def _parts(soup: BeautifulSoup, content: str, removed: list[PageElement]) -> tuple[list[str], list[str], str]:
    if soup.find([TABLE_TAG, *CELL_TAGS]) is None:
        piped = pipe_table(content)
        if piped:
            return [], [piped], ""
    found = [t for t in soup.find_all(TABLE_TAG) if isinstance(t, Tag) and not _inside(t)]
    units: list[Tag] = [*found] or [soup]
    captions = []
    for node in soup.find_all(CAPTION_TAG):
        if isinstance(node, Tag) and node.find_parent(CELL_TAGS) is None:
            removed.append(node.extract())
            captions.append(node.decode_contents())
    captions = [caption for caption in captions if text(caption, CAPTION)]
    tables, remade = [], False
    for unit in units:
        if unit.find(CELL_TAGS) is None:
            inner = _CELL_TAGS.sub(" ", _TABLE_TAGS.sub(" ", unit.decode_contents()))
            if cell(html.unescape(inner)):
                tables.append(f"<table><tr><td>{inner}</td></tr></table>")
                removed += unit.contents
                unit.clear()
                remade = True
                continue
        tables.append(str(unit))
    for node in soup.find_all(CELL_TAGS):
        removed.append(node.extract())
    rest = _TABLE_TAGS.sub(" ", str(soup))
    rest = rest if text(rest) else ""
    if len(tables) == 1 and not captions and not rest and not remade:
        return [], [content], ""
    return captions, tables, rest


def _destroyed(nodes: list[PageElement]) -> None:
    for node in nodes:
        for child in list(node.contents) if isinstance(node, BeautifulSoup) else ():
            child.decompose()
        if not node.decomposed:
            node.decompose()


def _inside(table: Tag) -> bool:
    return table.find_parent(TABLE_TAG) is not None


def pipe_table(content: str) -> str | None:
    lines = [line.strip() for line in content.split("\n") if line.strip()]
    if len(lines) < 2 or not all(line.startswith(PIPE) for line in lines):
        return None
    if not _PIPE_RULE.match(lines[1]):
        return None
    rows = []
    for at, line in enumerate(lines):
        if at != 1:
            closed = len(line) > 1 and line.endswith(PIPE) and not line.endswith(ESCAPED_PIPE)
            body = line[1:-1] if closed else line[1:]
            rows.append([piece.strip().replace(ESCAPED_PIPE, PIPE) for piece in _PIPE.split(body)])
    written = ("<tr>" + "".join(f"<td>{piece}</td>" for piece in row) + "</tr>" for row in rows)
    return "<table>" + "".join(written) + "</table>"


@dataclass(frozen=True)
class Piece:
    content: str
    table: bool = False


def pipe_pieces(content: str, category: str) -> list[Piece] | None:
    lines = content.split("\n")
    pieces: list[Piece] = []
    held: list[str] = []
    at = 0
    while at < len(lines):
        if not lines[at].strip().startswith(PIPE):
            held.append(lines[at])
            at += 1
            continue
        last = _run_end(lines, at)
        table = _as_pipe_table("\n".join(lines[at : last + 1]))
        if table is None:
            held += lines[at : last + 1]
        else:
            pieces += [Piece("\n".join(held)), Piece(table, table=True)]
            held = []
        at = last + 1
    if not pieces:
        return None
    pieces.append(Piece("\n".join(held)))
    return [piece for piece in pieces if piece.table or text(piece.content, category)]


def _run_end(lines: list[str], start: int) -> int:
    last = start
    for at in range(start, len(lines)):
        line = lines[at].strip()
        if line and not line.startswith(PIPE):
            break
        if line:
            last = at
    return last


def _as_pipe_table(content: str) -> str | None:
    piped = pipe_table(content)
    if piped is None:
        return None
    soup = BeautifulSoup(content, PARSER)
    try:
        return piped if soup.find([TABLE_TAG, *CELL_TAGS]) is None else None
    finally:
        _destroyed([soup])


def ticked_cells(content: str, selected: bytes | None) -> str:
    if not selected or not any(selected):
        return content
    soup = BeautifulSoup(content, PARSER)
    try:
        nodes = soup.find_all(CELL_TAGS)
        if len(nodes) != len(selected):
            return content
        for node, flag in zip(nodes, selected, strict=True):
            if flag and isinstance(node, Tag) and not _boxed(node):
                node.insert(0, _FLAG_MARKS[flag] + " ")
        return str(soup)
    finally:
        _destroyed([soup])


def _boxed(node: Tag) -> bool:
    written = cell(html.unescape(node.decode_contents()))
    return any(mark in written for mark in BOX_MARKS)
