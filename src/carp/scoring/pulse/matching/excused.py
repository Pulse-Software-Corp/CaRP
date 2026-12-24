from __future__ import annotations

import tempfile
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from bs4 import BeautifulSoup, Tag

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import FORMULA, TABLE, Block, GradedDocument
from carp.scoring.pulse.matching.search import distance_inside, places_inside
from carp.scoring.pulse.matching.stream import PAGE_WINDOW, Place, Stream
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.text.cells import CELL_TAGS, PARSER, cell
from carp.scoring.pulse.text.clean import text
from carp.scoring.pulse.text.latex import strip_delimiters
from carp.scoring.pulse.text.tokens import closed_up, unlettered

EXCUSE_UNCLAIMED: Final = 0.8
EXCUSE_DIFF: Final = 0.3
EXCUSE_MIN: Final = 8
INLINE_MATH: Final = "$"
SPACE: Final = " "
NO_PAIR: Final = -1
NOT_READ: Final = -1
WHOLE: Final = "q"
ENCODING: Final = "utf-8"
SURROGATES: Final = "surrogatepass"

Excused = Mapping[int, int | None]


@dataclass(frozen=True)
class _Apart:
    text: str
    starts: list[int]
    holders: list[int | None]
    formulas: list[int | None]


def _held_apart(document: GradedDocument, numbers: Sequence[int], page: int) -> _Apart:
    pieces: list[str] = []
    starts: list[int] = []
    holders: list[int | None] = []
    formulas: list[int | None] = []
    length = 0
    for block in document.blocks:
        if abs(block.page - page) > PAGE_WINDOW:
            continue
        holder: int | None
        held_formula: int | None
        if block.category == TABLE:
            parts = _cells_of(block.raw)
            holder, held_formula = numbers[block.index], None
        elif block.category == FORMULA:
            formula = strip_delimiters(block.raw).replace("\n", SPACE)
            parts = [text(INLINE_MATH + formula + INLINE_MATH)]
            holder, held_formula = None, numbers[block.index]
        else:
            continue
        kept = [part for part in parts if part]
        if kept:
            starts.append(length)
            holders.append(holder)
            formulas.append(held_formula)
        for part in kept:
            pieces.append(part)
            length += len(part) + 1
    return _Apart(SPACE.join(pieces), starts, holders, formulas)


def _cells_of(table: str) -> list[str]:
    nodes = BeautifulSoup(table, PARSER).find_all(CELL_TAGS)
    return [cell(node.decode_contents()) for node in nodes if isinstance(node, Tag)]


class Held:
    def __init__(self, document: GradedDocument, numbers: Sequence[int]) -> None:
        self._document = document
        self._numbers = numbers
        self._pages: dict[int, _Apart] = {}

    def excuse(self, block: Block, own: OwnTables, excused: dict[int, int | None]) -> None:
        found = self._found(block)
        if found is None:
            return
        apart, part = found
        table = apart.holders[part]
        if not own.second_copy(block, self, table):
            excused[block.index] = table

    def distance(self, block: Block) -> int:
        return distance_inside(block.text, self._apart(block.page).text)

    def formula_in(self, block: Block) -> int | None:
        found = self._found(block)
        if found is None:
            return None
        apart, part = found
        return apart.formulas[part]

    def _found(self, block: Block) -> tuple[_Apart, int] | None:
        if len(unlettered(block.text)) < EXCUSE_MIN:
            return None
        apart = self._apart(block.page)
        if not apart.text:
            return None
        places = places_inside(block.text, apart.text, EXCUSE_DIFF * len(closed_up(block.text)))
        if not places:
            return None
        first = min(start for start, _ in places)
        return apart, bisect_right(apart.starts, first) - 1

    def _apart(self, page: int) -> _Apart:
        if page not in self._pages:
            self._pages[page] = _held_apart(self._document, self._numbers, page)
        return self._pages[page]


class OwnTables:
    def __init__(
        self,
        document: DocumentOnDisk,
        own: Sequence[int],
        other: Sequence[int],
        links: Iterable[tuple[int, int]],
    ) -> None:
        self._document = document
        self._own = own
        self._other = other
        self._partner = array(WHOLE, [NO_PAIR]) * len(other)
        for theirs, mine in links:
            self._partner[theirs] = mine
        self._texts = tempfile.TemporaryFile()
        self._size = 0
        self._starts = array(WHOLE, [NOT_READ]) * len(own)
        self._lengths = array(WHOLE, [0]) * len(own)
        self._kept: tuple[int, str] | None = None

    def second_copy(self, block: Block, held: Held, found: int | None) -> bool:
        if found is None:
            return False
        mine = self._partner[bisect_left(self._other, found)]
        if mine == NO_PAIR:
            return False
        table = self._text(self._own[mine])
        if not table:
            return False
        edits = distance_inside(block.text, table)
        return 0 <= edits <= EXCUSE_DIFF * len(closed_up(block.text)) and edits <= held.distance(block)

    def _text(self, number: int) -> str:
        if self._kept is None or self._kept[0] != number:
            self._kept = number, self._read(bisect_left(self._own, number))
        return self._kept[1]

    def _read(self, place: int) -> str:
        if self._starts[place] != NOT_READ:
            self._texts.seek(self._starts[place])
            return self._texts.read(self._lengths[place]).decode(ENCODING, SURROGATES)
        parts = _cells_of(self._document.block(self._own[place]).raw)
        text = SPACE.join(part for part in parts if part)
        encoded = text.encode(ENCODING, SURROGATES)
        self._texts.seek(self._size)
        self._texts.write(encoded)
        self._starts[place], self._lengths[place] = self._size, len(encoded)
        self._size += len(encoded)
        return text


@dataclass(frozen=True)
class OwnSides:
    truth: OwnTables
    output: OwnTables


def own_sides(truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> OwnSides:
    return OwnSides(
        OwnTables(truth, pairs.truth, pairs.output, ((o, t) for t, o in pairs.pairs)),
        OwnTables(output, pairs.output, pairs.truth, pairs.pairs),
    )


def _unclaimed(stream: Stream) -> dict[int, int]:
    left: dict[int, int] = {}
    for at, owner in enumerate(stream.owner):
        if stream.free(at) and stream.chars[at] != SPACE:
            left[owner] = left.get(owner, 0) + 1
    return left


def excused_output(
    truth: Held,
    output: GradedDocument,
    streams: Mapping[str, Stream],
    pages: range,
    own: OwnTables,
) -> Excused:
    excused: dict[int, int | None] = {}
    for stream in streams.values():
        left = _unclaimed(stream)
        for index, (start, end) in stream.span.items():
            block = output.blocks[index]
            solid = end - start - stream.chars[start:end].count(SPACE)
            unclaimed = left.get(index, 0) >= EXCUSE_UNCLAIMED * solid
            if block.page in pages and unclaimed:
                truth.excuse(block, own, excused)
    return excused


def excused_truth(
    output: Held, blocks: Iterable[Block], places: Mapping[int, Place], own: OwnTables
) -> Excused:
    excused: dict[int, int | None] = {}
    for block in blocks:
        if block.index not in places:
            output.excuse(block, own, excused)
    return excused
