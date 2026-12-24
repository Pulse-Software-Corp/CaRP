from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import Block, GradedDocument
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.excused import (
    Held,
    OwnSides,
    excused_output,
    excused_truth,
)
from carp.scoring.pulse.matching.laying import AsRead, as_read, lay, record
from carp.scoring.pulse.matching.marks import length
from carp.scoring.pulse.matching.marks_table import MarksTable
from carp.scoring.pulse.matching.place_table import (
    ASSIGNED,
    SECOND_LOOK,
    TAKEN_IN,
    UNDER_BOX,
    PlaceTable,
    place_of,
)
from carp.scoring.pulse.matching.search import opens, second_look, taken_in
from carp.scoring.pulse.matching.stream import STREAMS, Place, Stream, stream_of
from carp.scoring.pulse.matching.window import Offsets, Stop, Window, cores, load
from carp.scoring.pulse.text.tokens import BOX_MARKS, CJK

TRUTH_AROUND: Final = 8
OUTPUT_BEFORE: Final = 7
OUTPUT_AFTER: Final = 8
LOOKS_AHEAD: Final = 6
FINAL_AROUND: Final = 2
_CJK: Final = re.compile(f"[{CJK}]")


@dataclass(frozen=True)
class Laying:
    marks: MarksTable | None
    read: bool


@dataclass(frozen=True)
class _Text:
    truth: GradedDocument
    output: GradedDocument
    output_numbers: Sequence[int]
    blocks: tuple[Block, ...]
    streams: dict[str, Stream]
    origins: dict[str, int]


@dataclass
class _Placed:
    places: dict[int, Place] = field(default_factory=dict)
    by: dict[int, int] = field(default_factory=dict)

    def claim(self, window: Window, by: int, place: Place) -> None:
        stream = window.streams[place.stream]
        stream.claim(max(0, place.start), min(len(stream.chars), place.end), place.holder)
        self.places[place.holder] = place
        self.by[place.holder] = by

    def neighbour(self, blocks: Sequence[Block], name: str) -> Place | None:
        found = (self.places.get(block.index) for block in blocks)
        return next((place for place in found if place is not None and place.stream == name), None)

    def order(self, blocks: Sequence[Block]) -> list[int]:
        kept = [block for block in blocks if block.index in self.by]
        under = [b for b in kept if self.by[b.index] == UNDER_BOX]
        looked = [b for b in kept if self.by[b.index] == SECOND_LOOK]
        return [
            *(b.index for b in sorted(under, key=lambda b: -len(b.text))),
            *(b.index for b in kept if self.by[b.index] == ASSIGNED),
            *(b.index for b in sorted(looked, key=lambda b: STREAMS.index(stream_of(b)))),
        ]


def _claim_again(window: Window, rows: NDArray[np.void], through: int) -> _Placed:
    placed, blocks = _Placed(), window.text_blocks()
    for block in blocks:
        by = int(rows[block.index]["by"])
        if by in (UNDER_BOX, ASSIGNED) or (by == SECOND_LOOK and block.page <= through):
            placed.by[block.index] = by
    for index in placed.order(blocks):
        place = window.local(place_of(rows[index]), index)
        placed.claim(window, placed.by[index], place)
    return placed


def _look(
    window: Window, placed: _Placed, sequence: Sequence[Block], at: int, trusted: Collection[int]
) -> Place | None:
    block = sequence[at]
    name = stream_of(block)
    span = window.streams[name].window(block.page)
    if span is None:
        return None
    before = placed.neighbour(sequence[:at][::-1], name)
    after = placed.neighbour(sequence[at + 1 :], name)
    low = max(span[0], before.end) if before else span[0]
    high = min(span[1], after.start) if after else span[1]
    box = block.box if block.page in trusted else None
    found = second_look(window.streams[name], block.text, (low, high), block.page, box, length(block))
    return Place(name, *found, block.index) if found else None


def _second_looks(
    window: Window, placed: _Placed, trusted: Collection[int], pages: range, table: PlaceTable
) -> None:
    for name in STREAMS:
        sequence = [block for block in window.text_blocks() if stream_of(block) == name]
        for at, block in enumerate(sequence):
            if block.index in placed.places:
                continue
            place = _look(window, placed, sequence, at, trusted) if block.page in pages else None
            if place is not None:
                placed.claim(window, SECOND_LOOK, place)
                table.put(window.truth_numbers[block.index], SECOND_LOOK, window.whole(place))


def _same_word(stream: Stream, inside: int, outside: int) -> bool:
    first, second = stream.chars[inside], stream.chars[outside]
    if not stream.free(outside) or " " in (first, second):
        return False
    if first in BOX_MARKS or second in BOX_MARKS:
        return False
    return not (_CJK.match(first) or _CJK.match(second))


def _widened(stream: Stream, place: Place) -> Place:
    start, end = place.start, place.end
    while start > 0 and _same_word(stream, start, start - 1):
        start -= 1
        stream.claim(start, start + 1, place.holder)
    while end < len(stream.chars) and _same_word(stream, end - 1, end):
        stream.claim(end, end + 1, place.holder)
        end += 1
    return replace(place, start=start, end=end)


def _widen(window: Window, placed: _Placed) -> dict[int, Place]:
    widened = {}
    for index in placed.order(window.text_blocks()):
        place = placed.places[index]
        if window.holds(place):
            widened[index] = _widened(window.streams[place.stream], place)
    return widened


def _in_order(blocks: Sequence[Block], places: dict[int, Place]) -> None:
    groups: dict[tuple[str, str], list[int]] = {}
    for block in blocks:
        if block.index in places:
            groups.setdefault((block.text, places[block.index].stream), []).append(block.index)
    for members in groups.values():
        ordered = sorted((places[index] for index in members), key=lambda place: place.start)
        places.update(zip(members, ordered, strict=True))


def _taken_in(window: Window, places: dict[int, Place], decided: _Decided, through: int) -> dict[int, Place]:
    table, took = decided.taken, decided.took
    if table is None:
        return places
    kept, rows = dict(places), table.rows(window.truth_numbers)
    holding = {place.holder: index for index, place in places.items()}
    for holder in (int(at) for at in np.flatnonzero(rows["by"] == TAKEN_IN)):
        stretch = window.local(place_of(rows[holder]), holder)
        stream = window.streams[stretch.stream]
        stream.claim(max(0, stretch.start), min(len(stream.chars), stretch.end), holder)
        if holder in holding and window.holds(stretch):
            kept[holding[holder]] = stretch
        elif holder in holding:
            del kept[holding[holder]]
    for block in window.text_blocks():
        place = places.get(block.index)
        if place is None or block.page > through or (took is not None and block.page <= took):
            continue
        stream, span = window.streams[place.stream], (place.start, place.end)
        near = stream.window(block.page)
        found = taken_in(stream, block.text, span, near, length(block)) if near else None
        if found is not None:
            stream.claim(found[0], found[1], place.holder)
            kept[block.index] = replace(place, start=found[0], end=found[1], edits=found[2])
            whole = window.whole(kept[block.index])
            table.put(window.truth_numbers[place.holder], TAKEN_IN, whole)
    decided.took = through
    return kept


def _opening(window: Window, kept: dict[int, Place], core: tuple[int, int]) -> dict[int, Place]:
    opened = dict(kept)
    for block in window.text_blocks():
        place = kept.get(block.index)
        if place is None or not core[0] <= block.page <= core[1]:
            continue
        stream = window.streams[place.stream]
        near = stream.window(block.page)
        if near and opens(stream, block.text, (place.start, place.end), near, length(block)):
            opened[block.index] = replace(place, opens=stream.owner[place.start])
    return opened


def _searched(window: Window) -> _Text:
    return _Text(
        window.truth,
        window.output,
        window.output_numbers,
        window.text_blocks(),
        window.streams,
        window.origins,
    )


def _read(window: Window, read: AsRead) -> _Text:
    blocks = tuple(window.truth_as_read.blocks[block.index] for block in window.text_blocks())
    return _Text(window.truth_as_read, read.output, read.numbers, blocks, read.streams, read.origins)


def _chunk(
    window: Window,
    core: tuple[int, int],
    places: dict[int, Place],
    text: _Text,
    own: OwnSides,
    trusted: frozenset[int],
) -> Chunk:
    first, last = core
    near = range(first - FINAL_AROUND, last + FINAL_AROUND + 1)
    blocks = text.blocks
    final = {b.index: places[b.index] for b in blocks if b.page in near and b.index in places}
    missing = [block for block in blocks if block.page in near]
    return Chunk(
        first=first,
        last=last,
        truth=text.truth,
        output=text.output,
        truth_numbers=window.truth_numbers,
        output_numbers=text.output_numbers,
        blocks=blocks,
        places=final,
        streams=text.streams,
        origins=text.origins,
        excused_output=excused_output(
            Held(text.truth, window.truth_numbers), text.output, text.streams, near, own.output
        ),
        excused_truth=excused_truth(Held(text.output, text.output_numbers), missing, final, own.truth),
        trusted=trusted,
    )


@dataclass
class _Decided:
    looks: int | None = None
    marks: int | None = None
    took: int | None = None
    taken: PlaceTable | None = None


def finish(
    truth: DocumentOnDisk,
    output: DocumentOnDisk,
    offsets: Offsets,
    trusted: Collection[int],
    table: PlaceTable,
    core: int,
    stop: Stop,
    own: OwnSides,
    *,
    deciding: bool,
    laying: Laying,
) -> Iterator[Chunk]:
    taking = (laying.marks is None) == laying.read
    decided, pages = _Decided(taken=PlaceTable(len(truth)) if taking else None), frozenset(trusted)
    try:
        for first, last in cores(truth, output, core, stop):
            documents = (truth, output, offsets, table)
            yield _finished(documents, pages, (first, last), decided, deciding, laying, own)
    finally:
        if decided.taken is not None:
            decided.taken.close()


def _finished(
    documents: tuple[DocumentOnDisk, DocumentOnDisk, Offsets, PlaceTable],
    trusted: frozenset[int],
    core: tuple[int, int],
    decided: _Decided,
    deciding: bool,
    laying: Laying,
    own: OwnSides,
) -> Chunk:
    (truth, output, offsets, table), (first, last) = documents, core
    truth_pages = (first - TRUTH_AROUND, last + TRUTH_AROUND)
    output_pages = (first - OUTPUT_BEFORE, last + OUTPUT_AFTER)
    window = load(truth, output, offsets, truth_pages, output_pages)
    through = last + LOOKS_AHEAD
    rows = table.rows(window.truth_numbers)
    placed = _claim_again(window, rows, through)
    if deciding:
        start = truth_pages[0] if decided.looks is None else decided.looks + 1
        _second_looks(window, placed, trusted, range(start, through + 1), table)
    decided.looks = through
    places = _widen(window, placed)
    _in_order(window.text_blocks(), places)
    kept = _taken_in(window, places, decided, last + FINAL_AROUND)
    kept = _opening(window, kept, core) if decided.taken is not None else kept
    order, marks = placed.order(window.text_blocks()), laying.marks
    if not laying.read:
        if marks is not None:
            read = as_read(window, output, offsets, output_pages, beyond=False)
            record(window, read, order, kept, core, marks)
        return _chunk(window, core, places, _searched(window), own, trusted)
    if marks is None:
        read = AsRead(window.output, window.output_numbers, window.streams, window.origins)
        return _chunk(window, core, kept, _read(window, read), own, trusted)
    read = as_read(window, output, offsets, output_pages, beyond=True)
    start = truth_pages[0] if decided.marks is None else decided.marks + 1
    decided.marks = last + FINAL_AROUND
    laid = lay(window, read, order, marks, rows, range(start, decided.marks + 1))
    return _chunk(window, core, laid, _read(window, read), own, trusted)
