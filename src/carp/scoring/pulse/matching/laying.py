from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import BODY, FURNITURE, Block, GradedDocument
from carp.scoring.pulse.matching.marks import SPACE, bare, only_marks
from carp.scoring.pulse.matching.marks_table import (
    AMONG_MARKS,
    NO_MATCH,
    SEARCHED,
    Beside,
    MarksTable,
    beside,
)
from carp.scoring.pulse.matching.place_table import UNPLACED
from carp.scoring.pulse.matching.search import among_marks
from carp.scoring.pulse.matching.stream import (
    BETWEEN,
    BODY_STREAM,
    ELSEWHERE,
    STREAMS,
    Place,
    Stream,
    other_stream,
    stream_of,
)
from carp.scoring.pulse.matching.window import (
    NO_BLOCK,
    TEXT,
    Offsets,
    Window,
    streams_of,
)
from carp.scoring.pulse.text.tokens import BOX_MARKS


@dataclass(frozen=True)
class AsRead:
    output: GradedDocument
    numbers: Sequence[int]
    streams: dict[str, Stream]
    origins: dict[str, int]
    before: Mapping[str, int] = field(default_factory=lambda: dict.fromkeys(STREAMS, NO_BLOCK))
    after: Mapping[str, int] = field(default_factory=lambda: dict.fromkeys(STREAMS, NO_BLOCK))


def as_read(
    window: Window,
    output: DocumentOnDisk,
    offsets: Offsets,
    output_pages: tuple[int, int],
    beyond: bool,
) -> AsRead:
    origins = {name: offsets.origin_as_read(name, output_pages[0]) for name in STREAMS}
    before, after = dict.fromkeys(STREAMS, NO_BLOCK), dict.fromkeys(STREAMS, NO_BLOCK)
    added: list[Block] = []
    numbers: list[int] = []
    streams = {}
    count = len(window.output_as_read.blocks)
    for name in STREAMS:
        kind = BODY if name == BODY_STREAM else FURNITURE
        laid = [block for block in window.output_as_read.blocks if block.category in kind]
        if beyond:
            before[name] = offsets.before(name, output_pages[0])
            after[name] = offsets.after(name, output_pages[1])
        if before[name] != NO_BLOCK and only_marks((block := output.block(before[name])).text):
            added.append(replace(block, index=count + len(added)))
            laid.insert(0, added[-1])
            numbers.append(before[name])
            origins[name] -= len(block.text) + 1
            before[name] = NO_BLOCK
        if after[name] != NO_BLOCK and only_marks((block := output.block(after[name])).text):
            added.append(replace(block, index=count + len(added)))
            laid.append(added[-1])
            numbers.append(after[name])
            after[name] = _next(output, offsets, name, after[name], block.page)
        searched = window.streams[name]
        set_aside = any(window.output.blocks[index].with_marks for index in searched.span)
        streams[name] = Stream(laid) if set_aside or _added(laid, count) else searched
    document = GradedDocument((*window.output_as_read.blocks, *added))
    every = (*window.output_numbers, *numbers) if numbers else window.output_numbers
    return AsRead(document if added else window.output_as_read, every, streams, origins, before, after)


def _added(laid: list[Block], count: int) -> bool:
    return any(block.index >= count for block in laid)


def _next(output: DocumentOnDisk, offsets: Offsets, name: str, number: int, page: int) -> int:
    numbers = output.numbers(page, page)
    blocks = output.loaded(page, page).blocks
    own = [numbers[b.index] for b in blocks if b.category in TEXT and b.text and stream_of(b) == name]
    at = own.index(number)
    return own[at + 1] if at + 1 < len(own) else offsets.after(name, page)


def _positions(window: Window, read: AsRead) -> Callable[[str, int], int]:
    mapped = {
        index: bare(read.output.blocks[index].text)[1]
        for index, block in enumerate(window.output.blocks)
        if block.with_marks
    }

    def position(name: str, at: int) -> int:
        found, laid = window.streams[name], read.streams[name]
        owner = found.owner[at]
        if owner == BETWEEN:
            return laid.span[found.owner[at - 1]][1]
        offset = at - found.span[owner][0]
        places = mapped.get(owner)
        return laid.span[owner][0] + (places[offset] if places else offset)

    return position


def _carried(window: Window, read: AsRead, position: Callable[[str, int], int]) -> None:
    for name, found in window.streams.items():
        laid = read.streams[name]
        if laid is found:
            continue
        for at in range(len(found.chars)):
            if found.claimed[at]:
                to = position(name, at)
                laid.claimed[to] = 1
                laid.holder[to] = found.holder[at]


def _standalone(stream: Stream, at: int) -> bool:
    chars = stream.chars
    if chars[at] not in BOX_MARKS:
        return False
    return (at == 0 or chars[at - 1] == SPACE) and (at + 1 == len(chars) or chars[at + 1] == SPACE)


def _front(stream: Stream, start: int) -> int:
    block, at = stream.owner[start], start
    while at >= 2 and stream.owner[at - 2] == block and stream.chars[at - 1] == SPACE:
        if not _standalone(stream, at - 2) or stream.claimed[at - 2]:
            break
        at -= 2
    return at


def _back(stream: Stream, end: int) -> int:
    block, at = stream.owner[end - 1], end
    while at + 2 <= len(stream.chars) and stream.owner[at + 1] == block:
        if stream.chars[at] != SPACE or not _standalone(stream, at + 1) or stream.claimed[at + 1]:
            break
        at += 2
    return at


def _ends(text: str) -> tuple[bool, bool]:
    words = text.split(SPACE)
    return words[0] in BOX_MARKS, words[-1] in BOX_MARKS


@dataclass
class _Laid:
    stream: str
    start: int
    inside: int
    end: int
    holder: int


_SPANS: Final = ("start", "inside", "end")


def record(
    window: Window,
    read: AsRead,
    order: Sequence[int],
    places: Mapping[int, Place],
    core: tuple[int, int],
    marks: MarksTable,
) -> None:
    position = _positions(window, read)
    _carried(window, read, position)
    free = {
        (name, index)
        for name, stream in read.streams.items()
        for index, (start, end) in stream.span.items()
        if only_marks(read.output.blocks[index].text) and not any(stream.claimed[start:end])
    }
    laid: dict[int, list[int]] = {}
    for key in (key for key in order if key in places):
        place, begins = places[key], _ends(window.truth_as_read.blocks[key].text)[0]
        stream = read.streams[place.stream]
        start, end = position(place.stream, place.start), position(place.stream, place.end - 1) + 1
        stream.claim(start, end, place.holder)
        front = _front(stream, start) if begins else start
        stream.claim(front, start, place.holder)
        laid[key] = [front, start, end, end]
    for key, spans in laid.items():
        place, stream = places[key], read.streams[places[key].stream]
        if _ends(window.truth_as_read.blocks[key].text)[1]:
            spans[3] = _back(stream, spans[2])
            stream.claim(spans[2], spans[3], place.holder)
    edges: dict[tuple[str, int], list[int]] = {}
    for key, (front, start, end, back) in laid.items():
        place, number = places[key], window.truth_numbers[key]
        stream, (begins, ends) = (
            read.streams[place.stream],
            _ends(window.truth_as_read.blocks[key].text),
        )
        opening, closing = stream.owner[start], stream.owner[end - 1]
        if begins and opening != BETWEEN and front == stream.span[opening][0]:
            at = edges.setdefault((place.stream, opening), [NO_MATCH, NO_MATCH])
            at[0] = number if at[0] == NO_MATCH else at[0]
        if ends and closing != BETWEEN and back == stream.span[closing][1]:
            at = edges.setdefault((place.stream, closing), [NO_MATCH, NO_MATCH])
            at[1] = number if at[1] == NO_MATCH else at[1]
        if core[0] <= window.truth.blocks[key].page <= core[1]:
            origin = read.origins[place.stream]
            kept = (place.stream, front + origin, end + origin, back + origin, place.edits)
            opens = NO_BLOCK if place.opens is None else window.output_numbers[place.opens]
            marks.put_key(number, SEARCHED, kept, (window.truth_numbers[place.holder], opens))
    for name, stream in read.streams.items():
        for index in stream.span:
            if core[0] <= read.output.blocks[index].page <= core[1]:
                front, back = edges.get((name, index), (NO_MATCH, NO_MATCH))
                marks.put_output(read.numbers[index], (name, index) in free, front, back)


def lay(
    window: Window,
    read: AsRead,
    order: Sequence[int],
    marks: MarksTable,
    rows: NDArray[np.void],
    pages: range,
) -> dict[int, Place]:
    position = _positions(window, read)
    _carried(window, read, position)
    keys, index = marks.keys(window.truth_numbers), _index(window)
    laid: dict[int, _Laid] = {}
    for key in order:
        row = keys[key]
        if row["laid"] == SEARCHED:
            name = STREAMS[int(row["stream"])]
            start, inside, end = (int(row[part]) - read.origins[name] for part in _SPANS)
            laid[key] = _Laid(name, start, inside, end, index(int(row["holder"])))
            _claim(read.streams[name], start, inside, laid[key].holder)
    rows_beside, holder = _beside(window, marks), _holder(keys, marks, index)
    taken = _marks_only(read, rows_beside, holder, index, laid, in_front=True)
    for match in laid.values():
        _claim(read.streams[match.stream], match.inside, match.end, match.holder)
    _marks_only(read, rows_beside, holder, index, laid, in_front=False, taken=taken)
    opened = _opened(window)
    places = {
        key: Place(
            match.stream,
            match.start,
            match.end,
            int(keys[key]["edits"]),
            match.holder,
            opened(keys[key]),
        )
        for key, match in laid.items()
    }
    _among_marks(window, read, marks, keys, rows, pages, places)
    return places


def _marks_only(
    read: AsRead,
    rows: Callable[[int], Beside],
    holder: Callable[[int], int],
    index: Callable[[int], int],
    laid: dict[int, _Laid],
    *,
    in_front: bool,
    taken: Collection[tuple[str, int]] = (),
) -> set[tuple[str, int]]:
    took = set()
    for name, stream in read.streams.items():
        sequence = list(stream.span)
        for at, block in enumerate(sequence):
            if (name, block) in taken or not rows(read.numbers[block])[0]:
                continue
            if in_front:
                next_at = at + 1
                number = read.numbers[sequence[next_at]] if next_at < len(sequence) else read.after[name]
            else:
                number = read.numbers[sequence[at - 1]] if at else read.before[name]
            match = rows(number)[1 if in_front else 2] if number != NO_BLOCK else NO_MATCH
            if match == NO_MATCH:
                continue
            start, end = stream.span[block]
            if in_front:
                _claim(stream, start, end + 1, holder(match))
            else:
                _claim(stream, start - 1, end, holder(match))
            took.add((name, block))
            beside_match = laid.get(index(match))
            if beside_match is not None and in_front:
                beside_match.start = start
            elif beside_match is not None:
                beside_match.end = end
    return took


def _opened(window: Window) -> Callable[[np.void], int | None]:
    numbers = window.output_numbers

    def opened(row: np.void) -> int | None:
        number = int(row["opens"])
        return number - numbers.start if number in numbers else None

    return opened


def _index(window: Window) -> Callable[[int], int]:
    numbers = window.truth_numbers

    def index(number: int) -> int:
        return number - numbers.start if number in numbers else ELSEWHERE

    return index


def _holder(keys: NDArray[np.void], marks: MarksTable, index: Callable[[int], int]) -> Callable[[int], int]:
    def holder(number: int) -> int:
        at = index(number)
        row = keys[at] if at != ELSEWHERE else marks.keys(range(number, number + 1))[0]
        return index(int(row["holder"]))

    return holder


def _beside(window: Window, marks: MarksTable) -> Callable[[int], Beside]:
    loaded = window.output_numbers
    rows, beyond = marks.outputs(loaded), {}

    def row(number: int) -> Beside:
        if number in loaded:
            return beside(rows[number - loaded.start])
        if number not in beyond:
            beyond[number] = marks.output(number)
        return beyond[number]

    return row


def _claim(stream: Stream, start: int, end: int, holder: int) -> None:
    stream.claim(max(0, start), min(len(stream.chars), end), holder)


def _relative(own: Stream, index: int, page: int) -> tuple[float, float]:
    start = own.span[index][0]
    low, high = own.window(page) or (0, 0)
    first, last = own.pages[page]
    return (start - low) / max(1, high - low), (start - first) / max(1, last - first)


def _among_marks(
    window: Window,
    read: AsRead,
    marks: MarksTable,
    keys: NDArray[np.void],
    rows: NDArray[np.void],
    pages: range,
    places: dict[int, Place],
) -> None:
    own: dict[str, Stream] | None = None
    for block in window.text_blocks():
        text = window.truth_as_read.blocks[block.index].text
        if rows[block.index]["by"] != UNPLACED or not only_marks(text) or block.page >= pages.stop:
            continue
        if block.page < pages.start:
            row = keys[block.index]
            if row["laid"] == AMONG_MARKS:
                name = STREAMS[int(row["stream"])]
                origin = read.origins[name]
                start, end = int(row["start"]) - origin, int(row["end"]) - origin
                places[block.index] = Place(name, start, end, int(row["edits"]), block.index)
                _claim(read.streams[name], start, end, block.index)
            continue
        own = own or streams_of(window.truth_as_read)
        kind = stream_of(block)
        relative = _relative(own[kind], block.index, block.page)
        for name in (kind, other_stream(kind)):
            found = among_marks(read.streams[name], text, block.page, relative)
            if found:
                start, end, edits = found
                read.streams[name].claim(start, end, block.index)
                places[block.index] = Place(name, start, end, edits, block.index)
                origin, number = read.origins[name], window.truth_numbers[block.index]
                spans = (start + origin, end + origin, end + origin, edits)
                marks.put_key(number, AMONG_MARKS, (name, *spans), (number, NO_BLOCK))
                break
