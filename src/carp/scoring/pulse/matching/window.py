from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final, Protocol

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import BODY, FURNITURE, Block, GradedDocument
from carp.scoring.pulse.interfaces import GradingStopped
from carp.scoring.pulse.matching.marks import searched, searched_document
from carp.scoring.pulse.matching.place_table import WholePlace
from carp.scoring.pulse.matching.stream import (
    BODY_STREAM,
    FURNITURE_STREAM,
    STREAMS,
    Place,
    Stream,
    stream_of,
)
from carp.scoring.pulse.text.tokens import BOX_MARKS

CORE_PAGES: Final = 16
TEXT: Final = BODY + FURNITURE
NO_BLOCK: Final = -1


def streams_of(document: GradedDocument) -> dict[str, Stream]:
    return {
        BODY_STREAM: Stream(block for block in document.blocks if block.category in BODY),
        FURNITURE_STREAM: Stream(block for block in document.blocks if block.category in FURNITURE),
    }


class Offsets:
    def __init__(self, output: DocumentOnDisk) -> None:
        self._pages = output.pages
        self._starts = {name: array("q", [0]) for name in STREAMS}
        self._read = {name: array("q", [0]) for name in STREAMS}
        self._last = {name: array("q") for name in STREAMS}
        self._first = {name: array("q") for name in STREAMS}
        self.marked = False
        laid = dict.fromkeys(STREAMS, 0)
        read = dict.fromkeys(STREAMS, 0)
        last = dict.fromkeys(STREAMS, NO_BLOCK)
        for page in output.pages:
            numbers = output.numbers(page, page)
            first = dict.fromkeys(STREAMS, NO_BLOCK)
            for block in output.loaded(page, page).blocks:
                if block.text and block.category in TEXT:
                    name, number = stream_of(block), numbers[block.index]
                    laid[name] += len(searched(block).text) + 1
                    read[name] += len(block.text) + 1
                    first[name] = number if first[name] == NO_BLOCK else first[name]
                    last[name] = number
                    self.marked = self.marked or any(mark in block.text for mark in BOX_MARKS)
            for name in STREAMS:
                self._starts[name].append(laid[name])
                self._read[name].append(read[name])
                self._last[name].append(last[name])
                self._first[name].append(first[name])
        for name in STREAMS:
            firsts, after = self._first[name], NO_BLOCK
            for at in reversed(range(len(firsts))):
                if firsts[at] == NO_BLOCK:
                    firsts[at] = after
                after = firsts[at]

    def origin(self, name: str, first_page: int) -> int:
        return self._starts[name][bisect_left(self._pages, first_page)]

    def origin_as_read(self, name: str, first_page: int) -> int:
        return self._read[name][bisect_left(self._pages, first_page)]

    def before(self, name: str, page: int) -> int:
        at = bisect_left(self._pages, page)
        return self._last[name][at - 1] if at else NO_BLOCK

    def after(self, name: str, page: int) -> int:
        at = bisect_left(self._pages, page + 1)
        return self._first[name][at] if at < len(self._pages) else NO_BLOCK


@dataclass(frozen=True)
class Window:
    truth: GradedDocument
    truth_numbers: range
    output: GradedDocument
    output_numbers: range
    streams: dict[str, Stream]
    origins: dict[str, int]
    truth_as_read: GradedDocument
    output_as_read: GradedDocument

    def text_blocks(self) -> tuple[Block, ...]:
        return tuple(b for b in self.truth.blocks if b.category in TEXT and b.text)

    def local(self, place: WholePlace, holder: int) -> Place:
        stream, start, end, edits = place
        origin = self.origins[stream]
        return Place(stream, start - origin, end - origin, edits, holder)

    def whole(self, place: Place) -> WholePlace:
        origin = self.origins[place.stream]
        return place.stream, place.start + origin, place.end + origin, place.edits

    def holds(self, place: Place) -> bool:
        return place.start >= 0 and place.end <= len(self.streams[place.stream].chars)


def load(
    truth: DocumentOnDisk,
    output: DocumentOnDisk,
    offsets: Offsets,
    truth_pages: tuple[int, int],
    output_pages: tuple[int, int],
) -> Window:
    read, loaded = truth.loaded(*truth_pages), output.loaded(*output_pages)
    output_searched = searched_document(loaded)
    return Window(
        truth=searched_document(read),
        truth_numbers=truth.numbers(*truth_pages),
        output=output_searched,
        output_numbers=output.numbers(*output_pages),
        streams=streams_of(output_searched),
        origins={name: offsets.origin(name, output_pages[0]) for name in STREAMS},
        truth_as_read=read,
        output_as_read=loaded,
    )


class Stop(Protocol):
    def is_set(self) -> bool: ...


def halt(stop: Stop) -> None:
    if stop.is_set():
        raise GradingStopped


def cores(truth: DocumentOnDisk, output: DocumentOnDisk, size: int, stop: Stop) -> Iterator[tuple[int, int]]:
    pages = sorted(set(truth.pages) | set(output.pages))
    at = 0
    while at < len(pages):
        first, last = pages[at], pages[at] + size - 1
        while at < len(pages) and pages[at] <= last:
            at += 1
        halt(stop)
        yield first, last
