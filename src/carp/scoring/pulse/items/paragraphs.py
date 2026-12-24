from __future__ import annotations

import math
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, field
from typing import Final

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.marks import only_marks
from carp.scoring.pulse.matching.stream import (
    BETWEEN,
    BODY_STREAM,
    FURNITURE_STREAM,
    stream_of,
)
from carp.scoring.pulse.unmatched import Unmatched

NEAR: Final = 2


@dataclass
class Start:
    at: int
    kept: bool = False


@dataclass
class Opened(Start):
    end: int = 0
    furniture: bool = False
    body: bool = False

    @property
    def left_out(self) -> bool:
        return self.furniture and not self.body


@dataclass(frozen=True)
class Stretch:
    start: int
    end: int
    furniture: bool


@dataclass
class Starts:
    truth_starts: int = 0
    output_starts: int = 0
    truth_kept: int = 0
    output_matched: int = 0
    truth_open: list[Start] = field(default_factory=list)
    output_open: list[Opened] = field(default_factory=list)
    reaching: list[Stretch] = field(default_factory=list)


class Paragraphs:
    def __init__(self, _truth: DocumentOnDisk, _output: DocumentOnDisk, _pairs: object) -> None:
        self.counted = Starts()

    def add(self, chunk: Chunk) -> None:
        origin, carried, left = chunk.origins[BODY_STREAM], self.counted, chunk.unmatched
        for start in _found(chunk):
            insort(carried.truth_open, Start(start + origin), key=_offset)
        for opened in _opened(chunk, left):
            insort(carried.output_open, opened, key=_offset)
        for kept in _not_found(chunk, left):
            carried.truth_starts += 1
            carried.truth_kept += kept
        carried.reaching += _matches(chunk)
        _hold(carried.reaching, carried.output_open)
        self._settle(_floor(chunk))

    def score(self) -> float | None:
        self._settle(math.inf)
        counted = self.counted
        if not counted.truth_starts and not counted.output_starts:
            return None
        recall = counted.truth_kept / counted.truth_starts if counted.truth_starts else 0.0
        precision = counted.output_matched / counted.output_starts if counted.output_starts else 0.0
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def _settle(self, floor: float) -> None:
        counted, below = self.counted, floor - NEAR
        truth, output = counted.truth_open, counted.output_open
        _meet(truth, output, floor)
        gone = bisect_left(truth, below, key=_offset)
        counted.truth_starts += gone
        counted.truth_kept += sum(start.kept for start in truth[:gone])
        del truth[:gone]
        gone = bisect_left(output, below, key=_offset)
        starts = [block for block in output[:gone] if not block.left_out]
        counted.output_starts += len(starts)
        counted.output_matched += sum(block.kept for block in starts)
        del output[:gone]
        counted.reaching = [match for match in counted.reaching if match.end > below]


def _offset(start: Start) -> int:
    return start.at


def _found(chunk: Chunk) -> list[int]:
    found, body = [], chunk.streams[BODY_STREAM]
    for block in chunk.blocks:
        place = chunk.places.get(block.index)
        if place is None or not chunk.on_core(block):
            continue
        if stream_of(block) == place.stream == BODY_STREAM:
            found.append(place.start if place.opens is None else body.span[place.opens][0])
    return found


def _matches(chunk: Chunk) -> list[Stretch]:
    origin, found = chunk.origins[BODY_STREAM], []
    for block in chunk.blocks:
        place = chunk.places.get(block.index)
        if place is None or not chunk.on_core(block) or place.stream != BODY_STREAM:
            continue
        if place.start < place.end:
            furniture = stream_of(block) == FURNITURE_STREAM
            found.append(Stretch(place.start + origin, place.end + origin, furniture))
    return found


def _not_found(chunk: Chunk, left: Unmatched) -> list[bool]:
    paired = (left.pairs.get(block.index) for block in chunk.blocks)
    return [
        at is not None
        for block, at in zip(chunk.blocks, paired, strict=True)
        if (block.index in left.missing or at is not None)
        and stream_of(block) == BODY_STREAM
        and (at is None or stream_of(chunk.output.blocks[at]) == BODY_STREAM)
    ]


def _opened(chunk: Chunk, left: Unmatched) -> list[Opened]:
    body, origin = chunk.streams[BODY_STREAM], chunk.origins[BODY_STREAM]
    paired = {at: stream_of(chunk.truth.blocks[index]) for index, at in left.pairs.items()}
    opened = []
    for at, (start, end) in body.span.items():
        if chunk.on_core(chunk.output.blocks[at]) and at not in chunk.excused_output:
            pair = paired.get(at)
            both, furniture = pair == BODY_STREAM, pair == FURNITURE_STREAM
            opened.append(Opened(start + origin, both, end + origin, furniture, both))
    return opened


def _floor(chunk: Chunk) -> int:
    body = chunk.streams[BODY_STREAM]
    later = [first for page, (first, _) in body.pages.items() if page >= chunk.last]
    floor = min(later, default=len(body.chars))
    before = floor - 1 if floor == len(body.chars) else floor - 2
    if before >= 0 and body.owner[before] != BETWEEN:
        block = body.owner[before]
        if only_marks(chunk.output.blocks[block].text):
            floor = body.span[block][0]
    return chunk.origins[BODY_STREAM] + floor


def _hold(matches: list[Stretch], output: list[Opened]) -> None:
    for match in matches:
        first = max(0, bisect_right(output, match.start, key=_offset) - 1)
        for block in output[first : bisect_left(output, match.end, key=_offset)]:
            if block.end > match.start:
                block.furniture = block.furniture or match.furniture
                block.body = block.body or not match.furniture


def _meet(truth: list[Start], output: list[Opened], floor: float) -> None:
    for start in truth:
        low = bisect_left(output, start.at - NEAR, key=_offset)
        for other in output[low : bisect_right(output, start.at + NEAR, key=_offset)]:
            if other.at < floor and not other.left_out:
                start.kept = other.kept = True
