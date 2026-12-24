from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_records import DiskRecords
from carp.scoring.pulse.document import Block
from carp.scoring.pulse.geometry import Rectangle
from carp.scoring.pulse.matching.marks import length
from carp.scoring.pulse.matching.search import candidates
from carp.scoring.pulse.matching.stream import (
    STREAMS,
    Span,
    Stream,
    other_stream,
    stream_of,
)
from carp.scoring.pulse.text.tokens import closed_up

OVERLAP_GAIN: Final = 0.25
OWN_PAGE_GAIN: Final = 0.2
OWN_STREAM_GAIN: Final = 0.1
POSITION_GAIN: Final = 0.05
RECORD: Final = np.dtype(
    [("stream", "u1"), ("start", "<i8"), ("end", "<i8"), ("edits", "<i8"), ("gain", "<f8")]
)


@dataclass(frozen=True)
class Option:
    block: int
    stream: str
    start: int
    end: int
    edits: int
    gain: float


def _relative_start(own: Stream, block: Block) -> float:
    low, high = own.window(block.page) or (0, 0)
    return (own.span[block.index][0] - low) / max(1, high - low)


def _gain(block: Block, stream: Stream, found: tuple[int, int, int, float], own_page: Span | None) -> float:
    start, end, edits, shared = found
    gain: float = len(closed_up(block.text)) + stream.read(start, end) - edits
    gain += OVERLAP_GAIN * shared
    return gain + OWN_PAGE_GAIN * (own_page is not None and own_page[0] <= start < own_page[1])


def options(block: Block, streams: Mapping[str, Stream], own: Stream, box: Rectangle | None) -> list[Option]:
    kind, wanted = stream_of(block), _relative_start(own, block)
    listed = []
    for name in (kind, other_stream(kind)):
        stream = streams[name]
        window = stream.window(block.page)
        if window is None:
            continue
        for found in candidates(stream, block.text, window, block.page, box, length(block)):
            gain = _gain(block, stream, found, stream.pages.get(block.page))
            gain += OWN_STREAM_GAIN * (name == kind)
            position = (found[0] - window[0]) / max(1, window[1] - window[0])
            gain += POSITION_GAIN * (1 - abs(position - wanted))
            listed.append(Option(block.index, name, found[0], found[1], found[2], gain))
    return listed


class CandidateFile:
    def __init__(self) -> None:
        self._records = DiskRecords()

    def add(self, listed: Sequence[Option]) -> int:
        rows = [(STREAMS.index(o.stream), o.start, o.end, o.edits, o.gain) for o in listed]
        return self._records.add([np.array(rows, dtype=RECORD).tobytes()])

    def read(self, number: int) -> list[Option]:
        return _options(number, self._records.read(number))

    def every(self) -> Iterator[tuple[int, NDArray[np.void]]]:
        for number, record in enumerate(self._records):
            yield number, np.frombuffer(record, dtype=RECORD)


def _options(number: int, record: bytes) -> list[Option]:
    rows = np.frombuffer(record, dtype=RECORD)
    return [
        Option(
            number,
            STREAMS[row["stream"]],
            int(row["start"]),
            int(row["end"]),
            int(row["edits"]),
            float(row["gain"]),
        )
        for row in rows
    ]
