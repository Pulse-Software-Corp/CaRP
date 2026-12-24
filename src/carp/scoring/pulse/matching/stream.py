from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from carp.scoring.pulse.document import BODY, Block
from carp.scoring.pulse.geometry import Rectangle
from carp.scoring.pulse.text.tokens import BESIDE_CHARACTER, LETTER_SPACED

BODY_STREAM: Final = "body"
FURNITURE_STREAM: Final = "furniture"
STREAMS: Final = (BODY_STREAM, FURNITURE_STREAM)
PAGE_WINDOW: Final = 1
BETWEEN: Final = -1
UNCLAIMED: Final = -1
ELSEWHERE: Final = -2

Span = tuple[int, int]


@dataclass(frozen=True)
class Place:
    stream: str
    start: int
    end: int
    edits: int
    holder: int
    opens: int | None = None


def stream_of(block: Block) -> str:
    return BODY_STREAM if block.category in BODY else FURNITURE_STREAM


def other_stream(name: str) -> str:
    return FURNITURE_STREAM if name == BODY_STREAM else BODY_STREAM


class Stream:
    def __init__(self, blocks: Iterable[Block]) -> None:
        pieces: list[str] = []
        self.owner: list[int] = []
        self.styles = bytearray()
        self.span: dict[int, Span] = {}
        self.pages: dict[int, Span] = {}
        self.boxes: dict[int, tuple[int, Rectangle]] = {}
        length = 0
        for block in blocks:
            if block.box is not None:
                self.boxes[block.index] = (block.page, block.box)
            if not block.text:
                continue
            if length:
                pieces.append(" ")
                self.owner.append(BETWEEN)
                self.styles.append(0)
                length += 1
            start, length = length, length + len(block.text)
            pieces.append(block.text)
            self.owner += [block.index] * len(block.text)
            self.styles += block.styles
            self.span[block.index] = (start, length)
            first, last = self.pages.get(block.page, (start, length))
            self.pages[block.page] = (min(first, start), max(last, length))
        self.chars = "".join(pieces)
        self.over = bytearray(length)
        self.left = array("L", (found.start() for found in BESIDE_CHARACTER.finditer(self.chars)))
        for at in self.left:
            self.over[at] = 1
        self.lettered = bytearray(length)
        for run in LETTER_SPACED.finditer(self.chars):
            for at in range(run.start(), run.end()):
                self.lettered[at] = self.chars[at] == " "
        self.claimed = bytearray(length)
        self.holder = [UNCLAIMED] * length

    def window(self, page: int) -> Span | None:
        near = range(page - PAGE_WINDOW, page + PAGE_WINDOW + 1)
        spans = [self.pages[at] for at in near if at in self.pages]
        if not spans:
            return None
        return min(start for start, _ in spans), max(end for _, end in spans)

    def claim(self, start: int, end: int, holder: int) -> None:
        for at in range(start, end):
            if not self.claimed[at]:
                self.claimed[at] = 1
                self.holder[at] = holder

    def owners(self, start: int, end: int) -> list[int]:
        return [owner for owner in self.owner[start:end] if owner != BETWEEN]

    def read(self, start: int, end: int) -> int:
        return end - start - self.over.count(1, start, end)

    def free(self, at: int) -> bool:
        return self.owner[at] != BETWEEN and not self.claimed[at]


def main_owner(stream: Stream, start: int, end: int) -> int | None:
    counts = Counter(stream.owners(start, end))
    return max(counts, key=counts.__getitem__) if counts else None
