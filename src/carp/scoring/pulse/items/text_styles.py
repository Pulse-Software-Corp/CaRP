from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import Block
from carp.scoring.pulse.edit_distance import OTHER, aligned, codes
from carp.scoring.pulse.joined_blocks import JoinedBlocks
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.stream import Stream, stream_of
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.text.cells import styled_cells
from carp.scoring.pulse.text.styles import (
    BOLD,
    HIGHLIGHT,
    ITALIC,
    STRIKETHROUGH,
    UNDERLINE,
)

STYLES: Final = (BOLD, ITALIC, UNDERLINE, STRIKETHROUGH, HIGHLIGHT)
TRUTH: Final = 0
OUTPUT: Final = 1
SIDES: Final = (TRUTH, OUTPUT)
END_TO_END: Final = "NW"
_STEP: Final = re.compile(r"(\d+)([=XID])")
PAIRED: Final = "=X"
TRUTH_ALONE: Final = "I"
PLAIN: Final = 0
SPACE: Final = " "

Styled = tuple[str, Sequence[int]]


def _no_styles() -> dict[int, int]:
    return dict.fromkeys(STYLES, 0)


@dataclass
class StyleCount:
    truth: dict[int, int] = field(default_factory=_no_styles)
    output: dict[int, int] = field(default_factory=_no_styles)
    both: dict[int, int] = field(default_factory=_no_styles)


class TextStyles:
    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> None:
        self.counted = StyleCount()
        self.tables = StyleCount()
        self._documents = (truth, output)
        self._tables = (pairs.truth, pairs.output)
        self._pairs = pairs
        self._joined = tuple(JoinedBlocks(len(self._tables[OUTPUT - side])) for side in SIDES)

    def add(self, chunk: Chunk) -> None:
        for block in chunk.blocks:
            if chunk.on_core(block):
                self._truth_block(chunk, block)
        paired = set(chunk.unmatched.pairs.values())
        for block in chunk.output.blocks:
            stream = chunk.streams[stream_of(block)]
            if chunk.on_core(block) and block.index in stream.span and block.index not in paired:
                self._output_block(chunk, stream, block.index)

    def score(self) -> float | None:
        self.tables = StyleCount()
        for ours, theirs in self._pairs.comparisons.units():
            sides = self._side(TRUTH, ours, theirs), self._side(OUTPUT, theirs, ours)
            _compared(self.tables, *sides)
        truth, output, both = (
            sum(self.counted.truth.values()) + sum(self.tables.truth.values()),
            sum(self.counted.output.values()) + sum(self.tables.output.values()),
            sum(self.counted.both.values()) + sum(self.tables.both.values()),
        )
        if not truth:
            return 0.0 if output else None
        precision = both / output if output else 0.0
        recall = both / truth
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def _truth_block(self, chunk: Chunk, block: Block) -> None:
        place = chunk.places.get(block.index)
        if place is None:
            pair = chunk.unmatched.pairs.get(block.index)
            table = chunk.excused_truth.get(block.index)
            if pair is not None:
                stream = chunk.streams[stream_of(chunk.output.blocks[pair])]
                self._align(block, stream, slice(*stream.span[pair]), lambda _: True)
            elif table is None:
                _tally(self.counted.truth, block.styles)
            else:
                number = chunk.truth_numbers[block.index]
                self._join(TRUTH, table, number, (block.text, block.styles))
            return
        stream, span = chunk.streams[place.stream], slice(place.start, place.end)
        claim = stream.holder
        self._align(block, stream, span, lambda at: claim[span.start + at] == place.holder)

    def _align(self, block: Block, stream: Stream, span: slice, held: Callable[[int], bool]) -> None:
        if any(block.styles) or any(stream.styles[span]):
            output = stream.chars[span], stream.styles[span]
            _counted(self.counted, (block.text, block.styles), output, held)

    def _output_block(self, chunk: Chunk, stream: Stream, index: int) -> None:
        start, end = stream.span[index]
        claimed = stream.claimed[start:end]
        table = chunk.excused_output.get(index)
        if table is None:
            if stream.styles.count(PLAIN, start, end) < end - start:
                pairs = zip(stream.styles[start:end], claimed, strict=True)
                _tally(self.counted.output, (style for style, held in pairs if not held))
            return
        chars = zip(stream.chars[start:end], stream.styles[start:end], claimed, strict=True)
        kept = [(SPACE, PLAIN) if held else (char, style) for char, style, held in chars]
        styled = "".join(char for char, _ in kept), bytes(style for _, style in kept)
        self._join(OUTPUT, table, chunk.output_numbers[index], styled)

    def _join(self, side: int, table: int, number: int, styled: tuple[str, bytes]) -> None:
        self._joined[side].join(bisect_left(self._tables[OUTPUT - side], table), number, *styled)

    def _side(self, side: int, own: Sequence[int], other: Sequence[int]) -> tuple[str, bytes]:
        pieces: list[str] = []
        styles = bytearray()

        def put(styled: Iterable[Styled]) -> None:
            for text, marks in styled:
                if text:
                    if pieces:
                        pieces.append(SPACE)
                        styles.append(PLAIN)
                    pieces.append(text)
                    styles.extend(marks)

        numbers = (self._tables[side][table] for table in own)
        for number, text, marks in self._joined[side].in_order(numbers, other):
            if text is None:
                put(styled_cells(self._documents[side].block(number).raw))
            else:
                put(((text, marks),))
        return "".join(pieces), bytes(styles)


def _compared(counts: StyleCount, truth: Styled, output: Styled) -> None:
    if any(truth[1]) and any(output[1]):
        _counted(counts, truth, output, lambda _: True)
        return
    _tally(counts.truth, truth[1])
    _tally(counts.output, output[1])


def _counted(counts: StyleCount, truth: Styled, output: Styled, held: Callable[[int], bool]) -> None:
    (ours, our_styles), (theirs, their_styles) = truth, output
    if not (ours and theirs):
        _tally(counts.truth, our_styles)
        _tally(counts.output, (style for at, style in enumerate(their_styles) if held(at)))
        return
    numbered = codes(ours)
    query = "".join(numbered[char] for char in ours)
    target = "".join(numbered.get(char, OTHER) for char in theirs)
    path = aligned(query, target, mode=END_TO_END, task="path").cigar
    mine = other = 0
    for count, step in _STEP.findall(path):
        for _ in range(int(count)):
            if step in PAIRED:
                _pair(counts, our_styles[mine], their_styles[other])
            elif step == TRUTH_ALONE:
                _add(counts.truth, our_styles[mine])
            elif held(other):
                _add(counts.output, their_styles[other])
            mine += step in PAIRED or step == TRUTH_ALONE
            other += step != TRUTH_ALONE


def _pair(counts: StyleCount, ours: int, theirs: int) -> None:
    for style in STYLES:
        counts.truth[style] += bool(ours & style)
        counts.output[style] += bool(theirs & style)
        counts.both[style] += bool(ours & theirs & style)


def _add(counts: dict[int, int], bits: int) -> None:
    for style in STYLES:
        counts[style] += bool(bits & style)


def _tally(counts: dict[int, int], styles: Iterable[int]) -> None:
    for bits, many in Counter(styles).items():
        for style in STYLES:
            if bits & style:
                counts[style] += many
