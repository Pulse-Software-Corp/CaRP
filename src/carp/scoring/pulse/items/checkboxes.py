from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from rapidfuzz.distance import Levenshtein

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.joined_blocks import JoinedBlocks
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.stream import stream_of
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.text.cells import compared, each_cell_text
from carp.scoring.pulse.text.tokens import CHECKBOXES, Word, words
from carp.scoring.pulse.word_errors import INSERT, WordErrors, share, unclaimed

TRUTH: Final = 0
OUTPUT: Final = 1
SIDES: Final = (TRUTH, OUTPUT)
DELETE: Final = "delete"


@dataclass
class TableBoxes:
    truth: int = 0
    output: int = 0
    errors: int = 0


@dataclass(frozen=True)
class Unit:
    truth: tuple[int, ...]
    output: tuple[int, ...]
    truth_boxes: int
    output_boxes: int
    errors: int


class Checkboxes(WordErrors):
    item = CHECKBOXES

    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> None:
        super().__init__(truth, output, pairs)
        self._documents = (truth, output)
        self._tables = (pairs.truth, pairs.output)
        self._pairs = pairs
        self._joined = tuple(JoinedBlocks(len(self._tables[OUTPUT - side])) for side in SIDES)
        self.tables = TableBoxes()

    def add(self, chunk: Chunk) -> None:
        super().add(chunk)
        for block in chunk.blocks:
            table = chunk.excused_truth.get(block.index)
            if chunk.on_core(block) and table is not None:
                self._join(TRUTH, table, chunk.truth_numbers[block.index], block.text)
        for block in chunk.output.blocks:
            table = chunk.excused_output.get(block.index)
            if chunk.on_core(block) and table is not None:
                stream = chunk.streams[stream_of(block)]
                left = unclaimed(stream, *stream.span[block.index])
                self._join(OUTPUT, table, chunk.output_numbers[block.index], left)

    def score(self) -> float | None:
        self.tables = TableBoxes()
        for unit in self.units():
            self.tables.truth += unit.truth_boxes
            self.tables.output += unit.output_boxes
            self.tables.errors += unit.errors
        counted = self.counted
        errors = counted.errors + self.tables.errors
        return share(errors, counted.truth + self.tables.truth, counted.output + self.tables.output)

    def units(self) -> Iterator[Unit]:
        for ours, theirs in self._pairs.comparisons.units():
            truth, output = self._side(TRUTH, ours, theirs), self._side(OUTPUT, theirs, ours)
            boxes = [sum(1 for _, owner in side if owner == CHECKBOXES) for side in (truth, output)]
            errors = _box_edits(truth, output) if all(boxes) else sum(boxes)
            yield Unit(ours, theirs, boxes[TRUTH], boxes[OUTPUT], errors)

    def _join(self, side: int, table: int, number: int, text: str) -> None:
        self._joined[side].join(bisect_left(self._tables[OUTPUT - side], table), number, text)

    def _side(self, side: int, own: Sequence[int], other: Sequence[int]) -> list[Word]:
        numbers = (self._tables[side][table] for table in own)
        said: list[Word] = []
        for number, text, _ in self._joined[side].in_order(numbers, other):
            said += self._table_words(side, number) if text is None else words(text)
        return said

    def _table_words(self, side: int, number: int) -> list[Word]:
        block = self._documents[side].block(number)
        cells = each_cell_text(compared(block.ticked or block.raw))
        return [word for text in cells for word in words(text)]


def _box_edits(truth: list[Word], output: list[Word]) -> int:
    found = 0
    for edit in Levenshtein.editops([word for word, _ in truth], [word for word, _ in output]):
        in_truth = edit.tag != INSERT and truth[edit.src_pos][1] == CHECKBOXES
        in_output = edit.tag != DELETE and output[edit.dest_pos][1] == CHECKBOXES
        found += in_truth or in_output
    return found
