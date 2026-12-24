from __future__ import annotations

import tempfile
from array import array
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.stream import stream_of
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.text.cell_words import cell_words
from carp.scoring.pulse.text.tokens import NUMBERS, words
from carp.scoring.pulse.word_distance import WordFile, distance
from carp.scoring.pulse.word_errors import WordErrors, share, unclaimed

TRUTH: Final = 0
OUTPUT: Final = 1
SIDES: Final = (TRUTH, OUTPUT)
NO_BLOCK: Final = -1
WHOLE: Final = np.dtype("<i8")
ENTRY: Final = np.dtype([("number", WHOLE), ("first", WHOLE), ("count", WHOLE), ("next", WHOLE)])
NEXT: Final = 3 * WHOLE.itemsize


def number_words(text: str) -> Iterator[str]:
    return (word for word, owner in words(text) if owner == NUMBERS)


def table_words(content: str) -> Iterator[str]:
    return (word for word, owner in cell_words(content) if owner == NUMBERS)


@dataclass(frozen=True)
class Comparison:
    truth: tuple[int, ...]
    output: tuple[int, ...]
    truth_words: int
    output_words: int
    distance: int


@dataclass
class TableCount:
    truth: int = 0
    output: int = 0
    errors: int = 0


class _Joined:
    def __init__(self, comparisons: int) -> None:
        self.words = WordFile()
        self._entries = tempfile.TemporaryFile()
        self._count = 0
        self._first = array("q", [NO_BLOCK]) * comparisons
        self._last = array("q", [NO_BLOCK]) * comparisons

    def join(self, comparison: int, number: int, found: Iterable[str]) -> None:
        first = len(self.words)
        for word in found:
            self.words.add(word)
        entry = np.array([(number, first, len(self.words) - first, NO_BLOCK)], dtype=ENTRY)
        self._entries.seek(self._count * ENTRY.itemsize)
        self._entries.write(entry.tobytes())
        last = self._last[comparison]
        if last == NO_BLOCK:
            self._first[comparison] = self._count
        else:
            self._entries.seek(last * ENTRY.itemsize + NEXT)
            self._entries.write(np.array([self._count], dtype=WHOLE).tobytes())
        self._last[comparison] = self._count
        self._count += 1

    def chain(self, comparison: int) -> Iterator[np.void]:
        at = self._first[comparison]
        while at != NO_BLOCK:
            self._entries.seek(at * ENTRY.itemsize)
            entry = np.frombuffer(self._entries.read(ENTRY.itemsize), dtype=ENTRY)[0]
            yield entry
            at = int(entry["next"])


class Numbers(WordErrors):
    item = NUMBERS
    keeps_excused = True

    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> None:
        super().__init__(truth, output, pairs)
        self._documents = (truth, output)
        self._tables = (pairs.truth, pairs.output)
        self._pairs, self._runs = pairs.comparisons.pairs, pairs.comparisons.runs
        self._joined = tuple(_Joined(len(self._pairs)) for _ in SIDES)
        self.tables = TableCount()

    def add(self, chunk: Chunk) -> None:
        super().add(chunk)
        for block in chunk.blocks:
            if chunk.on_core(block) and block.index in chunk.excused_truth:
                table = chunk.excused_truth[block.index]
                self._join(TRUTH, chunk.truth_numbers[block.index], table, block.text)
        for block in chunk.output.blocks:
            if chunk.on_core(block) and block.index in chunk.excused_output:
                table = chunk.excused_output[block.index]
                stream = chunk.streams[stream_of(block)]
                left = unclaimed(stream, *stream.span[block.index])
                self._join(OUTPUT, chunk.output_numbers[block.index], table, left)

    def score(self) -> float | None:
        self.tables = TableCount()
        for compared_ in self.comparisons():
            self.tables.truth += compared_.truth_words
            self.tables.output += compared_.output_words
            self.tables.errors += compared_.distance
        self.tables.truth -= len(self._joined[TRUTH].words)
        counted = self.counted
        errors = counted.errors + self.tables.errors
        return share(errors, counted.truth + self.tables.truth, counted.output + self.tables.output)

    def comparisons(self) -> Iterator[Comparison]:
        for comparison in range(len(self._pairs)):
            sides = [WordFile(), WordFile()]
            try:
                for side in SIDES:
                    self._write_side(side, comparison, sides[side])
                yield Comparison(
                    truth=self._runs[TRUTH].tables(comparison),
                    output=self._runs[OUTPUT].tables(comparison),
                    truth_words=len(sides[TRUTH]),
                    output_words=len(sides[OUTPUT]),
                    distance=distance(*sides),
                )
            finally:
                for written in sides:
                    written.close()

    def _join(self, side: int, number: int, table: int | None, text: str) -> None:
        if table is None:
            return
        other = OUTPUT - side
        place = bisect_left(self._tables[other], table)
        comparison = self._runs[other].comparison(place)
        self._joined[side].join(comparison, number, number_words(text))

    def _write_side(self, side: int, comparison: int, file: WordFile) -> None:
        joined = self._joined[side]
        blocks = joined.chain(comparison)
        block = next(blocks, None)
        for table in self._runs[side].tables(comparison):
            number = self._tables[side][table]
            while block is not None and block["number"] < number:
                file.add_records(joined.words.read(int(block["first"]), int(block["count"])))
                block = next(blocks, None)
            for word in table_words(self._documents[side].block(number).raw):
                file.add(word)
        while block is not None:
            file.add_records(joined.words.read(int(block["first"]), int(block["count"])))
            block = next(blocks, None)
