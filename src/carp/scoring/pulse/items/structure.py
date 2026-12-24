from __future__ import annotations

from collections.abc import Collection
from typing import Final

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import HEADINGS, TYPES, Block
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.stream import main_owner

LEVELS: Final = 6


class OpenHeadings:
    def __init__(self) -> None:
        self._open: list[int | None] = [None] * LEVELS

    def open(self, level: int, shared: int | None) -> int | None:
        above = next((held for held in reversed(self._open[: level - 1]) if held is not None), None)
        self._open[level - 1] = shared
        self._open[level:] = [None] * (LEVELS - level)
        return above


def _levelled(block: Block) -> bool:
    return block.category in HEADINGS and block.level > 0


def _holders(chunk: Chunk) -> dict[int, int]:
    holders = {}
    for index, place in chunk.places.items():
        holder = main_owner(chunk.streams[place.stream], place.start, place.end)
        if holder is not None:
            holders[index] = holder
    return holders


class Structure:
    def __init__(self, _truth: DocumentOnDisk, _output: DocumentOnDisk, _pairs: object) -> None:
        self.found = 0
        self.paired = 0
        self.missing = 0
        self.made_up = 0
        self.right = 0
        self._truth_open = OpenHeadings()
        self._output_open = OpenHeadings()
        self._above: dict[int, int | None] = {}

    def add(self, chunk: Chunk) -> None:
        truth, output = chunk.truth.blocks, chunk.output.blocks
        left = chunk.unmatched
        holders = _holders(chunk) | left.pairs
        self.missing += len(left.missing)
        self.made_up += len(left.made_up)
        shared = {
            held
            for index, held in holders.items()
            if _levelled(truth[index]) and output[held].category in HEADINGS
        }
        met: set[int] = set()
        for block in chunk.blocks:
            if block.page > chunk.last:
                break
            holder = holders.get(block.index)
            right = self._count(chunk, block, holder, shared, met) if chunk.on_core(block) else None
            if right is not None:
                self.paired += block.index in left.pairs
                self.found += block.index not in left.pairs
                self.right += right
            if holder is not None:
                met.add(holder)
        later = {
            chunk.output_numbers[held]
            for index, held in holders.items()
            if truth[index].page > chunk.last and _levelled(truth[index])
        }
        self._above = {number: above for number, above in self._above.items() if number in later}

    def _count(
        self, chunk: Chunk, block: Block, holder: int | None, shared: Collection[int], met: set[int]
    ) -> bool | None:
        through = chunk.output_numbers[holder] if holder is not None and holder in shared else None
        truth_above = self._truth_open.open(block.level, through) if _levelled(block) else None
        if holder is None:
            return None
        held, number = chunk.output.blocks[holder], chunk.output_numbers[holder]
        if holder not in met and _levelled(held):
            self._above[number] = self._output_open.open(held.level, through)
        right = TYPES[block.category] == TYPES[held.category]
        if right and _levelled(block) and held.category in HEADINGS:
            right = truth_above == (self._above[number] if held.level else None)
        return right

    def score(self) -> float | None:
        graded = self.found + self.paired + self.missing + self.made_up
        return self.right / graded if graded else None
