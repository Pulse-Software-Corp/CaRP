from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from rapidfuzz.distance import Levenshtein

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import FORMULA
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.pairing import Pair, Texts, paired, text_likeness
from carp.scoring.pulse.text.latex import lines

PAIR_BAR: Final = 0.5
SEPARATOR: Final = "\n"


@dataclass(frozen=True)
class LinePairs:
    truth: int
    output: int
    pairs: tuple[Pair, ...]


def formula_lines(document: DocumentOnDisk) -> Iterator[list[str]]:
    for number in range(len(document)):
        block = document.block(number)
        if block.category == FORMULA:
            yield from lines(block.raw)


def _kept(truth: DocumentOnDisk, output: DocumentOnDisk) -> tuple[Texts, Texts]:
    kept = Texts(), Texts()
    for side, document in zip(kept, (truth, output), strict=True):
        for line in formula_lines(document):
            side.add(SEPARATOR.join(line))
    return kept


def _tokens(kept: str) -> list[str]:
    return kept.split(SEPARATOR)


def line_pairs(truth: DocumentOnDisk, output: DocumentOnDisk) -> LinePairs:
    ours, theirs = _kept(truth, output)
    likeness = text_likeness(ours, theirs, Levenshtein.normalized_similarity, _tokens)
    found = paired(likeness, len(ours), len(theirs))
    return LinePairs(len(ours), len(theirs), tuple(pair for pair in found if pair.likeness >= PAIR_BAR))


class Formulas:
    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, _pairs: TablePairs) -> None:
        self._truth = truth
        self._output = output

    def add(self, _chunk: Chunk) -> None:
        pass

    def score(self) -> float | None:
        found = line_pairs(self._truth, self._output)
        if not found.truth:
            return 0.0 if found.output else None
        total = 0.0
        for pair in found.pairs:
            total += pair.likeness
        return total / max(found.truth, found.output)
