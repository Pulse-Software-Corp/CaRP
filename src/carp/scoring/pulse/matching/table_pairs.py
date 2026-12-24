from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final

from rapidfuzz import fuzz

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import TABLE
from carp.scoring.pulse.pairing import Texts, paired, text_likeness
from carp.scoring.pulse.table_comparisons import Comparisons, compared
from carp.scoring.pulse.text.cells import cell_texts, cleaned_table

TABLE_PAIR_BAR: Final = 30
COMPARED_CHARACTERS: Final = 4000
_NUMBERS: Final = "I"


@dataclass(frozen=True)
class TablePairs:
    truth: Sequence[int]
    output: Sequence[int]
    pairs: tuple[tuple[int, int], ...]
    documents: tuple[DocumentOnDisk, DocumentOnDisk]

    @cached_property
    def comparisons(self) -> Comparisons:
        return compared(self.documents, (self.truth, self.output), self.pairs)


def _compared_text(content: str) -> str:
    return " ".join(cell_texts(cleaned_table(content)))[:COMPARED_CHARACTERS]


def _tables(document: DocumentOnDisk) -> tuple[array[int], Texts]:
    numbers, texts = array(_NUMBERS), Texts()
    for number in range(len(document)):
        block = document.block(number)
        if block.category == TABLE:
            numbers.append(number)
            texts.add(_compared_text(block.raw))
    return numbers, texts


def table_pairs(truth: DocumentOnDisk, output: DocumentOnDisk) -> TablePairs:
    (ours, our_texts), (theirs, their_texts) = _tables(truth), _tables(output)
    likeness = text_likeness(our_texts, their_texts, fuzz.token_sort_ratio)
    found = paired(likeness, len(ours), len(theirs))
    pairs = tuple((pair.ours, pair.theirs) for pair in found if pair.likeness >= TABLE_PAIR_BAR)
    return TablePairs(ours, theirs, pairs, (truth, output))
