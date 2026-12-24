from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Protocol

from carp.scoring.pulse.disk_document import DocumentOnDisk, read_document
from carp.scoring.pulse.interfaces import ItemScores
from carp.scoring.pulse.items.checkboxes import Checkboxes
from carp.scoring.pulse.items.formulas import Formulas
from carp.scoring.pulse.items.layout import Layout
from carp.scoring.pulse.items.numbers import Numbers
from carp.scoring.pulse.items.paragraphs import Paragraphs
from carp.scoring.pulse.items.structure import Structure
from carp.scoring.pulse.items.tables import Tables
from carp.scoring.pulse.items.text_styles import TextStyles
from carp.scoring.pulse.items.words import Words
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.passes import matched
from carp.scoring.pulse.matching.table_pairs import TablePairs, table_pairs
from carp.scoring.pulse.matching.window import Stop


class Item(Protocol):
    def add(self, chunk: Chunk) -> None: ...

    def score(self) -> float | None: ...


ITEMS: Final[Mapping[str, Callable[[DocumentOnDisk, DocumentOnDisk, TablePairs], Item]]] = {
    "words": Words,
    "layout": Layout,
    "tables": Tables,
    "structure": Structure,
    "text_styles": TextStyles,
    "formulas": Formulas,
    "numbers": Numbers,
    "checkboxes": Checkboxes,
    "paragraphs": Paragraphs,
}


class ParseGrader:
    def grade(self, truth: Path, output: Path, stop: Stop) -> ItemScores:
        ours, theirs = read_document(truth, output=False), read_document(output, output=True)
        pairs = table_pairs(ours, theirs)
        items: dict[str, Item] = {name: made(ours, theirs, pairs) for name, made in ITEMS.items()}
        for chunk in matched(ours, theirs, stop, pairs=pairs).chunks:
            for item in items.values():
                item.add(chunk)
        scores: ItemScores = {}
        for name, item in items.items():
            score = item.score()
            if score is not None:
                scores[name] = score
        return scores
