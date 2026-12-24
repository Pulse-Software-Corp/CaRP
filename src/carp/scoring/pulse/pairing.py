from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from rapidfuzz import process
from scipy.optimize import linear_sum_assignment

from carp.scoring.pulse.disk_records import DiskRecords
from carp.scoring.pulse.row_assignment import Block, GridOnDisk, assignment

WORKERS: Final = 1
IN_MEMORY_ENTRIES: Final = 250_000
TEXTS_AT_A_TIME: Final = 1024
ENCODING: Final = "utf-8"
SURROGATES: Final = "surrogatepass"

Scorer = Callable[..., float]
Processor = Callable[[str], Sequence[Hashable]]


@dataclass(frozen=True)
class Pair:
    ours: int
    theirs: int
    likeness: float


def paired(likeness: Block, ours: int, theirs: int) -> list[Pair]:
    if not ours or not theirs:
        return []
    if ours * theirs <= IN_MEMORY_ENTRIES:
        grid = likeness(range(ours), range(theirs))
        rows, columns = linear_sum_assignment(-grid)
        return [Pair(int(r), int(c), float(grid[r, c])) for r, c in zip(rows, columns, strict=True)]
    return _from_disk(likeness, ours, theirs)


def _turned(likeness: Block) -> Block:
    def block(rows: range, columns: range) -> NDArray[np.float64]:
        return likeness(columns, rows).T

    return block


def _from_disk(likeness: Block, ours: int, theirs: int) -> list[Pair]:
    tall = ours > theirs
    grid = GridOnDisk(_turned(likeness), theirs, ours) if tall else GridOnDisk(likeness, ours, theirs)
    try:
        rows, columns = assignment(lambda line: -grid.row(line), ours, theirs)
        found = zip(rows.tolist(), columns.tolist(), strict=True)
        return [Pair(r, c, float(grid.row(c)[r] if tall else grid.row(r)[c])) for r, c in found]
    finally:
        grid.close()


class Texts:
    def __init__(self) -> None:
        self._records = DiskRecords()

    def __len__(self) -> int:
        return len(self._records)

    def add(self, text: str) -> None:
        self._records.add([text.encode(ENCODING, SURROGATES)])

    def run(self, numbers: range) -> list[str]:
        return [self._records.read(at).decode(ENCODING, SURROGATES) for at in numbers]


def _runs(numbers: range) -> Iterator[range]:
    for start in range(numbers.start, numbers.stop, TEXTS_AT_A_TIME):
        yield range(start, min(start + TEXTS_AT_A_TIME, numbers.stop))


def text_likeness(ours: Texts, theirs: Texts, scorer: Scorer, processor: Processor | None = None) -> Block:
    def block(rows: range, columns: range) -> NDArray[np.float64]:
        alike = np.empty((len(rows), len(columns)))
        for row_run in _runs(rows):
            mine = ours.run(row_run)
            down = slice(row_run.start - rows.start, row_run.stop - rows.start)
            for column_run in _runs(columns):
                across = slice(column_run.start - columns.start, column_run.stop - columns.start)
                alike[down, across] = process.cdist(
                    mine,
                    theirs.run(column_run),
                    scorer=scorer,
                    processor=processor,
                    dtype=np.float64,
                    workers=WORKERS,
                )
        return alike

    return block
