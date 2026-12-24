from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from bs4 import BeautifulSoup, Tag
from numpy.typing import NDArray
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.pairing import WORKERS, paired
from carp.scoring.pulse.row_assignment import Block
from carp.scoring.pulse.text.cells import (
    CELL_TAGS,
    COLUMN_SPAN,
    PARSER,
    ROW_SPAN,
    ROW_TAG,
    compared,
    span,
)

EXPONENT: Final = 7
EMPTY: Final = "[NULL]"
EMPTY_MARKS: Final = frozenset({"", "-", "\u2013", "\u2014", "...", "\u2026", "--", "---"})
_DASHES: Final = re.compile("[\u2012\u2013\u2014\u2015\u2212]")
NO_BREAK_SPACE: Final = "\xa0"
_SPACES: Final = re.compile(r"\s+")
RIGHT: Final = "RIGHT"
BELOW: Final = "BELOW"
DIRECTIONS: Final = (RIGHT, BELOW)
ROW_SPAN_LIMIT: Final = 65534
COLUMN_SPAN_LIMIT: Final = 1000

Key = tuple[str, str]


def _normal(text: str) -> str:
    trimmed = text.strip()
    if trimmed.lower() in EMPTY_MARKS or not trimmed.replace(" ", "").replace(NO_BREAK_SPACE, ""):
        return EMPTY
    return _SPACES.sub(" ", _DASHES.sub("-", trimmed).replace(NO_BREAK_SPACE, " ")).strip()


def _alike(ours: str, theirs: str) -> float:
    if EMPTY in (ours, theirs):
        return float(ours == theirs)
    longer = max(len(ours), len(theirs))
    return (1.0 - Levenshtein.distance(ours, theirs) / longer) ** EXPONENT


@dataclass
class _Grid:
    texts: list[str] = field(default_factory=list)
    at: dict[tuple[int, int], int] = field(default_factory=dict)
    hanging: dict[int, tuple[int, int]] = field(default_factory=dict)

    def carry(self, row: int, column: int) -> int:
        while column in self.hanging:
            cell, left = self.hanging[column]
            self.at[(row, column)] = cell
            if left == 1:
                del self.hanging[column]
            else:
                self.hanging[column] = (cell, left - 1)
            column += 1
        return column

    def lay(self, cell: Tag, row: int, column: int, rows: int) -> int:
        down = min(span(cell, ROW_SPAN), ROW_SPAN_LIMIT)
        across = min(span(cell, COLUMN_SPAN), COLUMN_SPAN_LIMIT)
        down = max(1, rows - row) if down == 0 else down
        across = 1 if across == 0 else across
        index = len(self.texts)
        self.texts.append(cell.get_text().strip())
        for step_down in range(down):
            for step_across in range(across):
                self.at[(row + step_down, column + step_across)] = index
        if down > 1:
            for step_across in range(across):
                self.hanging[column + step_across] = (index, down - 1)
        return column + across


def _grid(table: str) -> _Grid:
    grid = _Grid()
    rows = [row for row in BeautifulSoup(table, PARSER).find_all(ROW_TAG) if isinstance(row, Tag)]
    for number, row in enumerate(rows):
        column = grid.carry(number, 0)
        for cell in row.find_all(CELL_TAGS, recursive=False):
            if isinstance(cell, Tag):
                column = grid.lay(cell, number, grid.carry(number, column), len(rows))
        grid.carry(number, column)
    return grid


@dataclass(frozen=True)
class _Table:
    first: str
    edges: dict[str, list[Key]]

    def __len__(self) -> int:
        return sum(len(keys) for keys in self.edges.values())


def _table(table: str) -> _Table:
    grid = _grid(table)
    normal = [_normal(text) for text in grid.texts]
    rows = max((row for row, _ in grid.at), default=-1) + 1
    columns = max((column for _, column in grid.at), default=-1) + 1
    seen: set[tuple[int, int, str]] = set()
    edges: dict[str, list[Key]] = {direction: [] for direction in DIRECTIONS}
    for here in ((row, column) for row in range(rows) for column in range(columns)):
        if here not in grid.at:
            continue
        cell = grid.at[here]
        for direction, there in ((RIGHT, (here[0], here[1] + 1)), (BELOW, (here[0] + 1, here[1]))):
            link = (cell, grid.at.get(there, cell), direction)
            if link[0] != link[1] and link not in seen:
                seen.add(link)
                edges[direction].append((normal[link[0]], normal[link[1]]))
    return _Table(grid.texts[0] if grid.texts else "", edges)


def _alike_grid(ours: list[str], theirs: list[str]) -> NDArray[np.float64]:
    distance = process.cdist(ours, theirs, scorer=Levenshtein.distance, dtype=np.int64, workers=WORKERS)
    our_lengths = np.array([len(text) for text in ours])[:, None]
    their_lengths = np.array([len(text) for text in theirs])[None, :]
    alike: NDArray[np.float64] = (1.0 - distance / np.maximum(our_lengths, their_lengths)) ** EXPONENT
    our_empty = np.array([text == EMPTY for text in ours])[:, None]
    their_empty = np.array([text == EMPTY for text in theirs])[None, :]
    alike[our_empty | their_empty] = 0.0
    alike[our_empty & their_empty] = 1.0
    return alike


def _edge_likeness(ours: list[Key], theirs: list[Key]) -> Block:
    def block(rows: range, columns: range) -> NDArray[np.float64]:
        mine, others = [ours[at] for at in rows], [theirs[at] for at in columns]
        sources = _alike_grid([key[0] for key in mine], [key[0] for key in others])
        return sources * _alike_grid([key[1] for key in mine], [key[1] for key in others])

    return block


def _matched(ours: list[Key], theirs: list[Key]) -> float:
    spare = Counter(theirs)
    left: list[Key] = []
    for key in ours:
        if spare[key]:
            spare[key] -= 1
        else:
            left.append(key)
    rest = list(spare.elements())
    matched = float(len(ours) - len(left))
    for pair in paired(_edge_likeness(left, rest), len(left), len(rest)):
        matched += pair.likeness
    return matched


def tlag(truth: str, output: str) -> float:
    ours, theirs = _table(truth), _table(output)
    if not len(ours) and not len(theirs):
        return _alike(_normal(ours.first), _normal(theirs.first))
    if not len(ours) or not len(theirs):
        return 0.0
    matched = 0.0
    for direction in DIRECTIONS:
        matched += _matched(ours.edges[direction], theirs.edges[direction])
    precision, recall = matched / len(theirs), matched / len(ours)
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


class Tables:
    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> None:
        self._truth = truth
        self._output = output
        self._pairs = pairs

    def add(self, _chunk: Chunk) -> None:
        pass

    def score(self) -> float | None:
        pairs = self._pairs
        if not pairs.truth:
            return 0.0 if pairs.output else None
        total = 0.0
        for ours, theirs in pairs.pairs:
            truth = compared(self._truth.block(pairs.truth[ours]).raw)
            total += tlag(truth, compared(self._output.block(pairs.output[theirs]).raw))
        return total / (len(pairs.truth) + len(pairs.output) - len(pairs.pairs))
