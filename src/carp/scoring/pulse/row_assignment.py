from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

BLOCK_ENTRIES: Final = 1 << 18
ENTRY_BYTES: Final = 8
FREE: Final = -1

Line = Callable[[int], NDArray[np.float64]]
Block = Callable[[range, range], NDArray[np.float64]]


@dataclass
class _Search:
    rows: int
    columns: int
    row_price: NDArray[np.float64] = field(init=False)
    column_price: NDArray[np.float64] = field(init=False)
    column_of: NDArray[np.int64] = field(init=False)
    row_of: NDArray[np.int64] = field(init=False)
    came_from: NDArray[np.int64] = field(init=False)
    shortest: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.row_price = np.zeros(self.rows)
        self.column_price = np.zeros(self.columns)
        self.column_of = np.full(self.rows, FREE, dtype=np.int64)
        self.row_of = np.full(self.columns, FREE, dtype=np.int64)
        self.came_from = np.full(self.columns, FREE, dtype=np.int64)
        self.shortest = np.empty(self.columns)


def _checked(costs: NDArray[np.float64]) -> NDArray[np.float64]:
    if np.isnan(costs).any() or np.isneginf(costs).any():
        raise ValueError("matrix contains invalid numeric entries")
    return costs


def _next_column(open_columns: NDArray[np.int64], search: _Search) -> tuple[int, float]:
    costs = search.shortest[open_columns]
    lowest = float(costs.min())
    if lowest == np.inf:
        raise ValueError("cost matrix is infeasible")
    tied = np.flatnonzero(costs == lowest)
    later = tied[1:]
    free = later[search.row_of[open_columns[later]] == FREE]
    return int(free[-1] if len(free) else tied[0]), lowest


def _cheapest_path(costs: Line, row: int, search: _Search) -> tuple[int, float, list[int], list[int]]:
    remaining = np.arange(search.columns - 1, -1, -1, dtype=np.int64)
    count = search.columns
    search.shortest[:] = np.inf
    cost, sink, current = 0.0, FREE, row
    rows: list[int] = []
    columns: list[int] = []
    while sink == FREE:
        rows.append(current)
        line = _checked(costs(current)) if current == row else costs(current)
        open_columns = remaining[:count]
        reduced = cost + line[open_columns] - search.row_price[current]
        reduced -= search.column_price[open_columns]
        lower = reduced < search.shortest[open_columns]
        search.came_from[open_columns[lower]] = current
        search.shortest[open_columns[lower]] = reduced[lower]
        place, cost = _next_column(open_columns, search)
        column = int(open_columns[place])
        if search.row_of[column] == FREE:
            sink = column
        else:
            current = int(search.row_of[column])
        columns.append(column)
        count -= 1
        remaining[place] = remaining[count]
    return sink, cost, rows, columns


def _augment(search: _Search, sink: int, row: int) -> None:
    column = sink
    while True:
        holder = int(search.came_from[column])
        search.row_of[column] = holder
        column, search.column_of[holder] = int(search.column_of[holder]), column
        if holder == row:
            return


def _columns(costs: Line, rows: int, columns: int) -> NDArray[np.int64]:
    search = _Search(rows, columns)
    for row in range(rows):
        sink, cost, seen_rows, seen_columns = _cheapest_path(costs, row, search)
        search.row_price[row] += cost
        others = np.array([seen for seen in seen_rows if seen != row], dtype=np.int64)
        search.row_price[others] += cost - search.shortest[search.column_of[others]]
        passed = np.array(seen_columns, dtype=np.int64)
        search.column_price[passed] -= cost - search.shortest[passed]
        _augment(search, sink, row)
    return search.column_of


def assignment(line: Line, rows: int, columns: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if rows <= columns:
        return np.arange(rows, dtype=np.int64), _columns(line, rows, columns)
    turned = _columns(line, columns, rows)
    order = np.argsort(turned, kind="stable")
    return turned[order], order.astype(np.int64)


def blocks(rows: int, columns: int) -> Iterator[tuple[range, range]]:
    if columns <= BLOCK_ENTRIES:
        step = BLOCK_ENTRIES // max(1, columns)
        for start in range(0, rows, step):
            yield range(start, min(start + step, rows)), range(columns)
        return
    for row in range(rows):
        for start in range(0, columns, BLOCK_ENTRIES):
            yield range(row, row + 1), range(start, min(start + BLOCK_ENTRIES, columns))


class GridOnDisk:
    def __init__(self, block: Block, rows: int, columns: int) -> None:
        self._file = tempfile.TemporaryFile()
        self._width = columns
        try:
            for these_rows, these_columns in blocks(rows, columns):
                values = np.ascontiguousarray(block(these_rows, these_columns), dtype=np.float64)
                self._file.write(values.tobytes())
        except BaseException:
            self._file.close()
            raise

    def row(self, index: int) -> NDArray[np.float64]:
        self._file.seek(index * self._width * ENTRY_BYTES)
        return np.frombuffer(self._file.read(self._width * ENTRY_BYTES), dtype=np.float64)

    def close(self) -> None:
        self._file.close()
