from __future__ import annotations

import tempfile
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

RECORD: Final = 16
SHORT: Final = RECORD - 1
LONG: Final = 0xFF
HASH_BYTES: Final = 8
SECOND_HASH_BYTES: Final = SHORT - HASH_BYTES
SALT: Final = "\x00"
ENCODING: Final = "utf-8"
SURROGATES: Final = "surrogatepass"
HALVES: Final = np.dtype("<u8")
BLOCK: Final = 65536
BLOCKS: Final = 2
FIRST_RUN: Final = 64
DIAGONALS_AT_ONCE: Final = 8192
WRITTEN: Final = 4096
UNREACHED: Final = -(1 << 62)
_SIXTY_FOUR_BITS: Final = (1 << 64) - 1
_SECOND_BITS: Final = (1 << (8 * SECOND_HASH_BYTES)) - 1

Records = NDArray[np.uint64]


def record(word: str) -> bytes:
    kept = word.encode(ENCODING, SURROGATES)
    if len(kept) <= SHORT:
        return kept.ljust(SHORT, b"\x00") + bytes((len(kept),))
    first = (hash(word) & _SIXTY_FOUR_BITS).to_bytes(HASH_BYTES, "little")
    second = (hash(SALT + word) & _SECOND_BITS).to_bytes(SECOND_HASH_BYTES, "little")
    return first + second + bytes((LONG,))


class WordFile:
    def __init__(self) -> None:
        self._file = tempfile.TemporaryFile()
        self._waiting: list[bytes] = []
        self._count = 0
        self._written = 0
        self._held: OrderedDict[int, Records] = OrderedDict()

    def __len__(self) -> int:
        return self._count

    def add(self, word: str) -> None:
        self.add_records(record(word))

    def add_records(self, records: bytes) -> None:
        self._waiting.append(records)
        self._count += len(records) // RECORD
        if self._count - self._written >= WRITTEN:
            self._write()

    def read(self, first: int, count: int) -> bytes:
        self._write()
        self._file.seek(first * RECORD)
        return self._file.read(count * RECORD)

    def close(self) -> None:
        self._file.close()

    def run(self, start: int, most: int) -> Records:
        number, offset = divmod(start, BLOCK)
        return self._block(number)[offset : offset + most]

    def at(self, places: NDArray[np.int64]) -> Records:
        found = np.empty((len(places), 2), dtype=HALVES)
        blocks = places // BLOCK
        order = np.argsort(blocks, kind="stable")
        ordered = blocks[order]
        starts = np.flatnonzero(np.diff(ordered, prepend=-1))
        ends = [*starts[1:].tolist(), len(order)]
        for start, end, number in zip(starts.tolist(), ends, ordered[starts].tolist(), strict=True):
            run = order[start:end]
            found[run] = self._block(number)[places[run] - number * BLOCK]
        return found

    def _write(self) -> None:
        if self._waiting:
            self._file.seek(self._written * RECORD)
            self._file.write(b"".join(self._waiting))
            self._waiting, self._written = [], self._count
            self._held.clear()

    def _block(self, number: int) -> Records:
        self._write()
        if number in self._held:
            self._held.move_to_end(number)
            return self._held[number]
        data = self.read(number * BLOCK, BLOCK)
        records = np.frombuffer(data, dtype=HALVES).reshape(-1, 2)
        self._held[number] = records
        if len(self._held) > BLOCKS:
            self._held.popitem(last=False)
        return records


class Words(Protocol):
    def __len__(self) -> int: ...

    def run(self, start: int, most: int) -> Records: ...

    def at(self, places: NDArray[np.int64]) -> Records: ...


class Chain:
    def __init__(self, parts: Sequence[Words]) -> None:
        self._parts = [part for part in parts if len(part)]
        self._ends = np.cumsum([len(part) for part in self._parts], dtype=np.int64)

    def __len__(self) -> int:
        return int(self._ends[-1]) if self._parts else 0

    def run(self, start: int, most: int) -> Records:
        which = bisect_right(self._ends, start)
        first = int(self._ends[which - 1]) if which else 0
        return self._parts[which].run(start - first, most)

    def at(self, places: NDArray[np.int64]) -> Records:
        found = np.empty((len(places), 2), dtype=HALVES)
        which = np.searchsorted(self._ends, places, side="right")
        for part in np.unique(which).tolist():
            here = which == part
            first = int(self._ends[part - 1]) if part else 0
            found[here] = self._parts[part].at(places[here] - first)
        return found


class Backward:
    def __init__(self, words: Words) -> None:
        self._words = words

    def __len__(self) -> int:
        return len(self._words)

    def run(self, start: int, most: int) -> Records:
        stop = len(self._words) - start
        first = max(0, stop - most)
        found = self._words.run(first, stop - first)
        while first + len(found) < stop:
            first += len(found)
            found = self._words.run(first, stop - first)
        return found[::-1]

    def at(self, places: NDArray[np.int64]) -> Records:
        return self._words.at(len(self._words) - 1 - places)


def agreed(ours: Words, theirs: Words, mine: int, other: int, most: int | None = None) -> int:
    agreed, run = 0, FIRST_RUN
    most = min(len(ours) - mine, len(theirs) - other, *(() if most is None else (most,)))
    while agreed < most:
        these = ours.run(mine + agreed, min(run, most - agreed))
        those = theirs.run(other + agreed, len(these))
        these = these[: len(those)]
        differ = np.flatnonzero((these != those).any(axis=1))
        if differ.size:
            return agreed + int(differ[0])
        agreed, run = agreed + len(these), min(2 * run, BLOCK)
    return agreed


def _around(reach: NDArray[np.int64], low: int, first: int, count: int) -> NDArray[np.int64]:
    found = np.full(count, UNREACHED, dtype=np.int64)
    start, end = max(first, low), min(first + count, low + len(reach))
    if start < end:
        found[start - first : end - first] = reach[start - low : end - low]
    return found


def _furthest(
    ours: Words, theirs: Words, before: NDArray[np.int64], diagonals: NDArray[np.int64]
) -> NDArray[np.int64]:
    n, m = len(ours), len(theirs)
    furthest = np.maximum(np.maximum(before[1:-1] + 1, before[:-2]), before[2:] + 1)
    np.minimum(furthest, np.minimum(n, m - diagonals), out=furthest)
    open_ = np.flatnonzero((furthest >= 0) & (furthest < n) & (furthest + diagonals < m))
    if open_.size:
        mine = furthest[open_]
        same = (ours.at(mine) == theirs.at(mine + diagonals[open_])).all(axis=1)
        for at in open_[same].tolist():
            place = int(furthest[at]) + 1
            furthest[at] = place + agreed(ours, theirs, place, place + int(diagonals[at]))
    furthest[furthest < 0] = UNREACHED
    return furthest


def _step(
    ours: Words, theirs: Words, reach: NDArray[np.int64], low: int, errors: int
) -> tuple[int, NDArray[np.int64]]:
    first, last = max(-errors, -len(ours)), min(errors, len(theirs))
    furthest = np.empty(last - first + 1, dtype=np.int64)
    for start in range(0, len(furthest), DIAGONALS_AT_ONCE):
        count = min(DIAGONALS_AT_ONCE, len(furthest) - start)
        before = _around(reach, low, first + start - 1, count + 2)
        diagonals = np.arange(first + start, first + start + count, dtype=np.int64)
        furthest[start : start + count] = _furthest(ours, theirs, before, diagonals)
    return first, furthest


class Search:
    def __init__(self, ours: Words, theirs: Words) -> None:
        self._ours, self._theirs = ours, theirs
        self._low, self._reach = 0, np.zeros(1, dtype=np.int64)
        self.errors = 0 if len(ours) and len(theirs) else max(len(ours), len(theirs))
        self.reached = not (len(ours) and len(theirs))
        if not self.reached:
            self._reach[0] = agreed(ours, theirs, 0, 0)
            self._settle()

    @property
    def least(self) -> int:
        if self.reached:
            return self.errors
        return max(self.errors + 1, abs(len(self._ours) - len(self._theirs)))

    def further(self) -> None:
        if not self.reached:
            self.errors += 1
            found = _step(self._ours, self._theirs, self._reach, self._low, self.errors)
            self._low, self._reach = found
            self._settle()

    def finish(self) -> int:
        while not self.reached:
            self.further()
        return self.errors

    def _settle(self) -> None:
        goal = len(self._theirs) - len(self._ours) - self._low
        reach = self._reach
        self.reached = 0 <= goal < len(reach) and bool(reach[goal] >= len(self._ours))


def distance(ours: Words, theirs: Words) -> int:
    return Search(ours, theirs).finish()
