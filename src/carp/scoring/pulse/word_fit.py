from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.word_distance import (
    BLOCK,
    FIRST_RUN,
    Records,
    Words,
    agreed,
)

FILTER_BITS: Final = 25
SEEN_BITS: Final = 20
MANY: Final = 3
SPAN: Final = 64
FAR: Final = (1 << 31) - 1
WRONG: Final = 1
DROPPED: Final = 2
SEVERAL: Final = 8
NEAR: Final = 256
FEW: Final = 16
KEPT: Final = 4096
CHUNK: Final = 1024
WIDE: Final = 8

Reading = tuple[tuple[int, ...], int]
START: Final[Reading] = ((0,) * (WIDE + 1), 0)

_MIX: Final = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F))


def _mixed(records: Records) -> NDArray[np.uint64]:
    return (records[:, 0] * _MIX[0]) ^ (records[:, 1] * _MIX[1])


def _bits(mixed: NDArray[np.uint64], shift: np.uint64) -> NDArray[np.intp]:
    three = (mixed, mixed * _MIX[1], mixed * _MIX[0])
    at: NDArray[np.intp] = np.stack([one >> shift for one in three], axis=1).astype(np.intp)
    return at


def _mask(at: NDArray[np.intp]) -> NDArray[np.uint8]:
    masks: NDArray[np.uint8] = (1 << (at & 7)).astype(np.uint8)
    return masks


class Known:
    def __init__(self, words: Words) -> None:
        self._words = words
        self._places: dict[bytes, NDArray[np.int64] | None] = {}
        filter_bits = min(FILTER_BITS, max(6, (64 * len(words)).bit_length()))
        seen_bits = min(SEEN_BITS, max(3, (4 * len(words)).bit_length()))
        self._shifts = np.uint64(64 - filter_bits), np.uint64(64 - seen_bits)
        self._filter = np.zeros(1 << (filter_bits - 3), dtype=np.uint8)
        self._first = np.full(1 << seen_bits, FAR, dtype=np.int32)
        self._last = np.full(1 << seen_bits, -1, dtype=np.int32)
        self._spans = np.zeros(1 << seen_bits, dtype=np.int16)
        first = 0
        while first < len(words):
            mixed = _mixed(words.run(first, BLOCK))
            at = _bits(mixed, self._shifts[0]).ravel()
            np.bitwise_or.at(self._filter, at >> 3, _mask(at))
            spans = np.minimum((first + np.arange(len(mixed))) // SPAN, FAR).astype(np.int32)
            seen = (mixed >> self._shifts[1]).astype(np.intp)
            both = np.unique((seen.astype(np.int64) << 32) | spans)
            new = both[(both & FAR) != self._last[both >> 32]] >> 32
            np.add.at(self._spans, new, 1)
            np.minimum(self._spans, MANY, out=self._spans)
            np.minimum.at(self._first, seen, spans)
            np.maximum.at(self._last, seen, spans)
            first += len(mixed)

    def holds(self, records: Records) -> NDArray[np.bool_]:
        at = _bits(_mixed(records), self._shifts[0])
        held: NDArray[np.bool_] = ((self._filter[at >> 3] & _mask(at)) != 0).all(axis=1)
        return held

    def between(self, word: Records) -> tuple[int, int]:
        first, last, _ = self._seen(word)
        if last < 0:
            return 0, 0
        size = len(self._words)
        return first * SPAN, size if last >= FAR else min(size, (last + 1) * SPAN)

    def _seen(self, word: Records) -> tuple[int, int, int]:
        seen = int(_mixed(word)[0] >> self._shifts[1])
        return int(self._first[seen]), int(self._last[seen]), int(self._spans[seen])

    def strangers(self, words: Words, among: tuple[int, int] | None = None) -> int:
        first, stop = among or (0, len(words))
        count, through = 0, list[Records]()
        while first < stop:
            records = words.run(first, min(BLOCK, stop - first))
            held = self.holds(records)
            count += len(records) - int(np.count_nonzero(held))
            if len(through) <= SEVERAL:
                through += [records[at : at + 1] for at in np.flatnonzero(held)[: SEVERAL + 1]]
            first += len(records)
        if len(through) > SEVERAL:
            return count
        for word in through:
            if self.later(word, 0, len(self._words)) < len(self._words):
                break
            count += 1
        return count

    def later(self, word: Records, start: int, stop: int) -> int:
        first, last = self.between(word)
        low, high = max(start, first), min(stop, last)
        key = word.tobytes()
        if high - low > NEAR and key not in self._places:
            if len(self._places) >= KEPT:
                self._places.clear()
            found = self._read_for(word, first, min(last, first + SPAN), FEW + 1)
            rest = max(first + SPAN, last - SPAN) if self._seen(word)[2] < MANY else first + SPAN
            found = np.concatenate((found, self._read_for(word, rest, last, FEW + 1)))
            self._places[key] = found if len(found) <= FEW else None
        places = self._places.get(key) if high - low > NEAR else None
        if places is None:
            return int(next(iter(self._read_for(word, low, high, 1)), stop))
        at = int(np.searchsorted(places, start))
        return int(places[at]) if at < len(places) and places[at] < stop else stop

    def _read_for(self, word: Records, first: int, stop: int, most: int) -> NDArray[np.int64]:
        found, run = np.empty(0, dtype=np.int64), FIRST_RUN
        while first < stop and len(found) < most:
            records = self._words.run(first, min(run, stop - first))
            hits = first + np.flatnonzero((records == word).all(axis=1))
            found = np.concatenate((found, hits))
            first, run = first + len(records), min(2 * run, BLOCK)
        return found[:most]


class Fit:
    def __init__(self, theirs: Words, known: Known, ends: NDArray[np.int64]) -> None:
        self._theirs, self._known = theirs, known
        self._ends = ends

    def read(self, ours: Words, start: int = 0, stop: int | None = None) -> None:
        mine, stop = start, len(ours) if stop is None else stop
        while mine < stop:
            mine += self._together(ours, mine, stop) or self._one(ours.run(mine, 1))

    def ended(self) -> tuple[NDArray[np.int64], int] | None:
        reached = np.flatnonzero(self._ends <= len(self._theirs))
        return (self._ends[int(reached[0]) :], int(reached[0])) if reached.size else None

    def _together(self, ours: Words, mine: int, stop: int) -> int:
        live = np.flatnonzero(self._ends <= len(self._theirs))
        if not live.size:
            return stop - mine
        ends = self._ends[int(live[0]) :]
        apart = ends[:-DROPPED] - ends[DROPPED:]
        places = np.unique(np.concatenate((ends[:DROPPED], ends[DROPPED:][apart > 1])))
        if len(places) > SEVERAL:
            return 0
        run, step = 0, FIRST_RUN
        while step and run < stop - mine:
            step = min(max(FIRST_RUN, run), stop - mine - run)
            runs = [agreed(ours, self._theirs, mine + run, int(at) + run, step) for at in places]
            run, step = run + min(runs), step if min(runs) == step else 0
        moved = ends + run
        most = min(run, (len(ends) - 1) // DROPPED) if (apart == 0).any() else 0
        for dropped in range(1, most + 1):
            later = ends[: -DROPPED * dropped] + (run - dropped)
            np.minimum(moved[DROPPED * dropped :], later, out=moved[DROPPED * dropped :])
        ends[:] = moved
        return run

    def _one(self, word: Records) -> int:
        old, size = self._ends, len(self._theirs)
        new = np.full(len(old), size + 1, dtype=np.int64)
        open_ = np.flatnonzero(old < size)
        agree = np.zeros(0, dtype=np.bool_)
        if open_.size:
            agree = (self._theirs.at(old[open_]) == word).all(axis=1)
        new[open_[agree]] = old[open_[agree]] + 1
        new[WRONG:] = np.minimum(new[WRONG:], np.where(old[:-WRONG] < size, old[:-WRONG] + 1, size + 1))
        new[DROPPED:] = np.minimum(new[DROPPED:], old[:-DROPPED])
        missed = open_[~agree]
        self._later(word, missed[new[missed] - old[missed] > 2], new)
        self._ends = new
        return 1

    def _later(self, word: Records, costs: NDArray[np.intp], new: NDArray[np.int64]) -> None:
        size = len(self._theirs)
        for cost in costs.tolist():
            stop = min(int(new[cost]) - 1, size)
            place = self._known.later(word, int(self._ends[cost]) + 1, stop)
            if place < stop:
                new[cost] = place + 1


def fit(
    ours: Words,
    theirs: Words,
    known: Known,
    costs: tuple[int, int],
    words: tuple[int, int] | None = None,
) -> int | None:
    least, most = costs
    start, stop = words or (0, len(ours))
    reach = min(least, most)
    while most >= 0:
        search = Fit(theirs, known, np.zeros(reach + 1, dtype=np.int64))
        search.read(ours, start, stop)
        found = search.ended()
        if found is not None or reach >= most:
            return None if found is None else found[1]
        reach = min(2 * reach + 1, most)
    return None


def unread(theirs: Words, known: Known, most: int) -> Fit:
    return Fit(theirs, known, np.zeros(most + 1, dtype=np.int64))


def frontier(ours: Words, theirs: Words, known: Known, least: int, wide: int) -> Reading:
    reach = least + wide
    while True:
        search = unread(theirs, known, reach)
        search.read(ours)
        found = search.ended()
        if found is not None and found[1] + wide <= reach:
            return tuple(found[0][: wide + 1].tolist()), found[1]
        reach = 2 * reach + 1 if found is None else found[1] + wide


def onward(ours: Words, theirs: Words, known: Known, after: Reading) -> int | None:
    search = Fit(theirs, known, np.array(after[0], dtype=np.int64))
    search.read(ours)
    found = search.ended()
    return None if found is None else after[1] + found[1]


def joined(first: Reading, last: Reading, size: int) -> int | None:
    ends = np.add.outer(np.array(first[0], dtype=np.int64), np.array(last[0], dtype=np.int64))
    costs = np.add.outer(np.arange(len(first[0])), np.arange(len(last[0])))
    met = ends <= size
    return first[1] + last[1] + int(costs[met].min()) if met.any() else None


def read(
    ours: Words, theirs: Words, known: Known, after: Reading = START, room: int | None = None
) -> Reading | None:
    ends, cost = np.array(after[0], dtype=np.int64), after[1]
    for start in range(0, len(ours), CHUNK):
        stop = min(start + CHUNK, len(ours))
        reach, most = WIDE, WIDE + DROPPED * (stop - start)
        while True:
            search = Fit(theirs, known, np.concatenate((ends, np.full(reach - WIDE, ends[-1]))))
            search.read(ours, start, stop)
            found = search.ended()
            if found is not None or reach >= most:
                break
            reach = min(2 * reach + 1, most)
        if found is None:
            return None
        cost += found[1]
        ends = np.concatenate((found[0], np.full(WIDE, found[0][-1])))[: WIDE + 1]
        if room is not None and cost > room:
            return None
    return (tuple(ends.tolist()), cost) if room is None or cost <= room else None


def below(ours: Words, theirs: Words, known: Known, past: int) -> int:
    cost = 0
    for start in range(0, len(ours), CHUNK):
        words = start, min(start + CHUNK, len(ours))
        found = fit(ours, theirs, known, (known.strangers(ours, words), past - cost), words)
        if found is None:
            return past + 1
        cost += found
    return cost
