from __future__ import annotations

from array import array
from bisect import bisect_right
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.matching.assign import first_answer, tie_ruled
from carp.scoring.pulse.matching.candidates import CandidateFile, Option
from carp.scoring.pulse.matching.place_table import (
    ALONE,
    ASSIGNED,
    UNPLACED,
    PlaceTable,
)
from carp.scoring.pulse.matching.stream import PAGE_WINDOW, STREAMS
from carp.scoring.pulse.matching.window import Stop, halt

SWEEP_PAGES: Final = 64
REACH: Final = 2 * PAGE_WINDOW
WHOLE_FROM: Final = 256
NO_CLUSTER: Final = -1


class _Pages:
    def __init__(self, truth: DocumentOnDisk) -> None:
        self._truth = truth
        self._firsts = array("q", (truth.numbers(page, page).start for page in truth.pages))

    def around(self, first: int, last: int, reach: int) -> range:
        pages = self._truth.pages
        low = pages[bisect_right(self._firsts, first) - 1]
        high = pages[bisect_right(self._firsts, last) - 1]
        return self._truth.numbers(low - reach, high + reach)


def clusters(count: int, listed: CandidateFile) -> NDArray[np.int64]:
    streams, starts, ends, blocks = array("b"), array("q"), array("q"), array("q")
    for number, records in listed.every():
        streams.extend(int(stream) for stream in records["stream"])
        starts.extend(int(start) for start in records["start"])
        ends.extend(int(end) for end in records["end"])
        blocks.extend([number] * len(records))
    leader = array("q", range(count))

    def find(block: int) -> int:
        while leader[block] != block:
            leader[block] = leader[leader[block]]
            block = leader[block]
        return block

    run_stream, run_end, run_block = -1, -1, -1
    order = np.lexsort((np.frombuffer(starts, dtype=np.int64), np.frombuffer(streams, dtype=np.int8)))
    for at in order:
        if streams[at] == run_stream and starts[at] < run_end:
            leader[find(blocks[at])] = find(run_block)
            run_end = max(run_end, ends[at])
        else:
            run_stream, run_end, run_block = streams[at], ends[at], blocks[at]
    numbers = np.full(count, NO_CLUSTER, dtype=np.int64)
    for block in np.unique(np.frombuffer(blocks, dtype=np.int64)):
        numbers[block] = find(int(block))
    return numbers


def _first_clash(numbers: range, rows: NDArray[np.void]) -> set[int] | None:
    assigned = np.flatnonzero(rows["by"] == ASSIGNED)
    stream, start, end = rows["stream"][assigned], rows["start"][assigned], rows["end"][assigned]
    order = np.lexsort((start, stream))
    stream, start, end = stream[order], start[order], end[order]
    shared = np.flatnonzero((stream[1:] == stream[:-1]) & (start[1:] < end[:-1]))
    if not len(shared):
        return None
    at = int(shared[0])
    return {numbers.start + int(assigned[order[at]]), numbers.start + int(assigned[order[at + 1]])}


class Settler:
    def __init__(self, truth: DocumentOnDisk, table: PlaceTable, listed: CandidateFile) -> None:
        self.table, self.listed = table, listed
        self.pages = _Pages(truth)
        self.count = len(truth)
        self._clusters: NDArray[np.int64] | None = None
        self._read: dict[int, list[Option]] = {}

    def candidates(self, number: int) -> list[Option]:
        if number not in self._read:
            self._read[number] = self.listed.read(number)
        return self._read[number]

    def with_groups(self, numbers: set[int]) -> set[int]:
        whole, seen = set(numbers), set()
        for number in numbers:
            row = self.table.rows(range(number, number + 1))[0]
            first, last = int(row["group"]), int(row["last"])
            if first == ALONE or first in seen:
                continue
            seen.add(first)
            span = range(first, last + 1)
            whole |= {span[at] for at in np.flatnonzero(self.table.rows(span)["group"] == first)}
        return whole

    def cluster(self, group: set[int]) -> set[int]:
        if self._clusters is None:
            self._clusters = clusters(self.count, self.listed)
        wanted = np.unique(self._clusters[sorted(group)])
        inside = np.flatnonzero(np.isin(self._clusters, wanted[wanted != NO_CLUSTER]))
        return group | {int(number) for number in inside}

    def clashes(self, group: set[int], chosen: list[Option]) -> set[int]:
        around = self.pages.around(min(group), max(group), REACH)
        rows = self.table.rows(around)
        found = set()
        for code, name in enumerate(STREAMS):
            taken = sorted((option.start, option.end) for option in chosen if option.stream == name)
            theirs = np.flatnonzero((rows["by"] == ASSIGNED) & (rows["stream"] == code))
            if not taken or not len(theirs):
                continue
            starts = np.array([start for start, _ in taken])
            ends = np.array([end for _, end in taken])
            start, end = rows["start"][theirs], rows["end"][theirs]
            at = np.searchsorted(starts, start, side="right")
            before = (at > 0) & (ends[np.maximum(at - 1, 0)] > start)
            after = (at < len(starts)) & (starts[np.minimum(at, len(starts) - 1)] < end)
            found |= {around.start + int(index) for index in theirs[before | after]}
        return found - group

    def pushed(self, group: set[int], clashes: set[int], most: int) -> set[int]:
        pushed: set[int] = set()
        waiting = sorted(clashes)
        while waiting and len(pushed) < most:
            pusher = waiting.pop(0)
            around = self.pages.around(pusher, pusher, REACH)
            rows = self.table.rows(around)
            for option in self.candidates(pusher):
                shares = (rows["by"] == ASSIGNED) & (rows["stream"] == STREAMS.index(option.stream))
                shares &= (rows["start"] < option.end) & (option.start < rows["end"])
                for number in (around.start + int(index) for index in np.flatnonzero(shares)):
                    if number not in group and number not in pushed:
                        pushed.add(number)
                        waiting.append(number)
        return pushed

    def settle(self, seed: set[int], stop: Stop) -> None:
        group, more = self.with_groups(seed), 0
        while True:
            halt(stop)
            answer = first_answer([option for number in sorted(group) for option in self.candidates(number)])
            chosen = answer.chosen()
            clashes = self.clashes(group, chosen)
            if not clashes:
                chosen = tie_ruled(answer)
                clashes = self.clashes(group, chosen)
            if not clashes:
                break
            if len(group) > WHOLE_FROM:
                group = self.with_groups(self.cluster(group | clashes))
                continue
            group = self.with_groups(group | clashes | self.pushed(group | clashes, clashes, more))
            more = len(group)
        self._write(group, chosen)
        self._read.clear()

    def _write(self, group: set[int], chosen: list[Option]) -> None:
        placed = {option.block: option for option in chosen}
        first, last = min(group), max(group)
        for number in sorted(group):
            option = placed.get(number)
            if option is None:
                self.table.put(number, UNPLACED)
            else:
                self.table.put(number, ASSIGNED, (option.stream, option.start, option.end, option.edits))
            self.table.group(number, first, last)


def settle(truth: DocumentOnDisk, table: PlaceTable, listed: CandidateFile, stop: Stop) -> None:
    settler = Settler(truth, table, listed)
    pages = truth.pages
    for at in range(0, len(pages), SWEEP_PAGES):
        halt(stop)
        last = pages[min(at + SWEEP_PAGES, len(pages)) - 1]
        numbers = truth.numbers(pages[at] - REACH, last + REACH)
        while (clash := _first_clash(numbers, table.rows(numbers))) is not None:
            settler.settle(clash, stop)
