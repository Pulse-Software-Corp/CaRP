from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from carp.scoring.pulse.matching.chains import unrivalled

TIE: Final = 1e-9
SLACK: Final = 1e-7
NEAR_MISSES: Final = 8
RESTARTS: Final = 8
CHOSEN: Final = 0.5
EXACT: Final = {"mip_rel_gap": 0.0}

Place = tuple[int, int, int]


@dataclass(frozen=True)
class Options:
    blocks: Sequence[int]
    places: Sequence[Place]
    gains: Sequence[float]

    def only(self, numbers: Sequence[int]) -> Options:
        return Options(
            [self.blocks[at] for at in numbers],
            [self.places[at] for at in numbers],
            [self.gains[at] for at in numbers],
        )

    def of_block(self) -> dict[int, list[int]]:
        mine: dict[int, list[int]] = {}
        for at in sorted(range(len(self.blocks)), key=self.places.__getitem__):
            mine.setdefault(self.blocks[at], []).append(at)
        return mine

    def taken(self, chosen: Iterable[int]) -> dict[int, int]:
        return {self.blocks[at]: at for at in chosen}

    def gain(self, chosen: Iterable[int]) -> float:
        return math.fsum(self.gains[at] for at in chosen)


def parts(options: Options) -> list[list[int]]:
    leader = {block: block for block in options.blocks}

    def find(block: int) -> int:
        while leader[block] != block:
            leader[block] = leader[leader[block]]
            block = leader[block]
        return block

    run_stream, run_end, run_block = -1, -1, -1
    for at in sorted(range(len(options.places)), key=options.places.__getitem__):
        stream, start, end = options.places[at]
        if stream == run_stream and start < run_end:
            leader[find(options.blocks[at])] = find(run_block)
            run_end = max(run_end, end)
        else:
            run_stream, run_end, run_block = stream, end, options.blocks[at]
    split: dict[int, list[int]] = {}
    for at, block in enumerate(options.blocks):
        split.setdefault(find(block), []).append(at)
    return list(split.values())


def alone(options: Options, mine: Sequence[int]) -> int:
    top = max(options.gains[at] for at in mine)
    return min((at for at in mine if options.gains[at] >= top - TIE), key=options.places.__getitem__)


def limits(options: Options) -> list[list[int]]:
    rows = [mine for mine in options.of_block().values() if len(mine) > 1]
    for stream in sorted({place[0] for place in options.places}):
        here = [(start, end, at) for at, (name, start, end) in enumerate(options.places) if name == stream]
        cuts = sorted({edge for start, end, _ in here for edge in (start, end)})
        index = {edge: at for at, edge in enumerate(cuts)}
        covering: list[list[int]] = [[] for _ in cuts]
        for start, end, at in here:
            for cut in range(index[start], index[end]):
                covering[cut].append(at)
        shared = dict.fromkeys(tuple(group) for group in covering if len(group) > 1)
        rows += [list(group) for group in shared]
    return rows


def programme(
    objective: Sequence[float],
    rows: list[list[int]],
    *,
    ones: Sequence[int] = (),
    zeros: Sequence[int] = (),
    at_least: tuple[Sequence[float], float] | None = None,
    barred: Sequence[set[int]] = (),
) -> list[int] | None:
    width = len(objective)
    lower, upper = np.zeros(width), np.ones(width)
    lower[list(ones)] = 1
    upper[list(zeros)] = 0
    constraints: list[LinearConstraint] = []
    if rows:
        grid = lil_matrix((len(rows), width))
        for row, group in enumerate(rows):
            grid[row, group] = 1
        constraints.append(LinearConstraint(grid.tocsr(), ub=np.ones(len(rows))))
    if at_least is not None:
        weights, least = at_least
        constraints.append(LinearConstraint(np.asarray(weights, dtype=float)[None, :], lb=least))
    for taken in barred:
        again = np.zeros((1, width))
        again[0, sorted(taken)] = 1
        constraints.append(LinearConstraint(again, ub=len(taken) - 1))
    answer = milp(
        c=-np.asarray(objective, dtype=float),
        constraints=constraints,
        integrality=np.ones(width),
        bounds=Bounds(lower, upper),
        options=EXACT,
    )
    if answer.x is None:
        return None
    return [at for at, value in enumerate(answer.x) if value > CHOSEN]


def _gap(options: Options, other: Iterable[int], best: Iterable[int]) -> float:
    theirs, ours = set(other), set(best)
    return options.gain(theirs - ours) - options.gain(ours - theirs)


def _loose(options: Options, rows: list[list[int]], best: list[int]) -> tuple[set[int], list[int] | None]:
    held = options.taken(best)
    mine = options.of_block()
    floor = (options.gains, options.gain(best) - SLACK)
    loose: set[int] = set()
    barred: list[set[int]] = []
    while len(barred) <= NEAR_MISSES:
        differs = [0.0] * len(options.gains)
        for block, places in mine.items():
            if block in loose:
                continue
            if block in held:
                differs[held[block]] = -1.0
            else:
                for at in places:
                    differs[at] = 1.0
        other = programme(differs, rows, at_least=floor, barred=barred)
        if other is None:
            break
        theirs = options.taken(other)
        moved = {block for block in mine if theirs.get(block) != held.get(block)}
        if not moved - loose:
            break
        gap = _gap(options, other, best)
        if gap > TIE:
            return set(), other
        if gap < -TIE:
            barred.append(set(other))
            continue
        loose |= moved
    return loose, None


def _clear(options: Options, kept: Sequence[int], at: int) -> bool:
    stream, start, end = options.places[at]
    after = bisect_left(kept, (stream, end), key=lambda other: options.places[other][:2])
    if after == 0:
        return True
    before = options.places[kept[after - 1]]
    return before[0] != stream or before[2] <= start


def _first(options: Options, best: list[int], loose: set[int]) -> tuple[list[int], bool]:
    kept = sorted((at for at in best if options.blocks[at] not in loose), key=options.places.__getitem__)
    numbers = [
        at for at in range(len(options.blocks)) if options.blocks[at] in loose and _clear(options, kept, at)
    ]
    inner = options.only(numbers)
    rows, mine = limits(inner), inner.of_block()
    chosen = set(best)
    now = sorted(at for at, number in enumerate(numbers) if number in chosen)
    target = inner.gain(now)
    held = inner.taken(now)
    ones: list[int] = []
    zeros: list[int] = []
    for block in sorted(loose):
        for want in mine.get(block, []):
            if held.get(block) == want:
                break
            trial = programme(inner.gains, rows, ones=[*ones, want], zeros=zeros)
            if trial is None:
                continue
            gap = inner.gain(trial) - target
            if gap > TIE:
                return sorted([*kept, *(numbers[at] for at in trial)]), True
            if gap >= -TIE:
                held = inner.taken(trial)
                break
        if block in held:
            ones.append(held[block])
        else:
            zeros += mine.get(block, [])
    return sorted([*kept, *(numbers[at] for at in held.values())]), False


def first_among_equals(options: Options, best: list[int]) -> list[int]:
    if unrivalled(options.blocks, options.places, options.gains, best, TIE):
        return sorted(best)
    rows = limits(options)
    for _ in range(RESTARTS):
        loose, better = _loose(options, rows, best)
        if better is not None:
            best = sorted(better)
            continue
        if not loose:
            break
        best, improved = _first(options, best, loose)
        if not improved:
            break
    return sorted(best)
