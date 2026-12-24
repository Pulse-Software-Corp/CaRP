from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

MOST_STATES: Final = 256

Place = tuple[int, int, int]
State = tuple[int, tuple[int, ...]]


class _Sweep:
    def __init__(self, blocks: Sequence[int], places: Sequence[Place]) -> None:
        self.blocks, self.places = blocks, places
        self.order = sorted(range(len(places)), key=places.__getitem__)
        self.closing = {blocks[at]: step for step, at in enumerate(self.order)}

    def moves(self, step: int, state: State) -> list[tuple[bool, State]]:
        at, (last, used) = self.order[step], state
        block, (stream, start, _) = self.blocks[at], self.places[at]
        closes = self.closing[block] == step
        nxt = self.places[self.order[step + 1]] if step + 1 < len(self.order) else None
        kept = tuple(other for other in used if other != block) if closes else used
        moved = [(False, (self._reaching(last, nxt), kept))]
        if block not in used and not self._clash(last, stream, start):
            taken = used if closes else tuple(sorted((*used, block)))
            moved.append((True, (self._reaching(at, nxt), taken)))
        return moved

    def _clash(self, last: int, stream: int, start: int) -> bool:
        return last >= 0 and self.places[last][0] == stream and self.places[last][2] > start

    def _reaching(self, last: int, nxt: Place | None) -> int:
        return last if nxt is not None and self._clash(last, nxt[0], nxt[1]) else -1


def _keep_best(reached: dict[State, int], state: State, total: int) -> None:
    reached[state] = max(reached.get(state, total), total)


def _scaled(gain: float, unit: int) -> int:
    above, below = gain.as_integer_ratio()
    return above * (unit // below)


def unrivalled(
    blocks: Sequence[int],
    places: Sequence[Place],
    gains: Sequence[float],
    chosen: Sequence[int],
    by: float,
) -> bool:
    if not places or any(start >= end for _, start, end in places):
        return False
    try:
        spare = by + 2 * math.ulp(math.fsum(abs(gain) for gain in gains))
    except OverflowError:
        return False
    if not all(math.isfinite(value) for value in (*gains, spare)):
        return False
    unit = max(gain.as_integer_ratio()[1] for gain in gains)
    worth = [_scaled(gain, unit) for gain in gains]
    sweep, kept = _Sweep(blocks, places), set(chosen)
    own: State = (-1, ())
    own_total = 0
    others: dict[State, int] = {}
    for step, at in enumerate(sweep.order):
        reached: dict[State, int] = {}
        for state, total in others.items():
            for taken, after in sweep.moves(step, state):
                _keep_best(reached, after, total + worth[at] * taken)
        follows = None
        for taken, after in sweep.moves(step, own):
            if taken == (at in kept):
                follows, own_total = after, own_total + worth[at] * taken
            else:
                _keep_best(reached, after, own_total + worth[at] * taken)
        if follows is None or len(reached) > MOST_STATES:
            return False
        own, others = follows, reached
    above, below = spare.as_integer_ratio()
    return (own_total - max(others.values())) * below > above * unit
