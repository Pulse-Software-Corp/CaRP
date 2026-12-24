from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from carp.scoring.pulse.matching.candidates import Option
from carp.scoring.pulse.matching.stream import STREAMS
from carp.scoring.pulse.matching.ties import (
    Options,
    alone,
    first_among_equals,
    limits,
    parts,
    programme,
)


def as_ties(options: Sequence[Option]) -> Options:
    return Options(
        [option.block for option in options],
        [(STREAMS.index(option.stream), option.start, option.end) for option in options],
        [option.gain for option in options],
    )


@dataclass(frozen=True)
class Answer:
    options: Sequence[Option]
    ties: Options
    fixed: list[int]
    solved: list[tuple[list[int], list[int]]]

    def chosen(self) -> list[Option]:
        return self.with_fixed([part[at] for part, chosen in self.solved for at in chosen])

    def with_fixed(self, picked: list[int]) -> list[Option]:
        return [self.options[at] for at in sorted([*self.fixed, *picked])]


def first_answer(options: Sequence[Option]) -> Answer:
    every = as_ties(options)
    fixed: list[int] = []
    solved: list[tuple[list[int], list[int]]] = []
    for part in parts(every):
        if len({every.blocks[at] for at in part}) == 1:
            fixed.append(alone(every, part))
            continue
        mine = every.only(part)
        chosen = programme(mine.gains, limits(mine))
        if chosen is None:
            return Answer(options, every, best_first(options), [])
        solved.append((part, chosen))
    return Answer(options, every, fixed, solved)


def tie_ruled(answer: Answer) -> list[Option]:
    return answer.with_fixed(
        [
            part[at]
            for part, chosen in answer.solved
            for at in first_among_equals(answer.ties.only(part), chosen)
        ]
    )


def best_first(options: Sequence[Option]) -> list[int]:
    taken: dict[str, list[tuple[int, int]]] = {name: [] for name in STREAMS}
    placed: set[int] = set()
    chosen = []
    for at in sorted(range(len(options)), key=lambda at: -options[at].gain):
        option = options[at]
        spans = taken[option.stream]
        after = bisect_right(spans, (option.start, option.end))
        clear = (after == 0 or spans[after - 1][1] <= option.start) and (
            after == len(spans) or option.end <= spans[after][0]
        )
        if option.block in placed or not clear:
            continue
        placed.add(option.block)
        spans.insert(after, (option.start, option.end))
        chosen.append(at)
    return chosen


def solve(options: Sequence[Option]) -> list[Option]:
    return tie_ruled(first_answer(options))
