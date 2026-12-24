from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction


def overall(scores: Mapping[str, float], weights: Mapping[str, int]) -> float | None:
    total = sum(weights.get(item, 0) for item in scores)
    if total == 0:
        return None
    weighted = sum(weights.get(item, 0) * Fraction(score) for item, score in scores.items())
    return float(weighted / total)


def run_scores(documents: Iterable[Mapping[str, float]], items: Sequence[str]) -> dict[str, float]:
    graded: dict[str, list[float]] = {item: [] for item in items}
    for scores in documents:
        for item, score in scores.items():
            graded.setdefault(item, []).append(score)
    return {item: _mean(values) for item, values in graded.items() if values}


def run_overall(overalls: Iterable[float]) -> float | None:
    values = list(overalls)
    return _mean(values) if values else None


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)
