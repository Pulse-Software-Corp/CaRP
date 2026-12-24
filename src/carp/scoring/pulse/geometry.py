from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

Rectangle = tuple[float, float, float, float]
BOX_NUMBERS: Final = 8


def rectangle(box: Sequence[float] | None) -> Rectangle | None:
    if box is None or len(box) != BOX_NUMBERS:
        return None
    return min(box[0::2]), min(box[1::2]), max(box[0::2]), max(box[1::2])


def union(rectangles: Iterable[Rectangle]) -> Rectangle:
    lefts, tops, rights, bottoms = zip(*rectangles, strict=True)
    return min(lefts), min(tops), max(rights), max(bottoms)


def area(rect: Rectangle) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def overlap(first: Rectangle, second: Rectangle) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return max(0.0, width) * max(0.0, height)


def iou(first: Rectangle, second: Rectangle) -> float:
    if first == second:
        return 1.0
    shared = overlap(first, second)
    total = area(first) + area(second) - shared
    return shared / total if total > 0 else 0.0
