from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.document import Block
from carp.scoring.pulse.geometry import Rectangle, iou
from carp.scoring.pulse.matching.coordinates import under
from carp.scoring.pulse.matching.excused import Excused
from carp.scoring.pulse.matching.stream import Place, Stream, stream_of
from carp.scoring.pulse.row_assignment import assignment


@dataclass(frozen=True)
class Unmatched:
    missing: frozenset[int]
    made_up: frozenset[int]
    pairs: dict[int, int]


def held(streams: Mapping[str, Stream], block: Block) -> bool:
    stream = streams[stream_of(block)]
    span = stream.span.get(block.index)
    return span is not None and 1 in stream.claimed[span[0] : span[1]]


def left_unmatched(
    core: range,
    blocks: Sequence[Block],
    places: Mapping[int, Place],
    excused_truth: Excused,
    output: Sequence[Block],
    streams: Mapping[str, Stream],
    excused_output: Excused,
    trusted: frozenset[int],
) -> Unmatched:
    missing = [
        block
        for block in blocks
        if block.page in core and block.index not in places and block.index not in excused_truth
    ]
    made_up = [
        block
        for block in output
        if block.page in core
        and block.index in streams[stream_of(block)].span
        and not held(streams, block)
        and block.index not in excused_output
    ]
    pairs: dict[int, int] = {}
    for page in sorted({block.page for block in missing} & trusted):
        pairs.update(_by_box(_boxed(missing, page), _boxed(made_up, page)))
    paired = set(pairs.values())
    return Unmatched(
        frozenset(block.index for block in missing if block.index not in pairs),
        frozenset(block.index for block in made_up if block.index not in paired),
        pairs,
    )


def _boxed(blocks: Sequence[Block], page: int) -> list[tuple[int, Rectangle]]:
    return [(block.index, block.box) for block in blocks if block.page == page and block.box is not None]


def _likeness(missing: Rectangle, made_up: Rectangle) -> float:
    return iou(missing, made_up) if under(missing, made_up) else 0.0


def _by_box(ours: Sequence[tuple[int, Rectangle]], theirs: Sequence[tuple[int, Rectangle]]) -> dict[int, int]:
    if not ours or not theirs:
        return {}
    tall = len(ours) > len(theirs)
    lines, across = (theirs, ours) if tall else (ours, theirs)

    def line(number: int) -> NDArray[np.float64]:
        box = lines[number][1]
        likeness = (_likeness(other, box) if tall else _likeness(box, other) for _, other in across)
        return -np.fromiter(likeness, dtype=np.float64, count=len(across))

    rows, columns = assignment(line, len(ours), len(theirs))
    found = zip(rows.tolist(), columns.tolist(), strict=True)
    return {ours[r][0]: theirs[c][0] for r, c in found if _likeness(ours[r][1], theirs[c][1]) > 0}
