from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Final

from carp.scoring.pulse.document import Block
from carp.scoring.pulse.geometry import Rectangle, area, overlap, union
from carp.scoring.pulse.matching.stream import Place, Span, Stream
from carp.scoring.pulse.text.tokens import closed_up

NEAR_EXACT: Final = 0.05
TRUST_BLOCKS: Final = 3
TRUST_SHARE: Final = 0.8
UNDER_BOX: Final = 0.3


def cover(stream: Stream, span: Span, page: int, box: Rectangle) -> float | None:
    held = {owner: stream.boxes[owner] for owner in stream.owners(*span) if owner in stream.boxes}
    rectangles = [rectangle for at, rectangle in held.values() if at == page]
    if not rectangles:
        return None
    theirs = union(rectangles)
    smaller = min(area(box), area(theirs))
    return overlap(box, theirs) / smaller if smaller > 0 else None


def under(box: Rectangle, other: Rectangle) -> bool:
    smaller = min(area(box), area(other))
    return smaller > 0 and overlap(box, other) >= UNDER_BOX * smaller


def under_box(stream: Stream, page: int, box: Rectangle) -> Span | None:
    spans = []
    for index, (at, rectangle) in stream.boxes.items():
        if at == page and index in stream.span and under(box, rectangle):
            spans.append(stream.span[index])
    if not spans:
        return None
    return min(start for start, _ in spans), max(end for _, end in spans)


def trusted_pages(
    blocks: Iterable[Block], places: Mapping[int, Place], streams: Mapping[str, Stream]
) -> set[int]:
    known: Counter[int] = Counter()
    agree: Counter[int] = Counter()
    for block in blocks:
        place = places.get(block.index)
        compared = len(closed_up(block.text))
        if place is None or block.box is None or place.edits > NEAR_EXACT * compared:
            continue
        shared = cover(streams[place.stream], (place.start, place.end), block.page, block.box)
        if shared is not None:
            known[block.page] += 1
            agree[block.page] += shared > 0
    return {
        page for page, count in known.items() if count >= TRUST_BLOCKS and agree[page] >= TRUST_SHARE * count
    }
