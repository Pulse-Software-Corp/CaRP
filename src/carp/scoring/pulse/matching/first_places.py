from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import Block
from carp.scoring.pulse.geometry import Rectangle
from carp.scoring.pulse.matching.assign import solve
from carp.scoring.pulse.matching.candidates import CandidateFile, Option, options
from carp.scoring.pulse.matching.coordinates import under_box
from carp.scoring.pulse.matching.marks import length
from carp.scoring.pulse.matching.place_table import (
    ASSIGNED,
    UNDER_BOX,
    PlaceTable,
    place_of,
)
from carp.scoring.pulse.matching.search import second_look
from carp.scoring.pulse.matching.stream import (
    PAGE_WINDOW,
    Place,
    Stream,
    other_stream,
    stream_of,
)
from carp.scoring.pulse.matching.window import (
    Offsets,
    Stop,
    Window,
    cores,
    load,
    streams_of,
)

AROUND: Final = PAGE_WINDOW


def _search_under_box(window: Window, block: Block, box: Rectangle) -> Place | None:
    kind = stream_of(block)
    for name in (kind, other_stream(kind)):
        stream = window.streams[name]
        spot = under_box(stream, block.page, box)
        found = second_look(stream, block.text, spot, block.page, box, length(block)) if spot else None
        if found:
            start, end, edits = found
            stream.claim(start, end, block.index)
            return Place(name, start, end, edits, block.index)
    return None


def _claimed_again(window: Window, row: np.void, block: Block) -> bool:
    if row["by"] != UNDER_BOX:
        return False
    place = window.local(place_of(row), block.index)
    window.streams[place.stream].claim(place.start, place.end, block.index)
    return True


def _under_own_box(
    window: Window,
    rows: NDArray[np.void],
    table: PlaceTable,
    trusted: Collection[int],
    searched_through: int | None,
) -> set[int]:
    found = set()
    blocks = sorted(window.text_blocks(), key=lambda block: -len(block.text))
    for block in blocks:
        if block.page not in trusted or block.box is None:
            continue
        if searched_through is not None and block.page <= searched_through:
            if _claimed_again(window, rows[block.index], block):
                found.add(block.index)
            continue
        place = _search_under_box(window, block, block.box)
        if place is not None:
            table.put(window.truth_numbers[block.index], UNDER_BOX, window.whole(place))
            found.add(block.index)
    return found


def _listed(window: Window, block: Block, own: dict[str, Stream], trusted: Collection[int]) -> list[Option]:
    box = block.box if block.page in trusted else None
    number = window.truth_numbers[block.index]
    return [
        Option(
            number,
            option.stream,
            option.start + window.origins[option.stream],
            option.end + window.origins[option.stream],
            option.edits,
            option.gain,
        )
        for option in options(block, window.streams, own[stream_of(block)], box)
    ]


def _place_for_now(table: PlaceTable, number: int, listed: Sequence[Option]) -> None:
    [chosen] = solve(listed)
    table.put(number, ASSIGNED, (chosen.stream, chosen.start, chosen.end, chosen.edits))


def first_places(
    truth: DocumentOnDisk,
    output: DocumentOnDisk,
    offsets: Offsets,
    trusted: Collection[int],
    table: PlaceTable,
    listed: CandidateFile,
    core: int,
    stop: Stop,
) -> None:
    searched_through: int | None = None
    for first, last in cores(truth, output, core, stop):
        pages = (first - AROUND, last + AROUND)
        window = load(truth, output, offsets, pages, pages)
        rows = table.rows(window.truth_numbers)
        placed = _under_own_box(window, rows, table, trusted, searched_through)
        searched_through = last + AROUND
        own = streams_of(window.truth)
        text = {block.index for block in window.text_blocks()} - placed
        for block in window.truth.blocks:
            if not first <= block.page <= last:
                continue
            mine = _listed(window, block, own, trusted) if block.index in text else []
            number = listed.add(mine)
            if mine:
                _place_for_now(table, number, mine)
