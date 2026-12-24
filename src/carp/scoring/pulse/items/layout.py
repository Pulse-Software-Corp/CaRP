from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import FIGURE, FORMULA, TABLE, TYPES, Block
from carp.scoring.pulse.geometry import Rectangle, iou, union
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.excused import Excused, Held
from carp.scoring.pulse.matching.stream import stream_of
from carp.scoring.pulse.matching.table_pairs import TablePairs
from carp.scoring.pulse.pairing import Pair
from carp.scoring.pulse.row_assignment import assignment
from carp.scoring.pulse.unmatched import held

TEXT_KIND: Final = "text"
TABLE_KIND: Final = "table"
OTHER_KIND: Final = "other"
KINDS: Final = (TEXT_KIND, TABLE_KIND, OTHER_KIND)
TRUTH: Final = 0
OUTPUT: Final = 1
SIDES: Final = (TRUTH, OUTPUT)

RECTANGLE_NUMBERS: Final = 4
NO_PAGE: Final = -1
NO_BOX: Final = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class _Link:
    box: Rectangle
    holding: dict[int, Rectangle]


@dataclass
class _Group:
    truth: list[Rectangle] = field(default_factory=list)
    output: dict[int, Rectangle] = field(default_factory=dict)


def _links(chunk: Chunk) -> list[_Link]:
    links = []
    for block in chunk.blocks:
        place = chunk.places.get(block.index)
        if not chunk.on_core(block) or place is None or block.box is None:
            continue
        holding = {
            at: box
            for at in set(chunk.streams[place.stream].owners(place.start, place.end))
            if (box := chunk.output.blocks[at].box) is not None and chunk.output.blocks[at].page == block.page
        }
        if holding:
            links.append(_Link(block.box, holding))
    return links


def _root(parents: dict[int, int], at: int) -> int:
    while parents.setdefault(at, at) != at:
        parents[at] = parents[parents[at]]
        at = parents[at]
    return at


def text_groups(chunk: Chunk) -> Iterator[tuple[float, int]]:
    links = _links(chunk)
    parents: dict[int, int] = {}
    for link in links:
        first, *rest = link.holding
        for at in rest:
            parents[_root(parents, at)] = _root(parents, first)
    groups: dict[int, _Group] = {}
    for link in links:
        group = groups.setdefault(_root(parents, next(iter(link.holding))), _Group())
        group.truth.append(link.box)
        group.output.update(link.holding)
    for group in groups.values():
        yield iou(union(group.truth), union(group.output.values())), len(group.truth)


class Boxes:
    def __init__(self, size: int = 0) -> None:
        self._pages = array("q", [NO_PAGE]) * size
        self._boxes = array("d", NO_BOX) * size

    def __len__(self) -> int:
        return len(self._pages)

    def add(self, page: int, box: Rectangle) -> None:
        self._pages.append(page)
        self._boxes.extend(box)

    def put(self, at: int, page: int, box: Rectangle) -> None:
        self._pages[at] = page
        self._boxes[at * RECTANGLE_NUMBERS : (at + 1) * RECTANGLE_NUMBERS] = array("d", box)

    def page(self, at: int) -> int:
        return self._pages[at]

    def box(self, at: int) -> Rectangle:
        left, top, right, bottom = self._boxes[at * RECTANGLE_NUMBERS : (at + 1) * RECTANGLE_NUMBERS]
        return left, top, right, bottom


def by_overlap(ours: Boxes, theirs: Boxes) -> list[Pair]:
    tall = len(ours) > len(theirs)
    lines, across = (theirs, ours) if tall else (ours, theirs)
    on_page: dict[int, list[int]] = {}
    for at in range(len(across)):
        on_page.setdefault(across.page(at), []).append(at)

    def line(number: int) -> NDArray[np.float64]:
        box = lines.box(number)
        costs = np.zeros(len(across))
        for at in on_page.get(lines.page(number), ()):
            costs[at] = -(iou(across.box(at), box) if tall else iou(box, across.box(at)))
        return costs

    rows, columns = assignment(line, len(ours), len(theirs))
    pairs = zip(rows.tolist(), columns.tolist(), strict=True)
    shared = (
        Pair(r, c, iou(ours.box(r), theirs.box(c)) if ours.page(r) == theirs.page(c) else 0.0)
        for r, c in pairs
    )
    return [pair for pair in shared if pair.likeness > 0]


def _no_kinds() -> dict[str, int]:
    return dict.fromkeys(KINDS, 0)


def _no_sides() -> list[int]:
    return [0, 0]


@dataclass
class LayoutCount:
    compared: dict[str, int] = field(default_factory=_no_kinds)
    overlaps: float = 0.0
    truth: int = 0
    made_up: int = 0
    joined: list[int] = field(default_factory=_no_sides)


@dataclass
class Kept:
    empty: Boxes = field(default_factory=Boxes)
    figures: Boxes = field(default_factory=Boxes)
    formulas: Boxes = field(default_factory=Boxes)
    tables: Boxes = field(default_factory=Boxes)
    joined: Boxes = field(default_factory=Boxes)
    targets: array[int] = field(default_factory=lambda: array("q"))


@dataclass
class _Component:
    truth: Rectangle | None = None
    output: Rectangle | None = None
    blocks: int = 0
    formula: bool = False


class Layout:
    def __init__(self, truth: DocumentOnDisk, output: DocumentOnDisk, pairs: TablePairs) -> None:
        self.counted = LayoutCount()
        self.apart = LayoutCount()
        self._truth = truth
        self._output = output
        self._pairs = pairs
        self._kept = (Kept(tables=Boxes(len(pairs.truth))), Kept(tables=Boxes(len(pairs.output))))

    def add(self, chunk: Chunk) -> None:
        counted, left = self.counted, chunk.unmatched
        for overlap, blocks in text_groups(chunk):
            _compare(counted, TEXT_KIND, overlap, blocks)
        for index, at in left.pairs.items():
            box, other = chunk.truth.blocks[index].box, chunk.output.blocks[at].box
            if box is not None and other is not None:
                _compare(counted, TEXT_KIND, iou(box, other), 1)
        counted.truth += sum(1 for b in chunk.blocks if chunk.on_core(b) and b.box is not None)
        formulas = (
            self._keep(TRUTH, chunk, chunk.truth.blocks, chunk.truth_numbers),
            self._keep(OUTPUT, chunk, chunk.output.blocks, chunk.output_numbers),
        )
        self._join(chunk, formulas)
        paired, excused = set(left.pairs.values()), chunk.excused_output
        for block in chunk.output.blocks:
            if chunk.on_core(block) and block.box is not None and block.index not in paired:
                text = block.index in chunk.streams[stream_of(block)].span
                if text and not held(chunk.streams, block) and block.index not in excused:
                    counted.made_up += 1

    def _keep(
        self, side: int, chunk: Chunk, blocks: Sequence[Block], numbers: Sequence[int]
    ) -> dict[int, int]:
        kept, tables = self._kept[side], (self._pairs.truth, self._pairs.output)[side]
        formulas = {}
        for block in blocks:
            if block.box is None or not chunk.on_core(block):
                continue
            page = self._page(block.page)
            if block.category == TABLE:
                kept.tables.put(bisect_left(tables, numbers[block.index]), page, block.box)
            elif block.category == FORMULA:
                formulas[numbers[block.index]] = len(kept.formulas)
                kept.formulas.add(page, block.box)
            elif block.category == FIGURE:
                kept.figures.add(page, block.box)
            elif block.category in TYPES and not block.text:
                kept.empty.add(page, block.box)
        return formulas

    def _join(self, chunk: Chunk, formulas: tuple[dict[int, int], dict[int, int]]) -> None:
        sides: tuple[tuple[Excused, Sequence[Block], Held], ...] = (
            (chunk.excused_truth, chunk.truth.blocks, Held(chunk.output, chunk.output_numbers)),
            (chunk.excused_output, chunk.output.blocks, Held(chunk.truth, chunk.truth_numbers)),
        )
        for side, (excused, blocks, other) in enumerate(sides):
            for index, table in excused.items():
                block = blocks[index]
                if block.box is None or not chunk.on_core(block):
                    continue
                target = self._target(OUTPUT - side, table, other, block, formulas[OUTPUT - side])
                if target is not None:
                    self._kept[side].joined.add(self._page(block.page), block.box)
                    self._kept[side].targets.append(target)
                    self.counted.joined[side] += 1

    def _target(
        self,
        side: int,
        table: int | None,
        held_apart: Held,
        block: Block,
        formulas: Mapping[int, int],
    ) -> int | None:
        kept, page = self._kept[side], self._page(block.page)
        if table is not None:
            at = bisect_left((self._pairs.truth, self._pairs.output)[side], table)
            return at if kept.tables.page(at) == page else None
        number = held_apart.formula_in(block)
        formula = formulas.get(number) if number is not None else None
        return -1 - formula if formula is not None and kept.formulas.page(formula) == page else None

    def _page(self, page: int) -> int:
        truth, output = self._truth.pages, self._output.pages
        at = bisect_left(truth, page)
        if at < len(truth) and truth[at] == page:
            return at
        return len(truth) + bisect_left(output, page)

    def score(self) -> float | None:
        apart = self.apart = LayoutCount()
        truth, output = self._kept
        boxed = sum(1 for at in range(len(truth.tables)) if truth.tables.page(at) != NO_PAGE)
        apart.truth = len(truth.empty) + len(truth.figures) + len(truth.formulas) + boxed
        by_kind = (
            (TEXT_KIND, truth.empty, output.empty),
            (OTHER_KIND, truth.figures, output.figures),
        )
        for kind, ours, theirs in by_kind:
            found = by_overlap(ours, theirs)
            for pair in found:
                _compare(apart, kind, pair.likeness, 1)
            apart.made_up += len(theirs) - len(found)
        apart.made_up += self._comparisons(apart)
        counted = self.counted
        if not counted.truth + apart.truth:
            return None
        blocks = counted.truth + apart.truth + counted.made_up + apart.made_up
        return (counted.overlaps + apart.overlaps) / blocks

    def _comparisons(self, count: LayoutCount) -> int:
        nodes, (truth, output) = _Nodes(self._kept), self._kept
        grouped = _table_groups(nodes, self._kept, self._pairs)
        mine, places = _unpaired(truth.tables, grouped[TRUTH])
        other, others = _unpaired(output.tables, grouped[OUTPUT])
        for pair in by_overlap(mine, other):
            nodes.link(nodes.table(TRUTH, places[pair.ours]), nodes.table(OUTPUT, others[pair.theirs]))
        for pair in by_overlap(truth.formulas, output.formulas):
            nodes.link(nodes.formula(TRUTH, pair.ours), nodes.formula(OUTPUT, pair.theirs))
        for side, kept in zip(SIDES, self._kept, strict=True):
            for at, target in enumerate(kept.targets):
                nodes.link(nodes.joined(side, at), nodes.target(OUTPUT - side, target))
        components = nodes.components()
        for component in components.values():
            if component.truth is not None and component.output is not None:
                kind = OTHER_KIND if component.formula else TABLE_KIND
                _compare(count, kind, iou(component.truth, component.output), component.blocks)
        alone = [nodes.table(OUTPUT, at) for at in others]
        alone += [nodes.formula(OUTPUT, at) for at in range(len(output.formulas))]
        return sum(1 for node in alone if nodes.alone(components, node))


def _compare(count: LayoutCount, kind: str, overlap: float, blocks: int) -> None:
    count.compared[kind] += blocks
    for _ in range(blocks):
        count.overlaps += overlap


def _unpaired(tables: Boxes, paired: set[int]) -> tuple[Boxes, list[int]]:
    kept, places = Boxes(), []
    for at in range(len(tables)):
        if at not in paired and tables.page(at) != NO_PAGE:
            kept.add(tables.page(at), tables.box(at))
            places.append(at)
    return kept, places


def _table_groups(nodes: _Nodes, kept: tuple[Kept, Kept], tables: TablePairs) -> tuple[set[int], set[int]]:
    pairs, runs = tables.pairs, tables.comparisons.runs
    grouped = {ours for ours, _ in pairs}, {theirs for _, theirs in pairs}
    for comparison, pair in enumerate(pairs):
        page = kept[TRUTH].tables.page(pair[TRUTH])
        if page == NO_PAGE or page != kept[OUTPUT].tables.page(pair[OUTPUT]):
            continue
        nodes.link(nodes.table(TRUTH, pair[TRUTH]), nodes.table(OUTPUT, pair[OUTPUT]))
        for side in SIDES:
            for table in runs[side].pieces(comparison):
                if kept[side].tables.page(table) == page:
                    nodes.link(nodes.table(side, table), nodes.table(side, pair[side]))
                    grouped[side].add(table)
    return grouped


class _Nodes:
    def __init__(self, kept: tuple[Kept, Kept]) -> None:
        self._kept = kept
        self._parts: list[tuple[int, Boxes, int]] = []
        start = 0
        for side, boxes in enumerate(kept):
            for part in (boxes.tables, boxes.formulas, boxes.joined):
                self._parts.append((side, part, start))
                start += len(part)
        self._parents = array("q", range(start))

    def table(self, side: int, at: int) -> int:
        return self._parts[3 * side][2] + at

    def formula(self, side: int, at: int) -> int:
        return self._parts[3 * side + 1][2] + at

    def joined(self, side: int, at: int) -> int:
        return self._parts[3 * side + 2][2] + at

    def target(self, side: int, target: int) -> int:
        return self.table(side, target) if target >= 0 else self.formula(side, -1 - target)

    def _root(self, number: int) -> int:
        while self._parents[number] != number:
            self._parents[number] = self._parents[self._parents[number]]
            number = self._parents[number]
        return number

    def link(self, first: int, second: int) -> None:
        self._parents[self._root(first)] = self._root(second)

    def components(self) -> dict[int, _Component]:
        found: dict[int, _Component] = {}
        for side, boxes, start in self._parts:
            formula = boxes is self._kept[side].formulas
            for at in range(len(boxes)):
                if boxes.page(at) == NO_PAGE:
                    continue
                component = found.setdefault(self._root(start + at), _Component())
                component.formula = component.formula or formula
                if side == TRUTH:
                    component.truth = _around(component.truth, boxes.box(at))
                    component.blocks += 1
                else:
                    component.output = _around(component.output, boxes.box(at))
        return found

    def alone(self, components: Mapping[int, _Component], number: int) -> bool:
        return components[self._root(number)].truth is None


def _around(box: Rectangle | None, other: Rectangle) -> Rectangle:
    return other if box is None else union((box, other))
