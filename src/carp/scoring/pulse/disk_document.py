from __future__ import annotations

import json
from array import array
from bisect import bisect_left, bisect_right
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import Final

from carp.scoring.pulse.disk_records import DiskRecords
from carp.scoring.pulse.document import Block, GradedDocument, blocks
from carp.scoring.pulse.elements import NoElements, SentElement, Unheld, walk
from carp.scoring.pulse.geometry import Rectangle
from carp.scoring.pulse.interfaces import GradedElement, OutputExpired

READ_CHUNK: Final = 1 << 20
FIRST_PAGE: Final = 1
_PLACES: Final = "I"


class DocumentOnDisk:
    def __init__(
        self,
        records: DiskRecords,
        pages: tuple[int, ...],
        first: array[int],
        order: array[int] | None,
    ) -> None:
        self._records = records
        self._pages = pages
        self._first = first
        self._order = order

    def __len__(self) -> int:
        return len(self._records)

    @property
    def pages(self) -> tuple[int, ...]:
        return self._pages

    def numbers(self, first_page: int, last_page: int) -> range:
        start = self._first[bisect_left(self._pages, first_page)]
        return range(start, self._first[bisect_right(self._pages, last_page)])

    def loaded(self, first_page: int, last_page: int) -> GradedDocument:
        numbers = self.numbers(first_page, last_page)
        return GradedDocument(tuple(self._block(number, at) for at, number in enumerate(numbers)))

    def block(self, number: int) -> Block:
        return self._block(number, number)

    def _block(self, number: int, index: int) -> Block:
        record = number if self._order is None else self._order[number]
        category, raw, box, text, runs, level, ticked = json.loads(self._records.read(record))
        page = self._pages[bisect_right(self._first, number) - 1]
        styles = b"".join(bytes((style,)) * count for style, count in runs)
        return Block(index, category, raw, page, _rectangle(box), text, styles, level, ticked)


def read_document(path: Path, *, output: bool) -> DocumentOnDisk:
    spool = _Spool()
    with path.open("rb") as file:
        try:
            chunks = iter(partial(file.read, READ_CHUNK), b"")
            walk(chunks, spool.take, begin=spool.begin, contents=True)
        except NoElements:
            if output:
                raise OutputExpired from None
            raise
    return spool.document()


class _Spool:
    def __init__(self) -> None:
        self._records = DiskRecords()
        self._page_ids: dict[int, int] = {}
        self._record_pages = array(_PLACES)

    def begin(self) -> None:
        self._records.drop(0)
        self._page_ids.clear()
        self._record_pages = array(_PLACES)

    def take(self, sent: SentElement) -> None:
        element = _lenient(sent)
        page = self._page_ids.setdefault(element.page, len(self._page_ids))
        for made in blocks(element, sent.cells):
            runs = [[style, len(list(run))] for style, run in groupby(made.styles)]
            record = [made.category, made.raw, made.box, made.text, runs, made.level, made.ticked]
            self._records.add([json.dumps(record).encode("ascii")])
            self._record_pages.append(page)

    def document(self) -> DocumentOnDisk:
        pages = sorted(self._page_ids)
        ranks = array(_PLACES, [0]) * len(pages)
        for rank, page in enumerate(pages):
            ranks[self._page_ids[page]] = rank
        first = array(_PLACES, [0]) * (len(pages) + 1)
        in_order, previous = True, 0
        for page_id in self._record_pages:
            rank = ranks[page_id]
            first[rank + 1] += 1
            in_order, previous = in_order and rank >= previous, rank
        for rank in range(len(pages)):
            first[rank + 1] += first[rank]
        order = None if in_order else self._order(ranks, first)
        return DocumentOnDisk(self._records, tuple(pages), first, order)

    def _order(self, ranks: array[int], first: array[int]) -> array[int]:
        free = first[:-1]
        order = array(_PLACES, [0]) * len(self._record_pages)
        for record, page_id in enumerate(self._record_pages):
            rank = ranks[page_id]
            order[free[rank]] = record
            free[rank] += 1
        return order


def _lenient(sent: SentElement) -> GradedElement:
    return GradedElement(
        category=sent.category if isinstance(sent.category, str) else "",
        content=sent.content,
        page=_page(sent.page),
        bbox=_numbers(sent.bbox),
        selected=sent.selected,
    )


def _page(page: int | float | Unheld) -> int:
    if isinstance(page, float) and page.is_integer() and page >= FIRST_PAGE:
        return int(page)
    return page if type(page) is int and page >= FIRST_PAGE else FIRST_PAGE


def _numbers(box: tuple[float | Unheld, ...] | Unheld | None) -> list[float] | None:
    if not isinstance(box, tuple):
        return None
    numbers: list[float] = []
    for entry in box:
        if isinstance(entry, Unheld):
            return None
        try:
            numbers.append(float(entry))
        except OverflowError:
            return None
    return numbers


def _rectangle(box: list[float] | None) -> Rectangle | None:
    return None if box is None else (box[0], box[1], box[2], box[3])
