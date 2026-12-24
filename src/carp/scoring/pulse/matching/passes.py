from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.matching.candidates import CandidateFile
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.coordinates import trusted_pages
from carp.scoring.pulse.matching.excused import OwnSides, own_sides
from carp.scoring.pulse.matching.finish import Laying, finish
from carp.scoring.pulse.matching.first_places import first_places
from carp.scoring.pulse.matching.marks_table import MarksTable
from carp.scoring.pulse.matching.place_table import PlaceTable
from carp.scoring.pulse.matching.settle import settle
from carp.scoring.pulse.matching.table_pairs import TablePairs, table_pairs
from carp.scoring.pulse.matching.window import CORE_PAGES, Offsets, Stop


@dataclass(frozen=True)
class Matched:
    chunks: Iterator[Chunk]
    trusted_pages: tuple[int, ...]


@dataclass(frozen=True)
class _Documents:
    truth: DocumentOnDisk
    output: DocumentOnDisk
    offsets: Offsets
    core: int
    stop: Stop
    own: OwnSides


def _placed(documents: _Documents, trusted: Collection[int]) -> PlaceTable:
    table, listed = PlaceTable(len(documents.truth)), CandidateFile()
    truth, output, offsets = documents.truth, documents.output, documents.offsets
    try:
        first_places(truth, output, offsets, trusted, table, listed, documents.core, documents.stop)
        settle(truth, table, listed, documents.stop)
    except BaseException:
        table.close()
        raise
    return table


def _finished(
    documents: _Documents,
    trusted: Collection[int],
    table: PlaceTable,
    *,
    deciding: bool,
    laying: Laying,
) -> Iterator[Chunk]:
    truth, output = documents.truth, documents.output
    return finish(
        truth,
        output,
        documents.offsets,
        trusted,
        table,
        documents.core,
        documents.stop,
        documents.own,
        deciding=deciding,
        laying=laying,
    )


def _marks(documents: _Documents) -> MarksTable | None:
    if not documents.offsets.marked:
        return None
    return MarksTable(len(documents.truth), len(documents.output))


def _vouched(chunks: Iterator[Chunk]) -> set[int]:
    pages: set[int] = set()
    for chunk in chunks:
        core = [block for block in chunk.blocks if chunk.on_core(block)]
        pages |= trusted_pages(core, chunk.places, chunk.streams)
    return pages


def _last_run(
    documents: _Documents, first: PlaceTable, marks: MarksTable | None, trusted: set[int]
) -> Iterator[Chunk]:
    table = first
    try:
        if trusted:
            first.close()
            table = _placed(documents, trusted)
            if marks is not None:
                marks.close()
                marks = _marks(documents)
                filling = Laying(marks, read=False)
                for _chunk in _finished(documents, trusted, table, deciding=True, laying=filling):
                    pass
        deciding = bool(trusted) and marks is None
        laying = Laying(marks, read=True)
        yield from _finished(documents, trusted, table, deciding=deciding, laying=laying)
    finally:
        table.close()
        if marks is not None:
            marks.close()


def matched(
    truth: DocumentOnDisk,
    output: DocumentOnDisk,
    stop: Stop,
    core: int = CORE_PAGES,
    pairs: TablePairs | None = None,
) -> Matched:
    paired = table_pairs(truth, output) if pairs is None else pairs
    documents = _Documents(truth, output, Offsets(output), core, stop, own_sides(truth, output, paired))
    first, marks = _placed(documents, ()), None
    try:
        marks = _marks(documents)
        filling = Laying(marks, read=False)
        trusted = _vouched(_finished(documents, (), first, deciding=True, laying=filling))
    except BaseException:
        first.close()
        if marks is not None:
            marks.close()
        raise
    return Matched(_last_run(documents, first, marks, trusted), tuple(sorted(trusted)))
