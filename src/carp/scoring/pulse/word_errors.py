from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import ClassVar, Final

from rapidfuzz.distance import Levenshtein

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import Block
from carp.scoring.pulse.matching.chunk import Chunk
from carp.scoring.pulse.matching.stream import Place, Stream, stream_of
from carp.scoring.pulse.text.tokens import Word, words

INSERT: Final = "insert"


@dataclass
class WordCount:
    truth: int = 0
    output: int = 0
    errors: int = 0


class WordErrors:
    item: ClassVar[str]
    keeps_excused: ClassVar[bool] = False

    def __init__(self, _truth: DocumentOnDisk, _output: DocumentOnDisk, _pairs: object) -> None:
        self.counted = WordCount()

    def add(self, chunk: Chunk) -> None:
        for block in chunk.blocks:
            if chunk.on_core(block):
                self._truth_block(chunk, block)
        paired = set(chunk.unmatched.pairs.values())
        for stream in chunk.streams.values():
            for index, (start, end) in stream.span.items():
                if chunk.on_core(chunk.output.blocks[index]) and index not in chunk.excused_output:
                    self._output_block(stream, start, end, paired=index in paired)

    def score(self) -> float | None:
        return share(self.counted.errors, self.counted.truth, self.counted.output)

    def _truth_block(self, chunk: Chunk, block: Block) -> None:
        mine = words(block.text)
        own = self._owned(owner for _, owner in mine)
        place = chunk.places.get(block.index)
        if place is None and block.index in chunk.excused_truth:
            self.counted.truth += own if self.keeps_excused else 0
            return
        self.counted.truth += own
        got = _read_as(chunk, block, place)
        if got is not None:
            self.counted.errors += self._owned(_charged(mine, words(got)))
        else:
            self.counted.errors += own

    def _output_block(self, stream: Stream, start: int, end: int, *, paired: bool) -> None:
        self.counted.output += self._owned(owner for _, owner in words(stream.chars[start:end]))
        if paired:
            return
        loose = unclaimed(stream, start, end)
        self.counted.errors += self._owned(owner for _, owner in words(loose))

    def _owned(self, owners: Iterable[str]) -> int:
        return sum(1 for owner in owners if owner == self.item)


def share(errors: int, truth: int, output: int) -> float | None:
    longer = max(truth, output)
    return max(0.0, 1.0 - errors / longer) if longer else None


def unclaimed(stream: Stream, start: int, end: int) -> str:
    return "".join(" " if stream.claimed[at] else stream.chars[at] for at in range(start, end))


def _read_as(chunk: Chunk, block: Block, place: Place | None) -> str | None:
    if place is not None:
        return _matched_text(chunk.streams[place.stream], place)
    pair = chunk.unmatched.pairs.get(block.index)
    if pair is None:
        return None
    stream = chunk.streams[stream_of(chunk.output.blocks[pair])]
    start, end = stream.span[pair]
    return stream.chars[start:end]


def _matched_text(stream: Stream, place: Place) -> str:
    span = range(place.start, place.end)
    return "".join(stream.chars[at] if stream.holder[at] == place.holder else " " for at in span)


def _charged(truth: list[Word], got: list[Word]) -> Iterator[str]:
    for edit in Levenshtein.editops([word for word, _ in truth], [word for word, _ in got]):
        yield got[edit.dest_pos][1] if edit.tag == INSERT else truth[edit.src_pos][1]
