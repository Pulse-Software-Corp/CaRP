from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

from carp.scoring.pulse.document import Block, GradedDocument
from carp.scoring.pulse.matching.excused import Excused
from carp.scoring.pulse.matching.stream import Place, Stream
from carp.scoring.pulse.unmatched import Unmatched, left_unmatched


@dataclass(frozen=True)
class Chunk:
    first: int
    last: int
    truth: GradedDocument
    output: GradedDocument
    truth_numbers: range
    output_numbers: Sequence[int]
    blocks: tuple[Block, ...]
    places: Mapping[int, Place]
    streams: Mapping[str, Stream]
    origins: Mapping[str, int]
    excused_output: Excused
    excused_truth: Excused
    trusted: frozenset[int]

    def on_core(self, block: Block) -> bool:
        return self.first <= block.page <= self.last

    @cached_property
    def unmatched(self) -> Unmatched:
        core = range(self.first, self.last + 1)
        truth = (self.blocks, self.places, self.excused_truth)
        output = (self.output.blocks, self.streams, self.excused_output)
        return left_unmatched(core, *truth, *output, self.trusted)
