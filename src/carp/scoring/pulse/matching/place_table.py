from __future__ import annotations

import tempfile
from typing import Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.matching.stream import STREAMS

UNPLACED: Final = 0
UNDER_BOX: Final = 1
ASSIGNED: Final = 2
SECOND_LOOK: Final = 3
TAKEN_IN: Final = 4
ALONE: Final = -1
PLACE: Final = np.dtype([("by", "u1"), ("stream", "u1"), ("start", "<i8"), ("end", "<i8"), ("edits", "<i8")])
GROUP: Final = np.dtype([("group", "<i8"), ("last", "<i8")])
ROW: Final = np.dtype(PLACE.descr + GROUP.descr)
BLANK_ROWS: Final = 1 << 16
WholePlace = tuple[str, int, int, int]


class PlaceTable:
    def __init__(self, count: int) -> None:
        self._file = tempfile.TemporaryFile()
        blank = np.zeros(min(count, BLANK_ROWS), dtype=ROW)
        blank["group"] = blank["last"] = ALONE
        for first in range(0, count, BLANK_ROWS):
            self._file.write(blank[: min(BLANK_ROWS, count - first)].tobytes())

    def rows(self, numbers: range) -> NDArray[np.void]:
        self._file.seek(numbers.start * ROW.itemsize)
        read = self._file.read(len(numbers) * ROW.itemsize)
        return np.frombuffer(read, dtype=ROW).copy()

    def put(self, number: int, by: int, place: WholePlace | None = None) -> None:
        stream, start, end, edits = place or (STREAMS[0], 0, 0, 0)
        part = np.array([(by, STREAMS.index(stream), start, end, edits)], dtype=PLACE)
        self._file.seek(number * ROW.itemsize)
        self._file.write(part.tobytes())

    def group(self, number: int, first: int, last: int) -> None:
        part = np.array([(first, last)], dtype=GROUP)
        self._file.seek(number * ROW.itemsize + PLACE.itemsize)
        self._file.write(part.tobytes())

    def close(self) -> None:
        self._file.close()


def place_of(row: np.void) -> WholePlace:
    return STREAMS[int(row["stream"])], int(row["start"]), int(row["end"]), int(row["edits"])
