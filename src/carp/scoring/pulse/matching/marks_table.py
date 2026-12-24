from __future__ import annotations

import tempfile
from typing import IO, Final

import numpy as np
from numpy.typing import NDArray

from carp.scoring.pulse.matching.stream import STREAMS

SEARCHED: Final = 1
AMONG_MARKS: Final = 2
NO_MATCH: Final = -1
KEY: Final = np.dtype(
    [
        ("laid", "u1"),
        ("stream", "u1"),
        ("start", "<i8"),
        ("inside", "<i8"),
        ("end", "<i8"),
        ("edits", "<i8"),
        ("holder", "<i8"),
        ("opens", "<i8"),
    ]
)
BESIDE: Final = np.dtype([("free", "u1"), ("front", "<i8"), ("end", "<i8")])
Beside = tuple[bool, int, int]
BLANK_ROWS: Final = 1 << 16


def _blank(rows: int, dtype: np.dtype[np.void]) -> IO[bytes]:
    file = tempfile.TemporaryFile()
    blank = np.zeros(min(rows, BLANK_ROWS), dtype=dtype)
    if dtype is BESIDE:
        blank["front"] = blank["end"] = NO_MATCH
    for first in range(0, rows, BLANK_ROWS):
        file.write(blank[: min(BLANK_ROWS, rows - first)].tobytes())
    return file


class MarksTable:
    def __init__(self, truth: int, output: int) -> None:
        self._keys = _blank(truth, KEY)
        self._outputs = _blank(output, BESIDE)

    def keys(self, numbers: range) -> NDArray[np.void]:
        return _read(self._keys, KEY, numbers)

    def outputs(self, numbers: range) -> NDArray[np.void]:
        return _read(self._outputs, BESIDE, numbers)

    def output(self, number: int) -> Beside:
        return beside(self.outputs(range(number, number + 1))[0])

    def put_key(
        self, number: int, laid: int, place: tuple[str, int, int, int, int], who: tuple[int, int]
    ) -> None:
        stream, start, inside, end, edits = place
        row = (laid, STREAMS.index(stream), start, inside, end, edits, *who)
        _write(self._keys, KEY, number, row)

    def put_output(self, number: int, free: bool, front: int, end: int) -> None:
        _write(self._outputs, BESIDE, number, (free, front, end))

    def close(self) -> None:
        self._keys.close()
        self._outputs.close()


def beside(row: np.void) -> Beside:
    return bool(row["free"]), int(row["front"]), int(row["end"])


def _read(file: IO[bytes], dtype: np.dtype[np.void], numbers: range) -> NDArray[np.void]:
    file.seek(numbers.start * dtype.itemsize)
    return np.frombuffer(file.read(len(numbers) * dtype.itemsize), dtype=dtype).copy()


def _write(file: IO[bytes], dtype: np.dtype[np.void], number: int, row: tuple[int, ...]) -> None:
    file.seek(number * dtype.itemsize)
    file.write(np.array([row], dtype=dtype).tobytes())
