from __future__ import annotations

import os
import tempfile
from array import array
from collections.abc import Iterable, Iterator
from typing import Final

BLOCK: Final = 1 << 20


class DiskRecords:
    def __init__(self) -> None:
        self._file = tempfile.TemporaryFile()
        self._ends = array("Q")

    def __len__(self) -> int:
        return len(self._ends)

    def add(self, pieces: Iterable[bytes]) -> int:
        end = self._end(len(self._ends))
        for piece in pieces:
            end += self._file.write(piece)
        self._file.flush()
        self._ends.append(end)
        return len(self._ends) - 1

    def drop(self, count: int) -> None:
        del self._ends[count:]
        end = self._end(count)
        self._file.truncate(end)
        self._file.seek(end)

    def read(self, index: int) -> bytes:
        start = self._end(index)
        return os.pread(self._file.fileno(), self._ends[index] - start, start)

    def __iter__(self) -> Iterator[bytes]:
        block, at = b"", 0
        for index, end in enumerate(self._ends):
            start = self._end(index)
            if end > at + len(block):
                block, at = os.pread(self._file.fileno(), max(BLOCK, end - start), start), start
            yield block[start - at : end - at]

    def _end(self, count: int) -> int:
        return self._ends[count - 1] if count else 0
