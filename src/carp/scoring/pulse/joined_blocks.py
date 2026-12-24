from __future__ import annotations

import heapq
import tempfile
from array import array
from collections.abc import Iterable, Iterator, Sequence
from typing import Final

WHOLE: Final = "q"
ENTRY_FIELDS: Final = 5
NEXT_FIELD: Final = 4
NO_BLOCK: Final = -1
ENCODING: Final = "utf-8"
SURROGATES: Final = "surrogatepass"


class JoinedBlocks:
    def __init__(self, tables: int) -> None:
        self._texts = tempfile.TemporaryFile()
        self._entries = tempfile.TemporaryFile()
        self._size = 0
        self._count = 0
        self._first = array(WHOLE, [NO_BLOCK]) * tables
        self._last = array(WHOLE, [NO_BLOCK]) * tables

    def join(self, table: int, number: int, text: str, styles: bytes = b"") -> None:
        encoded = text.encode(ENCODING, SURROGATES)
        self._texts.seek(self._size)
        self._texts.write(styles)
        self._texts.write(encoded)
        entry = array(WHOLE, [number, self._size, len(styles), len(encoded), NO_BLOCK])
        self._size += len(styles) + len(encoded)
        self._entries.seek(self._count * entry.itemsize * ENTRY_FIELDS)
        self._entries.write(entry.tobytes())
        last = self._last[table]
        if last == NO_BLOCK:
            self._first[table] = self._count
        else:
            self._entries.seek((last * ENTRY_FIELDS + NEXT_FIELD) * entry.itemsize)
            self._entries.write(array(WHOLE, [self._count]).tobytes())
        self._last[table] = self._count
        self._count += 1

    def chain(self, table: int) -> Iterator[tuple[int, str, bytes]]:
        at, size = self._first[table], array(WHOLE).itemsize * ENTRY_FIELDS
        while at != NO_BLOCK:
            self._entries.seek(at * size)
            number, start, characters, length, at = array(WHOLE, self._entries.read(size))
            self._texts.seek(start)
            styles = self._texts.read(characters)
            yield number, self._texts.read(length).decode(ENCODING, SURROGATES), styles

    def in_order(self, own: Iterable[int], tables: Sequence[int]) -> Iterator[tuple[int, str | None, bytes]]:
        apart: Iterator[tuple[int, str | None, bytes]] = ((number, None, b"") for number in own)
        chains = (self.chain(table) for table in tables)
        return heapq.merge(apart, *chains, key=lambda part: part[0])
