from __future__ import annotations

import codecs
import json
import re
from collections.abc import Iterable, Iterator
from typing import Final

from pydantic import JsonValue

_DECODER: Final = json.JSONDecoder()
_AFTER: Final = frozenset(",:]} \t\n\r")
_BODY: Final = re.compile(r'[^"\\]*(?:\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\]*)*')
_ESCAPE: Final = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')
_HIGH: Final = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}")
_NUMBER_TEXT: Final = re.compile(f"[^{re.escape(''.join(sorted(_AFTER)))}]*")
WINDOW: Final = 1 << 18


class JsonSource:
    def __init__(self, chunks: Iterable[bytes], encoding: str = "utf-8", errors: str = "strict") -> None:
        self._chunks = iter(chunks)
        self._decoder = codecs.getincrementaldecoder(encoding)(errors)
        self._text = ""
        self._at = 0
        self._ended = False

    def _grow(self, at_least: int) -> bool:
        if self._ended:
            return False
        pieces, added = [self._text[self._at :]], 0
        while added < at_least and not self._ended:
            chunk = next(self._chunks, None)
            self._ended = chunk is None
            pieces.append(self._decoder.decode(chunk or b"", final=self._ended))
            added += len(pieces[-1])
        self._text, self._at = "".join(pieces), 0
        return True

    def peek(self) -> str | None:
        while True:
            while self._at < len(self._text) and self._text[self._at] in " \t\n\r":
                self._at += 1
            if self._at < len(self._text):
                return self._text[self._at]
            if not self._grow(1):
                return None

    def take(self, char: str) -> None:
        if self.peek() != char:
            raise ValueError(f"the JSON lacks a {char!r} where one belongs")
        self._at += 1

    def _decoded(self) -> tuple[JsonValue, int]:
        self.peek()
        while True:
            try:
                decoded: tuple[JsonValue, int] = _DECODER.raw_decode(self._text, self._at)
            except json.JSONDecodeError as error:
                if not _cut(error, len(self._text)) or not self._grow(len(self._text) - self._at + 1):
                    raise
                continue
            value, end = decoded
            size = len(self._text)
            if end <= size - 3 or (end < size and self._text[end] in _AFTER) or not self._grow(1):
                return value, end

    def value(self) -> JsonValue:
        value, self._at = self._decoded()
        return value

    def scanned(self) -> tuple[JsonValue, str]:
        value, end = self._decoded()
        written, self._at = self._text[self._at : end], end
        return value, written

    def string(self) -> Iterator[str]:
        self.take('"')
        while True:
            body = _BODY.match(self._text, self._at)
            end = body.end() if body else self._at
            if end > self._at:
                yield json.loads(f'"{self._text[self._at : end]}"')
                self._at = end
            if end < len(self._text) and self._text[end] == '"':
                self._at = end + 1
                return
            if len(self._text) - end >= 6 or not self._grow(1):
                raise ValueError("a JSON string is malformed or cut short")

    def raw_string(self) -> Iterator[str]:
        self.take('"')
        while True:
            limit = min(len(self._text), self._at + WINDOW)
            body = _BODY.match(self._text, self._at, limit)
            end = body.end() if body else self._at
            closed = end < len(self._text) and self._text[end] == '"'
            cut = end if closed else _before_pair(self._text, self._at, end)
            if cut > self._at:
                yield self._text[self._at : cut]
                self._at = cut
            if closed:
                self._at = end + 1
                return
            if end == limit < len(self._text) or _ESCAPE.match(self._text, end):
                continue
            if len(self._text) - end >= 6 or not self._grow(1):
                raise ValueError("a JSON string is malformed or cut short")

    def raw_number(self) -> Iterator[str]:
        self.peek()
        while True:
            limit = min(len(self._text), self._at + WINDOW)
            run = _NUMBER_TEXT.match(self._text, self._at, limit)
            end = run.end() if run else self._at
            if end > self._at:
                yield self._text[self._at : end]
                self._at = end
            if end < limit or (end == len(self._text) and not self._grow(1)):
                return


def _cut(error: json.JSONDecodeError, size: int) -> bool:
    return error.pos >= size - 9 or error.msg.startswith("Unterminated string")


def _before_pair(text: str, start: int, end: int) -> int:
    at = end - 6
    if at < start or not _HIGH.fullmatch(text, at, end):
        return end
    slashes = at
    while slashes > start and text[slashes - 1] == "\\":
        slashes -= 1
    return at if (at - slashes) % 2 == 0 else end
