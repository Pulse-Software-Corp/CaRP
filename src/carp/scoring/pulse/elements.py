from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from itertools import chain
from typing import Final

from carp.scoring.pulse.json_source import JsonSource

ELEMENTS: Final = "elements"
MARKDOWN: Final = "markdown"
CATEGORY: Final = "category"
CONTENT: Final = "content"
PAGE: Final = "page"
BBOX: Final = "bbox"
SELECTED: Final = "selected"
CELLS: Final = "cells"
UNFLAGGED: Final = 0
FLAGGED_TRUE: Final = 1
FLAGGED_FALSE: Final = 2
KEY_KEPT: Final = 64
NUMBER_KEPT: Final = 1 << 18
BOX: Final = 8
NESTING: Final = 500
INTEGER_DIGITS: Final = 4300
NOT_JSON: Final = "the file isn't JSON"
_HEAD: Final = 4
_LITERALS: Final = frozenset("tfnNI")
_MINUS_INFINITY: Final = "-Infinity"
_NUMBER: Final = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_NUMBER_START: Final = re.compile(
    r"-?(?:(?:0|[1-9][0-9]*)(?:\.(?:[0-9]+(?:[eE][+-]?[0-9]*)?)?|[eE][+-]?[0-9]*)?)?"
)
_DIGIT_RUN: Final = re.compile(r"([0-9])[0-9]+")
_INTEGER: Final = re.compile(r"-?[0-9]+")
_IN_FILE: Final = 1
_IN_ELEMENTS: Final = 2
_IN_ELEMENT: Final = 3
_IN_BOX: Final = 4
_IN_CELLS: Final = 4
_IN_CELL: Final = 5

Number = int | float


class Unreadable(Exception):
    pass


class NoElements(Unreadable):
    pass


class Unheld(Enum):
    ABSENT = "absent"
    OTHER = "other"


@dataclass(frozen=True)
class SentElement:
    index: int
    category: str | Unheld
    page: Number | Unheld
    bbox: tuple[Number | Unheld, ...] | Unheld | None
    content_is_string: bool
    content: str | None
    selected: bool | None
    cells: bytes | None = None


class _Mark(Enum):
    BEGIN = "begin"


class _Members:
    def __init__(self) -> None:
        self.category: str | Unheld = Unheld.ABSENT
        self.page: Number | Unheld = Unheld.ABSENT
        self.bbox: tuple[Number | Unheld, ...] | Unheld | None = Unheld.ABSENT
        self.content_is_string = False
        self.content: str | None = None
        self.selected: bool | None = None
        self.cells: bytes | None = None


def walk(
    chunks: Iterable[bytes],
    take: Callable[[SentElement], None],
    *,
    begin: Callable[[], None],
    contents: bool = False,
) -> bool:
    reading = _Reading(_source(chunks), contents)
    for item in reading.items():
        if isinstance(item, SentElement):
            take(item)
        else:
            begin()
    return reading.markdown


def _source(chunks: Iterable[bytes]) -> JsonSource:
    stream = iter(chunks)
    head = b""
    while len(head) < _HEAD and (chunk := next(stream, None)) is not None:
        head += chunk
    return JsonSource(chain((head,), stream), json.detect_encoding(head), "surrogatepass")


class _Reading:
    def __init__(self, source: JsonSource, contents: bool) -> None:
        self._source = source
        self._contents = contents
        self.markdown = False
        self._elements: bool | None = None

    def items(self) -> Iterator[SentElement | _Mark]:
        try:
            yield from self._document()
        except ValueError as error:
            raise Unreadable(NOT_JSON) from error

    def _document(self) -> Iterator[SentElement | _Mark]:
        source = self._source
        first = source.peek()
        if first != "{":
            raise Unreadable("the file is empty" if first is None else "the file is not an object")
        source.take("{")
        if source.peek() != "}":
            yield from self._member()
            while source.peek() == ",":
                source.take(",")
                yield from self._member()
        source.take("}")
        if source.peek() is not None:
            raise Unreadable("the file goes on past its JSON")
        if self._elements is None:
            raise NoElements("the file has no elements")
        if not self._elements:
            raise Unreadable("the file's elements are not a list of objects")

    def _member(self) -> Iterator[SentElement | _Mark]:
        key = self._prefix(KEY_KEPT)
        self._source.take(":")
        if key == ELEMENTS:
            yield from self._element_list()
        elif key == MARKDOWN:
            self.markdown = self._source.peek() == '"'
            self._skip(_IN_FILE)
        else:
            self._skip(_IN_FILE)

    def _element_list(self) -> Iterator[SentElement | _Mark]:
        source = self._source
        self._elements = source.peek() == "["
        if not self._elements:
            self._skip(_IN_FILE)
            return
        yield _Mark.BEGIN
        source.take("[")
        index = 0
        if source.peek() != "]":
            while True:
                if self._elements and source.peek() == "{":
                    yield self._element(index)
                else:
                    self._elements = False
                    self._skip(_IN_ELEMENTS)
                index += 1
                if source.peek() != ",":
                    break
                source.take(",")
        source.take("]")

    def _element(self, index: int) -> SentElement:
        source = self._source
        members = _Members()
        source.take("{")
        if source.peek() != "}":
            self._element_member(members)
            while source.peek() == ",":
                source.take(",")
                self._element_member(members)
        source.take("}")
        return SentElement(
            index,
            members.category,
            members.page,
            members.bbox,
            members.content_is_string,
            members.content,
            members.selected,
            members.cells,
        )

    def _element_member(self, members: _Members) -> None:
        key = self._prefix(KEY_KEPT)
        self._source.take(":")
        is_string = self._source.peek() == '"'
        if key == CATEGORY:
            members.category = self._prefix(KEY_KEPT) if is_string else self._other(_IN_ELEMENT)
        elif key == CONTENT:
            members.content_is_string = is_string
            members.content = None
            if is_string and self._contents:
                members.content = self._whole()
            else:
                self._skip(_IN_ELEMENT)
        elif key == PAGE:
            members.page = self._number(_IN_ELEMENT)
        elif key == BBOX:
            members.bbox = self._box()
        elif key == SELECTED:
            members.selected = self._flag(_IN_ELEMENT)
        elif key == CELLS and self._contents:
            members.cells = self._cells()
        else:
            self._skip(_IN_ELEMENT)

    def _box(self) -> tuple[Number | Unheld, ...] | Unheld | None:
        source = self._source
        start = source.peek()
        if start in ('"', "{"):
            return self._other(_IN_ELEMENT)
        if start != "[":
            return None if self._scalar() is None else Unheld.OTHER
        source.take("[")
        entries: list[Number | Unheld] = []
        held = True
        if source.peek() != "]":
            while True:
                entry = self._number(_IN_BOX)
                held = held and len(entries) < BOX
                if held:
                    entries.append(entry)
                if source.peek() != ",":
                    break
                source.take(",")
        source.take("]")
        return tuple(entries) if held else Unheld.OTHER

    def _number(self, depth: int) -> Number | Unheld:
        if self._source.peek() in ('"', "{", "["):
            return self._other(depth)
        value = self._scalar(keep=True)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return Unheld.OTHER
        return value

    def _flag(self, depth: int) -> bool | None:
        if self._source.peek() in ('"', "{", "["):
            self._skip(depth)
            return None
        value = self._scalar()
        return value if isinstance(value, bool) else None

    def _cells(self) -> bytes | None:
        source = self._source
        if source.peek() != "[":
            self._skip(_IN_ELEMENT)
            return None
        self._open(_IN_ELEMENT, "[")
        flags = bytearray()
        if source.peek() != "]":
            while True:
                flags.append(self._selected_cell())
                if source.peek() != ",":
                    break
                source.take(",")
        source.take("]")
        return bytes(flags) if any(flags) else None

    def _selected_cell(self) -> int:
        source = self._source
        if source.peek() != "{":
            self._skip(_IN_CELLS)
            return UNFLAGGED
        self._open(_IN_CELLS, "{")
        selected: bool | None = None
        if source.peek() != "}":
            while True:
                key = self._prefix(KEY_KEPT)
                source.take(":")
                if key == SELECTED:
                    selected = self._flag(_IN_CELL)
                else:
                    self._skip(_IN_CELL)
                if source.peek() != ",":
                    break
                source.take(",")
        source.take("}")
        if selected is None:
            return UNFLAGGED
        return FLAGGED_TRUE if selected else FLAGGED_FALSE

    def _open(self, depth: int, opener: str) -> None:
        if depth >= NESTING:
            raise Unreadable(f"the file nests lists and objects more than {NESTING} deep")
        self._source.take(opener)

    def _other(self, depth: int) -> Unheld:
        self._skip(depth)
        return Unheld.OTHER

    def _skip(self, depth: int) -> None:
        source = self._source
        closers: list[str] = []
        while True:
            start = source.peek()
            if start == "{" or start == "[":
                if depth + len(closers) >= NESTING:
                    raise Unreadable(f"the file nests lists and objects more than {NESTING} deep")
                source.take(start)
                closers.append("}" if start == "{" else "]")
                if source.peek() != closers[-1]:
                    if start == "{":
                        self._skip_key()
                    continue
                source.take(closers.pop())
            elif start == '"':
                self._prefix(0)
            else:
                self._scalar()
            while closers and source.peek() != ",":
                source.take(closers.pop())
            if not closers:
                return
            source.take(",")
            if closers[-1] == "}":
                self._skip_key()

    def _skip_key(self) -> None:
        self._prefix(0)
        self._source.take(":")

    def _scalar(self, keep: bool = False) -> Number | bool | Unheld | None:
        source = self._source
        start = source.peek()
        if start is not None and start in _LITERALS:
            literal = source.scanned()[0]
            if not isinstance(literal, bool | int | float | None):
                raise Unreadable("a value is not JSON")
            return literal
        shape, held, size = "", [], 0
        for window in source.raw_number():
            size += len(window)
            if keep and size <= NUMBER_KEPT:
                held.append(window)
            shape = _DIGIT_RUN.sub(r"\g<1>0", shape + window)
            if not (_NUMBER_START.fullmatch(shape) or _MINUS_INFINITY.startswith(shape)):
                raise Unreadable("a value is not JSON")
        if not (_NUMBER.fullmatch(shape) or shape == _MINUS_INFINITY):
            raise Unreadable("a value is not JSON")
        if _INTEGER.fullmatch(shape) and size - shape.startswith("-") > INTEGER_DIGITS:
            raise Unreadable(f"a whole number has more than {INTEGER_DIGITS} digits")
        if not keep or size > NUMBER_KEPT:
            return Unheld.OTHER
        return _value("".join(held))

    def _prefix(self, kept: int) -> str:
        held = ""
        for window in self._source.raw_string():
            text = json.loads(f'"{window}"')
            if len(held) < kept:
                held += text[: kept - len(held)]
        return held

    def _whole(self) -> str:
        return "".join(json.loads(f'"{window}"') for window in self._source.raw_string())


def _value(text: str) -> Number:
    if text == _MINUS_INFINITY:
        return -math.inf
    return int(Decimal(text)) if _INTEGER.fullmatch(text) else float(text)
