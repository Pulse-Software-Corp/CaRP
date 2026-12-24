from __future__ import annotations

from dataclasses import replace
from typing import Final

from carp.scoring.pulse.document import Block, GradedDocument
from carp.scoring.pulse.text.tokens import BOX_MARKS

SPACE: Final = " "


def only_marks(text: str) -> bool:
    return bool(text) and all(word in BOX_MARKS for word in text.split(SPACE))


def standalone(text: str) -> bool:
    if not any(mark in text for mark in BOX_MARKS) or only_marks(text):
        return False
    return any(word in BOX_MARKS for word in text.split(SPACE))


def bare(text: str) -> tuple[str, list[int]]:
    if not standalone(text):
        return text, list(range(len(text)))
    kept: list[str] = []
    places: list[int] = []
    at = 0
    for word in text.split(SPACE):
        if word not in BOX_MARKS:
            if kept:
                kept.append(SPACE)
                places.append(at - 1)
            kept.append(word)
            places.extend(range(at, at + len(word)))
        at += len(word) + 1
    return "".join(kept), places


def searched(block: Block) -> Block:
    if not standalone(block.text):
        return block
    text, places = bare(block.text)
    styles = bytes(block.styles[at] for at in places)
    return replace(block, text=text, styles=styles, with_marks=len(block.text))


def searched_document(document: GradedDocument) -> GradedDocument:
    return GradedDocument(tuple(searched(block) for block in document.blocks))


def length(block: Block) -> int:
    return block.with_marks or len(block.text)
