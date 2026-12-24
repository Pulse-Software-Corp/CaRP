from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import edlib
from rapidfuzz.distance import Levenshtein

ALPHABET_LIMIT: Final = 256
OTHER: Final = "\xfe"
CLAIMED: Final = "\xff"


@dataclass(frozen=True)
class Alignment:
    edits: int
    locations: tuple[tuple[int, int], ...] = ()
    cigar: str = ""


def codes(text: str) -> dict[str, str]:
    numbered: dict[str, str] = {}
    for char in text:
        if char not in numbered:
            value = len(numbered) + 1
            numbered[char] = chr(value if value < ord(OTHER) else value + 2)
    return numbered


def aligned(query: str, target: str, *, mode: str, task: str = "distance") -> Alignment:
    if not query or not target:
        return Alignment(max(len(query), len(target)) if mode == "NW" else len(query))
    if len(set(query + target)) <= ALPHABET_LIMIT:
        result = edlib.align(query, target, mode=mode, task=task)
        places = tuple((int(first), int(last)) for first, last in result["locations"] if first is not None)
        return Alignment(int(result["editDistance"]), places, result["cigar"] or "")
    if task == "path":
        if mode != "NW":
            raise ValueError("Large-alphabet paths require end-to-end alignment")
        return _global_path(query, target)
    scores = _scores(query, target, mode == "HW")
    edits = scores[-1] if mode == "NW" else min(scores)
    if task == "distance":
        return Alignment(edits)
    ends = [len(target)] if mode == "NW" else [at for at, score in enumerate(scores) if score == edits]
    places = tuple((_start(query, target, end, edits) if mode == "HW" else 0, end - 1) for end in ends)
    return Alignment(edits, places)


def _scores(query: str, target: str, free_start: bool) -> list[int]:
    if not query:
        return [0] * (len(target) + 1) if free_start else list(range(len(target) + 1))
    equalities: dict[str, int] = {}
    for at, char in enumerate(query):
        equalities[char] = equalities.get(char, 0) | (1 << at)
    width, high = (1 << len(query)) - 1, 1 << (len(query) - 1)
    positive, negative, score = width, 0, len(query)
    scores = [score]
    for char in target:
        equal = equalities.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & high) - bool(minus & high)
        plus = (plus << 1) | (not free_start)
        minus <<= 1
        positive = (minus | ~(vertical | plus)) & width
        negative = plus & vertical & width
        scores.append(score)
    return scores


def _start(query: str, target: str, end: int, edits: int) -> int:
    low = max(0, end - len(query) - edits)
    scores = _scores(query[::-1], target[low:end][::-1], False)
    length = max(at for at, score in enumerate(scores) if score == edits)
    return end - length


def _global_path(query: str, target: str) -> Alignment:
    cigar: list[str] = []
    edits = 0
    for operation in Levenshtein.opcodes(query, target):
        source = operation.src_end - operation.src_start
        destination = operation.dest_end - operation.dest_start
        count = max(source, destination)
        step = {"equal": "=", "replace": "X", "delete": "I", "insert": "D"}[operation.tag]
        cigar.append(f"{count}{step}")
        edits += count if operation.tag != "equal" else 0
    return Alignment(edits, ((0, len(target) - 1),), "".join(cigar))
