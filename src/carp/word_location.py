from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby

from carp.empty_checkboxes import _PAIR as _CONTROL_PAIR
from carp.empty_checkboxes import checked_control
from carp.footnotes import marker_positions
from carp.scoring.pulse.geometry import Rectangle, area, overlap
from carp.scoring.pulse.text.clean import cleaned
from carp.word_alignment import (
    _MIN_WORD_CONTAINMENT,
    _NONTEXT,
    NativeWord,
    ReferenceRegion,
    SourceRegion,
    _canonical_tokens,
    _florin_context,
    _native_text,
    _pages,
    _source_assignments,
    _validate_identity,
)


@dataclass(frozen=True)
class ReferenceWord:
    word_id: str
    region_id: str
    page: int
    text: str
    bbox: Rectangle

    def __post_init__(self) -> None:
        _validate_identity(self.word_id, self.page, self.text, self.bbox)
        if self.bbox is None:
            raise ValueError("Reference word requires a checked word box")
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ValueError("Reference word requires a parent region identifier")


@dataclass(frozen=True)
class WordLocationOutcome:
    correctness: float | None
    reason: str
    reference_word_id: str | None = None


class _PageWords:
    def __init__(self, words: list[ReferenceWord]) -> None:
        self.words = sorted(words, key=lambda word: word.bbox[1])
        self.tops = [word.bbox[1] for word in self.words]
        self.bottoms = list(accumulate((word.bbox[3] for word in self.words), max))

    def contenders(self, box: Rectangle) -> list[ReferenceWord]:
        first = bisect_right(self.bottoms, box[1])
        end = bisect_left(self.tops, box[3])
        box_area = area(box)
        return [
            word
            for word in self.words[first:end]
            if overlap(box, word.bbox) >= 0.30 * min(box_area, area(word.bbox))
        ]


def _sufficient_overlap(a: Rectangle, b: Rectangle) -> bool:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = width * height
    return (
        shared >= 0.50 * (area(a) + area(b) - shared)
        and width >= 0.75 * max(a[2] - a[0], b[2] - b[0])
        and height >= 0.55 * max(a[3] - a[1], b[3] - b[1])
    )


def _florins(words, owner):
    found = {}
    for _, group in groupby(words, key=lambda w: (w.page, owner(w))):
        run = list(group)
        for index, value in _florin_context(run, ()).items():
            item = run[index]
            key = (item.page, item.word_id) if isinstance(item, ReferenceWord) else item.unit_id
            found[key] = value
    return found


def _normalized_pair(parent, word, ref, native_florins, checked_florins):
    positions = marker_positions(parent.text, parent.category)
    control = checked_control(parent, ref.text)
    protected = parent.category.casefold() in {"code", "math", "formula", "equation"}

    def text(item, florin):
        value = item.text
        if _CONTROL_PAIR.fullmatch(value.strip()):
            return "☐" if control else " ".join(value.split())
        if protected:
            return _canonical_tokens(*cleaned(value, parent.category))[0]
        return _canonical_tokens(*(florin or _native_text(value, positions)))[0]

    return text(word, native_florins.get(word.unit_id)), text(
        ref, checked_florins.get((ref.page, ref.word_id))
    )


def match_word_locations(
    regions: Sequence[ReferenceRegion],
    words: Sequence[NativeWord],
    reference_words: Sequence[ReferenceWord],
    *,
    geometry_pages: Collection[int] | None,
    annotated_pages: Collection[int] | None,
    source_regions: Sequence[SourceRegion] | None = None,
) -> dict[str, WordLocationOutcome]:
    if any(not isinstance(region, ReferenceRegion) for region in regions):
        raise TypeError("regions must contain ReferenceRegion objects")
    if any(not isinstance(word, NativeWord) for word in words):
        raise TypeError("words must contain NativeWord objects")
    if any(not isinstance(word, ReferenceWord) for word in reference_words):
        raise TypeError("reference_words must contain ReferenceWord objects")

    parents = {(region.page, region.region_id): region for region in regions}
    if len(parents) != len(regions):
        raise ValueError("Reference region identifiers must be unique within a page")
    if len({word.unit_id for word in words}) != len(words):
        raise ValueError("Native unit identifiers must be unique within a document")
    if len({(word.page, word.word_id) for word in reference_words}) != len(reference_words):
        raise ValueError("Reference word identifiers must be unique within a page")
    annotated = _pages(annotated_pages, {region.page for region in regions}, "annotated_pages")
    geometry = _pages(geometry_pages, (), "geometry_pages")
    if not geometry <= annotated:
        raise ValueError("geometry_pages must be a subset of annotated_pages")

    by_page: dict[int, list[ReferenceWord]] = defaultdict(list)
    for ref in reference_words:
        if (ref.page, ref.region_id) not in parents:
            raise ValueError("Reference word must identify a parent region on its page")
        by_page[ref.page].append(ref)
    pages = {page: _PageWords(refs) for page, refs in by_page.items() if page in geometry}
    outcomes = {}
    unique_pairs = []
    degree: Counter[tuple[int, str]] = Counter()
    for word in words:
        if word.page not in annotated:
            reason = "unannotated_page"
        elif word.page not in geometry:
            reason = "unverified_page_geometry"
        elif word.bbox is None:
            reason = "missing_native_word_box"
        else:
            contenders = pages[word.page].contenders(word.bbox) if word.page in pages else []
            degree.update((ref.page, ref.word_id) for ref in contenders)
            if len(contenders) == 1:
                unique_pairs.append((word, word.bbox, contenders[0]))
                continue
            reason = "ambiguous_reference_words" if contenders else "no_reference_word_at_location"
        outcomes[word.unit_id] = WordLocationOutcome(None, reason)

    if source_regions is not None:
        assignments = _source_assignments(words, source_regions)
        native_florins = {words[i].unit_id: v for i, v in _florin_context(words, assignments).items()}
    else:
        native_florins = _florins(words, lambda w: w.source_region_id)
    checked_florins = _florins(reference_words, lambda w: w.region_id)
    for word, box, ref in unique_pairs:
        parent = parents[ref.page, ref.region_id]
        if degree[ref.page, ref.word_id] > 1:
            reason = "multiple_native_claims"
        elif not _sufficient_overlap(box, ref.bbox):
            reason = "partial_word_overlap"
        elif parent.uncertain or parent.category.casefold() in _NONTEXT:
            reason = "excluded_reference_region"
        elif parent.bbox and overlap(parent.bbox, ref.bbox) < _MIN_WORD_CONTAINMENT * area(ref.bbox):
            reason = "word_outside_reference_region"
        else:
            native_text, ref_text = _normalized_pair(parent, word, ref, native_florins, checked_florins)
            if native_text and ref_text:
                outcomes[word.unit_id] = WordLocationOutcome(
                    float(native_text == ref_text), "matched_reference_word", ref.word_id
                )
                continue
            reason = "empty_normalized_word"
        outcomes[word.unit_id] = WordLocationOutcome(None, reason)
    return outcomes
