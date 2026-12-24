from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from threading import Event

from rapidfuzz.distance import Levenshtein

from carp.empty_checkboxes import canonical_controls, control_plan, order_controls
from carp.footnotes import marker_positions, normalize_markers
from carp.form_fields import order_fields
from carp.scoring.pulse.api import SOURCE_REVISION
from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.document import TEXT, Block, GradedDocument
from carp.scoring.pulse.geometry import Rectangle, area, overlap
from carp.scoring.pulse.matching.passes import matched
from carp.scoring.pulse.text.cells import element_parts, styled_cells
from carp.scoring.pulse.text.clean import cleaned, normalize_florin
from carp.scoring.pulse.text.tokens import CJK
from carp.scoring.pulse.text.tokens import words as split_words

PROTOCOL = "pulse_word_alignment_v13"
FIELD_ORDER_POLICY = "verified_form_fields_v1"
CHECKBOX_POLICY = "equivalent_empty_v1"
POSITION_POLICY = "pdf_token_v2"
PARENT_POLICY = "provider_text_v1"
TARGET = "pulse_aligned_native_word_agreement"
ATTRIBUTION_PROTOCOL = f"{PROTOCOL}_attribution_v1"
ATTRIBUTION_TARGET = f"{TARGET}_checked_attribution"
_MIN_WORD_CONTAINMENT = 0.95
_SYLLABLES = CJK + "\uac00-\ud7a3"
_PIECES = re.compile(f"[{_SYLLABLES}]|[^{_SYLLABLES}\\s]+")
_AMOUNT = re.compile(r"[+-]?(?:\d+(?:[.,]\d+)*|[.,]\d+)")
_CURRENCY_PREFIX = re.compile(r"([A-Z]{0,3})(.)(.*)")
_CURRENCY_PLUS_GAP = re.compile(r"(\S) \+ (?=(?:\d+(?:[.,]\d+)*|[.,]\d+)%?[.,;:!?]*(?:\s|$))")
_NONTEXT = frozenset({"figure", "chart", "formula", "image", "picture"})


def _validate_identity(identity: str, page: int, text: str, bbox: Rectangle | None) -> None:
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("Every record needs a nonempty identifier")
    if type(page) is not int or page < 1:
        raise ValueError("Page must be a positive integer")
    if not isinstance(text, str):
        raise ValueError("Record text must be a string")
    if bbox is not None and (
        not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox)
        or bbox[2] <= bbox[0]
        or bbox[3] <= bbox[1]
    ):
        raise ValueError("Box must be a finite, positive-area (left, top, right, bottom) rectangle")


@dataclass(frozen=True)
class NativeWord:
    unit_id: str
    page: int
    text: str
    bbox: Rectangle | None = None
    source_region_id: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.unit_id, self.page, self.text, self.bbox)
        if self.source_region_id is not None and (
            not isinstance(self.source_region_id, str) or not self.source_region_id.strip()
        ):
            raise ValueError("Source region identifier must be a nonempty string or None")


@dataclass(frozen=True)
class SourceRegion:
    region_id: str
    page: int
    bbox: Rectangle | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.region_id, self.page, "" if self.text is None else self.text, self.bbox)


@dataclass(frozen=True)
class SourceAssignment:
    unit_id: str
    source_region_id: str | None
    source_region_index: int | None
    overlap_fraction: float | None
    candidate_count: int
    tied_candidates: int
    reason: str


@dataclass(frozen=True)
class ReferenceRegion:
    region_id: str
    page: int
    text: str
    category: str = "Text"
    bbox: Rectangle | None = None
    uncertain: bool = False
    alternatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_identity(self.region_id, self.page, self.text, self.bbox)
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("Reference category must be a nonempty string")
        if type(self.uncertain) is not bool:
            raise ValueError("Reference uncertainty must be boolean")
        if not isinstance(self.alternatives, (tuple, list)) or any(
            not isinstance(t, str) or not t.strip() for t in self.alternatives
        ):
            raise ValueError("Alternatives must be a list of nonempty region texts")
        if self.alternatives:
            values = [t.strip() for t in (self.text, *self.alternatives)]
            if not values[0] or len(set(values)) != len(values):
                raise ValueError("Require one nonempty primary reading and distinct alternatives")
            object.__setattr__(self, "alternatives", tuple(self.alternatives))


@dataclass(frozen=True)
class TokenAlignment:
    token_index: int
    text: str
    operation: str
    reference_id: str | None = None
    reference_page: int | None = None
    reference_token_index: int | None = None
    reference_text: str | None = None


@dataclass(frozen=True)
class ReferenceTokenAlignment:
    region_id: str
    page: int
    token_index: int
    text: str
    operation: str
    unit_id: str | None = None
    predicted_token_index: int | None = None
    suffix_unit_id: str | None = None
    continuation_unit_ids: tuple[str, ...] = ()
    wrapped_text: str | None = None
    superscript_text: str | None = None


@dataclass(frozen=True)
class WordAlignment:
    unit_id: str
    page: int
    correctness: int | None
    status: str
    reason: str
    token_count: int
    matched_tokens: int
    incorrect_tokens: int
    reference_ids: tuple[str, ...]
    tokens: tuple[TokenAlignment, ...]


@dataclass(frozen=True)
class AttributionConflict:
    token_index: int
    region_id: str
    reference_token_index: int | None
    candidate_count: int


@dataclass(frozen=True)
class AttributedWordAlignment(WordAlignment):
    attribution_conflicts: tuple[AttributionConflict, ...] = ()


@dataclass(frozen=True)
class AlignmentResult:
    labels: tuple[WordAlignment, ...]
    reference_tokens: tuple[ReferenceTokenAlignment, ...]
    accounting: dict[str, int]
    trusted_pages: tuple[int, ...]
    protocol: str = PROTOCOL
    source_revision: str = SOURCE_REVISION
    source_assignments: tuple[SourceAssignment, ...] = ()
    selected_readings: tuple[tuple[int, str, int], ...] = ()
    spatial_unit_ids: tuple[str, ...] = ()
    form_order_unit_ids: tuple[str, ...] = ()
    field_order_unit_ids: tuple[str, ...] = ()

    @property
    def omissions(self) -> tuple[ReferenceTokenAlignment, ...]:
        return tuple(token for token in self.reference_tokens if token.operation == "delete")


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int


def _amount_boundaries(value: str) -> list[int]:
    boundaries = {0, len(value)}
    percent = len(value) > 1 and value.endswith("%") and value[-2].isdigit()
    body = value[:-1] if percent else value
    prefix = _CURRENCY_PREFIX.fullmatch(body)
    currency = False
    if (
        prefix is not None
        and unicodedata.category(prefix[2]) == "Sc"
        and (not prefix[3] or _AMOUNT.fullmatch(prefix[3]))
    ):
        currency = True
        boundaries.update((len(prefix[1]), len(prefix[1]) + 1))
    elif len(body) > 1 and unicodedata.category(body[-1]) == "Sc" and _AMOUNT.fullmatch(body[:-1]):
        currency = True
        boundaries.add(len(body) - 1)
    if percent and (currency or _AMOUNT.fullmatch(body)):
        boundaries.add(len(body))
    return sorted(boundaries)


def _tokens(text: str) -> tuple[_Token, ...]:
    result = []
    for piece in _PIECES.finditer(text):
        values = split_words(piece.group())
        if len(values) != 1:
            raise AssertionError("Pulse token ownership and native-word provenance diverged")
        value = values[0][0]
        boundaries = _amount_boundaries(value)
        if len(boundaries) == 2:
            result.append(_Token(value, piece.start(), piece.end()))
            continue
        offset = piece.start() + piece.group().index(value)
        for start, end in pairwise(boundaries):
            result.append(_Token(value[start:end], offset + start, offset + end))
    return tuple(result)


def _canonical_tokens(text: str, styles: bytes) -> tuple[str, bytes]:
    gaps = {
        match.end() - 1
        for match in _CURRENCY_PLUS_GAP.finditer(text)
        if unicodedata.category(match[1]) == "Sc"
    }
    if gaps:
        text = "".join(char for i, char in enumerate(text) if i not in gaps)
        styles = bytes(style for i, style in enumerate(styles) if i not in gaps)
    pieces, mapped_styles = [], bytearray()
    for token in _tokens(text):
        if pieces:
            mapped_styles.append(0)
        pieces.append(token.text)
        within = text[token.start : token.end].find(token.text)
        if within < 0:
            raise AssertionError("Canonical token lost its normalized character provenance")
        start = token.start + within
        mapped_styles.extend(styles[start : start + len(token.text)])
    return " ".join(pieces), bytes(mapped_styles)


class _AlignmentDocument(DocumentOnDisk):
    def __init__(self, blocks: Sequence[Block]) -> None:
        self._blocks = tuple(replace(block, index=i) for i, block in enumerate(blocks))
        self._page_numbers = tuple(block.page for block in self._blocks)
        self._pages = tuple(sorted(set(self._page_numbers)))

    def __len__(self) -> int:
        return len(self._blocks)

    @property
    def pages(self) -> tuple[int, ...]:
        return self._pages

    def numbers(self, first_page: int, last_page: int) -> range:
        return range(bisect_left(self._page_numbers, first_page), bisect_right(self._page_numbers, last_page))

    def block(self, number: int) -> Block:
        return self._blocks[number]

    def loaded(self, first_page: int, last_page: int) -> GradedDocument:
        return GradedDocument(
            tuple(
                replace(self._blocks[number], index=i)
                for i, number in enumerate(self.numbers(first_page, last_page))
            )
        )


@dataclass(frozen=True)
class _ReferencePart:
    region: ReferenceRegion
    block: Block
    tokens: tuple[_Token, ...]
    token_offset: int


def _marked_text(text: str, positions: Collection[str]) -> tuple[str, bytes]:
    if not positions or not any(ch in text for ch in "*•⁂"):
        return cleaned(text, TEXT)
    protected = next((chr(i) for i in range(0xE000, 0xF900) if chr(i) not in text), None)
    if not protected:
        return cleaned(text, TEXT)
    content = normalize_markers(text, marker=protected, positions=positions)
    value, styles = cleaned(content, TEXT)
    if protected not in value:
        return value, styles
    result, mapped = [], bytearray()
    for i, char in enumerate(value):
        if char == protected:
            if not i or value[i - 1] != protected:
                result.append("^")
                mapped.append(styles[i])
            char = "*"
        result.append(char)
        mapped.append(styles[i])
    value = "".join(result)
    if "asterism" in positions and re.match(r"^\^\*\*(?:\s|$)", value):
        value = "* *" + value[3:]
    return value, bytes(mapped)


def _star_neighbors(left: NativeWord, right: NativeWord) -> bool:
    if left.page != right.page or left.source_region_id != right.source_region_id:
        return False
    if not all(w.text.strip() in {"*", r"\*"} for w in (left, right)):
        return False
    if not left.bbox or not right.bbox:
        return left.source_region_id is not None
    a, b = left.bbox, right.bbox
    height = min(a[3] - a[1], b[3] - b[1])
    return min(a[3], b[3]) - max(a[1], b[1]) >= height / 2 and 0 <= b[0] - a[2] <= height


def _native_markers(
    regions: Sequence[ReferenceRegion],
    words: Sequence[NativeWord],
    geometry: Collection[int],
) -> dict[int, set[str]]:
    marked: dict[int, list[tuple[ReferenceRegion, frozenset[str]]]] = defaultdict(list)
    for region in regions:
        if not region.uncertain and (positions := marker_positions(region.text, region.category)):
            marked[region.page].append((region, positions))
    if not marked:
        return {}
    allowed: dict[int, set[str]] = defaultdict(set)
    by_page = {p: [r for r in regions if r.page == p and r.bbox] for p in marked}
    for i, word in enumerate(words):
        if word.page not in marked or not any(ch in word.text for ch in "*•⁂"):
            continue
        if word.page in geometry and word.bbox and by_page[word.page]:
            threshold = 0.5 * area(word.bbox)
            owners = [r for r in by_page[word.page] if overlap(word.bbox, r.bbox) >= threshold]
            if len(owners) == 1:
                for region, positions in marked[word.page]:
                    if owners[0] is region:
                        allowed[i].update(positions)
            continue
        if sum(r.page == word.page for r in regions) == 1:
            allowed[i].update(marked[word.page][0][1])
            continue
        before, symbol, after = normalize_markers(word.text, marker="\x00").partition("\x00")
        if not symbol:
            continue
        if not before.strip() and i and words[i - 1].page == word.page:
            before = words[i - 1].text
        if not after.strip("\x00 ") and i + 1 < len(words) and words[i + 1].page == word.page:
            after = words[i + 1].text
        for region, positions in marked[word.page]:
            ref, _ = _marked_text(region.text, positions)
            chunks = re.split(r"\^\*+|^\* \*(?=\s|$)", ref.casefold())
            for pos in positions - {"asterism"}:
                context, index, targets = (
                    (after, 0, chunks[1:]) if pos == "prefix" else (before, -1, chunks[:-1])
                )
                terms = re.findall(r"\w+", context.casefold())
                if not terms:
                    continue
                for target in targets:
                    keys = re.findall(r"\w+", target)
                    if keys and terms[index] == keys[index]:
                        allowed[i].add(pos)
                        if pos == "prefix" and "asterism" in positions:
                            allowed[i].add("asterism")
    for i in range(1, len(words)):
        if "asterism" not in allowed.get(i, ()) or not _star_neighbors(words[i - 1], words[i]):
            continue
        if words[i].page in geometry and "asterism" not in allowed.get(i - 1, ()):
            continue
        if (i >= 2 and _star_neighbors(words[i - 2], words[i - 1])) or (
            i + 1 < len(words) and _star_neighbors(words[i], words[i + 1])
        ):
            continue
        allowed[i - 1].add("paired-star")
        allowed[i].add("paired-star")
    return allowed


def _native_text(text: str, positions: Collection[str]) -> tuple[str, bytes]:
    if "paired-star" in positions:
        return "*", bytes(1)
    if positions:
        positions = set(positions)
        if positions.intersection({"suffix", "internal"}):
            positions.update(("suffix", "internal"))
            if re.fullmatch(r"(?:<sup>)?\^?(?:\\?\*|•|⁂)+(?:</sup>)?", text.strip(), re.I):
                positions.add("prefix")
    return _marked_text(text, positions)


def _florin_context(
    words: Sequence[NativeWord], sources: Sequence[SourceAssignment]
) -> dict[int, tuple[str, bytes]]:
    def same_group(i, j):
        return words[i].page == words[j].page and (
            not sources or sources[i].source_region_index == sources[j].source_region_index
        )

    found = {}
    for i, word in enumerate(words):
        raw = word.text.strip()
        if not raw.startswith("ƒ"):
            continue
        before = words[i - 1].text if i and same_group(i, i - 1) else ""
        if raw == "ƒ":
            if i + 1 >= len(words) or not same_group(i, i + 1):
                continue
            left, right = word.bbox, words[i + 1].bbox
            if left and right:
                height = min(left[3] - left[1], right[3] - right[1])
                if min(left[3], right[3]) - max(left[1], right[1]) < height / 2:
                    continue
            after = words[i + 2].text if i + 2 < len(words) and same_group(i, i + 2) else ""
            context = f"{before} ƒ {words[i + 1].text} {after}"
            if normalize_florin(context)[len(before) + 1] == "f":
                found[i] = ("f", bytes(1))
        elif normalize_florin(raw) != raw:
            after = words[i + 1].text if i + 1 < len(words) and same_group(i, i + 1) else ""
            context = f"{before} {raw} {after}"
            if normalize_florin(context)[len(before) + 1] == "ƒ":
                found[i] = cleaned(word.text, "Code")
    return found


def _reference_parts(region: ReferenceRegion, geometry: Collection[int]) -> list[_ReferencePart]:
    canonical = canonical_controls(region, region.text)
    if canonical != region.text:
        region = replace(region, text=canonical)
    pieces: list[tuple[str, bytes]] = []
    if region.category.casefold() == "table":
        captions, tables, rest = element_parts(region.text)
        pieces.extend(cleaned(caption, TEXT) for caption in captions)
        for table in tables:
            pieces.extend(styled_cells(table))
        if rest:
            pieces.append(cleaned(rest, TEXT))
    elif "ƒ" in region.text and region.category.casefold() in {"code", "math", "formula", "equation"}:
        pieces.append(cleaned(region.text, region.category))
    else:
        pieces.append(_marked_text(region.text, marker_positions(region.text, region.category)))
    result, offset = [], 0
    for text, styles in pieces:
        text, styles = _canonical_tokens(text, styles)
        tokens = _tokens(text)
        if tokens:
            block = Block(
                0, TEXT, text, region.page, region.bbox if region.page in geometry else None, text, styles
            )
            result.append(_ReferencePart(region, block, tokens, offset))
            offset += len(tokens)
    return result


def _pages(values: Collection[int] | None, fallback: Collection[int], name: str) -> set[int]:
    result = set(fallback if values is None else values)
    if any(type(page) is not int or page < 1 for page in result):
        raise ValueError(f"{name} must contain positive integer pages")
    return result


def _scope_reason(
    word: NativeWord, excluded: Sequence[ReferenceRegion], geometry: Collection[int]
) -> str | None:
    if word.page not in geometry or word.bbox is None:
        return None
    for region in excluded:
        if region.page == word.page and region.bbox is not None:
            if overlap(word.bbox, region.bbox) / area(word.bbox) >= 0.5:
                return "excluded_reference_region"
    return None


def _unmatched_unknown(
    word: NativeWord, excluded: Sequence[ReferenceRegion], geometry: Collection[int]
) -> bool:
    masks = [region for region in excluded if region.page == word.page]
    if not masks:
        return False
    return (
        word.page not in geometry
        or word.bbox is None
        or any(region.bbox is None for region in masks)
        or _scope_reason(word, excluded, geometry) is not None
    )


def _resolve_parent_text(
    words: Sequence[NativeWord],
    regions: Sequence[SourceRegion],
    assigned: list[SourceAssignment],
    ambiguous: dict[int, list[tuple[float, float, int]]],
) -> None:
    tokens = {
        j: cleaned(regions[j].text, TEXT)[0].split()
        for j in {j for row in ambiguous.values() for _, _, j in row}
    }
    native = [cleaned(w.text, TEXT)[0].strip() for w in words]
    members: dict[int, list[int]] = defaultdict(list)
    for i, assignment in enumerate(assigned):
        if assignment.source_region_index is not None:
            members[assignment.source_region_index].append(i)

    moves = {}
    for i, candidates in ambiguous.items():
        token = native[i]
        if not any(c.isalnum() for c in token):
            continue
        hits = [(share, size, j) for share, size, j in candidates if token in tokens[j]]
        if len(hits) != 1:
            continue
        negative_share, size, j = hits[0]
        target = tokens[j]
        if j == assigned[i].source_region_index or len(target) < 2 or target.count(token) != 1:
            continue
        start = i - target.index(token)
        end = start + len(target)
        if start < 0 or end > len(words) or native[start:end] != target:
            continue
        if members[j] != [k for k in range(start, end) if k != i]:
            continue
        if not any(any(c.isalnum() for c in native[k]) for k in (i - 1, i + 1) if start <= k < end):
            continue
        moves[i] = replace(
            assigned[i],
            source_region_id=regions[j].region_id,
            source_region_index=j,
            overlap_fraction=-negative_share,
            tied_candidates=sum(c[:2] == (negative_share, size) for c in candidates),
            reason="provider_text",
        )

    leaving = {assigned[i].source_region_index for i in moves}
    incoming = Counter(a.source_region_index for a in moves.values())
    moves = {
        i: a
        for i, a in moves.items()
        if a.source_region_index not in leaving and incoming[a.source_region_index] == 1
    }
    for source in leaving:
        indices = members[source]
        order = [moves.get(i, assigned[i]).source_region_index for i in indices]
        if order == sorted(order):
            for i in indices:
                if i in moves:
                    assigned[i] = moves[i]


def _source_assignments(
    words: Sequence[NativeWord], regions: Sequence[SourceRegion] | None
) -> tuple[SourceAssignment, ...]:
    if regions is None:
        if any(word.source_region_id is not None for word in words):
            raise ValueError("Native parent identifiers require ordered source regions")
        return ()
    if any(not isinstance(region, SourceRegion) for region in regions):
        raise TypeError("source_regions must contain SourceRegion objects")
    indexed = {(region.page, region.region_id): i for i, region in enumerate(regions)}
    if len(indexed) != len(regions):
        raise ValueError("Source region identifiers must be unique within a page")
    by_page: dict[int, list[tuple[int, SourceRegion]]] = {}
    for index, region in enumerate(regions):
        by_page.setdefault(region.page, []).append((index, region))
    assignments = []
    ambiguous = {}
    for i, word in enumerate(words):
        if word.source_region_id is not None:
            index = indexed.get((word.page, word.source_region_id))
            if index is None:
                raise ValueError("Native parent identifier must resolve to a source region on its page")
            assignments.append(
                SourceAssignment(word.unit_id, word.source_region_id, index, None, 1, 1, "native_parent")
            )
            continue
        candidates = []
        if word.bbox is not None:
            for index, region in by_page.get(word.page, ()):
                if region.bbox is not None:
                    share = overlap(word.bbox, region.bbox) / area(word.bbox)
                    if share >= 0.5:
                        candidates.append((-share, area(region.bbox), index))
        if candidates:
            candidates.sort()
            if len(candidates) > 1 and all(regions[j].text is not None for _, _, j in candidates):
                ambiguous[i] = candidates
            negative_share, size, index = candidates[0]
            tied = sum(candidate[:2] == (negative_share, size) for candidate in candidates)
            assignments.append(
                SourceAssignment(
                    word.unit_id,
                    regions[index].region_id,
                    index,
                    -negative_share,
                    len(candidates),
                    tied,
                    "provider_geometry",
                )
            )
        else:
            assignments.append(
                SourceAssignment(
                    word.unit_id,
                    None,
                    None,
                    None,
                    0,
                    0,
                    "missing_native_geometry" if word.bbox is None else "no_source_region_candidate",
                )
            )
    if ambiguous:
        _resolve_parent_text(words, regions, assignments, ambiguous)
    return tuple(assignments)


def _case_pairs(reference: list[str], predicted: list[str]) -> Iterator[tuple[int, int]]:
    left = [t.casefold() for t in reference]
    right = [t.casefold() for t in predicted]
    counts, other = Counter(left), Counter(right)
    shared = {t for t in counts if counts[t] == other[t]}
    ri = [i for i, t in enumerate(left) if t in shared]
    pi = [i for i, t in enumerate(right) if t in shared]
    if [left[i] for i in ri] != [right[i] for i in pi]:
        return
    start = 0
    for end in range(1, len(ri) + 1):
        if end < len(ri) and ri[end] == ri[end - 1] + 1 and pi[end] == pi[end - 1] + 1:
            continue
        if any(reference[ri[i]] != predicted[pi[i]] for i in range(start, end)):
            yield from zip(ri[start:end], pi[start:end], strict=True)
        start = end


def _recover_case_links(
    parts: Sequence[_ReferencePart],
    words: Sequence[NativeWord],
    active: list[int],
    native_tokens: list[tuple[_Token, ...]],
    excluded: Sequence[ReferenceRegion],
    geometry: set[int],
    reference_edits: dict[tuple[int, int], ReferenceTokenAlignment],
    prediction_edits: dict[tuple[int, int], TokenAlignment],
) -> None:
    boxes: dict[int, list[tuple[int, Rectangle]]] = defaultdict(list)
    candidates: set[int] = set()
    for index, part in enumerate(parts):
        region = part.region
        if region.page not in geometry or region.bbox is None:
            continue
        if part.token_offset == 0:
            boxes[region.page].append((index, region.bbox))
        if region.category.casefold() != "table" and all(
            reference_edits[index, ti].operation == "delete" for ti in range(len(part.tokens))
        ):
            candidates.add(index)
    if not candidates:
        return
    pages = {parts[i].region.page for i in candidates}
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for wi in active:
        word = words[wi]
        if word.page not in pages or word.bbox is None:
            continue
        tokens = native_tokens[wi]
        if any((wi, ti) in prediction_edits for ti in range(len(tokens))):
            continue
        if _unmatched_unknown(word, excluded, geometry):
            continue
        threshold = 0.5 * area(word.bbox)
        hits = [i for i, box in boxes[word.page] if overlap(word.bbox, box) >= threshold]
        if len(hits) == 1 and hits[0] in candidates:
            groups[hits[0]].extend((wi, ti) for ti in range(len(tokens)))

    for index, owners in groups.items():
        part = parts[index]
        reference = [t.text for t in part.tokens]
        predicted = [native_tokens[wi][ti].text for wi, ti in owners]
        for ri, pi in _case_pairs(reference, predicted):
            wi, ti = owners[pi]
            ref = reference_edits[index, ri]
            operation = "equal" if ref.text == predicted[pi] else "replace"
            prediction_edits[wi, ti] = TokenAlignment(
                ti, predicted[pi], operation, ref.region_id, ref.page, ref.token_index, ref.text
            )
            reference_edits[index, ri] = replace(
                ref, operation=operation, unit_id=words[wi].unit_id, predicted_token_index=ti
            )


_TERMINAL_PUNCTUATION = frozenset(".,;:!?。、")


def _punctuation_neighbors(left, right, geometry):
    return unicodedata.normalize("NFKC", right.text.strip()) in _TERMINAL_PUNCTUATION and _adjacent_mark(
        left, right, geometry
    )


def _adjacent_mark(left, right, geometry):
    a, b = left.bbox, right.bbox
    if left.page != right.page or left.page not in geometry or a is None or b is None:
        return False
    height = min(a[3], b[3]) - max(a[1], b[1])
    return (
        height >= 0.5 * min(a[3] - a[1], b[3] - b[1])
        and a[0] < b[0]
        and a[2] < b[2]
        and -0.5 * (b[2] - b[0]) <= b[0] - a[2] <= 0.35 * (a[3] - a[1])
    )


def _recover_punctuation(
    parts, words, native_tokens, sources, excluded, geometry, partial, prediction_edits, reference_edits
):
    candidates = [
        i for i, (word, mark) in enumerate(pairwise(words)) if _punctuation_neighbors(word, mark, geometry)
    ]
    if not candidates:
        return set()
    anchors = {
        (ref.unit_id, ref.predicted_token_index): key
        for key, ref in reference_edits.items()
        if ref.operation == "replace" and ref.unit_id is not None
    }
    regions = defaultdict(dict)
    for part in parts:
        region = part.region
        if region.bbox is not None:
            regions[region.page][region.region_id] = region.bbox
    recovered = set()
    for i in candidates:
        indices = (i, i + 1)
        if any(len(native_tokens[k]) != 1 or (k, 0) in partial for k in indices):
            continue
        stem, mark = (native_tokens[k][0].text for k in indices)
        if not stem or not stem[-1].isalnum() or mark not in _TERMINAL_PUNCTUATION:
            continue
        if (
            sources
            and len({sources[k].source_region_id for k in indices if sources[k].source_region_id is not None})
            > 1
        ):
            continue
        linked = [
            k for k in indices if (k, 0) in prediction_edits and prediction_edits[k, 0].operation != "insert"
        ]
        if len(linked) != 1:
            continue
        anchor = linked[0]
        key = anchors.get((words[anchor].unit_id, 0))
        if key is None:
            continue
        ref = reference_edits[key]
        region = parts[key[0]].region
        if (
            ref.text != stem + mark
            or ref.page != words[i].page
            or region.category.casefold() == "table"
            or region.bbox is None
            or prediction_edits[anchor, 0].operation != "replace"
        ):
            continue
        if any(_unmatched_unknown(words[k], excluded, geometry) for k in indices):
            continue
        if any(
            [
                rid
                for rid, box in regions[ref.page].items()
                if overlap(words[k].bbox, box) >= 0.5 * area(words[k].bbox)
            ]
            != [ref.region_id]
            for k in indices
        ):
            continue
        reference_edits[key] = replace(
            ref,
            operation="equal",
            unit_id=words[i].unit_id,
            predicted_token_index=0,
            suffix_unit_id=words[i + 1].unit_id,
        )
        for k, text in zip(indices, (stem, mark), strict=True):
            prediction_edits[k, 0] = TokenAlignment(
                0, text, "equal", ref.region_id, ref.page, ref.token_index, ref.text
            )
            recovered.add(k)
    return recovered


def _line_break(left, right, geometry):
    a, b = left.bbox, right.bbox
    if left.page != right.page or left.page not in geometry or a is None or b is None:
        return False
    height = max(a[3] - a[1], b[3] - b[1])
    step = (b[1] + b[3] - a[1] - a[3]) / 2
    return (
        a[0] > b[0] and min(a[3] - a[1], b[3] - b[1]) >= 0.5 * height and 0.5 * height <= step <= 1.9 * height
    )


def _wrap_text(left, right):
    if not all(any(c.isalnum() for c in s) for s in (left, right)):
        return False
    text = left + right
    if not any(c.isalpha() for c in text) or any(c.isspace() for c in text):
        return False
    if re.search(r"^(?:[(\[<]*)(?:https?://|www\.)|^[^@]+@[^@]+\.", text, re.I):
        return True
    body = text.strip(".,;:!?()[]{}‘’“”\"'。、")
    return all(c.isalnum() or c in "-‐‑'’" or unicodedata.category(c).startswith("M") for c in body)


def _wrap_join(raw_left, first, second, target):
    joined = first + second
    if target.startswith(joined) or not first.endswith("-") or not raw_left.rstrip().endswith(("-", "‐")):
        return joined
    stem = first[:-1].lstrip("([{‘“\"'")
    tail = second.rstrip(".,;:!?)]}’”\"'")
    if not (len(stem) >= 2 and stem[-2:].isalpha() and len(tail) >= 2 and tail.isalpha()):
        return joined
    if all(piece.isalpha() for piece in re.split("['’]", stem)):
        return first[:-1] + second
    return joined


def _word_neighbors(left, right):
    a, b = left.bbox, right.bbox
    if left.page != right.page or a is None or b is None:
        return False
    height = max(a[3] - a[1], b[3] - b[1])
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * height and 0 <= b[0] - a[2] <= height


def _wrap_pairs(words, anchors, references, geometry):
    yield from pairwise(range(len(words)))
    for i in range(1, len(words) - 1):
        left = words[i]
        if left.page not in geometry or not left.text.rstrip().endswith(("-", "‐")):
            continue
        key = anchors.get((left.unit_id, 0))
        if key is None or references[key].operation != "replace":
            continue
        if not all(
            (neighbor := references.get((key[0], key[1] + step))) is not None
            and neighbor.operation == "equal"
            and neighbor.unit_id == words[i + step].unit_id
            and not neighbor.continuation_unit_ids
            and not neighbor.suffix_unit_id
            for step in (-1, 1)
        ):
            continue
        if not _word_neighbors(words[i - 1], left):
            continue
        candidates = [
            j
            for j, word in enumerate(words)
            if _line_break(left, word, geometry) and _word_neighbors(word, words[i + 1])
        ]
        if len(candidates) == 1:
            yield i, candidates[0]


def _recover_line_wraps(
    parts, words, native_tokens, sources, excluded, geometry, partial, prediction_edits, reference_edits
):
    anchors = {
        (ref.unit_id, ref.predicted_token_index): key
        for key, ref in reference_edits.items()
        if ref.operation == "replace" and ref.unit_id is not None
    }
    if not anchors:
        return set()
    regions = defaultdict(dict)
    for part in parts:
        region = part.region
        if region.bbox is not None:
            regions[region.page][region.region_id] = region.bbox
    spellings = {}
    recovered = set()
    for i, j in _wrap_pairs(words, anchors, reference_edits, geometry):
        left, right = words[i], words[j]
        if not _line_break(left, right, geometry):
            continue
        indices = (i, j)
        linked = [k for k in indices if (words[k].unit_id, 0) in anchors]
        if not linked and i + 2 < len(words) and (words[i + 2].unit_id, 0) in anchors:
            linked = [i + 2]
        if len(linked) != 1:
            continue
        key = anchors[words[linked[0]].unit_id, 0]
        ref = reference_edits[key]
        part = parts[key[0]]
        region = part.region
        if (
            ref.operation != "replace"
            or ref.page != left.page
            or region.bbox is None
            or region.category.casefold() == "table"
        ):
            continue
        x0, _, x1, _ = region.bbox
        margin = 0.2 * (x1 - x0)
        if left.bbox[2] < x1 - margin or right.bbox[0] > x0 + margin:
            continue
        first, second = (_native_text(words[k].text, ())[0].strip() for k in indices)
        if not _wrap_text(first, second):
            continue
        if key[0] not in spellings:
            text, _ = _marked_text(region.text, marker_positions(region.text, region.category))
            spans = _tokens(text)
            spellings[key[0]] = (text, spans)
        text, spans = spellings[key[0]]
        if len(spans) != len(part.tokens) or spans[key[1]].text != ref.text:
            continue
        token = spans[key[1]]
        target = text[token.start : token.end]
        joined = _wrap_join(left.text, first, second, target)
        if j != i + 1 and (joined != target or joined == first + second):
            continue
        if joined != target:
            if not target.startswith(joined) or i + 2 >= len(words):
                continue
            mark = words[i + 2]
            suffix = target[len(joined) :]
            if (
                not re.fullmatch(r"[)\]”’»]*[.,;:!?。、]?", suffix)
                or unicodedata.normalize("NFKC", mark.text.strip()) != suffix
                or not _adjacent_mark(right, mark, geometry)
            ):
                continue
            indices += (i + 2,)
        if linked[0] not in indices:
            continue
        if any(len(native_tokens[k]) != 1 or (k, 0) in partial for k in indices):
            continue
        if any(
            (k, 0) in prediction_edits
            and prediction_edits[k, 0].operation != ("replace" if k == linked[0] else "insert")
            for k in indices
        ):
            continue
        if (
            sources
            and len({sources[k].source_region_id for k in indices if sources[k].source_region_id is not None})
            > 1
        ):
            continue
        if any(_unmatched_unknown(words[k], excluded, geometry) for k in indices):
            continue
        if any(
            [
                rid
                for rid, box in regions[ref.page].items()
                if overlap(words[k].bbox, box) >= 0.5 * area(words[k].bbox)
            ]
            != [ref.region_id]
            for k in indices
        ):
            continue
        reference_edits[key] = replace(
            ref,
            operation="equal",
            unit_id=left.unit_id,
            predicted_token_index=0,
            continuation_unit_ids=tuple(words[k].unit_id for k in indices[1:]),
            wrapped_text=target,
        )
        for k in indices:
            prediction_edits[k, 0] = TokenAlignment(
                0, native_tokens[k][0].text, "equal", ref.region_id, ref.page, ref.token_index, ref.text
            )
            recovered.add(k)
    return recovered


_PROSE_SUP = re.compile(r"<sup\b[^>]*>([a-zA-Z]+|\(?[0-9]{1,3}\)?)</sup\s*>", re.I)
_ORDINAL_SUP = re.compile(r"(\d+\.?)\^(?:st|nd|rd|th)[.,;:!?]?")
_ABBREVIATION_SUP = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z])\.\^[a-z]{1,3}[.,;:!?]?")
_NUMBERED_NOTE = re.compile(r"(?:\(\^[0-9]{1,3}\)|\^\([0-9]{1,3}\))[.,;:!?]?")


def _prose_superscripts(parts):
    notes = {
        (part.region.page, part.tokens[0].text.replace("^", ""))
        for part in parts
        if part.region.category.casefold().replace("_", " ") in {"footnote", "page footnote"}
        and re.fullmatch(r"(?:\(\^?\d{1,3}\)|\^\(\d{1,3}\))", part.tokens[0].text)
    }
    for i, part in enumerate(parts):
        region = part.region
        if region.category.casefold() in {
            "table",
            "math",
            "equation",
            "code",
            "formula",
        } or not _PROSE_SUP.search(region.text):
            continue
        positions = marker_positions(region.text, region.category)
        text, _ = _marked_text(region.text, positions)
        marker = "\ue000"
        if marker in region.text or marker in text:
            continue
        tagged, _ = _marked_text(_PROSE_SUP.sub(marker + r"\1", region.text), positions)
        spans, marked = _tokens(text), _tokens(tagged)
        if len(spans) != len(part.tokens) or len(marked) != len(spans):
            continue
        for j, (token, raised) in enumerate(zip(spans, marked, strict=True)):
            if token.text != part.tokens[j].text:
                continue
            source = tagged[raised.start : raised.end]
            if source.count(marker) != 1:
                continue
            spelling = source.replace(marker, "^")
            target = source.replace(marker, "")
            if text[token.start : token.end] not in (spelling, target):
                continue
            note = _NUMBERED_NOTE.fullmatch(spelling)
            ordinal = _ORDINAL_SUP.fullmatch(spelling)
            if note and (region.page, target.rstrip(".,;:!?")) in notes:
                cut = target.index(")") + 1
            elif ordinal:
                cut = len(ordinal[1])
            elif _ABBREVIATION_SUP.fullmatch(spelling):
                cut = spelling.index("^")
            else:
                continue
            yield (i, j), target, cut


def _superscript_neighbors(left, right):
    a, b = left.bbox, right.bbox
    if a is None or b is None or left.page != right.page:
        return False
    height = min(a[3] - a[1], b[3] - b[1])
    return (
        a[0] < b[0]
        and a[2] < b[2]
        and min(a[3], b[3]) - max(a[1], b[1]) >= 0.25 * height
        and -0.65 * (b[2] - b[0]) <= b[0] - a[2] <= 0.35 * (a[3] - a[1])
    )


def _recover_superscripts(
    parts, words, native_tokens, sources, excluded, geometry, partial, prediction_edits, reference_edits
):
    forms = list(_prose_superscripts(parts))
    if not forms:
        return set()
    by_unit = {word.unit_id: i for i, word in enumerate(words)}
    boxes = defaultdict(dict)
    for part in parts:
        region = part.region
        if region.bbox is not None:
            boxes[region.page][region.region_id] = region.bbox

    def visible(i):
        return _native_text(_PROSE_SUP.sub(r"\1", words[i].text), ())[0].strip()

    captions = {
        (part.region.page, part.region.region_id)
        for part in parts
        if part.region.category.casefold() == "caption"
    }

    def within_scope(k, ref):
        word = words[k]
        if _scope_reason(word, excluded, geometry) is None:
            return True
        if (ref.page, ref.region_id) not in captions or not local((k,), ref):
            return False
        caption = boxes[ref.page][ref.region_id]
        return all(
            not mask.uncertain
            and mask.category.casefold() in {"figure", "image", "picture"}
            and area(mask.bbox) > area(caption)
            and overlap(caption, mask.bbox) >= 0.5 * area(caption)
            for mask in excluded
            if mask.page == ref.page
            and mask.bbox is not None
            and overlap(word.bbox, mask.bbox) >= 0.5 * area(word.bbox)
        )

    def eligible(k, ref):
        if (
            not 0 <= k < len(words)
            or words[k].page != ref.page
            or len(native_tokens[k]) != 1
            or (k, 0) in partial
        ):
            return False
        link = prediction_edits.get((k, 0))
        if link is None:
            return not _unmatched_unknown(words[k], excluded, geometry)
        return link.operation in {"replace", "insert"} and within_scope(k, ref)

    def local(indices, ref):
        parents = {sources[i].source_region_id for i in indices} if sources else set()
        if len(parents - {None}) > 1:
            return False
        if ref.page not in geometry:
            return (
                len(parents) == 1
                and None not in parents
                and all(sources[i].tied_candidates == 1 for i in indices)
            )
        for k in indices:
            b = words[k].bbox
            if b is None or [
                rid for rid, box in boxes[ref.page].items() if overlap(b, box) >= 0.5 * area(b)
            ] != [ref.region_id]:
                return False
        return True

    recovered = set()
    for key, target, cut in forms:
        ref = reference_edits[key]
        if ref.operation != "replace" or ref.predicted_token_index != 0:
            continue
        anchor = by_unit[ref.unit_id]
        if not eligible(anchor, ref) or prediction_edits[anchor, 0].operation != "replace":
            continue
        if visible(anchor) == target:
            indices = (anchor,)
        else:
            if cut == len(target):
                continue
            start = anchor if visible(anchor) == target[:cut] else anchor - 1
            indices = (start, start + 1)
            if not all(eligible(k, ref) for k in indices):
                continue
            if (visible(start), visible(start + 1)) != (target[:cut], target[cut:]):
                continue
            if not _superscript_neighbors(words[start], words[start + 1]) or not local(indices, ref):
                continue
            other = start if start != anchor else start + 1
            link = prediction_edits.get((other, 0))
            if link and link.operation != "insert":
                prev_key = (key[0], key[1] - 1)
                prev = reference_edits.get(prev_key)
                neighbor = start - 1
                if (
                    other != start
                    or prev is None
                    or prev.operation != "replace"
                    or (prev.unit_id, prev.predicted_token_index) != (words[start].unit_id, 0)
                    or not eligible(neighbor, ref)
                    or not local((neighbor, start), ref)
                    or not _superscript_neighbors(words[neighbor], words[start])
                ):
                    continue
                free = prediction_edits.get((neighbor, 0))
                value = native_tokens[neighbor][0].text
                if (
                    (free and free.operation != "insert")
                    or value == prev.text
                    or value[-1:] not in _TERMINAL_PUNCTUATION
                    or prev.text[-1:] not in _TERMINAL_PUNCTUATION
                    or value[:-1] != prev.text[:-1]
                    or not any(ch.isalpha() for ch in value)
                ):
                    continue
                reference_edits[prev_key] = replace(prev, unit_id=words[neighbor].unit_id)
                prediction_edits[neighbor, 0] = replace(link, text=value)
        reference_edits[key] = replace(
            ref,
            operation="equal",
            unit_id=words[indices[0]].unit_id,
            superscript_text=target,
            continuation_unit_ids=tuple(words[k].unit_id for k in indices[1:]),
        )
        for k in indices:
            prediction_edits[k, 0] = TokenAlignment(
                0, native_tokens[k][0].text, "equal", ref.region_id, ref.page, ref.token_index, ref.text
            )
            recovered.add(k)
    return recovered


def _reading_evidence(result: AlignmentResult, region: ReferenceRegion) -> tuple[int, set, int]:
    key = region.page, region.region_id
    predicted = {
        (label.unit_id, t.token_index): t
        for label in result.labels
        for t in label.tokens
        if (t.reference_page, t.reference_id) == key
    }
    count = equals = 0
    for token in result.reference_tokens:
        if (token.page, token.region_id) != key:
            continue
        count += 1
        match = predicted.get((token.unit_id, token.predicted_token_index))
        if token.continuation_unit_ids or token.superscript_text is not None:
            pieces = [match, *(predicted.get((uid, 0)) for uid in token.continuation_unit_ids)]
            if token.operation == "equal" and all(
                piece is not None
                and piece.operation == "equal"
                and piece.reference_token_index == token.token_index
                and piece.reference_text == token.text
                for piece in pieces
            ):
                equals += 1
            continue
        suffix = ""
        if token.suffix_unit_id is not None:
            mark = predicted.get((token.suffix_unit_id, 0))
            if mark is None or mark.operation != "equal" or mark.reference_token_index != token.token_index:
                continue
            suffix = mark.text
        if (
            match is not None
            and token.operation == match.operation == "equal"
            and token.token_index == match.reference_token_index
            and token.text == match.text + suffix
        ):
            equals += 1
    return count, set(predicted), equals


def _choose_readings(regions, replay):
    primary = [replace(r, alternatives=()) if r.alternatives else r for r in regions]
    baseline = replay(primary)
    chosen = primary.copy()
    selections = []
    for i, region in enumerate(regions):
        if not region.alternatives or region.uncertain or region.category.casefold() in _NONTEXT:
            continue
        evidence = [_reading_evidence(baseline, region)]
        trial = primary.copy()
        for text in region.alternatives:
            trial[i] = replace(primary[i], text=text)
            evidence.append(_reading_evidence(replay(trial), region))
        pool = len(set().union(*(ids for _, ids, _ in evidence)))
        if not pool:
            continue
        scores = [2 * equal / (total + pool) for total, _, equal in evidence]
        best = max(range(len(scores)), key=scores.__getitem__)
        if best:
            chosen[i] = replace(primary[i], text=region.alternatives[best - 1])
            selections.append((region.page, region.region_id, best))
    return replace(replay(chosen), selected_readings=tuple(selections))


def _protect_mixed_number_boundary(parts, words, native_tokens, partial, prediction_edits, reference_edits):
    if not partial:
        return
    by_unit = {(words[w].unit_id, t): (w, t) for w, t in partial}
    claims = defaultdict(list)
    for key, ref in reference_edits.items():
        native = by_unit.get((ref.unit_id, ref.predicted_token_index))
        if native is not None:
            claims[native].append(key)
    for key, pair in claims.items():
        if len(pair) != 2:
            continue
        (a, i), (b, j) = pair
        if b != a + 1 or i != len(parts[a].tokens) - 1 or j != 0:
            continue
        region = parts[a].region
        if region is not parts[b].region or region.category.casefold() != "table":
            continue
        w, t = key
        text = native_tokens[w][t].text
        if any(reference_edits[k].operation != "replace" for k in pair):
            continue
        matches = [k for k in pair if reference_edits[k].text == text]
        if len(matches) != 1:
            continue
        winner = matches[0]
        other = pair[1] if winner == pair[0] else pair[0]
        edge = parts[b].tokens[:2] if other == pair[1] else parts[a].tokens[-2:]
        if len(edge) != 2 or not edge[0].text.isdecimal() or edge[1].text != "1/2":
            continue
        exact = replace(reference_edits[winner], operation="equal")
        reference_edits[winner] = exact
        reference_edits[other] = replace(
            reference_edits[other], operation="delete", unit_id=None, predicted_token_index=None
        )
        prediction_edits[key] = TokenAlignment(
            t, text, "equal", exact.region_id, exact.page, exact.token_index, text
        )
        partial.remove(key)


def _page_box(box):
    return (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _spatial_pairs(words, references, pages, resolver):
    def bands(box):
        return range(int(box[1] * 100), int(box[3] * 100) + 1)

    rows = defaultdict(list)
    for wi, word in enumerate(words):
        if word.page in pages and _page_box(word.bbox):
            for band in bands(word.bbox):
                rows[word.page, band].append(wi)
    hits = Counter()
    pairs = {}
    for key, ref in references.items():
        if ref.page not in pages:
            continue
        box = resolver(ref.page, ref.region_id, ref.token_index, ref.text)
        if not _page_box(box):
            continue
        neighbors = {wi for band in bands(box) for wi in rows.get((ref.page, band), ())}
        candidates = []
        for wi in neighbors:
            other = words[wi].bbox
            shared = overlap(box, other)
            if shared and shared >= 0.5 * min(area(box), area(other)):
                candidates.append(wi)
                hits[wi] += 1
        if len(candidates) != 1:
            continue
        wi = candidates[0]
        other = words[wi].bbox
        shared = overlap(box, other)
        small, large = sorted((area(box), area(other)))
        if shared < 0.7 * small or shared < 0.4 * large:
            continue
        if all(
            a[d] <= (b[d] + b[d + 2]) / 2 <= a[d + 2] for a, b in ((box, other), (other, box)) for d in (0, 1)
        ):
            pairs[wi] = key
    return {wi: key for wi, key in pairs.items() if hits[wi] == 1}


def _recover_spatial(words, native_tokens, excluded, pages, partial, predictions, references, resolver):
    pairs = _spatial_pairs(words, references, pages, resolver)
    claims = defaultdict(list)
    for key, ref in references.items():
        for uid in (ref.unit_id, ref.suffix_unit_id, *ref.continuation_unit_ids):
            if uid is not None:
                claims[uid].append(key)
    by_unit = {words[wi].unit_id: wi for wi in pairs}
    by_ref = {key: wi for wi, key in pairs.items()}
    dependencies = {}
    equal = set()
    for wi, key in pairs.items():
        word, target = words[wi], references[key]
        if len(native_tokens[wi]) != 1 or _unmatched_unknown(word, excluded, pages):
            continue
        text = native_tokens[wi][0].text
        pred = predictions.get((wi, 0))
        old = claims.get(word.unit_id, ())
        owners = [references[k] for k in old]
        if any(
            ref.unit_id != word.unit_id
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.superscript_text is not None
            or ref.page != word.page
            for ref in owners
        ):
            continue
        if (wi, 0) in partial:
            if (
                len(old) < 2
                or text != target.text
                or any(ref.operation != "replace" for ref in owners)
                or not any(
                    pred
                    == TokenAlignment(0, text, "replace", ref.region_id, ref.page, ref.token_index, ref.text)
                    for ref in owners
                )
            ):
                continue
        elif old:
            ref = owners[0]
            if (
                len(old) != 1
                or old[0] == key
                or ref.operation not in ("equal", "replace")
                or pred
                != TokenAlignment(0, text, ref.operation, ref.region_id, ref.page, ref.token_index, ref.text)
                or (ref.operation == "equal") != (text == ref.text)
            ):
                continue
        elif pred is not None and pred.operation != "insert":
            continue
        if target.operation not in ("equal", "replace", "delete"):
            continue
        correct = pred is not None and pred.operation == "equal"
        if correct != (target.operation == "equal") or (correct and text != target.text):
            continue
        neighbors = [by_ref.get(k) for k in old]
        if target.unit_id is not None:
            neighbors.append(by_unit.get(target.unit_id))
        dependencies[wi] = neighbors
        if text == target.text:
            equal.add(wi)

    changed = set()
    pending = set(dependencies)
    while pending:
        stack = [pending.pop()]
        group = set()
        closed = True
        while stack:
            wi = stack.pop()
            if wi not in dependencies:
                closed = False
            elif wi not in group:
                group.add(wi)
                stack.extend(dependencies[wi])
        pending.difference_update(group)
        if closed and not group.isdisjoint(equal):
            if not group <= equal and any((wi, 0) in partial for wi in group):
                continue
            changed.update(group)

    for wi in changed:
        partial.discard((wi, 0))
        key = pairs[wi]
        ref = references[key]
        op = "equal" if wi in equal else "replace"
        predictions[wi, 0] = TokenAlignment(
            0, native_tokens[wi][0].text, op, ref.region_id, ref.page, ref.token_index, ref.text
        )
        references[key] = replace(ref, operation=op, unit_id=words[wi].unit_id, predicted_token_index=0)
    return tuple(words[wi].unit_id for wi in sorted(changed))


def _competing_occurrences(
    refs: Sequence[ReferenceTokenAlignment], labels: Sequence[WordAlignment], geometry: Collection[int]
) -> dict[tuple[int, str, str], list[int]]:
    by_id = {label.unit_id: label for label in labels}
    alternatives = defaultdict(list)
    for ref in refs:
        if ref.page not in geometry or ref.operation not in {"delete", "replace"}:
            continue
        if ref.operation == "replace":
            assert ref.unit_id is not None and ref.predicted_token_index is not None
            owner = by_id[ref.unit_id]
            if (
                owner.reason == "partial_native_token_alignment"
                or owner.tokens[ref.predicted_token_index].text == ref.text
            ):
                continue
        alternatives[ref.page, ref.region_id, ref.text].append(ref.token_index)
    return alternatives


def _region_coverage(box: Rectangle | None, regions: Sequence[ReferenceRegion]) -> tuple[str | None, float]:
    if box is None:
        return None, 0.0
    owner, coverage = None, 0.0
    for region in regions:
        if region.bbox is None:
            return None, 0.0
        shared = overlap(region.bbox, box)
        if shared > 0:
            if owner is not None:
                return None, 0.0
            owner, coverage = region.region_id, shared / area(box)
    return owner, coverage


def _resolve_attribution_conflicts(
    labels: list[AttributedWordAlignment],
    words: Sequence[NativeWord],
    refs: Sequence[ReferenceTokenAlignment],
    regions: Sequence[ReferenceRegion],
    geometry: Collection[int],
    located: Collection[int],
) -> None:
    if not geometry:
        return
    alternatives = _competing_occurrences(refs, labels, geometry)
    if not alternatives:
        return
    spellings = {(page, text) for page, _, text in alternatives}
    by_page: dict[int, list[ReferenceRegion]] = defaultdict(list)
    for region in regions:
        by_page[region.page].append(region)
    ref_counts = Counter((ref.page, ref.region_id, ref.text) for ref in refs)
    native_counts: Counter[tuple[int, str, str]] = Counter()
    edits: dict[tuple[int, str, str], list[tuple[int, int]]] = defaultdict(list)
    unlocated = set()
    unresolved_groups = set()
    for i, (word, label) in enumerate(zip(words, labels, strict=True)):
        relevant = [token for token in label.tokens if (word.page, token.text) in spellings]
        if not relevant:
            continue
        region_id, coverage = _region_coverage(word.bbox, by_page[word.page])
        for token in relevant:
            equal_here = (
                token.operation == "equal"
                and token.reference_page == word.page
                and token.reference_id == region_id
            )
            cutoff = 0.5 if equal_here else _MIN_WORD_CONTAINMENT
            if region_id is None or coverage < cutoff:
                unlocated.add((word.page, token.text))
                continue
            key = (word.page, region_id, token.text)
            native_counts[key] += 1
            if (
                i not in located
                and label.reason == "token_edit_error"
                and token.operation in {"insert", "replace"}
            ):
                edits[key].append((i, token.token_index))
            elif not equal_here:
                unresolved_groups.add(key)

    by_word: dict[int, list[AttributionConflict]] = defaultdict(list)
    for key, positions in edits.items():
        page, region_id, text = key
        candidates = alternatives.get(key, [])
        if key in unresolved_groups or (page, text) in unlocated or native_counts[key] != ref_counts[key]:
            continue
        if len(positions) != len(candidates):
            continue
        index = candidates[0] if len(candidates) == 1 else None
        for wi, ti in positions:
            by_word[wi].append(AttributionConflict(ti, region_id, index, len(candidates)))
    for wi, conflicts in by_word.items():
        label = labels[wi]
        errors = label.incorrect_tokens - len(conflicts)
        labels[wi] = replace(
            label,
            correctness=0 if errors else None,
            status="predicted",
            reason=label.reason if errors else "ambiguous_word_attribution",
            incorrect_tokens=errors,
            attribution_conflicts=tuple(sorted(conflicts, key=lambda c: c.token_index)),
        )


def _with_attribution(result, words, regions, geometry, position_resolver):
    labels = [AttributedWordAlignment(**vars(label)) for label in result.labels]
    located = set()
    if position_resolver is not None and (pages := geometry.intersection(result.trusted_pages)):
        located.update(
            _spatial_pairs(words, dict(enumerate(result.reference_tokens)), pages, position_resolver)
        )
    _resolve_attribution_conflicts(labels, words, result.reference_tokens, regions, geometry, located)
    counts = dict(result.accounting)
    counts.update(
        labeled_units=sum(label.correctness is not None for label in labels),
        incorrect_units=sum(label.correctness == 0 for label in labels),
        unknown_units=sum(label.correctness is None for label in labels),
        ambiguous_attribution_tokens=sum(len(label.attribution_conflicts) for label in labels),
    )
    return replace(result, labels=tuple(labels), accounting=counts, protocol=ATTRIBUTION_PROTOCOL)


def align_words(
    regions: Sequence[ReferenceRegion],
    words: Sequence[NativeWord],
    *,
    annotated_pages: Collection[int] | None = None,
    geometry_pages: Collection[int] | None = None,
    source_regions: Sequence[SourceRegion] | None = None,
    position_resolver: Callable[[int, str, int, str], Rectangle | None] | None = None,
    field_resolver: Callable[[ReferenceRegion], Sequence[tuple[float, float]] | None] | None = None,
    check_attribution: bool = False,
) -> AlignmentResult:
    if any(not isinstance(region, ReferenceRegion) for region in regions):
        raise TypeError("regions must contain ReferenceRegion objects")
    if any(not isinstance(word, NativeWord) for word in words):
        raise TypeError("words must contain NativeWord objects")
    if len({word.unit_id for word in words}) != len(words):
        raise ValueError("Native unit identifiers must be unique within a document")
    if len({(region.page, region.region_id) for region in regions}) != len(regions):
        raise ValueError("Reference region identifiers must be unique within a page")
    source_assignments = _source_assignments(words, source_regions)
    annotated = _pages(annotated_pages, {region.page for region in regions}, "annotated_pages")
    geometry = _pages(geometry_pages, (), "geometry_pages")
    if not geometry <= annotated:
        raise ValueError("geometry_pages must be a subset of annotated_pages")

    def replay(readings):
        return _align_reading(
            readings,
            words,
            annotated,
            geometry,
            source_regions,
            source_assignments,
            position_resolver,
            field_resolver,
            regions,
        )

    result = _choose_readings(regions, replay) if any(r.alternatives for r in regions) else replay(regions)
    if check_attribution:
        return _with_attribution(result, words, regions, geometry, position_resolver)
    return result


def _align_reading(
    regions,
    words,
    annotated,
    geometry,
    source_regions,
    source_assignments,
    position_resolver,
    field_resolver,
    original_regions,
) -> AlignmentResult:
    excluded, parts = [], []
    for region in regions:
        if region.page not in annotated:
            continue
        if region.uncertain or region.category.casefold() in _NONTEXT:
            excluded.append(region)
            continue
        projected = _reference_parts(region, geometry)
        if not projected:
            excluded.append(region)
        parts.extend(projected)
    parts.sort(key=lambda part: part.region.page)
    markers = _native_markers(regions, words, geometry)
    florins = _florin_context(words, source_assignments)
    controls, attached, owners, protected_words = control_plan(regions, words, geometry)
    tails = {indices[1] for indices in controls.values() if len(indices) == 2}
    normal = [
        _canonical_tokens(*_native_text("☐", ()))
        if i in controls
        else _canonical_tokens(*(florins.get(i) or _native_text(attached.get(i, w.text), markers.get(i, ()))))
        for i, w in enumerate(words)
    ]
    native_tokens = [_tokens(text) for text, _ in normal]
    reasons: dict[int, str] = {}
    active = []
    for index, word in enumerate(words):
        if index in tails and word.page in annotated:
            native_tokens[index] = ()
            continue
        reason = (
            "page_not_annotated"
            if word.page not in annotated
            else "empty_normalized_word"
            if not native_tokens[index]
            else None
        )
        if reason:
            reasons[index] = reason
        else:
            active.append(index)
    active.sort(
        key=lambda index: (
            words[index].page,
            source_assignments[index].source_region_index
            if source_assignments and source_assignments[index].source_region_index is not None
            else len(source_regions or ()),
        )
    )
    ordered = order_controls(regions, words, geometry, active, source_assignments, controls)
    field_order = order_fields(
        original_regions,
        words,
        geometry,
        active,
        source_assignments if source_regions else (),
        controls,
        field_resolver,
    )
    output_blocks = [
        Block(
            i,
            TEXT,
            words[index].text,
            words[index].page,
            words[index].bbox if words[index].page in geometry else None,
            *normal[index],
        )
        for i, index in enumerate(active)
    ]
    truth_blocks = [part.block for part in parts]
    mask = None
    if owners:
        used = {
            c for block in (*truth_blocks, *output_blocks) for c in block.text if "\ue000" <= c <= "\uf8ff"
        }
        mask = next((chr(i) for i in range(0xE000, 0xF900) if chr(i) not in used), None)
        if mask:

            def protected(block):
                return replace(block, text=block.text.replace("☐", mask)) if "☐" in block.text else block

            truth_blocks = [
                protected(part.block) if (part.region.page, part.region.region_id) in owners else part.block
                for part in parts
            ]
            output_blocks = [
                protected(b) if i in protected_words else b
                for i, b in zip(active, output_blocks, strict=True)
            ]
    truth = _AlignmentDocument(truth_blocks)
    output = _AlignmentDocument(output_blocks)
    prediction_edits: dict[tuple[int, int], TokenAlignment] = {}
    reference_edits: dict[tuple[int, int], ReferenceTokenAlignment] = {}
    partial: set[tuple[int, int]] = set()
    for part_index, part in enumerate(parts):
        for token_index, token in enumerate(part.tokens):
            reference_edits[part_index, token_index] = ReferenceTokenAlignment(
                part.region.region_id, part.region.page, part.token_offset + token_index, token.text, "delete"
            )
    trusted: tuple[int, ...] = ()
    if parts and active:
        alignment = matched(truth, output, Event())
        trusted = alignment.trusted_pages
        for chunk in alignment.chunks:
            for block in chunk.blocks:
                if not chunk.on_core(block):
                    continue
                part_index = chunk.truth_numbers[block.index]
                part = parts[part_index]
                place = chunk.places.get(block.index)
                if place is None:
                    if block.index in chunk.excused_truth:
                        for ti in range(len(part.tokens)):
                            reference_edits[part_index, ti] = replace(
                                reference_edits[part_index, ti], operation="excluded"
                            )
                    continue
                stream = chunk.streams[place.stream]
                claimed = "".join(
                    stream.chars[at] if stream.holder[at] == place.holder else " "
                    for at in range(place.start, place.end)
                )
                if mask:
                    claimed = claimed.replace(mask, "☐")
                predicted = _tokens(claimed)
                destinations: list[tuple[int, int, bool]] = []
                for token in predicted:
                    start, end = place.start + token.start, place.start + token.end
                    owners = set(stream.owner[start:end]) - {-1}
                    if len(owners) != 1:
                        raise AssertionError("A normalized token spans native word records")
                    owner = owners.pop()
                    wi = active[chunk.output_numbers[owner]]
                    offset = stream.span[owner][0]
                    ti = bisect_right([piece.start for piece in native_tokens[wi]], start - offset) - 1
                    if ti < 0 or end - offset > native_tokens[wi][ti].end:
                        raise AssertionError("Matched token lost native-word provenance")
                    complete = token.text == native_tokens[wi][ti].text
                    destinations.append((wi, ti, complete))
                    if not complete:
                        partial.add((wi, ti))
                for opcode in Levenshtein.opcodes(
                    [token.text for token in part.tokens], [token.text for token in predicted]
                ):
                    if opcode.tag == "equal":
                        pairs = zip(
                            range(opcode.src_start, opcode.src_end),
                            range(opcode.dest_start, opcode.dest_end),
                            strict=True,
                        )
                    elif opcode.tag == "replace":
                        pairs = zip(
                            range(opcode.src_start, opcode.src_end),
                            range(opcode.dest_start, opcode.dest_end),
                            strict=True,
                        )
                    elif opcode.tag == "insert":
                        pairs = ((None, pi) for pi in range(opcode.dest_start, opcode.dest_end))
                    else:
                        continue
                    for ri, pi in pairs:
                        wi, ti, complete = destinations[pi]
                        operation = opcode.tag if complete else "replace"
                        reference = part.tokens[ri] if ri is not None else None
                        if (
                            operation == "equal"
                            and ri in (0, 1)
                            and reference.text == "*"
                            and "asterism" in marker_positions(part.region.text, part.region.category)
                            and "paired-star" not in markers.get(wi, ())
                            and not (
                                "asterism" in markers.get(wi, ()) and normal[wi][0].split()[:2] == ["*", "*"]
                            )
                        ):
                            operation = "replace"
                        candidate = TokenAlignment(
                            ti,
                            native_tokens[wi][ti].text,
                            operation,
                            part.region.region_id if ri is not None else None,
                            part.region.page if ri is not None else None,
                            part.token_offset + ri if ri is not None else None,
                            reference.text if reference is not None else None,
                        )
                        previous = prediction_edits.get((wi, ti))
                        if previous is not None:
                            partial.add((wi, ti))
                        prediction_edits[wi, ti] = candidate
                        if ri is not None:
                            reference_edits[part_index, ri] = ReferenceTokenAlignment(
                                part.region.region_id,
                                part.region.page,
                                part.token_offset + ri,
                                reference.text,
                                operation,
                                words[wi].unit_id,
                                ti,
                            )
    _protect_mixed_number_boundary(parts, words, native_tokens, partial, prediction_edits, reference_edits)
    if geometry:
        _recover_case_links(
            parts, words, active, native_tokens, excluded, geometry, reference_edits, prediction_edits
        )
    split_punctuation = (
        _recover_punctuation(
            parts,
            words,
            native_tokens,
            source_assignments,
            excluded,
            geometry,
            partial,
            prediction_edits,
            reference_edits,
        )
        if geometry
        else set()
    )
    wrapped = (
        _recover_line_wraps(
            parts,
            words,
            native_tokens,
            source_assignments,
            excluded,
            geometry,
            partial,
            prediction_edits,
            reference_edits,
        )
        if geometry
        else set()
    )
    superscripts = _recover_superscripts(
        parts,
        words,
        native_tokens,
        source_assignments,
        excluded,
        geometry,
        partial,
        prediction_edits,
        reference_edits,
    )
    spatial = ()
    if position_resolver is not None and (pages := geometry.intersection(trusted)):
        spatial = _recover_spatial(
            words,
            native_tokens,
            excluded,
            pages,
            partial,
            prediction_edits,
            reference_edits,
            position_resolver,
        )
    exact_controls = set()
    if controls:
        keys = {
            ref.unit_id: k
            for k, ref in reference_edits.items()
            if ref.text == "☐" and ref.operation == "equal"
        }
        for first, group in controls.items():
            edit = prediction_edits.get((first, 0))
            key = keys.get(words[first].unit_id)
            if len(group) > 1 and words[first].page in annotated:
                native_tokens[group[1]] = native_tokens[first]
            if (
                key is None
                or edit is None
                or edit.operation != "equal"
                or edit.reference_text != "☐"
                or (first, 0) in partial
            ):
                continue
            exact_controls.update(group)
            if len(group) == 2:
                last = group[1]
                prediction_edits[last, 0] = edit
                reference_edits[key] = replace(
                    reference_edits[key], continuation_unit_ids=(words[last].unit_id,)
                )
    refs = tuple(reference_edits[key] for key in sorted(reference_edits))
    references_by_word: dict[str, list[str]] = {}
    for token in refs:
        if token.unit_id is not None:
            references_by_word.setdefault(token.unit_id, []).append(token.region_id)
        if token.suffix_unit_id is not None:
            references_by_word.setdefault(token.suffix_unit_id, []).append(token.region_id)
        for uid in token.continuation_unit_ids:
            references_by_word.setdefault(uid, []).append(token.region_id)
    labels = []
    for wi, word in enumerate(words):
        token_labels = []
        unknown = _unmatched_unknown(word, excluded, geometry)
        for ti, token in enumerate(native_tokens[wi]):
            assigned = prediction_edits.get((wi, ti))
            if wi in reasons:
                assigned = TokenAlignment(ti, token.text, "unknown")
            elif assigned is None:
                assigned = TokenAlignment(ti, token.text, "unknown" if unknown else "insert")
            elif (wi, ti) in partial:
                assigned = replace(assigned, operation="replace")
            token_labels.append(assigned)
        successes = sum(token.operation == "equal" for token in token_labels)
        errors = sum(token.operation in {"replace", "insert"} for token in token_labels)
        if wi in reasons:
            correctness, reason = None, reasons[wi]
        elif errors:
            correctness = 0
            reason = (
                "partial_native_token_alignment"
                if any((wi, ti) in partial for ti in range(len(token_labels)))
                else "token_edit_error"
            )
        elif any(token.operation == "unknown" for token in token_labels):
            correctness = None
            reason = (
                _scope_reason(word, excluded, geometry) or "unresolved_output_on_incomplete_reference_page"
            )
        elif wi in exact_controls:
            correctness, reason = 1, "exact_empty_control"
        elif wi in superscripts:
            correctness, reason = 1, "exact_superscript"
        elif wi in wrapped:
            correctness, reason = 1, "exact_line_wrap"
        elif wi in split_punctuation:
            correctness, reason = 1, "exact_split_punctuation"
        else:
            correctness, reason = 1, "all_native_tokens_equal"
        status = (
            "spurious"
            if correctness == 0 and all(token.operation == "insert" for token in token_labels)
            else "predicted"
        )
        labels.append(
            WordAlignment(
                word.unit_id,
                word.page,
                correctness,
                status,
                reason,
                len(token_labels),
                successes,
                errors,
                tuple(dict.fromkeys(references_by_word.get(word.unit_id, ()))),
                tuple(token_labels),
            )
        )
    counts = Counter(
        native_units=len(words),
        labeled_units=sum(label.correctness is not None for label in labels),
        correct_units=sum(label.correctness == 1 for label in labels),
        incorrect_units=sum(label.correctness == 0 for label in labels),
        unknown_units=sum(label.correctness is None for label in labels),
        reference_tokens=len(refs),
        excluded_reference_regions=len(excluded),
        annotated_pages=len(annotated),
        native_normalized_tokens=sum(len(tokens) for tokens in native_tokens),
    )
    counts.update(
        {
            f"reference_{name}": sum(token.operation == name for token in refs)
            for name in ("equal", "replace", "delete", "excluded")
        }
    )
    counts.update(
        {
            f"prediction_{name}": sum(token.operation == name for label in labels for token in label.tokens)
            for name in ("equal", "replace", "insert", "unknown")
        }
    )
    if source_regions is not None:
        counts.update(
            source_regions=len(source_regions),
            source_assigned_units=sum(item.source_region_index is not None for item in source_assignments),
            source_unassigned_units=sum(item.source_region_index is None for item in source_assignments),
            source_parent_units=sum(item.reason == "native_parent" for item in source_assignments),
            source_geometry_units=sum(item.reason == "provider_geometry" for item in source_assignments),
            source_multiple_candidate_units=sum(item.candidate_count > 1 for item in source_assignments),
            source_tied_units=sum(item.tied_candidates > 1 for item in source_assignments),
        )
        if any(r.text is not None for r in source_regions):
            counts["source_text_units"] = sum(a.reason == "provider_text" for a in source_assignments)
    return AlignmentResult(
        tuple(labels),
        refs,
        dict(counts),
        tuple(trusted),
        source_assignments=source_assignments,
        spatial_unit_ids=spatial,
        form_order_unit_ids=ordered,
        field_order_unit_ids=field_order,
    )
