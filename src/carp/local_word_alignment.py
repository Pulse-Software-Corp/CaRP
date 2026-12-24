from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

from rapidfuzz.distance import Levenshtein

from carp.empty_checkboxes import control_plan
from carp.scoring.pulse.geometry import area, overlap
from carp.scoring.pulse.text.clean import cleaned
from carp.word_alignment import (
    _MIN_WORD_CONTAINMENT,
    _NONTEXT,
    _PROSE_SUP,
    NativeWord,
    ReferenceRegion,
    SourceRegion,
    _canonical_tokens,
    _florin_context,
    _native_markers,
    _native_text,
    _pages,
    _prose_superscripts,
    _punctuation_neighbors,
    _reference_parts,
    _source_assignments,
    _superscript_neighbors,
    align_words,
)

LOCAL_PROTOCOL = "region_local_word_alignment_v1"
TRANSCRIPT_TARGET = "normalized_local_word_transcription"
LOCATION_TARGET = "normalized_word_agreement_at_box"
_MAX_DP_CELLS = 500_000


@dataclass(frozen=True)
class TranscriptMatch:
    unit_id: str
    correctness: int | None
    reason: str
    region_id: str | None = None
    token_offsets: tuple[int | None, ...] = ()
    status: str = "predicted"


def _optimal_offsets(predicted: list[str], reference: list[str]) -> list[set[int | None]] | None:
    n, m = len(predicted), len(reference)
    if predicted == reference:
        return [{j} for j in range(n)]
    distance = Levenshtein.distance(predicted, reference)
    bounds = [(max(0, i - distance), min(m, i + distance)) for i in range(n + 1)]
    if sum(hi - lo + 1 for lo, hi in bounds) > _MAX_DP_CELLS:
        return None
    rows: list[list[int]] = []
    outside = distance + 1

    def cost(i: int, j: int) -> int:
        lo, hi = bounds[i]
        return rows[i][j - lo] if lo <= j <= hi else outside

    rows.append(list(range(bounds[0][1] + 1)))
    for i in range(1, n + 1):
        lo, hi = bounds[i]
        row = []
        for j in range(lo, hi + 1):
            diag = cost(i - 1, j - 1) + (predicted[i - 1] != reference[j - 1]) if j else outside
            left = row[-1] + 1 if row else outside
            row.append(min(cost(i - 1, j) + 1, left, diag))
        rows.append(row)

    choices: list[set[int | None]] = [set() for _ in predicted]
    active = {m}
    for i in range(n, 0, -1):
        prev = set()
        lo, hi = bounds[i]
        for j in range(hi, lo - 1, -1):
            if j not in active:
                continue
            here = cost(i, j)
            if here == cost(i - 1, j) + 1:
                choices[i - 1].add(None)
                prev.add(j)
            if j and here == cost(i - 1, j - 1) + (predicted[i - 1] != reference[j - 1]):
                choices[i - 1].add(j - 1)
                prev.add(j - 1)
            if j and here == cost(i, j - 1) + 1:
                active.add(j - 1)
        active = prev
    return choices


def _page_references(refs, page):
    parts = [
        part
        for region in refs
        if not region.uncertain and region.category.casefold() not in _NONTEXT
        for part in _reference_parts(region, {page})
    ]
    tokens = defaultdict(list)
    for part in parts:
        tokens[part.region.region_id].extend(t.text for t in part.tokens)
    forms = defaultdict(dict)
    for (i, j), target, cut in _prose_superscripts(parts):
        part = parts[i]
        forms[part.region.region_id][target[:cut], target[cut:]] = part.tokens[j].text
    return tokens, forms


def _region_labels(words, indices, region, ref, normalized, controls, parents, superscripts):
    vocabulary = set(ref)
    tokens = [normalized[i] for i in indices]
    tails, fragments = set(), set()
    unpaired = {
        k for k, i in enumerate(indices) if len(controls.get(i, ())) == 2 or controls.get(i - 1) == (i - 1, i)
    }
    visible = (
        [_native_text(_PROSE_SUP.sub(r"\1", words[i].text), ())[0].strip() for i in indices]
        if superscripts
        else []
    )
    if superscripts:
        full = {stem + suffix: token for (stem, suffix), token in superscripts.items()}
        for k, spelling in enumerate(visible):
            if len(tokens[k]) == 1 and tokens[k][0] not in vocabulary and spelling in full:
                tokens[k] = [full[spelling]]
    for k, (i, j) in enumerate(pairwise(indices)):
        if k in tails or j != i + 1 or parents.get(words[i].unit_id) != parents.get(words[j].unit_id):
            continue
        if controls.get(i) == (i, j):
            unpaired.difference_update((k, k + 1))
            tokens[k] = ["☐"]
            tails.add(k + 1)
        elif (
            superscripts
            and len(tokens[k]) == len(tokens[k + 1]) == 1
            and (visible[k], visible[k + 1]) in superscripts
            and _superscript_neighbors(words[i], words[j])
        ):
            if tokens[k][0] in vocabulary or tokens[k + 1][0] in vocabulary:
                fragments.update((k, k + 1))
            else:
                tokens[k] = [superscripts[visible[k], visible[k + 1]]]
                tails.add(k + 1)
        elif (
            region.category.casefold() != "table"
            and len(tokens[k]) == len(tokens[k + 1]) == 1
            and tokens[k][0][-1].isalnum()
            and _punctuation_neighbors(words[i], words[j], {region.page})
            and tokens[k][0] + tokens[k + 1][0] in vocabulary
        ):
            if tokens[k][0] in vocabulary:
                fragments.update((k, k + 1))
            else:
                tokens[k] = [tokens[k][0] + tokens[k + 1][0]]
                tails.add(k + 1)
    for k in tails:
        tokens[k] = []
    words = [words[i] for i in indices]
    flat = [token for unit in tokens for token in unit]
    choices = _optimal_offsets(flat, ref)
    for i, (left, right) in enumerate(pairwise(words)):
        if len(tokens[i]) == len(tokens[i + 1]) == 1 and left.bbox and right.bbox:
            joined = tokens[i][0].rstrip("-‐‑\u00ad") + tokens[i + 1][0]
            if joined in vocabulary and right.bbox[1] >= (left.bbox[1] + left.bbox[3]) / 2:
                fragments.update((i, i + 1))
    result = []
    offset = 0
    for i, (word, unit) in enumerate(zip(words, tokens, strict=True)):
        if i in tails:
            result.append(replace(result[-1], unit_id=word.unit_id))
            continue
        status = "predicted"
        reason, outcome, offsets = "unique_local_alignment", 1, []
        if i in unpaired:
            reason, outcome = "unresolved_split_control", None
        elif not unit:
            reason, outcome = "empty_normalized_word", None
        elif choices is None:
            reason, outcome = "region_alignment_too_large", None
        else:
            values = []
            for token, options in zip(unit, choices[offset : offset + len(unit)], strict=True):
                j = next(iter(options)) if len(options) == 1 else None
                offsets.append(j)
                if len(options) != 1:
                    values.append(None)
                elif j is not None and ref[j] == token:
                    values.append(1)
                elif token in vocabulary or i in fragments:
                    values.append(None)
                else:
                    values.append(0)
            if 0 in values:
                reason, outcome = "local_token_edit", 0
                if all(v == 0 for v in values) and all(j is None for j in offsets):
                    status = "spurious"
            elif None in values:
                reason, outcome = "unresolved_local_correspondence", None
        result.append(
            TranscriptMatch(word.unit_id, outcome, reason, region.region_id, tuple(offsets), status)
        )
        offset += len(unit)
    return result


def _interior(child, parent) -> bool:
    return area(child) < 0.95 * area(parent) and overlap(child, parent) >= 0.995 * area(child)


def _enclosing_artwork(caption: ReferenceRegion, mask: ReferenceRegion) -> bool:
    return (
        not mask.uncertain
        and mask.category.casefold() in {"figure", "image", "picture"}
        and area(mask.bbox) > area(caption.bbox)
        and overlap(caption.bbox, mask.bbox) >= 0.5 * area(caption.bbox)
    )


def match_local_transcripts(
    regions: Sequence[ReferenceRegion],
    words: Sequence[NativeWord],
    *,
    annotated_pages: Collection[int],
    geometry_pages: Collection[int],
    source_regions: Sequence[SourceRegion] | None = None,
) -> list[TranscriptMatch]:
    annotated = _pages(annotated_pages, (), "annotated_pages")
    geometry = _pages(geometry_pages, (), "geometry_pages")
    if not geometry <= annotated:
        raise ValueError("geometry_pages must be a subset of annotated_pages")
    if len({(r.page, r.region_id) for r in regions}) != len(regions):
        raise ValueError("Reference region identifiers must be unique within a page")
    if len({w.unit_id for w in words}) != len(words):
        raise ValueError("Native word unit IDs must be unique within a document")
    assignments = _source_assignments(words, source_regions)
    parents = {a.unit_id: a.source_region_index for a in assignments if a.source_region_index is not None}
    stream = {word.unit_id: i for i, word in enumerate(words)}
    by_page = defaultdict(list)
    refs_by_page = defaultdict(list)
    for word in words:
        by_page[word.page].append(word)
    for region in regions:
        refs_by_page[region.page].append(region)

    layouts = {}
    context_regions = []
    for page, refs in refs_by_page.items():
        if page not in geometry or page not in by_page or any(r.bbox is None for r in refs):
            continue
        ref_tokens, superscripts = _page_references(refs, page)
        eligible = [r for r in refs if ref_tokens.get(r.region_id)]
        nonleaves = {
            r.region_id for r in eligible if any(_interior(other.bbox, r.bbox) for other in eligible)
        }
        caption_masks = {
            r.region_id: {mask.region_id for mask in refs if _enclosing_artwork(r, mask)}
            for r in eligible
            if r.region_id not in nonleaves and r.category.casefold() == "caption"
        }
        containers = nonleaves.union(*caption_masks.values())
        context_regions.extend(r for r in refs if r.region_id not in containers)
        layouts[page] = ref_tokens, superscripts, eligible, nonleaves, caption_masks

    markers = _native_markers(context_regions, words, geometry)
    florins = _florin_context(words, assignments)
    controls, attached, _, _ = control_plan(context_regions, words, geometry)

    def normalize(i: int, category: str) -> list[str]:
        value = words[i].text
        if "ƒ" in value and category.casefold() in {"code", "math", "formula", "equation"}:
            return _canonical_tokens(*cleaned(value, category))[0].split()
        if controls.get(i) == (i,):
            return ["☐"]
        text = florins.get(i) or _native_text(attached.get(i, value), markers.get(i, ()))
        return _canonical_tokens(*text)[0].split()

    outputs = {}
    for page, page_words in by_page.items():
        refs = refs_by_page[page]
        if page not in annotated:
            for w in page_words:
                outputs[w.unit_id] = TranscriptMatch(w.unit_id, None, "page_not_annotated")
            continue
        if page not in geometry or not any(r.bbox for r in refs):
            fallback = align_words(
                refs,
                page_words,
                annotated_pages=[page],
                geometry_pages=[],
                source_regions=[r for r in source_regions if r.page == page]
                if source_regions is not None
                else None,
            )
            by_spelling = defaultdict(set)
            for label in fallback.labels:
                by_spelling[tuple(t.text for t in label.tokens)].add(label.correctness)
            for label in fallback.labels:
                if len(by_spelling[tuple(t.text for t in label.tokens)]) > 1:
                    outputs[label.unit_id] = TranscriptMatch(
                        label.unit_id, None, "ambiguous_page_text_occurrence"
                    )
                    continue
                outputs[label.unit_id] = TranscriptMatch(
                    label.unit_id,
                    label.correctness,
                    "page_text_only:" + label.reason,
                    label.reference_ids[0] if len(label.reference_ids) == 1 else None,
                    status=label.status,
                )
            continue
        if page not in layouts:
            for w in page_words:
                outputs[w.unit_id] = TranscriptMatch(w.unit_id, None, "incomplete_reference_geometry")
            continue
        ref_tokens, superscripts, eligible, nonleaves, caption_masks = layouts[page]
        groups, neighbors = defaultdict(list), defaultdict(list)
        for w in page_words:
            candidates = []
            masks = set()
            if w.bbox:
                for r in refs:
                    fraction = overlap(w.bbox, r.bbox) / area(w.bbox)
                    if fraction >= 0.5:
                        if ref_tokens.get(r.region_id):
                            candidates.append((r, fraction))
                        else:
                            masks.add(r.region_id)
            leaves = [(r, f) for r, f in candidates if r.region_id not in nonleaves]
            if (
                len(leaves) == 1
                and leaves[0][1] >= _MIN_WORD_CONTAINMENT
                and masks.issubset(caption_masks.get(leaves[0][0].region_id, ()))
                and all(r == leaves[0][0] or _interior(leaves[0][0].bbox, r.bbox) for r, _ in candidates)
            ):
                groups[leaves[0][0].region_id].append(stream[w.unit_id])
            else:
                outputs[w.unit_id] = TranscriptMatch(w.unit_id, None, "unresolved_reference_region")
                for region, _ in leaves:
                    neighbors[region.region_id].append(stream[w.unit_id])

        def order(index):
            return parents.get(words[index].unit_id, len(source_regions or ())), index

        for region in eligible:
            rid = region.region_id
            if not groups[rid]:
                continue
            normalized = {i: normalize(i, region.category) for i in groups[rid] + neighbors[rid]}
            context = (region, ref_tokens[rid], normalized, controls, parents, superscripts.get(rid))
            matches = _region_labels(words, sorted(groups[rid], key=order), *context)
            if neighbors[rid]:
                expanded = sorted(groups[rid] + neighbors[rid], key=order)
                alternate = {m.unit_id: m for m in _region_labels(words, expanded, *context)}
                matches = [
                    m
                    if m == alternate[m.unit_id]
                    else TranscriptMatch(m.unit_id, None, "ambiguous_region_neighbor", rid)
                    for m in matches
                ]
            outputs.update((m.unit_id, m) for m in matches)
    return [outputs[w.unit_id] for w in words]
