from collections import Counter
from dataclasses import replace

from carp import word_alignment as w
from carp.scoring.pulse.geometry import area, iou, overlap
from carp.word_boundaries import _write


def _whole_signature(result, region, words, sources, i, j):
    parent = result.source_assignments[i].source_region_index
    if parent is None:
        return False
    source = sources[parent]
    text = region.text.split()
    if (
        len(text) < 2
        or source.page != region.page
        or (source.text or "").split() != text
        or not w._page_box(source.bbox)
        or iou(source.bbox, region.bbox) < 0.4
        or any(
            other.page == region.page
            and other is not source
            and w._page_box(other.bbox)
            and overlap(other.bbox, source.bbox) > 0.2 * area(source.bbox)
            for other in sources
        )
    ):
        return False
    members = [k for k, a in enumerate(result.source_assignments) if a.source_region_index == parent]
    if members != list(range(i, i + len(text))):
        return False
    refs = result.reference_tokens[j : j + len(text)]
    if len(refs) != len(text):
        return False
    for off, ref in enumerate(refs):
        k = i + off
        label, word, assignment = result.labels[k], words[k], result.source_assignments[k]
        if (
            assignment.reason != "native_parent"
            or (ref.page, ref.region_id, ref.token_index) != (region.page, region.region_id, off)
            or ref.unit_id != word.unit_id
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or label.token_count != 1
            or not (word.text == text[off] == ref.text == label.tokens[0].text)
            or (off and (label.reason != "all_native_tokens_equal" or ref.operation != "equal"))
            or not w._page_box(word.bbox)
            or overlap(word.bbox, source.bbox) < 0.9 * area(word.bbox)
            or overlap(word.bbox, region.bbox) < 0.5 * area(word.bbox)
        ):
            return False
    return True


def recover(result, regions, words, sources, pages):
    if not sources or not pages or not result.source_assignments:
        return result
    candidates = {
        label.unit_id: i
        for i, label in enumerate(result.labels)
        if label.page in pages
        and label.reason == "partial_native_token_alignment"
        and label.token_count == 1
        and len(label.reference_ids) == 2
    }
    if not candidates:
        return result
    by_id = {(r.page, r.region_id): r for r in regions}
    refs, labels = list(result.reference_tokens), list(result.labels)
    claims = Counter(ref.unit_id for ref in refs)
    counts = Counter(result.accounting)
    for j, first in enumerate(refs):
        if not j or first.unit_id not in candidates or first.token_index != 0:
            continue
        i, last = candidates[first.unit_id], refs[j - 1]
        body, signature = by_id[last.page, last.region_id], by_id[first.page, first.region_id]
        if (
            first.page != last.page
            or last.unit_id != first.unit_id
            or claims[first.unit_id] != 2
            or last.operation != "replace"
            or first.operation != "replace"
            or last.predicted_token_index != 0
            or last.suffix_unit_id
            or last.continuation_unit_ids
            or len(last.text) != 1
            or not last.text.isalpha()
            or body.category.casefold() != "paragraph"
            or body.uncertain
            or signature.category.casefold() != "signature"
            or signature.uncertain
            or signature.alternatives
            or not all(map(w._page_box, (body.bbox, signature.bbox)))
            or not overlap(body.bbox, signature.bbox)
            or not _whole_signature(result, signature, words, sources, i, j)
        ):
            continue
        refs[j - 1] = replace(last, operation="delete", unit_id=None, predicted_token_index=None)
        refs[j] = replace(first, operation="equal")
        _write(labels, i, refs[j], "all_native_tokens_equal")
        counts.update(
            correct_units=1,
            incorrect_units=-1,
            prediction_equal=1,
            prediction_replace=-1,
            reference_equal=1,
            reference_delete=1,
            reference_replace=-2,
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
