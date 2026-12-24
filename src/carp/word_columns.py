from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

from carp import word_alignment as w
from carp.local_word_alignment import _optimal_offsets
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _write
from carp.word_sequences import _follows, _ordinary


def _owner(word, regions):
    box = word.bbox
    rivals = [r for r in regions if overlap(box, r.bbox) >= 0.3 * area(box)]
    if len(rivals) != 1:
        return None
    r = rivals[0]
    if (
        r.uncertain
        or r.category.casefold() not in {"title", "section_header", "paragraph", "text"}
        or overlap(box, r.bbox) < 0.7 * area(box)
        or any(LITERAL_MARKUP.search(t) or "<table" in t.lower() for t in (r.text, *r.alternatives))
    ):
        return None
    return r.region_id


def _suffix(predicted, expected):
    order = []
    for n, choices in enumerate(_optimal_offsets(predicted, expected) or ()):
        word = predicted[n]
        if None in choices:
            return None
        if len(choices) > 1:
            choices = {j for j in choices if word[:-1] == expected[j] and word[-1:] in {".", ","}}
        if len(choices) != 1:
            return None
        order.append(next(iter(choices)))
    return order if all(a < b for a, b in pairwise(order)) else None


def _proposal(indices, regions, groups, labels, refs, words):
    boxes = [words[i].bbox for i in indices]
    if any(not w._page_box(box) for box in boxes):
        return None
    breaks = [n for n, (a, b) in enumerate(pairwise(boxes), 1) if b[0] <= a[0]]
    cut = breaks[0] if len(breaks) == 1 else 0
    if not 4 <= cut <= len(indices) - 4 or any(not _follows(a, b) for a, b in pairwise(boxes)):
        return None
    mids = [(b[1] + b[3]) / 2 for b in boxes]
    if max(mids[:cut]) >= min(b[1] for b in boxes[cut:]) or min(mids[cut:]) <= max(b[3] for b in boxes[:cut]):
        return None
    owners = [_owner(words[i], regions) for i in indices]
    lower = owners[cut]
    if None in owners or len(set(owners[cut:])) != 1 or lower in owners[:cut]:
        return None
    keys = dict.fromkeys(owners[:cut])
    if len(keys) < 2 or not any(lower in labels[i].reference_ids for i in indices[:cut]):
        return None
    upper = [j for key in keys for j in groups[key]]
    predicted = [labels[i].tokens[0].text for i in indices]
    header = [(refs[j].region_id, refs[j].text) for j in upper]
    if header != list(zip(owners[:cut], predicted[:cut], strict=True)):
        return None
    ids = {words[i].unit_id for i in indices}
    row = groups[lower]
    n = next((k for k, j in enumerate(row) if refs[j].unit_id in ids or not refs[j].unit_id), len(row))
    start = indices[0]
    if start < n or sum(refs[j].operation == "equal" for j in row[:n]) < 3:
        return None
    for i, j in enumerate(row[:n], start - n):
        word = words[i]
        following = i + 1 if i + 1 < start else start + cut
        if (
            refs[j].unit_id != word.unit_id
            or word.page != refs[j].page
            or not w._page_box(word.bbox)
            or _owner(word, regions) != lower
            or not _follows(word.bbox, words[following].bbox)
        ):
            return None
    tail = row[n:]
    scope = upper + tail
    if any(refs[j].suffix_unit_id or refs[j].continuation_unit_ids for j in scope):
        return None
    owned = {refs[j].unit_id for j in scope if refs[j].unit_id}
    if owned != {labels[i].unit_id for i in indices if labels[i].tokens[0].operation != "insert"}:
        return None
    order = _suffix(predicted[cut:], [refs[j].text for j in tail])
    if not order:
        return None
    target = upper + [tail[k] for k in order]
    equal = [word == refs[j].text for word, j in zip(predicted, target, strict=True)]
    lost = any(labels[i].correctness and not equal[k] for k, i in enumerate(indices))
    if lost or sum(equal[cut:]) * 2 < len(order):
        return None
    if any(refs[j].operation == "equal" for j in set(scope) - set(target)):
        return None
    return scope, target


def recover(result, regions, words, pages, labels, refs, counts):
    if not pages or not counts["source_regions"] or not counts["reference_delete"]:
        return
    sources, blocks, groups = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    parents = result.source_assignments
    for i, parent in enumerate(parents):
        if words[i].page in pages and parent.source_region_index is not None:
            sources[words[i].page, parent.source_region_index].append(i)
    for region in regions:
        blocks[region.page].append(region)
    for j, ref in enumerate(refs):
        groups[ref.page][ref.region_id].append(j)
    for (page, _), indices in sources.items():
        if (
            len(indices) < 8
            or indices[-1] - indices[0] + 1 != len(indices)
            or any(not _ordinary(labels[i]) or parents[i].tied_candidates != 1 for i in indices)
            or not any(labels[i].correctness == 0 for i in indices)
            or not all(w._page_box(r.bbox) for r in blocks[page])
        ):
            continue
        proposal = _proposal(indices, blocks[page], groups[page], labels, refs, words)
        if not proposal:
            continue
        scope, target = proposal
        for j in scope:
            counts["reference_" + refs[j].operation] -= 1
            counts["reference_delete"] += 1
            refs[j] = replace(refs[j], operation="delete", unit_id=None, predicted_token_index=None)
        for i, j in zip(indices, target, strict=True):
            old = labels[i].tokens[0]
            op = "equal" if old.text == refs[j].text else "replace"
            counts["prediction_" + old.operation] -= 1
            counts["prediction_" + op] += 1
            counts["reference_delete"] -= 1
            counts["reference_" + op] += 1
            if op == "equal" and not labels[i].correctness:
                counts.update(correct_units=1, incorrect_units=-1)
            refs[j] = replace(refs[j], operation=op, unit_id=words[i].unit_id, predicted_token_index=0)
            _write(labels, i, refs[j], "exact_region_sequence" if op == "equal" else "token_edit_error")
