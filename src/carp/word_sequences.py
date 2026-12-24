from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import combinations, pairwise

from carp import word_alignment as w
from carp.local_word_alignment import _optimal_offsets
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _write

_PROSE = {
    "paragraph",
    "text",
    "title",
    "list_item",
    "section_header",
    "caption",
    "footnote",
    "page_header",
    "page_footer",
    "form_field",
}


def _ordinary(label):
    return label.token_count == 1 and label.reason in {"all_native_tokens_equal", "token_edit_error"}


def _follows(a, b):
    height = max(a[3] - a[1], b[3] - b[1])
    if min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * height:
        return a[0] < b[0] and a[2] < b[2] and -0.2 * height <= b[0] - a[2] <= 2 * height
    return b[0] < a[0] and 0.5 * height <= b[1] - a[1] <= 2 * height


def _ordered(a, b):
    height = max(a[3] - a[1], b[3] - b[1])
    return _follows(a, b) or (min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * height and b[0] >= a[2])


def _aligned(local, group, labels, refs, words, region, others):
    predicted = [labels[i].tokens[0].text if _ordinary(labels[i]) else None for i in local]
    reference = [refs[j].text for j in group]
    choices = _optimal_offsets(predicted, reference)
    if not choices:
        return
    run = deque(maxlen=3)
    for n, offsets in enumerate(choices):
        i = local[n]
        k = next(iter(offsets)) if len(offsets) == 1 else None
        if k is None or predicted[n] != reference[k]:
            run.clear()
            continue
        j = group[k]
        ref = refs[j]
        box = words[i].bbox
        if (
            ref.token_index != k
            or ref.operation not in {"equal", "delete", "replace"}
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.wrapped_text
            or ref.superscript_text
            or overlap(box, region.bbox) < 0.8 * area(box)
            or any(overlap(box, other) >= 0.3 * area(box) for other in others)
            or (
                (ref.operation == "equal" or labels[i].correctness == 1)
                and not (ref.operation == "equal" and ref.unit_id == words[i].unit_id)
            )
        ):
            run.clear()
            continue
        if run and (run[-1][1] != j - 1 or not _follows(words[run[-1][0]].bbox, box)):
            run.clear()
        run.append((i, j))
        if len(run) == 3 and sum(any(c.isalpha() for c in refs[t].text) for _, t in run) >= 2:
            yield from run


def _closed(proposals, labels, refs):
    by_id = {labels[i].unit_id: i for i in proposals}
    targets = set(proposals.values())
    if len(targets) != len(proposals):
        return {}
    previous = defaultdict(list)
    for j, r in enumerate(refs):
        for uid in (r.unit_id, r.suffix_unit_id, *r.continuation_unit_ids):
            if uid in by_id:
                previous[by_id[uid]].append(j)
    for i, j in list(proposals.items()):
        label = labels[i]
        old = previous[i]
        token = label.tokens[0]
        if token.operation == "insert" and not old:
            continue
        if len(old) == 1:
            r = refs[old[0]]
            if (
                r.unit_id == label.unit_id
                and r.page == label.page
                and r.operation == "replace"
                and r.predicted_token_index == 0
                and token
                == w.TokenAlignment(0, token.text, "replace", r.region_id, r.page, r.token_index, r.text)
            ):
                continue
        proposals.pop(i)
        targets.remove(j)
    while True:
        dropped = [
            i
            for i, j in proposals.items()
            if any(k not in targets for k in previous[i])
            or (refs[j].operation != "delete" and by_id.get(refs[j].unit_id) not in proposals)
        ]
        if not dropped:
            return proposals
        for i in dropped:
            targets.remove(proposals.pop(i))


def _interleaved(runs, labels, refs):
    for (a, left), (b, right) in combinations(runs, 2):
        if overlap(a, b) or max(min(left), min(right)) > min(max(left), max(right)):
            continue
        pair = left | right
        if max(pair) - min(pair) + 1 != len(pair):
            continue
        if not any(labels[i].correctness == 1 for i in pair):
            continue
        edits = {i: j for i, j in pair.items() if labels[i].reason == "token_edit_error"}
        if _closed(edits.copy(), labels, refs) == edits:
            yield from edits.items()


def recover(result, regions, words, pages, *, verified_pages=()):
    if not result.accounting.get("incorrect_units"):
        return result
    local_only = (
        set(verified_pages).difference(pages) if not result.accounting.get("source_regions") else set()
    )
    if local_only:
        local_only.difference_update(
            word.page
            for word in words
            if word.source_region_id or (word.bbox is not None and not w._page_box(word.bbox))
        )
    pages = pages | local_only
    if not pages:
        return result
    labels, refs = result.labels, result.reference_tokens
    groups = defaultdict(list)
    boxes = defaultdict(list)
    for j, ref in enumerate(refs):
        if ref.page in pages:
            groups[ref.page, ref.region_id].append(j)
    for region in regions:
        if region.page in pages and (region.page not in local_only or region.bbox is not None):
            boxes[region.page].append(region)
    candidates = defaultdict(list)
    for i, word in enumerate(words):
        if word.page in pages and w._page_box(word.bbox):
            candidates[word.page].append(i)
    proposals = {}
    for page, items in boxes.items():
        if not all(w._page_box(r.bbox) for r in items):
            continue
        runs = []
        for region in items:
            group = groups[page, region.region_id]
            if (
                region.uncertain
                or region.alternatives
                or region.category.casefold() not in _PROSE
                or len(group) < 3
                or not any(refs[j].operation in {"delete", "replace"} for j in group)
                or LITERAL_MARKUP.search(region.text)
                or "<table" in region.text.lower()
            ):
                continue
            local = [
                i
                for i in candidates[page]
                if overlap(words[i].bbox, region.bbox) >= 0.5 * area(words[i].bbox)
            ]
            if len(local) < 3 or not any(labels[i].reason == "token_edit_error" for i in local):
                continue
            others = [r.bbox for r in items if r is not region]
            pairs = _aligned(local, group, labels, refs, words, region, others)
            if page not in local_only:
                proposals.update((i, j) for i, j in pairs if labels[i].reason == "token_edit_error")
            elif len(local) == len(group) and len(exact := dict(pairs)) == len(group):
                if all(_ordered(words[i].bbox, words[k].bbox) for i, k in pairwise(local)):
                    runs.append((region.bbox, exact))
        proposals.update(_interleaved(runs, labels, refs))
    if not proposals:
        return result
    proposals = _closed(proposals, labels, refs)
    if not proposals:
        return result
    labels, refs = list(labels), list(refs)
    counts = Counter(result.accounting)
    for i, j in proposals.items():
        counts["prediction_" + labels[i].tokens[0].operation] -= 1
        counts["reference_" + refs[j].operation] -= 1
        counts.update(correct_units=1, incorrect_units=-1, prediction_equal=1, reference_equal=1)
        refs[j] = replace(refs[j], operation="equal", unit_id=words[i].unit_id, predicted_token_index=0)
        _write(labels, i, refs[j], "exact_region_sequence")
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
