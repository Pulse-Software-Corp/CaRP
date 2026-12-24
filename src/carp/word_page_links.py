from collections import Counter, defaultdict
from dataclasses import replace
from itertools import accumulate, chain, pairwise

from carp import word_alignment as w
from carp.local_word_alignment import _optimal_offsets
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.table_wraps import _cells
from carp.word_boundaries import _write
from carp.word_sequences import _PROSE, _follows, _ordinary


def _step(a, b):
    height = max(a[3] - a[1], b[3] - b[1])
    return _follows(a, b) or (abs(a[0] - b[0]) < 0.25 * height and 0.5 * height <= b[1] - a[1] <= 2 * height)


def _phrase(tokens):
    return sum(sum(c.isalpha() for c in text) >= 2 for text in tokens) >= 2


def _runs(region, group, local, owners, words, labels, refs):
    if any(refs[j].token_index != k for k, j in enumerate(group)):
        return
    target = [refs[j].text for j in group]
    boundaries = set()
    if region.category.casefold() == "table":
        cells = _cells(region)
        if [s for cell in cells for s in cell] != target:
            return
        boundaries.update(accumulate(map(len, cells)))
    predicted = [labels[i].tokens[0].text if labels[i].token_count == 1 else None for i in local]
    choices = _optimal_offsets(predicted, target)
    if not choices:
        return
    run = []
    for i, token, offsets in zip(local, predicted, choices, strict=True):
        k = next(iter(offsets)) if len(offsets) == 1 else None
        if i not in owners or k is None or token != target[k]:
            yield run
            run = []
            continue
        if run and (
            k in boundaries or group[k] != run[-1][1] + 1 or not _step(words[run[-1][0]].bbox, words[i].bbox)
        ):
            yield run
            run = []
        run.append((i, group[k]))
    yield run


def _anchored(group, local, owners, words, labels, refs):
    if len(local) != len(group):
        return
    anchors = {refs[j].unit_id: j for j in group if refs[j].operation == "equal"}
    gap = [j for j in group if refs[j].operation == "delete"]
    if (
        len(anchors) < 2
        or len(gap) < 4
        or len(anchors) + len(gap) != len(group)
        or gap[-1] - gap[0] + 1 != len(gap)
    ):
        return
    missing = [i for i in local if words[i].unit_id not in anchors]
    if len(missing) != len(gap) or any(i not in owners for i in missing):
        return
    order = {anchors[words[i].unit_id]: i for i in local if words[i].unit_id in anchors}
    order.update(zip(gap, missing, strict=True))
    if any(labels[i].token_count != 1 or labels[i].tokens[0].text != refs[j].text for j, i in order.items()):
        return
    if not _phrase(refs[j].text for j in gap) or any(
        not _step(words[order[a]].bbox, words[order[b]].bbox) for a, b in pairwise(group)
    ):
        return
    yield list(zip(missing, gap, strict=True))


def _candidates(regions, words, pages, active, labels, refs):
    boxes, groups, candidates = defaultdict(list), defaultdict(list), defaultdict(list)
    for region in regions:
        if region.page in active:
            boxes[region.page].append(region)
    for j, ref in enumerate(refs):
        if ref.page in active:
            groups[ref.page, ref.region_id].append(j)
    for i, word in enumerate(words):
        if word.page in active and w._page_box(word.bbox):
            candidates[word.page].append(i)
    for page, items in boxes.items():
        if any(not w._page_box(r.bbox) for r in items):
            continue
        owners, local = set(), defaultdict(list)
        for i in candidates[page]:
            box = words[i].bbox
            hits = [(r, c / area(box)) for r in items if (c := overlap(box, r.bbox))]
            if not hits:
                continue
            if (
                page in pages
                and _ordinary(labels[i])
                and labels[i].tokens[0].reference_id
                and all(
                    r.category.casefold() in {"figure", "chart", "image", "picture"}
                    and not r.uncertain
                    and not r.alternatives
                    for r, _ in hits
                )
                and max(c for _, c in hits) >= 0.95
            ):
                yield [(i, None)]
                continue
            for r, c in hits:
                if c >= 0.5:
                    local[r.region_id].append(i)
            if sum(c >= 0.2 for _, c in hits) == 1 and max(c for _, c in hits) >= 0.75:
                owners.add(i)
        for region in items:
            category = region.category.casefold()
            group = groups[page, region.region_id]
            ids = local[region.region_id]
            local_ids = {words[i].unit_id for i in ids}
            if (
                len(group) < 3
                or len(ids) < 3
                or region.uncertain
                or region.alternatives
                or category not in _PROSE | {"table", "checkbox"}
                or not any(
                    refs[j].operation in {"delete", "replace"}
                    or (refs[j].unit_id and refs[j].unit_id not in local_ids)
                    for j in group
                )
                or (
                    category != "table"
                    and (LITERAL_MARKUP.search(region.text) or "<table" in region.text.lower())
                )
            ):
                continue
            if page not in pages:
                if category in _PROSE:
                    yield from _anchored(group, ids, owners, words, labels, refs)
                continue
            for run in _runs(region, group, ids, owners, words, labels, refs):
                if len(run) >= 3 and _phrase(refs[j].text for _, j in run):
                    yield run


def _reclaimed(runs, words, regions, refs, labels, cross):
    masked = {words[i].unit_id for run in runs for i, j in run if j is None and i in cross}
    if not masked:
        return set()
    boxes = {(r.page, r.region_id): r.bbox for r in regions}
    lengths = Counter((r.page, r.region_id) for r in refs)
    movable = set()
    for run in runs:
        j = run[0][1]
        if j is None or len(run) != lengths[refs[j].page, refs[j].region_id]:
            continue
        if not all(refs[k].unit_id in masked for _, k in run):
            continue
        for i, _ in run:
            t = labels[i].tokens[0]
            previous = boxes.get((labels[i].page, t.reference_id))
            if previous and t.reference_page == labels[i].page and not overlap(previous, words[i].bbox):
                movable.add(i)
    return movable


def _closed(runs, labels, refs, cross, movable, eligible):
    previous = defaultdict(list)
    for j, r in enumerate(refs):
        for uid in (r.unit_id, r.suffix_unit_id, *r.continuation_unit_ids):
            if uid is not None:
                previous[uid].append(j)
    targets, changes, old = {}, {}, {}
    edges = defaultdict(set)
    invalid = set()
    for run in runs:
        changed = []
        for i, j in run:
            label = labels[i]
            if j is not None and refs[j].unit_id == label.unit_id:
                continue
            if i in changes or (j is not None and j in targets):
                return {}, set()
            changes[i] = j
            if j is not None:
                targets[j] = i
            changed.append(i)
            was = previous[label.unit_id]
            if not _ordinary(label) or len(was) > 1:
                invalid.add(i)
                continue
            t = label.tokens[0]
            if not was:
                if j is None or t.operation != "insert":
                    invalid.add(i)
                continue
            old[i] = k = was[0]
            r = refs[k]
            if (
                r.unit_id != label.unit_id
                or (r.page, r.region_id) not in eligible
                or r.predicted_token_index != 0
                or r.operation not in {"equal", "replace"}
                or (r.operation == "equal" and i not in movable)
                or t != w.TokenAlignment(0, t.text, r.operation, r.region_id, r.page, r.token_index, r.text)
            ):
                invalid.add(i)
        for a, b in pairwise(changed):
            edges[a].add(b)
            edges[b].add(a)
    occupants = {j: i for i, j in old.items()}
    for i, j in changes.items():
        if i in old and old[i] not in targets and i not in movable:
            invalid.add(i)
        if j is None:
            continue
        if j in occupants:
            other = occupants[j]
            edges[i].add(other)
            edges[other].add(i)
        elif refs[j].operation != "delete" or refs[j].unit_id is not None:
            invalid.add(i)
    for i, j in chain(changes.items(), old.items()):
        if j is not None:
            r = refs[j]
            if r.suffix_unit_id or r.continuation_unit_ids or r.wrapped_text or r.superscript_text:
                invalid.add(i)
    keep = set()
    seen = set()
    for i in cross.intersection(changes):
        if i in seen:
            continue
        stack = [i]
        component = set()
        while stack:
            k = stack.pop()
            if k not in component:
                component.add(k)
                stack.extend(edges[k])
        seen.update(component)
        if component.isdisjoint(invalid):
            keep.update(component)
    return {i: changes[i] for i in keep}, {old[i] for i in keep if i in old}


def recover(result, regions, words, pages, *, verified_pages=()):
    if not pages:
        return result
    verified = set(verified_pages) | set(pages)
    cross = {
        i
        for i, label in enumerate(result.labels)
        if _ordinary(label)
        and label.page in verified
        and label.tokens[0].reference_page in verified
        and label.tokens[0].reference_page != label.page
        and (label.page in pages or label.tokens[0].reference_page in pages)
    }
    if not cross:
        return result
    labels, refs = list(result.labels), list(result.reference_tokens)
    active = {labels[i].page for i in cross} | {labels[i].tokens[0].reference_page for i in cross}
    runs = list(_candidates(regions, words, pages, active, labels, refs))
    movable = cross | _reclaimed(runs, words, regions, refs, labels, cross)
    eligible = {
        (r.page, r.region_id)
        for r in regions
        if r.page in active and not r.alternatives and not r.uncertain and w._page_box(r.bbox)
    }
    changes, released = _closed(runs, labels, refs, cross, movable, eligible)
    if not changes:
        return result
    counts = Counter(result.accounting)
    assigned = {j: i for i, j in changes.items() if j is not None}
    for j in released | assigned.keys():
        counts["reference_" + refs[j].operation] -= 1
        if j in assigned:
            refs[j] = replace(
                refs[j], operation="equal", unit_id=words[assigned[j]].unit_id, predicted_token_index=0
            )
        else:
            refs[j] = replace(refs[j], operation="delete", unit_id=None, predicted_token_index=None)
        counts["reference_" + refs[j].operation] += 1
    for i, j in changes.items():
        label = labels[i]
        counts["prediction_" + label.tokens[0].operation] -= 1
        if j is None:
            labels[i] = replace(
                label,
                correctness=None,
                reason="excluded_reference_region",
                matched_tokens=0,
                incorrect_tokens=0,
                reference_ids=(),
                tokens=(w.TokenAlignment(0, label.tokens[0].text, "unknown"),),
            )
            counts.update(unknown_units=1, labeled_units=-1)
        else:
            _write(labels, i, refs[j], "exact_region_sequence")
        counts["prediction_" + labels[i].tokens[0].operation] += 1
        counts["correct_units"] += int(labels[i].correctness == 1) - int(label.correctness == 1)
        counts["incorrect_units"] += int(labels[i].correctness == 0) - int(label.correctness == 0)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
