from itertools import chain, combinations, pairwise

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _role, _word_boxes
from carp.study.printed_splits import _PENDING, _conflict
from carp.study.word_groups import _body, _components, _owned_line, _owns, _text


def _eligible(item):
    if not b._single_box(item) or item.get("uncertain"):
        return False
    if _role(item) == "table":
        return (
            not (item.get("source_region") or {}).get("quad")
            and (item.get("source_category") or "table").casefold() == "table"
        )
    return _text(item)


def _left_to_right(first, second):
    line = min(first[3], second[3]) - max(first[1], second[1])
    return first[2] <= second[0] and line >= 0.5 * min(first[3] - first[1], second[3] - second[1])


def _row_split(members, words, pb, target):
    boxes = []
    for i in members:
        a, t, x, y = pb[i]
        left, top, right, bottom = b._bounds(words[i])
        boxes.append((max(a, left), max(t, top), min(x, right), min(y, bottom)))
    if not all(_left_to_right(pb[i], pb[k]) for i, k in pairwise(members)):
        return None
    return b._split_geometry(boxes, target, ())


def _stacked_split(members, j, words, predictions, pb, rb, intersections, tight):
    upper, lower = members
    target = rb[j]
    if (
        [k for k, row in enumerate(intersections) if row[j][0] >= 0.5] != members
        or b.overlap(pb[upper], pb[lower])[1] >= 0.5
        or max(w[1] + w[3] for w in words[upper]) >= min(w[1] + w[3] for w in words[lower])
        or any(
            not _body(predictions[k])
            or b._unique_peer(intersections[k]) != j
            or _coverage(pb[k], target) < 0.8
            or not _owned_line(words[k], k, j, pb, rb)
            or not all(_left_to_right(a, c) for a, c in pairwise(words[k]))
            for k in members
        )
    ):
        return None
    x, y, r, d = target
    clipped = [
        (max(x, left), max(y, top), min(r, right), min(d, bottom))
        for k in members
        for left, top, right, bottom in words[k]
    ]
    coverage = b._union_area(clipped) / b._area(target)
    return (b.overlap(tight, target)[0], coverage) if coverage >= 0.5 else None


def _assign(indices, targets, references, predictions, rb, pb, intersections, output, used):
    words = {}
    rows = {j: [] for j in targets}
    for i in indices:
        part = _word_boxes(predictions[i])
        if not part or not _eligible(predictions[i]) or not output[i]["prediction_characters"]:
            return
        extent = b._bounds(part)
        j = max(targets, key=lambda k: _coverage(part[0], rb[k]))
        rivals = [box for k, box in enumerate(rb) if k != j and b.overlap(box, extent)[0]]
        if (
            intersections[i][j][1] < 0.75
            or (_role(predictions[i]) == "table") != (_role(references[j]) == "table")
            or not all(_owns(w, rb[j], rivals) for w in part)
        ):
            return
        if output[i]["reason"] in _PENDING:
            if j in used:
                return
        elif (
            output[i]["reference_index"] != j
            or output[i]["correctness"] is None
            or "group_members" in output[i]
            or "reference_indices" in output[i]
        ):
            return
        neighbors = [box for k, box in enumerate(pb) if k != i and b.overlap(box, extent)[0]]
        for word in part:
            own = _coverage(word, pb[i])
            if own < 0.7 or any(own - _coverage(word, other) < 0.1 for other in neighbors):
                return
        words[i] = part
        rows[j].append(i)
    if list(chain.from_iterable(rows.values())) != indices:
        return
    if any(_conflict(a, c) for a, c in combinations(words.values(), 2)):
        return

    matches = []
    for j, members in rows.items():
        if not members:
            return
        first = members[0]
        reciprocal = b._unique_peer(row[j] for row in intersections)
        stacked = reciprocal is None and len(members) == 2 and j not in used
        if (
            b._unique_peer(intersections[first]) != j
            or (reciprocal != first and not stacked)
            or (_role(references[j]) == "table" and len(words[first]) < 2)
        ):
            return
        tight = b._bounds(chain.from_iterable(words[k] for k in members))
        native = b._bounds(pb[k] for k in members)
        threshold = 0.5 if j in used else 0.6
        if min(b.overlap(tight, rb[j])[0], b.overlap(tight, native)[0]) < threshold:
            return
        if j in used:
            continue
        geometry = None
        if stacked:
            if not _body(references[j]) or b._alternatives(references[j]):
                return
            geometry = _stacked_split(members, j, words, predictions, pb, rb, intersections, tight)
            if not geometry:
                return
        elif len(members) > 1:
            if (
                not _body(references[j])
                or any(not _body(predictions[k]) for k in members)
                or any(b._unique_peer(intersections[k]) is not None for k in members[1:])
            ):
                return
            geometry = _row_split(members, words, pb, rb[j])
            if not geometry:
                return
        matches.append((members, j, geometry))
    return matches


def groups(references, predictions, rb, pb, intersections, rt, output):
    if not any(
        row["reason"] in _PENDING and p.get("support") for p, row in zip(predictions, output, strict=True)
    ):
        return
    if (
        not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for indices, targets in _components(intersections, output):
        if (
            len(indices) < len(targets)
            or indices[-1] - indices[0] + 1 != len(indices)
            or targets[-1] - targets[0] + 1 != len(targets)
            or any(not _eligible(references[j]) or not rt[j] for j in targets)
            or any(
                not (rb[j][1] < rb[k][1] and rb[j][3] < rb[k][3] or _left_to_right(rb[j], rb[k]))
                for j, k in pairwise(targets)
            )
        ):
            continue
        matches = _assign(indices, targets, references, predictions, rb, pb, intersections, output, used)
        if matches:
            yield from matches
