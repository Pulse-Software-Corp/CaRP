from collections import defaultdict
from itertools import chain, combinations, pairwise

from carp.study import block_geometry as b
from carp.study import stacked_tables, table_rows
from carp.study.nested_blocks import _PROSE, _coverage, _role, _word_boxes
from carp.study.printed_splits import _PENDING, _conflict, _supported


def _text(item):
    source = (item.get("source_category") or "").casefold().replace("_", "-")
    return (
        _role(item) in _PROSE
        and (not source or source in _PROSE or source == "signature")
        and not item.get("uncertain")
        and not (item.get("source_region") or {}).get("quad")
    )


def _components(intersections, output):
    links = {}
    reverse = defaultdict(set)
    for i, row in enumerate(intersections):
        links[i] = {j for j, (_, fraction) in enumerate(row) if fraction > 0.2}
        for j in links[i]:
            reverse[j].add(i)
    seen = set()
    for i, record in enumerate(output):
        if i in seen or record["reason"] not in _PENDING or len(links[i]) < 2:
            continue
        todo = {i}
        preds, refs = set(), set()
        while todo:
            k = todo.pop()
            preds.add(k)
            for j in links[k] - refs:
                refs.add(j)
                todo.update(reverse[j] - preds)
        seen.update(preds)
        yield sorted(preds), sorted(refs)


def _owns(word, box, others):
    coverage = _coverage(word, box)
    return coverage >= 0.75 and all(coverage - _coverage(word, other) >= 0.2 for other in others)


def _partition(indices, targets, predictions, pb, rb, intersections):
    owners = {}
    parts = defaultdict(list)
    for i in indices:
        words = _word_boxes(predictions[i])
        if not words:
            return None
        envelope = b._bounds(words)
        if b.overlap(envelope, pb[i])[0] < 0.5 or b._union_area(words) < 0.3 * b._area(envelope):
            return None
        rivals = [box for k, box in enumerate(pb) if k != i and b.overlap(box, envelope)[0]]
        for word in words:
            if not _owns(word, pb[i], rivals):
                return None
            j = max(targets, key=lambda k: _coverage(word, rb[k]))
            if (
                intersections[i][j][1] <= 0.2
                or not _owns(word, rb[j], (box for k, box in enumerate(rb) if k != j))
                or owners.setdefault(j, i) != i
            ):
                return None
            parts[j].append(word)
    if len(parts) != len(targets):
        return None
    for j, words in parts.items():
        if b.overlap(b._bounds(words), rb[j])[0] < 0.5:
            return None
    if any(_conflict(a, c) for a, c in combinations(parts.values(), 2)):
        return None
    return owners, parts


def _geometry(i, members, parts, pb, rb, intersections):
    if len(members) == 1:
        j = members[0]
        if b._unique_peer(intersections[i]) != j or b._unique_peer([row[j] for row in intersections]) != i:
            return None
        tight = b._bounds(parts[j])
        if min(b.overlap(tight, box)[0] for box in (pb[i], rb[j])) < 0.6:
            return None
        return intersections[i][j]
    if members[-1] - members[0] + 1 != len(members):
        return None
    boxes = [rb[j] for j in members]
    if any(b.overlap(x, y)[1] >= 0.5 for x, y in combinations(boxes, 2)):
        return None
    if any(_coverage(box, pb[i]) < 0.8 for box in boxes):
        return None
    bounds = [b._bounds(parts[j]) for j in members]
    others = chain(pb[:i], pb[i + 1 :], rb[: members[0]], rb[members[-1] + 1 :])
    if not b._split_geometry(bounds, pb[i], others):
        return None
    iou = b.overlap(b._bounds(boxes), pb[i])[0]
    if iou < 0.5:
        return None
    left, top, right, bottom = pb[i]
    clipped = [(max(x, left), max(y, top), min(r, right), min(d, bottom)) for x, y, r, d in boxes]
    return iou, b._union_area(clipped) / b._area(pb[i])


def _headed_tables(indices, targets, predictions, references, pb, rb):
    if len(indices) != 2 or len(targets) != 3:
        return False
    h, i = indices
    j, left, right = targets
    if (
        i != h + 1
        or right != j + 2
        or _role(predictions[h]) != _role(references[j])
        or _role(references[j]) not in {"section-header", "caption", "title"}
        or not _text(predictions[h])
        or not _text(references[j])
        or not table_rows.aligned(rb[left], rb[right])
        or rb[j][3] > min(rb[left][1], rb[right][1])
        or not pb[h][1] < pb[i][1] < pb[h][3] < pb[i][3]
        or _coverage(rb[j], pb[i]) <= 0.2
        or b.overlap(pb[i], rb[j])[1] >= 0.5
    ):
        return False
    tables = predictions[i], references[left], references[right]
    if any(
        e.get("category") != "Table" or e.get("uncertain") or (e.get("source_region") or {}).get("quad")
        for e in tables
    ):
        return False
    grids = [stacked_tables._grid(e) for e in tables]
    return all(grids) and len({grid[0] for grid in grids}) == 1


def _candidates(
    references, predictions, rb, pb, intersections, rt, output, *, split=False, headed_tables=False
):
    if (
        sum(row["reason"] in _PENDING for row in output) < (3 if split else 1)
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for indices, targets in _components(intersections, output):
        if (len(indices) > len(targets)) != split:
            continue
        if any(j in used or not rt[j] or b._alternatives(references[j]) for j in targets):
            continue
        if any(
            output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or not b._single_box(predictions[i])
            for i in indices
        ):
            continue
        if all(_text(references[j]) for j in targets) and all(_text(predictions[i]) for i in indices):
            yield indices, targets
        elif headed_tables and _headed_tables(indices, targets, predictions, references, pb, rb):
            yield indices, targets


def groups(references, predictions, rb, pb, intersections, rt, output, *, headed_tables=False):
    for indices, targets in _candidates(
        references, predictions, rb, pb, intersections, rt, output, headed_tables=headed_tables
    ):
        partition = _partition(indices, targets, predictions, pb, rb, intersections)
        if partition is None:
            continue
        owners, parts = partition
        if _role(predictions[indices[-1]]) == "table":
            h, i = indices
            j, left, right = targets
            if (
                owners != {j: h, left: i, right: i}
                or b._bounds(parts[j])[3] > b._bounds(parts[left] + parts[right])[1]
            ):
                continue
        matches = []
        for i in indices:
            members = [j for j in targets if owners[j] == i]
            geometry = _geometry(i, members, parts, pb, rb, intersections)
            if geometry is None:
                break
            matches.append((i, members, geometry, [len(parts[j]) for j in members]))
        else:
            yield from matches


def _body(item):
    return _role(item) in {"text", "paragraph"} and (item.get("source_category") or "").casefold() in {
        "",
        "text",
        "paragraph",
        "signature",
    }


def _owned_line(words, i, j, pb, rb):
    if _coverage(pb[i], rb[j]) < 0.5 or not _supported(words, pb[i], pb[:i] + pb[i + 1 :]):
        return False
    rivals = rb[:j] + rb[j + 1 :]
    return all(_owns(word, rb[j], rivals) for word in words)


def adjacent_splits(references, predictions, rb, pb, intersections, rt, output):
    for indices, targets in _candidates(
        references, predictions, rb, pb, intersections, rt, output, split=True
    ):
        if (
            len(targets) != 2
            or targets[1] != targets[0] + 1
            or indices[-1] - indices[0] + 1 != len(indices)
            or b.overlap(rb[targets[0]], rb[targets[1]])[1] > 0.2
            or not all(_body(references[j]) for j in targets)
            or not all(_body(predictions[i]) for i in indices)
        ):
            continue
        peers = [
            (i, j)
            for i, j in zip((indices[0], indices[-1]), targets, strict=True)
            if b._unique_peer(intersections[i]) == j
            and b._unique_peer([row[j] for row in intersections]) == i
        ]
        if len(peers) != 1:
            continue
        i, j = peers[0]
        members = [k for k in indices if k != i]
        target = targets[1] if j == targets[0] else targets[0]
        words = {k: _word_boxes(predictions[k]) for k in indices}
        if not all(_owned_line(words[k], k, j if k == i else target, pb, rb) for k in indices):
            continue
        tight = {k: b._bounds(words[k]) for k in indices}
        if any(tight[a][3] > tight[c][1] for a, c in pairwise(indices)):
            continue
        if any(b.overlap(pb[a], pb[c])[1] >= 0.5 for a, c in combinations(indices, 2)):
            continue
        if min(b.overlap(tight[i], box)[0] for box in (pb[i], rb[j])) < 0.6:
            continue
        others = chain(rb[:target], rb[target + 1 :], pb[: indices[0]], pb[indices[-1] + 1 :], [tight[i]])
        geometry = b._split_geometry([tight[k] for k in members], rb[target], others)
        if geometry:
            yield i, j, members, target, geometry


def _isolated(i, targets, predictions, pb, rb, intersections, output, words):
    for k, box in enumerate(pb):
        if k == i:
            continue
        j = output[k]["reference_index"]
        overlap = max(b.overlap(box, pb[i])[1], *(intersections[k][n][1] for n in targets))
        if j is not None:
            overlap = max(overlap, intersections[i][j][1])
        if overlap <= 0.2:
            continue
        if (
            j is None
            or j in targets
            or "group_members" in output[k]
            or "reference_indices" in output[k]
            or intersections[k][j][0] < 0.75
            or overlap >= 0.5
        ):
            return False
        neighbor = _word_boxes(predictions[k])
        if not _owned_line(neighbor, k, j, pb, rb) or _conflict(words, neighbor):
            return False
    return True


def stacked_merges(references, predictions, rb, pb, intersections, rt, output):
    if (
        not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i, row in enumerate(output):
        if row["reason"] not in _PENDING or not row["prediction_characters"]:
            continue
        targets = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2 and j not in used]
        if len(targets) != 2 or targets[0] + 1 != targets[1]:
            continue
        if not all(
            _body(item) and _text(item) and b._single_box(item)
            for item in (predictions[i], *(references[j] for j in targets))
        ) or not all(rt[j] and _coverage(rb[j], pb[i]) >= 0.85 for j in targets):
            continue
        a, c = (rb[j] for j in targets)
        iou = b.overlap(b._bounds([a, c]), pb[i])[0]
        if iou < 0.8 or b.overlap(a, c)[1] >= 0.5:
            continue
        words = _word_boxes(predictions[i])
        if not _supported(words, pb[i], pb[:i] + pb[i + 1 :]):
            continue
        first, second = [
            [word for word in words if _owns(word, rb[j], rb[:j] + rb[j + 1 :])] for j in targets
        ]
        if (
            min(len(first), len(second)) < 2
            or first + second != list(words)
            or min(b.overlap(b._bounds(first), a)[0], b.overlap(b._bounds(second), c)[0]) < 0.7
            or max(w[1] + w[3] for w in first) >= min(w[1] + w[3] for w in second)
            or any(
                b.overlap(x, y)[1] >= 0.5 or b._inside(x, y) or b._inside(y, x) for x in first for y in second
            )
            or not _isolated(i, targets, predictions, pb, rb, intersections, output, words)
        ):
            continue
        left, top, right, bottom = pb[i]
        clipped = [(max(x, left), max(y, top), min(r, right), min(d, bottom)) for x, y, r, d in (a, c)]
        used.update(targets)
        yield i, targets, (iou, b._union_area(clipped) / b._area(pb[i])), [len(first), len(second)]
