from itertools import chain, product

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _margins, _rivals
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.printed_splits import _PENDING


def _plain(item):
    return _prose(item) and b._single_box(item) and "support" not in item


def _same_margin(target, envelope, parts, anchor, prediction, *, above):
    shares = []
    for body, neighbor in product((target, envelope), (anchor, prediction)):
        top, bottom = (neighbor, body) if above else (body, neighbor)
        depth = top[3] - bottom[1]
        if not 0 < depth <= 0.4 * min(top[3] - top[1], bottom[3] - bottom[1]):
            return False
        shares.append(b.overlap(body, neighbor)[1])
    if min(shares) <= 0.1 or max(shares) - min(shares) > 0.1:
        return False
    return all(
        _coverage(part, neighbor) <= 0.2 and b.overlap(part, neighbor)[1] <= 0.4
        for part, neighbor in product(parts, (anchor, prediction))
    )


def _anchored(i, k, references, predictions, intersections, output):
    if not 0 <= i < len(output):
        return False
    row = output[i]
    return (
        row["reference_index"] == k
        and row["prediction_characters"]
        and row["reason"] in {"reciprocal_iou_ge_0_5_nonoverlapping_match", "resolved_overlap_match"}
        and "reference_indices" not in row
        and "group_members" not in row
        and row.get("overlap_rule") in (None, "distinct_pairs")
        and _plain(references[k])
        and _plain(predictions[i])
        and intersections[i][k][0] >= 0.8
        and b._unique_peer(intersections[i]) == k
        and b._unique_peer([scores[k] for scores in intersections]) == i
    )


def groups(references, predictions, rb, pb, intersections, rt, output):
    if (
        sum(row["reason"] in _PENDING for row in output) < 2
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for j, target in enumerate(rb):
        if j in used or not rt[j] or not _plain(references[j]):
            continue
        members = [
            i for i, row in enumerate(intersections) if row[j][1] > 0.2 and output[i]["reason"] in _PENDING
        ]
        if len(members) < 2 or members[-1] - members[0] + 1 != len(members):
            continue
        if any(
            output[i]["reference_index"] is not None
            or not output[i]["prediction_characters"]
            or not _plain(predictions[i])
            for i in members
        ):
            continue
        parts = [pb[i] for i in members]
        geometry = b._split_geometry(parts, target, ())
        if not geometry or geometry[0] < 0.9 or geometry[1] < 0.8:
            continue
        envelope = b._bounds(parts)
        bounds = (target, envelope, *parts)
        rivals = {k for k, box in enumerate(rb) if k != j and any(b.overlap(x, box)[1] > 0.2 for x in bounds)}
        adjacent = {j - 1: members[0] - 1, j + 1: members[-1] + 1}
        if not rivals or not rivals <= adjacent.keys():
            continue
        if any(
            not _anchored(adjacent[k], k, references, predictions, intersections, output)
            or b.overlap(target, rb[k])[1] <= 0.2
            or not _same_margin(target, envelope, parts, rb[k], pb[adjacent[k]], above=k < j)
            for k in rivals
        ):
            continue
        explained = set(members) | {adjacent[k] for k in rivals}
        if any(
            i not in explained and any(b.overlap(x, box)[1] > 0.2 for x in bounds) for i, box in enumerate(pb)
        ):
            continue
        yield members, j, geometry


def _stacked_geometry(parts, target):
    envelope = b._bounds(parts)
    iou = b.overlap(envelope, target)[0]
    if iou < 0.88 or any(
        _coverage(part, target) < 0.85 or b.overlap(part, target)[0] < 0.35 for part in parts
    ):
        return None
    x, y, r, d = target
    clipped = [(max(x, a), max(y, t), min(r, c), min(d, h)) for a, t, c, h in parts]
    coverage = b._union_area(clipped) / b._area(target)
    return (iou, coverage) if coverage >= 0.85 else None


def row_splits(references, predictions, rb, pb, intersections, rt, output, literal):
    if (
        len(pb) < 5
        or len(rb) < 4
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in range(1, len(pb) - 3):
        above = output[i - 1]["reference_index"]
        if above is None or above + 3 >= len(rb):
            continue
        j, k = above + 1, above + 2
        indices = range(i, i + 3)
        if (
            j in used
            or k in used
            or not rt[j]
            or not rt[k]
            or any(
                output[n]["reason"] not in _PENDING
                or output[n]["reference_index"] is not None
                or not output[n]["prediction_characters"]
                for n in indices
            )
            or not _anchored(i - 1, above, references, predictions, intersections, output)
            or not _anchored(i + 3, k + 1, references, predictions, intersections, output)
        ):
            continue
        items = [*predictions[i : i + 3], references[j], references[k]]
        if any(not _plain(e) or _role(e) not in {"text", "paragraph"} or literal(e) for e in items):
            continue
        if (
            intersections[i + 2][k][0] < 0.9
            or intersections[i][k][1] > 0.2
            or intersections[i + 1][k][1] <= 0.2
            or intersections[i + 2][j][1] > 0.2
        ):
            continue
        intact = pb[i + 2], rb[k]
        edges = [
            ((pb[i - 1], rb[above]), (pb[i], rb[j])),
            ((pb[i],), (pb[i + 1],)),
            ((pb[i + 1], rb[j]), intact),
            (intact, (pb[i + 3], rb[k + 1])),
        ]
        if any(
            not _margins(a, c) or b.overlap(a, c)[1] > 0.3
            for before, after in edges
            for a, c in product(before, after)
        ):
            continue
        parts = pb[i : i + 2]
        pieces = [*pb[i : i + 3], rb[j], rb[k], b._bounds(parts)]
        if _rivals(pb, indices, pieces) or _rivals(rb, {j, k}, pieces):
            continue
        geometry = _stacked_geometry(parts, rb[j])
        if geometry:
            used.update((j, k))
            yield [i, i + 1], j, geometry, i + 2, k
