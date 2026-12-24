from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study.isolated_groups import _geometry
from carp.study.isolated_pairs import _evidence, _regular
from carp.study.nested_blocks import _coverage, _role
from carp.study.printed_splits import _PENDING
from carp.study.spatial_blocks import _SUBDIVISIONS


def _stack(boxes, target):
    width = target[2] - target[0]
    if any(abs(box[0] - target[0]) > 0.05 * width or _coverage(box, target) < 0.9 for box in boxes):
        return False
    for first, second in pairwise(boxes):
        height = max(first[3] - first[1], second[3] - second[1])
        if (
            not (first[1] < second[1] and first[3] < second[3])
            or second[1] - first[3] > height
            or b.overlap(first, second)[1] > 0.35
        ):
            return False
    return True


def _rival_words(items, target):
    for item in items:
        if not _SUBDIVISIONS.isdisjoint(item) or not b._single_box(item):
            return True
        if "support" not in item:
            continue
        support = item["support"]
        boxes = support.get("boxes") if isinstance(support, dict) else None
        if not isinstance(boxes, (list, tuple)) or not boxes:
            return True
        if any(not b._page_box(w) or b.overlap(w, target)[1] > 0.2 for w in boxes):
            return True
    return False


def _owned_words(items, boxes, target, outside):
    words = []
    previous = -1
    for i, (item, box) in enumerate(zip(items, boxes, strict=True)):
        row = _evidence(item, box)
        if not row or min(w[1] + w[3] for w in row) <= previous:
            return False
        for word in row:
            share = _coverage(word, box)
            if (
                share < 0.55
                or _coverage(word, target) < 0.6
                or not b._inside(word, target)
                or any(
                    b._inside(word, rival) or share - _coverage(word, rival) < 0.2
                    for k, rival in enumerate(boxes)
                    if k != i
                )
                or any(b.overlap(word, rival)[1] > 0.2 for rival in outside)
                or any(b.overlap(word, other)[1] > 0.1 for other in words)
            ):
                return False
        previous = max(w[1] + w[3] for w in row)
        words.extend(row)
    return b.overlap(b._bounds(words), target)[0] >= 0.85


def groups(references, predictions, rb, pb, intersections, rt, output):
    targets = [
        j
        for j, ref in enumerate(references)
        if ref.get("source_category") == "code" and _role(ref) in {"code", "text"} and rt[j] and _regular(ref)
    ]
    if (
        not targets
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    claimed = b._claimed_references(output)
    for j in targets:
        if j in claimed:
            continue
        members = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if not 3 <= len(members) <= 32 or members[-1] - members[0] + 1 != len(members):
            continue
        if any(
            output[i]["reason"] not in _PENDING
            or output[i]["reference_index"] is not None
            or not output[i]["prediction_characters"]
            or not _regular(predictions[i])
            or _role(predictions[i]) not in {"code", "text", "paragraph", "list-item", "table"}
            or not _SUBDIVISIONS.isdisjoint(predictions[i])
            for i in members
        ):
            continue
        boxes = [pb[i] for i in members]
        if not _stack(boxes, rb[j]):
            continue
        outside = [*rb[:j], *rb[j + 1 :], *pb[: members[0]], *pb[members[-1] + 1 :]]
        geometry = _geometry(rb[j], boxes, outside)
        if not geometry or geometry[0] < 0.9 or geometry[1] < 0.4:
            continue
        neighbors = chain(predictions[: members[0]], predictions[members[-1] + 1 :])
        if _rival_words(neighbors, rb[j]):
            continue
        if _owned_words([predictions[i] for i in members], boxes, rb[j], outside):
            yield members, j, geometry
