from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _prose, _role, _words
from carp.study.word_groups import _owns


def _entry(item):
    return _role(item) in {"text", "paragraph", "list-item"} and _prose(item) and b._single_box(item)


def _column(a, c):
    return abs(a[0] - c[0]) <= 0.03 * min(a[2] - a[0], c[2] - c[0])


def _adjacent(a, c):
    height = min(a[3] - a[1], c[3] - c[1])
    return _column(a, c) and -0.25 * height <= a[3] - c[1] <= 0.45 * height


def _margin(box, piece, above):
    iou, share = b.overlap(piece, box)
    center = (box[1] + box[3]) / 2
    return iou <= 0.3 and share <= 0.6 and (center < piece[1] if above else center > piece[3])


def _spans_rows(outer, target, rb):
    return (
        _column(outer, target)
        and outer[3] - outer[1] >= 4 * (target[3] - target[1])
        and outer[2] - outer[0] >= 1.25 * (target[2] - target[0])
        and sum(_column(outer, box) and _coverage(box, outer) >= 0.9 for box in rb if box != outer) >= 3
    )


def _clear(i, j, references, predictions, rb, pb, used):
    pieces = pb[i], rb[j]
    outer = None
    for items, boxes, index in ((references, rb, j), (predictions, pb, i)):
        for k, box in enumerate(boxes):
            if k == index or max(b.overlap(piece, box)[1] for piece in pieces) <= 0.2:
                continue
            if not _entry(items[k]) or (boxes is rb and b._alternatives(items[k])):
                return False
            if boxes is rb and k not in used and _spans_rows(box, rb[j], rb):
                if outer is not None:
                    return False
                outer = k
                continue
            if (
                abs(k - index) != 1
                or not _column(box, rb[j])
                or not all(_margin(box, piece, k < index) for piece in pieces)
            ):
                return False
    if "support" not in predictions[i]:
        return True
    words = _words(predictions[i], pb[i])
    return bool(words) and all(
        _owns(word, pb[i], (box for k, box in enumerate(pb) if k != i))
        and _owns(word, rb[j], (box for k, box in enumerate(rb) if k not in (j, outer)))
        for word in words
    )


def pairs(references, predictions, rb, pb, intersections, rt, output, load_print):
    pending = {i for i, row in enumerate(output) if row["reason"] == "split_merge_overlap_ambiguity"}
    if (
        not pending
        or min(len(rb), len(pb)) < 3
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    peers = {}
    neighbors = {i + d for i in pending for d in range(-2, 3) if 0 <= i + d < len(output)}
    for i in neighbors:
        row = output[i]
        j = b._unique_peer(intersections[i])
        if j is None or intersections[i][j][0] < 0.75 or b._unique_peer([s[j] for s in intersections]) != i:
            continue
        if i in pending:
            if row["reference_index"] is not None or j in used:
                continue
        elif (
            row["reference_index"] != j
            or row.get("overlap_rule") not in (None, "distinct_pairs")
            or "reference_indices" in row
            or "group_members" in row
        ):
            continue
        a, c = pb[i], rb[j]
        if (
            rt[j]
            and row["prediction_characters"]
            and _entry(predictions[i])
            and _entry(references[j])
            and not b._alternatives(references[j])
            and _column(a, c)
            and abs(a[2] - c[2]) <= 0.05 * (c[2] - c[0])
            and _clear(i, j, references, predictions, rb, pb, used)
        ):
            peers[i] = j
    accepted = set()
    for i, j in peers.items():
        if peers.get(i + 1) != j + 1 or peers.get(i + 2) != j + 2:
            continue
        if not all(_adjacent(a, c) for boxes in (pb[i : i + 3], rb[j : j + 3]) for a, c in pairwise(boxes)):
            continue
        widths = [box[2] - box[0] for box in rb[j : j + 3]]
        if min(widths) > 0.8 * max(widths) and not all(
            _role(p) == "list-item" for p in predictions[i : i + 3]
        ):
            continue
        accepted.update(range(i, i + 3))
    accepted &= pending
    if accepted and not load_print():
        for i in sorted(accepted):
            yield i, peers[i]
