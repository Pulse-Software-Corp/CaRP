from itertools import pairwise

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.isolated_groups import _rows
from carp.study.nested_blocks import _role, _word_boxes
from carp.study.printed_splits import _candidates, _supported


def _detached(words, line, target):
    rows = _rows(words)
    if len(rows) < 3:
        return False
    last = list(map(b._bounds, rows[-3:]))
    width = target[2] - target[0]
    height = line[3] - line[1]
    gap = line[1] - last[-1][3]
    return (
        line[0] >= target[2] - 0.2 * width
        and last[-1][2] < line[0]
        and height * 0.25 <= gap <= height
        and all(abs(row[0] - target[0]) <= 0.1 * width and row[2] - row[0] >= 0.6 * width for row in last)
        and all(-0.2 * height <= lower[1] - upper[3] < gap - 0.2 * height for upper, lower in pairwise(last))
    )


def _below(j, references, rb, pb, rt, output, body, line, ink):
    offset = rb[j][3] - body[3]
    relative = [(x, y + offset, r, d + offset) for x, y, r, d in (line, ink)]
    if not all(map(b._page_box, relative)):
        return False
    peers = _rivals(rb, {j}, relative)
    if len(peers) != 1:
        return False
    k = peers.pop()
    peer, box = references[k], rb[k]
    return (
        k > j
        and k not in b._claimed_references(output)
        and rt[k]
        and (_role(peer) == "caption" or peer.get("source_category") == "signature")
        and not peer.get("uncertain")
        and not (peer.get("source_region") or {}).get("quad")
        and b._single_box(peer)
        and 0 <= box[1] - rb[j][3] <= box[3] - box[1]
        and all(b.overlap(part, box)[0] >= 0.6 for part in relative)
        and not _rivals(pb, (), [box])
    )


def groups(references, predictions, rb, pb, intersections, rt, output):
    if not any(_role(r) == "caption" for r in references):
        return
    for members, j, boxes, _ in _candidates(
        references, predictions, rb, pb, intersections, rt, output, words=True
    ):
        if len(members) < 3 or _role(references[j]) != "caption":
            continue
        target = rb[j]
        body, line = b._bounds(boxes[:-1]), boxes[-1]
        if not body[3] < line[1] < line[3] < target[3]:
            continue
        others = rb[:j] + rb[j + 1 :]
        if not b._split_geometry(boxes, target, others):
            continue
        geometry = b._split_geometry(boxes[:-1], target, others)
        if not geometry or min(geometry) < 0.7:
            continue
        parts = [_word_boxes(predictions[i]) for i in members]
        if len(_rows(parts[-1])) != 1 or any(
            not _supported(words, pb[i], pb[:i] + pb[i + 1 :])
            for i, words in zip(members, parts, strict=True)
        ):
            continue
        ink = b._bounds(parts[-1])
        if _detached(parts[-2], ink, target) and _below(j, references, rb, pb, rt, output, body, line, ink):
            yield members[:-1], j, geometry, members[-1]
