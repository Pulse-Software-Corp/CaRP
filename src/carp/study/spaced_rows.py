from itertools import chain

from carp.study import block_geometry as b
from carp.study.isolated_groups import _consistent_words, _geometry, _rows
from carp.study.nested_blocks import _coverage, _prose, _role, _unboxed
from carp.study.printed_splits import _PENDING


def _layout(boxes, target):
    if [len(row) for row in _rows(boxes)] != [2, 1]:
        return False
    left, right, lower = boxes
    gap = right[0] - left[2]
    heights = [d - y for _, y, _, d in boxes]
    width = target[2] - target[0]
    return (
        gap > 2 * max(left[2] - left[0], right[2] - right[0])
        and min(heights) >= 0.5 * max(heights)
        and 0 <= lower[1] - max(left[3], right[3]) <= min(heights)
        and left[0] < lower[0] < lower[2] < right[2]
        and lower[2] - lower[0] >= 0.5 * width
        and abs(lower[0] + lower[2] - target[0] - target[2]) <= 0.1 * width
        and all(_coverage(box, target) >= 0.8 for box in boxes)
    )


def groups(references, predictions, rb, pb, intersections, rt, output):
    if (
        sum(row["reason"] in _PENDING for row in output) < 3
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
        or any(
            not b._page_box(box) and (box is not None or not _unboxed(item, legacy=True))
            for item, box in zip(chain(references, predictions), chain(rb, pb), strict=True)
        )
    ):
        return
    used = b._claimed_references(output)
    for j, target in enumerate(rb):
        if j in used or not target or not rt[j]:
            continue
        members = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if len(members) != 3 or members[-1] != members[0] + 2:
            continue
        if any(
            output[i]["reason"] not in _PENDING or not output[i]["prediction_characters"] for i in members
        ):
            continue
        items = [references[j], *(predictions[i] for i in members)]
        if any(not _prose(e) or not b._single_box(e) or _role(e) not in {"text", "paragraph"} for e in items):
            continue
        boxes = [pb[i] for i in members]
        if not _layout(boxes, target) or not _consistent_words(predictions, pb, members):
            continue
        others = chain(rb[:j], rb[j + 1 :], pb[: members[0]], pb[members[-1] + 1 :])
        geometry = _geometry(target, boxes, others)
        if geometry and geometry[0] >= 0.9 and geometry[1] >= 0.3:
            yield members, j, geometry
