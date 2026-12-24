from collections import defaultdict
from itertools import chain

from carp.study import block_geometry as b
from carp.study.nested_blocks import _role


def _rectangular(item, box):
    quad = (item.get("source_region") or {}).get("quad")
    if not quad:
        return True
    return (
        isinstance(quad, list)
        and len(quad) == 4
        and all(
            isinstance(pt, list) and len(pt) == 2 and all(type(v) in (int, float) for v in pt) for pt in quad
        )
        and all(a[0] == c[0] or a[1] == c[1] for a, c in zip(quad, quad[1:] + quad[:1], strict=True))
        and {(x / 1000, y / 1000) for x, y in quad} == {(x, y) for x in box[::2] for y in box[1::2]}
    )


def _edge(box, artwork):
    for axis in (0, 1):
        other = 1 - axis
        if box[other] < artwork[other] or box[other + 2] > artwork[other + 2]:
            continue
        margin = 0.05 * (artwork[axis + 2] - artwork[axis])
        if 0 <= artwork[axis] - box[axis + 2] <= margin:
            return axis
        if 0 <= box[axis] - artwork[axis + 2] <= margin:
            return axis + 2


def _visual(item):
    return (
        _role(item) in {"figure", "image", "picture"}
        and b._single_box(item, visual=True)
        and not item.get("uncertain")
        and "support" not in item
        and not (item.get("source_region") or {}).get("quad")
    )


def pairs(references, predictions, rb, pb, intersections, rt, output):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity"
        and row["reference_index"] is None
        and row["prediction_characters"]
    ]
    if (
        len(pending) < 3
        or not all(map(b._page_box, rb))
        or any(
            not b._page_box(box) and (box is not None or p.get("bbox") or not b._single_box(p))
            for box, p in zip(pb, predictions, strict=True)
        )
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for k, image in enumerate(predictions):
        if output[k]["reason"] != "nontext_target" or not _visual(image):
            continue
        m = b._unique_peer(intersections[k])
        if (
            m is None
            or m in used
            or intersections[k][m][0] < 0.7
            or not _visual(references[m])
            or b._unique_peer([row[m] for row in intersections]) != k
        ):
            continue
        groups = defaultdict(list)
        for i in pending:
            j = b._unique_peer(intersections[i])
            if (
                j is None
                or j in used
                or not rt[j]
                or intersections[i][j][0] < 0.75
                or any(
                    _role(e) != "text"
                    or e.get("source_category", "paragraph") not in {"paragraph", "other"}
                    or e.get("uncertain")
                    or "support" in e
                    or not b._single_box(e)
                    for e in (predictions[i], references[j])
                )
                or not _rectangular(references[j], rb[j])
                or not _rectangular(predictions[i], pb[i])
                or b._alternatives(references[j])
            ):
                continue
            side = _edge(rb[j], rb[m])
            if side is None or _edge(pb[i], rb[m]) != side:
                continue
            envelope = b._bounds((rb[j], pb[i]))
            if (
                b.overlap(envelope, pb[k])[1] != 1
                or b._area(envelope) > 0.05 * b._area(rb[m])
                or any(n != j and b.overlap(envelope, box)[0] for n, box in enumerate(rb))
                or any(n not in (i, k) and b.overlap(envelope, box)[0] for n, box in enumerate(pb))
            ):
                continue
            groups[side].append((i, j))
        for group in groups.values():
            if len(group) >= 3:
                used.update(j for _, j in group)
                yield from group
