from itertools import chain

from carp.study import block_geometry as b
from carp.study.printed_splits import _PENDING
from carp.study.stacked_tables import _grid


def _isolated(i, j, caption, body, references, predictions, rb, pb, intersections):
    rivals = []
    for n, box in enumerate(pb):
        if n == i:
            continue
        if max(b.overlap(box, edge)[1] for edge in (body, rb[j + 1])) > 0.2:
            return False
        if max(b.overlap(box, edge)[1] for edge in (caption, rb[j])) > 0.2:
            rivals.append(n)
    if not rivals:
        return True
    if j == 0 or len(rivals) != 1:
        return False
    n = rivals[0]
    row = intersections[n]
    return (
        n < i
        and references[j - 1].get("category") in {"Text", "Section-header"}
        and not references[j - 1].get("uncertain")
        and predictions[n].get("category") in {"Text", "Section-header"}
        and b._single_box(predictions[n])
        and rb[j - 1][3] <= rb[j][1]
        and b._inside(pb[n], rb[j - 1])
        and b._unique_peer(row) == j - 1
        and b._unique_peer([hits[j - 1] for hits in intersections]) == n
        and row[j][0] < 0.1
    )


def groups(references, predictions, rb, pb, intersections, rt, output, native_parts):
    if (
        not all(map(b._page_box, rb))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    for p, box in zip(predictions, pb, strict=True):
        if not b._page_box(box) and not (
            p.get("category") == "Text" and p.get("bbox") is None and b._single_box(p)
        ):
            return
    used = b._claimed_references(output)
    for i, prediction in enumerate(predictions):
        if (
            output[i]["reason"] not in _PENDING
            or prediction.get("category") != "Table"
            or prediction.get("uncertain")
        ):
            continue
        parts = native_parts(prediction)
        members = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2]
        if len(parts) != 2 or len(members) != 2 or members[1] != members[0] + 1:
            continue
        j, k = members
        caption, body = sorted(parts, key=lambda box: box[1])
        if (
            references[j].get("category") not in {"Caption", "Section-header"}
            or references[k].get("category") != "Table"
            or any(
                t in used or not rt[t] or references[t].get("uncertain") or not b._single_box(references[t])
                for t in members
            )
            or caption[3] > body[1]
            or rb[j][3] > rb[k][1]
            or b.overlap(caption, rb[j])[0] < 0.8
            or b.overlap(body, rb[k])[0] < 0.7
            or any(
                b.overlap(part, box)[1] > 0.2
                for target, part in ((j, caption), (k, body))
                for t, box in enumerate(rb)
                if t != target
            )
            or not _isolated(i, j, caption, body, references, predictions, rb, pb, intersections)
        ):
            continue
        others = [box for t, box in enumerate(rb) if t not in members]
        others.extend(box for n, box in enumerate(pb) if n != i and box)
        geometry = b._split_geometry([rb[j], rb[k]], pb[i], others)
        if not geometry or geometry[0] < 0.8:
            continue
        shape = _grid(references[k])
        if shape and _grid(prediction, caption=True) == shape:
            used.update(members)
            yield i, members, geometry
