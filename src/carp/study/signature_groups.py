from itertools import chain

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.isolated_groups import _ordered_prose, _rows
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.printed_splits import _PENDING


def _signature(items, boxes, target, literal):
    blank, signed = items[-2:]
    body, mask, mark = boxes[-3:]
    return (
        _role(blank) == "figure"
        and not (blank.get("content") or "").strip()
        and not b._alternatives(blank)
        and _role(signed) == "text"
        and not literal(signed)
        and _coverage(mask, mark) >= 0.98
        and _coverage(mark, body) >= 0.5
        and _coverage(mark, target) >= 0.6
        and b._area(mark) <= 0.05 * b._area(body)
        and mark[0] >= body[2] - 0.15 * (body[2] - body[0])
        and body[1] <= mark[1] < mark[3] <= body[3]
    )


def groups(references, predictions, rb, pb, intersections, rt, output, literal):
    signatures = {j for j, ref in enumerate(references) if ref.get("source_category") == "signature"}
    if (
        len(signatures) < 2
        or not all(map(b._page_box, rb))
        or any(box is not None and not b._page_box(box) for box in pb)
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    used = b._claimed_references(output)
    for i, pred in enumerate(predictions):
        row = output[i]
        if (
            row["reason"] not in _PENDING
            or not row["prediction_characters"]
            or not _prose(pred)
            or not b._single_box(pred)
            or literal(pred)
            or "support" in pred
        ):
            continue
        hits = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2]
        if (
            not 4 <= len(hits) <= 34
            or hits[-1] - hits[0] + 1 != len(hits)
            or not signatures.issuperset(hits[-2:])
            or used.intersection(hits)
            or any(not rt[j] for j in hits if j != hits[-2])
        ):
            continue
        items, boxes = [references[j] for j in hits], [rb[j] for j in hits]
        if any(
            ref.get("uncertain") or (ref.get("source_region") or {}).get("quad") or not b._single_box(ref)
            for ref in items
        ) or not _signature(items, boxes, pb[i], literal):
            continue
        prose = items[:-2]
        rows = _rows(boxes[:-2])
        if (
            len(rows) != 2
            or len(rows[-1]) != 1
            or _role(prose[-1]) not in {"text", "paragraph"}
            or not _prose(prose[0])
            or literal(prose[0])
            or not _ordered_prose(prose[1:] if _role(prose[0]) == "title" else prose, rows, literal)
        ):
            continue
        envelope = b._bounds(boxes)
        pieces = [pb[i], envelope, *boxes]
        if (
            _rivals(pb, {i}, pieces)
            or _rivals(rb, hits, pieces)
            or not b._split_geometry(boxes[:-2], pb[i], ())
        ):
            continue
        clipped = [
            tuple(fn(a, c) for fn, a, c in zip((max, max, min, min), pb[i], box, strict=True))
            for box in [*boxes[:-2], boxes[-1]]
        ]
        iou = b.overlap(pb[i], envelope)[0]
        coverage = b._union_area(clipped) / b._area(pb[i])
        if iou >= 0.8 and coverage >= 0.5:
            used.update(hits)
            yield i, [*hits[:-2], hits[-1]], (iou, coverage)
