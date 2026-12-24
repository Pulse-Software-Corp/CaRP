from itertools import chain

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage
from carp.study.printed_splits import _PENDING, owned_print, spacing_only


def groups(references, predictions, rb, pb, intersections, printed, output, glyphs):
    if (
        not glyphs
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for j, ref in enumerate(references):
        if (
            j in used
            or not spacing_only(ref)
            or ref.get("uncertain")
            or not printed[j]
            or ref.get("category", "").casefold() in b.NON_TEXT | {"table"}
            or (ref.get("source_region") or {}).get("quad")
        ):
            continue
        indices = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if not indices or indices[-1] - indices[0] + 1 != len(indices):
            continue
        field = rb[j]
        if any(
            output[i]["reason"] not in _PENDING
            or predictions[i].get("category", "").casefold() in b.NON_TEXT | {"table"}
            or predictions[i].get("uncertain")
            or not b._single_box(predictions[i])
            or _coverage(pb[i], field) < 0.4
            or any(k != j and pair[1] > 0.2 for k, pair in enumerate(intersections[i]))
            for i in indices
        ):
            continue
        anchor = b._field_anchor(glyphs, field, printed[j])
        if not anchor:
            continue
        _, ink_box, font_box = anchor
        members = [i for i in indices if (predictions[i].get("content") or "").strip()]
        if not members or members[-1] - members[0] + 1 != len(members):
            continue
        blanks = [i for i in indices if i not in members]
        if any(
            _coverage(pb[i], field) < 0.8 or any(b.overlap(g, pb[i])[1] > 0.2 for _, g, _ in glyphs)
            for i in blanks
        ):
            continue
        boxes = [pb[i] for i in members]
        envelope = b._bounds(boxes)
        iou = max(b.overlap(envelope, bounds)[0] for bounds in (ink_box, font_box))
        if iou < 0.4 or any(k != j and b.overlap(envelope, box)[1] > 0.2 for k, box in enumerate(rb)):
            continue
        neighbors = [box for k, box in enumerate(rb) if k != j]
        neighbors.extend(box for i, box in enumerate(pb) if i not in indices)
        if not owned_print(boxes, field, envelope, neighbors, glyphs):
            continue
        yield (
            j,
            members,
            blanks,
            dict(
                field_index=j,
                label_iou=iou,
                field_iou=b.overlap(envelope, field)[0],
                ink_box=list(ink_box),
                font_box=list(font_box),
                response_indices=blanks,
            ),
        )
