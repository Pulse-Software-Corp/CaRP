from itertools import chain

from carp.study import block_geometry as b

_ROLES = {
    "title",
    "section_header",
    "paragraph",
    "list_item",
    "page_header",
    "page_footer",
    "footnote",
    "caption",
    "checkbox",
    "code",
}


def _aligned(box, target):
    return any(
        3 * (min(box[k + 2], target[k + 2]) - max(box[k], target[k]))
        >= max(box[k + 2] - box[k], target[k + 2] - target[k])
        for k in (0, 1)
    )


def pairs(references, predictions, rb, pb, intersections, rt, output, glyph_loader):
    if not rb or not all(map(b._page_box, chain(rb, pb))):
        return
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = b._claimed_references(output)
    for i, prediction in enumerate(predictions):
        if (
            output[i]["reason"] != "no_unambiguous_geometry_match"
            or not output[i]["prediction_characters"]
            or prediction.get("uncertain")
            or prediction.get("category", "").casefold() in b.NON_TEXT | {"table"}
            or not b._single_box(prediction)
        ):
            continue
        row = intersections[i]
        j = max(range(len(row)), key=lambda k: row[k][0])
        iou, fraction = row[j]
        ref = references[j]
        if (
            j in used
            or not 0 < iou < 0.5
            or fraction <= 0.2
            or not rt[j]
            or ref.get("uncertain")
            or ref.get("source_category") not in _ROLES
            or ref.get("category", "").casefold() in b.NON_TEXT | {"table"}
            or (ref.get("source_region") or {}).get("quad")
            or not _aligned(pb[i], rb[j])
        ):
            continue
        if any(
            k != j and (v >= iou or fraction > 0.2 or b.overlap(rb[k], rb[j])[1] > 0.2)
            for k, (v, fraction) in enumerate(row)
        ) or any(
            k != i and (other[j][0] >= iou or other[j][1] > 0.2 or b.overlap(pb[k], pb[i])[1] > 0.2)
            for k, other in enumerate(intersections)
        ):
            continue
        glyphs = glyph_loader()
        if not glyphs:
            return
        smaller, larger = sorted((pb[i], rb[j]), key=b._area)
        evidence = b._enclosed_label(glyphs, larger, smaller, rt[j])
        if not evidence:
            continue
        neighbors = [
            box
            for boxes, skip in ((rb, j), (pb, i))
            for k, box in enumerate(boxes)
            if k != skip and b.overlap(smaller, box)[0]
        ]
        if neighbors and any(
            b._inside(ink, other) for _, ink, _ in glyphs if b._inside(ink, smaller) for other in neighbors
        ):
            continue
        used.add(j)
        yield i, j, dict(evidence, tighter_box="prediction" if smaller is pb[i] else "reference")
