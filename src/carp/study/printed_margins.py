from itertools import chain

from carp.study import block_geometry as b
from carp.study.nested_blocks import _prose, _role, _word_boxes, _words
from carp.study.printed_splits import _PENDING


def _rivals(i, j, references, predictions, pb, rb, output):
    target, native = rb[j], pb[i]
    neighbors = []
    for k, other in enumerate(rb):
        if k == j or not (b.overlap(other, target)[0] or b.overlap(other, native)[0]):
            continue
        if b._inside(other, target) or b._inside(other, native):
            return None
        if (
            _role(references[k]) in b.NON_TEXT
            and max(b.overlap(other, target)[1], b.overlap(other, native)[1]) > 0.2
        ):
            return None
        neighbors.append(other)
    icon = False
    for k, other in enumerate(pb):
        if k == i or not (b.overlap(other, target)[0] or b.overlap(other, native)[0]):
            continue
        rival = predictions[k]
        if b._inside(other, target) or b._inside(other, native):
            if (
                output[k]["reason"] != "nontext_target"
                or rival.get("uncertain")
                or rival.get("support")
                or not b._single_box(rival, visual=True)
                or b._area(other) > 0.35 * b._area(target)
                or b.overlap(native, other)[1] > 0.2
                or _role(references[j]) != "text"
                or _role(predictions[i]) != "text"
                or icon
            ):
                return None
            icon = True
        words = _words(rival, other) if _prose(rival) and b._single_box(rival) else ()
        neighbors.extend(words or [other])
    return neighbors, icon


def _clear_margin(glyphs, target, native, neighbors, text):
    smaller, larger = sorted((target, native), key=b._area)
    if not b._enclosed_label(glyphs, larger, smaller, text):
        return False
    return not any(
        b._inside(ink, other) for _, ink, _ in glyphs if b._inside(ink, smaller) for other in neighbors
    )


def pairs(references, predictions, rb, pb, intersections, rt, output, glyph_loader):
    if (
        not rb
        or not any(row["reason"] in _PENDING for row in output)
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i, row in enumerate(intersections):
        if (
            output[i]["reason"] not in _PENDING
            or output[i]["reference_index"] is not None
            or not output[i]["prediction_characters"]
        ):
            continue
        j = max(range(len(row)), key=lambda k: row[k][0])
        iou = row[j][0]
        if (
            j in used
            or iou < 0.4
            or not rt[j]
            or not _prose(references[j])
            or not b._single_box(references[j])
            or b._alternatives(references[j])
            or not _prose(predictions[i])
            or not b._single_box(predictions[i])
            or any(k != j and v[0] > iou - 0.2 for k, v in enumerate(row))
            or any(k != i and v[j][0] > iou - 0.2 for k, v in enumerate(intersections))
        ):
            continue
        rivals = _rivals(i, j, references, predictions, pb, rb, output)
        if not rivals:
            continue
        neighbors, icon = rivals
        words = _word_boxes(predictions[i])
        if icon or "support" in predictions[i]:
            if not words or any(not b._inside(w, rb[j]) or not b._inside(w, pb[i]) for w in words):
                continue
        glyphs = glyph_loader()
        if not glyphs:
            return
        if icon and not b._enclosed_label(glyphs, rb[j], b._bounds(words), rt[j]):
            continue
        if _clear_margin(glyphs, rb[j], pb[i], neighbors, rt[j]):
            used.add(j)
            yield i, j
