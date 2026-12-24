from functools import cache
from itertools import chain, combinations, pairwise

from carp.study.block_geometry import (
    _area,
    _bounds,
    _claimed_references,
    _enclosed_label,
    _inside,
    _page_box,
    _single_box,
    _split_geometry,
    _union_area,
    _unique_peer,
    overlap,
)

_HEADINGS = {"title", "section-header", "page-header"}
_PROSE = _HEADINGS | {"text", "paragraph", "list-item", "footnote", "caption", "page-footer"}


def _role(item):
    return (item.get("category") or "").casefold().replace("_", "-")


def _prose(item):
    source = (item.get("source_category") or "").casefold().replace("_", "-")
    region = item.get("source_region") or {}
    return (
        not item.get("uncertain")
        and not region.get("quad")
        and _role(item) in _PROSE
        and (not source or source in _PROSE)
    )


def _coverage(box, target):
    return overlap(box, target)[1] * min(1, _area(target) / _area(box))


def _word_boxes(prediction):
    support = prediction.get("support")
    if not isinstance(support, dict) or support.get("source") != "word_boxes":
        return ()
    if support.get("page", prediction.get("page")) != prediction.get("page"):
        return ()
    boxes = support.get("boxes")
    if not isinstance(boxes, (list, tuple)) or not boxes or not all(map(_page_box, boxes)):
        return ()
    return boxes if len(set(map(tuple, boxes))) == len(boxes) else ()


def _words(prediction, parent):
    boxes = _word_boxes(prediction)
    if not boxes or overlap(_bounds(boxes), parent)[0] < 0.95:
        return ()
    if any(_coverage(word, parent) < 0.95 for word in boxes):
        return ()
    return boxes


def _wrapped_heading(heading, outer, prose):
    left, top, right, bottom = heading
    if overlap(heading, outer)[1] < 0.8:
        return False
    sides, below = [], []
    for box in prose:
        if _coverage(box, outer) < 0.8:
            continue
        if box[2] <= left or box[0] >= right:
            if min(bottom, box[3]) - max(top, box[1]) >= 0.5 * (bottom - top):
                sides.append(box)
        elif bottom <= box[1] <= bottom + (bottom - top) and box[0] <= left and box[2] >= right:
            below.append(box)
    return any(
        side[3] <= line[1]
        and line[0] <= (side[0] + side[2]) / 2 <= line[2]
        and overlap(_bounds((side, line)), outer)[0] >= 0.8
        for side in sides
        for line in below
    )


def _larger_rivals(predictions, pb, output, rivals, native, target):
    if not rivals or any(
        output[k]["reference_index"] is not None
        or not _prose(predictions[k])
        or not _single_box(predictions[k])
        or _area(pb[k]) < 2 * max(_area(target), _area(native))
        or overlap(pb[k], target)[0] > 0.25
        for k in rivals
    ):
        return False
    return not any(overlap(pb[k], pb[m])[0] >= 0.5 for k, m in combinations(rivals, 2))


def _disjoint(words, native, target):
    return len(words) >= 2 and all(not overlap(w, target)[1] and not overlap(w, native)[1] for w in words)


def pairs(references, predictions, rb, pb, intersections, output):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity" and row["reference_index"] is None
    ]
    if not pending or not all(map(_page_box, chain(rb, pb))):
        return
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = _claimed_references(output)

    @cache
    def words(k):
        return _words(predictions[k], pb[k])

    for i in pending:
        j = _unique_peer(intersections[i])
        if j is None or j in used or not _prose(references[j]):
            continue
        if not _prose(predictions[i]) or not _single_box(predictions[i]):
            continue
        target, native = rb[j], pb[i]
        if any(
            m != j and max(intersections[i][m][1], overlap(target, other)[1]) > 0.2
            for m, other in enumerate(rb)
        ):
            continue
        rivals = [
            k
            for k, box in enumerate(pb)
            if k != i and max(intersections[k][j][1], overlap(native, box)[1]) > 0.2
        ]
        if not _larger_rivals(predictions, pb, output, rivals, native, target):
            continue
        if "support" in predictions[i] or any("support" in predictions[k] for k in rivals):
            if not words(i) or any(_coverage(w, target) < 0.5 for w in words(i)):
                continue
            if all(_disjoint(words(k), native, target) for k in rivals):
                used.add(j)
                yield i, j, "disjoint_words"
        elif (
            len(rivals) == 1
            and _role(references[j]) in _HEADINGS
            and _role(predictions[i]) == _role(references[j])
            and _role(predictions[rivals[0]]) == "text"
            and intersections[i][j][0] >= 0.8
        ):
            prose = [
                box
                for m, box in enumerate(rb)
                if m != j
                and m not in used
                and _prose(references[m])
                and (references[m].get("content") or "").strip()
                and not any(row[m][0] >= 0.5 for k, row in enumerate(intersections) if k != rivals[0])
            ]
            if _wrapped_heading(target, pb[rivals[0]], prose):
                used.add(j)
                yield i, j, "nested_heading"


def _word_group(predictions, pb, output, i, rivals, boxes, envelope):
    if not _larger_rivals(predictions, pb, output, rivals, pb[i], envelope):
        return False
    represented = set()
    for word in _words(predictions[i], pb[i]):
        hits = [m for m, box in enumerate(boxes) if overlap(word, box)[1] > 0.2]
        if len(hits) != 1 or _coverage(word, boxes[hits[0]]) < 0.5:
            return False
        represented.add(hits[0])
    return len(represented) == len(boxes) and all(
        _disjoint(_words(predictions[k], pb[k]), pb[i], envelope) for k in rivals
    )


def _unboxed(item, *, legacy=False):
    return (
        item.get("bbox") is None
        and (legacy or "caption_fragment" not in item)
        and _single_box(item)
        and not any(key in item for key in ("support", "line_boxes", "grounded_words", "grounded_lines"))
    )


def groups(references, predictions, rb, pb, intersections, rt, output, *, split, local=False):
    missing = False
    for items, boxes in ((references, rb), (predictions, pb)):
        for item, box in zip(items, boxes, strict=True):
            if not _page_box(box):
                if not local or box is not None or not _unboxed(item, legacy=True):
                    return
                missing = True
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = _claimed_references(output)
    free = {
        i
        for i, row in enumerate(output)
        if row["reference_index"] is None
        and row["prediction_characters"]
        and row["reason"] in {"split_merge_overlap_ambiguity", "no_unambiguous_geometry_match"}
    }
    if not free:
        return
    if split:
        targets, parts = rb, pb
        rows = zip(*intersections, strict=True)
    else:
        targets, parts = pb, rb
        rows = intersections
    anchors = {}
    if local:
        for k, record in enumerate(output):
            if record["reason"] != "reciprocal_iou_ge_0_5_nonoverlapping_match":
                continue
            j = record["reference_index"]
            if _single_box(predictions[k]) and _single_box(references[j]):
                anchors[k if split else j] = rb[j] if split else pb[k]
    for i, row in enumerate(rows):
        if (split and i in used) or (not split and i not in free):
            continue
        members = [j for j, (_, fraction) in enumerate(row) if fraction > 0.2]
        if len(members) < 2:
            continue
        consecutive = members[-1] - members[0] + 1 == len(members)
        if consecutive and (split or missing):
            continue
        ref_ids, pred_ids = ([i], members) if split else (members, [i])
        if any(j in used or not rt[j] or not _prose(references[j]) for j in ref_ids):
            continue
        if any(
            k not in free or not _prose(predictions[k]) or not _single_box(predictions[k]) for k in pred_ids
        ):
            continue
        boxes = [parts[j] for j in members]
        envelope = _bounds(boxes)
        outside = [box for j, box in enumerate(parts) if j not in members]
        geometry = _split_geometry(boxes, targets[i], outside)
        if not geometry or any(overlap(r, box)[1] > 0.2 for r in outside for box in boxes):
            continue
        rivals = [
            k
            for k, box in enumerate(targets)
            if k != i and any(overlap(box, b)[1] > 0.2 for b in (envelope, targets[i], *boxes))
        ]
        if consecutive:
            if not _word_group(predictions, pb, output, i, rivals, boxes, envelope):
                continue
            rule = "disjoint_words"
        else:
            if rivals:
                continue
            bounds = _bounds((targets[i], envelope))
            gaps = [j for j in range(members[0], members[-1]) if j not in members]
            if any(parts[j] is None or overlap(bounds, parts[j])[1] for j in gaps):
                continue
            if (missing or any(y - x > 2 for x, y in pairwise(members))) and any(
                j not in anchors or overlap(bounds, anchors[j])[1] for j in gaps
            ):
                continue
            rule = "interleaved_regions"
        used.update(ref_ids)
        free.difference_update(pred_ids)
        yield i, members, geometry, rule


def margin_figures(references, predictions, rb, pb, intersections, rt, output, load_print=None):
    pending = [i for i, r in enumerate(output) if r["reason"] == "split_merge_overlap_ambiguity"]
    if (
        not pending
        or not all(map(_page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = _claimed_references(output)
    for i in pending:
        row = intersections[i]
        j = _unique_peer(row)
        if j is None or j in used or row[j][0] < 0.6 or _coverage(rb[j], pb[i]) < 0.9:
            continue
        if (
            not rt[j]
            or not output[i]["prediction_characters"]
            or any(
                _role(item) not in {"text", "paragraph"} or not _prose(item) or not _single_box(item)
                for item in (references[j], predictions[i])
            )
        ):
            continue
        rivals = [k for k, (_, fraction) in enumerate(row) if k != j and fraction > 0.2]
        if len(rivals) != 1:
            continue
        k = rivals[0]
        figure = references[k]
        if (
            k in used
            or figure.get("uncertain")
            or (figure.get("source_region") or {}).get("quad")
            or _role(figure) not in {"figure", "image", "picture"}
            or any(
                m != i and max(other[j][1], overlap(pb[i], pb[m])[1]) > 0.2
                for m, other in enumerate(intersections)
            )
        ):
            continue
        owners = [m for m, other in enumerate(intersections) if m != i and other[k][1] > 0.2]
        if not owners:
            if (
                not _single_box(figure, visual=True)
                or _area(rb[k]) > 0.05 * _area(pb[i])
                or not (rb[k][3] <= rb[j][1] or rb[k][1] >= rb[j][3])
            ):
                continue
        elif len(owners) == 1:
            m = owners[0]
            if (
                figure.get("source_category") not in {"figure", "chart"}
                or not _single_box(figure)
                or not (rb[k][2] <= rb[j][0] or rb[k][0] >= rb[j][2])
                or _coverage(rb[k], pb[i]) > 0.5
                or _coverage(pb[i], rb[k]) > 0.1
                or output[m]["reason"] != "nontext_target"
                or predictions[m].get("uncertain")
                or not _single_box(predictions[m], visual=True)
                or intersections[m][k][0] < 0.5
                or any(
                    n != k and max(intersections[m][n][1], overlap(rb[k], box)[1]) > 0.2
                    for n, box in enumerate(rb)
                )
                or any(n != m and overlap(pb[m], box)[1] > 0.2 for n, box in enumerate(pb))
            ):
                continue
            glyphs = load_print and load_print()
            if (
                not glyphs
                or any(_inside(ink, rb[k]) or _inside(ink, pb[m]) for _, ink, _ in glyphs)
                or not _enclosed_label(glyphs, pb[i], rb[j], rt[j])
            ):
                continue
        else:
            continue
        used.add(j)
        yield i, j


def _above_caption(box, caption):
    left, top, right, bottom = box
    x, y, end, base = caption
    height = base - y
    return (
        bottom - top >= 4 * height
        and abs(bottom - y) <= 0.4 * height
        and min(right, end) - max(left, x) >= 0.8 * (end - x)
    )


def _caption_word_peer(prediction, i, pb, rb):
    words = _word_boxes(prediction)
    if len(words) < 3:
        return None
    bounds = _bounds(words)
    hits = [overlap(bounds, box) for box in rb]
    j = _unique_peer(hits)
    if j is None or hits[j][0] < 0.8 or overlap(bounds, pb[i])[0] < 0.5:
        return None
    if _union_area(words) < 0.3 * _area(bounds):
        return None
    if any(_coverage(w, rb[j]) < 0.8 or not _inside(w, pb[i]) for w in words):
        return None
    for boxes, index in ((pb, i), (rb, j)):
        for k, other in enumerate(boxes):
            if k != index and any(overlap(w, other)[1] > 0.2 for w in words):
                return None
    return j


def figure_captions(references, predictions, rb, pb, intersections, rt, output):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] in {"split_merge_overlap_ambiguity", "no_unambiguous_geometry_match"}
        and _role(predictions[i]) in {"caption", "text", "paragraph"}
    ]
    if (
        not pending
        or not all(map(_page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = _claimed_references(output)
    for i in pending:
        rule = "figure_caption_edge"
        j = _unique_peer(intersections[i])
        shared = []
        if j is not None and intersections[i][j][0] >= 0.9 and _role(references[j]) == "caption":
            shared = [
                k
                for k, box in enumerate(pb)
                if k != i and intersections[k][j][0] >= 0.9 and overlap(pb[i], box)[0] >= 0.9
            ]
        if shared:
            rule = "figure_caption_shared_box"
        elif _role(predictions[i]) != "caption":
            continue
        elif output[i]["reason"] == "no_unambiguous_geometry_match":
            if any(iou >= 0.5 for iou, _ in intersections[i]):
                continue
            rule = "figure_caption_words"
            j = _caption_word_peer(predictions[i], i, pb, rb)
        if (
            j is None
            or j in used
            or not rt[j]
            or not output[i]["prediction_characters"]
            or _role(references[j]) != "caption"
            or not all(_prose(e) and _single_box(e) for e in (predictions[i], references[j]))
        ):
            continue
        figures = shared or [k for k, box in enumerate(pb) if _above_caption(box, pb[i])]
        targets = [m for m, box in enumerate(rb) if _above_caption(box, rb[j])]
        if len(figures) != 1 or len(targets) != 1:
            continue
        k, m = figures[0], targets[0]
        if (
            m in used
            or output[k]["reason"] != "nontext_target"
            or any(
                _role(e) not in {"figure", "image", "picture"}
                or e.get("uncertain")
                or (e.get("source_region") or {}).get("quad")
                or not _single_box(e, visual=True)
                for e in (predictions[k], references[m])
            )
            or not _above_caption(rb[m], pb[i])
        ):
            continue
        if shared:
            if not _above_caption(rb[m], pb[k]):
                continue
        elif intersections[k][m][0] < 0.8 or not _above_caption(pb[k], rb[j]):
            continue
        if any(
            overlap(box, other)[1] > 0.2
            for boxes, pair in ((pb, (i, k)), (rb, (j, m)))
            for n, other in enumerate(boxes)
            if n not in pair
            for box in (pb[i], rb[j], pb[k], rb[m])
        ):
            continue
        used.add(j)
        yield i, j, rule


def illustrated_headings(references, predictions, rb, pb, intersections, rt, output):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity"
        and row["prediction_characters"]
        and _role(predictions[i]) in _HEADINGS | {"text"}
    ]
    if (
        not pending
        or not all(map(_page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = _claimed_references(output)
    for i in pending:
        j = max(range(len(rb)), key=lambda k: intersections[i][k][0])
        if (
            j in used
            or intersections[i][j][0] < 0.9
            or _role(references[j]) not in _HEADINGS
            or not rt[j]
            or not all(_prose(e) and _single_box(e) for e in (predictions[i], references[j]))
        ):
            continue
        headings = (pb[i], rb[j])
        figures = []
        for items, boxes, index in ((predictions, pb, i), (references, rb, j)):
            rivals = [
                k
                for k, box in enumerate(boxes)
                if k != index and any(overlap(h, box)[1] > 0.2 for h in headings)
            ]
            if any(
                _role(items[k]) not in {"figure", "image", "picture"}
                or items[k].get("uncertain")
                or (items[k].get("source_region") or {}).get("quad")
                or not _single_box(items[k], visual=True)
                or (items is predictions and output[k]["reason"] != "nontext_target")
                or (items is references and k in used)
                for k in rivals
            ):
                break
            outer = [
                k
                for k in rivals
                if all(_coverage(h, boxes[k]) >= 0.75 and _area(boxes[k]) >= 2 * _area(h) for h in headings)
            ]
            if len(outer) != 1:
                break
            figures.append(boxes[outer[0]])
        if len(figures) == 2 and overlap(*figures)[0] >= 0.9:
            used.add(j)
            yield i, j


def split_figure_text(references, predictions, rb, pb, intersections, output):
    for j, ref in enumerate(references):
        if (
            _role(ref) != "figure"
            or ref.get("uncertain")
            or not _page_box(rb[j])
            or not _single_box(ref, visual=True)
            or (ref.get("source_region") or {}).get("quad")
        ):
            continue
        peers = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if len(peers) != 2 or any(not _page_box(pb[k]) for k in peers):
            continue
        graphic, text = sorted(peers, key=lambda k: output[k]["reason"] != "nontext_target")
        a, b = pb[graphic], pb[text]
        beside = a[2] <= b[0] and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * max(a[3] - a[1], b[3] - b[1])
        below = a[3] <= b[1] and b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[2] - b[0] >= a[2] - a[0]
        if (
            output[graphic]["reason"] != "nontext_target"
            or output[text]["reason"]
            not in {"no_unambiguous_geometry_match", "split_merge_overlap_ambiguity"}
            or not output[text]["prediction_characters"]
            or not _single_box(predictions[graphic], visual=True)
            or predictions[graphic].get("uncertain")
            or not _prose(predictions[text])
            or not _single_box(predictions[text])
            or any(predictions[k].get("page") != ref.get("page") for k in peers)
            or not (beside or below)
            or any(k != j and intersections[i][k][1] > 0.2 for i in peers for k in range(len(rb)))
        ):
            continue
        if _split_geometry([a, b], rb[j], rb[:j] + rb[j + 1 :]):
            yield text
