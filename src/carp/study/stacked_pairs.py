from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.nested_blocks import _coverage, _role, _unboxed
from carp.study.printed_splits import _PENDING
from carp.study.spatial_blocks import _SUBDIVISIONS
from carp.study.word_groups import _text


def _row_role(item):
    role = _role(item)
    if role in {"paragraph", "text"}:
        return "text"
    return role if role == "section-header" else None


def _ordered_rows(rows):
    for upper, lower in pairwise(rows):
        width = min(upper[2] - upper[0], lower[2] - lower[0])
        if (
            not (upper[1] < lower[1] and upper[3] < lower[3])
            or lower[1] - upper[3] > 0.5 * max(upper[3] - upper[1], lower[3] - lower[1])
            or min(upper[2], lower[2]) - max(upper[0], lower[0]) < 0.8 * width
            or b.overlap(upper, lower)[1] >= 0.5
        ):
            return False
    return True


def _one_line(prediction, box, rb, j, native_parts):
    parts = native_parts(prediction)
    support = prediction.get("support") or {}
    if (
        len(parts) != 2
        or not isinstance(support, dict)
        or support.get("source") != "item_parts"
        or support.get("boxes") != parts
        or support.get("item_boxes", parts) != parts
    ):
        return False
    left, right = parts
    return (
        support.get("page", prediction.get("page")) == prediction.get("page")
        and left[2] <= right[0]
        and min(left[3], right[3]) - max(left[1], right[1])
        >= 0.75 * min(left[3] - left[1], right[3] - right[1])
        and b._union_area(parts) >= 0.7 * b._area(box)
        and all(_coverage(part, rb[j]) >= 0.9 for part in parts)
        and all(_coverage(part, other) < 0.5 for part in parts for k, other in enumerate(rb) if k != j)
    )


def _compact_heading(boxes, k):
    x, y, r, bottom = boxes[k]
    return bottom - y <= 0.04 and all(
        r - x <= 0.6 * (other[2] - other[0]) for other in (boxes[k - 1], boxes[k + 1])
    )


def anchored_rows(references, predictions, rb, pb, intersections, rt, output, native_parts):
    pending = "split_merge_overlap_ambiguity"
    if (
        sum(row["reason"] == pending for row in output) < 2
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)

    def anchor(k):
        row = output[k]
        if (
            "reference_indices" not in row
            and "group_members" not in row
            and b._single_box(predictions[k])
            and (row["reason"], row.get("overlap_rule"))
            in {
                ("reciprocal_iou_ge_0_5_nonoverlapping_match", None),
                ("resolved_overlap_match", "distinct_pairs"),
            }
        ):
            return row["reference_index"]
        return None

    def distinct(k, m):
        for boxes, index in ((pb, k), (rb, m)):
            for t, other in enumerate(boxes):
                if t == index:
                    continue
                for piece in (pb[k], rb[m]):
                    iou, share = b.overlap(piece, other)
                    if iou > 0.25 or share >= 0.5 or (abs(t - index) > 1 and share > 0.2):
                        return False
        return True

    for i in range(1, len(pb) - 2):
        if any(row["reason"] != pending or row["reference_index"] is not None for row in output[i : i + 2]):
            continue
        prev = anchor(i - 1)
        if prev is None or anchor(i + 2) != prev + 3:
            continue
        j = prev + 1
        if (
            j in used
            or j + 1 in used
            or not _ordered_rows(pb[i - 1 : i + 3])
            or not _ordered_rows(rb[prev : j + 3])
        ):
            continue
        exceptions = 0
        for d in (-1, 0, 1, 2):
            k, m = i + d, j + d
            pred, ref = predictions[k], references[m]
            role = _row_role(ref)
            if (
                not role
                or role != _row_role(pred)
                or not (_text(pred) and _text(ref) and b._single_box(ref))
                or not rt[m]
                or not output[k]["prediction_characters"]
                or max(pb[k][3] - pb[k][1], rb[m][3] - rb[m][1]) > 0.1
                or b._unique_peer(intersections[k]) != m
                or b._unique_peer(row[m] for row in intersections) != k
                or (d in (0, 1) and not distinct(k, m))
            ):
                break
            if intersections[k][m][0] < 0.8:
                if (
                    d not in (0, 1)
                    or role != "section-header"
                    or intersections[k][m][0] < 0.65
                    or not (_compact_heading(pb, k) and _compact_heading(rb, m))
                ):
                    break
                exceptions += 1
            if not b._single_box(pred):
                if role != "text" or not _one_line(pred, pb[k], rb, m, native_parts):
                    break
                exceptions += 1
        else:
            if exceptions == 1:
                used.update((j, j + 1))
                yield i, j
                yield i + 1, j + 1


def _stagger(top, bottom):
    height = max(top[3] - top[1], bottom[3] - bottom[1])
    offset = 0.2 * min(top[2] - top[0], bottom[2] - bottom[0])
    if (
        height > 0.1
        or not (top[1] < bottom[1] and top[3] < bottom[3])
        or bottom[1] - top[3] > 0.25 * height
        or min(top[2], bottom[2]) <= max(top[0], bottom[0])
        or b.overlap(top, bottom)[1] > 0.25
    ):
        return None
    if min(bottom[k] - top[k] for k in (0, 2)) >= offset:
        return 1
    if min(top[k] - bottom[k] for k in (0, 2)) >= offset:
        return -1
    return None


def candidates(references, predictions, rb, pb, intersections, rt, output):
    if (
        len(rb) < 3
        or sum(row["reason"] in _PENDING for row in output) < 2
        or not all(map(b._page_box, rb))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)

    def anchor(i):
        if i < 0:
            return -1
        if i == len(pb):
            return len(rb)
        row = output[i]
        j = row["reference_index"]
        if (
            j is not None
            and row["reason"] in {"reciprocal_iou_ge_0_5_nonoverlapping_match", "resolved_overlap_match"}
            and row.get("overlap_rule") in (None, "distinct_pairs")
            and intersections[i][j][0] >= 0.5
            and b._single_box(predictions[i])
            and not predictions[i].get("uncertain")
        ):
            return j
        return None

    def viable(i, j):
        a, c = pb[i], rb[j]
        iou, fraction = intersections[i][j]
        return (
            j not in used
            and rt[j]
            and output[i]["prediction_characters"]
            and output[i]["reference_index"] is None
            and all(_text(e) and b._single_box(e) for e in (predictions[i], references[j]))
            and iou >= 0.25
            and fraction >= 0.5
            and b._inside(a, c)
            and min(a[2], c[2]) - max(a[0], c[0]) >= 0.8 * max(a[2] - a[0], c[2] - c[0])
            and all(k == j or hit[0] <= 0.12 for k, hit in enumerate(intersections[i]))
            and all(k == i or row[j][0] <= 0.12 for k, row in enumerate(intersections))
        )

    for i in range(len(pb) - 1):
        if any(output[k]["reason"] not in _PENDING or not b._page_box(pb[k]) for k in (i, i + 1)):
            continue
        prev, following = anchor(i - 1), anchor(i + 2)
        if prev is None or following != prev + 3:
            continue
        j = prev + 1
        if not viable(i, j) or not viable(i + 1, j + 1):
            continue
        native, targets = pb[i : i + 2], rb[j : j + 2]
        direction = _stagger(*native)
        if (
            not direction
            or direction != _stagger(*targets)
            or b.overlap(b._bounds(native), b._bounds(targets))[0] < 0.65
        ):
            continue
        pieces = (*native, *targets)
        if any(
            k not in (i, i + 1) and any(b.overlap(piece, other)[1] > 0.2 for piece in pieces)
            for k, other in enumerate(pb)
        ):
            continue
        rivals = {
            k
            for k, other in enumerate(rb)
            if k not in (j, j + 1) and any(b.overlap(piece, other)[1] > 0.2 for piece in pieces)
        }
        if rivals and (
            rivals != {prev}
            or min(intersections[i - 1][prev][0], intersections[i][j][0]) < 0.8
            or not all(0.2 < b.overlap(rb[prev], piece)[1] <= 0.3 for piece in (native[0], targets[0]))
            or any(b.overlap(rb[prev], piece)[1] for piece in (native[1], targets[1]))
        ):
            continue
        used.update((j, j + 1))
        yield i, j
        yield i + 1, j + 1


def _edge(body, small, direction):
    x, y, r, bottom = body
    left, top, right, end = small
    width, height = right - left, end - top
    edge = y if direction < 0 else bottom
    if (
        width > 0.5 * (r - x)
        or height > 0.5 * (bottom - y)
        or not top <= edge <= end
        or b.overlap(body, small)[1] > 0.8
        or min(right, r) - max(left, x) < 0.75 * width
    ):
        return None
    if abs(left - x) <= 2 * height:
        return "left"
    if abs(right - r) <= 2 * height:
        return "right"
    return None


def _edge_clear(elements, boxes, body, small, bodies, corners, caption):
    for k, other in enumerate(boxes):
        if abs(k - body) > 1 and any(b.overlap(box, other)[1] > 0.2 for box in bodies):
            return False
        if k in (body, small):
            continue
        for corner in corners:
            iou, fraction = b.overlap(corner, other)
            if fraction <= 0.2:
                continue
            if (
                not caption
                or elements[k].get("category") not in {"Figure", "Picture", "Image"}
                or elements[k].get("uncertain")
                or not b._single_box(elements[k], visual=True)
                or fraction < 0.5
                or iou > 0.1
                or b._area(other) <= b._area(corner)
            ):
                return False
    return True


def edge_pairs(references, predictions, rb, pb, intersections, rt, output):
    if (
        len(rb) < 3
        or sum(r["reason"] in _PENDING for r in output) < 2
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in range(1, len(pb) - 1):
        if output[i]["reason"] != "split_merge_overlap_ambiguity":
            continue
        j = b._unique_peer(intersections[i])
        if j is None or j in used or not 0 < j < len(rb) - 1 or intersections[i][j][0] < 0.85:
            continue
        if any(
            not rt[m]
            or not output[k]["prediction_characters"]
            or not all(_text(item) and b._single_box(item) for item in (predictions[k], references[m]))
            or any(t != m and hit[0] > 0.1 for t, hit in enumerate(intersections[k]))
            or any(t != k and row[m][0] > 0.1 for t, row in enumerate(intersections))
            for k, m in zip(range(i - 1, i + 2), range(j - 1, j + 2), strict=True)
        ):
            continue
        for d in (-1, 1):
            k, m = i + d, j + d
            anchor = output[i - d]
            if (
                m in used
                or output[k]["reason"] not in _PENDING
                or anchor["reference_index"] != j - d
                or anchor["reason"]
                not in {"resolved_overlap_match", "reciprocal_iou_ge_0_5_nonoverlapping_match"}
                or anchor.get("overlap_rule") not in (None, "distinct_pairs", "nested_caption")
                or intersections[i - d][j - d][0] < 0.5
                or not 0.3 <= intersections[k][m][0] < 0.5
                or intersections[k][m][1] < 0.5
                or max(intersections[i][m][1], intersections[k][j][1]) <= 0.2
            ):
                continue
            corner = _edge(pb[i], pb[k], d)
            if not corner or corner != _edge(rb[j], rb[m], d):
                continue
            opposite = _edge(pb[i], pb[i - d], -d)
            if not opposite or opposite != _edge(rb[j], rb[j - d], -d):
                continue
            caption = references[m].get("category") == "Caption"
            bodies, corners = (pb[i], rb[j]), (pb[k], rb[m])
            if not _edge_clear(predictions, pb, i, k, bodies, corners, caption) or not _edge_clear(
                references, rb, j, m, bodies, corners, caption
            ):
                continue
            used.update((j, m))
            yield i, j
            yield k, m
            break


def _ordered_scan(references, predictions, rb, pb, intersections, output):
    if len(rb) != len(pb) or not all(map(b._page_box, rb)):
        return False
    if len({item.get("page") for item in chain(references, predictions)}) != 1:
        return False
    for k, (ref, pred, row) in enumerate(zip(references, predictions, output, strict=True)):
        if (
            not all(_text(item) and b._single_box(item) for item in (ref, pred))
            or _role(ref) != _role(pred)
            or "support" in pred
            or not _SUBDIVISIONS.isdisjoint(pred)
            or row["reference_index"] not in (None, k)
            or "group_members" in row
            or "reference_indices" in row
        ):
            return False
        if pb[k] is None:
            if (
                not _unboxed(pred)
                or k in (0, len(pb) - 1)
                or ref.get("source_category") != "paragraph"
                or _row_role(pred) != "text"
            ):
                return False
        elif (
            not b._page_box(pb[k])
            or b._unique_peer(intersections[k]) != k
            or b._unique_peer(scores[k] for scores in intersections) != k
        ):
            return False
    return True


def _touching(upper, lower):
    height = min(upper[3] - upper[1], lower[3] - lower[1])
    return abs(lower[1] - upper[3]) <= 0.05 * height


def _same_span(native, targets):
    for p, r, edge in zip(native, targets, (1, 3), strict=True):
        height = min(p[3] - p[1], r[3] - r[1])
        if abs(p[edge] - r[edge]) > 0.1 * height or not (b._inside(p, r) and b._inside(r, p)):
            return False
    return b.overlap(b._bounds(native), b._bounds(targets))[0] >= 0.9


def paragraphs(references, predictions, rb, pb, intersections, rt, output, load_print):
    pending = {
        k
        for k, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity" and row["reference_index"] is None
    }
    starts = [i for i in range(1, len(pb) - 2) if i in pending and i + 1 in pending]
    if not starts or not _ordered_scan(references, predictions, rb, pb, intersections, output):
        return
    for i in starts:
        if not all(
            output[k]["reference_index"] == k
            and output[k]["reason"]
            in {"reciprocal_iou_ge_0_5_nonoverlapping_match", "resolved_overlap_match"}
            and output[k].get("overlap_rule") in {None, "isolated_pair"}
            and intersections[k][k][0] >= 0.75
            for k in (i - 1, i + 2)
        ):
            continue
        if any(
            references[k].get("source_category") != "paragraph"
            or _row_role(predictions[k]) != "text"
            or not rt[k]
            or not output[k]["prediction_characters"]
            or not b._page_box(pb[k])
            for k in range(i - 1, i + 3)
        ):
            continue
        native, targets = pb[i : i + 2], rb[i : i + 2]
        pieces = (*native, *targets)
        if (
            not all(_ordered_rows(boxes[i - 1 : i + 3]) for boxes in (pb, rb))
            or not all(_touching(*pair) for pair in (native, targets))
            or not _same_span(native, targets)
            or min(box[2] for box in pieces) - max(box[0] for box in pieces)
            < 0.9 * max(box[2] - box[0] for box in pieces)
            or any(_rivals(boxes, (i, i + 1), pieces) for boxes in (pb, rb))
        ):
            continue
        small, large = sorted((intersections[i][i + 1][1], intersections[i + 1][i][1]))
        if small <= 0.05 and 0.2 < large < 0.5 and not load_print():
            yield i, i + 1
