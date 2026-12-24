from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.nested_blocks import _coverage, _prose, _role, _word_boxes
from carp.study.printed_splits import _PENDING


def _visual(item):
    return (
        _role(item) in {"figure", "image", "picture"}
        and b._single_box(item, visual=True)
        and not item.get("uncertain")
        and not (item.get("source_region") or {}).get("quad")
    )


def _frames(references, predictions, rb, pb, used, output):
    for j in range(len(rb) - 2):
        ids = range(j, j + 3)
        if any(
            k in used
            or not _visual(references[k])
            or references[k].get("content")
            or "support" in references[k]
            for k in ids
        ):
            continue
        top, left, right = rb[j : j + 3]
        frame = b._bounds((top, left, right))
        x, y, end, base = frame
        opening = (left[2], top[3], right[0], base)
        if not b._page_box(opening) or right[0] - left[2] < 0.4 * (end - x):
            continue
        if (
            b.overlap(top, (x, y, end, top[3]))[0] < 0.95
            or b.overlap(left, (x, top[3], left[2], base))[0] < 0.95
            or b.overlap(right, (right[0], top[3], end, base))[0] < 0.95
        ):
            continue
        art = {
            k
            for k, box in enumerate(pb)
            if b.overlap(box, frame)[1] > 0.2 and output[k]["reason"] == "nontext_target"
        }
        if len(art) > 1 or any(not _visual(predictions[k]) or b.overlap(pb[k], frame)[0] < 0.9 for k in art):
            continue
        yield set(ids), art, opening, frame


def _supported(pred, native, boxes, opening):
    if "support" not in pred:
        return True
    words = _word_boxes(pred)
    if not words:
        return False
    envelope = b._bounds(words)
    if b.overlap(envelope, native)[0] < 0.7 or b._union_area(words) < 0.3 * b._area(envelope):
        return False
    targets = boxes.copy()
    if len(boxes) > 1:
        targets[0] = (opening[0], boxes[0][1], opening[2], boxes[0][3])
    parts = [[] for _ in boxes]
    for word in words:
        owners = [k for k, box in enumerate(targets) if _coverage(word, box) >= 0.7]
        if len(owners) != 1 or not b.overlap(word, boxes[owners[0]])[1] or _coverage(word, native) < 0.8:
            return False
        parts[owners[0]].append(word)
    return all(
        part and b.overlap(b._bounds(part), box)[0] >= 0.7 for part, box in zip(parts, boxes, strict=True)
    )


def _continuation(boxes, native, opening, frame):
    first = boxes[0]
    if (
        first[2] - first[0] < 0.9 * (opening[2] - opening[0])
        or abs(first[3] - opening[3]) > 0.1 * (first[3] - first[1])
        or any(
            row[1] < frame[3]
            or not (frame[0] <= row[0] < opening[0] and opening[2] < row[2] <= frame[2])
            or row[2] - row[0] < 0.9 * (frame[2] - frame[0])
            for row in boxes[1:]
        )
        or any(not 0 <= c[1] - a[3] <= 0.2 * max(a[3] - a[1], c[3] - c[1]) for a, c in pairwise(boxes))
        or any(_coverage(box, native) < 0.95 for box in boxes)
    ):
        return None
    geometry = b._split_geometry(boxes, native, [])
    return geometry if geometry and geometry[0] >= 0.9 and geometry[1] >= 0.55 else None


def groups(references, predictions, rb, pb, intersections, rt, output, literal):
    if (
        len(rb) < 4
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for ids, art, opening, frame in _frames(references, predictions, rb, pb, used, output):
        for i, pred in enumerate(predictions):
            row = output[i]
            if (
                row["reason"] not in _PENDING
                or row["reference_index"] is not None
                or not row["prediction_characters"]
            ):
                continue
            members = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2 and j not in ids]
            if (
                not members
                or members[-1] - members[0] + 1 != len(members)
                or any(j in used or not rt[j] for j in members)
            ):
                continue
            items = [pred, *(references[j] for j in members)]
            if any(not _prose(e) or not b._single_box(e) or literal(e) for e in items):
                continue
            boxes = [rb[j] for j in members]
            pieces = [pb[i], *boxes]
            if (
                _coverage(boxes[0], opening) < 0.95
                or _rivals(pb, art | {i}, pieces)
                or _rivals(rb, ids.union(members), pieces)
                or not _supported(pred, pb[i], boxes, opening)
            ):
                continue
            if art:
                picture = predictions[next(iter(art))]
                if "support" in picture:
                    words = _word_boxes(picture)
                    if not words or any(b.overlap(w, box)[1] for w in words for box in pieces):
                        continue
            geometry = None
            if len(members) == 1:
                j = members[0]
                if (
                    not art
                    or _coverage(pb[i], opening) < 0.95
                    or _role(references[j]) not in {"section-header", "text", "paragraph"}
                    or _role(pred) not in {_role(references[j]), "text"}
                    or intersections[i][j][0] < (0.5 if "support" in pred else 0.8)
                ):
                    continue
            else:
                if any(_role(e) not in {"text", "paragraph"} for e in items):
                    continue
                geometry = _continuation(boxes, pb[i], opening, frame)
                if geometry is None:
                    continue
            used.update(members)
            yield i, members, geometry
