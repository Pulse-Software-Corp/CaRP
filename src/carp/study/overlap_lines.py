from dataclasses import dataclass
from itertools import chain, pairwise
from statistics import median

from carp.study import block_geometry as b
from carp.study.isolated_pairs import _evidence, _regular, _rivals
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.spatial_blocks import _SUBDIVISIONS


def _x(box):
    return (box[0] + box[2]) / 2


def _y(box):
    return (box[1] + box[3]) / 2


@dataclass(frozen=True)
class _Line:
    height: float
    slope: float
    intercept: float

    def at(self, x):
        return self.slope * x + self.intercept


def _letters(value):
    return "".join(c for c in value if c.isalnum())


def _line(item, parent, target, *, normalized=None):
    words = _evidence(item, parent)
    if not words or len(words) < 3 or not _SUBDIVISIONS.isdisjoint(item):
        return None
    text = _letters(item.get("content") or "")
    support = _letters("".join(item["support"]["tokens"]))
    if not text or not support or support not in (text, _letters(normalized or "")):
        return None
    if b.overlap(b._bounds(words), parent)[0] < 0.7:
        return None
    h = median(w[3] - w[1] for w in words)
    if any(_x(a) >= _x(z) or not -0.2 * h <= z[0] - a[2] <= 2 * h for a, z in pairwise(words)):
        return None
    left, right = words[0], words[-1]
    slope = (_y(right) - _y(left)) / (_x(right) - _x(left))
    line = _Line(h, slope, _y(left) - slope * _x(left))
    if abs(slope) > 0.15 or any(
        abs(line.at(_x(box)) - _y(box)) > 0.2 * h for box in (*words, parent, target)
    ):
        return None
    if any(
        not 0.5 * h <= word[3] - word[1] <= 1.5 * h
        or not b._inside(word, target)
        or _coverage(word, target) < 0.5
        for word in words
    ):
        return None
    return line


def _padded_line(item, native, target, normalized):
    words = _evidence(item, native)
    if not words or len(words) < 4 or any(_coverage(word, target) < 0.7 for word in words):
        return None
    tight = b._bounds(words)
    if b.overlap(tight, native)[0] < 0.65 or b.overlap(tight, target)[0] < 0.7:
        return None
    line = _line(item, tight, target, normalized=normalized)
    if line and abs(line.at(_x(native)) - _y(native)) <= 0.25 * line.height:
        return line
    return None


def _separate(a, other):
    first, p, r = a
    second, q, s = other
    if _y(p) > _y(q):
        first, second, p, q, r, s = second, first, q, p, s, r
    if (
        _y(p) >= _y(q)
        or _y(r) >= _y(s)
        or any(b.overlap(top, bottom)[0] >= 0.4 for top in (p, r) for bottom in (q, s))
    ):
        return False
    left, _, right, _ = b._bounds((p, q, r, s))
    gap = 0.7 * max(first.height, second.height)
    shift = (_y(s) - second.at(_x(s))) - (_y(r) - first.at(_x(r)))
    return all(second.at(x) - first.at(x) + min(0, shift) >= gap for x in (left, right))


def _children(item):
    for key in ("support", "item_boxes", "grounded_words", "grounded_lines", "line_boxes"):
        if key not in item:
            continue
        boxes = item[key]
        if key == "support":
            boxes = boxes.get("boxes") if isinstance(boxes, dict) else None
        if not isinstance(boxes, (list, tuple)) or not boxes:
            yield None
            continue
        for box in boxes:
            if key == "line_boxes" and isinstance(box, (tuple, list)) and len(box) == 3:
                box = box[2]
            yield box
    if "caption_fragment" in item:
        yield item["caption_fragment"]


def _rival_rows(predictions, pb, i, pair):
    rivals = {k for k, *_ in _rivals(predictions, pb, i, pair)}
    for k, item in enumerate(predictions):
        if k == i or k in rivals:
            continue
        touches = any(b.overlap(pb[k], target)[0] for target in pair)
        if touches and "support" in item and _evidence(item, pb[k]) is None:
            rivals.add(k)
            continue
        for child in _children(item):
            if not b._page_box(child):
                if touches:
                    rivals.add(k)
                continue
            if any(b.overlap(child, target)[1] > 0.2 for target in pair):
                rivals.add(k)
                break
    return rivals


def pairs(references, predictions, rb, pb, intersections, rt, output, *, padded_text=None):
    minimum = 0.6 if padded_text is not None else 0.7
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity"
        and row["reference_index"] is None
        and row["best_iou"] >= minimum
        and "support" in predictions[i]
    ]
    if not pending or not all(map(b._page_box, chain(rb, pb))):
        return
    if len({e.get("page") for e in chain(references, predictions)}) > 1:
        return
    claimed = b._claimed_references(output)
    by_pred, by_ref = {}, {}
    for i, item in enumerate(predictions):
        j = b._unique_peer(intersections[i])
        if (
            j is None
            or not rt[j]
            or intersections[i][j][0] < 0.6
            or b._unique_peer(row[j] for row in intersections) != i
            or not all(_regular(e) and _prose(e) and _role(e) != "caption" for e in (item, references[j]))
        ):
            continue
        row = output[i]
        if (j in claimed or row["reference_index"] is not None) and (
            row["reference_index"] != j or "reference_indices" in row or "group_members" in row
        ):
            continue
        if padded_text is None:
            line = _line(item, pb[i], rb[j])
        else:
            line = _padded_line(item, pb[i], rb[j], padded_text[i])
        if line:
            by_pred[i] = by_ref[j] = (line, pb[i], rb[j])
    for i in pending:
        if i not in by_pred:
            continue
        j = b._unique_peer(intersections[i])
        if j in claimed:
            continue
        pair = pb[i], rb[j]
        neighbors = [by_pred.get(k) for k in _rival_rows(predictions, pb, i, pair)]
        neighbors.extend(by_ref.get(k) for k, *_ in _rivals(references, rb, j, pair))
        if neighbors and all(other and _separate(by_pred[i], other) for other in neighbors):
            yield i, j
