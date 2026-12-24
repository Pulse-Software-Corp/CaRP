from collections import Counter
from itertools import chain
from statistics import median

from carp.study import block_geometry as b
from carp.study import word_positions as pdf
from carp.study.isolated_pairs import _evidence, _regular
from carp.study.nested_blocks import _prose, _role, _words
from carp.study.overlap_lines import _letters
from carp.study.printed_splits import _PENDING
from carp.study.spatial_blocks import _SUBDIVISIONS


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _anchors(words, glyphs):
    parts = [pdf._visible(g[0]) for g in glyphs]
    stream = "".join(parts)
    chars = [g for g, part in zip(glyphs, parts, strict=True) for _ in part]
    counts = Counter(token for _, token, _ in words)
    for i, token, box in words:
        if counts[token] != 1 or sum(c.isalpha() for c in token) < 5 or min(box) == 0 or max(box) == 1:
            continue
        start = stream.find(token)
        if start < 0 or stream.find(token, start + 1) >= 0:
            continue
        end = start + len(token)
        if (start and pdf._touch(chars[start - 1], chars[start])) or (
            end < len(chars) and pdf._touch(chars[end - 1], chars[end])
        ):
            continue
        if ink := pdf._word(chars[start:end]):
            yield i, box, ink


def _fit(anchors):
    if len(anchors) < 30 or len({i for i, _, _ in anchors}) < 8:
        return None
    left, top, right, bottom = b._bounds([ink for _, _, ink in anchors])
    if right - left < 0.4 or bottom - top < 0.5:
        return None
    ratios = [[], []]
    for _, box, ink in anchors:
        for axis, (x, y) in enumerate(zip(_center(box), _center(ink), strict=True)):
            ratios[axis].append(y / x)
    scale = median(ratios[0] + ratios[1])
    if not 0.75 <= scale <= 1.25 or abs(1 - scale) < 0.05:
        return None
    if any(abs(median(series) - scale) > 0.005 for series in ratios):
        return None
    for _, box, ink in anchors:
        scaled = [coord * scale for coord in box]
        iou, share = b.overlap(scaled, ink)
        if b.overlap(box, ink)[1] >= 0.5 or iou < 0.4 or share < 0.7 or not b._inside(scaled, ink):
            return None
    return scale


def _owned(words, scale, rb, members):
    order = []
    for word in words:
        box = [n * scale for n in word]
        owners = [j for j, ref in enumerate(rb) if b._inside(box, ref)]
        if len(owners) != 1:
            return False
        if not order or owners[0] != order[-1]:
            order.append(owners[0])
    return order == members


def groups(references, predictions, rb, pb, output, rt, load_print):
    if (
        len(predictions) < 8
        or any(row["reference_index"] is not None for row in output)
        or not rb
        or not all(map(b._page_box, rb))
        or len({item.get("page") for item in chain(references, predictions)}) != 1
    ):
        return
    words = []
    located = {}
    for i, (item, box) in enumerate(zip(predictions, pb, strict=True)):
        if not _regular(item) or not _prose(item) or not _SUBDIVISIONS.isdisjoint(item):
            return
        if box is None:
            if _role(item) not in {"page-header", "page-footer"} or "support" in item:
                return
            continue
        text = _letters(item.get("content") or "")
        if (
            output[i]["reason"] not in _PENDING
            or not text
            or not output[i]["prediction_characters"]
            or not b._page_box(box)
            or not _evidence(item, box)
            or not _words(item, box)
            or _letters("".join(item["support"]["tokens"])) != text
        ):
            return
        support = item["support"]
        located[i] = box
        words.extend(
            (i, pdf._visible(token), rect)
            for token, rect in zip(support["tokens"], support["boxes"], strict=True)
        )
    if len(located) < 8 or len(words) < 30 or not (glyphs := load_print()):
        return
    anchors = list(_anchors(words, glyphs))
    if not (scale := _fit(anchors)):
        return
    adjusted = {i: [n * scale for n in box] for i, box in located.items()}
    if not all(map(b._page_box, adjusted.values())):
        return
    matches = []
    for i, box in adjusted.items():
        members = [j for j, ref in enumerate(rb) if b.overlap(box, ref)[1] > 0.2]
        if (
            not members
            or not _owned(predictions[i]["support"]["boxes"], scale, rb, members)
            or members[-1] - members[0] + 1 != len(members)
            or any(not rt[j] or not _prose(references[j]) or not _regular(references[j]) for j in members)
        ):
            return
        others = [a for k, a in adjusted.items() if k != i] + [
            a for k, a in enumerate(rb) if k not in members
        ]
        boxes = [rb[j] for j in members]
        if any(b.overlap(other, part)[1] > 0.2 for part in [box, *boxes] for other in others):
            return
        geometry = (
            (b.overlap(box, boxes[0])[0], None) if len(boxes) == 1 else b._split_geometry(boxes, box, others)
        )
        if not geometry or geometry[0] < 0.7:
            return
        proof = dict(
            scale=scale,
            anchors=len(anchors),
            box=box,
            iou=geometry[0],
            native_iou=b.overlap(pb[i], b._bounds(boxes))[0],
        )
        matches.append((i, members, geometry, proof))
    yield from matches
