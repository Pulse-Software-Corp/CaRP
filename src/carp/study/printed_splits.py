import unicodedata
from itertools import chain, combinations

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _prose, _word_boxes

_PENDING = {"no_unambiguous_geometry_match", "split_merge_overlap_ambiguity"}


def _compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def owned_print(boxes, target, envelope, neighbors, glyphs):
    owners = set()
    chars = []
    for char, ink, _ in glyphs:
        if not b._inside(ink, target):
            if b._inside(ink, envelope):
                return None
            continue
        if any(b._inside(ink, other) for other in neighbors):
            return None
        hits = [k for k, box in enumerate(boxes) if b._inside(ink, box)]
        if len(hits) != 1:
            return None
        owners.add(hits[0])
        chars.append(char)
    return _compact("".join(chars)) if len(owners) == len(boxes) else None


def spacing_only(ref):
    return ref.get("source_category") == "form_field" and all(
        "".join(t.split()) == "".join((ref.get("content") or "").split()) for t in b._alternatives(ref)
    )


def _candidates(
    references, predictions, rb, pb, intersections, rt, output, *, words=False, allow_spacing=False
):
    if (
        sum(row["reason"] in _PENDING for row in output) < 2
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    roles = b._PRINTED_GROUP_ROLES | {"caption", "code"}
    for j, ref in enumerate(references):
        if (
            j in used
            or not rt[j]
            or ref.get("uncertain")
            or (not _prose(ref) if words else ref.get("source_category") not in roles)
            or (ref.get("source_region") or {}).get("quad")
            or (b._alternatives(ref) and not (allow_spacing and spacing_only(ref)))
        ):
            continue
        members = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if len(members) < 2 or members[-1] - members[0] + 1 != len(members):
            continue
        if any(
            output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or predictions[i].get("uncertain")
            or predictions[i].get("category", "").casefold() in b.NON_TEXT | {"table"}
            or (words and not _prose(predictions[i]))
            or not b._single_box(predictions[i])
            or any(k != j and pair[1] > 0.2 for k, pair in enumerate(intersections[i]))
            for i in members
        ):
            continue

        target = rb[j]
        boxes = [pb[i] for i in members]
        if any(b.overlap(a, c)[1] >= 0.5 for a, c in combinations(boxes, 2)):
            continue
        clipped = [
            (max(x, target[0]), max(y, target[1]), min(right, target[2]), min(bottom, target[3]))
            for x, y, right, bottom in boxes
        ]
        if any(b._area(clip) < 0.5 * b._area(box) for clip, box in zip(clipped, boxes, strict=True)):
            continue
        yield members, j, boxes, clipped


def groups(references, predictions, rb, pb, intersections, rt, output, glyphs, *, allow_spacing=False):
    if not glyphs:
        return
    for members, j, boxes, clipped in _candidates(
        references, predictions, rb, pb, intersections, rt, output, allow_spacing=allow_spacing
    ):
        target, envelope = rb[j], b._bounds(boxes)
        iou = b.overlap(envelope, target)[0]
        if iou < 0.5:
            continue
        others = chain(rb[:j], rb[j + 1 :], pb[: members[0]], pb[members[-1] + 1 :])
        neighbors = [n for n in others if b.overlap(n, envelope)[0] or b.overlap(n, target)[0]]
        if any(max(b.overlap(n, envelope)[1], b.overlap(n, target)[1]) > 0.2 for n in neighbors):
            continue
        if callable(glyphs):
            glyphs = glyphs()
            if not glyphs:
                return
        if owned_print(boxes, target, envelope, neighbors, glyphs) == _compact(rt[j]):
            yield members, j, iou, b._union_area(clipped) / b._area(target)


def _separate(a, b):
    return any(
        max(w[d] + w[d + 2] for w in first) < min(w[d] + w[d + 2] for w in second)
        for first, second in ((a, b), (b, a))
        for d in (0, 1)
    )


def _supported(part, parent, rivals):
    if len(part) < 2:
        return False
    tight = b._bounds(part)
    if b.overlap(tight, parent)[0] < 0.5 or b._union_area(part) < 0.3 * b._area(tight):
        return False
    for word in part:
        own = _coverage(word, parent)
        if own < 0.75 or any(own - _coverage(word, other) < 0.2 for other in rivals):
            return False
    return True


def _conflict(part, other):
    return not _separate(part, other) or any(b.overlap(x, y)[1] > 0.2 for x in part for y in other)


def _check_neighbors(predictions, pb, members, boxes, words, target, envelope):
    trimmed = []
    for i, neighbor in enumerate(pb):
        if members[0] <= i <= members[-1]:
            continue
        iou, fraction = b.overlap(neighbor, envelope)
        if not iou:
            continue
        if fraction <= 0.2 and all(b.overlap(w, neighbor)[1] <= 0.2 for w in chain.from_iterable(words)):
            continue
        pred = predictions[i]
        outside = _word_boxes(pred)
        if (
            not _prose(pred)
            or not b._single_box(pred)
            or not _supported(outside, neighbor, boxes)
            or b.overlap(b._bounds(outside), target)[0]
            or b.overlap(b._bounds(outside), envelope)[1] > 0.2
            or any(_conflict(part, outside) for part in words)
            or any(
                _coverage(w, box) - _coverage(w, neighbor) < 0.2
                for part, box in zip(words, boxes, strict=True)
                for w in part
            )
        ):
            return None
        trimmed.append(i)
    return trimmed


def word_groups(references, predictions, rb, pb, intersections, rt, output):
    for members, j, boxes, _ in _candidates(
        references, predictions, rb, pb, intersections, rt, output, words=True
    ):
        words = [_word_boxes(predictions[i]) for i in members]
        if not all(_supported(part, boxes[k], boxes[:k] + boxes[k + 1 :]) for k, part in enumerate(words)):
            continue
        target = rb[j]
        others = rb[:j] + rb[j + 1 :]
        bounds = list(map(b._bounds, words))
        if any(b.overlap(box, other)[1] > 0.2 for box in (target, *bounds) for other in others):
            continue
        geometry = b._split_geometry(bounds, target, others)
        if not geometry or any(_conflict(a, c) for a, c in combinations(words, 2)):
            continue
        if any(
            _coverage(w, target) < 0.75 or any(b.overlap(w, other)[1] > 0.2 for other in others)
            for w in chain.from_iterable(words)
        ):
            continue
        trimmed = _check_neighbors(predictions, pb, members, boxes, words, target, b._bounds(bounds))
        if trimmed is None:
            continue
        evidence = split_evidence(boxes, target, bounds, words)
        if trimmed:
            evidence["trimmed_neighbors"] = trimmed
        yield members, j, geometry, evidence


def split_evidence(boxes, target, bounds, words):
    return dict(
        original_iou=b.overlap(b._bounds(boxes), target)[0],
        original_overlap=max(b.overlap(x, y)[1] for x, y in combinations(boxes, 2)),
        trimmed_overlap=max(b.overlap(x, y)[1] for x, y in combinations(bounds, 2)),
        word_counts=list(map(len, words)),
    )
