from itertools import chain, pairwise

from carp.scoring.pulse.text.tokens import EMPTY, TICKED
from carp.study import block_geometry as b
from carp.study.isolated_groups import _consistent_words
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.printed_splits import _PENDING, _compact


def _layout(boxes, target, lead):
    width = target[2] - target[0]
    if any(abs(box[0] - target[0]) > 0.03 * width for box in boxes):
        return False
    if any(abs(box[2] - target[2]) > 0.03 * width for box in boxes[lead:]):
        return False
    if any(not 0 < c[1] - a[3] <= max(a[3] - a[1], c[3] - c[1]) for a, c in pairwise(boxes)):
        return False
    return all(_coverage(box, target) >= 0.9 for box in boxes[:-1]) and (
        0.5 <= _coverage(boxes[-1], target) < 0.8 and target[3] < boxes[-1][3]
    )


def _two_lines(first, last):
    return (
        bool(first and last)
        and max(f[1] for f in first) < min(f[3] for f in first)
        and max(f[3] for f in first) <= min(f[1] for f in last)
        and max(f[1] for f in last) < min(f[3] for f in last)
    )


def _printed(boxes, target, labels, glyphs):
    envelope = b._bounds(boxes)
    printed = [[] for _ in boxes]
    first, last = [], []
    for char, ink, font in glyphs:
        if not b._inside(ink, envelope) and not b._inside(ink, target):
            continue
        owner = next((k for k, box in enumerate(boxes) if b._inside(ink, box)), None)
        if owner is None or not b._inside(font, boxes[owner]):
            return False
        printed[owner].append(char)
        inside = b._inside(ink, target)
        if inside != b._inside(font, target):
            return False
        if not inside:
            if owner != len(boxes) - 1 or font[1] < target[3]:
                return False
            last.append(font)
        elif last:
            return False
        elif owner == len(boxes) - 1:
            first.append(font)
    return _two_lines(first, last) and all(
        _compact("".join(chars)) == _compact(label) for chars, label in zip(printed, labels, strict=True)
    )


def groups(references, predictions, rb, pb, intersections, rt, output, load_print):
    if (
        sum(r.get("source_category") == "checkbox" for r in references) < 3
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e.get("page") for e in chain(references, predictions)}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i, pred in enumerate(predictions):
        if (
            output[i]["reason"] not in _PENDING
            or not _prose(pred)
            or _role(pred) not in {"text", "paragraph", "list-item"}
            or not b._single_box(pred)
            or not _consistent_words(predictions, pb, [i])
        ):
            continue
        members = [j for j, (iou, _) in enumerate(intersections[i]) if iou]
        if len(members) < 3 or members[-1] - members[0] + 1 != len(members) or used.intersection(members):
            continue
        refs = [references[j] for j in members]
        lead = int(refs[0].get("source_category") in {"paragraph", "section_header"})
        if len(refs) - lead < 3 or any(
            ref.get("uncertain")
            or (ref.get("source_region") or {}).get("quad")
            or b._alternatives(ref)
            or not b._single_box(ref)
            or _role(ref) not in {"text", "paragraph", "list-item", "section-header"}
            or (k >= lead and ref.get("source_category") != "checkbox")
            for k, ref in enumerate(refs)
        ):
            continue
        boxes = [rb[j] for j in members]
        target = pb[i]
        envelope = b._bounds(boxes)
        iou = b.overlap(envelope, target)[0]
        if iou < 0.9 or not _layout(boxes, target, lead):
            continue
        others = chain(rb[: members[0]], rb[members[-1] + 1 :], pb[:i], pb[i + 1 :])
        if any(b.overlap(envelope, box)[0] or b.overlap(target, box)[0] for box in others):
            continue
        labels = [rt[j].replace(EMPTY, "").replace(TICKED, "") for j in members]
        if any(not any(c.isalnum() for c in label) for label in labels):
            continue
        glyphs = load_print()
        if not glyphs or not _printed(boxes, target, labels, glyphs):
            continue
        coverage = sum(_coverage(box, target) * b._area(box) for box in boxes) / b._area(target)
        if coverage >= 0.3:
            used.update(members)
            yield i, members, (iou, coverage)
