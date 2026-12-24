from itertools import chain

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.printed_splits import _PENDING


def _clear(boxes, members, targets):
    return not any(
        b.overlap(box, target)[1] > 0.2
        for k, box in enumerate(boxes)
        if k not in members
        for target in targets
    )


def _linked(i, j, output, intersections):
    if not 0 <= i < len(output) or not 0 <= j < len(intersections[i]):
        return False
    row = output[i]
    return (
        row["reference_index"] == j
        and "reference_indices" not in row
        and "group_members" not in row
        and intersections[i][j][0] >= 0.7
        and b._unique_peer(intersections[i]) == j
        and b._unique_peer([line[j] for line in intersections]) == i
    )


def _title(i, j, references, predictions, rb, pb, output):
    if (
        _role(references[j]) not in {"title", "section-header"}
        or _role(predictions[i]) not in {"title", "section-header"}
        or output[i - 1]["reason"] != "nontext_target"
        or b.overlap(pb[i - 1], rb[j - 1])[0] < 0.85
        or any(
            _role(item) not in {"picture", "image", "figure"}
            or not b._single_box(item, visual=True)
            or item.get("uncertain")
            or (item.get("source_region") or {}).get("quad")
            for item in (references[j - 1], predictions[i - 1])
        )
    ):
        return False
    for fig in (pb[i - 1], rb[j - 1]):
        for title in (pb[i], rb[j]):
            height = title[3] - title[1]
            if not (
                fig[3] - fig[1] >= 2 * height
                and 0 < fig[3] - title[1] <= 0.4 * height
                and min(fig[2], title[2]) - max(fig[0], title[0]) >= 0.8 * (title[2] - title[0])
            ):
                return False
    return True


def groups(references, predictions, rb, pb, intersections, rt, output):
    if (
        not any(r["reason"] in _PENDING for r in output)
        or not all(map(b._page_box, rb))
        or any(
            not b._page_box(box) and (box is not None or p.get("bbox"))
            for box, p in zip(pb, predictions, strict=True)
        )
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in range(1, len(pb) - 1):
        if output[i]["reason"] not in _PENDING:
            continue
        split = output[i + 1]["reason"] in _PENDING
        end = i + 1 if split else i
        if end + 1 >= len(pb):
            continue
        after = output[end + 1]["reference_index"]
        if not after or after < 2 or not _linked(end + 1, after, output, intersections):
            continue
        j = after - 1
        members = list(range(i, end + 1))
        if (
            j in used
            or not rt[j]
            or not _prose(references[j])
            or not b._single_box(references[j])
            or any(
                not output[k]["prediction_characters"]
                or not _prose(predictions[k])
                or not b._single_box(predictions[k])
                for k in members
            )
        ):
            continue
        target = rb[j]
        parts = pb[i : end + 1]
        envelope = b._bounds(parts)
        iou = b.overlap(envelope, target)[0]
        if iou < 0.65 or not b._inside(envelope, target) or not b._inside(target, envelope):
            continue
        if any(
            x[1] <= max(target[1], envelope[1]) or min(x[2], target[2]) <= max(x[0], target[0])
            for x in (pb[end + 1], rb[after])
        ):
            continue
        targets = [target, envelope, *parts]
        if split:
            if (
                not _linked(i - 1, j - 1, output, intersections)
                or any("support" in predictions[k] for k in members)
                or _role(references[j]) != "text"
                or any(_role(predictions[k]) != "text" for k in members)
                or not (parts[0][1] < parts[1][1] < parts[0][3] < parts[1][3])
                or b.overlap(*parts)[1] > 0.35
                or iou < 0.75
                or any(_coverage(part, target) < 0.75 or b.overlap(part, target)[0] < 0.35 for part in parts)
                or not _clear(rb, {j}, targets)
                or not _clear(pb, members, targets)
            ):
                continue
            x, y, r, d = target
            clipped = [(max(x, a), max(y, t), min(r, c), min(d, h)) for a, t, c, h in parts]
            coverage = b._union_area(clipped) / b._area(target)
            if coverage >= 0.9:
                used.add(j)
                yield members, j, (iou, coverage)
            continue
        if b._unique_peer(intersections[i]) != j or b._unique_peer([row[j] for row in intersections]) != i:
            continue
        if _title(i, j, references, predictions, rb, pb, output):
            if not _clear(pb, {i - 1, i}, targets) or not _clear(rb, {j - 1, j}, targets):
                continue
        elif (
            i < 2
            or j < 2
            or iou < 0.85
            or predictions[i - 1].get("bbox") is not None
            or output[i - 1]["reason"] != "missing_or_invalid_block_box"
            or not _linked(i - 2, j - 2, output, intersections)
            or j - 1 in used
            or not _prose(references[j - 1])
            or not _prose(predictions[i - 1])
            or not (rb[j - 1][1] < target[1] < rb[j - 1][3] < (target[1] + target[3]) / 2)
            or not _clear(pb, {i}, targets)
            or not _clear(rb, {j - 1, j}, targets)
        ):
            continue
        used.add(j)
        yield members, j, None
