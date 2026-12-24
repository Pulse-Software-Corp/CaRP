from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _prose, _word_boxes
from carp.study.printed_splits import _PENDING


def _children(item, text):
    groups = [(key, item[key]) for key in ("grounded_lines", "grounded_words") if key in item]
    if not groups:
        words = _word_boxes(item)
        tokens = item.get("support", {}).get("tokens") if words else None
        if (
            words
            and isinstance(tokens, (tuple, list))
            and len(tokens) == len(words)
            and all(isinstance(token, str) and token.strip() for token in tokens)
            and any(c.isalnum() for c in text)
            and [c for c in text if c.isalnum()] == [c for token in tokens for c in token if c.isalnum()]
        ):
            groups.append(("grounded_words", words))
    return groups


def _target(boxes, parent, rb):
    if (
        not isinstance(boxes, (list, tuple))
        or len(boxes) < 2
        or not all(map(b._page_box, boxes))
        or len(set(map(tuple, boxes))) != len(boxes)
        or any(_coverage(box, parent) < 0.8 for box in boxes)
    ):
        return None
    envelope = b._bounds(boxes)
    if b.overlap(envelope, parent)[0] < 0.3:
        return None
    hits = [j for j, ref in enumerate(rb) if b.overlap(envelope, ref)[0] >= 0.7]
    if len(hits) != 1:
        return None
    j = hits[0]
    if any(_coverage(box, rb[j]) < 0.75 for box in boxes):
        return None
    if any(
        b.overlap(envelope, ref)[1] > 0.2 or any(b.overlap(box, ref)[1] > 0.2 for box in boxes)
        for k, ref in enumerate(rb)
        if k != j
    ):
        return None
    return j


def pairs(references, predictions, rb, pb, intersections, rt, pt, output):
    claimed = b._claimed_references(output)
    for i, item in enumerate(predictions):
        if (
            output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or not _prose(item)
            or not b._single_box(item)
            or not b._page_box(pb[i])
        ):
            continue
        groups = _children(item, pt[i])
        if not groups or sum(f > 0.2 for _, f in intersections[i]) < 2:
            continue
        targets = {_target(boxes, pb[i], rb) for _, boxes in groups}
        if None in targets or len(targets) != 1:
            continue
        j = targets.pop()
        if (
            j in claimed
            or not rt[j]
            or not _prose(references[j])
            or not b._page_box(rb[j])
            or item.get("page") != references[j].get("page")
            or intersections[i][j][1] < 0.75
            or any(k != i and row[j][1] > 0.2 for k, row in enumerate(intersections))
        ):
            continue
        key, boxes = groups[0]
        claimed.add(j)
        yield (
            i,
            j,
            dict(
                source="native_lines" if key == "grounded_lines" else "native_words",
                boxes=boxes,
                ious=[b.overlap(box, rb[j])[0] for box in boxes],
                parent_iou=intersections[i][j][0],
                envelope_iou=b.overlap(b._bounds(boxes), rb[j])[0],
            ),
        )
