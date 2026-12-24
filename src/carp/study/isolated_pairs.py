from itertools import chain

from carp.study import block_geometry as b
from carp.study import spatial_blocks
from carp.study.nested_blocks import _prose, _role, _word_boxes


def _regular(item):
    return (
        not item.get("uncertain")
        and not (item.get("source_region") or {}).get("quad")
        and b._single_box(item)
    )


def _evidence(item, box):
    if "support" not in item:
        return ()
    words = _word_boxes(item)
    if not words:
        return None
    tokens = item["support"].get("tokens")
    if (
        not isinstance(tokens, (list, tuple))
        or len(tokens) != len(words)
        or any(not isinstance(token, str) or not token.strip() for token in tokens)
    ):
        return None
    if any(not b._inside(word, box) for word in words):
        return None
    return words


def _separate(box, pair):
    return all(not b._inside(box, target) and not b._inside(target, box) for target in pair)


def _rivals(items, boxes, index, pair):
    for k, (item, box) in enumerate(zip(items, boxes, strict=True)):
        if k == index or box is None:
            continue
        scores = [b.overlap(box, target) for target in pair]
        if any(share > 0.2 for _, share in scores):
            yield k, item, box, max(iou for iou, _ in scores)


def _visual(item, box, pair, items, boxes, annotated):
    if all(b._area(box) >= 4 * b._area(target) for target in pair):
        return annotated and b._single_box(item, visual=True)
    if any(b.overlap(box, target)[1] <= 0.2 for target in pair):
        return False
    if _separate(box, pair):
        return True
    if not annotated or not b._single_box(item, visual=True):
        return False
    matches = [k for k, other in enumerate(boxes) if b.overlap(box, other)[0] >= 0.5]
    return (
        len(matches) == 1
        and _regular(items[matches[0]])
        and b._single_box(items[matches[0]], visual=True)
        and b.overlap(box, boxes[matches[0]])[0] >= 0.75
    )


def _neighbor(row):
    owners = [k for k, (iou, _) in enumerate(row) if iou >= 0.35]
    return owners[0] if len(owners) == 1 else None


def _padded_neighbor(k, j, pair, references, rb, intersections):
    target = b._unique_peer(intersections[k])
    return (
        target is not None
        and target != j
        and _regular(references[target])
        and _role(references[target]) not in b.NON_TEXT
        and _separate(rb[target], pair)
        and b._unique_peer(row[target] for row in intersections) == k
    )


def _grounded_rival(item, box, target, native_parts):
    if spatial_blocks._SUBDIVISIONS.isdisjoint(item):
        return False
    if "support" in item:
        support = item["support"]
        if isinstance(support, dict) and support.get("source") == "item_parts":
            source = {key: value for key, value in item.items() if key != "item_boxes"}
            segments = native_parts(source)
            if not segments or segments != native_parts(item):
                return True
        else:
            words = _evidence(item, box)
            if not words or any(b._inside(word, target) for word in words):
                return True
    grounding = {key: item[key] for key in spatial_blocks._SUBDIVISIONS if key in item}
    parts = spatial_blocks._local_parts(grounding, native_parts, box, box)
    return not parts or any(b._inside(child, target) for child in parts[2:])


def _clear(i, j, references, predictions, rb, pb, intersections, native_parts):
    pair = pb[i], rb[j]
    candidate = predictions[i]
    if not spatial_blocks._SUBDIVISIONS.isdisjoint(candidate):
        if not spatial_blocks._local_parts(candidate, native_parts, *pair):
            return False
    words = _evidence(candidate, pb[i])
    if words is None or any(not b._inside(word, rb[j]) for word in words):
        return False
    for predicted, rivals in (
        (False, _rivals(references, rb, j, pair)),
        (True, _rivals(predictions, pb, i, pair)),
    ):
        for k, item, box, iou in rivals:
            if iou > 0.2 or (predicted and _grounded_rival(item, box, rb[j], native_parts)):
                return False
            if predicted and not b._single_box(item):
                parts = native_parts(item)
                if parts and all(b.overlap(part, target)[1] <= 0.05 for part in parts for target in pair):
                    continue
                return False
            if not _regular(item):
                return False
            if _role(item) in b.NON_TEXT:
                others, boxes = (references, rb) if predicted else (predictions, pb)
                if _visual(item, box, pair, others, boxes, references[j].get("source_category")):
                    continue
                return False
            if _role(item) == _role(references[j]) == "table":
                return False
            peer = k if predicted else _neighbor(row[k] for row in intersections)
            if peer is None or peer == i:
                return False
            if not predicted and (
                _neighbor(intersections[peer]) != k
                or not _regular(predictions[peer])
                or _role(predictions[peer]) in b.NON_TEXT
                or _grounded_rival(predictions[peer], pb[peer], rb[j], native_parts)
            ):
                return False
            evidence = _evidence(predictions[peer], pb[peer])
            if evidence is None or bool(evidence) != bool(words):
                return False
            if any(b._inside(word, rb[j]) for word in evidence):
                return False
            if not predicted and any(b._inside(word, box) for word in words):
                return False
            if (
                predicted
                and evidence
                and all(b.overlap(word, target)[1] <= 0.2 for word in evidence for target in pair)
            ):
                continue
            if not _separate(box, pair) and not (
                predicted and _padded_neighbor(k, j, pair, references, rb, intersections)
            ):
                return False
    return True


def pairs(references, predictions, rb, pb, intersections, rt, output, native_parts):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity"
        and row["reference_index"] is None
        and row["best_iou"] >= 0.75
    ]
    if not pending or len({e.get("page") for e in chain(references, predictions)}) > 1:
        return
    claimed = b._claimed_references(output)
    for i in pending:
        j = b._unique_peer(intersections[i])
        if j is None or j in claimed or not rt[j]:
            continue
        ref, pred = references[j], predictions[i]
        if not (_regular(ref) and _regular(pred) and b._page_box(rb[j]) and b._page_box(pb[i])):
            continue
        if _role(ref) != "table" or _role(pred) != "table":
            if not _prose(ref) or not _prose(pred) or _role(ref) == "caption":
                continue
            if _role(pred) == "caption" and (
                ref.get("source_category") != "paragraph" or not _word_boxes(pred)
            ):
                continue
        if _clear(i, j, references, predictions, rb, pb, intersections, native_parts):
            claimed.add(j)
            yield i, j
