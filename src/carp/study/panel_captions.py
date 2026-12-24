from itertools import chain

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.figure_labels import _visual
from carp.study.nested_blocks import _coverage, _prose, _role, _word_boxes
from carp.study.printed_splits import _PENDING


def _panel(caption, figure):
    height = caption[3] - caption[1]
    width = caption[2] - caption[0]
    return (
        0 <= figure[1] - caption[3] <= height
        and figure[3] - figure[1] >= 3 * height
        and min(caption[2], figure[2]) - max(caption[0], figure[0]) >= 0.8 * max(width, figure[2] - figure[0])
    )


def _panels(references, rb, output):
    used = b._claimed_references(output)
    return {
        j
        for j, ref in enumerate(references[:-1])
        if _role(ref) == "caption"
        and _prose(ref)
        and b._single_box(ref)
        and j + 1 not in used
        and _visual(references[j + 1])
        and _panel(rb[j], rb[j + 1])
    }


def _anchors(panels, predictions, output):
    return {
        k: row["reference_index"]
        for k, row in enumerate(output)
        if row["reference_index"] in panels
        and (
            row.get("overlap_rule") == "nested_caption"
            or row["reason"] == "reciprocal_iou_ge_0_5_nonoverlapping_match"
        )
        and _prose(predictions[k])
        and b._single_box(predictions[k])
    }


def _along(left, right):
    shared = min(left[3], right[3]) - max(left[1], right[1])
    return left[2] <= right[0] + 0.02 * (left[2] - left[0]) and shared >= 0.5 * max(
        left[3] - left[1], right[3] - right[1]
    )


def _neighbors(i, j, anchors, rb, pb):
    return {
        k: m
        for k, m in anchors.items()
        if (k < i and m < j and _along(pb[k], pb[i]) and _along(rb[m], rb[j]))
        or (k > i and m > j and _along(pb[i], pb[k]) and _along(rb[j], rb[m]))
    }


def _backdrop(i, j, neighbors, predictions, rb, pb, output):
    rivals = _rivals(pb, {i}, [rb[j], pb[i]])
    if len(rivals) != 1:
        return None
    k = rivals.pop()
    if (
        output[k]["reason"] == "nontext_target"
        and _visual(predictions[k])
        and all(
            _coverage(box, pb[k]) >= 0.95
            for n, m in {**neighbors, i: j}.items()
            for box in (pb[n], rb[m], rb[m + 1])
        )
    ):
        return k


def _separate_words(i, j, neighbors, words, predictions, rb, pb):
    if _rivals(pb, {i}, [rb[j], pb[i], b._bounds(words)]):
        return False
    for k in _rivals(pb, {i}, words):
        other = _word_boxes(predictions[k])
        if (
            k not in neighbors
            or len(other) < 3
            or any(min(_coverage(w, pb[k]), _coverage(w, rb[neighbors[k]])) < 0.8 for w in other)
            or _rivals(other, set(), words)
        ):
            return False
    return True


def _word_line(words, parent, caption):
    line = b._bounds(words)
    if (
        min(line[2], caption[2]) - max(line[0], caption[0]) < 0.9 * (caption[2] - caption[0])
        or b.overlap(line, parent)[0] < 0.55
        or any(
            w[3] - w[1] < 0.6 * (line[3] - line[1])
            or _coverage(w, parent) < 0.8
            or _coverage(w, caption) < 0.6
            or not b._inside(w, caption)
            for w in words
        )
        or b._union_area(words) < max(0.5 * b._area(line), 0.8 * sum(map(b._area, words)))
    ):
        return None
    return line


def _word_pairs(references, predictions, rb, pb, intersections, rt, output):
    panels = _panels(references, rb, output)
    if len(panels) < 3:
        return
    anchors = _anchors(panels, predictions, output)
    used = b._claimed_references(output)
    for i, pred in enumerate(predictions):
        if (
            output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or _role(pred) not in {"text", "paragraph", "caption"}
            or not _prose(pred)
            or not b._single_box(pred)
            or "line_boxes" in pred
        ):
            continue
        hits = [j for j, (iou, _) in enumerate(intersections[i]) if iou >= 0.45]
        if len(hits) != 1 or (j := hits[0]) not in panels or j in used or not rt[j]:
            continue
        neighbors = _neighbors(i, j, anchors, rb, pb)
        words = _word_boxes(pred)
        if len(neighbors) < 2 or len(words) < 3:
            continue
        line = _word_line(words, pb[i], rb[j])
        if line is None:
            continue
        rivals = _rivals(rb, {j}, [rb[j], pb[i], line, *words])
        if rivals == {j + 1}:
            k = _backdrop(i, j, neighbors, predictions, rb, pb, output)
            if k is None or b.overlap(line, pb[i])[0] < 0.8 or _rivals(pb, {i, k}, words):
                continue
            rule = "panel_edge"
        elif (
            rivals
            and intersections[i][j][0] >= 0.5
            and b.overlap(line, rb[j])[0] >= 0.8
            and all(_coverage(w, rb[j]) >= 0.8 for w in words)
            and all(
                rb[m][3] <= min(line[1], rb[j][1])
                and not references[m].get("uncertain")
                and b._single_box(references[m])
                and not (references[m].get("source_region") or {}).get("quad")
                and (_visual(references[m]) or references[m].get("source_category") == "signature")
                for m in rivals
            )
            and i + 1 < len(pb)
            and _visual(predictions[i + 1])
            and _panel(pb[i], pb[i + 1])
            and intersections[i + 1][j + 1][0] >= 0.8
            and b._unique_peer(intersections[i + 1]) == j + 1
            and b._unique_peer([row[j + 1] for row in intersections]) == i + 1
            and _separate_words(i, j, neighbors, words, predictions, rb, pb)
        ):
            rule = "panel_words"
        else:
            continue
        used.add(j)
        yield i, j, line, rule


def figure_text(references, predictions, rb, pb, intersections, output):
    if (
        not all(map(b._page_box, chain(rb, pb)))
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    panels = _panels(references, rb, output)
    if len(panels) < 3:
        return
    anchors = _anchors(panels, predictions, output)
    for i, row in enumerate(output):
        j = row["reference_index"]
        if j not in panels or (i not in anchors and row.get("overlap_rule") != "panel_edge"):
            continue
        neighbors = _neighbors(i, j, anchors, rb, pb)
        if len(neighbors) < 2 or (k := _backdrop(i, j, neighbors, predictions, rb, pb, output)) is None:
            continue
        figure = rb[j + 1]
        labels = _rivals(pb, {i, k}, [figure])
        if len(labels) != 1:
            continue
        n = labels.pop()
        words = _word_boxes(predictions[n])
        if (
            output[n]["reason"] in _PENDING
            and output[n]["prediction_characters"]
            and _role(predictions[n]) == "text"
            and _prose(predictions[n])
            and b._single_box(predictions[n])
            and _coverage(pb[n], pb[k]) >= 0.95
            and _coverage(pb[n], figure) >= 0.9
            and intersections[n][j + 1][0] <= 0.2
            and len(words) >= 2
            and b.overlap(b._bounds(words), pb[n])[0] >= 0.75
            and all(_coverage(w, figure) >= 0.95 and _coverage(w, pb[n]) >= 0.95 for w in words)
            and not _rivals(rb, {j + 1}, [figure, pb[n], *words])
            and not _rivals(pb, {k, n}, [pb[n], *words])
        ):
            yield n


def _caption_line(prediction, parent, figure):
    text = prediction.get("content") or ""
    first, _, label = text.partition("\n")
    lines = prediction.get("line_boxes")
    if not first.strip() or not label.strip() or "\n" in label or not isinstance(lines, list) or not lines:
        return None
    previous = 0
    for n, part in enumerate(lines):
        if not isinstance(part, (list, tuple)) or len(part) != 3:
            return None
        start, end, box = part
        if (
            type(start) is not int
            or type(end) is not int
            or not previous <= start < end <= len(text)
            or not text[start:end].strip()
            or not b._page_box(box)
            or _coverage(box, parent) < 0.8
            or _coverage(parent, box) >= 0.9
        ):
            return None
        if n == 0:
            if end > len(first) or end - start < 0.6 * len(first) or any(c.isalnum() for c in first[end:]):
                return None
        elif start <= len(first) or _coverage(box, figure) < 0.9 or box[1] < lines[0][2][3]:
            return None
        previous = end
    return lines[0][2]


def _bracketed(line, caption, anchors, rb):
    height = line[3] - line[1]
    width = caption[2] - caption[0]
    if (
        _coverage(caption, line) < 0.95
        or line[2] - line[0] > 1.1 * width
        or height > 2 * (caption[3] - caption[1])
    ):
        return False
    sides = set()
    for j, other in anchors:
        ref = rb[j]
        if max(abs(line[k] - other[k]) for k in (1, 3)) > 0.05 * height or min(ref[3], caption[3]) - max(
            ref[1], caption[1]
        ) < 0.5 * (caption[3] - caption[1]):
            continue
        if ref[2] <= caption[0] and other[2] <= line[0] + 0.02 * width:
            sides.add("left")
        if ref[0] >= caption[2] and other[0] >= line[2] - 0.02 * width:
            sides.add("right")
    return len(sides) == 2


def pairs(references, predictions, rb, pb, intersections, rt, output, *, word_panels=False):
    if (
        not all(map(b._page_box, rb))
        or any(box is not None and not b._page_box(box) for box in pb)
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    if word_panels and all(pb) and any("support" in p for p in predictions):
        yield from _word_pairs(references, predictions, rb, pb, intersections, rt, output)
    if not any("line_boxes" in p for p in predictions):
        return
    used = b._claimed_references(output)
    anchors, pending = [], []
    for i, pred in enumerate(predictions):
        if (
            output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or not _prose(pred)
            or _role(pred) not in {"text", "paragraph", "caption"}
            or not b._single_box(pred)
            or "support" in pred
            or not pb[i]
        ):
            continue
        hits = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2]
        if len(hits) != 2 or hits[1] != hits[0] + 1 or used.intersection(hits):
            continue
        j, k = hits
        ref, art = references[j], references[k]
        caption, figure = rb[j], rb[k]
        if (
            not rt[j]
            or _role(ref) != "caption"
            or not _prose(ref)
            or not b._single_box(ref)
            or _role(art) not in {"figure", "picture", "image"}
            or art.get("uncertain")
            or (art.get("source_region") or {}).get("quad")
            or not b._single_box(art, visual=True)
            or not _panel(caption, figure)
            or _coverage(caption, pb[i]) < 0.8
        ):
            continue
        multiline = "\n" in pred["content"]
        line = _caption_line(pred, pb[i], figure) if multiline else pb[i]
        if (
            not line
            or not b._inside(line, caption)
            or (multiline and _coverage(pb[i], figure) < 0.5)
            or (multiline and _coverage(pb[i], b._bounds((caption, figure))) < 0.8)
            or (not multiline and intersections[i][j][0] < 0.5)
            or _rivals(pb, {i}, [line, caption, pb[i]])
        ):
            continue
        rivals = _rivals(rb, hits, [line, caption])
        if multiline and b.overlap(line, caption)[0] >= 0.5 and not rivals:
            anchors.append((j, line))
            used.add(j)
            yield i, j, line, "panel_caption"
        elif all(
            _role(references[n]) == "figure"
            and rb[n][3] <= caption[1]
            and b.overlap(rb[n], line)[1] <= 0.25
            and not references[n].get("uncertain")
            and b._single_box(references[n], visual=True)
            for n in rivals
        ):
            pending.append((i, j, line))

    for i, j, line in pending:
        if j not in used and _bracketed(line, rb[j], anchors, rb):
            used.add(j)
            yield i, j, line, "panel_row"
