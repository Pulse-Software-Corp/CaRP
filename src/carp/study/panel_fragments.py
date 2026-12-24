from itertools import chain

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.figure_labels import _visual
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.panel_captions import _along, _panels
from carp.study.printed_splits import _PENDING


def _anchor(i, j, step, rb, panels, output):
    peer = j + step * 2
    return (
        peer in panels
        and 0 <= i + step < len(output)
        and output[i + step]["reference_index"] == peer
        and output[i + step]["correctness"] is not None
        and "reference_indices" not in output[i + step]
        and "group_members" not in output[i + step]
        and _along(rb[min(j, peer)], rb[max(j, peer)])
    )


def _location(line, panels, rb, references):
    hits = [j for j in panels if b.overlap(line, rb[j])[0] >= 0.4 and b._inside(line, rb[j])]
    if len(hits) != 1:
        return None
    j = hits[0]
    if any(
        not _visual(references[k]) or rb[k][3] > rb[j][1] or b.overlap(rb[k], line)[1] > 0.25
        for k in _rivals(rb, {j}, [line, rb[j]])
    ):
        return None
    return j


def pairs(references, predictions, rb, pb, rt, output):
    if (
        not any("line_boxes" in p for p in predictions)
        or not all(map(b._page_box, rb))
        or any(box is not None and not b._page_box(box) for box in pb)
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    evidence = [pred.get("caption_fragment") for pred in predictions]
    if any("caption_fragment" in p and not b._page_box(p["caption_fragment"]) for p in predictions):
        return
    panels = _panels(references, rb, output)
    used = b._claimed_references(output)
    output = [row.copy() for row in output]
    fragments = {}
    for i, pred in enumerate(predictions):
        if (
            not output[i]["prediction_characters"]
            or _role(pred) != "text"
            or not _prose(pred)
            or not b._single_box(pred)
            or "support" in pred
            or "line_boxes" in pred
        ):
            continue
        lines = pred["content"].splitlines()
        if not 1 <= len(lines) <= 2 or not all(line.strip() for line in lines):
            continue
        fragment = evidence[i]
        if fragment is not None:
            j = _location(fragment, panels, rb, references)
            if j is not None and rt[j]:
                fragments[i] = j, fragment
        elif pb[i] and output[i]["reason"] in _PENDING and "\n" not in pred["content"]:
            line = pb[i]
            j = _location(line, panels, rb, references)
            if (
                j is not None
                and j not in used
                and rt[j]
                and b.overlap(line, rb[j])[0] >= 0.45
                and _coverage(line, rb[j]) >= 0.85
                and min(line[3], rb[j][3]) - max(line[1], rb[j][1]) >= 0.75 * (rb[j][3] - rb[j][1])
                and abs(line[0] - rb[j][0]) <= 0.25 * (rb[j][3] - rb[j][1])
                and not _rivals(pb, {i}, [line, rb[j]])
                and not _rivals(evidence, set(), [line, rb[j]])
                and all(
                    _anchor(i, j, -n, rb, panels, output)
                    and output[i - n].get("overlap_rule") == "panel_caption"
                    for n in (1, 2)
                )
            ):
                used.add(j)
                yield i, j, line, "panel_prefix"

    for i, (j, line) in fragments.items():
        if (
            not pb[i]
            or j in used
            or not all(_anchor(i, j, s, rb, panels, output) for s in (-1, 1))
            or not (
                output[i]["reason"] in _PENDING
                or output[i]["reason"] == "reciprocal_iou_ge_0_5_nonoverlapping_match"
            )
            or b.overlap(pb[i], line)[0]
            or _rivals(pb, {i}, [rb[j], line])
            or _coverage(rb[j], line) < 0.8
        ):
            continue
        owners = [k for k, (_, ink) in fragments.items() if _coverage(ink, pb[i]) >= 0.95]
        if len(owners) != 1:
            continue
        k = owners[0]
        target, ink = fragments[k]
        if (
            pb[k] is not None
            or "bbox" in predictions[k]
            or output[k]["reason"] != "missing_or_invalid_block_box"
            or output[i]["reference_index"] not in (None, target)
            or (target in used and output[i]["reference_index"] != target)
            or rb[j][3] >= rb[target][1]
            or _coverage(ink, rb[target]) < 0.8
            or _rivals(pb, {i, k}, [rb[target], ink, pb[i]])
            or sum(_anchor(k, target, s, rb, panels, output) for s in (-3, -2, -1, 1, 2, 3)) < 2
            or _rivals(rb, {target, target + 1}, [pb[i]])
            or _rivals(evidence, {i, k}, [rb[j], rb[target], pb[i], ink, line])
        ):
            continue
        used.update((j, target))
        yield i, j, line, "panel_raw_words"
        yield k, target, ink, "panel_grounding"
