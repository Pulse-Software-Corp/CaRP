from itertools import chain, product

from carp.study import block_geometry as b
from carp.study.anchored_splits import _plain
from carp.study.distinct_blocks import _margins
from carp.study.nested_blocks import _role


def _aligned(native, target):
    height = min(native[3] - native[1], target[3] - target[1])
    return (
        abs(native[1] + native[3] - target[1] - target[3]) <= 0.2 * height
        and b._inside(native, target)
        and b._inside(target, native)
    )


def _peer(i, j, predictions, references, pb, rb, intersections, rt, output):
    return (
        output[i]["reason"] == "split_merge_overlap_ambiguity"
        and output[i]["reference_index"] is None
        and output[i]["prediction_characters"]
        and rt[j]
        and _plain(predictions[i])
        and _plain(references[j])
        and not b._alternatives(references[j])
        and intersections[i][j][0] >= 0.55
        and _aligned(pb[i], rb[j])
        and all(k == j or pair[0] <= 0.15 for k, pair in enumerate(intersections[i]))
        and all(k == i or row[j][0] <= 0.15 for k, row in enumerate(intersections))
    )


def _clear(i, j, predictions, references, pb, rb, output):
    for k, other in enumerate(rb):
        if k == j or k == j + 1:
            continue
        if max(b.overlap(other, rb[n])[1] for n in (j, j + 1)) > 0.2:
            return False
        if max(b.overlap(other, pb[n])[1] for n in (i, i + 1)) <= 0.2:
            continue
        if not (
            k == j + 2
            and rb[j + 1][3] <= other[1]
            and _role(references[k]) in {"section-header", "caption"}
            and any(
                row.get("overlap_rule") == "table_parts" and row.get("reference_indices") == [k, k + 1]
                for row in output
            )
        ):
            return False
    for k, other in enumerate(pb):
        if k == i or k == i + 1:
            continue
        if other is None:
            if (
                "bbox" in predictions[k]
                or not _plain(predictions[k])
                or not any(row["reference_index"] is not None for row in output[min(k, i) + 1 : max(k, i)])
            ):
                return False
            continue
        if max(b.overlap(other, rb[n])[1] for n in (j, j + 1)) > 0.2:
            return False
        if any(
            share > 0.2 and (share > 0.25 or iou > 0.05 or _role(predictions[k]) != "table")
            for iou, share in (b.overlap(other, pb[n]) for n in (i, i + 1))
        ):
            return False
    return True


def pairs(references, predictions, rb, pb, intersections, rt, output, load_print):
    if (
        not rb
        or not all(map(b._page_box, rb))
        or any(box is not None and not b._page_box(box) for box in pb)
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in range(len(pb) - 1):
        if output[i]["reason"] != "split_merge_overlap_ambiguity":
            continue
        j = b._unique_peer(intersections[i])
        if j is None or j + 1 >= len(rb) or used.intersection((j, j + 1)):
            continue
        if not all(
            _peer(i + d, j + d, predictions, references, pb, rb, intersections, rt, output) for d in (0, 1)
        ):
            continue
        if (
            max(intersections[i][j][0], intersections[i + 1][j + 1][0]) < 0.7
            or rb[j][3] > rb[j + 1][1]
            or b.overlap(pb[i], pb[i + 1])[1] <= 0.2
            or not all(_margins(a, c) for a, c in product((rb[j], pb[i]), (rb[j + 1], pb[i + 1])))
            or not _clear(i, j, predictions, references, pb, rb, output)
        ):
            continue
        if load_print():
            return
        used.update((j, j + 1))
        yield i, j
        yield i + 1, j + 1
