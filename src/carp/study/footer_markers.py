from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _role, _word_boxes
from carp.study.word_groups import _body, _candidates, _geometry, _partition


def _below(body, marker):
    return (
        body[0] <= marker[0] < marker[2] <= body[2]
        and marker[2] - marker[0] <= (body[2] - body[0]) / 3
        and marker[3] - marker[1] <= (body[3] - body[1]) / 2
        and body[3] < (marker[1] + marker[3]) / 2
    )


def _marker(words, body, targets, peers):
    if not words or any(a[2] > c[0] for a, c in pairwise(words)):
        return False
    extent = b._bounds(words)
    native, annotated = targets
    return (
        b.overlap(extent, native)[0] >= 0.4
        and b.overlap(extent, annotated)[0] >= 0.6
        and b._union_area(words) >= 0.5 * b._area(extent)
        and max(w[1] for w in words) < min(w[3] for w in words)
        and all(b._inside(w, target) and _coverage(w, target) >= 0.5 for w in words for target in targets)
        and all(
            not b._inside(w, box) and min(_coverage(w, t) for t in targets) - _coverage(w, box) >= 0.2
            for w in words
            for box in peers
        )
        and all(w[3] <= extent[1] or w[2] <= extent[0] or w[0] >= extent[2] for w in body)
    )


def pairs(references, predictions, rb, pb, intersections, rt, output):
    if not any(
        row["reason"] == "split_merge_overlap_ambiguity" and _role(predictions[i]) == "page-footer"
        for i, row in enumerate(output)
    ):
        return
    for indices, targets in _candidates(references, predictions, rb, pb, intersections, rt, output):
        if len(indices) != 2 or len(targets) != 2:
            continue
        i, k = indices
        j, m = targets
        if (
            k != i + 1
            or m != j + 1
            or not _body(predictions[i])
            or not _body(references[j])
            or _role(predictions[k]) != "page-footer"
            or _role(references[m]) != "page-footer"
            or not _below(pb[i], pb[k])
            or not _below(rb[j], rb[m])
            or b._unique_peer(intersections[k]) != m
            or b._unique_peer([row[m] for row in intersections]) != k
            or not b._single_box(references[j])
            or not b._single_box(references[m])
        ):
            continue
        partition = _partition([i], [j], predictions, pb, rb, intersections)
        if not partition:
            continue
        _, parts = partition
        if _geometry(i, [j], parts, pb, rb, intersections) is None:
            continue
        peers = list(chain(pb[:k], pb[k + 1 :], rb[:m], rb[m + 1 :]))
        if _marker(_word_boxes(predictions[k]), parts[j], (pb[k], rb[m]), peers):
            yield i, j
            yield k, m
