from itertools import chain

from carp.study import block_geometry as b
from carp.study.nested_blocks import _prose, _role
from carp.study.printed_splits import _PENDING


def _close(a, c):
    width = max(a[2] - a[0], c[2] - c[0])
    h, k = a[3] - a[1], c[3] - c[1]
    return (
        width <= 0.25
        and max(h, k) <= 0.025
        and min(h, k) >= 0.6 * max(h, k)
        and min(a[2], c[2]) - max(a[0], c[0]) >= 0.8 * width
        and min(a[3], c[3]) - max(a[1], c[1]) >= 0.4 * max(h, k)
        and abs((a[1] + a[3]) - (c[1] + c[3])) / 2 <= 0.006
    )


def _beside(heading, body, offset):
    mid = (heading[0] + heading[2]) / 2
    y = (heading[1] + heading[3]) / 2
    return (
        body[0] <= mid <= body[2]
        and b._area(heading) <= 0.2 * b._area(body)
        and (
            y <= body[1] + 0.1 * (body[3] - body[1])
            if offset == 1
            else y >= body[3] - 0.1 * (body[3] - body[1])
        )
    )


def pairs(references, predictions, rb, pb, intersections, rt, output):
    if (
        not rb
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)

    def viable(i, j, minimum):
        return (
            output[i]["reason"] in _PENDING
            and output[i]["prediction_characters"]
            and j not in used
            and rt[j]
            and not b._alternatives(references[j])
            and all(_prose(e) and b._single_box(e) for e in (predictions[i], references[j]))
            and intersections[i][j][0] >= minimum
            and all(x[0] <= 0.12 for k, x in enumerate(intersections[i]) if k != j)
            and all(row[j][0] <= 0.12 for k, row in enumerate(intersections) if k != i)
        )

    def rivals(i, j):
        return {k - j for k, x in enumerate(intersections[i]) if k != j and x[1] > 0.2} | {
            k - i for k, row in enumerate(intersections) if k != i and row[j][1] > 0.2
        }

    def anchor(i, j):
        return (
            0 <= i < len(output)
            and output[i]["reason"] == "reciprocal_iou_ge_0_5_nonoverlapping_match"
            and output[i]["reference_index"] == j
        )

    for i, pred in enumerate(predictions):
        if output[i]["reason"] not in _PENDING or _role(pred) not in {
            "section-header",
            "page-header",
            "title",
        }:
            continue
        j = max(range(len(rb)), key=lambda k: intersections[i][k][0])
        if _role(references[j]) != _role(pred) or not viable(i, j, 0.25) or not _close(pb[i], rb[j]):
            continue
        offsets = rivals(i, j)
        if offsets and offsets not in ({1}, {-1}):
            continue
        step = next(iter(offsets), 0)
        if intersections[i][j][0] < 0.5 and not all(
            anchor(i + k, j + k) for k in (min(0, step) - 1, max(0, step) + 1)
        ):
            continue
        if step:
            m, n = i + step, j + step
            if (
                not 0 <= m < len(pb)
                or not 0 <= n < len(rb)
                or not viable(m, n, 0.75)
                or not rivals(m, n) <= {-step}
                or _role(predictions[m]) != "text"
                or _role(references[n]) != "text"
                or references[n].get("source_category") != "paragraph"
                or not _beside(pb[i], pb[m], step)
                or not _beside(rb[j], rb[n], step)
            ):
                continue
            used.add(n)
            yield m, n
        used.add(j)
        yield i, j
