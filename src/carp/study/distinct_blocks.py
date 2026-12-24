from itertools import chain, combinations, product

from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _role
from carp.study.stacked_tables import _grid
from carp.study.word_groups import _geometry, _partition, _text


def _rivals(boxes, skip, pieces):
    return {
        k
        for k, box in enumerate(boxes)
        if k not in skip and any(b.overlap(piece, box)[1] > 0.2 for piece in pieces)
    }


def _margins(upper, lower):
    width = min(upper[2] - upper[0], lower[2] - lower[0])
    iou, share = b.overlap(upper, lower)
    return (
        upper[1] < lower[1]
        and upper[3] < lower[3]
        and min(upper[2], lower[2]) - max(upper[0], lower[0]) >= 0.75 * width
        and upper[3] - lower[1] < 0.5 * min(upper[3] - upper[1], lower[3] - lower[1])
        and iou <= 0.18
        and share <= 0.45
    )


def _rows(i, j, pieces, pred_rivals, ref_rivals, peers, prose, pb, rb, predictions, intersections):
    offsets = {k - i for k in pred_rivals} | {m - j for m in ref_rivals}
    if not offsets or not offsets <= {-1, 1} or not prose(i, j):
        return False
    for d in offsets:
        k, m = i + d, j + d
        if peers.get(k) != m or not prose(k, m):
            return False
        adjacent = pb[k], rb[m]
        rows = (pieces, adjacent) if d > 0 else (adjacent, pieces)
        if not all(_margins(a, c) for a, c in product(*rows)):
            return False
    indices = [i + d for d in sorted(offsets | {0})]
    if not any("support" in predictions[k] for k in indices):
        return True
    targets = [peers[k] for k in indices]
    partition = _partition(indices, targets, predictions, pb, rb, intersections)
    if partition is None:
        return False
    owners, parts = partition
    return all(
        owners[peers[k]] == k and _geometry(k, [peers[k]], parts, pb, rb, intersections) is not None
        for k in indices
    )


def _padded_rows(peers, neighbors, predictions, references, pb, rb, intersections, output):
    used = b._claimed_references(output)
    for i, k in neighbors.items():
        if neighbors.get(k) != i:
            continue
        j, m = peers[i], peers[k]
        if (
            m - j != k - i
            or intersections[i][j][0] < 0.8
            or intersections[k][m][0] >= 0.65
            or any(
                t in used
                or output[n]["reference_index"] is not None
                or output[n]["reason"] != "split_merge_overlap_ambiguity"
                or not _text(predictions[n])
                or not _text(references[t])
                or _role(references[t]) not in {"text", "section-header"}
                or _role(predictions[n]) != _role(references[t])
                for n, t in ((i, j), (k, m))
            )
        ):
            continue
        rows = [(pb[i], rb[j]), (pb[k], rb[m])][:: k - i]
        if not all(_margins(a, c) for a, c in product(*rows)):
            continue
        partition = _partition([i, k], [j, m], predictions, pb, rb, intersections)
        if not partition:
            continue
        owners, parts = partition
        if (
            owners == {j: i, m: k}
            and _geometry(i, [j], parts, pb, rb, intersections) is not None
            and all(len(parts[t]) >= 2 and b.overlap(b._bounds(parts[t]), rb[t])[0] >= 0.7 for t in (j, m))
        ):
            used.update((j, m))
            yield i, j, "row_margins"
            yield k, m, "row_margins"


def _figures(pieces, pred_rivals, ref_rivals, predictions, references, pb, rb):
    if len(pred_rivals) != 1 or len(ref_rivals) != 1:
        return False
    k, m = next(iter(pred_rivals)), next(iter(ref_rivals))
    return (
        b.overlap(pb[k], rb[m])[0] >= 0.8
        and all(
            _role(e) in {"image", "picture", "figure"}
            and not e.get("uncertain")
            and b._single_box(e, visual=True)
            for e in (predictions[k], references[m])
        )
        and all(
            b._area(box) >= 10 * b._area(piece) and _coverage(piece, box) >= 0.9
            for box in (pb[k], rb[m])
            for piece in pieces
        )
    )


def _middle_third(box):
    x, y, r, d = box
    dx, dy = (r - x) / 3, (d - y) / 3
    return x + dx, y + dy, r - dx, d - dy


def _figure_edge(i, j, left, right, predictions, references, pb, rb, intersections):
    if max(len(left), len(right)) != 1:
        return False
    role = _role(references[j])
    if _role(predictions[i]) != role and not (role == "caption" and _role(predictions[i]) == "text"):
        return False
    pieces = pb[i], rb[j]
    figures = []
    for ids, elements, boxes in ((left, predictions, pb), (right, references, rb)):
        for k in ids:
            element = elements[k]
            if (
                _role(element) not in {"image", "picture", "figure"}
                or element.get("uncertain")
                or (element.get("source_region") or {}).get("quad")
                or not b._single_box(element, visual=True)
                or "support" in element
                or b._area(boxes[k]) < 2 * max(map(b._area, pieces))
            ):
                return False
            figures.append(boxes[k])
    center = b._bounds(map(_middle_third, pieces))
    artwork = b._bounds(figures)
    if b.overlap(artwork, center)[1]:
        return False
    if role == "caption" and artwork[1] < center[3]:
        return False
    if "support" not in predictions[i]:
        return True
    partition = _partition([i], [j], predictions, pb, rb, intersections)
    return partition is not None and _geometry(i, [j], partition[1], pb, rb, intersections) is not None


def _table_figures(pred, ref, pieces, left, right, predictions, references, pb, rb):
    if len(right) < 2 or (left and len(left) != len(right)):
        return False
    if any((references[m].get("content") or "").strip() for m in right):
        return False
    for element in pred, ref:
        text = (element.get("content") or "").strip().casefold()
        if not text.startswith("<table") or not text.endswith("</table>"):
            return False
    grid = _grid(ref)
    if not grid or _grid(pred) != grid:
        return False
    area = min(map(b._area, pieces))
    for ids, elements, boxes in ((left, predictions, pb), (right, references, rb)):
        if any(
            _role(elements[k]) not in {"figure", "picture", "image"}
            or elements[k].get("uncertain")
            or (elements[k].get("source_region") or {}).get("quad")
            or not b._single_box(elements[k], visual=True)
            or b._area(boxes[k]) > 0.025 * area
            or any(_coverage(boxes[k], table) < 0.95 for table in pieces)
            for k in ids
        ):
            return False
        icons = [boxes[k] for k in ids]
        if b._union_area(icons) > 0.15 * area or any(
            b.overlap(a, c)[1] > 0.2 for a, c in combinations(icons, 2)
        ):
            return False
    if left:
        matches = {b._unique_peer([b.overlap(pb[k], rb[m]) for m in right]) for k in left}
        if None in matches or len(matches) != len(right):
            return False
    return True


def _caption(caption, table, direction):
    iou, fraction = b.overlap(caption, table)
    return (
        iou <= 0.05
        and fraction < 0.5
        and caption[3] - caption[1] <= 0.2 * (table[3] - table[1])
        and table[0] <= (caption[0] + caption[2]) / 2 <= table[2]
        and all((table[k] - caption[k]) * direction > 0 for k in (1, 3))
    )


def pairs(references, predictions, rb, pb, intersections, rt, output):
    pending = {
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity" and row["reference_index"] is None
    }
    if (
        not pending
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    reverse = list(zip(*intersections, strict=True))
    peers = {}
    for i, row in enumerate(output):
        j = b._unique_peer(intersections[i])
        if (
            j is None
            or b._unique_peer(reverse[j]) != i
            or not rt[j]
            or not row["prediction_characters"]
            or any(
                not b._single_box(e) or e.get("uncertain") or (e.get("source_region") or {}).get("quad")
                for e in (references[j], predictions[i])
            )
            or any(k != j and hit[0] > 0.2 for k, hit in enumerate(intersections[i]))
            or any(k != i and hit[0] > 0.2 for k, hit in enumerate(reverse[j]))
        ):
            continue
        if i in pending:
            if j not in used:
                peers[i] = j
        elif (
            row["reference_index"] == j
            and "reference_indices" not in row
            and "group_members" not in row
            and (row["reason"], row.get("overlap_rule"))
            in {
                ("reciprocal_iou_ge_0_5_nonoverlapping_match", None),
                ("resolved_overlap_match", "distinct_pairs"),
            }
        ):
            peers[i] = j

    def prose(i, j):
        return intersections[i][j][0] >= 0.65 and _text(predictions[i]) and _text(references[j])

    neighbors = {}
    for i, j in peers.items():
        if i not in pending:
            continue
        pieces = pb[i], rb[j]
        left, right = _rivals(pb, {i}, pieces), _rivals(rb, {j}, pieces)
        if _rows(i, j, pieces, left, right, peers, prose, pb, rb, predictions, intersections):
            yield i, j, "row_margins"
        elif (
            intersections[i][j][0] >= 0.8
            and prose(i, j)
            and _role(predictions[i]) == _role(references[j]) == "list-item"
            and _figures(pieces, left, right, predictions, references, pb, rb)
        ):
            yield i, j, "figure_text"
        elif (
            intersections[i][j][0] >= 0.8
            and prose(i, j)
            and not used.intersection(right)
            and all(output[k]["reason"] == "nontext_target" for k in left)
            and _figure_edge(i, j, left, right, predictions, references, pb, rb, intersections)
        ):
            yield i, j, "figure_edge"
        elif (
            intersections[i][j][0] >= 0.9
            and _role(predictions[i]) == _role(references[j]) == "table"
            and _table_figures(
                predictions[i], references[j], pieces, left, right, predictions, references, pb, rb
            )
        ):
            yield i, j, "table_figures"
        elif (
            _role(references[j]) == "caption"
            and _role(predictions[i]) in {"caption", "text"}
            and _text(references[j])
            and _text(predictions[i])
        ):
            offsets = {k - i for k in left} | {m - j for m in right}
            if len(offsets) != 1 or not offsets <= {-1, 1}:
                continue
            d = next(iter(offsets))
            k, m = i + d, j + d
            if k not in pending or peers.get(k) != m or intersections[k][m][0] < 0.85:
                continue
            tables = pb[k], rb[m]
            if (
                all(
                    _role(e) == "table" and "<caption" not in (e.get("content") or "").casefold()
                    for e in (predictions[k], references[m])
                )
                and not _rivals(pb, {i, k}, tables)
                and not _rivals(rb, {j, m}, tables)
                and all(_caption(c, t, d) for c, t in product(pieces, tables))
            ):
                yield i, j, "table_caption_edge"
                yield k, m, "table_caption_edge"
        else:
            offsets = {k - i for k in left} | {m - j for m in right}
            if len(offsets) == 1 and offsets <= {-1, 1}:
                neighbors[i] = i + next(iter(offsets))

    yield from _padded_rows(peers, neighbors, predictions, references, pb, rb, intersections, output)
