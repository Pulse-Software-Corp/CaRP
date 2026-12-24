from itertools import chain, combinations, pairwise

from carp.study import block_geometry as b
from carp.study.distinct_blocks import _rivals
from carp.study.nested_blocks import _coverage, _prose, _role, _word_boxes
from carp.study.printed_splits import _PENDING

_SUBDIVISIONS = {"line_boxes", "grounded_words", "grounded_lines", "caption_fragment"}


def _valid(element):
    return not element.get("uncertain") and not (element.get("source_region") or {}).get("quad")


def _apart(parts, boxes, limit=0.05):
    return all(b.overlap(part, box)[1] <= limit for part in parts for box in boxes)


def _owned_parts(row, item, native_parts, rb):
    proof = row.get("support") or {}
    indices = row.get("reference_indices", ())
    parts = native_parts(item)
    if (
        proof.get("source") != "item_parts"
        or not parts
        or not _valid(item)
        or parts != proof["boxes"]
        or len(parts) != len(indices)
        or not _SUBDIVISIONS.isdisjoint(item)
    ):
        return ()
    return [*parts, *(rb[m] for m in indices)]


def _local_parts(item, native_parts, native, target):
    if any(key in item for key in ("line_boxes", "caption_fragment", "support")):
        return None
    parts = []
    if not b._single_box(item):
        boxes = native_parts(item)
        if not boxes or b._union_area(boxes) < 0.8 * b._area(native):
            return None
        if any(b.overlap(a, c)[1] > 0.2 for a, c in combinations(boxes, 2)):
            return None
        parts.extend(boxes)
    for key in ("grounded_words", "grounded_lines"):
        if key in item:
            boxes = item[key]
            if (
                not isinstance(boxes, (tuple, list))
                or not boxes
                or not all(map(b._page_box, boxes))
                or len(set(map(tuple, boxes))) != len(boxes)
            ):
                return None
            parts.extend(boxes)
    if any(_coverage(piece, box) < 0.7 for piece in parts for box in (native, target)):
        return None
    return [native, target, *parts]


def _words(item, parent):
    if not b._single_box(item) or not _SUBDIVISIONS.isdisjoint(item):
        return ()
    words = _word_boxes(item)
    return words if all(_coverage(w, parent) >= 0.7 for w in words) else ()


def _table_margin(i, j, k, predictions, references, pb, rb, intersections, output):
    m = j + k - i
    if (
        abs(i - k) != 1
        or not 0 <= m < len(rb)
        or intersections[k][m][0] < 0.45
        or any(n != k and row[m][0] >= 0.45 for n, row in enumerate(intersections))
        or output[k]["reference_index"] not in (None, m)
        or "group_members" in output[k]
        or "reference_indices" in output[k]
        or not output[k]["prediction_characters"]
        or not _prose(predictions[k])
        or not _prose(references[m])
        or not b._single_box(references[m])
        or b.overlap(rb[m], rb[j])[1]
        or max(intersections[k][j][1], intersections[i][m][1]) >= 0.5
    ):
        return False
    table, note = _words(predictions[i], pb[i]), _words(predictions[k], pb[k])
    pieces = [pb[i], pb[k], rb[j], rb[m], *table, *note]
    return (
        min(len(table), len(note)) >= 2
        and all(_coverage(w, rb[j]) >= 0.8 for w in table)
        and all(_coverage(w, rb[m]) >= 0.6 for w in note)
        and _apart(note, [rb[j]], 0.1)
        and _apart(table, [rb[m], *note])
        and not _rivals(pb, {i, k}, pieces)
        and not _rivals(rb, {j, m}, pieces)
    )


def pairs(references, predictions, rb, pb, intersections, rt, output, native_parts):
    if (
        not all(map(b._page_box, chain(rb, pb)))
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    used = b._claimed_references(output)
    for i, row in enumerate(output):
        if row["reason"] != "split_merge_overlap_ambiguity" or not row["prediction_characters"]:
            continue
        j = b._unique_peer(intersections[i])
        if (
            j is None
            or j in used
            or not rt[j]
            or b._unique_peer([hits[j] for hits in intersections]) != i
            or not _valid(predictions[i])
            or not _valid(references[j])
            or not b._single_box(references[j])
        ):
            continue
        rivals = _rivals(pb, {i}, [pb[i], rb[j]])
        others = _rivals(rb, {j}, [pb[i], rb[j]])
        if not rivals:
            continue
        if _role(predictions[i]) == _role(references[j]) == "table" and len(rivals) == 1:
            k = next(iter(rivals))
            m = j + k - i
            if (
                intersections[i][j][0] >= 0.9
                and _table_margin(i, j, k, predictions, references, pb, rb, intersections, output)
                and rt[m]
                and (m not in used or output[k]["reference_index"] == m)
            ):
                used.add(j)
                yield i, j, "table_margin"
                if m not in used and output[k]["reason"] in _PENDING:
                    used.add(m)
                    yield k, m, "table_margin"
        elif (
            not others and intersections[i][j][0] >= 0.85 and _prose(predictions[i]) and _prose(references[j])
        ):
            pieces = _local_parts(predictions[i], native_parts, pb[i], rb[j])
            if pieces and all(
                (owned := _owned_parts(output[k], predictions[k], native_parts, rb)) and _apart(owned, pieces)
                for k in rivals
            ):
                used.add(j)
                yield i, j, "multipart_margin"


def _regular_fields(refs, references, boxes):
    if len(refs) < 3 or any(references[j].get("source_category") != "form_field" for j in refs):
        return False
    left, top, right, bottom = boxes[0]
    height = bottom - top
    pitch = boxes[1][1] - top
    return all(
        abs(x - left) <= 0.1 * height
        and abs(end - right) <= 0.1 * height
        and abs(base - y - height) <= 0.2 * height
        and abs(y - top - k * pitch) <= 0.2 * height
        for k, (x, y, end, base) in enumerate(boxes)
    )


def _outside(ids, refs, predictions, pb, rb, output, anchored):
    outside = [box for j, box in enumerate(rb) if j not in refs]
    for k, box in enumerate(pb):
        if k in ids:
            continue
        if (
            len(ids) == 1
            and k in anchored
            and output[k].get("overlap_rule") == "printed_margins"
            and b.overlap(box, pb[ids[0]])[1] <= 0.2
            and 0.2 < max(b.overlap(box, rb[j])[1] for j in refs) <= 0.35
            and (words := _words(predictions[k], box))
            and len(words) >= 2
            and all(_coverage(w, rb[anchored[k]]) >= 0.7 for w in words)
        ):
            outside.extend(words)
        else:
            outside.append(box)
    return outside


def _row_layout(boxes, target, others, *, indented, regular):
    envelope = b._bounds(boxes)
    iou = b.overlap(envelope, target)[0]
    if (
        iou < 0.9
        or any(_coverage(box, target) < 0.6 for box in boxes)
        or not _apart([target, envelope, *boxes], others, 0.2)
    ):
        return None
    for a, c in pairwise(boxes):
        width = min(a[2] - a[0], c[2] - c[0])
        height = max(a[3] - a[1], c[3] - c[1])
        shared = min(a[2], c[2]) - max(a[0], c[0])
        if (
            not (a[1] < c[1] and a[3] < c[3])
            or b.overlap(a, c)[1] > 0.2
            or c[1] - a[3] > (4 if regular else 2) * height
            or shared < (0.3 if indented else 0.6) * width
        ):
            return None
        if indented and not (
            a[0] < c[0] < a[2] < c[2]
            and 0 <= c[1] - a[3] <= 0.5 * height
            and min(a[3] - a[1], c[3] - c[1]) >= 0.8 * height
        ):
            return None
    clipped = [
        (max(a, target[0]), max(c, target[1]), min(x, target[2]), min(y, target[3])) for a, c, x, y in boxes
    ]
    coverage = b._union_area(clipped) / b._area(target)
    return (iou, coverage) if coverage >= (0.35 if indented else 0.2) else None


def _ordered_words(ids, refs, predictions, pb, rb, others):
    seen = set()
    order = []
    for i in ids:
        words = _words(predictions[i], pb[i])
        if not words or not _apart(words, others, 0.2):
            return False
        for word in words:
            owners = [j for j in refs if b._inside(word, rb[j])]
            if (
                len(owners) != 1
                or _coverage(word, rb[owners[0]]) < 0.6
                or tuple(word) in seen
                or any(k != i and b._inside(word, pb[k]) for k in ids)
            ):
                return False
            seen.add(tuple(word))
            if not order or order[-1] != owners[0]:
                order.append(owners[0])
    return order == refs


def groups(references, predictions, rb, pb, intersections, rt, output):
    pending = {
        i for i, row in enumerate(output) if row["reason"] in _PENDING and row["prediction_characters"]
    }
    if (
        not pending
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e.get("page") for e in chain(references, predictions)}) != 1
    ):
        return
    unused = {j for j, text in enumerate(rt) if text} - b._claimed_references(output)
    anchored = {
        i: row["reference_index"]
        for i, row in enumerate(output)
        if row["reference_index"] is not None
        and "group_members" not in row
        and "reference_indices" not in row
        and b._single_box(predictions[i])
        and _valid(predictions[i])
        and _valid(references[row["reference_index"]])
        and b._single_box(references[row["reference_index"]])
    }
    for split in (False, True):
        available, free = (pending, unused) if split else (unused, pending)
        parts, targets = (pb, rb) if split else (rb, pb)
        for k in sorted(free):
            hits = (row[k] for row in intersections) if split else intersections[k]
            members = [m for m, (_, share) in enumerate(hits) if share > 0.2]
            if not 2 <= len(members) <= 32 or not available.issuperset(members):
                continue
            ids, refs = (members, [k]) if split else ([k], members)
            items = [predictions[i] for i in ids] + [references[j] for j in refs]
            if any(
                not _valid(e)
                or not b._single_box(e)
                or _role(e) not in {"text", "paragraph", "list-item", "section-header", "table", "code"}
                or not (
                    _prose(e)
                    or e.get("source_category") in {"form_field", "checkbox", "code"}
                    or _role(e) in {"table", "code"}
                )
                for e in items
            ):
                continue
            gaps = set(range(members[0], members[-1])) - set(members)
            boxes = [parts[m] for m in members]
            indented = (
                split
                and not gaps
                and len(ids) >= 3
                and all(_role(e) == "list-item" for e in items)
                and all("support" not in e and _SUBDIVISIONS.isdisjoint(e) for e in items)
            )
            if not indented and any("support" not in predictions[i] for i in ids):
                continue
            if split:
                if not gaps <= anchored.keys():
                    continue
            elif any(
                j not in anchored.values()
                and not (
                    _valid(references[j])
                    and b._single_box(references[j])
                    and _role(references[j]) in {"figure", "image", "picture"}
                    and references[j].get("source_category") in {"figure", "chart"}
                )
                for j in gaps
            ):
                continue
            others = _outside(ids, refs, predictions, pb, rb, output, anchored)
            regular = not split and not gaps and _regular_fields(refs, references, boxes)
            geometry = _row_layout(boxes, targets[k], others, indented=indented, regular=regular)
            if not geometry or (not indented and not _ordered_words(ids, refs, predictions, pb, rb, others)):
                continue
            free.remove(k)
            available.difference_update(members)
            yield split, k, members, geometry, "indented_list" if indented else "spatial_rows"
