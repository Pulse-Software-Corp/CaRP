from itertools import chain, combinations, pairwise

from bs4 import BeautifulSoup

from carp.prose_dashes import LITERAL_MARKUP
from carp.study import block_geometry as b
from carp.study.nested_blocks import _prose, _role, _word_boxes, _wrapped_heading
from carp.study.printed_splits import _PENDING


def _rows(boxes):
    rows = []
    for box in boxes:
        if rows:
            left = rows[-1][-1]
            width = min(left[2] - left[0], box[2] - box[0])
            height = min(left[3] - left[1], box[3] - box[1])
            shared = min(left[3], box[3]) - max(left[1], box[1])
            if shared >= 0.7 * height:
                if box[0] - left[2] < -0.1 * width:
                    return []
                rows[-1].append(box)
                continue
        rows.append([box])
    return rows


def _ordered_prose(items, rows, literal):
    if any(not _prose(e) or literal(e) for e in items):
        return False
    roles = set(map(_role, items))
    if len(roles) > 1 and not (
        roles <= {"text", "paragraph", "list-item", "section-header"} or roles <= {"section-header", "title"}
    ):
        return False
    for row in rows:
        if any(c[0] - a[2] > min(a[2] - a[0], c[2] - c[0]) for a, c in pairwise(row)):
            return False
    for a, c in pairwise(map(b._bounds, rows)):
        if (
            not (a[1] < c[1] and a[3] < c[3])
            or c[1] - a[3] > 2 * max(a[3] - a[1], c[3] - c[1])
            or min(a[2], c[2]) - max(a[0], c[0]) < 0.6 * min(a[2] - a[0], c[2] - c[0])
        ):
            return False
    return True


def _field_grid(prediction, fields, rows, literal):
    if not 2 <= len(rows) <= 6 or any(
        field.get("source_category") != "form_field"
        or _role(field) != "text"
        or literal(field)
        or (field.get("source_region") or {}).get("quad")
        for field in fields
    ):
        return False
    content = prediction.get("content") or ""
    if LITERAL_MARKUP.search(content):
        return False
    soup = BeautifulSoup(content, "html.parser")
    try:
        tables = soup.find_all("table")
        if len(tables) != 1 or soup.find("caption") or soup.find(attrs={"rowspan": True}):
            return False
        lines = tables[0].find_all("tr")
        if len(lines) != len(rows) or len(soup.find_all(["th", "td"])) != sum(
            len(line.find_all(["th", "td"], recursive=False)) for line in lines
        ):
            return False
        if any(a[3] >= c[1] for a, c in pairwise(map(b._bounds, rows))):
            return False
        placements = []
        columns = {}
        widths = set()
        for line, boxes in zip(lines, rows, strict=True):
            col = 0
            occupied = []
            for cell in line.find_all(["th", "td"], recursive=False):
                span = cell.get("colspan", "1")
                if span not in {"1", "2", "3", "4", "5", "6"}:
                    return False
                if cell.get_text(strip=True):
                    occupied.append((col, col + int(span) - 1))
                col += int(span)
            widths.add(col)
            if len(occupied) != len(boxes):
                return False
            for (left, right), box in zip(occupied, boxes, strict=True):
                placements.append((left, right, box))
                if left == right:
                    columns.setdefault(left, box)
        if not 2 <= len(columns) <= 6 or widths != {len(columns)}:
            return False
        if any(columns[k][2] >= columns[k + 1][0] for k in range(len(columns) - 1)):
            return False
        return all(
            abs(box[0] - columns[left][0]) <= 0.01 and abs(box[2] - columns[right][2]) <= 0.01
            for left, right, box in placements
        )
    finally:
        soup.decompose()


def _consistent_words(predictions, pb, indices):
    if not any("support" in predictions[i] for i in indices):
        return True
    seen = set()
    for i in indices:
        words = _word_boxes(predictions[i])
        if not words or any(not b._inside(word, pb[i]) or tuple(word) in seen for word in words):
            return False
        seen.update(map(tuple, words))
    return True


def _geometry(target, boxes, others):
    envelope = b._bounds(boxes)
    iou = b.overlap(target, envelope)[0]
    if iou < 0.8 or any(b.overlap(a, c)[1] > 0.45 for a, c in combinations(boxes, 2)):
        return None
    clipped = []
    for box in boxes:
        clip = tuple(fn(a, c) for fn, a, c in zip((max, max, min, min), target, box, strict=True))
        if b._area(clip) < 0.72 * b._area(box):
            return None
        clipped.append(clip)
    coverage = b._union_area(clipped) / b._area(target)
    if coverage < 0.25 or any(
        b.overlap(edge, other)[1] > 0.2 for other in others for edge in (target, envelope, *boxes)
    ):
        return None
    return iou, coverage


def _signed_rows(i, k, j, references, predictions, rb, pb, intersections, rt, output, literal):
    signatures = {j}
    for m, ref in enumerate(references):
        if (
            m != j
            and ref.get("source_category") == "signature"
            and not rt[m]
            and not ref.get("uncertain")
            and _role(ref) == "figure"
            and b._area(rb[m]) <= b._area(rb[j])
            and b.overlap(rb[m], rb[j])[1] >= 0.98
        ):
            signatures.add(m)
    parts = [m for m, (_, share) in enumerate(intersections[i]) if share > 0.2 and m not in signatures]
    if not 2 <= len(parts) <= 32 or parts[-1] - parts[0] + 1 != len(parts):
        return None
    if any(
        not rt[m] or not _prose(references[m]) or literal(references[m]) or not b._single_box(references[m])
        for m in parts
    ):
        return None
    body = rb[parts[-1]]
    if (
        b.overlap(rb[j], body)[1] < 0.5
        or rb[j][0] < body[2] - 0.15 * (body[2] - body[0])
        or b._area(rb[j]) > 0.05 * b._area(body)
        or not body[1] <= rb[j][1] < rb[j][3] <= body[3]
    ):
        return None

    used = b._claimed_references(output)
    excluded = {i, k}
    members = parts
    if parts[0] in used:
        h = parts[0]
        owners = [
            n
            for n, row in enumerate(output)
            if row.get("reference_index") == h
            and "reference_indices" not in row
            and "group_members" not in row
            and row.get("overlap_rule") in {"nested_heading", "disjoint_words"}
        ]
        if (
            len(owners) != 1
            or _role(references[h]) != "title"
            or _role(predictions[owners[0]]) != "title"
            or intersections[owners[0]][h][0] < 0.8
            or not _wrapped_heading(rb[h], pb[i], [rb[m] for m in parts[1:]])
        ):
            return None
        excluded.add(owners[0])
        members = parts[1:]
    if len(members) < 2 or used.intersection(members):
        return None
    boxes = [rb[m] for m in members]
    rows = _rows(boxes)
    prose = [references[m] for m in members]
    if _role(prose[0]) == "title":
        prose = prose[1:]
    if (
        len(rows) != 2
        or len(rows[-1]) != 1
        or _role(prose[-1]) not in {"text", "paragraph"}
        or not _ordered_prose(prose, rows, literal)
    ):
        return None
    outside = [box for m, box in enumerate(rb) if m not in signatures and m not in parts]
    outside.extend(box for n, box in enumerate(pb) if n not in excluded)
    if any(b.overlap(box, edge)[1] > 0.2 for box in outside for edge in (rb[j], pb[k])):
        return None
    geometry = _geometry(pb[i], boxes, outside)
    if not geometry or geometry[0] < 0.9 or geometry[1] < 0.5:
        return None
    if not _consistent_words(predictions, pb, [i, k]):
        return None
    if "support" in predictions[i]:
        seen = []
        for word in _word_boxes(predictions[i]):
            hits = [m for m in members if b._inside(word, rb[m])]
            if len(hits) != 1 or b._inside(word, rb[j]):
                return None
            if not seen or seen[-1] != hits[0]:
                seen.append(hits[0])
        if seen != members or any(not b._inside(w, rb[j]) for w in _word_boxes(predictions[k])):
            return None
    return members, geometry


def signed_groups(references, predictions, rb, pb, intersections, rt, output, literal):
    signatures = [
        j
        for j, ref in enumerate(references)
        if ref.get("source_category") == "signature"
        and rt[j]
        and _role(ref) == "text"
        and b._single_box(ref)
        and not ref.get("uncertain")
        and not (ref.get("source_region") or {}).get("quad")
    ]
    if (
        not signatures
        or not all(map(b._page_box, chain(rb, pb)))
        or len({x.get("page") for x in chain(references, predictions)}) != 1
    ):
        return
    for j in signatures:
        if j in b._claimed_references(output):
            continue
        peers = [k for k, row in enumerate(intersections) if row[j][0] >= 0.5]
        if len(peers) != 1:
            continue
        k = peers[0]
        bodies = [
            i
            for i, row in enumerate(intersections)
            if i != k
            and any(
                share > 0.5 and intersections[k][m][1] > 0.5 and _prose(references[m])
                for m, (_, share) in enumerate(row)
            )
        ]
        if len(bodies) != 1:
            continue
        i = bodies[0]
        if any(
            output[n]["reason"] not in _PENDING
            or not output[n]["prediction_characters"]
            or not _prose(predictions[n])
            or not b._single_box(predictions[n])
            or literal(predictions[n])
            for n in (i, k)
        ):
            continue
        result = _signed_rows(i, k, j, references, predictions, rb, pb, intersections, rt, output, literal)
        if result:
            yield i, *result, k, j


def groups(references, predictions, rb, pb, intersections, rt, output, literal):
    pending = {
        i for i, row in enumerate(output) if row["reason"] in _PENDING and row["prediction_characters"]
    }
    if (
        not pending
        or not all(map(b._page_box, chain(rb, pb)))
        or len({x.get("page") for x in chain(references, predictions)}) != 1
    ):
        return
    unused = {j for j, text in enumerate(rt) if text} - b._claimed_references(output)
    for split in (False, True):
        if split:
            source, target, sb, tb, available, free = predictions, references, pb, rb, pending, unused
        else:
            source, target, sb, tb, available, free = references, predictions, rb, pb, unused, pending
        for i in sorted(free):
            hits = (row[i] for row in intersections) if split else intersections[i]
            members = [j for j, (_, share) in enumerate(hits) if share > 0.2]
            if (
                not 2 <= len(members) <= 32
                or members[-1] - members[0] + 1 != len(members)
                or not available.issuperset(members)
            ):
                continue
            parts = [source[j] for j in members]
            items = [target[i], *parts]
            if any(e.get("uncertain") or not b._single_box(e) for e in items):
                continue
            boxes = [sb[j] for j in members]
            rows = _rows(boxes)
            if len(rows) < 2:
                continue
            others = chain(tb[:i], tb[i + 1 :], sb[: members[0]], sb[members[-1] + 1 :])
            geometry = _geometry(tb[i], boxes, others)
            if not geometry or not _consistent_words(predictions, pb, members if split else [i]):
                continue
            if not split and _role(target[i]) == "table":
                if geometry[0] < 0.95 or not _field_grid(target[i], parts, rows, literal):
                    continue
                rule = "field_grid"
            elif _ordered_prose(items, rows, literal):
                rule = "isolated_rows"
            else:
                continue
            available.difference_update(members)
            free.remove(i)
            yield split, i, members, geometry, rule
