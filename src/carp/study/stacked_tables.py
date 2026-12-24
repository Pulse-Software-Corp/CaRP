from itertools import chain

from bs4 import BeautifulSoup

from carp.study import block_geometry as b
from carp.study.printed_splits import _PENDING


def _grid(element, *, caption=False, min_rows=2, heading=None):
    soup = BeautifulSoup(element.get("content") or "", "html.parser")
    try:
        tables = soup.find_all("table")
        if len(tables) != 1:
            return None
        table = tables[0]
        captions = soup.find_all("caption")
        if len(captions) != int(caption) or any(
            c.parent is not table or not c.get_text(strip=True) for c in captions
        ):
            return None
        rows = table.find_all("tr")
        cells = table.find_all(["td", "th"])
        if heading is not None:
            index, width = heading
            if index >= len(rows):
                return None
            divider = rows.pop(index).find_all(["td", "th"], recursive=False)
            if (
                len(divider) != 1
                or divider[0].get("colspan") != str(width)
                or divider[0].has_attr("rowspan")
                or not divider[0].get_text(strip=True)
            ):
                return None
            cells.remove(divider[0])
        if len(rows) < min_rows or any(c.has_attr("rowspan") or c.has_attr("colspan") for c in cells):
            return None
        widths = [len(row.find_all(["td", "th"], recursive=False)) for row in rows]
        if min(widths) < 2 or len(set(widths)) != 1 or sum(widths) != len(cells):
            return None
        return len(rows), widths[0]
    finally:
        soup.decompose()


def groups(references, predictions, rb, pb, intersections, rt, output, native_parts):
    if not any(
        row["reason"] in _PENDING and p.get("category") == "Table"
        for p, row in zip(predictions, output, strict=True)
    ):
        return
    if (
        not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in range(len(predictions) - 1):
        top, bottom = predictions[i : i + 2]
        if (
            any(r["reason"] not in _PENDING for r in output[i : i + 2])
            or any(p.get("category") != "Table" or p.get("uncertain") for p in (top, bottom))
            or not b._single_box(bottom)
        ):
            continue
        parts = native_parts(top)
        members = [j for j, (_, share) in enumerate(intersections[i]) if share > 0.2]
        if len(parts) != 2 or len(members) != 3 or members[-1] != members[0] + 2:
            continue
        j, k, m = members
        if (
            [references[t].get("category") for t in members] != ["Caption", "Table", "Table"]
            or any(
                t in used or not rt[t] or references[t].get("uncertain") or not b._single_box(references[t])
                for t in members
            )
            or any(n != m and share > 0.2 for n, (_, share) in enumerate(intersections[i + 1]))
        ):
            continue
        caption, body = sorted(parts, key=lambda box: box[1])
        if (
            caption[3] > body[1]
            or rb[j][3] > rb[k][1]
            or rb[k][3] > rb[m][1]
            or b.overlap(caption, rb[j])[0] < 0.8
            or b.overlap(body, b._bounds([rb[k], rb[m]]))[0] < 0.9
            or intersections[i + 1][m][0] < 0.8
            or b.overlap(body, pb[i + 1])[1] < 0.95
        ):
            continue
        others = [box for t, box in enumerate(pb) if t not in (i, i + 1)]
        others.extend(box for t, box in enumerate(rb) if t not in members)
        if any(b.overlap(box, edge)[1] > 0.2 for box in others for edge in (pb[i], pb[i + 1], rb[m])):
            continue
        boundary = pb[i + 1][1]
        if not body[1] < boundary < body[3] or b.overlap((*body[:3], boundary), rb[k])[0] < 0.8:
            continue
        boxes = [rb[j], rb[k]]
        if not b._split_geometry(boxes, (*pb[i][:3], boundary), others):
            continue
        area = b._area(pb[i])
        covered = sum(b.overlap(box, pb[i])[1] * min(b._area(box), area) for box in boxes)
        geometry = b.overlap(b._bounds(boxes), pb[i])[0], covered / area
        upper, lower = _grid(references[k]), _grid(references[m])
        if (
            not upper
            or not lower
            or upper == lower
            or _grid(top, caption=True) != upper
            or _grid(bottom) != lower
        ):
            continue
        used.update(members)
        yield i, [j, k], m, geometry


def _section_geometry(box, upper, heading, lower):
    envelope = b._bounds([upper, heading, lower])
    iou = b.overlap(box, envelope)[0]
    if (
        iou < 0.8
        or not upper[1] < heading[1] <= upper[3] <= lower[1] <= heading[3] < lower[3]
        or not max(upper[0], lower[0]) <= heading[0] < heading[2] <= min(upper[2], lower[2])
        or b.overlap(box, heading)[1] < 0.95
        or any(b.overlap(heading, table)[1] > 0.45 for table in (upper, lower))
    ):
        return None
    clipped = []
    for a, y, c, d in (upper, heading, lower):
        clip = max(a, box[0]), max(y, box[1]), min(c, box[2]), min(d, box[3])
        if b._area(clip) < 0.8 * (c - a) * (d - y):
            return None
        clipped.append(clip)
    coverage = b._union_area(clipped) / b._area(box)
    return (iou, coverage) if coverage >= 0.8 else None


def _flanked(box, above, below):
    return (above[1] + above[3]) / 2 <= box[1] <= above[3] and below[1] <= box[3] <= (below[1] + below[3]) / 2


def sections(references, predictions, rb, pb, intersections, rt, output):
    candidates = [
        i
        for i, pred in enumerate(predictions)
        if pred.get("category") == "Table" and output[i]["reason"] in _PENDING
    ]
    if (
        not candidates
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for i in candidates:
        members = [j for j, (_, share) in enumerate(intersections[i]) if share >= 0.8]
        if len(members) != 3 or members[-1] != members[0] + 2:
            continue
        j, k, m = members
        if i == 0 or i + 1 >= len(pb) or j == 0 or m + 1 >= len(rb):
            continue
        if [references[t].get("category") for t in members] != ["Table", "Section-header", "Table"]:
            continue
        geometry = _section_geometry(pb[i], rb[j], rb[k], rb[m])
        if not geometry:
            continue
        following = i + 1
        side = pb[following]
        if (
            predictions[following].get("category") == "Text"
            and output[following]["reason"] in _PENDING
            and side[2] - side[0] < 0.15 * (pb[i][2] - pb[i][0])
            and not b.overlap(side, pb[i])[1]
            and not b.overlap(side, rb[k])[1]
            and b._inside(side, b._bounds([rb[j], rb[m]]))
            and rb[j][1] <= side[1] < rb[k][1] < rb[k][3] < side[3] <= rb[m][3]
        ):
            following += 1
        if (
            following >= len(pb)
            or not _flanked(pb[i], pb[i - 1], pb[following])
            or not _flanked(b._bounds([rb[j], rb[m]]), rb[j - 1], rb[m + 1])
        ):
            continue
        neighbors = [(i - 1, j - 1), (following, m + 1)]
        native, targets = range(i - 1, following + 1), range(j - 1, m + 2)
        if (
            any(t in used or not rt[t] for t in targets)
            or any(
                output[t]["reason"] not in _PENDING or not output[t]["prediction_characters"] for t in native
            )
            or any(
                e.get("uncertain") or not b._single_box(e)
                for e in chain(predictions[i - 1 : following + 1], references[j - 1 : m + 2])
            )
            or any(
                predictions[a].get("category") != "Text"
                or references[c].get("category") != "Text"
                or intersections[a][c][0] < 0.6
                or any(t != c and score[0] > 0.15 for t, score in enumerate(intersections[a]))
                or any(t != a and row[c][0] > 0.15 for t, row in enumerate(intersections))
                for a, c in neighbors
            )
        ):
            continue
        group = [pb[t] for t in native] + [rb[t] for t in targets]
        others = [box for t, box in enumerate(pb) if t not in native]
        others.extend(box for t, box in enumerate(rb) if t not in targets)
        if any(b.overlap(piece, other)[1] > 0.2 for piece in group for other in others):
            continue
        upper, lower = _grid(references[j]), _grid(references[m], min_rows=1)
        if (
            not upper
            or not lower
            or upper[1] != lower[1]
            or _grid(predictions[i], heading=upper) != (upper[0] + lower[0], upper[1])
        ):
            continue
        used.update(targets)
        yield i, members, geometry, neighbors
