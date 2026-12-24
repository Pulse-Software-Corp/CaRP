import html
import re
from itertools import accumulate

from bs4 import BeautifulSoup

from carp.scoring.pulse.text.cells import element_parts
from carp.scoring.pulse.text.clean import text as clean_text
from carp.table_markers import cell_markup

TABLE_TAGS = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|td|th|colgroup|col)\b[^>]*>", re.I)


def cell_text(cell, *, legacy=False):
    inner = html.unescape(TABLE_TAGS.sub(" ", cell.decode_contents()))
    return clean_text(inner if legacy else cell_markup(inner))


def _join(parts):
    return " ".join(" ".join(parts).split())


def _grid(element, heading="", note=""):
    captions, tables, rest = element_parts(element.get("content") or "")
    if len(tables) != 1 or rest:
        return None
    if captions:
        if not heading or len(captions) != 1 or clean_text(html.unescape(captions[0]), "Caption") != heading:
            return None
        heading = ""
    soup = BeautifulSoup(tables[0], "html.parser")
    try:
        if len(soup.find_all("table")) != 1:
            return None
        rows = [tr.find_all(["td", "th"], recursive=False) for tr in soup.find_all("tr")]
        if sum(map(len, rows)) != len(soup.find_all(["td", "th"])):
            return None
        body = rows[bool(heading) : len(rows) - bool(note)]
        if len(body) < 2 or len(body[0]) < 2:
            return None
        width = len(body[0])
        for edge, value in ((rows[0], heading), (rows[-1], note)):
            if value and (
                len(edge) != 1
                or edge[0].get("colspan") != str(width)
                or edge[0].has_attr("rowspan")
                or cell_text(edge[0]) != value
            ):
                return None
        if any(
            len(row) != width
            or any("colspan" in c.attrs or "rowspan" in c.attrs or not c.get_text(strip=True) for c in row)
            for row in body
        ):
            return None
        return [[cell_text(c, legacy=element.get("_legacy_markup", False)) for c in row] for row in body]
    finally:
        soup.decompose()


def aligned(left, right):
    height = max(left[3] - left[1], right[3] - right[1])
    shared = min(left[3], right[3]) - max(left[1], right[1])
    return left[2] <= right[0] and shared >= 0.9 * height


def side_by_side_reading(refs, boxes, prediction, heading, note, original):
    start = int(refs[0].get("category") != "Table")
    left, right = boxes[start : start + 2]
    if (
        not aligned(left, right)
        or (heading and boxes[0][3] > min(left[1], right[1]))
        or (note and boxes[-1][1] < max(left[3], right[3]))
    ):
        return None

    left_grid, right_grid = (_grid(ref) for ref in refs[start : start + 2])
    if not left_grid or not right_grid or len(left_grid) != len(right_grid):
        return None
    left_rows = list(map(_join, left_grid))
    right_rows = list(map(_join, right_grid))
    if not all(left_rows + right_rows) or _join([heading, *left_rows, *right_rows, note]) != original:
        return None
    rows = _grid(prediction, heading, note)
    if not rows or len(rows) != len(left_rows):
        return None

    splits = set(range(1, len(rows[0])))
    across = []
    for cells, x, y in zip(rows, left_rows, right_rows, strict=True):
        entry = f"{x} {y}"
        if _join(cells) != entry:
            return None
        boundary = len(x.split())
        ends = accumulate(len(cell.split()) for cell in cells)
        splits.intersection_update(i for i, end in enumerate(ends, 1) if end == boundary)
        if not splits:
            return None
        across.append(entry)
    return _join([heading, *across, note])


def _physical_rows(element, *, reference):
    soup = BeautifulSoup(element["content"], "html.parser")
    try:
        if len(soup.find_all("table")) != 1 or soup.find(["caption", "img", "math", "code"]):
            return None
        if any(s.strip() and not s.find_parent(["th", "td"]) for s in soup.strings):
            return None
        rows = []
        for tr in soup.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if not cells or tr.find_parent("table") is None or tr.find_parent("tr"):
                return None
            values = []
            doubled = set()
            for i, cell in enumerate(cells):
                if cell.has_attr("colspan") or (
                    cell.has_attr("rowspan") and (reference or i != 0 or cell["rowspan"] != "2")
                ):
                    return None
                breaks = cell.find_all("br")
                if breaks:
                    if not reference or not i or len(breaks) != 1:
                        return None
                    mark = breaks[0]
                    if mark.parent is not cell or any(
                        not any(node.get_text(strip=True) for node in side)
                        for side in (mark.previous_siblings, mark.next_siblings)
                    ):
                        return None
                    doubled.add(i)
                value = cell_text(cell)
                if bool(value) != bool(cell.get_text(strip=True)):
                    return None
                values.append(value)
            if not any(values):
                return None
            rows.append((values, doubled, cells[0].has_attr("rowspan")))
        if sum(len(row) for row, _, _ in rows) != len(soup.find_all(["th", "td"])):
            return None
        return rows
    finally:
        soup.decompose()


def _occupied(row):
    return {i for i, value in enumerate(row) if value}


def multiline_reading(reference, prediction):
    if (
        reference.get("category") != "Table"
        or prediction.get("category") != "Table"
        or "<br" not in (reference.get("content") or "").lower()
        or not prediction.get("content")
    ):
        return None
    expected = _physical_rows(reference, reference=True)
    actual = _physical_rows(prediction, reference=False)
    if not expected or not actual or len(actual) != len(expected) + sum(bool(m) for _, m, _ in expected):
        return None
    width = len(expected[0][0])
    entries = []
    rows = iter(actual)
    for cells, doubled, _ in expected:
        if len(cells) != width:
            return None
        first, _, spans = next(rows)
        populated = _occupied(cells)
        if len(first) > width or _occupied(first) != populated:
            return None
        if not doubled:
            if spans:
                return None
            entries.extend(first)
            continue
        if not cells[0] or doubled != populated - {0}:
            return None
        second, _, extra_span = next(rows)
        if spans:
            second = ["", *second]
        if extra_span or len(second) > width or _occupied(second) != doubled:
            return None
        for i, value in enumerate(first):
            entries.append(value)
            if i in doubled:
                entries.append(second[i])
    return _join(entries)
