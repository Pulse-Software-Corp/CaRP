from bs4 import BeautifulSoup

from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.elements import FLAGGED_FALSE, FLAGGED_TRUE
from carp.scoring.pulse.text.cells import ticked_cells
from carp.scoring.pulse.text.tokens import BOX_MARKS, EMPTY
from carp.study.table_rows import cell_text


def _grid(element):
    soup = BeautifulSoup(element.get("content") or "", "html.parser")
    try:
        if len(soup.find_all("table")) != 1:
            return []
        return [
            (i, cell.name, cell.get("rowspan"), cell.get("colspan"), cell_text(cell).split())
            for i, row in enumerate(soup.find_all("tr"))
            for cell in row.find_all(["td", "th"], recursive=False)
        ]
    finally:
        soup.decompose()


def marked_table(reference, element):
    expected, actual = _grid(reference), _grid(element)
    cells = element["cells"]
    if len(cells) != len(expected) or len(cells) != len(actual):
        return element
    flags = bytearray(len(cells))
    for i, (left, right, cell) in enumerate(zip(expected, actual, cells, strict=True)):
        if left[:-1] != right[:-1]:
            return element
        selected = cell.get("selected") if isinstance(cell, dict) else None
        if left[1] != "td" or type(selected) is not bool:
            continue
        labels = [word for word in left[-1] if word not in BOX_MARKS]
        if len(labels) + 1 == len(left[-1]) and labels == right[-1]:
            flags[i] = FLAGGED_TRUE if selected else FLAGGED_FALSE
    return dict(element, content=ticked_cells(element.get("content") or "", bytes(flags)))


def _rows(table):
    raw = table.get("content") or ""
    if table.get("category") != "Table" or LITERAL_MARKUP.search(raw):
        return []
    soup = BeautifulSoup(raw, "html.parser")
    try:
        allowed = {"table", "tbody", "tr", "td", "b", "strong", "br"}
        if (
            len(soup.find_all("table")) != 1
            or any(tag.attrs or tag.name not in allowed for tag in soup.find_all(True))
            or any(s.strip() and not s.find_parent("td") for s in soup.strings)
        ):
            return []
        rows = []
        for tr in soup.find_all("tr"):
            cells = tr.find_all("td", recursive=False)
            if not cells or not tr.find_parent("table") or tr.find_parent("tr"):
                return []
            row = [cell_text(cell).strip() for cell in cells]
            if any(cell.get_text(strip=True) and not text for cell, text in zip(cells, row, strict=True)):
                return []
            rows.append(row)
        return rows if sum(map(len, rows)) == len(soup.find_all("td")) else []
    finally:
        soup.decompose()


def states(table, target):
    rows = _rows(table)
    if not rows or len({len(row) for row in rows}) != 1:
        return None
    count = sum(map(len, rows))
    if any(not all(row) for row in rows):
        if len(rows) == 1 and len(rows[0]) % 2 and rows[0][0]:
            rows[0] = rows[0][1:]
        offset = int(not rows[0][0])
        if len(rows[0]) % 2 or any(
            bool(cell) != (k % 2 == offset) for row in rows for k, cell in enumerate(row)
        ):
            return None
        labels = [cell for row in rows for cell in row if cell]
        marked = [cell or EMPTY for row in rows for cell in row]
        start = count - len(marked)
        positions = [i for i, value in enumerate(marked, start) if value == EMPTY]
    else:
        options = rows[0][1:]
        if len(rows) < 2 or len(options) < 2 or any(row[1:] != options for row in rows):
            return None
        labels = [row[0] for row in rows] + options
        marked = [cell if k == 0 else f"{EMPTY} {cell}" for row in rows for k, cell in enumerate(row)]
        positions = [i for i in range(count) if i % len(rows[0])]
    tail = " ".join(marked)
    if not (
        len(set(labels)) == len(labels)
        and all(any(c.isalnum() for c in label) for label in labels)
        and tail.count(EMPTY) == target.count(EMPTY)
        and (" " + target).endswith(" " + tail)
    ):
        return None
    cells = table.get("cells") or []
    selected = {i for i, cell in enumerate(cells) if isinstance(cell, dict) and cell.get("selected")}
    if len(cells) != count or not all(isinstance(c, dict) for c in cells):
        return None if selected else []
    if not selected.issubset(positions):
        return None
    if not any(type(cells[i].get("selected")) is bool for i in positions):
        return []
    return [cells[i].get("selected") is True for i in positions]


def matches(table, target):
    choices = states(table, target)
    return choices is not None and not any(choices)
