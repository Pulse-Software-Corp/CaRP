import re
from itertools import accumulate, pairwise

from bs4 import BeautifulSoup

from carp.scoring.pulse.text.cells import element_parts
from carp.scoring.pulse.text.clean import _MATH
from carp.scoring.pulse.text.latex import as_text
from carp.study.block_geometry import _bounds, _single_box, overlap
from carp.study.nested_blocks import _prose
from carp.study.table_rows import cell_text

_PAIR = "reciprocal_iou_ge_0_5_nonoverlapping_match"
_NUMBER = r"[+-]?[0-9]+\.[0-9]+"
_INTERVAL = re.compile(rf"(?<!\S)\[ *({_NUMBER}) *, *({_NUMBER}) *\](?!\S)")
_LITERAL = re.compile(r"`|<(?:code|pre|table)\b", re.I)


def _intervals(text):
    return _INTERVAL.sub(r"[\1, \2]", text)


def _interval_grid(element):
    captions, tables, rest = element_parts(element.get("content") or "")
    if captions or len(tables) != 1 or rest:
        return None
    soup = BeautifulSoup(tables[0], "html.parser")
    try:
        rows = [tr.find_all(["td", "th"], recursive=False) for tr in soup.find_all("tr")]
        if (
            len(soup.find_all("table")) != 1
            or len(rows) < 2
            or sum(map(len, rows)) != len(soup.find_all(["td", "th"]))
        ):
            return None
        grid = []
        shared = []
        pending = 0
        for i, row in enumerate(rows):
            if not row:
                return None
            fields = [""] if pending else []
            pending = max(0, pending - 1)
            for cell in row:
                if "rowspan" in cell.attrs:
                    span = cell["rowspan"]
                    if (
                        not i
                        or fields
                        or not re.fullmatch("[0-9]{1,4}", span)
                        or not 2 <= int(span) <= len(rows) - i
                    ):
                        return None
                    pending = int(span) - 1
                if "colspan" in cell.attrs:
                    if i or cell["colspan"] != "2" or cell.name != "th":
                        return None
                    shared.append(len(fields))
                fields.append(_intervals(cell_text(cell)))
            if i:
                for j in shared:
                    if (
                        j + 1 >= len(fields)
                        or not re.fullmatch(_NUMBER, fields[j])
                        or not _INTERVAL.fullmatch(fields[j + 1])
                    ):
                        return None
                    fields[j : j + 2] = [fields[j] + " " + fields[j + 1]]
                if len(fields) != len(grid[0]):
                    return None
            grid.append(fields)
        return grid
    finally:
        soup.decompose()


def _math_spacing(raw, target, text):
    raw = re.sub(r"<!--.*?-->|</?[a-zA-Z][^>]*>", "", raw, flags=re.S)
    matches = list(_MATH.finditer(raw))
    if len(matches) != 1:
        return False
    match = matches[0]
    latex = next(group for group in match.groups() if group)
    marker = "ZqSpaceQz"
    joined = as_text(latex).replace(" ", "")
    compact = text.replace(" ", "")
    if (
        not joined
        or marker in joined
        or joined not in compact
        or compact.find(joined) != compact.rfind(joined)
    ):
        return False
    marked = re.sub(r"(?:\\,|\s)+", f" {marker} ", latex)
    parts = as_text(marked).replace(" ", "").split(marker)
    if "".join(parts) != joined or not all(parts):
        return False
    start = compact.index(joined)
    offsets = {start + n for n in accumulate(map(len, parts[:-1]))}
    end = start + len(joined)
    if raw[match.end() :].startswith(":") and compact[end:].startswith(":"):
        offsets.add(end)
    for number in re.finditer(r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?", joined):
        if any(start + j in offsets for j in range(number.start() + 1, number.end())):
            return False
    expected = set(accumulate(map(len, target.split(" "))))
    actual = set(accumulate(map(len, text.split(" "))))
    return actual < expected and expected - actual <= offsets


def _spacing(reference, prediction, target, text):
    if target == text or target.replace(" ", "") != text.replace(" ", ""):
        return None
    if reference.get("category") == prediction.get("category") == "Table":
        if _intervals(target) == _intervals(text):
            grid = _interval_grid(reference)
            if grid and grid == _interval_grid(prediction):
                return "interval_spacing"
    elif _prose(reference) and _prose(prediction):
        raw = prediction.get("content") or ""
        if (
            "$" in raw
            and not _LITERAL.search(raw)
            and not _LITERAL.search(reference.get("content") or "")
            and _math_spacing(raw, target, text)
        ):
            return "math_spacing"
    return None


def _column(boxes):
    return all(
        a[3] <= b[1] and abs(a[0] - b[0]) <= 0.1 * min(a[2] - a[0], b[2] - b[0]) for a, b in pairwise(boxes)
    )


def _boundary_runs(pairs, rb, pb):
    used = set()
    for first in pairs:
        if first in used:
            continue
        indices, targets, texts = [], [], []
        for i in range(first, first + 6):
            if i not in pairs:
                break
            refs, target, text = pairs[i]
            indices.extend(refs)
            if any(b != a + 1 for a, b in pairwise(indices)):
                break
            targets.append(target)
            texts.append(text)
            if i == first or " ".join(targets) != " ".join(texts):
                continue
            selected = [rb[j] for j in indices]
            boxes = pb[first : i + 1]
            if _column(selected) and _column(boxes) and overlap(_bounds(selected), _bounds(boxes))[0] >= 0.8:
                run = list(range(first, i + 1))
                used.update(run)
                yield run
            break


def annotate(references, predictions, rb, pb, rt, pt, output):
    pairs = {}
    for i, (pred, row) in enumerate(zip(predictions, output, strict=True)):
        if (
            row["reason"] not in {_PAIR, "consecutive_reference_match"}
            or row["correctness"] in (None, 1)
            or row.get("reading")
            or any(row.get("reference_readings", ()))
            or not _single_box(pred)
        ):
            continue
        j = row["reference_index"]
        indices = row.get("reference_indices", [j])
        if any(references[k].get("page") != pred.get("page") for k in indices):
            continue
        if row["reason"] == _PAIR:
            target, text = rt[j], pt[i]
            if len(target) != row["reference_characters"]:
                continue
            if rule := _spacing(references[j], pred, target, text):
                row.update(correctness=1.0, prediction_characters=len(target), spacing_rule=rule)
                continue
        else:
            target, text = row["reference_text"], row["prediction_text"]
        if (
            row["correctness"] < 0.95
            and target
            and text
            and target != text
            and _prose(pred)
            and all(_prose(references[k]) for k in indices)
        ):
            pairs[i] = indices, target, text
    for run in _boundary_runs(pairs, rb, pb):
        for i in run:
            output[i]["boundary_run"] = run
