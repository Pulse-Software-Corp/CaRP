from dataclasses import replace
from itertools import pairwise

from bs4 import BeautifulSoup

from carp import word_alignment
from carp.scoring.pulse.geometry import area, overlap
from carp.study import word_positions as pdf
from carp.table_wraps import _printed_text


def _grid(region, page):
    text, chars = _printed_text(region, page)
    if not text:
        return []
    soup = BeautifulSoup(region.text, "html.parser")
    if len(soup.find_all("table")) != 1 or soup.find(["caption", "img"]):
        return []
    start = 0
    cells = []
    previous = None
    interleaved = False
    for row in soup.find_all("tr"):
        parts = []
        for cell in row.find_all(["td", "th"]):
            if cell.has_attr("colspan") or cell.has_attr("rowspan") or len(cell.find_all("br")) > 1:
                return []
            if br := cell.find("br"):
                br.replace_with("\0")
            first, _, rest = cell.get_text().partition("\0")
            parts.append(tuple(pdf._visible("".join(line.split())) for line in (first, rest)))
        if sum(bool(rest) for _, rest in parts) >= 2:
            interleaved = True
        groups = [[] for _ in parts]
        for line in range(2):
            for j, part in enumerate(parts):
                run = part[line]
                if not text.startswith(run, start):
                    return []
                groups[j].extend(chars[start : start + len(run)])
                start += len(run)
        groups = [group for group in groups if group]
        if not groups:
            continue
        boxes = [pdf._bounds([g[1] for g in group]) for group in groups]
        if any(a[2] >= b[0] for a, b in pairwise(boxes)):
            return []
        bounds = pdf._bounds(boxes)
        if previous and previous[3] >= bounds[1]:
            return []
        previous = bounds
        cells.extend(boxes)
    return cells if interleaved and start == len(text) else []


def _gutter(i, a, b, positions, cells, words):
    box = words[i].bbox
    center = (box[0] + box[2]) / 2
    if cells[a][2] < center < cells[b][0]:
        return all(pdf._same_line(box, words[k].bbox) for k in (i - 1, i + 1))
    c = b + 1
    return (
        c < len(cells)
        and cells[b][2] < center < cells[c][0]
        and pdf._same_line(box, cells[b])
        and not pdf._same_line(box, words[i + 1].bbox)
        and positions.get(i - 2) == a
        and positions.get(i + 2) == c
        and all(pdf._same_line(box, words[k].bbox) for k in (i - 2, i + 2))
        and pdf._same_line(words[i - 1].bbox, words[i + 1].bbox)
    )


def _indices(region, cells, words):
    positions = {}
    for i, word in enumerate(words):
        box = word.bbox
        if word.page != region.page or not pdf._box(box) or overlap(box, region.bbox) < 0.5 * area(box):
            continue
        hits = sorted(((overlap(box, cell), j) for j, cell in enumerate(cells)), reverse=True)
        best, j = hits[0]
        if best and len(hits) > 1 and hits[1][0] >= 0.65 * best:
            return {}
        positions[i] = j if best >= 0.2 * area(box) else None
    if not positions or max(positions) - min(positions) + 1 != len(positions):
        return {}
    for i, position in positions.items():
        if position is not None:
            continue
        a, b = positions.get(i - 1), positions.get(i + 1)
        if a is None or b != a + 1 or not pdf._same_line(cells[a], cells[b]):
            return {}
        if not _gutter(i, a, b, positions, cells, words):
            return {}
        positions[i] = b
    return positions


def permutation(regions, words, pages, printed, sources):
    if not pages or not printed:
        return None
    assignments = None
    order = list(range(len(words)))
    for region in regions:
        if (
            region.page not in pages
            or region.category.casefold() != "table"
            or region.uncertain
            or region.alternatives
            or not pdf._box(region.bbox)
            or "<br" not in region.text.lower()
            or any(
                r is not region and r.page == region.page and r.bbox and overlap(r.bbox, region.bbox)
                for r in regions
            )
        ):
            continue
        cells = _grid(region, printed.get(region.page))
        if not cells or not (positions := _indices(region, cells, words)):
            continue
        if sources:
            if assignments is None:
                assignments = word_alignment._source_assignments(words, sources)
            parents = {assignments[i].source_region_index for i in positions}
            if (
                len(parents) != 1
                or None in parents
                or any(assignments[i].tied_candidates != 1 for i in positions)
            ):
                continue
        if not all(order[i] == i for i in positions):
            return None
        order[min(positions) : max(positions) + 1] = sorted(positions, key=positions.get)
    return order if any(i != j for i, j in enumerate(order)) else None


def restore(result, words):
    native = {word.unit_id: i for i, word in enumerate(words)}
    labels = {label.unit_id: label for label in result.labels}
    refs = []
    for ref in result.reference_tokens:
        if ref.suffix_unit_id and native[ref.suffix_unit_id] != native[ref.unit_id] + 1:
            return None
        if ref.continuation_unit_ids and ref.wrapped_text is None:
            first = native[ref.unit_id]
            if any(native[uid] != first + k for k, uid in enumerate(ref.continuation_unit_ids, 1)):
                if len(ref.continuation_unit_ids) != 1 or labels[ref.unit_id].reason != "exact_fragments":
                    return None
                ref = replace(ref, wrapped_text=ref.text)
        refs.append(ref)
    return replace(
        result,
        reference_tokens=tuple(refs),
        labels=tuple(labels[uid] for uid in native),
        source_assignments=tuple(sorted(result.source_assignments, key=lambda item: native[item.unit_id])),
    )
