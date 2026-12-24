import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

from bs4 import BeautifulSoup

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap, union
from carp.scoring.pulse.text.cells import CELL_TAGS, PARSER, ROW_SPAN, span
from carp.study import word_positions as pdf
from carp.word_boundaries import _write


def _only(values, phrase):
    hits = [
        k for k, value in enumerate(values) if value == phrase[0] and values[k : k + len(phrase)] == phrase
    ]
    return hits[0] if len(hits) == 1 else None


def _spanning_rows(region):
    soup = BeautifulSoup(region.text, PARSER)
    try:
        if len(soup.find_all("table")) != 1 or soup.find("caption"):
            return
        rows = [[c for c in row.find_all(CELL_TAGS) if c.get_text(strip=True)] for row in soup.find_all("tr")]
        parts = w._reference_parts(region, ())
        if len(parts) != sum(map(len, rows)):
            return
        n = 0
        for row, next_row in pairwise(rows):
            n += len(row)
            if not row or not next_row or span(row[-1], ROW_SPAN) != 2:
                continue
            cell = parts[n - 1]
            sizes = [len(p.tokens) for p in parts[n : n + len(next_row)]]
            if min(sizes) >= 3:
                yield cell.token_offset, cell.token_offset + len(cell.tokens), sizes
    finally:
        soup.decompose()


def _table(region, group, native, result, words, refs):
    text = [refs[j].text for j in group]
    tokens = [result.labels[i].tokens[0].text if result.labels[i].token_count == 1 else None for i in native]
    for start, end, sizes in _spanning_rows(region):
        stop = end + sum(sizes)
        if start == 0 or end - start < 6 or stop > len(group):
            continue
        if not any(refs[j].operation == "delete" for j in group[end:stop]):
            continue
        row = text[end:stop]
        cut = _only(tokens, row)
        if cut is None or _only(text, row) != end:
            continue
        resume = cut + len(row)
        if resume + 3 > len(native):
            continue
        after = words[native[resume]].unit_id
        anchor = next((k for k in range(start + 3, end - 2) if refs[group[k]].unit_id == after), None)
        if anchor is None:
            continue
        first = cut - (anchor - start)
        prefix = text[start:anchor]
        if first < 1 or _only(tokens, prefix) != first or _only(text, prefix) != start:
            continue
        before = (native[first - 1], group[start - 1])
        following = list(zip(native[resume : resume + 3], group[anchor : anchor + 3], strict=True))
        if any(
            refs[j].operation != "equal"
            or refs[j].unit_id != words[i].unit_id
            or result.labels[i].reason != "all_native_tokens_equal"
            or result.labels[i].token_count != 1
            for i, j in [before, *following]
        ):
            continue
        boxes = [words[i].bbox for i in native]
        side = boxes[first:cut] + boxes[resume : resume + 3]
        if not pdf._connected(side):
            continue
        cells = []
        offset = cut
        for size in sizes:
            cells.append(boxes[offset : offset + size])
            offset += size
        bounds = [union(cell) for cell in cells]
        column = union(side)
        if (
            not all(pdf._connected(cell) for cell in cells)
            or any(a[2] > b[0] for a, b in pairwise([*bounds, column]))
            or any(not pdf._same_line(a, b) for a, b in pairwise(bounds))
            or not all(pdf._same_line(b, column) for b in bounds)
        ):
            continue
        yield native[first:resume], group[start:anchor] + group[end:stop]


def _field_lines(text):
    lines = [s for s in text.splitlines() if s.strip()]
    if len(lines) != 1:
        return lines
    match = re.fullmatch(r"([^*]+?)\s+(\*\*[^*]+\*\*)\s+(\*\*[^*\s]+\*\*(?:\s+(\S))?)", lines[0].strip())
    if not match or (match[4] and unicodedata.category(match[4]) != "Sc"):
        return []
    return [match[1], match[2], match[3]]


def _field(region, group, native, result, words, refs):
    if len(native) != len(group) or not any(refs[j].operation == "equal" for j in group):
        return
    tokens = [result.labels[i].tokens[0].text if result.labels[i].token_count == 1 else None for i in native]
    lines = []
    bounds = []
    parts = _field_lines(region.text)
    if len(parts) < 3:
        return
    for k, line in enumerate(parts):
        phrase = [t.text for part in w._reference_parts(replace(region, text=line), ()) for t in part.tokens]
        if not phrase:
            return
        start = _only(tokens, phrase)
        if start is None:
            return
        positions = native[start : start + len(phrase)]
        boxes = [words[i].bbox for i in positions]
        if not pdf._connected(boxes) or (
            k >= len(parts) - 2 and not all(pdf._same_line(boxes[0], b) for b in boxes)
        ):
            return
        bounds.append(union(boxes))
        lines.append(positions)
    left = [i for line in lines[:-2] for i in line]
    note, code = lines[-2:]
    label = union(bounds[:-2])
    above, below = bounds[-2:]
    if (
        min(len(left), len(note)) < 2
        or note + left + code != native
        or label[2] > min(above[0], below[0])
        or above[1] >= label[1]
        or above[3] > below[1]
        or not pdf._same_line(label, below)
        or not pdf._connected(bounds[-2:])
        or not pdf._connected(bounds[:-2])
        or any(a[3] > b[1] for a, b in pairwise(bounds[:-2]))
    ):
        return
    ordered = left + note + code
    if any(
        refs[j].operation != "delete" and refs[j].unit_id != words[i].unit_id
        for i, j in zip(ordered, group, strict=True)
    ):
        return
    yield ordered, group


def _closed(pairs, labels, words, refs):
    owners = set()
    claims = set()
    for i, j in pairs:
        ref, label = refs[j], labels[i]
        if (
            label.reason not in {"token_edit_error", "all_native_tokens_equal"}
            or label.token_count != 1
            or label.tokens[0].text != ref.text
            or len(words[i].text.split()) != 1
            or ref.operation not in {"delete", "equal", "replace"}
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.superscript_text
            or ref.wrapped_text
        ):
            return False
        if label.tokens[0].operation != "insert":
            owners.add(words[i].unit_id)
        if ref.operation != "delete":
            if ref.predicted_token_index != 0 or ref.unit_id in claims:
                return False
            claims.add(ref.unit_id)
    if owners != claims:
        return False
    ids = {words[i].unit_id for i, _ in pairs}
    targets = {j for _, j in pairs}
    return not any(
        j not in targets
        and any(uid in ids for uid in (r.unit_id, r.suffix_unit_id, *r.continuation_unit_ids))
        for j, r in enumerate(refs)
    )


def recover(result, regions, words, pages, *, verified_pages=()):
    pages = set(pages).intersection(result.trusted_pages, verified_pages or pages)
    if not pages or not result.accounting.get("reference_delete"):
        return result
    refs, labels = list(result.reference_tokens), list(result.labels)
    groups = defaultdict(list)
    for j, ref in enumerate(refs):
        if ref.page in pages:
            groups[ref.page, ref.region_id].append(j)
    counts = Counter(result.accounting)
    for region in regions:
        group = groups[region.page, region.region_id]
        kind = region.category.casefold()
        if (
            region.page not in pages
            or kind not in {"table", "form_field"}
            or region.uncertain
            or region.alternatives
            or not w._page_box(region.bbox)
            or (kind == "table" and "rowspan" not in region.text.lower())
            or (kind == "form_field" and "\n" not in region.text and "**" not in region.text)
            or LITERAL_MARKUP.search(region.text)
        ):
            continue
        minimum = 1 if kind == "form_field" else 3
        if sum(refs[j].operation == "delete" for j in group) < minimum:
            continue
        native = [
            i
            for i, word in enumerate(words)
            if word.page == region.page
            and w._page_box(word.bbox)
            and overlap(word.bbox, region.bbox) >= 0.5 * area(word.bbox)
        ]
        if not native or native[-1] - native[0] + 1 != len(native):
            continue
        peers = [r.bbox for r in regions if r.page == region.page and r is not region]
        anchors = {refs[j].unit_id for j in group if kind == "form_field" and refs[j].operation == "equal"}
        if not all(map(w._page_box, peers)) or any(
            overlap(words[i].bbox, region.bbox)
            < (0.75 if words[i].unit_id in anchors else 0.8) * area(words[i].bbox)
            or any(overlap(words[i].bbox, b) >= 0.3 * area(words[i].bbox) for b in peers)
            for i in native
        ):
            continue
        if result.accounting.get("source_regions"):
            parents = result.source_assignments[native[0] : native[-1] + 1]
            if len({p.source_region_index for p in parents}) != 1 or any(
                p.tied_candidates != 1 for p in parents
            ):
                continue
        propose = _table if kind == "table" else _field
        for indices, targets in propose(region, group, native, result, words, refs):
            pairs = list(zip(indices, targets, strict=True))
            if not _closed(pairs, labels, words, refs):
                continue
            for i, j in pairs:
                if refs[j].unit_id == words[i].unit_id and refs[j].operation == "equal":
                    continue
                counts["prediction_" + labels[i].tokens[0].operation] -= 1
                counts["reference_" + refs[j].operation] -= 1
                if labels[i].correctness == 0:
                    counts.update(correct_units=1, incorrect_units=-1)
                counts.update(prediction_equal=1, reference_equal=1)
                refs[j] = replace(
                    refs[j], operation="equal", unit_id=words[i].unit_id, predicted_token_index=0
                )
                _write(labels, i, refs[j], "all_native_tokens_equal")
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
