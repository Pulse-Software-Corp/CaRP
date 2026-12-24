import re
from collections import Counter
from dataclasses import replace
from itertools import groupby, pairwise

from carp import word_alignment as w
from carp import word_headers
from carp.reference_wraps import _spelling
from carp.scoring.pulse.geometry import area, overlap
from carp.study import word_positions as pdf
from carp.word_boundaries import _write


def _cells(region):
    text = (region.text or "").strip().casefold()
    if (
        not text.startswith("<table")
        or not text.endswith("</table>")
        or text.count("<table") != 1
        or "<caption" in text
    ):
        return []
    captions, tables, rest = w.element_parts(region.text)
    if captions or rest or len(tables) != 1 or "<tr" not in text:
        return []
    table = w.ReferenceRegion(region.region_id, region.page, region.text, "table")
    return [tuple(t.text for t in part.tokens) for part in w._reference_parts(table, ())]


def _cell_at(cells, token_index):
    for index, cell in enumerate(cells):
        if token_index < len(cell):
            return index, token_index
        token_index -= len(cell)
    return None


def _printed_text(region, page):
    if not page or any(
        not isinstance(g, (tuple, list))
        or len(g) != 3
        or not isinstance(g[0], str)
        or not pdf._box(g[1])
        or not pdf._box(g[2])
        for g in page
    ):
        return "", []
    chunks, chars = [], []
    for g in page:
        if pdf._interior(g, region.bbox):
            value = pdf._visible(g[0])
            chunks.append(value)
            chars.extend([g] * len(value))
    return "".join(chunks), chars


def _glyphs(chars):
    return [next(group) for _, group in groupby(chars, key=lambda g: g[2])]


def _printed_words(region, cells):
    raw = []
    for text, _ in w.styled_cells(w.element_parts(region.text)[1][0]):
        tokens = w._tokens(text)
        if not tokens:
            continue
        if len(raw) >= len(cells) or tuple(t.text for t in tokens) != cells[len(raw)]:
            return cells
        raw.append(tuple(text[t.start : t.end] for t in tokens))
    return raw if len(raw) == len(cells) else cells


def _fits(box, target):
    return min(area(box), area(target)) >= 0.25 * max(area(box), area(target)) and overlap(
        box, target
    ) >= 0.5 * min(area(box), area(target))


def _registered(a, b, first, second):
    shifts = [(g[1] + g[3] - p[1] - p[3]) / 2 for p, g in ((a, first), (b, second))]
    height = min(pdf._height(g) for g in (a, b, first, second))
    if max(map(abs, shifts)) > 0.8 * height or abs(shifts[0] - shifts[1]) > 0.15 * height:
        return False
    offset = sum(shifts) / 2
    return all(_fits((x, y + offset, r, s + offset), g) for (x, y, r, s), g in ((a, first), (b, second)))


def _connected(boxes, anchored):
    if pdf._connected(boxes):
        return True
    if not anchored:
        return False
    lines = []
    for box in boxes:
        if not lines or not pdf._same_line(lines[-1][-1], box):
            lines.append([])
        lines[-1].append(box)
    if not pdf._connected([pdf._bounds(row) for row in lines]):
        return False
    for i, row in enumerate(lines):
        if pdf._connected(row):
            continue
        if i == 0 or not pdf._connected(lines[i - 1]):
            return False
        prev = pdf._bounds(lines[i - 1])
        if abs(row[0][0] - prev[0]) > pdf._height(prev) or abs(row[-1][2] - prev[2]) > pdf._height(prev):
            return False
        if any(not a[0] < b[0] <= a[2] + 3 * pdf._height(a) for a, b in pairwise(row)):
            return False
    return True


def _repeated_heading(cells, index, a, b, printed):
    cell = cells[index]
    copies = cells.count(cell)
    if copies < 2 or len(cell) != 1:
        return False
    text, chars = printed
    rows = []
    for stem, word in ((True, a.text.strip()[:-1]), (False, b.text.strip())):
        part = pdf._visible(word)
        if text.count(part) != copies:
            return False
        boxes = []
        offset = 0
        for _ in range(copies):
            left = text.index(part, offset)
            offset = left + len(part)
            box = pdf._word(_glyphs(chars[left:offset]))
            if box is None or (left and pdf._touch(chars[left - 1], chars[left])):
                return False
            end = offset + int(stem and text.startswith("-", offset))
            if end < len(chars) and pdf._touch(chars[end - 1], chars[end]):
                return False
            if boxes and (boxes[-1][2] >= box[0] or not pdf._same_line(boxes[-1], box)):
                return False
            boxes.append(box)
        rows.append(boxes)
    for first, second in zip(*rows, strict=True):
        if first[3] > second[1] or second[1] - first[3] > pdf._height(first):
            return False
        if abs(first[0] - second[0]) > 0.5 * pdf._height(first):
            return False
    ordinal = cells[:index].count(cell)
    return _fits(a.bbox, rows[0][ordinal]) and _fits(b.bbox, rows[1][ordinal])


def _printed_cell(cells, index, k, a, b, printed, anchored):
    text, chars = printed
    if not text:
        return False
    cell = cells[index]
    before, after = (pdf._visible("".join(row)) for row in (cell[:k], cell[k + 1 :]))
    stem, tail = pdf._visible(a.text.strip()[:-1]), pdf._visible(b.text.strip())
    forms = [before + stem + dash + tail + after for dash in ("", "-")]
    hits = [form for form in forms if form in text]
    if len(hits) != 1:
        return False
    phrase = hits[0]
    copies = cells.count(cell)
    if copies != text.count(phrase) or (copies > 1 and not anchored):
        return False
    extents = []
    start = -1
    for _ in range(copies):
        start = text.index(phrase, start + 1)
        end = start + len(phrase)
        boxes = [g[2] for g in _glyphs(chars[start:end])]
        if (
            (start and pdf._touch(chars[start - 1], chars[start]))
            or (end < len(chars) and pdf._touch(chars[end - 1], chars[end]))
            or not _connected(boxes, anchored)
        ):
            return False
        bounds = pdf._bounds(boxes)
        if extents:
            prev = extents[-1][2]
            if prev[3] > bounds[1] or max(prev[0], bounds[0]) >= min(prev[2], bounds[2]):
                return False
        extents.append((start, end, bounds))
    if text.find(phrase, start + 1) >= 0:
        return False
    start, end, _ = extents[cells[:index].count(cell)]
    x, y = start + len(before), end - len(after)
    first = pdf._word(_glyphs(chars[x : x + len(stem)]))
    second = pdf._word(_glyphs(chars[y - len(tail) : y]))
    return (
        first is not None
        and second is not None
        and first[1] < second[1]
        and not pdf._same_line(first, second)
        and (
            (_fits(a.bbox, first) and _fits(b.bbox, second))
            or (anchored and copies == 1 and _registered(a.bbox, b.bbox, first, second))
        )
    )


def _stacked(cells, index, k, table, native, i, a, b):
    x, y = a.bbox, b.bbox
    if min(x[2], y[2]) - max(x[0], y[0]) < 0.8 * min(x[2] - x[0], y[2] - y[0]):
        return False
    if len(table) != len(cells) or k != 0:
        return False
    offset = 0
    for ref, pred in zip(cells[: index + 1], table[: index + 1], strict=True):
        if pred != ref and not (
            len(pred) == len(ref) + 1 and pred[2:] == ref[1:] and _spelling(pred[0], pred[1], ref[0])
        ):
            return False
        if native[offset : offset + len(pred)] != list(pred):
            return False
        offset += len(pred)
    return offset - len(table[index]) == i and table[index][:2] == (
        a.text.strip(),
        b.text.strip(),
    )


def _interleaved_header(region, regions, words, indices, refs, labels, counts, spatial, page):
    expanded = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", region.text)
    proof = word_headers.positions(replace(region, text=expanded), page)
    if (
        not proof
        or len(proof) > 128
        or any(
            other is not region
            and other.page == region.page
            and (not pdf._box(other.bbox) or any(overlap(box, other.bbox) for box, _ in proof.values()))
            for other in regions
        )
    ):
        return
    header = {k: replace(refs[indices[0]], token_index=k, text=t) for k, (_, t) in proof.items()}
    pairs = w._spatial_pairs(words, header, {region.page}, lambda _p, _r, k, _t: proof[k][0])
    native = {k: i for i, k in pairs.items()}
    if len(native) != len(proof) or len(native) != len(pairs):
        return
    owners = {words[i].unit_id for i in pairs}
    spans = {}
    k = 0
    for j in indices:
        ref = refs[j]
        if (
            ref.token_index != len(spans)
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.superscript_text
            or ref.operation not in {"equal", "replace", "delete"}
            or (ref.unit_id and ref.unit_id not in owners)
        ):
            return
        i = native[k]
        box, text = proof[k]
        if text == ref.text == words[i].text:
            spans[j] = (i,)
            k += 1
        elif k + 1 < len(proof):
            tail, ending = proof[k + 1]
            n = native[k + 1]
            if not (
                text + "-" + ending == ref.text
                and words[i].text == text + "-"
                and words[n].text == ending
                and _spelling(words[i].text, words[n].text, ref.text)
                and box[1] < tail[1]
                and not pdf._same_line(box, tail)
                and pdf._connected([box, tail])
            ):
                return
            spans[j] = (i, n)
            k += 2
        else:
            return
        if k == len(proof):
            break
    if k != len(proof) or len(spans) == len(proof):
        return
    for i, k in pairs.items():
        label = labels[i]
        if (
            words[i].source_region_id
            or label.token_count != 1
            or label.reason not in {"token_edit_error", "all_native_tokens_equal"}
            or labels[i].tokens[0].text != words[i].text
            or not _fits(words[i].bbox, proof[k][0])
        ):
            return
        token = label.tokens[0]
        if token.operation != "insert" and not (
            token.reference_id == region.region_id
            and token.reference_page == region.page
            and token.reference_token_index in range(len(spans))
            and refs[indices[token.reference_token_index]].unit_id == label.unit_id
        ):
            return
    for j, span in spans.items():
        ref = refs[j]
        counts["reference_" + ref.operation] -= 1
        counts["reference_equal"] += 1
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=words[span[0]].unit_id,
            predicted_token_index=0,
            continuation_unit_ids=tuple(words[n].unit_id for n in span[1:]),
            wrapped_text=ref.text if len(span) == 2 else None,
        )
        for n in span:
            counts["prediction_" + labels[n].tokens[0].operation] -= 1
            if labels[n].correctness == 0:
                counts.update(correct_units=1, incorrect_units=-1)
            counts["prediction_equal"] += 1
            _write(labels, n, refs[j], "exact_line_wrap" if len(span) == 2 else "all_native_tokens_equal")
            spatial.add(words[n].unit_id)


def _pairs(words, labels, pages):
    for i, a in enumerate(words):
        if a.page not in pages or not a.text.rstrip().endswith("-") or labels[i].reason != "token_edit_error":
            continue
        for n in range(i + 1, min(i + 9, len(words))):
            if words[n].page != a.page:
                break
            yield i, n


def recover(result, regions, words, sources, pages, printed):
    pages = set(result.trusted_pages).intersection(pages)
    tables = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages and r.category.casefold() == "table" and not r.uncertain and w._page_box(r.bbox)
    }
    if not tables:
        return result
    parents = result.source_assignments
    counts = Counter(result.accounting)
    labels, refs = list(result.labels), list(result.reference_tokens)
    spatial = set(result.spatial_unit_ids)
    if printed and not sources:
        for key, region in tables.items():
            if "<th" not in region.text.lower() or "-" not in region.text:
                continue
            indices = [j for j, r in enumerate(refs) if (r.page, r.region_id) == key]
            if any("-" in refs[j].text and refs[j].operation == "replace" for j in indices):
                _interleaved_header(
                    region, regions, words, indices, refs, labels, counts, spatial, printed.get(region.page)
                )
    cache, native, glyphs, raw = {}, {}, {}, {}
    replacements = {
        r.unit_id: j
        for j, r in enumerate(refs)
        if r.operation == "replace" and (r.page, r.region_id) in tables
    }
    for i, n in _pairs(words, labels, pages):
        a, b = words[i], words[n]
        pair = labels[i], labels[n]
        if any(label.reason != "token_edit_error" or label.token_count != 1 for label in pair):
            continue
        left, right = (label.tokens[0] for label in pair)
        if {left.operation, right.operation} != {"insert", "replace"}:
            continue
        owner, token = (a, left) if left.operation == "replace" else (b, right)
        j = replacements.get(owner.unit_id)
        if j is None:
            continue
        ref = refs[j]
        key = ref.page, ref.region_id
        region = tables[key]
        if (
            ref.page != a.page
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or (
                token.reference_page,
                token.reference_id,
                token.reference_token_index,
                token.reference_text,
            )
            != (*key, ref.token_index, ref.text)
            or (a.text.strip(), b.text.strip()) != (left.text, right.text)
            or not _spelling(left.text, right.text, ref.text)
            or not all(
                w._page_box(word.bbox) and overlap(region.bbox, word.bbox) >= 0.8 * area(word.bbox)
                for word in (a, b)
            )
        ):
            continue
        h1, h2 = a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1]
        step = (b.bbox[1] + b.bbox[3] - a.bbox[1] - a.bbox[3]) / (2 * max(h1, h2))
        if min(h1, h2) < 0.5 * max(h1, h2) or not 0.5 <= step <= 2.25:
            continue
        if key not in cache:
            cache[key] = _cells(region)
            raw[key] = _printed_words(region, cache[key]) if cache[key] else []
            glyphs[key] = _printed_text(region, (printed or {}).get(ref.page))
        cells = cache[key]
        position = _cell_at(cells, ref.token_index)
        if position is None:
            continue
        index, k = position
        cell = cells[index]
        if cell[k] != ref.text or any(
            _cells(replace(region, text=alt, alternatives=()))[: index + 1] != cells[: index + 1]
            for alt in region.alternatives
        ):
            continue
        competing = [
            other
            for other in regions
            if other is not region
            and other.page == ref.page
            and w._page_box(other.bbox)
            and any(overlap(other.bbox, word.bbox) >= 0.5 * area(word.bbox) for word in (a, b))
        ]
        verified = False
        if sources:
            if not parents:
                continue
            parent = parents[i].source_region_index
            if parent is None or any(
                p.tied_candidates != 1 or p.source_region_index != parent for p in (parents[i], parents[n])
            ):
                continue
            if sources[parent].page != ref.page:
                continue
            if parent not in native:
                native[parent] = _cells(sources[parent])
            table = native[parent]
            if len(cells) == len(table):
                candidates = [table[index]]
            else:
                variants = {
                    cell,
                    cell[:k] + (left.text, right.text) + cell[k + 1 :],
                    cell[:k] + (left.text + right.text,) + cell[k + 1 :],
                }
                candidates = [row for row in table if row in variants]
                if len(candidates) != 1:
                    continue
            if not any(
                ref.text in row
                or left.text + right.text in row
                or any(t == left.text and u == right.text for t, u in pairwise(row))
                for row in candidates
            ):
                continue
            if index < len(table) and table[index][:2] == (left.text, right.text):
                items = [
                    (n, word.text.strip())
                    for n, word in enumerate(words)
                    if parents[n].source_region_index == parent
                ]
                verified = _stacked(
                    cells,
                    index,
                    k,
                    table,
                    [t for n, t in items],
                    sum(n < i for n, t in items),
                    a,
                    b,
                )
        elif a.source_region_id or b.source_region_id:
            continue
        if n > i + 1:
            if competing or not _repeated_heading(raw[key], index, a, b, glyphs[key]):
                continue
            if any(
                not w._page_box(x.bbox)
                or not (pdf._same_line(a.bbox, x.bbox) or pdf._same_line(b.bbox, x.bbox))
                for x in words[i + 1 : n]
            ):
                continue
            if any(
                x.page == a.page
                and w._page_box(x.bbox)
                and x.unit_id != piece.unit_id
                and x.text == piece.text
                and _fits(x.bbox, piece.bbox)
                for piece in (a, b)
                for x in words
            ):
                continue
            verified = True
        anchored = (
            k > 0
            and k + 1 < len(cell)
            and 0 < j < len(refs) - 1
            and i > 0
            and i + 2 < len(labels)
            and all(
                r.operation == "equal" and r.unit_id == words[n].unit_id and (r.page, r.region_id) == key
                for r, n in ((refs[j - 1], i - 1), (refs[j + 1], i + 2))
            )
        )
        if competing and not (
            sources
            and anchored
            and cells.count(cell) == 1
            and len(candidates) == 1
            and all(
                q.category.casefold() == "paragraph"
                and not q.uncertain
                and not q.alternatives
                and ref.text.casefold() not in q.text.casefold()
                and area(q.bbox) > area(region.bbox)
                for q in competing
            )
        ):
            continue
        if (not verified or competing) and not (
            _printed_cell(raw[key], index, k, a, b, glyphs[key], anchored)
            or _repeated_heading(raw[key], index, a, b, glyphs[key])
        ):
            continue
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=a.unit_id,
            continuation_unit_ids=(b.unit_id,),
            wrapped_text=ref.text,
        )
        for pos in (i, n):
            _write(labels, pos, refs[j], "exact_line_wrap")
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-1,
            prediction_insert=-1,
            reference_equal=1,
            reference_replace=-1,
        )
    return replace(
        result,
        labels=tuple(labels),
        reference_tokens=tuple(refs),
        accounting=dict(counts),
        spatial_unit_ids=tuple(item.unit_id for item in labels if item.unit_id in spatial),
    )
