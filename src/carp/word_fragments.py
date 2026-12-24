import html
import re
from collections import Counter
from dataclasses import replace
from itertools import pairwise

from bs4 import BeautifulSoup

from carp import table_wraps, word_boundaries, word_print
from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.scoring.pulse.text.cells import CELL_TAGS, PARSER
from carp.scoring.pulse.text.clean import text as clean_text
from carp.study import word_positions as pdf

_MARKS = ".,;:!?()-[]%/&+"


def _spans(result, words, center, ref, *, address=False):
    def part(i):
        label = result.labels[i]
        raw = words[i].text.strip()
        return (
            label.page == ref.page
            and label.reason == "token_edit_error"
            and label.token_count == 1
            and label.tokens[0].operation == ("replace" if i == center else "insert")
            and (
                label.tokens[0].text == raw
                or (address and raw[-1:] in w._TERMINAL_PUNCTUATION and label.tokens[0].text == raw[:-1])
            )
            and w._page_box(words[i].bbox)
        )

    if not part(center) or not any(c.isalnum() for c in ref.text):
        return
    limit = 8 if address else 4
    for start in range(center, max(-1, center - limit), -1):
        if not part(start):
            break
        text = ""
        for end in range(start, min(len(words), start + limit)):
            if not part(end):
                break
            token = words[end].text.strip()
            text += token
            if not ref.text.startswith(text):
                break
            if text == ref.text and end >= center and end > start:
                yield range(start, end + 1)


def _adjacent(a, b):
    height = max(pdf._height(a), pdf._height(b))
    return (
        a[0] < b[0]
        and a[2] < b[2]
        and -0.5 * min(a[2] - a[0], b[2] - b[0]) <= b[0] - a[2] <= 0.5 * height
        and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(pdf._height(a), pdf._height(b))
    )


def _anchored(labels, i, ref, delta):
    if not 0 <= i < len(labels):
        return False
    label = labels[i]
    return (
        label.reason == "all_native_tokens_equal"
        and label.token_count == 1
        and label.page == ref.page
        and label.tokens[0].reference_id == ref.region_id
        and label.tokens[0].reference_token_index == ref.token_index + delta
    )


def _wrapped_sign(words, parts, ref, previous, left):
    if (
        not left
        or len(parts) != 2
        or not previous
        or not previous.startswith("[")
        or not re.fullmatch(r"[+-](?:\d+)?\.\d+\]", ref.text)
        or words[parts.start].text != ref.text[0]
    ):
        return False
    a, sign, b = (word.bbox for word in words[parts.start - 1 : parts.stop])
    return (
        w._page_box(a)
        and _adjacent(a, sign)
        and a[0] <= b[0] < b[2] <= sign[2]
        and 0.5 * pdf._height(a) <= b[1] - a[1] <= 2 * pdf._height(a)
    )


def _same_line(group, words):
    if not all(_adjacent(a.bbox, b.bbox) for a, b in pairwise(group)):
        return False
    first, last = group[0], group[-1]
    return not any(
        other.page == first.page
        and w._page_box(other.bbox)
        and first.bbox[0] < (other.bbox[0] + other.bbox[2]) / 2 < last.bbox[2]
        and pdf._same_line(first.bbox, other.bbox)
        and other not in group
        for other in words
    )


def _printed(group, page):
    if not word_print._valid(page):
        return False
    return all(
        "".join(pdf._visible(g[0]) for g in page if pdf._interior(g, word.bbox)) == word.text
        for word in group
    )


def _printed_wrap(region, page, ref, group, before, after):
    text, chars = table_wraps._printed_text(region, page)
    token = pdf._visible(ref.text)
    if not token or token not in text:
        return False
    prefix = pdf._visible(before.text) if before else ""
    suffix = pdf._visible(after.text) if after else ""
    if text.count(token) == 1:
        start = text.index(token)
    elif text.count(prefix + token + suffix) == 1:
        start = text.index(prefix + token + suffix) + len(prefix)
    else:
        return False
    split = start + len(pdf._visible(group[0].text))
    end = start + len(token)
    if not start < split < end:
        return False
    a = pdf._word(table_wraps._glyphs(chars[start:split]))
    b = pdf._word(table_wraps._glyphs(chars[split:end]))
    return (
        a
        and b
        and not pdf._same_line(a, b)
        and 0 < b[1] - a[1] <= 2.5 * max(pdf._height(a), pdf._height(b))
        and table_wraps._fits(group[0].bbox, a)
        and table_wraps._fits(group[1].bbox, b)
    )


def _printed_break(region, regions, words, left, right, page):
    for other in regions:
        if other.page != region.page or other is region:
            continue
        if not pdf._box(other.bbox):
            return False
        if other.category.casefold() == "other" and area(other.bbox) > 10 * area(region.bbox):
            if not other.uncertain and not other.alternatives and left.text + right.text not in other.text:
                continue
        if overlap(other.bbox, left.bbox) or overlap(other.bbox, right.bbox):
            return False

    text, chars = table_wraps._printed_text(region, page)
    if not chars:
        return False
    runs = []
    for piece in (left, right):
        indices = [n for n, glyph in enumerate(chars) if pdf._interior(glyph, piece.bbox)]
        if not indices:
            return False
        start, end = indices[0], indices[-1] + 1
        if end - start != len(indices) or text[start:end] != pdf._visible(piece.text):
            return False
        ink = pdf._word(table_wraps._glyphs(chars[start:end]))
        if (
            not ink
            or not pdf._same_line(ink, piece.bbox)
            or not (table_wraps._fits(piece.bbox, ink) or piece.text in {"-", "+"})
        ):
            return False
        if any(
            other is not piece
            and other.page == region.page
            and pdf._box(other.bbox)
            and overlap(ink, other.bbox) >= 0.5 * min(area(ink), area(other.bbox))
            and (table_wraps._fits(other.bbox, ink) or piece.text in other.text)
            for other in words
        ):
            return False
        runs.append((start, end, ink))
    (x, split, a), (resume, y, b) = runs
    return (
        split == resume
        and not pdf._same_line(a, b)
        and b[0] < a[2]
        and 0 < b[1] - a[1] <= 2 * max(pdf._height(a), pdf._height(b))
        and (not x or not pdf._touch(chars[x - 1], chars[x]))
        and (y == len(chars) or not pdf._touch(chars[y - 1], chars[y]))
    )


def _literal_break(result, regions, words, sources, cells, region, ref, parts, page):
    if (
        len(parts) != 2
        or not page
        or not pdf._box(region.bbox)
        or region.alternatives
        or not _anchored(result.labels, parts.start - 1, ref, -1)
    ):
        return False
    left, right = words[parts.start : parts.stop]
    if (
        pdf._same_line(left.bbox, right.bbox)
        or left.text + right.text != ref.text
        or any(overlap(region.bbox, wd.bbox) < 0.75 * area(wd.bbox) for wd in (left, right))
    ):
        return False
    parents = result.source_assignments[parts.start : parts.stop]
    if parents and (
        parents[0].source_region_index != parents[1].source_region_index
        or any(p.tied_candidates > 1 for p in parents)
    ):
        return False
    index = parents[0].source_region_index if parents else None
    source = sources[index] if sources and index is not None else None
    if sources and source is None:
        if (
            not _anchored(result.labels, parts.stop, ref, 1)
            or any(
                a.source_region_index is not None
                for a in result.source_assignments[parts.start - 1 : parts.stop + 1]
            )
            or any(
                s.page == region.page
                and pdf._box(s.bbox)
                and (overlap(s.bbox, left.bbox) or overlap(s.bbox, right.bbox))
                for s in sources
            )
        ):
            return False
    if source and (
        not source.text
        or not pdf._box(source.bbox)
        or any(overlap(wd.bbox, source.bbox) < 0.7 * area(wd.bbox) for wd in (left, right))
    ):
        return False
    if region.category.casefold() == "table":
        if not source:
            return False
        table, protected = cells(region)
        native, _ = cells(source)
        pos = table_wraps._cell_at(table, ref.token_index)
        if not pos or len(native) != len(table):
            return False
        cell, k = pos
        expected = table[cell]
        split = expected[:k] + (left.text, right.text) + expected[k + 1 :]
        if cell in protected or native[cell] not in (expected, split):
            return False
    elif (
        region.category.casefold() not in {"paragraph", "list_item", "text", "caption"}
        or LITERAL_MARKUP.search(region.text)
        or (re.fullmatch(r"[0-9]{1,2}-", left.text) and right.text.isalpha())
        or (
            source
            and (
                "<table" in source.text.lower()
                or not (
                    _native_phrase(source, cells, (left.text, right.text), ref.text)
                    or (ref.text.startswith(("https://", "http://")) and f"[{ref.text}](" in source.text)
                )
            )
        )
    ):
        return False
    return _printed_break(region, regions, words, left, right, page)


def _native_phrase(source, cells, raw, target, previous=None):
    values, _ = cells(source)
    phrases = [raw, (target,)]
    if previous:
        phrases = [(previous, *phrase) for phrase in phrases]
    return any(
        block[n : n + len(phrase)] == phrase
        for block in values
        for n in range(len(block))
        for phrase in phrases
    )


def _owned(group, region, regions, minimum, *, printed_address=False):
    for other in regions:
        if other.page != region.page:
            continue
        if not w._page_box(other.bbox):
            return False
        shares = [overlap(word.bbox, other.bbox) / area(word.bbox) for word in group]
        if other is region:
            if min(shares) < minimum:
                return False
        elif max(shares) >= 0.4:
            if (
                printed_address
                and other.category.casefold() == "other"
                and not other.uncertain
                and not other.alternatives
                and other.text.isalpha()
                and area(other.bbox) > 10 * area(region.bbox)
            ):
                continue
            return False

    return True


_ADDRESS = re.compile(
    r"\(?(?:(?:https?://|[\w.+-]+@)[\w-]+(?:\.[\w-]+)+|"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}/[a-z0-9])",
    re.I,
)
_ADDRESS_ROLES = {"paragraph", "text", "footnote", "page_footer", "list_item", "form_field"}


def _printed_address(region, page, group, spelling):
    text, chars = table_wraps._printed_text(region, page)
    pieces = [word.text.strip() for word in group]
    if "/" in spelling and spelling not in text:
        for i, (left, right) in enumerate(pairwise(pieces)):
            if left.endswith("-") and left[-2:-1].isalpha() and right[:1].isalpha():
                pieces[i] = left[:-1]
        spelling = "".join(pieces)
    start = text.find(spelling)
    end = start + len(spelling)
    if (
        start < 0
        or start != text.rfind(spelling)
        or (start and pdf._touch(chars[start - 1], chars[start]))
        or (end < len(chars) and pdf._touch(chars[end - 1], chars[end]))
    ):
        return False
    run = chars[start:end]
    if "".join(g[0] for g in run) != spelling:
        return False
    for a, b in pairwise(run):
        if pdf._same_line(a[2], b[2]):
            if not pdf._touch(a, b):
                return False
        elif not 0 < b[2][1] - a[2][1] <= 2.5 * max(pdf._height(a[2]), pdf._height(b[2])):
            return False
    for word, piece in zip(group, pieces, strict=True):
        stop = start + len(piece)
        if piece != word.text.strip():
            last, following = chars[stop - 1][2], chars[stop][2]
            if pdf._same_line(last, following) or following[0] >= last[0]:
                return False
        box = pdf._word(table_wraps._glyphs(chars[start:stop]))
        if not box or not pdf._same_line(word.bbox, box) or not table_wraps._fits(word.bbox, box):
            return False
        start = stop
    return True


def _address(result, regions, words, sources, region, ref, center, page):
    if (
        not page
        or not _ADDRESS.match(ref.text)
        or not pdf._box(region.bbox)
        or region.category.casefold() not in _ADDRESS_ROLES
        or region.alternatives
        or LITERAL_MARKUP.search(region.text)
    ):
        return None
    text = clean_text(region.text)
    tokens = w._tokens(text)
    if ref.token_index >= len(tokens) or tokens[ref.token_index].text != ref.text:
        return None
    token = tokens[ref.token_index]
    spelling = text[token.start : token.end]
    if spelling != ref.text:
        selected = [
            t.text for t in result.reference_tokens if t.page == ref.page and t.region_id == ref.region_id
        ]
        if [t.text for t in tokens] != selected:
            return None
    for parts in _spans(result, words, center, replace(ref, text=spelling), address=True):
        group = words[parts.start : parts.stop]
        left = _anchored(result.labels, parts.start - 1, ref, -1)
        right = _anchored(result.labels, parts.stop, ref, 1)
        if not (left or right) or not _owned(group, region, regions, 0.75, printed_address=True):
            continue
        if any(
            other.page == ref.page
            and other not in group
            and pdf._box(other.bbox)
            and any(other.text == part.text and table_wraps._fits(other.bbox, part.bbox) for part in group)
            for other in words
        ):
            continue
        if sources:
            parents = result.source_assignments[parts.start : parts.stop]
            index = parents[0].source_region_index
            if index is None or any(
                p.tied_candidates != 1 or p.source_region_index != index for p in parents
            ):
                continue
            source = sources[index]
            if (
                not source.text
                or not pdf._box(source.bbox)
                or LITERAL_MARKUP.search(source.text)
                or spelling not in clean_text(source.text).split()
                or any(overlap(wd.bbox, source.bbox) < 0.7 * area(wd.bbox) for wd in group)
            ):
                continue
        elif any(word.source_region_id is not None for word in group):
            continue
        if _printed_address(region, page, group, spelling):
            return parts, spelling
    return None


def _literal_cells(region, cells):
    if not cells or not LITERAL_MARKUP.search(region.text):
        return set()
    soup = BeautifulSoup(region.text, PARSER)
    try:
        nodes = [node for node in soup.find_all(CELL_TAGS) if node.decode_contents().strip()]
        if len(nodes) != len(cells):
            return set(range(len(cells)))
        return {
            i for i, node in enumerate(nodes) if LITERAL_MARKUP.search(html.unescape(node.decode_contents()))
        }
    finally:
        soup.decompose()


def _supported(result, regions, words, sources, cells, region, ref, parts, page):
    i, end = parts.start, parts.stop
    group = words[i:end]
    left = _anchored(result.labels, i - 1, ref, -1)
    right = _anchored(result.labels, end, ref, 1)
    if not (left or right) or LITERAL_MARKUP.search(ref.text):
        return False
    is_table = region.category.casefold() == "table"
    wrapped = len(group) == 2 and not pdf._same_line(group[0].bbox, group[1].bbox)
    slash_wrap = (
        wrapped
        and sources
        and left
        and group[0].text.endswith("/")
        and region.category.casefold() in {"paragraph", "list_item", "text", "caption"}
        and not region.alternatives
        and not LITERAL_MARKUP.search(region.text)
    )
    minimum = 0.75 if is_table or slash_wrap else 0.8
    if not _owned(group, region, regions, 0.7 if left and right else minimum):
        return False

    source = None
    if sources:
        parents = result.source_assignments[i:end]
        index = parents[0].source_region_index
        if index is None or any(p.tied_candidates != 1 or p.source_region_index != index for p in parents):
            return False
        source = sources[index]
        if (
            not source.text
            or not w._page_box(source.bbox)
            or any(overlap(wd.bbox, source.bbox) < 0.7 * area(wd.bbox) for wd in group)
        ):
            return False
    elif any(word.source_region_id is not None for word in group):
        return False

    raw = tuple(word.text.strip() for word in group)
    if is_table:
        table, protected = cells(region)
        pos = table_wraps._cell_at(table, ref.token_index)
        if pos is None:
            return False
        row, k = pos
        cell = table[row]
        if row in protected or cell[k] != ref.text:
            return False
        previous = cell[k - 1] if k else None
        if _wrapped_sign(words, parts, ref, previous, left):
            return not source or _native_phrase(source, cells, raw, ref.text, previous)
        if not ((k and left) or (k + 1 < len(cell) and right)):
            if not ((k == 0 and left) or (k == len(cell) - 1 and right)):
                return False
            if sum(block.count(ref.text) for block in table) != 1:
                return False
            if not source and not _printed(group, page):
                return False
        elif not source and not (left and right):
            return False
    if wrapped:
        if is_table and (not k or not source):
            return False
        if source and not _native_phrase(source, cells, raw, ref.text):
            return False
        if not all(any(c.isalpha() for c in part) for part in raw):
            return False
        return _printed_wrap(
            region, page, ref, group, words[i - 1] if left else None, words[end] if right else None
        )
    if (
        (not is_table and any(LITERAL_MARKUP.search(text) for text in (region.text, *region.alternatives)))
        or re.search(r"@|://|www\.", ref.text, re.I)
        or re.search(r"\d(?:[.,] | [.,] ?)\d", " ".join(raw))
    ):
        return False
    if not all(a[-1] in _MARKS or b[0] in _MARKS for a, b in pairwise(raw)):
        return False
    if not is_table and not source and not (left and right) and not _printed(group, page):
        return False
    if source and not _native_phrase(source, cells, raw, ref.text):
        return False
    return _same_line(group, words)


def recover(result, regions, words, pages, sources=None, header_glyphs=None):
    if not pages or not result.accounting.get("prediction_insert"):
        return result
    by_id = {label.unit_id: i for i, label in enumerate(result.labels)}
    chosen = {(page, rid): k for page, rid, k in result.selected_readings}
    targets = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages and not r.uncertain and r.category.casefold() != "code"
    }
    cache = {}

    def cells(block):
        if id(block) not in cache:
            reading = chosen.get((block.page, block.region_id)) if isinstance(block, w.ReferenceRegion) else 0
            selected = replace(block, text=block.alternatives[reading - 1]) if reading else block
            values = table_wraps._cells(selected)
            if isinstance(block, w.SourceRegion) and not re.search(r"<table\b", block.text, re.I):
                values = [tuple(word_boundaries._tokens(block, "paragraph"))]
            protected = _literal_cells(selected, values) if isinstance(block, w.ReferenceRegion) else set()
            cache[id(block)] = values, protected
        return cache[id(block)]

    proposals = []
    for j, ref in enumerate(result.reference_tokens):
        region = targets.get((ref.page, ref.region_id))
        if (
            not region
            or ref.operation != "replace"
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.wrapped_text
            or ref.superscript_text
        ):
            continue
        page = (header_glyphs or {}).get(ref.page)
        center = by_id[ref.unit_id]
        if address := _address(result, regions, words, sources, region, ref, center, page):
            proposals.append((j, *address))
            continue
        for parts in _spans(result, words, center, ref):
            if _supported(result, regions, words, sources, cells, region, ref, parts, page) or _literal_break(
                result, regions, words, sources, cells, region, ref, parts, page
            ):
                proposals.append((j, parts, ref.text))

    if not proposals:
        return result
    claims = Counter(i for _, parts, _ in proposals for i in parts)
    counts = Counter(result.accounting)
    labels, refs = list(result.labels), list(result.reference_tokens)
    for j, parts, spelling in proposals:
        if any(claims[i] != 1 for i in parts):
            continue
        refs[j] = replace(
            refs[j],
            text=spelling,
            operation="equal",
            unit_id=labels[parts.start].unit_id,
            continuation_unit_ids=tuple(labels[i].unit_id for i in parts[1:]),
        )
        for i in parts:
            word_boundaries._write(labels, i, refs[j], "exact_fragments")
            token = labels[i].tokens[0]
            if token.text != words[i].text.strip():
                labels[i] = replace(labels[i], tokens=(replace(token, text=words[i].text.strip()),))
        n = len(parts)
        counts.update(
            prediction_insert=1 - n,
            prediction_replace=-1,
            prediction_equal=n,
            reference_replace=-1,
            reference_equal=1,
            incorrect_units=-n,
            correct_units=n,
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
