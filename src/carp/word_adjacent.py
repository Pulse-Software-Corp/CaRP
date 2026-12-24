import html
import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

from carp import table_wraps, word_print
from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.study import word_positions as pdf

_PROSE = {
    "text",
    "paragraph",
    "caption",
    "title",
    "section_header",
    "list_item",
    "footnote",
    "form_field",
    "page_header",
    "page_footer",
    "signature",
}


def _inside(box, region, peers):
    if not w._page_box(box) or not w._page_box(region.bbox):
        return False
    size = area(box)
    if any(
        not w._page_box(peer.bbox) or overlap(box, peer.bbox) >= 0.2 * size
        for peer in peers
        if peer.region_id != region.region_id
    ):
        return False
    if overlap(box, region.bbox) >= 0.8 * size:
        return True
    x, y, r, b = box
    left, top, right, bottom = region.bbox
    return (
        min(r, right) - max(x, left) >= 0.95 * (r - x)
        and top <= (y + b) / 2 <= bottom
        and min(bottom, b) - max(top, y) >= 0.8 * (bottom - top)
        and bottom - top >= 0.5 * (b - y)
    )


def _punctuation(left, right):
    if right == ":":
        return bool(re.fullmatch(r"[\w()/.-]+[)?]?", left)) and any(c.isalpha() for c in left)
    if right in (".", ",", ";", "!", "?"):
        return len(left) >= 3 and left.isalpha()
    if right == ")":
        return any(c.isalpha() for c in left) and (left.endswith(("(", ".", '"')) or left.startswith("("))
    if right == "]":
        return "[" in left and not left.endswith("]") and any(c.isalnum() for c in left)
    if right == '"':
        return left.isalpha() and len(left) >= 2
    if left in ("«", '"', "(", "•"):
        return len(right) >= 2 and right.isalpha()
    return False


def _literal_count(text, pair):
    visible = html.unescape(re.sub(r"<[^>]*>", "\n", text))
    visible = re.sub(r"(?<!\S)(\*{1,2})([^*\n]+)\1(?!\S)", r"\2", visible)
    phrase = r"(?<!\S)" + r"[ \t\u00a0]+".join(map(re.escape, pair)) + r"(?!\S)"
    return len(re.findall(phrase, visible))


def _cell_pair(region, first, pair, refs, words, i, cache):
    key = region.page, region.region_id
    if key not in cache:
        cells = table_wraps._cells(region)
        cache[key] = table_wraps._printed_words(region, cells) if cells else []
    cells = cache[key]
    pos = table_wraps._cell_at(cells, refs[first].token_index)
    if pos is None:
        return None
    cell, offset = pos
    if cells[cell][offset : offset + 2] != pair:
        return None
    occurrences = sum(c[k : k + 2] == pair for c in cells for k in range(len(c) - 1))
    if _literal_count(region.text, pair) != occurrences:
        return None
    left, right = pair
    if cells[cell] == pair and occurrences != 1:
        return None
    if cells[cell] == pair and (
        (left in {"+", "-"} and re.fullmatch(r"\d+(?:[.,]\d+)?", right))
        or (re.fullmatch(r"[1-9]\d{0,2}", left) and re.fullmatch(r"\d{3}(?:[.,]\d+)?", right))
    ):
        return True
    abbreviation = left.isdecimal() and re.fullmatch(r"[a-z]o\.", right)
    if not (abbreviation or _punctuation(*pair)):
        return False
    if offset + 2 < len(cells[cell]) and cells[cell][offset + 2] == right:
        return None
    if not abbreviation and (cells[cell] == pair or sum(c.count(left) for c in cells) == 1):
        return True
    for delta, relative in ((-1, -1), (1, 2)):
        if not (
            0 <= i + delta < len(words)
            and 0 <= offset + relative < len(cells[cell])
            and 0 <= first + relative < len(refs)
        ):
            continue
        neighbor = refs[first + relative]
        if (
            (neighbor.page, neighbor.region_id, neighbor.token_index)
            == (*key, refs[first].token_index + relative)
            and neighbor.operation == "equal"
            and neighbor.unit_id == words[i + delta].unit_id
            and words[i + delta].text.strip() == cells[cell][offset + relative]
            and neighbor.text.isalpha()
        ):
            phrase = (neighbor.text, *pair) if delta < 0 else (*pair, neighbor.text)
            if sum(c[k : k + 3] == phrase for c in cells for k in range(len(c) - 2)) == 1:
                return True
    return False


def _printed_gap(word, words, region, refs, first, printed):
    page = (printed or {}).get(region.page)
    text, chars = table_wraps._printed_text(region, page)
    if not text:
        return False
    tokens = [pdf._visible(r.text) for r in refs if (r.page, r.region_id) == (region.page, region.region_id)]
    left, right = refs[first : first + 2]
    if any(pdf._visible(t.text) != t.text for t in (left, right)):
        return False
    start = sum(len(t) for t in tokens[: left.token_index])
    end = start + len(left.text) + len(right.text)
    offset = word_print._locate(start, end, "".join(tokens), text)
    if offset is None:
        return False
    expected = chars[offset : offset + end - start]
    ink = [g for g in page if pdf._interior(g, word.bbox)]
    if (
        len(ink) != end - start
        or expected != ink
        or "".join(g[0] for g in ink) != word.text.strip()
        or not pdf._word(ink)
        or pdf._touch(ink[len(left.text) - 1], ink[len(left.text)])
    ):
        return False
    return not any(
        peer is not word
        and peer.page == word.page
        and peer.bbox
        and any(pdf._interior(g, peer.bbox) for g in ink)
        for peer in words
    )


def _proposals(result, regions, words, pages, printed):
    by_page = defaultdict(dict)
    readings = {(page, rid): index for page, rid, index in result.selected_readings}
    for region in regions:
        if region.page in pages:
            index = readings.get((region.page, region.region_id), 0)
            if region.alternatives:
                region = replace(region, text=(region.text, *region.alternatives)[index], alternatives=())
            by_page[region.page][region.region_id] = region
    refs = result.reference_tokens
    anchors = {
        r.unit_id: j for j, r in enumerate(refs) if r.operation == "replace" and r.predicted_token_index == 0
    }
    cache = {}
    for i, (word, label) in enumerate(zip(words, result.labels, strict=True)):
        j = anchors.get(word.unit_id)
        if (
            j is None
            or word.page not in pages
            or label.reason != "token_edit_error"
            or label.token_count != 1
        ):
            continue
        ref, token = refs[j], label.tokens[0]
        region = by_page[word.page].get(ref.region_id)
        if (
            not region
            or region.uncertain
            or LITERAL_MARKUP.search(region.text)
            or ref.page != word.page
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or ref.wrapped_text
            or ref.superscript_text
            or token.operation != "replace"
            or (token.reference_page, token.reference_id, token.reference_token_index)
            != (ref.page, ref.region_id, ref.token_index)
        ):
            continue
        for k in (j - 1, j + 1):
            if not 0 <= k < len(refs):
                continue
            other = refs[k]
            if (
                other.operation != "delete"
                or other.unit_id is not None
                or other.suffix_unit_id
                or other.continuation_unit_ids
                or other.wrapped_text
                or other.superscript_text
                or (other.page, other.region_id, other.token_index)
                != (ref.page, ref.region_id, ref.token_index + k - j)
            ):
                continue
            first = min(k, j)
            pair = refs[first].text, refs[first + 1].text
            if "".join(pair) != word.text.strip() or not _inside(
                word.bbox, region, by_page[word.page].values()
            ):
                continue
            category = region.category.casefold().replace("-", "_")
            if category == "table":
                exact = _cell_pair(region, first, pair, refs, words, i, cache)
                if exact is None:
                    continue
            elif category in _PROSE | {"code"} and _literal_count(region.text, pair) == 1:
                group = [r.text for r in refs if (r.page, r.region_id) == (region.page, region.region_id)]
                if sum((left, right) == pair for left, right in pairwise(group)) != 1:
                    continue
                exact = category != "code" and _punctuation(*pair)
            else:
                continue
            if exact or _printed_gap(word, words, region, refs, first, printed):
                yield i, range(first, first + 2), exact


def _spacing_error(labels, refs, i, span, counts):
    label = labels[i]
    tokens = []
    for index, j in enumerate(span):
        ref = refs[j]
        refs[j] = replace(ref, operation="replace", unit_id=label.unit_id, predicted_token_index=index)
        tokens.append(
            w.TokenAlignment(index, ref.text, "replace", ref.region_id, ref.page, ref.token_index, ref.text)
        )
    labels[i] = replace(
        label, reason="joined_word_spacing", token_count=2, incorrect_tokens=2, tokens=tuple(tokens)
    )
    counts.update(native_normalized_tokens=1, prediction_replace=1, reference_replace=1, reference_delete=-1)


def recover(result, regions, words, pages, header_glyphs, *, join_tokens):
    if not pages or not result.accounting.get("reference_delete"):
        return result
    proposals = list(_proposals(result, regions, words, pages, header_glyphs))
    if not proposals:
        return result
    claims = Counter(j for _, span, _ in proposals for j in span)
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    for i, span, exact in proposals:
        if all(claims[j] == 1 for j in span):
            apply = join_tokens if exact else _spacing_error
            apply(labels, refs, i, span, counts)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
