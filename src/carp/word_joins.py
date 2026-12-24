import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

from rapidfuzz.distance import Levenshtein

from carp import (
    author_markers,
    caption_lines,
    reference_wraps,
    table_markers,
    table_order,
    table_wraps,
    word_adjacent,
    word_alignment,
    word_boundaries,
    word_cell_order,
    word_columns,
    word_controls,
    word_fields,
    word_fragments,
    word_headers,
    word_interleaving,
    word_omissions,
    word_page_links,
    word_print,
    word_region_edges,
    word_sequences,
    word_wraps,
)
from carp.placeholders import native_arguments, visible_arguments
from carp.prose_dashes import LITERAL_MARKUP, PLAIN_FRACTION, fold_dashes, fold_dots
from carp.scoring.pulse.geometry import area, overlap
from carp.scoring.pulse.text.clean import text as clean_text
from carp.study import word_positions as pdf

PROTOCOL = f"{word_alignment.PROTOCOL}_joins_v6"
_PROSE = {"text", "paragraph", "caption", "title", "section_header", "list_item"}


def _bracketed_number(pieces):
    match pieces:
        case ["[", number] | [number, "]"] | ["[", number, "]"]:
            return bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?", number))
    return False


def _same_cell(region, index, pieces):
    cells = table_wraps._cells(region)
    position = table_wraps._cell_at(cells, index)
    if position is None:
        return False
    cell, start = position
    printed = table_wraps._printed_words(region, cells)
    return printed[cell][start : start + len(pieces)] == tuple(pieces)


def _slash_cell(region, index, pieces):
    if len(pieces) != 2 or not pieces[0].isalpha() or pieces[1] != "/":
        return False
    cells = table_wraps._cells(region)
    position = table_wraps._cell_at(cells, index)
    if not position or position[1] != 0:
        return False
    cell = cells[position[0]]
    return (
        len(cell) == 3
        and cell[:2] == tuple(pieces)
        and cell[2].isdecimal()
        and cells.count(cell) == 1
        and table_wraps._printed_words(region, cells)[position[0]] == cell
    )


def _slash_readings(region):
    if region.category.casefold().replace("-", "_") not in {"page_header", "page_footer"}:
        return False
    readings = (region.text, *region.alternatives)
    return len({re.sub(r"[ \t\u00a0]*/[ \t\u00a0]*", "/", s) for s in readings}) == 1


def _watermark(region):
    return (
        region.category.casefold() == "other"
        and not region.uncertain
        and not region.alternatives
        and region.text.isalpha()
        and word_alignment._page_box(region.bbox)
        and area(region.bbox) > 0.8
    )


def _spans(refs, anchor, region, raw, *, displaced=None):
    for count in (2, 3):
        for first in range(max(0, anchor - count + 1), min(anchor + 1, len(refs) - count + 1)):
            indices = range(first, first + count)
            if any(
                refs[i].page != region.page
                or refs[i].region_id != region.region_id
                or refs[i].token_index != refs[anchor].token_index + i - anchor
                or (i not in (anchor, displaced) and refs[i].operation != "delete")
                for i in indices
            ):
                continue
            pieces = [refs[i].text for i in indices]
            if "".join(pieces) != raw:
                continue
            letters = len(raw) >= 5 and all(s.isalpha() for s in pieces) and max(map(len, pieces)) >= 3
            mark = (
                count == 2
                and len(pieces[0]) >= 3
                and pieces[0].isalpha()
                and pieces[1] in {".", ",", ";", ":", "?", "!"}
            )
            bracket = displaced is None and _bracketed_number(pieces)
            category = region.category.casefold().replace("-", "_")
            if category == "table":
                if displaced is None and _slash_cell(region, refs[first].token_index, pieces):
                    yield indices
                    continue
                if not bracket or not _same_cell(region, refs[first].token_index, pieces):
                    continue
            else:
                if category == "page_header":
                    if (
                        displaced is not None
                        or count != 2
                        or "/" not in pieces
                        or not any(s.isdecimal() or s.rstrip(".,").isalpha() for s in pieces)
                        or LITERAL_MARKUP.search(region.text)
                    ):
                        continue
                elif category == "page_footer":
                    if (
                        displaced is not None
                        or count != 3
                        or pieces[1] != "/"
                        or LITERAL_MARKUP.search(region.text)
                    ):
                        continue
                elif not (letters or mark or bracket) or (category == "footnote" and not mark):
                    continue
                phrase = r"(?<!\S)" + r"[ \t\u00a0]+".join(map(re.escape, pieces)) + r"(?!\S)"
                visible = re.sub(r"<[^>]*>", "\n", region.text)
                if category == "page_header" and len(visible.splitlines()) == 1:
                    visible = clean_text(visible)
                if category == "page_footer" and not re.search(phrase + r"\s*\Z", visible):
                    continue
                if len(re.findall(phrase, visible)) != 1:
                    continue
            same = [t.text for t in refs if (t.page, t.region_id) == (region.page, region.region_id)]
            if sum(same[i : i + count] == pieces for i in range(len(same) - count + 1)) == 1:
                yield indices


def _caption_line_start(result, region, regions, words, i, span):
    refs = result.reference_tokens
    if (
        region.category.casefold() != "caption"
        or i == 0
        or i + 2 >= len(words)
        or span.start == 0
        or span.stop + 1 >= len(refs)
    ):
        return False
    for k, j in ((i - 1, span.start - 1), (i + 1, span.stop), (i + 2, span.stop + 1)):
        ref = refs[j]
        if (
            (ref.page, ref.region_id) != (region.page, region.region_id)
            or ref.operation != "equal"
            or ref.unit_id != words[k].unit_id
            or result.labels[k].reason != "all_native_tokens_equal"
            or result.labels[k].token_count != 1
        ):
            return False
    prev, box = words[i - 1].bbox, words[i].bbox
    left, top, right, bottom = region.bbox
    width = right - left
    if (
        not word_alignment._page_box(prev)
        or words[i - 1].page != region.page
        or overlap(prev, region.bbox) < 0.8 * area(prev)
        or prev[2] < right - 0.3 * width
        or abs(box[0] - left) > 0.1 * width
        or not top <= (prev[1] + prev[3]) / 2 < box[1]
        or (box[1] + box[3]) / 2 > bottom
    ):
        return False
    return _prose_neighbors(
        words[i : i + 3], result.source_assignments[i : i + 3], region, regions, words, first_minimum=0.4
    )


def _proposals(result, regions, words, pages):
    by_page = defaultdict(dict)
    readings = {(page, rid): index for page, rid, index in result.selected_readings}
    for region in regions:
        if region.page in pages:
            if region.alternatives and (region.category.casefold() == "table" or _slash_readings(region)):
                index = readings.get((region.page, region.region_id), 0)
                region = replace(region, text=(region.text, *region.alternatives)[index], alternatives=())
            by_page[region.page][region.region_id] = region
    refs = result.reference_tokens
    anchors = {
        ref.unit_id: i
        for i, ref in enumerate(refs)
        if ref.operation == "replace" and ref.predicted_token_index == 0
    }
    for i, (word, label) in enumerate(zip(words, result.labels, strict=True)):
        anchor = anchors.get(word.unit_id)
        if (
            anchor is None
            or word.page not in pages
            or not word.bbox
            or label.reason != "token_edit_error"
            or label.token_count != 1
        ):
            continue
        ref, token = refs[anchor], label.tokens[0]
        raw = word.text.strip()
        region = by_page[word.page].get(ref.region_id)
        category = region.category.casefold().replace("-", "_") if region else ""
        if (
            not region
            or region.uncertain
            or region.alternatives
            or category not in _PROSE | {"table", "footnote", "page_header", "page_footer"}
            or not region.bbox
            or ref.page != word.page
            or token.operation != "replace"
            or token.text != raw
            or (token.reference_page, token.reference_id, token.reference_token_index)
            != (ref.page, ref.region_id, ref.token_index)
        ):
            continue
        spans = list(_spans(refs, anchor, region, raw))
        if len(spans) != 1:
            continue
        if (
            category == "table"
            and raw.endswith("/")
            and not (
                word_fragments._anchored(result.labels, i + 1, refs[spans[0][-1]], 1)
                and words[i + 1].text == result.labels[i + 1].tokens[0].text
                and _prose_neighbors(
                    words[i : i + 2],
                    result.source_assignments[i : i + 2],
                    region,
                    regions,
                    words,
                    minimum=0.9,
                )
            )
        ):
            continue
        if category == "page_header" and not (
            region.bbox[0] <= word.bbox[0] < word.bbox[2] <= region.bbox[2]
            and word_fragments._anchored(result.labels, i - 1, refs[spans[0][0]], -1)
            and word_fragments._anchored(result.labels, i + 1, refs[spans[0][-1]], 1)
            and _prose_neighbors(
                words[i - 1 : i + 2],
                result.source_assignments[i - 1 : i + 2],
                region,
                regions,
                words,
                minimum=0.7,
            )
        ):
            continue
        peers = by_page[word.page]
        if category == "page_footer":
            numbers = {r.page for r in regions}
            peers = {rid: r for rid, r in peers.items() if not _watermark(r)}
            if (
                len(numbers) != max(numbers)
                or raw != f"{word.page}/{len(numbers)}"
                or region.bbox[1] < 0.8
                or not _prose_neighbors(
                    (word,), result.source_assignments[i : i + 1], region, peers.values(), words, minimum=0.7
                )
            ):
                continue
        size = area(word.bbox)
        mark = not refs[spans[0][-1]].text.isalpha()
        minimum, rival = (0.8, 0.2) if mark else (0.9, 0.5)
        if category in {"page_header", "page_footer"}:
            minimum, rival = 0.7, 0.2
        if not size:
            continue
        if (raw.startswith("[") or raw.endswith("]")) and region.bbox[0] <= word.bbox[0] < word.bbox[
            2
        ] <= region.bbox[2]:
            minimum = 0.75
        if overlap(word.bbox, region.bbox) < minimum * size and not (
            mark and _caption_line_start(result, region, regions, words, i, spans[0])
        ):
            continue
        if any(
            other != ref.region_id and (not peer.bbox or overlap(word.bbox, peer.bbox) >= rival * size)
            for other, peer in peers.items()
        ):
            continue
        yield i, spans[0]


def _join_tokens(labels, refs, i, span, counts):
    label = labels[i]
    deletions = sum(refs[j].operation == "delete" for j in span)
    tokens = []
    for ti, j in enumerate(span):
        ref = refs[j]
        refs[j] = replace(ref, operation="equal", unit_id=label.unit_id, predicted_token_index=ti)
        tokens.append(
            word_alignment.TokenAlignment(
                ti, ref.text, "equal", ref.region_id, ref.page, ref.token_index, ref.text
            )
        )
    n = len(tokens)
    labels[i] = replace(
        label,
        reason="exact_joined_tokens",
        correctness=1,
        token_count=n,
        incorrect_tokens=0,
        matched_tokens=n,
        tokens=tuple(tokens),
    )
    counts.update(
        correct_units=1,
        incorrect_units=-1,
        native_normalized_tokens=n - 1,
        prediction_replace=-1,
        prediction_equal=n,
        reference_replace=deletions - n,
        reference_delete=-deletions,
        reference_equal=n,
    )


def _wrap_anchors(i, start, j, words, labels, refs, parents, source, category):
    parent = parents[i].source_region_index
    target = refs[j]
    at_end = j + 1 == len(refs) or (refs[j + 1].page, refs[j + 1].region_id) != (
        target.page,
        target.region_id,
    )
    anchors = [(i - 2, start - 1), (i - 3, start - 2) if at_end else (i + 2, j + 1)]
    if any(
        not (0 <= a < len(words) and 0 <= b < len(refs))
        or labels[a].reason != "all_native_tokens_equal"
        or labels[a].token_count != 1
        or refs[b].unit_id != words[a].unit_id
        or refs[b].operation != "equal"
        or (refs[b].page, refs[b].region_id, refs[b].token_index)
        != (target.page, target.region_id, target.token_index + b - j)
        for a, b in anchors
    ):
        return False
    first = i - 3 if at_end else i - 2
    if any(
        words[k].page != target.page
        or parents[k].source_region_index != parent
        or parents[k].tied_candidates != 1
        for k in range(first, first + 5)
    ):
        return False
    native = word_boundaries._tokens(source, category)
    phrase = [r.text for r in refs[(start - 2 if at_end else start - 1) : start]] + [
        words[i - 1].text.strip(),
        target.text,
    ]
    if not at_end:
        phrase.append(refs[j + 1].text)
    hyphenated = phrase.copy()
    hyphenated[-1 if at_end else -2] = words[i].text + words[i + 1].text
    return sum(native[k : k + len(phrase)] in (phrase, hyphenated) for k in range(len(native))) == 1


def _displaced_wraps(pages, regions, words, sources, parents, labels, refs, counts):
    if not parents:
        return
    blocks = {(r.page, r.region_id): r for r in regions}
    replaced = {r.unit_id: j for j, r in enumerate(refs) if r.operation == "replace"}
    for i in range(2, len(words) - 1):
        prefix, left, right = words[i - 1 : i + 2]
        if left.page not in pages or not left.text.endswith(("-", "‐")):
            continue
        j = replaced.get(right.unit_id)
        if j is None or j < 2 or replaced.get(left.unit_id) != j - 1:
            continue
        prior, target = refs[j - 1 : j + 1]
        region = blocks[target.page, target.region_id]
        category = region.category.casefold().replace("-", "_")
        parent = parents[i].source_region_index
        group = labels[i - 1 : i + 2]
        if (
            category not in _PROSE
            or region.uncertain
            or region.alternatives
            or parent is None
            or any(label.token_count != 1 or label.reason != "token_edit_error" for label in group)
            or not all(
                word_boundaries._inside_region(word, region, regions) for word in (prefix, left, right)
            )
            or not word_alignment._word_neighbors(prefix, left)
            or not reference_wraps._spelling(group[1].tokens[0].text, group[2].tokens[0].text, target.text)
        ):
            continue
        source = sources[parent]
        if (
            not source.text
            or LITERAL_MARKUP.search(source.text)
            or LITERAL_MARKUP.search(region.text)
            or not reference_wraps._reset(left, right, source)
        ):
            continue
        mark = prior.text in {".", ",", ";", ":", "?", "!"}
        start = j - (2 if mark else 1)
        if not start or any(
            (r.page, r.region_id, r.token_index)
            != (target.page, target.region_id, target.token_index + k - j)
            or r.operation != "replace"
            or r.predicted_token_index != 0
            or r.continuation_unit_ids
            or r.suffix_unit_id
            for k, r in enumerate(refs[start : j + 1], start)
        ):
            continue
        raw = prefix.text.strip()
        if mark:
            if (
                refs[start].unit_id != prefix.unit_id
                or group[0].tokens[0].text != raw
                or list(_spans(refs, start, region, raw, displaced=j - 1)) != [range(start, j)]
            ):
                continue
        elif (
            group[0].tokens[0].operation != "insert"
            or not raw.isalpha()
            or not prior.text.isalpha()
            or min(len(raw), len(prior.text)) < 5
            or not 1 <= Levenshtein.distance(raw, prior.text, score_cutoff=2) <= 2
        ):
            continue
        if not _wrap_anchors(i, start, j, words, labels, refs, parents, source, category):
            continue
        if mark:
            _join_tokens(labels, refs, i - 1, range(start, j), counts)
        else:
            refs[j - 1] = replace(prior, unit_id=prefix.unit_id)
            word_boundaries._write(labels, i - 1, refs[j - 1], "token_edit_error")
            counts.update(prediction_insert=-1, prediction_replace=1)
        refs[j] = replace(
            target,
            operation="equal",
            unit_id=left.unit_id,
            continuation_unit_ids=(right.unit_id,),
            wrapped_text=target.text,
        )
        for k in (i, i + 1):
            word_boundaries._write(labels, k, refs[j], "exact_line_wrap")
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-2,
            reference_equal=1,
            reference_replace=-1,
        )


def _ordinal_spans(regions, pages):
    for region in regions:
        if (
            region.page not in pages
            or not region.bbox
            or region.uncertain
            or region.alternatives
            or region.category.casefold().replace("-", "_") not in _PROSE | {"form_field"}
            or not word_alignment._PROSE_SUP.search(region.text)
        ):
            continue
        parts = word_alignment._reference_parts(region, pages)
        for (_, index), target, cut in word_alignment._prose_superscripts(parts):
            if target[:cut].isdecimal() and target[cut:]:
                yield (region.page, region.region_id, index), (target[:cut], target[cut:])


def _ordinal_neighbors(regions, words, i, ref):
    group = words[i - 1 : i + 2]
    boxes = [word.bbox for word in group]
    if not all(map(word_alignment._page_box, boxes)):
        return False
    before, stem, suffix = boxes
    height = stem[3] - stem[1]

    def precedes(box):
        return (
            box
            and 0 <= stem[0] - box[2] <= height
            and min(box[3], stem[3]) - max(box[1], stem[1]) >= 0.75 * min(height, box[3] - box[1])
        )

    if (
        not precedes(before)
        or not 0 <= suffix[0] - stem[2] <= 0.5 * height
        or not suffix[1] <= stem[1] < suffix[3] <= stem[3]
        or suffix[3] - stem[1] < 0.5 * height
    ):
        return False
    for k, word in enumerate(words):
        if abs(k - i) <= 1 or word.page != ref.page or not word.bbox:
            continue
        if precedes(word.bbox) or any(
            overlap(word.bbox, box) >= 0.5 * min(area(word.bbox), area(box)) for box in boxes
        ):
            return False
    for region in regions:
        if region.page != ref.page:
            continue
        if not word_alignment._page_box(region.bbox):
            return False
        shares = [overlap(box, region.bbox) / area(box) for box in boxes]
        if region.region_id == ref.region_id:
            if min(shares) < 0.9:
                return False
        elif max(shares) >= 0.5:
            return False
    return True


def _repair_ordinals(pages, regions, words, sources, labels, refs, counts):
    spans = dict(_ordinal_spans(regions, pages))
    if not spans:
        return
    by_id = {w.unit_id: i for i, w in enumerate(words)}
    for j, ref in enumerate(refs):
        span = spans.get((ref.page, ref.region_id, ref.token_index))
        if not span or not ref.token_index or ref.operation != "replace" or ref.text != "".join(span):
            continue
        prev = refs[j - 1]
        i = by_id[ref.unit_id] - 1
        if i < 1 or prev.operation != "replace" or prev.unit_id != words[i].unit_id:
            continue
        group = words[i - 1 : i + 2]
        if any(w.page != ref.page for w in group):
            continue
        if sources:
            parents = sources[i - 1 : i + 2]
            if len({p.source_region_id for p in parents}) != 1 or any(
                p.tied_candidates != 1 for p in parents
            ):
                continue
        triple = labels[i - 1 : i + 2]
        if any(label.reason != "token_edit_error" or label.token_count != 1 for label in triple):
            continue
        free, stem, suffix = (label.tokens[0] for label in triple)
        if (
            free.operation != "insert"
            or stem.operation != "replace"
            or suffix.operation != "replace"
            or (stem.text, suffix.text) != span
            or [w.text.strip() for w in group] != [free.text, *span]
            or not free.text.isalpha()
            or not prev.text.isalpha()
            or free.text == prev.text
            or not _ordinal_neighbors(regions, words, i, ref)
        ):
            continue
        refs[j - 1] = replace(prev, unit_id=group[0].unit_id)
        labels[i - 1] = replace(
            triple[0],
            status="predicted",
            reference_ids=(prev.region_id,),
            tokens=(replace(stem, text=free.text),),
        )
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=group[1].unit_id,
            continuation_unit_ids=(group[2].unit_id,),
            superscript_text=ref.text,
        )
        for k, piece in enumerate(span, i):
            labels[k] = replace(
                labels[k],
                reason="exact_superscript",
                correctness=1,
                matched_tokens=1,
                incorrect_tokens=0,
                tokens=(replace(suffix, text=piece, operation="equal"),),
            )
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-1,
            prediction_insert=-1,
            reference_equal=1,
            reference_replace=-1,
        )


def _prose_neighbors(
    group, parents, region, regions, words, *, first_minimum=None, minimum=0.8, split=None, terminal=False
):
    if any(w.page != region.page or not word_alignment._page_box(w.bbox) for w in group):
        return False
    if parents and (
        len({p.source_region_id for p in parents}) > 1 or any(p.tied_candidates > 1 for p in parents)
    ):
        return False
    for left, right in pairwise(group):
        a, b = left.bbox, right.bbox
        height = max(a[3] - a[1], b[3] - b[1])
        pad = 0.1 * min(height, a[2] - a[0], b[2] - b[0]) if left is split else 0
        gap = 1.5 * height
        if terminal:
            width = b[2] - b[0]
            suffix = right.text.strip()
            percent = suffix.startswith("%")
            limit = len(suffix) + int(percent)
            if not (a[0] < b[0] and a[2] < b[2] and width <= limit * height):
                return False
            pad = min(0.75 * width, 0.35 * height)
            gap = (0.75 if percent else 0.35) * height
        if min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * height or not -pad <= b[0] - a[2] <= gap:
            return False
    left, right = group[0].bbox, group[-1].bbox
    ids = {w.unit_id for w in group}
    for word in words:
        if word.page != region.page or word.unit_id in ids or not word.bbox:
            continue
        x, y, r, b = word.bbox
        if left[0] < (x + r) / 2 < right[2] and max(left[1], right[1]) < (y + b) / 2 < min(left[3], right[3]):
            return False
    for other in regions:
        if other.page != region.page:
            continue
        if not word_alignment._page_box(other.bbox):
            return False
        shares = [overlap(other.bbox, w.bbox) / area(w.bbox) for w in group]
        if other.region_id == region.region_id:
            if shares[0] < (minimum if first_minimum is None else first_minimum) or any(
                share < minimum for share in shares[1:]
            ):
                return False
        elif max(shares) >= 0.5:
            return False
    return True


def _case_caption_edges(result, regions, words, sources, pages, labels, refs, counts):
    if not (pages and sources and counts["reference_delete"] and counts["prediction_insert"]):
        return
    parents = result.source_assignments
    members, groups = defaultdict(list), defaultdict(list)
    for i, parent in enumerate(parents):
        if words[i].page in pages and parent.source_region_index is not None:
            members[parent.source_region_index].append(i)
    for j, ref in enumerate(refs):
        groups[ref.page, ref.region_id].append(j)
    captions = {
        (r.page, r.region_id): r
        for r in regions
        if r.category.casefold() == "caption" and not (r.uncertain or r.alternatives)
    }
    for parent, group in members.items():
        source = sources[parent]
        if (
            len(group) < 4
            or group[-1] - group[0] + 1 != len(group)
            or not any(labels[i].status == "spurious" for i in group)
            or not word_alignment._page_box(source.bbox)
            or any(not word_sequences._ordinary(labels[i]) or parents[i].tied_candidates != 1 for i in group)
        ):
            continue
        targets = {(labels[i].page, rid) for i in group for rid in labels[i].reference_ids}
        if len(targets) != 1:
            continue
        key = targets.pop()
        region, indices = captions.get(key), groups[key]
        if (
            not region
            or len(indices) != len(group)
            or not word_alignment._page_box(region.bbox)
            or overlap(region.bbox, source.bbox) < 0.8 * max(area(region.bbox), area(source.bbox))
            or sum(refs[j].operation != "delete" for j in indices) < 3
            or word_boundaries._tokens(source, "caption") != [labels[i].tokens[0].text for i in group]
        ):
            continue
        pending = []
        for i, j in zip(group, indices, strict=True):
            ref, token = refs[j], labels[i].tokens[0]
            if token.text.casefold() != ref.text.casefold():
                break
            if ref.operation != "delete":
                if ref.unit_id != words[i].unit_id or ref.suffix_unit_id or ref.continuation_unit_ids:
                    break
                continue
            if (
                token.operation != "insert"
                or token.text == ref.text
                or i == group[-1]
                or not _prose_neighbors(
                    words[i : i + 2], parents[i : i + 2], region, regions, words, first_minimum=0
                )
                or words[i].bbox[0] >= region.bbox[0]
                or overlap(words[i].bbox, source.bbox) < 0.8 * area(words[i].bbox)
                or (
                    i > group[0]
                    and (
                        not word_alignment._page_box(words[i - 1].bbox)
                        or words[i - 1].bbox[0] <= words[i].bbox[0]
                        or not word_sequences._follows(words[i - 1].bbox, words[i].bbox)
                    )
                )
            ):
                break
            pending.append((i, j))
        else:
            for i, j in pending:
                refs[j] = replace(
                    refs[j], operation="replace", unit_id=words[i].unit_id, predicted_token_index=0
                )
                word_boundaries._write(labels, i, refs[j], "token_edit_error")
                counts.update(
                    prediction_insert=-1, prediction_replace=1, reference_delete=-1, reference_replace=1
                )


def _dash_boundary(a, b, target):
    left, right = a.rstrip("-"), b.lstrip("-")
    if (
        len(a) + len(b) - len(left) - len(right) not in (1, 2)
        or not any(c.isalnum() for c in left)
        or not any(c.isalnum() for c in right)
    ):
        return False
    return fold_dashes(left + "--" + right) == fold_dashes(left + "-" + right) == target


def _prose_readings(result, regions):
    chosen = {(page, rid): index for page, rid, index in result.selected_readings}
    prose = {}
    for region in regions:
        key = region.page, region.region_id
        category = region.category.casefold().replace("-", "_")
        if region.uncertain or category not in _PROSE | {"page_header", "page_footer", "footnote"}:
            continue
        reading = chosen.get(key)
        text = region.alternatives[reading - 1] if reading else region.text
        if not LITERAL_MARKUP.search(text):
            prose[key] = region, text
    return prose


def _mark_split(labels, refs, i, j, *, length=2, reason="split_word_spacing"):
    refs[j] = replace(
        refs[j],
        operation="replace",
        unit_id=labels[i].unit_id,
        predicted_token_index=0,
        continuation_unit_ids=tuple(label.unit_id for label in labels[i + 1 : i + length]),
    )
    for k in range(i, i + length):
        word_boundaries._write(labels, k, refs[j], reason)


def _link_identifiers(prose, by_id, pages, parents, regions, words, labels, refs, counts):
    if not pages or not counts["prediction_insert"]:
        return
    groups = defaultdict(list)
    for j, ref in enumerate(refs):
        key = ref.page, ref.region_id
        if (
            ref.page not in pages
            or key not in prose
            or ref.operation != "replace"
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or "_" not in ref.text
        ):
            continue
        region, text = prose[key]
        parts = ref.text.split("_")
        end = by_id[ref.unit_id] + 1
        start = end - len(parts)
        if (
            start >= 0
            and parts[0].removeprefix("@").isalnum()
            and all(part.isalnum() for part in parts[1:])
            and ref.text in text
            and clean_text(text).split().count(ref.text) == 1
            and all(
                labels[k].reason == "token_edit_error"
                and labels[k].token_count == 1
                and labels[k].tokens[0].operation == ("replace" if k == end - 1 else "insert")
                and labels[k].tokens[0].text == words[k].text.strip() == part
                for k, part in enumerate(parts, start)
            )
        ):
            groups[ref.page, ref.text].append((j, region, slice(start, end)))

    for group in groups.values():
        matches = [
            (j, span)
            for j, region, _ in group
            for _, _, span in group
            if _prose_neighbors(words[span], parents[span], region, regions, words, minimum=0.75)
        ]
        if (
            len(matches) != len(group)
            or len({j for j, _ in matches}) != len(group)
            or len({span.start for _, span in matches}) != len(group)
        ):
            continue
        for j, span in matches:
            n = span.stop - span.start
            _mark_split(labels, refs, span.start, j, length=n, reason="missing_underscore")
            counts.update(prediction_insert=1 - n, prediction_replace=n - 1)


def _split_source(group, parents, sources):
    if not parents or any(p.candidate_count != 1 for p in parents):
        return False
    source = sources[parents[0].source_region_index]
    if (
        not source.text
        or LITERAL_MARKUP.search(source.text)
        or re.search(r"<\s*table\b", source.text, re.I)
        or not word_alignment._page_box(source.bbox)
        or any(overlap(w.bbox, source.bbox) < 0.8 * area(w.bbox) for w in group)
    ):
        return False
    phrase = [w.text.strip() for w in group]
    tokens = source.text.split()
    return sum(tokens[k : k + len(phrase)] == phrase for k in range(len(tokens))) == 1


def _link_split_words(prose, by_id, geometry, result, sources, regions, words, labels, refs, counts):
    if not geometry or not counts["prediction_insert"]:
        return
    parents = result.source_assignments
    for j, ref in enumerate(refs):
        key = ref.page, ref.region_id
        if ref.page not in geometry or key not in prose or ref.operation != "replace" or len(ref.text) < 5:
            continue
        i = by_id[ref.unit_id] - 1
        if i < 0 or ref.continuation_unit_ids or ref.suffix_unit_id:
            continue
        left, right = labels[i : i + 2]
        if (
            left.reason != "token_edit_error"
            or right.reason != "token_edit_error"
            or left.token_count != 1
            or right.token_count != 1
            or left.tokens[0].operation != "insert"
            or right.tokens[0].operation != "replace"
        ):
            continue
        region, text = prose[key]
        prefix, suffix = left.tokens[0].text, right.tokens[0].text
        hyphen = prefix + "-" + suffix == ref.text
        tail = suffix[:-1] if suffix[-1:] in word_alignment._TERMINAL_PUNCTUATION else suffix
        if (
            (not hyphen and prefix + suffix != ref.text)
            or (prefix, suffix) != tuple(w.text.strip().replace("’", "'") for w in words[i : i + 2])
            or (hyphen and not (prefix.isalpha() and tail.isalpha()))
            or not all(piece.isalpha() for piece in (prefix + tail).split("'"))
            or not tail
            or text.replace("’", "'").split().count(ref.text) != 1
            or not word_alignment._adjacent_mark(words[i], words[i + 1], geometry)
        ):
            continue
        if ref.token_index:
            anchors = ((i - 1, j - 1), (i + 2, j + 1))
            span = slice(i - 1, i + 3)
        else:
            anchors = ((i + 2, j + 1), (i + 3, j + 2))
            span = slice(i, i + 4)
        if any(
            not 0 <= a < len(labels)
            or not 0 <= b < len(refs)
            or (refs[b].page, refs[b].region_id) != key
            or refs[b].operation != "equal"
            or refs[b].unit_id != labels[a].unit_id
            or labels[a].reason != "all_native_tokens_equal"
            for a, b in anchors
        ):
            continue
        group, owners = words[span], parents[span]
        if not _prose_neighbors(group, owners, region, regions, words, split=words[i]):
            continue
        if (ref.page not in result.trusted_pages or hyphen) and not _split_source(group, owners, sources):
            continue
        _mark_split(labels, refs, i, j)
        counts.update(prediction_insert=-1, prediction_replace=1)


def _shift_initial(j, i, region, text, pages, parents, regions, words, labels, refs, counts):
    aligned = refs[j].text != "·"
    if aligned:
        j -= 1
    if j < 1 or not i or j + 3 >= len(refs) or region.page not in pages:
        return
    left, mark, initial, stop, after = refs[j - 1 : j + 4]
    if (
        mark.text != "·"
        or stop.text != "·"
        or len(initial.text) != 1
        or not initial.text.isupper()
        or words[i].text.strip() != initial.text + "."
    ):
        return
    split = after.operation == "delete"
    end, anchor = (i + 3, j + 4) if split else (i + 1, j + 3)
    if end >= len(words) or anchor >= len(refs):
        return
    phrase = left.text + mark.text + initial.text + stop.text
    if split or phrase not in text.split():
        phrase += after.text
    group = words[i - 1 : end + 1]
    owners = parents[i - 1 : end + 1]
    if (
        text.split().count(phrase) != 1
        or fold_dots(phrase) != phrase.replace("·", ".")
        or any((r.page, r.region_id) != (mark.page, mark.region_id) for r in refs[j - 1 : anchor + 1])
        or any(not word_boundaries._inside_region(w, region, regions) for w in group)
        or any(not word_alignment._adjacent_mark(a, b, pages) for a, b in pairwise(group))
        or len({p.source_region_id for p in owners}) > 1
        or any(p.tied_candidates > 1 for p in owners)
    ):
        return
    for k, r in ((i - 1, left), (end, refs[anchor])):
        if (
            r.operation != "equal"
            or r.unit_id != words[k].unit_id
            or labels[k].reason not in {"all_native_tokens_equal", "exact_region_sequence"}
        ):
            return
    if aligned:
        if not split and mark.operation == stop.operation == "delete":
            return range(j + 1, j + 3)
        return
    for k in range(i, end):
        r = refs[j + k - i]
        if (
            r.operation != "replace"
            or r.unit_id != words[k].unit_id
            or r.predicted_token_index != 0
            or labels[k].reason != "token_edit_error"
            or labels[k].token_count != 1
            or labels[k].tokens[0].text != words[k].text.strip()
        ):
            return
    if split:
        if words[i + 1].text.strip() + words[i + 2].text.strip() != after.text:
            return
        _mark_split(labels, refs, i + 1, j + 3)
    elif initial.operation == stop.operation == "delete":
        counts.update(reference_replace=-1, reference_delete=1)
    else:
        return
    refs[j] = replace(mark, operation="delete", unit_id=None, predicted_token_index=None)
    return range(j + 1, j + 3)


def _repair_dots(prose, by_id, pages, parents, regions, words, labels, refs, counts):
    for j, ref in enumerate(refs):
        key = ref.page, ref.region_id
        if ref.operation != "replace" or key not in prose:
            continue
        text = prose[key][1]
        i = by_id[ref.unit_id]
        raw = words[i].text.strip()
        if "·" not in raw and "·" not in text:
            continue
        label = labels[i]
        if (
            label.page != ref.page
            or label.reason != "token_edit_error"
            or any(
                t.operation != ("replace" if t.token_index == ref.predicted_token_index else "insert")
                for t in label.tokens
            )
            or "".join(t.text for t in label.tokens) != raw
            or LITERAL_MARKUP.search(raw)
        ):
            continue
        targets = []
        for match in re.finditer(r"\S+", text):
            target = match[0]
            if target == raw or target.replace("·", ".") != raw.replace("·", "."):
                continue
            changed = text[: match.start()] + raw + text[match.end() :]
            if fold_dots(text) == fold_dots(changed):
                targets.append(target)
        if len(targets) == 1:
            target = targets[0]
            pieces = re.findall(r"·|[^·]+", target)
            spans = []
            for start in range(max(0, j - len(pieces) + 1), j + 1):
                span = range(start, start + len(pieces))
                if span.stop <= len(refs) and all(
                    (refs[k].page, refs[k].region_id) == key
                    and refs[k].text == piece
                    and (k == j or refs[k].operation == "delete")
                    for k, piece in zip(span, pieces, strict=True)
                ):
                    spans.append(span)
            if len(spans) != 1:
                continue
            span = spans[0]
        else:
            span = _shift_initial(
                j, i, prose[key][0], text, pages, parents, regions, words, labels, refs, counts
            )
            if not span:
                continue
        counts.update(prediction_insert=1 - label.token_count, native_normalized_tokens=1 - label.token_count)
        _join_tokens(labels, refs, i, span, counts)
        offset = 0
        tokens = []
        for t in labels[i].tokens:
            tokens.append(replace(t, text=raw[offset : offset + len(t.text)]))
            offset += len(t.text)
        labels[i] = replace(labels[i], reason="equivalent_dot", tokens=tuple(tokens))


def _dash_chains(i, target, labels):
    limit = min(8, target.count("-") + 1)
    for n in range(3, limit + 1):
        for first in range(max(0, i - n + 1), min(i, len(labels) - n) + 1):
            span = range(first, first + n)
            if any(
                labels[k].status != "spurious"
                or labels[k].token_count != 1
                or labels[k].reason != "token_edit_error"
                or labels[k].tokens[0].operation != "insert"
                for k in span
                if k != i
            ):
                continue
            parts = [labels[k].tokens[0].text for k in span]
            if fold_dashes("".join(parts)) == target and all(
                _dash_boundary("".join(parts[:k]), "".join(parts[k:]), target) for k in range(1, n)
            ):
                yield span


def _dash_candidates(result, prose, by_id, regions, words, pages, labels, refs):
    for j, ref in enumerate(refs):
        if ref.operation != "replace" or ref.predicted_token_index != 0 or "-" not in ref.text:
            continue
        region, _ = prose.get((ref.page, ref.region_id), (None, None))
        i = by_id[ref.unit_id]
        label = labels[i]
        if (
            not region
            or label.page != ref.page
            or label.token_count != 1
            or label.reason != "token_edit_error"
            or LITERAL_MARKUP.search(words[i].text)
        ):
            continue
        token = label.tokens[0]
        if token.operation != "replace" or (
            token.reference_page,
            token.reference_id,
            token.reference_token_index,
        ) != (ref.page, ref.region_id, ref.token_index):
            continue
        target = fold_dashes(ref.text)
        if token.text != ref.text and fold_dashes(token.text) == target:
            yield j, range(i, i + 1), 1
            continue
        if ref.page not in pages:
            continue
        for span in _dash_chains(i, target, labels):
            group = words[span.start : span.stop]
            parents = result.source_assignments[span.start : span.stop]
            if not any(LITERAL_MARKUP.search(w.text) for w in group) and _prose_neighbors(
                group, parents, region, regions, words
            ):
                yield j, span, len(span)
        for first in (i - 1, i):
            if first < 0 or first + 1 >= len(words):
                continue
            a, b = labels[first : first + 2]
            if (
                a.token_count != 1
                or b.token_count != 1
                or not _dash_boundary(a.tokens[0].text, b.tokens[0].text, target)
            ):
                continue
            end = first + 2
            if first == i and b.reason == "all_native_tokens_equal":
                if end >= len(words) or j + 1 >= len(refs):
                    continue
                next_ref = refs[j + 1]
                if (
                    next_ref.operation != "equal"
                    or next_ref.unit_id != b.unit_id
                    or words[end].text.strip() != words[end - 1].text.strip()
                    or (next_ref.page, next_ref.region_id, next_ref.token_index)
                    != (ref.page, ref.region_id, ref.token_index + 1)
                    or next_ref.text != b.tokens[0].text
                    or labels[end].token_count != 1
                    or labels[end].tokens[0].text != next_ref.text
                ):
                    continue
                end += 1
            extra = labels[end - 1 if first == i else first]
            group = words[first:end]
            if (
                extra.reason == "token_edit_error"
                and extra.tokens[0].operation == "insert"
                and not any(LITERAL_MARKUP.search(w.text) for w in group)
                and _prose_neighbors(group, result.source_assignments[first:end], region, regions, words)
            ):
                yield j, range(first, end), 2


def _printed_terminal(region, page, word, mark, spelling):
    printed, glyphs = table_wraps._printed_text(region, page)
    token = pdf._visible(spelling)
    start = printed.find(token)
    if start < 0 or start != printed.rfind(token):
        return False
    stop = start + len(token)
    if (start and pdf._touch(glyphs[start - 1], glyphs[start])) or (
        stop < len(glyphs) and pdf._touch(glyphs[stop - 1], glyphs[stop])
    ):
        return False
    box = pdf._word(glyphs[start:stop])
    return box and table_wraps._fits(word.bbox, box) and table_wraps._fits(mark.bbox, glyphs[stop - 1][2])


def _terminal_mark(word, mark):
    stem, suffix = word.text.strip(), mark.text.strip()
    if suffix in word_alignment._TERMINAL_PUNCTUATION:
        return stem.rstrip(")]}%'\"")[-1:].isalnum()
    if suffix.startswith("%"):
        return bool(
            re.fullmatch(r"%\)?[.,;:]?", suffix) and word_alignment._AMOUNT.fullmatch(stem.removeprefix("("))
        )
    return bool(re.fullmatch(r"[)\]][.,;:]?", suffix) and stem[-1:].isalnum())


def _percentage_source(tokens, raw, index, stem, left, right):
    if tokens == raw:
        return True
    if not (left or right):
        return False
    positions = [k for k, token in enumerate(tokens) if token.startswith(stem)]
    expected = [k for k, token in enumerate(raw) if token.startswith(stem)]
    if len(positions) != len(expected):
        return False
    k = positions[expected.index(index)]
    return (
        tokens[k] == raw[index]
        and (not left or (k > 0 and tokens[k - 1] == raw[index - 1]))
        and (not right or (k + 1 < len(tokens) and tokens[k + 1] == raw[index + 1]))
    )


def _terminal_pairs(prose, pages, parents, regions, words, labels, refs, counts, printed, sources):
    if not pages or not counts["prediction_insert"]:
        return
    by_unit = {}
    expected = defaultdict(list)
    spellings = {}
    source_text = {}
    for j, ref in enumerate(refs):
        if ref.page not in pages:
            continue
        expected[ref.page, ref.region_id].append(ref.text)
        if ref.predicted_token_index == 0 and not ref.suffix_unit_id and not ref.continuation_unit_ids:
            by_unit[ref.unit_id] = j
    for i, (word, mark) in enumerate(pairwise(words)):
        if mark.page not in pages or labels[i + 1].correctness != 0 or not _terminal_mark(word, mark):
            continue
        first, last = labels[i : i + 2]
        if first.token_count != 1 or last.token_count != 1 or last.reason != "token_edit_error":
            continue
        stem, end = first.tokens[0], last.tokens[0]
        if (stem.operation, end.operation) not in {
            ("insert", "replace"),
            ("replace", "insert"),
            ("equal", "insert"),
        } or first.reason not in {"token_edit_error", "all_native_tokens_equal"}:
            continue
        j = by_unit.get(last.unit_id if stem.operation == "insert" else first.unit_id)
        if j is None or word.text.strip() != stem.text or mark.text.strip() != end.text:
            continue
        ref = refs[j]
        key = ref.page, ref.region_id
        reading = prose.get(key)
        spelling = stem.text + end.text
        if not reading or ref.operation != ("equal" if stem.operation == "equal" else "replace"):
            continue
        region, text = reading
        if key not in spellings:
            visible = clean_text(text)
            tokens = word_alignment._tokens(visible)
            spellings[key] = (
                [visible[t.start : t.end] for t in tokens]
                if [t.text for t in tokens] == expected[key]
                else []
            )
        raw = spellings[key]
        if ref.token_index >= len(raw) or raw[ref.token_index] != spelling:
            continue
        left = word_fragments._anchored(labels, i - 1, ref, -1)
        right = word_fragments._anchored(labels, i + 2, ref, 1)
        anchored = left or right or len(raw) == 1
        owners = parents[i : i + 2]
        if end.text.startswith("%") and sources:
            index = owners[0].source_region_index if owners else None
            if index is None or any(p.source_region_index != index or p.tied_candidates != 1 for p in owners):
                continue
            if index not in source_text:
                source_text[index] = clean_text(sources[index].text or "").split()
            if not _percentage_source(source_text[index], raw, ref.token_index, stem.text, left, right):
                continue
        if not anchored or not _prose_neighbors((word, mark), owners, region, regions, words, terminal=True):
            if ref.operation != "equal" or not printed or raw.count(spelling) != 1:
                continue
            if owners and owners[1].source_region_index is None and not owners[1].tied_candidates:
                owners = owners[:1]
            if not _prose_neighbors(
                (word, mark), owners, region, regions, words, terminal=True, first_minimum=0.75, minimum=0.5
            ) or not _printed_terminal(region, printed.get(ref.page), word, mark, spelling):
                continue
        joined = refs[j] = replace(
            ref, operation="equal", text=spelling, unit_id=word.unit_id, suffix_unit_id=mark.unit_id
        )
        for k in (i, i + 1):
            word_boundaries._write(labels, k, joined, "exact_split_punctuation")
        counts.update(correct_units=1, incorrect_units=-1, prediction_equal=1, prediction_insert=-1)
        if ref.operation == "replace":
            counts.update(
                correct_units=1,
                incorrect_units=-1,
                prediction_equal=1,
                prediction_replace=-1,
                reference_equal=1,
                reference_replace=-1,
            )


def _repair_prose(result, regions, words, pages, labels, refs, counts, geometry, sources, printed):
    prose = _prose_readings(result, regions)
    by_id = {w.unit_id: i for i, w in enumerate(words)}
    _terminal_pairs(
        prose, pages, result.source_assignments, regions, words, labels, refs, counts, printed, sources
    )
    _link_identifiers(prose, by_id, pages, result.source_assignments, regions, words, labels, refs, counts)
    _link_split_words(prose, by_id, geometry, result, sources, regions, words, labels, refs, counts)
    _repair_dots(prose, by_id, pages, result.source_assignments, regions, words, labels, refs, counts)
    candidates = list(_dash_candidates(result, prose, by_id, regions, words, pages, labels, refs))
    claims = Counter(i for _, span, _ in candidates for i in span)
    for j, span, n in candidates:
        if any(claims[i] != 1 for i in span):
            continue
        ref = refs[j]
        joined = n > 1
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=words[span[0]].unit_id,
            continuation_unit_ids=tuple(words[k].unit_id for k in span[1:n]),
        )
        if len(span) > n:
            refs[j + 1] = replace(refs[j + 1], unit_id=words[span[n]].unit_id)
        for k, i in enumerate(span):
            target = refs[j + 1] if k == n else ref
            reason = "exact_dash_join" if joined else "equivalent_dash"
            labels[i] = replace(
                labels[i],
                reason="all_native_tokens_equal" if k == n else reason,
                status="predicted",
                correctness=1,
                matched_tokens=1,
                incorrect_tokens=0,
                reference_ids=(target.region_id,),
                tokens=(
                    word_alignment.TokenAlignment(
                        0,
                        labels[i].tokens[0].text,
                        "equal",
                        target.region_id,
                        target.page,
                        target.token_index,
                        target.text,
                    ),
                ),
            )
        counts.update(
            correct_units=n,
            incorrect_units=-n,
            prediction_equal=n,
            prediction_replace=-1,
            prediction_insert=1 - n,
            reference_equal=1,
            reference_replace=-1,
        )


def _amount_after_unit(labels, refs, counts, i, j):
    label = labels[i]
    unit, amount = refs[j : j + 2]
    token = label.tokens[0]
    stem, dot, digits = token.text.partition(".")
    expected = unit.text.removesuffix(".")
    if (
        not refs[j - 1].text.isdecimal()
        or not dot
        or not stem.isalpha()
        or not expected.isalpha()
        or not 2 <= len(stem) == len(expected) <= 5
        or sum(a != b for a, b in zip(stem, expected, strict=True)) > 1
        or not digits.isdecimal()
        or digits != amount.text
        or token.operation != "replace"
        or sorted([unit.operation, amount.operation]) != ["delete", "replace"]
    ):
        return
    owner = unit if unit.operation == "replace" else amount
    if owner.unit_id != label.unit_id or owner.predicted_token_index != 0:
        return
    if stem + dot == unit.text:
        _join_tokens(labels, refs, i, range(j, j + 2), counts)
        return
    refs[j] = replace(unit, operation="replace", unit_id=label.unit_id, predicted_token_index=0)
    refs[j + 1] = replace(amount, operation="equal", unit_id=label.unit_id, predicted_token_index=1)
    labels[i] = replace(
        label,
        token_count=2,
        matched_tokens=1,
        tokens=(
            word_alignment.TokenAlignment(
                0, stem + dot, "replace", unit.region_id, unit.page, unit.token_index, unit.text
            ),
            word_alignment.TokenAlignment(
                1, digits, "equal", amount.region_id, amount.page, amount.token_index, digits
            ),
        ),
    )
    counts.update(native_normalized_tokens=1, prediction_equal=1, reference_equal=1, reference_delete=-1)


def _number_pairs(regions, words, pages, parents, sources, labels, refs, counts):
    prose = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages
        and not r.uncertain
        and r.category.casefold().replace("-", "_") in _PROSE
        and not any(LITERAL_MARKUP.search(text) for text in (r.text, *r.alternatives))
    }
    anchors = {
        ref.unit_id: j
        for j, ref in enumerate(refs)
        if ref.operation == "equal" and not ref.suffix_unit_id and not ref.continuation_unit_ids
    }
    for i in range(1, len(words) - 1):
        first = labels[i]
        if first.reason != "token_edit_error" or first.token_count != 1:
            continue
        end = i + (2 if labels[i + 1].reason == "token_edit_error" else 1)
        if end >= len(words) or (
            not first.tokens[0].text.isdecimal() if end == i + 2 else "." not in first.tokens[0].text
        ):
            continue
        left, right = labels[i - 1], labels[end]
        a, b = anchors.get(left.unit_id), anchors.get(right.unit_id)
        if (
            a is None
            or b not in (a + 2, a + 3, a + 4)
            or any(
                anchor.reason != "all_native_tokens_equal" or anchor.token_count != 1
                for anchor in (left, right)
            )
        ):
            continue
        key = refs[a].page, refs[a].region_id
        region = prose.get(key)
        if not region or any(
            (r.page, r.region_id) != key
            or r.token_index != refs[a].token_index + j
            or r.suffix_unit_id
            or r.continuation_unit_ids
            for j, r in enumerate(refs[a : b + 1])
        ):
            continue
        if left.page != region.page or right.page != region.page:
            continue
        group = parents[i - 1 : end + 1]
        if not _prose_neighbors(words[i:end], group, region, regions, words):
            continue
        if group and (index := group[0].source_region_index) is not None:
            raw = sources[index].text or ""
            if LITERAL_MARKUP.search(raw) or re.search(r"<\s*table\b", raw, re.I):
                continue
        if end == i + 1:
            if b == a + 3 and words[i].text.strip() in (first.tokens[0].text, first.tokens[0].text + "."):
                _amount_after_unit(labels, refs, counts, i, a + 1)
            continue
        second = labels[i + 1]
        if b == a + 3 or second.token_count != 1:
            continue
        number, word = first.tokens[0], second.tokens[0]
        if (
            words[i].text.strip() not in (number.text, number.text + ".", number.text + ",")
            or not word.text.isalpha()
            or words[i + 1].text.strip() != word.text
        ):
            continue
        target = refs[a + 1]
        if b == a + 2:
            if (
                target.text != number.text + "," + word.text
                or target.operation != "replace"
                or target.predicted_token_index != 0
                or (number.operation, word.operation, target.unit_id)
                not in (
                    ("insert", "replace", second.unit_id),
                    ("replace", "insert", first.unit_id),
                )
            ):
                continue
            joined = refs[a + 1] = replace(
                target, operation="equal", unit_id=first.unit_id, suffix_unit_id=second.unit_id
            )
            for k in (i, i + 1):
                word_boundaries._write(labels, k, joined, "exact_split_punctuation")
            counts.update(
                correct_units=2,
                incorrect_units=-2,
                prediction_equal=2,
                prediction_replace=-1,
                prediction_insert=-1,
                reference_equal=1,
                reference_replace=-1,
            )
        else:
            amount, name = refs[a + 2 : b]
            if (
                target.text not in {"-", ",", ".", ";", ":"}
                or not amount.text.isdecimal()
                or Levenshtein.distance(amount.text, number.text, score_cutoff=1) != 1
                or word.text == name.text
                or word.text.casefold() != name.text.casefold()
                or target.operation != "replace"
                or amount.operation != "replace"
                or name.operation != "delete"
                or number.operation != "replace"
                or word.operation != "replace"
                or target.unit_id != first.unit_id
                or amount.unit_id != second.unit_id
            ):
                continue
            refs[a + 1] = replace(target, operation="delete", unit_id=None, predicted_token_index=None)
            for k, j in ((i, a + 2), (i + 1, a + 3)):
                refs[j] = replace(
                    refs[j], operation="replace", unit_id=words[k].unit_id, predicted_token_index=0
                )
                word_boundaries._write(labels, k, refs[j], "token_edit_error")


def _mixed_numbers(regions, words):
    if not any("frac" in t.text for t in words) and not any(
        "frac" in text for r in regions for text in (r.text, *r.alternatives)
    ):
        return regions, words
    measures = defaultdict(set)
    normalized = list(regions)
    for j, r in enumerate(regions):
        readings = (r.text, *r.alternatives)
        prose = not r.uncertain and r.category.casefold().replace("-", "_") in _PROSE
        expanded = []
        if not prose:
            continue
        for raw in readings:
            if LITERAL_MARKUP.search(raw):
                expanded.append(raw)
                continue
            text = PLAIN_FRACTION.sub(r"\1 \2/\3", raw)
            expanded.append(text)
            measures[r.page].update(re.findall(r"(?<![\w./])(\d+) ([1-9])/([1-9])(?!\w)", clean_text(text)))
        if expanded != list(readings) and len({t.strip() for t in expanded}) == len(readings):
            normalized[j] = replace(r, text=expanded[0], alternatives=tuple(expanded[1:]))
    native = list(words)
    for i, word in enumerate(words):
        if "frac" not in word.text:
            continue
        raw = word.text.strip()
        separate = raw.startswith("frac")
        if separate:
            if (
                not i
                or words[i - 1].page != word.page
                or words[i - 1].source_region_id != word.source_region_id
            ):
                continue
            raw = words[i - 1].text.strip() + " " + raw
        match = PLAIN_FRACTION.match(raw)
        if not match or match.groups() not in measures[word.page] or LITERAL_MARKUP.search(raw):
            continue
        text = PLAIN_FRACTION.sub(r"\2/\3" if separate else r"\1 \2/\3", raw, count=1)
        native[i] = replace(word, text=text)
    return normalized, native


def _reference_arguments(region):
    readings = (region.text, *region.alternatives)
    if region.category.casefold() == "table" or not any("&lt;" in t for t in readings):
        return region
    values = tuple(visible_arguments(t) for t in readings)
    if len(set(t.strip() for t in values)) < len(values):
        return region
    return replace(region, text=values[0], alternatives=values[1:])


def align_words(regions, words, *, geometry_pages=None, header_glyphs=None, **options):
    if options.get("check_attribution"):
        raise ValueError("The attribution diagnostic requires the original word protocol")
    regions = [_reference_arguments(region) for region in regions]
    regions, words = _mixed_numbers(regions, native_arguments(words))
    order = table_order.permutation(
        regions, words, geometry_pages, header_glyphs, options.get("source_regions")
    )
    regions = table_markers.comparison_regions(regions)
    restored = None
    if order:
        result = _align(regions, [words[i] for i in order], geometry_pages, header_glyphs, options)
        restored = table_order.restore(result, words)
    if restored is None:
        restored = _align(regions, words, geometry_pages, header_glyphs, options)
    return word_controls.exclude(restored, regions, words, geometry_pages or ())


def _align(regions, words, geometry_pages, header_glyphs, options):
    result = word_alignment.align_words(regions, words, geometry_pages=geometry_pages, **options)
    pages = set(result.trusted_pages).intersection(geometry_pages or ())
    if pages and not options.get("source_regions"):
        result = caption_lines.recover(result, regions, words, pages)
    result = author_markers.recover(result, regions, words, pages)
    result = word_headers.recover(result, regions, words, pages, header_glyphs)
    result = word_boundaries.recover(result, regions, words, options.get("source_regions"), pages)
    result = word_interleaving.recover(result, regions, words, pages)
    result = reference_wraps.recover(result, regions, words, options.get("source_regions"))
    result = reference_wraps.recover_anchored(result, regions, words, options.get("source_regions"), pages)
    result = reference_wraps.recover_skewed(result, regions, words, pages)
    result = table_wraps.recover(result, regions, words, options.get("source_regions"), pages, header_glyphs)
    proposals = list(_proposals(result, regions, words, pages)) if pages else []
    claims = Counter(j for _, span in proposals for j in span)
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    for i, span in proposals:
        if any(claims[j] != 1 for j in span):
            continue
        _join_tokens(labels, refs, i, span, counts)
    if pages and options.get("source_regions"):
        _displaced_wraps(
            pages, regions, words, options["source_regions"], result.source_assignments, labels, refs, counts
        )
    if pages:
        _repair_ordinals(pages, regions, words, result.source_assignments, labels, refs, counts)
    word_omissions.recover(regions, words, options.get("source_regions"), pages, labels, refs, counts)
    _case_caption_edges(result, regions, words, options.get("source_regions"), pages, labels, refs, counts)
    word_columns.recover(result, regions, words, pages, labels, refs, counts)
    _repair_prose(
        result,
        regions,
        words,
        pages,
        labels,
        refs,
        counts,
        geometry_pages,
        options.get("source_regions"),
        header_glyphs,
    )
    if pages:
        _number_pairs(
            regions,
            words,
            pages,
            result.source_assignments,
            options.get("source_regions"),
            labels,
            refs,
            counts,
        )
    result = replace(
        result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts), protocol=PROTOCOL
    )
    result = word_wraps.recover(
        result,
        regions,
        words,
        geometry_pages or (),
        header_glyphs,
        source_regions=options.get("source_regions"),
    )
    result = word_sequences.recover(result, regions, words, pages, verified_pages=geometry_pages or ())
    result = word_print.recover(result, regions, words, pages, header_glyphs)
    result = word_region_edges.recover(result, regions, words, options.get("source_regions"), pages)
    result = word_boundaries.link_partial_compounds(result, regions, words, pages)
    result = word_fragments.recover(
        result, regions, words, pages, options.get("source_regions"), header_glyphs
    )
    result = word_adjacent.recover(result, regions, words, pages, header_glyphs, join_tokens=_join_tokens)
    result = word_page_links.recover(result, regions, words, pages, verified_pages=geometry_pages or ())
    result = word_print.resolve_conflicts(result, regions, words, pages, header_glyphs)
    result = word_fields.recover(result, regions, words, pages)
    return word_cell_order.recover(result, regions, words, pages, verified_pages=geometry_pages or ())
