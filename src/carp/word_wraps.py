import re
from collections import Counter
from dataclasses import replace

from rapidfuzz.distance import Levenshtein

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP, fold_dashes
from carp.reference_wraps import _spelling
from carp.scoring.pulse.geometry import area, overlap
from carp.study import word_positions as pdf
from carp.table_wraps import _fits, _glyphs, _printed_text
from carp.word_boundaries import _tokens, _write
from carp.word_interleaving import _parallel_rows

_PROSE = {"text", "paragraph", "caption", "list_item", "footnote"}
_PRINTED_DASHES = str.maketrans("‐–—", "---")


def _slash_wrap(left, right, target):
    body = target.removesuffix(",")
    if body.startswith("(") and body.endswith(")"):
        body = body[1:-1]
    first, sep, second = body.partition("/")
    if not sep or not all(part.isalpha() and len(part) >= 2 for part in (first, second)):
        return False
    if left.endswith("/"):
        return left + right == target
    stem = left[:-1] if left.endswith(("-", "‐")) else left
    return stem + right == target and stem[-2:].isalpha() and len(right) >= 2 and right[:2].isalpha()


def _price_pair(group, target, region, regions, words):
    before, left, right, after = group
    if (
        region.category.casefold().replace("-", "_") != "list_item"
        or left.text + right.text != target
        or not left.text.endswith(",")
        or not left.text[:-1].isalpha()
        or not re.fullmatch(r"[0-9]{1,2}/(?:[0-9]{1,2}|-)", right.text)
        or not _one_region(group, region, regions)
        or not w._word_neighbors(before, left)
        or not w._word_neighbors(right, after)
    ):
        return False
    a, b = left.bbox, right.bbox
    height = max(pdf._height(a), pdf._height(b))
    if not -0.1 * height <= b[0] - a[2] <= 0.5 * height or min(a[3], b[3]) - max(a[1], b[1]) < 0.7 * height:
        return False
    return not any(
        word.page == region.page
        and word not in group
        and w._page_box(word.bbox)
        and a[0] <= (word.bbox[0] + word.bbox[2]) / 2 <= b[2]
        and pdf._same_line(word.bbox, a)
        for word in words
    )


def _exact_piece(left, right, target):
    if not left.endswith(("-", "‐")) or not target.isalpha():
        return None
    stem = left[:-1]
    if not all(s.isalpha() and len(s) >= 2 for s in (stem, right)):
        return None
    first, second = target.startswith(stem), target.endswith(right)
    if first == second:
        return None
    actual, expected = (right, target[len(stem) :]) if first else (stem, target[: -len(right)])
    if Levenshtein.distance(actual, expected, score_cutoff=2) > 2:
        return None
    edits = Levenshtein.editops(actual, expected)
    if (
        not 1 <= len(edits) <= 2
        or min(len(actual), len(expected)) < 2 * len(edits) + 1
        or edits[-1].src_pos - edits[0].src_pos > 1
        or edits[-1].dest_pos - edits[0].dest_pos > 1
    ):
        return None
    return 0 if first else 1


def _one_region(group, region, regions):
    if any(word.page != region.page or not w._page_box(word.bbox) for word in group):
        return False
    for other in regions:
        if other.page != region.page:
            continue
        if not w._page_box(other.bbox):
            return False
        shares = [overlap(word.bbox, other.bbox) / area(word.bbox) for word in group]
        if other is region:
            if min(shares) < 0.8:
                return False
        elif max(shares) >= 0.5:
            return False
    return True


def _line_reset(group, region, regions, words, pages, *, printed=False):
    before, left, right, after = group
    x0, _, x1, _ = region.bbox
    margin = 0.2 * (x1 - x0)
    if (
        not _one_region(group, region, regions)
        or not w._line_break(left, right, pages)
        or not w._word_neighbors(before, left)
        or not w._word_neighbors(right, after)
        or (not printed and left.bbox[2] < x1 - margin)
        or right.bbox[0] > x0 + margin
    ):
        return False
    for word in words:
        if word.page != region.page or not word.bbox or word in group:
            continue
        a, b, c, d = word.bbox
        x, y = (a + c) / 2, (b + d) / 2
        if left.bbox[0] <= x <= x1 and left.bbox[1] <= y <= left.bbox[3]:
            return False
        if x0 <= x <= right.bbox[2] and right.bbox[1] <= y <= right.bbox[3]:
            return False
    return True


def _printed_compound(region, page, group):
    before, left, right, after = group
    text, chars = _printed_text(region, page)
    phrase = "".join(word.text for word in group)
    if text.count(phrase) != 1:
        return False
    start = text.index(phrase) + len(before.text)
    split = start + len(left.text)
    end = split + len(right.text)
    if (
        chars[split - 1][0] != "-"
        or pdf._touch(chars[start - 1], chars[start])
        or pdf._touch(chars[end - 1], chars[end])
    ):
        return False
    a = pdf._word(_glyphs(chars[start:split]))
    b = pdf._word(_glyphs(chars[split:end]))
    x, _, limit, _ = region.bbox
    return bool(
        a
        and b
        and not pdf._same_line(a, b)
        and 0 < b[1] - a[1] <= 2 * max(pdf._height(a), pdf._height(b))
        and b[0] <= x + 0.1 * (limit - x)
        and a[0] > (x + limit) / 2 - pdf._height(a)
        and b[2] - b[0] > limit - a[2]
        and _fits(right.bbox, b)
        and pdf._same_line(left.bbox, a)
        and abs(sum(left.bbox[::2]) - sum(a[::2])) <= 3 * pdf._height(a)
    )


def _printed_wrap(region, page, previous, first, left, right, *, strict=False):
    text, chars = _printed_text(region, page)
    prefix = pdf._visible(previous.text).replace("_", "")
    token = pdf._visible(first + right.text)
    if not prefix or text.count(prefix + token) != 1:
        return False
    start = text.index(prefix + token) + len(prefix)
    split = start + len(pdf._visible(first))
    end = start + len(token)
    if pdf._touch(chars[start - 1], chars[start]) or (
        end < len(chars) and pdf._touch(chars[end - 1], chars[end])
    ):
        return False
    a = pdf._word(_glyphs(chars[start:split]))
    b = pdf._word(_glyphs(chars[split:end]))
    if (
        not a
        or not b
        or pdf._same_line(a, b)
        or not 0 < b[1] - a[1] <= 2.5 * max(pdf._height(a), pdf._height(b))
    ):
        return False
    if not _fits(right.bbox, b):
        return False
    if strict:
        return chars[split - 1][0] in {"-", "‐", "–", "—"} and _fits(left.bbox, a)
    x, _, r, _ = region.bbox
    return _fits(left.bbox, a) or (
        pdf._same_line(left.bbox, a)
        and left.bbox[2] >= r - 0.25 * (r - x)
        and a[2] >= r - 0.1 * (r - x)
        and b[0] <= x + 0.1 * (r - x)
    )


def _margin_wrap(region, group, phrase):
    if any(" ".join(text.split()).count(phrase) != 1 for text in (region.text, *region.alternatives)):
        return False
    if any(word.page != region.page or not w._page_box(word.bbox) for word in group):
        return False
    before, a, b, after = [word.bbox for word in group]
    height = max(map(pdf._height, (before, a, b, after)))
    x, _, r, _ = region.bbox
    return (
        a[2] >= r - 0.08 * (r - x)
        and b[0] <= x + 0.08 * (r - x)
        and a[0] - b[2] >= 0.5 * (r - x)
        and pdf._same_line(before, a)
        and pdf._same_line(b, after)
        and 0 <= a[0] - before[2] <= height
        and 0 <= after[0] - b[2] <= height
        and 0.5 <= (after[1] + after[3] - before[1] - before[3]) / (2 * height) <= 2
    )


def _transcript_wrap(region, group, parents, sources, target, *, numeric=False):
    if region.alternatives:
        return False
    before, left, right = group[:3]
    if numeric:
        x, _, limit, _ = region.bbox
        margin = 0.1 * (limit - x)
        if (
            not re.fullmatch(r"[0-9]{2,}[.,]?", right.text)
            or not w._word_neighbors(before, left)
            or left.bbox[2] < limit - margin
            or right.bbox[0] > x + margin
        ):
            return False
        phrase = f" {before.text} {left.text}{right.text} "
        if not sources:
            printed = (" " + " ".join(region.text.split()) + " ").translate(_PRINTED_DASHES)
            return (
                not any(word.source_region_id is not None for word in group)
                and not any(p.candidate_count for p in parents)
                and not LITERAL_MARKUP.search(region.text)
                and "=" not in region.text
                and printed.count(phrase.translate(_PRINTED_DASHES)) == 1
            )
    else:
        tail = right.text.rstrip(".,;:!?")
        if (
            min(len(left.text), len(tail)) < 2
            or not (left.text.isalpha() and tail.isalpha())
            or left.text + right.text != target
        ):
            return False
        phrase = f" {before.text} {target} {group[3].text} "
    if (
        not sources
        or not parents
        or parents[0].source_region_index is None
        or any(
            p.source_region_index != parents[0].source_region_index or p.tied_candidates != 1 for p in parents
        )
    ):
        return False
    source = sources[parents[0].source_region_index]
    return (
        source.page == region.page
        and w._page_box(source.bbox)
        and all(w._page_box(t.bbox) and overlap(t.bbox, source.bbox) >= 0.7 * area(t.bbox) for t in group)
        and all(
            text
            and not LITERAL_MARKUP.search(text)
            and (not numeric or "=" not in text)
            and (" " + " ".join(text.split()) + " ").count(phrase) == 1
            for text in (region.text, source.text)
        )
    )


def _tilted_wrap(region, regions, words, i, parents):
    first = i
    while first > 0 and w._word_neighbors(words[first - 1], words[first]):
        first -= 1
    row = words[first : i + 1]
    if (
        len(row) < 5
        or any(
            p.source_region_index != parents[i].source_region_index or p.tied_candidates != 1
            for p in parents[first:i]
        )
        or not _one_region(words[first : i + 3], region, regions)
    ):
        return False
    return _parallel_rows([t.bbox for t in row], [t.bbox for t in words[i + 1 : i + 3]], region, min_rise=0.5)


def _incidental_overlap(other, region, ref, right):
    if (
        other.uncertain
        or not other.text
        or any(ref.text in text for text in (other.text, *other.alternatives))
    ):
        return False
    if other.category.casefold() == "other" and area(other.bbox) > 0.8:
        return True
    return (
        other.category.casefold() == "paragraph"
        and other.bbox[1] < region.bbox[1] < other.bbox[3] < right.bbox[1]
        and overlap(other.bbox, region.bbox) < 0.1 * area(region.bbox)
    )


def _relink_previous(labels, refs, i, j, reason, counts):
    exact = reason != "token_edit_error"
    refs[j] = replace(refs[j], operation="equal" if exact else "replace", unit_id=labels[i].unit_id)
    _write(labels, i, refs[j], reason)
    if exact:
        counts.update(
            correct_units=1,
            incorrect_units=-1,
            prediction_equal=1,
            prediction_replace=-1,
            reference_equal=1,
            reference_replace=-1,
        )


def _restore_previous(labels, refs, words, i, j, anchor, counts, parents):
    prev, prior = refs[j - 1], labels[i - 1]
    if anchor(i - 1, j - 2):
        start, end, target = i - 1, i, j - 1
    elif anchor(i - 2, j - 2) and prior.token_count == 1 and prior.tokens[0].operation == "insert":
        start, end, target = i - 2, i, j - 1
    elif (
        anchor(i - 2, j - 3)
        and prior.reason == "token_edit_error"
        and prior.token_count == 1
        and prev.text == words[i - 1].text
        and refs[j - 2].operation == "replace"
        and refs[j - 2].unit_id == prior.unit_id
        and not refs[j - 2].continuation_unit_ids
        and not refs[j - 2].suffix_unit_id
    ):
        start, end, target = i - 2, i - 1, j - 2
    else:
        return False
    a, b = words[start].bbox, words[end].bbox
    if not w._page_box(a) or not w._page_box(b) or not pdf._same_line(a, b):
        return False
    gap = [
        k
        for k, word in enumerate(words)
        if word.page == prev.page
        and w._page_box(word.bbox)
        and a[2] <= word.bbox[0] < word.bbox[2] <= b[0]
        and pdf._same_line(word.bbox, a)
        and pdf._same_line(word.bbox, b)
    ]
    if len(gap) != 1:
        return False
    k = gap[0]
    unit, ref = labels[k], refs[target]
    if (
        unit.reason != "token_edit_error"
        or unit.token_count != 1
        or unit.tokens[0].operation != "insert"
        or pdf._visible(words[k].text) != pdf._visible(ref.text).replace("_", "")
        or (end - start == 2 and k != i - 1)
    ):
        return False
    corrections = [(target, k)]
    if target == j - 2:
        corrections.append((j - 1, i - 1))
    if parents and any(
        parents[index].source_region_index != parents[i].source_region_index
        or parents[index].tied_candidates > 1
        for _, index in corrections
    ):
        return False
    for t, index in corrections:
        exact = refs[t].text == words[index].text == labels[index].tokens[0].text
        _relink_previous(
            labels, refs, index, t, "all_native_tokens_equal" if exact else "token_edit_error", counts
        )
    return True


def _sloping_end(group, region, regions, words):
    if not _one_region(group, region, regions):
        return False
    start, left, right = [word.bbox for word in group]
    x, _, end, _ = region.bbox
    width = end - x
    height = max(pdf._height(left), pdf._height(right))
    if (
        start[2] - start[0] < 0.6 * width
        or not -0.2 * height <= left[0] - start[2] <= height
        or min(start[3], left[3]) - max(start[1], left[1]) < 0.5 * height
        or left[2] < end - 0.1 * width
        or right[0] > x + 0.1 * width
        or left[0] - right[2] < 0.6 * width
        or right[2] - start[0] < 0.25 * (right[2] - right[0])
        or right[1] - start[1] < 0.5 * height
        or not all(0.5 * height <= pdf._height(b) <= 1.5 * height for b in (start, left, right))
    ):
        return False
    (x0, y0), (x1, y1), (x2, y2) = [((x + r) / 2, (y + b) / 2) for x, y, r, b in (start, left, right)]
    if x1 <= x0:
        return False
    slope = (y1 - y0) / (x1 - x0)
    if not (0 < slope <= 0.15 and 0.6 * height <= y2 - y0 - slope * (x2 - x0) <= 1.6 * height):
        return False
    return not any(
        word.page == region.page
        and word not in group
        and w._page_box(word.bbox)
        and overlap(word.bbox, region.bbox) >= 0.5 * area(word.bbox)
        for word in words
    )


def _short_endings(result, prose, regions, words, sources, header_glyphs, replacements):
    labels, refs = result.labels, result.reference_tokens
    for start in range(len(words) - 2):
        j = replacements.get(words[start + 2].unit_id)
        if not j or refs[j].token_index != 1:
            continue
        a, i, k = (start, start + 1, start + 2) if sources else (start + 1, start + 2, start)
        prev, ref = refs[j - 1 : j + 1]
        key = ref.page, ref.region_id
        region = prose.get(key)
        if (
            not region
            or (header_glyphs or {}).get(ref.page)
            or region.category.casefold() not in {"paragraph", "text"}
            or region.alternatives
            or LITERAL_MARKUP.search(region.text)
            or (prev.page, prev.region_id, prev.token_index) != (*key, 0)
            or (j + 1 < len(refs) and (refs[j + 1].page, refs[j + 1].region_id) == key)
            or any(
                t.predicted_token_index != 0 or t.suffix_unit_id or t.continuation_unit_ids
                for t in (prev, ref)
            )
            or any(lab.token_count != 1 for lab in labels[start : start + 3])
            or any(labels[n].reason != "token_edit_error" for n in (i, k))
        ):
            continue
        anchor, left, right = [labels[n].tokens[0] for n in (a, i, k)]
        hyphen = words[i].text.endswith(("-", "‐"))
        stem = left.text[:-1] if hyphen else left.text
        if (
            stem + right.text != ref.text
            or not _spelling(stem + "-", right.text, ref.text)
            or words[k].text != right.text
            or any(LITERAL_MARKUP.search(words[n].text) for n in (a, i, k))
        ):
            continue
        parents = result.source_assignments[start : start + 3]
        if sources:
            if (
                not parents
                or any(
                    p.tied_candidates != 1 or p.source_region_index != parents[0].source_region_index
                    for p in parents
                )
                or parents[0].source_region_index is None
                or prev.operation != "replace"
                or prev.unit_id != words[i].unit_id
                or labels[a].reason != "token_edit_error"
                or (anchor.operation, left.operation, right.operation) != ("insert", "replace", "replace")
                or len(anchor.text) < 5
                or Levenshtein.distance(fold_dashes(anchor.text), fold_dashes(prev.text), score_cutoff=1) > 1
            ):
                continue
            source = sources[parents[0].source_region_index]
            if (
                source.page != ref.page
                or not source.text
                or LITERAL_MARKUP.search(source.text)
                or _tokens(source, region.category) != [anchor.text, ref.text]
                or not w._page_box(source.bbox)
                or any(
                    not w._page_box(t.bbox) or overlap(t.bbox, source.bbox) < 0.75 * area(t.bbox)
                    for t in words[start : start + 3]
                )
                or sum(
                    p.source_region_index == parents[0].source_region_index for p in result.source_assignments
                )
                != 3
            ):
                continue
        elif (
            not hyphen
            or any(p.candidate_count for p in parents)
            or prev.operation != "equal"
            or prev.unit_id != words[a].unit_id
            or labels[a].reason not in {"all_native_tokens_equal", "equivalent_dash"}
            or (anchor.operation, left.operation, right.operation) != ("equal", "replace", "insert")
        ):
            continue
        if _sloping_end((words[a], words[i], words[k]), region, regions, words):
            yield a, i, k, j


def _credit_pair(labels, refs, counts, i, k, j, *, wrapped=True):
    ref = replace(refs[j], operation="equal", unit_id=labels[i].unit_id)
    if wrapped:
        refs[j] = replace(ref, continuation_unit_ids=(labels[k].unit_id,), wrapped_text=ref.text)
    else:
        refs[j] = replace(ref, suffix_unit_id=labels[k].unit_id)
    for n in (i, k):
        _write(labels, n, refs[j], "exact_line_wrap" if wrapped else "exact_split_punctuation")
    counts.update(
        correct_units=2,
        incorrect_units=-2,
        prediction_equal=2,
        prediction_replace=-1,
        prediction_insert=-1,
        reference_equal=1,
        reference_replace=-1,
    )


def _exact_wraps(result, regions, words, pages, header_glyphs, sources):
    prose = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages
        and not r.uncertain
        and r.category.casefold().replace("-", "_") in _PROSE
        and w._page_box(r.bbox)
    }
    labels, refs = list(result.labels), list(result.reference_tokens)
    replacements = {ref.unit_id: j for j, ref in enumerate(refs) if ref.operation == "replace"}
    counts = Counter(result.accounting)
    trusted = {key: r for key, r in prose.items() if r.page in result.trusted_pages}
    for a, i, k, j in _short_endings(result, trusted, regions, words, sources, header_glyphs, replacements):
        if sources:
            actual, expected = labels[a].tokens[0].text, refs[j - 1].text
            reason = "token_edit_error"
            if fold_dashes(actual) == fold_dashes(expected):
                reason = "all_native_tokens_equal" if actual == expected else "equivalent_dash"
            _relink_previous(labels, refs, a, j - 1, reason, counts)
        _credit_pair(labels, refs, counts, i, k, j)
    for i in range(1, len(words) - 1):
        left, right = words[i : i + 2]
        hyphen = left.text.endswith("-")
        if left.page not in pages or left.page != right.page:
            continue
        j = replacements.get(right.unit_id)
        if not j or any(
            label.reason != "token_edit_error" or label.token_count != 1 for label in labels[i : i + 2]
        ):
            continue
        prev, ref = refs[j - 1 : j + 1]
        key = (ref.page, ref.region_id)
        region = prose.get(key)
        if (
            not region
            or left.page != ref.page
            or ref.predicted_token_index != 0
            or ref.continuation_unit_ids
            or ref.suffix_unit_id
            or (prev.page, prev.region_id, prev.token_index) != (*key, ref.token_index - 1)
        ):
            continue
        page = (header_glyphs or {}).get(ref.page)
        marked = left.text if sources else left.text.translate(_PRINTED_DASHES)
        numeric = re.fullmatch(r"[0-9]{2,}[-‐–]", marked) is not None
        if not hyphen and not sources and not numeric:
            continue
        first = left.text if numeric else left.text.removesuffix("-")
        if numeric:
            if (
                not page
                or labels[i].tokens[0].text + labels[i + 1].tokens[0].text != ref.text
                or not _one_region(words[i - 1 : i + 2], region, regions)
                or not w._line_break(left, right, pages)
            ):
                continue
        elif first + right.text != ref.text or (hyphen and not _spelling(left.text, right.text, ref.text)):
            continue
        parents = result.source_assignments[i : i + 2]
        if parents and (
            len({p.source_region_index for p in parents}) != 1 or any(p.tied_candidates > 1 for p in parents)
        ):
            continue
        boxes = [left.bbox, right.bbox]
        if any(not w._page_box(box) or overlap(region.bbox, box) < 0.7 * area(box) for box in boxes):
            continue
        if any(
            other is not region
            and other.page == ref.page
            and (
                not w._page_box(other.bbox)
                or (
                    any(overlap(other.bbox, box) >= 0.5 * area(box) for box in boxes)
                    and not _incidental_overlap(other, region, ref, right)
                )
            )
            for other in regions
        ):
            continue

        def anchor(k, t, key=key, ref=ref, j=j):
            if k < 0 or k >= len(words) or t < 0 or t >= len(refs):
                return False
            peer = refs[t]
            return (
                (peer.page, peer.region_id, peer.token_index) == (*key, ref.token_index + t - j)
                and peer.operation == "equal"
                and peer.unit_id == words[k].unit_id
                and labels[k].reason == "all_native_tokens_equal"
                and labels[k].token_count == 1
            )

        following = anchor(i + 2, j + 1)
        word_only = numeric and not sources
        if word_only:
            if following:
                if not w._word_neighbors(right, words[i + 2]) or not _one_region(
                    [words[i + 2]], region, regions
                ):
                    continue
            elif (
                not anchor(i - 2, j - 2)
                or not w._word_neighbors(words[i - 2], words[i - 1])
                or not _one_region([words[i - 2]], region, regions)
            ):
                continue
        if not hyphen or numeric:
            end = i + (2 if numeric else 3)
            if (
                (not numeric and not following)
                or not anchor(i - 1, j - 1)
                or labels[i].tokens[0].operation != "insert"
                or not _transcript_wrap(
                    region,
                    words[i - 1 : end],
                    result.source_assignments[i - 1 : end],
                    sources,
                    ref.text,
                    numeric=numeric,
                )
            ):
                continue
        if ref.page not in result.trusted_pages:
            if (
                hyphen
                or page
                or right.bbox[1] + right.bbox[3] <= left.bbox[1] + left.bbox[3]
                or not _one_region(words[i - 1 : i + 3], region, regions)
                or any(p.candidate_count != 1 for p in result.source_assignments[i - 1 : i + 3])
                or not _margin_wrap(
                    region, words[i - 1 : i + 3], f"{prev.text} {ref.text} {refs[j + 1].text}"
                )
            ):
                continue
        elif page:
            previous = words[i - 1] if word_only else prev
            if (
                region.alternatives
                or (not following and j + 1 < len(refs) and (refs[j + 1].page, refs[j + 1].region_id) == key)
                or not _printed_wrap(region, page, previous, first, left, right, strict=word_only)
            ):
                continue
        elif not (
            following
            and anchor(i - 1, j - 1)
            and (
                _margin_wrap(region, words[i - 1 : i + 3], f"{prev.text} {ref.text} {refs[j + 1].text}")
                or (not hyphen and _tilted_wrap(region, regions, words, i, result.source_assignments))
            )
        ):
            continue
        if any(
            word.page == ref.page
            and word.bbox
            and word not in (left, right)
            and (
                left.bbox[0] <= (word.bbox[0] + word.bbox[2]) / 2 <= region.bbox[2]
                and pdf._same_line(word.bbox, left.bbox)
                or region.bbox[0] <= (word.bbox[0] + word.bbox[2]) / 2 <= right.bbox[2]
                and pdf._same_line(word.bbox, right.bbox)
            )
            for word in words
        ):
            continue
        if labels[i].tokens[0].operation == "insert":
            if not anchor(i - 1, j - 1):
                continue
        elif (
            page
            and following
            and prev.operation == "replace"
            and prev.unit_id == left.unit_id
            and prev.predicted_token_index == 0
            and not prev.continuation_unit_ids
            and not prev.suffix_unit_id
        ):
            if not _restore_previous(labels, refs, words, i, j, anchor, counts, result.source_assignments):
                continue
        else:
            continue
        _credit_pair(labels, refs, counts, i, i + 1, j)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))


def _dotted_split(group, ref, region, regions, parents, sources):
    before, stem, suffix, after = group
    if not sources or not parents or any(p.tied_candidates != 1 for p in parents):
        return False
    index = parents[1].source_region_index
    if index is None or any(p.source_region_index != index for p in parents):
        return False
    expected, dot, ending = ref.text.partition(".^")
    if (
        not dot
        or suffix.text != ending
        or not ending.isalpha()
        or not (
            stem.text == expected
            or (
                expected.isalpha()
                and len(expected) >= 3
                and stem.text.endswith(".")
                and stem.text[:-1].isalpha()
                and len(stem.text) == len(expected) + 1
                and Levenshtein.distance(stem.text[:-1], expected, score_cutoff=1) == 1
            )
        )
    ):
        return False
    parts = w._reference_parts(region, ())
    if len(parts) != 1 or (
        (0, ref.token_index),
        expected + "." + ending,
        len(expected) + 1,
    ) not in w._prose_superscripts(parts):
        return False
    source = sources[index]
    native = stem.text + "<sup>" + ending + "</sup>"
    if (
        source.page != region.page
        or not source.text
        or source.text.split().count(native) != 1
        or any(t.page != region.page or not w._page_box(t.bbox) for t in group)
        or not w._superscript_neighbors(stem, suffix)
        or not w._word_neighbors(before, stem)
        or not (w._word_neighbors(suffix, after) or w._superscript_neighbors(suffix, after))
    ):
        return False
    for other in regions:
        if other.page != region.page:
            continue
        if not w._page_box(other.bbox):
            return False
        if (
            region.category.casefold() == "caption"
            and other.category.casefold() in {"figure", "image", "picture"}
            and not other.uncertain
            and area(other.bbox) > area(region.bbox)
            and overlap(region.bbox, other.bbox) >= 0.5 * area(region.bbox)
        ):
            continue
        shares = [overlap(t.bbox, other.bbox) / area(t.bbox) for t in group]
        if other is region:
            if min(shares) < 0.75:
                return False
        elif max(shares) >= 0.5:
            return False
    return True


def recover(result, regions, words, pages, header_glyphs=None, *, source_regions=None):
    trusted = set(result.trusted_pages).intersection(pages)
    if trusted or (source_regions and pages and result.accounting["prediction_insert"]):
        result = _exact_wraps(result, regions, words, pages, header_glyphs, source_regions)
    pages = trusted
    if not pages:
        return result
    prose = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages
        and r.category.casefold().replace("-", "_") in _PROSE | {"title"}
        and not r.uncertain
        and not r.alternatives
        and w._page_box(r.bbox)
    }
    labels, refs = list(result.labels), list(result.reference_tokens)
    replacements = {ref.unit_id: j for j, ref in enumerate(refs) if ref.operation == "replace"}
    counts = Counter(result.accounting)
    for i in range(1, len(words) - 2):
        wrap = words[i].text.endswith(("-", "‐"))
        slash = "/" in words[i].text or (words[i].text.endswith(",") and "/" in words[i + 1].text)
        if (
            words[i].page not in pages
            or not (wrap or slash)
            and (not source_regions or not words[i + 1].text.isalpha() or len(words[i + 1].text) > 3)
        ):
            continue
        group = words[i - 1 : i + 3]
        previous, left, right, following = labels[i - 1 : i + 3]
        if (
            any(r.reason != "token_edit_error" or r.token_count != 1 for r in (left, right))
            or any(r.reason != "all_native_tokens_equal" or r.token_count != 1 for r in (previous, following))
            or {left.tokens[0].operation, right.tokens[0].operation} != {"insert", "replace"}
        ):
            continue
        linked = left if left.tokens[0].operation == "replace" else right
        j = replacements.get(linked.unit_id)
        if j is None or j == 0 or j + 1 >= len(refs):
            continue
        ref = refs[j]
        region = prose.get((ref.page, ref.region_id))
        token = linked.tokens[0]
        if (
            not region
            or ref.continuation_unit_ids
            or ref.suffix_unit_id
            or ref.predicted_token_index != 0
            or (token.reference_page, token.reference_id, token.reference_token_index, token.reference_text)
            != (ref.page, ref.region_id, ref.token_index, ref.text)
        ):
            continue
        if any(
            label.tokens[0] != w.TokenAlignment(0, word.text, "equal", ref.region_id, ref.page, k, word.text)
            or anchor.unit_id != word.unit_id
            or anchor.operation != "equal"
            for label, word, anchor, k in (
                (previous, group[0], refs[j - 1], ref.token_index - 1),
                (following, group[3], refs[j + 1], ref.token_index + 1),
            )
        ):
            continue
        parents = result.source_assignments[i - 1 : i + 3]
        if parents and (
            len({p.source_region_id for p in parents}) != 1 or any(p.tied_candidates > 1 for p in parents)
        ):
            continue
        first, second = group[1].text, group[2].text
        compound = (
            first + second == ref.text
            and re.fullmatch(r"[0-9]{1,2}-", first)
            and second.isalpha()
            and len(second) >= 4
        )
        if region.category.casefold() == "title" and not compound:
            continue
        if slash or compound:
            if LITERAL_MARKUP.search(region.text):
                continue
            if source_regions:
                index = parents[1].source_region_index if parents else None
                if (
                    index is None
                    or any(p.tied_candidates != 1 or p.source_region_index != index for p in parents)
                    or LITERAL_MARKUP.search(source_regions[index].text or "")
                ):
                    continue
            if compound:
                if _line_reset(group, region, regions, words, pages, printed=True) and _printed_compound(
                    region, (header_glyphs or {}).get(ref.page), group
                ):
                    _credit_pair(labels, refs, counts, i, i + 1, j)
            elif (
                _slash_wrap(first, second, ref.text)
                and _line_reset(group, region, regions, words, pages)
                and group[1].bbox[0] > group[2].bbox[2]
            ):
                _credit_pair(labels, refs, counts, i, i + 1, j)
            elif _price_pair(group, ref.text, region, regions, words):
                _credit_pair(labels, refs, counts, i, i + 1, j, wrapped=False)
            continue
        if wrap:
            correct = _exact_piece(first, second, ref.text)
            if correct is None or not _line_reset(group, region, regions, words, pages):
                continue
        elif _dotted_split(group, ref, region, regions, parents, source_regions):
            correct = 1
        else:
            continue
        kind = "line_wrap" if wrap else "superscript"
        refs[j] = replace(
            ref,
            unit_id=left.unit_id,
            continuation_unit_ids=(right.unit_id,),
            wrapped_text=first[:-1] + second if wrap else None,
            superscript_text=None if wrap else first + second,
        )
        for k, raw in enumerate((first, second)):
            credit = int(k == correct)
            op = "equal" if credit else "replace"
            token = w.TokenAlignment(0, raw, op, ref.region_id, ref.page, ref.token_index, ref.text)
            labels[i + k] = replace(
                labels[i + k],
                reason=kind + ("_part" if credit else "_error"),
                status="predicted",
                correctness=credit,
                matched_tokens=credit,
                incorrect_tokens=1 - credit,
                reference_ids=(ref.region_id,),
                tokens=(token,),
            )
        counts.update(correct_units=1, incorrect_units=-1, prediction_equal=1, prediction_insert=-1)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
