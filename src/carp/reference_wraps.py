import re
from collections import Counter
from dataclasses import replace

from rapidfuzz.distance import Levenshtein

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _inside_region, _tokens, _write

_PROSE = {"text", "paragraph", "list_item", "caption", "footnote", "section_header", "title"}
_WORD = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*")


def _spelling(left, right, target):
    stem = left[:-1].lstrip("([{\"'")
    tail = right.rstrip(".,;:!?)]}\"'")
    return (
        left.endswith("-")
        and len(stem) >= 2
        and stem[-2:].isalpha()
        and len(tail) >= 2
        and tail[:2].isalpha()
        and _WORD.fullmatch(stem)
        and _WORD.fullmatch(tail)
        and target in (left + right, left[:-1] + right)
    )


def _anchored_lines(a, b, source, before, after):
    first, last = before.bbox, after.bbox
    if before.page != source.page or after.page != source.page or not all(map(w._page_box, (first, last))):
        return False
    h1, h2 = first[3] - first[1], last[3] - last[1]
    height = max(h1, h2)
    step = (last[1] + last[3] - first[1] - first[3]) / (2 * height)
    if min(h1, h2) < 0.5 * height or not 0.5 <= step <= 1.9:
        return False

    def vertical_overlap(piece, row):
        return max(0, min(piece[3], row[3]) - max(piece[1], row[1]))

    for anchor, other, piece, gap in ((first, last, a, a[0] - first[2]), (last, first, b, last[0] - b[2])):
        heights = anchor[3] - anchor[1], piece[3] - piece[1]
        if (
            overlap(anchor, source.bbox) < 0.8 * area(anchor)
            or not 0 <= gap <= height
            or min(heights) * 3 < max(heights)
            or vertical_overlap(piece, anchor) <= vertical_overlap(piece, other)
        ):
            return False
    return True


def _explicit_break(left, right, source):
    first, second = re.escape(left.text.strip()), re.escape(right.text.strip())
    return len(re.findall(rf"(?<!\S){first}[ \t]*\r?\n[ \t]*{second}(?!\S)", source.text)) == 1


def _reset(left, right, source, neighbors=None, *, retained=False):
    a, b, box = left.bbox, right.bbox, source.bbox
    if not all(map(w._page_box, (a, b, box))):
        return False
    height = max(a[3] - a[1], b[3] - b[1])
    margin = 0.25 * (box[2] - box[0])
    step = (b[1] + b[3] - a[1] - a[3]) / (2 * height)
    if b[0] > box[0] + margin or b[2] >= a[0] or overlap(b, box) < 0.8 * area(b):
        return False
    if overlap(a, box) < 0.8 * area(a):
        return (
            box[2] - margin <= a[0] < box[2] < a[2] <= box[2] + margin
            and box[2] - a[0] >= 0.1 * (a[2] - a[0])
            and min(a[3], box[3]) - max(a[1], box[1]) >= 0.8 * (a[3] - a[1])
            and 0.5 <= step <= 2.5
            and neighbors is not None
            and _anchored_lines(a, b, source, *neighbors)
            and _explicit_break(left, right, source)
        )
    regular = (
        a[2] >= box[2] - margin and min(a[3] - a[1], b[3] - b[1]) >= 0.5 * height and -0.25 <= step <= 2.5
    )
    if regular and step >= 0.5:
        return True
    if not regular and (step <= 0 or not neighbors or not _anchored_lines(a, b, source, *neighbors)):
        return False
    if not regular and retained and 0.5 <= step <= 2.5 and 0 <= box[2] - a[2] < b[2] - b[0]:
        return True
    return _explicit_break(left, right, source)


def _verified_wrap(result, words, i, j, source, native):
    refs = result.reference_tokens
    ref = refs[j]
    key = ref.page, ref.region_id
    parent = result.source_assignments[i].source_region_index

    def anchor(k, offset):
        if not 0 <= k < len(result.labels) or not 0 <= j + offset < len(refs):
            return False
        label, peer = result.labels[k], refs[j + offset]
        assignment = result.source_assignments[k]
        return (
            (peer.page, peer.region_id, peer.token_index) == (*key, ref.token_index + offset)
            and peer.operation == "equal"
            and peer.unit_id == label.unit_id
            and label.reason == "all_native_tokens_equal"
            and label.token_count == 1
            and assignment.source_region_index == parent
            and assignment.tied_candidates == 1
        )

    if not anchor(i - 1, -1):
        return False
    following = anchor(i + 2, 1)
    neighbors = (words[i - 1], words[i + 2]) if following else None
    left, right = words[i : i + 2]
    retained = left.text + right.text == ref.text
    if retained and following and all(word.bbox is None for word in words[i - 1 : i + 3]):
        seam = r"(?:[ \t]*\r?\n[ \t]*)?"
        compound = re.escape(left.text) + seam + re.escape(right.text)
        phrase = r"\s+".join((re.escape(refs[j - 1].text), compound, re.escape(refs[j + 1].text)))
        return len(re.findall(r"(?<!\S)" + phrase + r"(?!\S)", source.text)) == 1
    if not _reset(left, right, source, neighbors, retained=retained):
        return False
    if following:
        phrase = [refs[j - 1].text, ref.text, refs[j + 1].text]
    elif anchor(i - 2, -2):
        phrase = [refs[j - 2].text, refs[j - 1].text, ref.text]
    else:
        return (
            ref.token_index == 1
            and sum(c.isalpha() for c in refs[j - 1].text) >= 4
            and (j + 1 == len(refs) or (refs[j + 1].page, refs[j + 1].region_id) != key)
            and native == [refs[j - 1].text, ref.text]
        )
    choices = [phrase]
    if retained and _explicit_break(left, right, source):
        unhyphenated = phrase.copy()
        unhyphenated[-2 if following else -1] = left.text[:-1] + right.text
        choices.append(unhyphenated)
    return sum(native[k : k + len(phrase)] in choices for k in range(len(native))) == 1


def _line_tail(i, j, labels, refs, words, parents, source, native, counts, *, anchored=False):
    ref = refs[j]
    parent = parents[i].source_region_index
    start, end = i + (1 if anchored else 2), j + 1
    while end < len(refs) and (refs[end].page, refs[end].region_id) == (ref.page, ref.region_id):
        if refs[end].operation != "delete":
            return
        end += 1
    size = end - j - 1
    if size < 2 or len(native) <= size or native[-size - 1] != ref.text:
        return

    if anchored:
        if size < 3 or native[-size - 2 :] != [r.text for r in refs[j - 1 : end]]:
            return

    def free(k):
        if k >= len(words):
            return False
        label, assignment = labels[k], parents[k]
        box = words[k].bbox
        return (
            assignment.source_region_index == parent
            and assignment.tied_candidates == 1
            and label.reason == "token_edit_error"
            and label.token_count == 1
            and label.tokens[0].operation == "insert"
            and w._page_box(box)
            and overlap(box, source.bbox) >= 0.8 * area(box)
        )

    values = native[-size:]
    spans = []
    k = start
    for offset, value in enumerate(values):
        if not free(k) or not (
            w._word_neighbors(words[k - 1], words[k]) or (anchored and _reset(words[k - 1], words[k], source))
        ):
            return
        piece = labels[k].tokens[0].text
        if piece == value:
            spans.append((k,))
            k += 1
        elif (
            value == refs[j + 1 + offset].text
            and words[k].text.rstrip().endswith(("-", "‐"))
            and free(k + 1)
            and _spelling(piece, labels[k + 1].tokens[0].text, value)
            and _reset(words[k], words[k + 1], source)
        ):
            spans.append((k, k + 1))
            k += 2
        else:
            return
    if k < len(labels) and parents[k].source_region_index == parent:
        return
    if anchored and not any(len(span) == 2 for span in spans):
        return
    targets = refs[j + 1 : end]
    errors = [(v, t.text) for v, t in zip(values, targets, strict=True) if v != t.text]
    if errors:
        a, b = errors[0]
        if len(errors) != 1 or size < 4 or len(a) != len(b):
            return
        diffs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        if len(diffs) != 1 or not all(c.isalpha() for c in diffs[0]):
            return
    for offset, target in enumerate(targets):
        span = spans[offset]
        exact = target.text == values[offset]
        operation = "equal" if exact else "replace"
        link = replace(
            target,
            unit_id=words[span[0]].unit_id,
            predicted_token_index=0,
            operation=operation,
            continuation_unit_ids=tuple(words[k].unit_id for k in span[1:]),
            wrapped_text=target.text if len(span) == 2 else None,
        )
        refs[j + 1 + offset] = link
        reason = "all_native_tokens_equal" if exact else "token_edit_error"
        for k in span:
            _write(labels, k, link, "exact_line_wrap" if len(span) == 2 else reason)
        credit = len(span) if exact else 0
        counts.update(
            correct_units=credit, incorrect_units=-credit, prediction_insert=-len(span), reference_delete=-1
        )
        counts["prediction_" + operation] += len(span)
        counts["reference_" + operation] += 1


def recover(result, regions, words, source_regions):
    parents = result.source_assignments
    if not source_regions or not parents:
        return result
    blocks = {(r.page, r.region_id): r for r in regions}
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    replacements = {r.unit_id: j for j, r in enumerate(refs) if r.operation == "replace"}
    cache = {}
    for i in range(1, len(words) - 1):
        left, right = words[i : i + 2]
        if left.page != right.page or not left.text.rstrip().endswith(("-", "‐")):
            continue
        pair = labels[i : i + 2]
        parent = parents[i].source_region_index
        if (
            parent is None
            or parents[i + 1].source_region_index != parent
            or any(p.tied_candidates != 1 for p in parents[i : i + 2])
            or any(label.reason != "token_edit_error" or label.token_count != 1 for label in pair)
        ):
            continue
        a, b = (label.tokens[0] for label in pair)
        if {a.operation, b.operation} != {"insert", "replace"}:
            continue
        linked, token = (left, a) if a.operation == "replace" else (right, b)
        j = replacements.get(linked.unit_id)
        if j is None:
            continue
        ref = refs[j]
        source = source_regions[parent]
        region = blocks[ref.page, ref.region_id]
        category = region.category.casefold().replace("-", "_")
        if (
            ref.page != left.page
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or (token.reference_page, token.reference_id, token.reference_token_index, token.reference_text)
            != (ref.page, ref.region_id, ref.token_index, ref.text)
            or category not in _PROSE
            or region.uncertain
            or region.alternatives
            or not source.text
            or not _spelling(a.text, b.text, ref.text)
            or any(
                LITERAL_MARKUP.search(t) or "<table" in t.casefold()
                for t in (source.text, region.text, left.text, right.text)
            )
        ):
            continue
        key = parent, category
        if key not in cache:
            cache[key] = _tokens(source, category)
        if not _verified_wrap(result, words, i, j, source, cache[key]):
            continue
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=left.unit_id,
            continuation_unit_ids=(right.unit_id,),
            wrapped_text=ref.text,
        )
        for k in (i, i + 1):
            _write(labels, k, refs[j], "exact_line_wrap")
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-1,
            prediction_insert=-1,
            reference_equal=1,
            reference_replace=-1,
        )
        _line_tail(i, j, labels, refs, words, parents, source, cache[key], counts)
    units = {w.unit_id: i for i, w in enumerate(words)}
    for j, ref in enumerate(refs[:-1]):
        if j == 0 or ref.operation != "equal" or refs[j + 1].operation != "delete":
            continue
        i = units.get(ref.unit_id)
        if i is None or i == 0 or i + 1 >= len(words) or labels[i + 1].reason != "token_edit_error":
            continue
        previous = refs[j - 1]
        region = blocks[ref.page, ref.region_id]
        category = region.category.casefold().replace("-", "_")
        parent = parents[i].source_region_index
        if (
            category not in _PROSE
            or region.uncertain
            or region.alternatives
            or parent is None
            or parents[i - 1].source_region_index != parent
            or any(p.tied_candidates != 1 for p in parents[i - 1 : i + 1])
            or (previous.page, previous.region_id, previous.token_index)
            != (ref.page, ref.region_id, ref.token_index - 1)
            or previous.unit_id != words[i - 1].unit_id
            or any(
                label.reason != "all_native_tokens_equal" or label.token_count != 1
                for label in labels[i - 1 : i + 1]
            )
        ):
            continue
        source = source_regions[parent]
        if (
            not w._page_box(source.bbox)
            or not source.text
            or any(LITERAL_MARKUP.search(t) or "<table" in t.casefold() for t in (region.text, source.text))
        ):
            continue
        _line_tail(
            i, j, labels, refs, words, parents, source, _tokens(source, category), counts, anchored=True
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))


def _row_height(words, labels, refs, parents, edge, j, direction, width, height):
    target = refs[j]
    parent = parents[edge].source_region_index if parents else None
    x0, y0, x1, y1 = words[edge].bbox
    mid = (x0 + x1) / 2
    points = []
    substitutions = 0
    for step in range(1, min(64, len(words))):
        i, k = edge + step * direction, j + step * direction
        if not (0 <= i < len(words) and 0 <= k < len(refs)):
            break
        peer, word = refs[k], words[i]
        if (
            word.page != target.page
            or not w._page_box(word.bbox)
            or labels[i].token_count != 1
            or peer.unit_id != word.unit_id
            or not (
                peer.operation == "equal"
                and labels[i].reason == "all_native_tokens_equal"
                or (
                    not parents
                    and not substitutions
                    and peer.operation == "replace"
                    and labels[i].reason == "token_edit_error"
                )
            )
            or (peer.page, peer.region_id, peer.token_index)
            != (target.page, target.region_id, target.token_index + step * direction)
            or (
                parents
                and (
                    parent is None
                    or parents[i].source_region_index != parent
                    or parents[i].tied_candidates != 1
                )
            )
        ):
            break
        a, b, c, d = word.bbox
        prev = words[i - direction].bbox
        gap = a - prev[2] if direction == 1 else prev[0] - c
        if not -0.2 * height <= gap <= 1.5 * height or not 0.5 * height <= d - b <= 1.5 * height:
            break
        substitutions += int(peer.operation == "replace")
        points.append(((a + c) / 2, (b + d) / 2))
    if len(points) - substitutions < 5 or abs(points[-1][0] - points[0][0]) < 0.55 * width:
        return None
    x = sum(x for x, y in points) / len(points)
    y = sum(y for x, y in points) / len(points)
    slope = sum((u - x) * (v - y) for u, v in points) / sum((u - x) ** 2 for u, v in points)
    offset = y - slope * x
    if any(abs(v - (offset + slope * u)) > 0.35 * height for u, v in [*points, (mid, (y0 + y1) / 2)]):
        return None
    return slope, offset


def _short_last_line(words, labels, refs, start, j, region, baseline, height):
    if not 0 <= region.bbox[3] - words[start].bbox[1] <= 1.5 * height:
        return False
    for step in range(6):
        if j + step >= len(refs) or (refs[j + step].page, refs[j + step].region_id) != (
            region.page,
            region.region_id,
        ):
            return True
        if start + step >= len(words):
            return False
        word = words[start + step]
        if not w._page_box(word.bbox) or word.page != region.page:
            return False
        if step and (
            labels[start + step].reason != "all_native_tokens_equal"
            or labels[start + step].token_count != 1
            or refs[j + step].unit_id != word.unit_id
            or not w._word_neighbors(words[start + step - 1], word)
        ):
            return False
        a, b, c, d = word.bbox
        delta = (b + d) / 2 - (baseline[0] * (a + c) / 2 + baseline[1])
        if not 0.6 * height <= delta <= 1.6 * height:
            return False
    return False


def recover_skewed(result, regions, words, pages):
    if not pages:
        return result
    blocks = {(r.page, r.region_id): r for r in regions}
    labels, refs = list(result.labels), list(result.reference_tokens)
    parents = result.source_assignments
    if not any(p.candidate_count for p in parents):
        parents = ()
    counts = Counter(result.accounting)
    replaced = {r.unit_id: j for j, r in enumerate(refs) if r.operation == "replace"}
    for i in range(len(words) - 1):
        left, right = words[i : i + 2]
        if (
            left.page not in pages
            or right.page != left.page
            or not left.text.endswith(("-", "‐"))
            or not all(map(w._page_box, (left.bbox, right.bbox)))
            or any(lab.reason != "token_edit_error" or lab.token_count != 1 for lab in labels[i : i + 2])
            or {lab.tokens[0].operation for lab in labels[i : i + 2]} != {"insert", "replace"}
        ):
            continue
        j = replaced.get(left.unit_id, replaced.get(right.unit_id))
        if j is None:
            continue
        ref = refs[j]
        region = blocks[ref.page, ref.region_id]
        if (
            ref.page != left.page
            or ref.predicted_token_index != 0
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or region.category.casefold().replace("-", "_") not in _PROSE
            or region.alternatives
            or region.uncertain
            or not w._page_box(region.bbox)
            or LITERAL_MARKUP.search(region.text)
            or not _spelling(labels[i].tokens[0].text, labels[i + 1].tokens[0].text, ref.text)
            or (
                parents
                and (
                    parents[i].source_region_index != parents[i + 1].source_region_index
                    or any(p.tied_candidates != 1 for p in parents[i : i + 2])
                )
            )
        ):
            continue
        a, b = left.bbox, right.bbox
        height = max(a[3] - a[1], b[3] - b[1])
        x0, _, x1, _ = region.bbox
        width = x1 - x0
        if (
            min(a[3] - a[1], b[3] - b[1]) < 0.5 * height
            or abs(a[1] + a[3] - b[1] - b[3]) > height
            or a[0] - b[2] < 0.6 * width
            or a[2] < x1 - 0.1 * width
            or b[0] > x0 + 0.1 * width
            or any(overlap(piece, region.bbox) < 0.8 * area(piece) for piece in (a, b))
            or any(
                other.page == ref.page
                and other is not region
                and other.bbox
                and overlap(piece, other.bbox) >= 0.5 * area(piece)
                for other in regions
                for piece in (a, b)
            )
        ):
            continue
        first = _row_height(words, labels, refs, parents, i, j, -1, width, height)
        second = _row_height(words, labels, refs, parents, i + 1, j, 1, width, height)
        if not first:
            continue
        if second:
            if not all(
                0.6 * height <= (second[0] - first[0]) * x + second[1] - first[1] <= 1.8 * height
                for x in (x0, x1)
            ):
                continue
        else:
            if parents or not _short_last_line(words, labels, refs, i + 1, j, region, first, height):
                continue
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=left.unit_id,
            continuation_unit_ids=(right.unit_id,),
            wrapped_text=ref.text,
        )
        for k in (i, i + 1):
            _write(labels, k, refs[j], "exact_line_wrap")
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-1,
            prediction_insert=-1,
            reference_equal=1,
            reference_replace=-1,
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))


def _anchored_step(a, b, region, category, retained):
    x0, _, x1, _ = region.bbox
    width = x1 - x0
    height = max(a[3] - a[1], b[3] - b[1])
    step = (b[1] + b[3] - a[1] - a[3]) / (2 * height)
    if min(a[3] - a[1], b[3] - b[1]) < 0.5 * height or not 0.6 <= step <= 1.9:
        return False
    if category == "section_header":
        if min(a[2] - a[0], b[2] - b[0]) >= 0.55 * width and abs(a[0] + a[2] - b[0] - b[2]) <= 0.2 * width:
            return b[1] >= a[3] and a[1] >= region.bbox[1] + 0.7 * height
        if b[0] > x0 + 0.3 * width:
            return False
    elif b[0] > x0 + 0.15 * width:
        return False
    return a[0] > b[2] and (a[2] >= x1 - 0.15 * width or (retained and 0 <= x1 - a[2] < b[2] - b[0]))


def _native_compound(words, i, last):
    previous, left, right = words[i - 1 : i + 2]
    if not w._line_break(left, right, {left.page}) or left.bbox[0] <= right.bbox[2]:
        return False
    return w._word_neighbors(previous, left) or (last == i + 2 and w._word_neighbors(right, words[last]))


def _repeated_break(words, i, region, category, refs, j, shifted, last):
    prefix, left, right, following = words[i - 1 : i + 3]
    if not (
        w._line_break(left, right, {region.page})
        and _reset(left, right, region)
        and w._word_neighbors(prefix, left)
        and w._word_neighbors(right, following)
    ):
        return False
    phrase = [r.text for r in refs[j - (3 if shifted else 1) : j + last - i]]
    for text in (region.text, *region.alternatives):
        if LITERAL_MARKUP.search(text) or "<table" in text.lower():
            return False
        stream = _tokens(replace(region, text=text, alternatives=()), category)
        if sum(stream[k : k + len(phrase)] == phrase for k in range(len(stream))) != 1:
            return False
    return True


def recover_anchored(result, regions, words, sources, pages):
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    blocks = {(r.page, r.region_id): r for r in regions}
    replaced = {r.unit_id: j for j, r in enumerate(refs) if r.operation == "replace"}
    parents = result.source_assignments
    for i in range(2, len(words) - 1):
        prefix, left, right = words[i - 1 : i + 2]
        if not left.text.endswith(("-", "‐")):
            continue
        j = replaced.get(right.unit_id)
        if (
            j is None
            or j < 2
            or any(lab.reason != "token_edit_error" or lab.token_count != 1 for lab in labels[i : i + 2])
        ):
            continue
        target = refs[j]
        region = blocks[target.page, target.region_id]
        category = region.category.casefold().replace("-", "_")
        trusted = left.page in pages
        a, b = (lab.tokens[0].text for lab in labels[i : i + 2])
        repeated = right.text.startswith(("-", "‐"))
        if repeated and (
            not trusted
            or i + 2 >= len(words)
            or not w._page_box(region.bbox)
            or not b.startswith("-")
            or a + b[1:] != target.text
            or left.text.replace("‐", "-") != a
            or right.text.replace("‐", "-") != b
        ):
            continue
        if (
            target.page != left.page
            or category not in _PROSE
            or region.uncertain
            or (region.alternatives and not repeated)
            or LITERAL_MARKUP.search(region.text)
            or "<table" in region.text.lower()
            or not _spelling(a, b[1:] if repeated else b, target.text)
            or not all(w._page_box(word.bbox) and word.page == target.page for word in (prefix, left, right))
        ):
            continue
        retained = left.text + right.text == target.text
        if trusted:
            if not repeated and (
                not w._page_box(region.bbox)
                or not _anchored_step(left.bbox, right.bbox, region, category, retained)
            ):
                continue
        elif (
            sources
            or not retained
            or labels[i].tokens[0].operation != "insert"
            or region.text.split().count(target.text) != 1
        ):
            continue

        def local(k, target=target, j=j):
            return 0 <= k < len(refs) and (refs[k].page, refs[k].region_id, refs[k].token_index) == (
                target.page,
                target.region_id,
                target.token_index + k - j,
            )

        def exact(h, k):
            return (
                0 <= h < len(words)
                and local(k)
                and refs[k].operation == "equal"
                and refs[k].unit_id == words[h].unit_id
                and labels[h].reason == "all_native_tokens_equal"
                and labels[h].token_count == 1
            )

        def plain(r):
            return (
                r.operation == "replace"
                and r.predicted_token_index == 0
                and not r.suffix_unit_id
                and not r.continuation_unit_ids
            )

        if not plain(target) or not local(j - 2):
            continue
        shifted = labels[i].tokens[0].operation == "replace"
        first = i - 1
        prior = refs[j - 1]
        action = None
        if shifted:
            if not plain(prior) or prior.unit_id != left.unit_id or labels[i - 1].token_count != 1:
                continue
            prev = labels[i - 1].tokens[0]
            if repeated:
                missed = refs[j - 2]
                if not (
                    plain(missed)
                    and missed.unit_id == prefix.unit_id
                    and labels[i - 1].reason == "token_edit_error"
                    and prev.operation == "replace"
                    and prev.text == prefix.text == prior.text
                    and exact(i - 2, j - 3)
                    and w._word_neighbors(words[i - 2], prefix)
                ):
                    continue
                action = "prefix"
            elif (
                prev.operation == "insert"
                and min(len(prefix.text), len(prior.text)) >= 5
                and prefix.text.isalpha()
                and prior.text.isalpha()
                and Levenshtein.distance(prefix.text, prior.text) == 1
            ):
                action = "substitution"
            elif prev.operation == "replace" and refs[j - 2].unit_id == prefix.unit_id and plain(refs[j - 2]):
                if refs[j - 2].text + prior.text == prefix.text:
                    action = "joined"
                elif (
                    refs[j - 2].text in {"'", '"'}
                    and prefix.text == prior.text
                    and words[i - 2].text.endswith(("’", "”", "'", '"'))
                ):
                    action = "quote"
            elif exact(i - 1, j - 2) and left.bbox[0] - prefix.bbox[2] >= 2 * (left.bbox[3] - left.bbox[1]):
                gap = [
                    h
                    for h, word in enumerate(words)
                    if word.page == target.page
                    and w._page_box(word.bbox)
                    and prefix.bbox[2] <= word.bbox[0] < word.bbox[2] <= left.bbox[0]
                    and min(word.bbox[3], left.bbox[3]) > max(word.bbox[1], left.bbox[1])
                ]
                if not gap and not any(
                    word.page == target.page
                    and not w._page_box(word.bbox)
                    and any(token.operation == "insert" for token in label.tokens)
                    for word, label in zip(words, labels, strict=True)
                ):
                    action = "omission"
                elif len(gap) == 1 and not sources:
                    h = gap[0]
                    item = labels[h]
                    if (
                        item.token_count == 1
                        and item.reason == "token_edit_error"
                        and item.tokens[0].operation == "insert"
                        and words[h].text == item.tokens[0].text == prior.text
                        and w._word_neighbors(prefix, words[h])
                        and w._word_neighbors(words[h], left)
                        and _inside_region(words[h], region, regions)
                    ):
                        action = "displaced"
                        extra = h
            if not action:
                continue
        elif labels[i].tokens[0].operation != "insert":
            continue
        if action == "quote":
            first = i - 2
            if not exact(i + 2, j + 1) or not exact(i + 3, j + 2):
                continue
            last = i + 3
        else:
            k = j - 1 if not shifted else j - 3 if action in ("joined", "prefix") else j - 2
            first = i - 1 if action in (None, "omission", "displaced") else i - 2
            if not exact(first, k):
                continue
            if repeated and not exact(i + 2, j + 1):
                if not (
                    sources
                    and not shifted
                    and exact(i + 3, j + 2)
                    and plain(refs[j + 1])
                    and refs[j + 1].unit_id == words[i + 2].unit_id
                    and labels[i + 2].token_count == 1
                    and labels[i + 2].reason == "token_edit_error"
                    and refs[j + 1].text.isdecimal()
                    and labels[i + 2].tokens[0].text.isdecimal()
                    and w._word_neighbors(words[i + 2], words[i + 3])
                ):
                    continue
                last = i + 3
            elif local(j + 1):
                if not exact(i + 2, j + 1):
                    continue
                last = i + 2
            else:
                if not exact(first - 1, k - 1):
                    continue
                first -= 1
                last = i + 1
        if repeated and not _repeated_break(words, i, region, category, refs, j, shifted, last):
            continue
        span = range(first, last + 1)
        if sources:
            parent = parents[i].source_region_index if parents else None
            if parent is None or any(
                parents[h].source_region_index != parent or parents[h].tied_candidates != 1 for h in span
            ):
                continue
            source = sources[parent]
            if not source.text or LITERAL_MARKUP.search(source.text) or "<table" in source.text.lower():
                continue
            native = _tokens(source, category)
            phrase = [labels[h].tokens[0].text for h in span if h != i + 1]
            phrase[i - first] = target.text
            variants = [phrase]
            if repeated:
                doubled = phrase.copy()
                doubled[i - first] = a + b
                variants.append(doubled)
            if "-" in target.text and left.text + right.text != target.text:
                variants.append([labels[h].tokens[0].text for h in span])
            if sum(native[k : k + len(v)] == v for v in variants for k in range(len(native))) != 1:
                continue
        elif any(words[h].source_region_id for h in span):
            continue
        if not trusted:
            if not _native_compound(words, i, last):
                continue
        elif not all(_inside_region(words[h], region, regions) for h in span):
            if not (
                sources
                and last == i + 1
                and all(_inside_region(words[h], region, regions) for h in range(first, last))
                and _reset(left, right, source)
                and overlap(right.bbox, region.bbox) >= 0.45 * area(right.bbox)
                and not any(
                    r is not region and r.page == target.page and r.bbox and overlap(right.bbox, r.bbox)
                    for r in regions
                )
            ):
                continue
        if action == "substitution":
            refs[j - 1] = replace(prior, unit_id=prefix.unit_id)
            _write(labels, i - 1, refs[j - 1], "token_edit_error")
            counts.update(prediction_insert=-1, prediction_replace=1)
        elif action == "displaced":
            refs[j - 1] = replace(prior, operation="equal", unit_id=words[extra].unit_id)
            _write(labels, extra, refs[j - 1], "all_native_tokens_equal")
            counts.update(
                correct_units=1,
                incorrect_units=-1,
                prediction_equal=1,
                prediction_insert=-1,
                reference_replace=-1,
                reference_equal=1,
            )
        elif action:
            missing = j - 2 if action in ("quote", "prefix") else j - 1
            if action == "quote":
                owner = labels[i - 2]
                mark = refs[missing]
                if (
                    j < 3
                    or not local(j - 3)
                    or not plain(refs[j - 3])
                    or refs[j - 3].unit_id != owner.unit_id
                    or owner.token_count != 1
                    or owner.reason != "token_edit_error"
                    or not owner.tokens[0].text.endswith(mark.text)
                ):
                    continue
                body = replace(owner.tokens[0], text=owner.tokens[0].text[:-1])
                quote = w.TokenAlignment(
                    1, mark.text, "equal", mark.region_id, mark.page, mark.token_index, mark.text
                )
                labels[i - 2] = replace(owner, tokens=(body, quote), matched_tokens=1, token_count=2)
                refs[missing] = replace(
                    mark, operation="equal", unit_id=owner.unit_id, predicted_token_index=1
                )
                counts.update(
                    reference_replace=-1, reference_equal=1, native_normalized_tokens=1, prediction_equal=1
                )
            else:
                refs[missing] = replace(
                    refs[missing], operation="delete", unit_id=None, predicted_token_index=None
                )
                counts.update(reference_replace=-1, reference_delete=1)
            if action in ("quote", "prefix"):
                refs[j - 1] = replace(prior, operation="equal", unit_id=prefix.unit_id)
                _write(labels, i - 1, refs[j - 1], "all_native_tokens_equal")
                counts.update(
                    reference_replace=-1,
                    reference_equal=1,
                    prediction_replace=-1,
                    prediction_equal=1,
                    correct_units=1,
                    incorrect_units=-1,
                )
        refs[j] = replace(
            target,
            operation="equal",
            unit_id=left.unit_id,
            continuation_unit_ids=(right.unit_id,),
            wrapped_text=target.text,
        )
        for h in (i, i + 1):
            _write(labels, h, refs[j], "exact_line_wrap")
        counts.update(
            correct_units=2,
            incorrect_units=-2,
            prediction_equal=2,
            prediction_replace=-1 - int(shifted),
            prediction_insert=-int(not shifted),
            reference_equal=1,
            reference_replace=-1,
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
