from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise
from statistics import median

from carp import word_alignment as w
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _write


def _two_lines(first, second, box):
    width, height = box[2] - box[0], box[3] - box[1]
    centers = []
    for row in (first, second):
        if any(not w._page_box(b) for b in row):
            return False
        if abs(row[0][0] - box[0]) > 0.1 * width or abs(row[-1][2] - box[2]) > 0.2 * width:
            return False
        if any(
            a[0] >= b[0] or a[2] >= b[2] or not -0.05 * height <= b[0] - a[2] <= height
            for a, b in pairwise(row)
        ):
            return False
        ys = [(b[1] + b[3]) / 2 for b in row]
        mid = median(ys)
        if any(abs(y - mid) > 0.36 * height for y in ys) or any(b[3] - b[1] > height for b in row):
            return False
        centers.append(mid)
    return (
        box[1] <= centers[0] < centers[1] <= box[3]
        and centers[1] - centers[0] >= 0.35 * height
        and second[len(first) - 1][2] - second[0][0] < 0.6 * (first[-1][2] - first[0][0])
    )


def _prefix(words, labels, start, refs, box):
    if start < 3 or start + len(refs) > len(words):
        return 0
    for k, ref in enumerate(refs):
        lab = labels[start + k]
        if (
            ref.token_index != k
            or ref.unit_id != lab.unit_id
            or ref.predicted_token_index != 0
            or ref.operation not in {"equal", "replace"}
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or lab.reason not in {"all_native_tokens_equal", "token_edit_error"}
            or lab.page != ref.page
            or lab.tokens
            != (
                w.TokenAlignment(
                    0, words[start + k].text.strip(), ref.operation, ref.region_id, ref.page, k, ref.text
                ),
            )
        ):
            return 0
    i = start
    while i and labels[i - 1].status == "spurious" and labels[i - 1].page == refs[0].page:
        i -= 1
    n = start - i
    if n < 3 or n + 3 > len(refs):
        return 0
    target = [r.text for r in refs]
    if any(target[j : j + n] == target[:n] for j in range(1, len(target) - n + 1)):
        return 0
    for k, lab in enumerate(labels[i:start]):
        if (
            lab.reason != "token_edit_error"
            or lab.tokens != (w.TokenAlignment(0, target[k], "insert"),)
            or words[i + k].text.strip() != target[k]
            or words[start + k].text.strip().casefold() != target[k].casefold()
        ):
            return 0
    if any(r.operation != "equal" for r in refs[n:]):
        return 0
    boxes = [word.bbox for word in words[i : start + len(refs)]]
    return n if _two_lines(boxes[:n], boxes[n:], box) else 0


def _margin_copy(words, labels, start, refs, group, region, regions):
    box = region.bbox
    width = box[2] - box[0]
    if start < 3 or words[start].bbox is None or words[start].bbox[2] >= box[0]:
        return
    first = start
    while first and labels[first - 1].status == "spurious" and words[first - 1].page == region.page:
        first -= 1
    n = start - first
    if not 3 <= n <= len(group) - 3:
        return
    end = start
    while end < len(words) and w._page_box(b := words[end].bbox) and b[2] < box[0]:
        if words[end].page != region.page or not box[1] <= (b[1] + b[3]) / 2 <= box[3]:
            return
        end += 1
    copies = range(start, end)
    if len(copies) < n or end + len(group) - n > len(words):
        return
    left = min(words[i].bbox[0] for i in copies)
    right = max(words[i].bbox[2] for i in copies)
    if box[0] - left > 0.5 * width or right - left > 0.15 * width:
        return
    if any(
        r.page == region.page
        and r is not region
        and w._page_box(r.bbox)
        and any(overlap(words[i].bbox, r.bbox) for i in copies)
        for r in regions
    ):
        return

    printed = [*range(first, start), *range(end, end + len(group) - n)]
    if any(
        words[i].page != region.page
        or not w._page_box(words[i].bbox)
        or overlap(words[i].bbox, box) < 0.8 * area(words[i].bbox)
        or words[i].text.strip() != refs[j].text
        for i, j in zip(printed, group, strict=True)
    ):
        return
    target = [refs[j].text for j in group]
    remaining = iter(target)
    if any(words[i].text.strip() not in remaining for i in copies):
        return
    moves = {}
    for k, (i, j) in enumerate(zip(printed, group, strict=True)):
        ref = refs[j]
        if (
            ref.operation != "equal"
            or ref.token_index != k
            or ref.continuation_unit_ids
            or ref.suffix_unit_id
        ):
            return
        token = w.TokenAlignment(0, ref.text, "equal", ref.region_id, ref.page, k, ref.text)
        if ref.unit_id == words[i].unit_id and labels[i].tokens == (token,):
            continue
        source = next((u for u in copies if words[u].unit_id == ref.unit_id), None)
        if (
            source is None
            or labels[source].tokens != (token,)
            or labels[source].reason != "all_native_tokens_equal"
            or labels[i].status != "spurious"
            or labels[i].tokens != (w.TokenAlignment(0, ref.text, "insert"),)
        ):
            return
        moves[source] = (i, j)
    if any(i not in moves and labels[i].status != "spurious" for i in copies):
        return
    for source, (i, j) in moves.items():
        refs[j] = replace(refs[j], unit_id=words[i].unit_id)
        labels[source] = replace(labels[i], unit_id=words[source].unit_id)
        _write(labels, i, refs[j], "all_native_tokens_equal")
    for i in copies:
        labels[i] = replace(labels[i], reason="duplicate_caption_margin")


def recover(result, regions, words, pages):
    candidates = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages
        and r.category.casefold() == "caption"
        and w._page_box(r.bbox)
        and not r.uncertain
        and not r.alternatives
    }
    if not candidates:
        return result
    groups = defaultdict(list)
    for j, ref in enumerate(result.reference_tokens):
        key = (ref.page, ref.region_id)
        if key in candidates:
            groups[key].append(j)
    indices = {word.unit_id: i for i, word in enumerate(words)}
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    for key, group in groups.items():
        region = candidates[key]
        start = indices.get(refs[group[0]].unit_id)
        if start is None or len(group) < 6:
            continue
        if any(
            other.page == region.page
            and other is not region
            and w._page_box(other.bbox)
            and overlap(other.bbox, region.bbox) > 0.2 * area(region.bbox)
            for other in regions
        ):
            continue
        n = _prefix(words, labels, start, [refs[j] for j in group], region.bbox)
        if not n:
            _margin_copy(words, labels, start, refs, group, region, regions)
            continue
        for k, j in enumerate(group[:n]):
            original, copy = start - n + k, start + k
            if refs[j].operation == "replace":
                counts.update(
                    correct_units=1,
                    incorrect_units=-1,
                    prediction_equal=1,
                    prediction_replace=-1,
                    reference_equal=1,
                    reference_replace=-1,
                )
            refs[j] = replace(refs[j], unit_id=words[original].unit_id, operation="equal")
            labels[copy] = replace(
                labels[original],
                unit_id=words[copy].unit_id,
                reason="duplicate_caption_line",
                tokens=(w.TokenAlignment(0, labels[copy].tokens[0].text, "insert"),),
            )
            _write(labels, original, refs[j], "all_native_tokens_equal")
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
