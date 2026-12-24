from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise
from statistics import linear_regression, median

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.word_boundaries import _inside_region, _link_omission


def _parallel_rows(first, second, region, *, min_rise=0.75):
    left, _, right, _ = region.bbox
    margin = 0.1 * (right - left)
    height = median(box[3] - box[1] for box in first + second)
    if abs(first[-1][2] - right) > margin:
        return False
    for row in (first, second):
        if abs(row[0][0] - left) > margin or any(
            a[0] >= b[0] or a[2] >= b[2] or not -0.1 * height <= b[0] - a[2] <= height
            for a, b in pairwise(row)
        ):
            return False
        if any(not 0.5 * height <= box[3] - box[1] <= 1.8 * height for box in row):
            return False

    xs = [(x + u) / 2 for x, _, u, _ in first]
    ys = [(y + v) / 2 for _, y, _, v in first]
    slope, offset = linear_regression(xs, ys)
    if slope * (xs[-1] - xs[0]) < min_rise * height:
        return False
    if any(abs(y - slope * x - offset) > 0.25 * height for x, y in zip(xs, ys, strict=True)):
        return False
    gaps = [(y + v) / 2 - slope * (x + u) / 2 - offset for x, y, u, v in second]
    return 0.6 * height <= min(gaps) and max(gaps) <= 1.6 * height and max(gaps) - min(gaps) <= 0.5 * height


def _phrase(group, region, regions, refs, labels, words, positions):
    split = next((k for k, j in enumerate(group) if refs[j].operation == "delete"), None)
    if split is None or split < 6:
        return None
    end = split
    while end < len(group) and refs[group[end]].operation == "delete":
        end += 1
    size = end - split
    if not 3 <= size <= 12 or end + 3 > len(group):
        return None
    anchors = group[:split] + group[end : end + 3]
    native = []
    for j in anchors:
        ref = refs[j]
        i = positions.get(ref.unit_id)
        if (
            ref.operation != "equal"
            or ref.suffix_unit_id
            or ref.continuation_unit_ids
            or i is None
            or labels[i].reason != "all_native_tokens_equal"
            or labels[i].token_count != 1
        ):
            return None
        native.append(i)
    start = native[0]
    cut = next((k for k, i in enumerate(native) if i != start + k), None)
    if cut is None or not 3 <= cut <= split - 3:
        return None
    if native[cut:] != list(range(start + cut + size, start + end + 3)):
        return None

    lo, hi = start + cut, start + cut + size
    targets = group[split:end]
    for i, j in enumerate(targets, lo):
        text = refs[j].text
        if (
            not text.isalpha()
            or labels[i].reason != "token_edit_error"
            or labels[i].tokens != (w.TokenAlignment(0, text, "insert"),)
            or words[i].text.strip() != text
            or not _inside_region(words[i], region, regions)
        ):
            return None
    tokens = [refs[j].text for j in group]
    phrase = tokens[split:end]
    if any(tokens[k : k + size] == phrase for k in range(len(group) - size + 1) if k != split):
        return None
    if any(
        word.page != region.page or word.source_region_id or not w._page_box(word.bbox)
        for word in words[start : start + end + 3]
    ):
        return None
    first = [words[i].bbox for i in native[:split]]
    second = [word.bbox for word in words[lo:hi]] + [words[i].bbox for i in native[split:]]
    return (lo, targets) if _parallel_rows(first, second, region) else None


def recover(result, regions, words, pages):
    if (
        not pages
        or result.accounting.get("source_regions")
        or result.accounting.get("reference_delete", 0) < 3
    ):
        return result
    blocks = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in pages
        and not (r.uncertain or r.alternatives)
        and r.category.casefold() in {"text", "paragraph", "caption"}
        and w._page_box(r.bbox)
        and not LITERAL_MARKUP.search(r.text)
        and "<table" not in r.text.casefold()
    }
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    groups = defaultdict(list)
    for j, ref in enumerate(refs):
        groups[ref.page, ref.region_id].append(j)
    positions = {word.unit_id: i for i, word in enumerate(words)}
    for key, region in blocks.items():
        proposal = _phrase(groups[key], region, regions, refs, labels, words, positions)
        if proposal:
            lo, targets = proposal
            for i, j in enumerate(targets, lo):
                _link_omission(labels, refs, i, j, counts)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
