from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, pairwise

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _write

_SIMPLE = {
    "token_edit_error",
    "partial_native_token_alignment",
    "all_native_tokens_equal",
    "exact_region_sequence",
}


def _plain(r):
    return not (r.uncertain or r.alternatives or LITERAL_MARKUP.search(r.text) or "<table" in r.text.lower())


def _covers(region, word):
    return overlap(region.bbox, word.bbox) / area(word.bbox)


def _forward(a, b):
    height = min(a[3] - a[1], b[3] - b[1])
    if min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * height:
        return a[0] < b[0] and a[2] < b[2] and b[0] >= a[2] - 0.2 * height
    return b[1] >= a[3] - 0.2 * height


def _simple(label):
    return label.token_count == 1 and label.reason in _SIMPLE


def _fields(items, groups, indices, labels, refs, words):
    runs = []
    for region in items:
        js = groups[region.region_id]
        if region.category != "form_field" or len(js) < 2 or not _plain(region):
            continue
        local = [i for i in indices if _covers(region, words[i]) >= 0.5]
        if (
            len(local) != len(js)
            or not any(labels[i].correctness == 0 for i in local)
            and not any(refs[j].operation == "delete" for j in js)
        ):
            continue
        if not all(
            _simple(labels[i])
            and labels[i].tokens[0].text == refs[j].text
            and _covers(region, words[i]) >= 0.75
            and not any(t is not region and _covers(t, words[i]) > 0.2 for t in items)
            for i, j in zip(local, js, strict=True)
        ):
            continue
        if not any(
            refs[j].operation == "equal" and refs[j].unit_id == words[i].unit_id
            for i, j in zip(local, js, strict=True)
        ):
            continue
        if all(_forward(words[i].bbox, words[k].bbox) for i, k in pairwise(local)):
            runs.append((region, dict(zip(local, js, strict=True))))
    for (a, left), (b, right) in combinations(runs, 2):
        if overlap(a.bbox, b.bbox) or max(min(left), min(right)) > min(max(left), max(right)):
            continue
        pair = left | right
        if max(pair) - min(pair) + 1 == len(pair):
            yield pair, set()


def _same_line(text, target):
    if text == target:
        return True
    if len(text) < 5 or text[0] != target[0] or text[-1] != target[-1]:
        return False
    differences = [(a, b) for a, b in zip(text, target, strict=True) if a != b]
    if len(differences) > min(2, len(text) // 4):
        return False
    spellings = [(a, b) for a, b in differences if a.rstrip(".,;:") != b.rstrip(".,;:")]
    if not spellings:
        return True
    if len(spellings) > 1 or len(text) < 8 or text[:2] != target[:2] or text[-2:] != target[-2:]:
        return False
    a, b = spellings[0]
    return (
        len(a) == len(b)
        and sum(c.isalpha() for c in a) >= 5
        and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    )


def _nested(items, groups, indices, labels, refs, words, claims):
    for region in items:
        js = groups[region.region_id]
        if (
            region.category not in {"title", "paragraph", "section_header"}
            or len(js) < 2
            or not all(refs[j].operation == "delete" for j in js)
            or not _plain(region)
        ):
            continue
        parents = [
            r for r in items if r is not region and overlap(r.bbox, region.bbox) >= 0.98 * area(region.bbox)
        ]
        if len(parents) != 1:
            continue
        parent = parents[0]
        if (
            parent.category != "paragraph"
            or not _plain(parent)
            or area(parent.bbox) < 2 * area(region.bbox)
            or sum(refs[j].operation == "equal" for j in groups[parent.region_id]) < 2
        ):
            continue
        threshold = 0.8 if region.category == "paragraph" else 0.6
        local = [i for i in indices if _covers(region, words[i]) >= threshold]
        if len(local) != len(js) or local[-1] - local[0] + 1 != len(js):
            continue
        if any(labels[i].reason != "token_edit_error" or labels[i].token_count != 1 for i in local):
            continue
        rivals = [r for r in items if r is not region and r is not parent]
        shares = [max((_covers(r, words[i]) for r in rivals), default=0) for i in local]
        if sum(v >= 0.5 for v in shares) > 1 or any(
            v >= 0.5 and (len(js) < 5 or v >= 0.6 or _covers(region, words[i]) - v < 0.35)
            for i, v in zip(local, shares, strict=True)
        ):
            continue
        if not all(
            _forward(words[i].bbox, words[k].bbox)
            and words[i].bbox[0] < words[k].bbox[0]
            and min(words[i].bbox[3], words[k].bbox[3]) > max(words[i].bbox[1], words[k].bbox[1])
            for i, k in pairwise(local)
        ):
            continue
        text = [labels[i].tokens[0].text for i in local]
        target = [refs[j].text for j in js]
        if sum(len(t) for t in text) < 8 or sum(t.isalpha() for s in text for t in s) < 5:
            continue
        if not _same_line(text, target):
            continue
        outer = [refs[j].text for j in groups[parent.region_id]]
        if any(outer[n : n + len(text)] == text for n in range(len(outer))):
            continue
        old = {j for i in local for j in claims[words[i].unit_id]}
        if all(
            refs[j].page == parent.page
            and refs[j].region_id == parent.region_id
            and refs[j].operation == "replace"
            for j in old
        ):
            yield dict(zip(local, js, strict=True)), old


def _boundary(items, groups, indices, labels, refs, words, claims):
    by_id = {r.region_id: r for r in items}
    for i in indices:
        label = labels[i]
        old = claims[words[i].unit_id]
        if label.reason != "partial_native_token_alignment" or label.token_count != 1 or len(old) != 2:
            continue
        j, k = old
        lost, first = refs[j], refs[k]
        if (
            lost.page != first.page
            or first.page != words[i].page
            or lost.region_id == first.region_id
            or first.token_index != 0
            or lost.text == first.text
            or label.tokens[0].text != first.text
            or first.operation != "replace"
            or lost.operation != "replace"
        ):
            continue
        a, b = by_id[lost.region_id], by_id[first.region_id]
        if not (
            _plain(a)
            and _plain(b)
            and a.category == b.category
            and a.category in {"list_item", "form_field", "paragraph"}
        ):
            continue
        if (
            _covers(b, words[i]) < 0.75
            or _covers(a, words[i]) > 0.35
            or any(r is not b and _covers(r, words[i]) >= 0.5 for r in items)
        ):
            continue
        follow = groups[b.region_id]
        if (
            len(follow) < 2
            or i + 1 >= len(words)
            or words[i + 1].page != first.page
            or refs[follow[1]].operation != "equal"
            or refs[follow[1]].unit_id != words[i + 1].unit_id
            or not w._page_box(words[i + 1].bbox)
            or _covers(b, words[i + 1]) < 0.75
            or not _forward(words[i].bbox, words[i + 1].bbox)
        ):
            continue
        replacements = {i: k}
        other = [
            t
            for t in indices
            if labels[t].token_count == 1
            and labels[t].tokens[0].text == lost.text
            and _covers(a, words[t]) >= 0.5
        ]
        if other:
            if len(other) != 1:
                continue
            t = other[0]
            suffix = groups[a.region_id][lost.token_index :]
            if (
                not suffix
                or suffix[0] != j
                or len(suffix) > 2
                or any(refs[u].operation != "delete" for u in suffix[1:])
                or t + len(suffix) > len(words)
                or any(refs[u].text == lost.text for u in groups[a.region_id] if u != j)
            ):
                continue
            if not all(
                words[m].page == first.page
                and w._page_box(words[m].bbox)
                and labels[m].reason == "token_edit_error"
                and labels[m].token_count == 1
                and labels[m].tokens[0].operation == "insert"
                and labels[m].tokens[0].text == refs[u].text
                and _covers(a, words[m]) >= 0.8
                and not any(r is not a and _covers(r, words[m]) > 0.3 for r in items)
                and (m == t or _forward(words[m - 1].bbox, words[m].bbox))
                for m, u in enumerate(suffix, t)
            ):
                continue
            replacements.update(enumerate(suffix, t))
        yield replacements, {j} - set(replacements.values())


def recover(result, regions, words, pages):
    if not pages or not result.accounting["incorrect_units"]:
        return result
    labels, refs = list(result.labels), list(result.reference_tokens)
    boxes, claims, indices = (defaultdict(list) for _ in range(3))
    groups = defaultdict(lambda: defaultdict(list))
    for r in regions:
        if r.page in pages:
            boxes[r.page].append(r)
    for i, word in enumerate(words):
        if word.page in pages and w._page_box(word.bbox):
            indices[word.page].append(i)
    for j, ref in enumerate(refs):
        groups[ref.page][ref.region_id].append(j)
        for uid in (ref.unit_id, ref.suffix_unit_id, *ref.continuation_unit_ids):
            if uid is not None:
                claims[uid].append(j)
    proposals = []
    for pg, items in boxes.items():
        if not all(w._page_box(r.bbox) for r in items) or not any(
            labels[i].correctness == 0 for i in indices[pg]
        ):
            continue
        args = items, groups[pg], indices[pg], labels, refs, words
        proposals.extend(_fields(*args))
        proposals.extend(_boundary(*args, claims))
        proposals.extend(_nested(*args, claims))
    if not proposals:
        return result
    counts = Counter(result.accounting)
    uses = Counter(i for pair, _ in proposals for i in pair)
    targets = Counter(j for pair, extra in proposals for j in set(pair.values()) | extra)
    for pair, extra in proposals:
        touched = set(pair.values()) | extra
        if any(uses[i] != 1 for i in pair) or any(targets[j] != 1 for j in touched):
            continue
        owned = {j for i in pair for j in claims[words[i].unit_id]}
        if owned != {j for j in touched if refs[j].operation != "delete"}:
            continue
        if any(
            refs[j].suffix_unit_id
            or refs[j].continuation_unit_ids
            or refs[j].wrapped_text
            or refs[j].superscript_text
            or refs[j].operation not in {"equal", "replace", "delete"}
            for j in touched
        ):
            continue
        for j in extra:
            counts["reference_replace"] -= 1
            counts["reference_delete"] += 1
            refs[j] = replace(refs[j], operation="delete", unit_id=None, predicted_token_index=None)
        for i, j in pair.items():
            label = labels[i]
            if refs[j].unit_id == words[i].unit_id and refs[j].operation == "equal":
                continue
            correct = label.tokens[0].text == refs[j].text
            op = "equal" if correct else "replace"
            counts["prediction_" + label.tokens[0].operation] -= 1
            counts["reference_" + refs[j].operation] -= 1
            counts["reference_" + op] += 1
            counts["prediction_" + op] += 1
            if correct and not label.correctness:
                counts.update(correct_units=1, incorrect_units=-1)
            refs[j] = replace(refs[j], operation=op, unit_id=words[i].unit_id, predicted_token_index=0)
            _write(labels, i, refs[j], "exact_region_sequence" if correct else "token_edit_error")
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
