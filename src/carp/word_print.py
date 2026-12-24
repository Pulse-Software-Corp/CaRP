from collections import Counter, defaultdict
from dataclasses import replace

from carp import word_alignment as w
from carp import word_headers, word_table_gaps
from carp.study import word_positions as pdf
from carp.word_boundaries import _link_omission, _write


def _locate(start, end, expected, printed):
    if expected == printed:
        return start
    candidates = set()
    for margin in (8, 16, 32):
        left, right = max(0, start - margin), min(len(expected), end + margin)
        context = expected[left:right]
        if len(context) < 12 or expected.find(context) != expected.rfind(context):
            continue
        found = printed.find(context)
        if found >= 0 and found == printed.rfind(context):
            candidates.add(found + start - left)
    return candidates.pop() if len(candidates) == 1 else None


def _positions(refs, glyphs, free, disputed=()):
    tokens = [pdf._visible(r.text).replace("_", "").replace("^", "") for r in refs]
    expected = "".join(tokens)
    expanded = [(c, g) for g in glyphs for c in pdf._visible(g[0])]
    printed = "".join(c for c, _ in expanded)
    boxes = {}
    offset = 0
    for ref, text in zip(refs, tokens, strict=True):
        start = offset
        offset += len(text)
        if ref.operation != "delete" and ref.unit_id not in disputed:
            continue
        if not text or ref.text not in free or text != ref.text:
            continue
        loc = _locate(start, offset, expected, printed)
        if loc is None and len(text) >= 3:
            at = printed.find(text)
            stop = at + len(text)
            if (
                expected.find(text) == expected.rfind(text) == start
                and at >= 0
                and at == printed.rfind(text)
                and (not at or not pdf._touch(expanded[at - 1][1], expanded[at][1]))
                and (stop == len(printed) or not pdf._touch(expanded[stop - 1][1], expanded[stop][1]))
            ):
                loc = at
        if loc is None:
            continue
        chars = [g for _, g in expanded[loc : loc + len(text)]]
        box = pdf._word(chars)
        if box is None:
            box = pdf._word([(g[0], g[1], (-g[2][3], g[2][0], -g[2][1], g[2][2])) for g in chars])
            if box:
                box = (box[1], -box[2], box[3], -box[0])
        if box:
            boxes[ref.token_index] = box
    return boxes


def _valid(glyphs):
    return glyphs and all(
        isinstance(g, (list, tuple))
        and len(g) == 3
        and isinstance(g[0], str)
        and pdf._box(g[1])
        and pdf._box(g[2])
        for g in glyphs
    )


def recover(result, regions, words, pages, printed):
    result = _recover(result, regions, words, pages, printed, table_gaps=False)
    return _recover(result, regions, words, pages, printed, table_gaps=True)


def _recover(result, regions, words, pages, printed, *, table_gaps):
    if (
        not printed
        or not pages
        or not result.accounting.get("reference_delete")
        or not result.accounting.get("prediction_insert")
    ):
        return result

    free = defaultdict(set)
    for i, label in enumerate(result.labels):
        word = words[i]
        text = word.text.strip()
        if (
            word.page in pages
            and label.correctness == 0
            and label.reason == "token_edit_error"
            and label.tokens == (w.TokenAlignment(0, text, "insert"),)
            and (any(c.isalnum() for c in text) or text in {"£", "€", "$", "¥"})
        ):
            free[word.page].add(text)
    valid = {page for page in free if _valid(printed.get(page))}
    if not valid:
        return result

    refs, labels = list(result.reference_tokens), list(result.labels)
    counts = Counter(result.accounting)
    spatial = set(result.spatial_unit_ids)
    for i, j in _printed_pairs(refs, regions, words, valid, printed, free, table_gaps=table_gaps):
        if labels[i].reason != "token_edit_error" or labels[i].tokens != (
            w.TokenAlignment(0, refs[j].text, "insert"),
        ):
            continue
        _link_omission(labels, refs, i, j, counts)
        spatial.add(words[i].unit_id)
    return _updated(result, labels, refs, counts, spatial)


def _printed_pairs(refs, regions, words, valid, printed, free, *, table_gaps=False, disputed=()):
    by_region = defaultdict(list)
    for j, ref in enumerate(refs):
        by_region[ref.page, ref.region_id].append(j)
    boxes, targets = {}, {}
    for region in regions:
        page = region.page
        if table_gaps and region.category.casefold() != "table":
            continue
        if page not in valid or not pdf._box(region.bbox) or region.uncertain or region.alternatives:
            continue
        indices = by_region[page, region.region_id]
        group = [refs[j] for j in indices]
        if not any(
            (t.operation == "delete" or t.unit_id in disputed) and t.text in free[page] for t in group
        ):
            continue
        glyphs = [g for g in printed[page] if pdf._interior(g, region.bbox)]
        positions = (
            word_table_gaps.positions(group, glyphs, free[page], words)
            if table_gaps
            else _positions(group, glyphs, free[page], disputed)
        )
        if not positions:
            continue
        prefix = 0
        if region.category.casefold() == "table" and "<th" in region.text.lower():
            prefix = sum(len(part.tokens) for _, part in word_headers._header(region))
        for j in indices:
            ref = refs[j]
            box = positions.get(ref.token_index)
            if (
                not box
                or (
                    ref.token_index < prefix
                    and (ref.unit_id not in disputed or sum(t.text == ref.text for t in group) != 1)
                )
                or (ref.unit_id is not None and ref.unit_id not in disputed)
            ):
                continue
            if any(
                other is not region
                and other.page == page
                and (not pdf._box(other.bbox) or w.overlap(box, other.bbox))
                for other in regions
            ):
                continue
            boxes[page, region.region_id, ref.token_index] = box
            targets[j] = ref

    def resolve(page, rid, k, _text):
        return boxes[page, rid, k]

    for i, j in w._spatial_pairs(words, targets, valid, resolve).items():
        word = words[i]
        ink = "".join(pdf._visible(g[0]) for g in printed[word.page] if pdf._interior(g, word.bbox))
        if ink == refs[j].text == word.text.strip():
            yield i, j


def _updated(result, labels, refs, counts, spatial):
    return replace(
        result,
        labels=tuple(labels),
        reference_tokens=tuple(refs),
        accounting=dict(counts),
        spatial_unit_ids=tuple(label.unit_id for label in labels if label.unit_id in spatial),
    )


def resolve_conflicts(result, regions, words, pages, printed):
    if not printed or not pages or not result.accounting.get("prediction_replace"):
        return result
    disputed = {}
    free = defaultdict(set)
    for word, label in zip(words, result.labels, strict=True):
        text = word.text.strip()
        if (
            word.page in pages
            and label.correctness == 0
            and label.reason in {"partial_native_token_alignment", "token_edit_error"}
            and len(label.tokens) == 1
            and label.tokens[0].operation == "replace"
            and label.tokens[0].text == text
            and label.tokens[0].reference_page == word.page
            and (any(c.isalnum() for c in text) or text in {"£", "€", "$", "¥"})
        ):
            disputed[word.unit_id] = []
            free[word.page].add(text)
    valid = {page for page in free if _valid(printed.get(page))}
    if not valid:
        return result

    labels, refs = list(result.labels), list(result.reference_tokens)
    for j, ref in enumerate(refs):
        for uid in (ref.suffix_unit_id, *ref.continuation_unit_ids):
            disputed.pop(uid, None)
        if ref.unit_id in disputed:
            disputed[ref.unit_id].append(j)
    proposals = {}
    for i, j in _printed_pairs(refs, regions, words, valid, printed, free, disputed=disputed):
        uid = words[i].unit_id
        old = disputed.get(uid)
        if not old or any(
            refs[k].operation != "replace"
            or refs[k].page != words[i].page
            or refs[k].suffix_unit_id
            or refs[k].continuation_unit_ids
            or refs[k].superscript_text is not None
            for k in old
        ):
            continue
        if labels[i].reason == "partial_native_token_alignment":
            if j not in old or sum(refs[k].text == refs[j].text for k in old) != 1:
                continue
        elif len(old) != 1:
            continue
        proposals[uid] = (i, j)

    while blocked := [
        uid
        for uid, (_, j) in proposals.items()
        if refs[j].unit_id is not None and refs[j].unit_id not in proposals
    ]:
        for uid in blocked:
            del proposals[uid]
    if not proposals:
        return result

    counts = Counter(result.accounting)
    spatial = set(result.spatial_unit_ids)
    for uid in proposals:
        for k in disputed[uid]:
            refs[k] = replace(refs[k], operation="delete", unit_id=None, predicted_token_index=None)
            counts.update(reference_replace=-1, reference_delete=1)
    for uid, (i, j) in proposals.items():
        refs[j] = replace(refs[j], operation="equal", unit_id=uid, predicted_token_index=0)
        _write(labels, i, refs[j], "all_native_tokens_equal")
        counts.update(
            correct_units=1,
            incorrect_units=-1,
            prediction_replace=-1,
            prediction_equal=1,
            reference_equal=1,
            reference_delete=-1,
        )
        spatial.add(uid)
    updated = _updated(result, labels, refs, counts, spatial)
    return recover(updated, regions, words, pages, printed)
