from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP, fold_dashes
from carp.scoring.pulse.geometry import area, iou, overlap
from carp.scoring.pulse.matching.coordinates import under


def _tokens(source, category):
    if not source.text:
        return []
    block = w.ReferenceRegion(source.region_id, source.page, source.text, category)
    return [t.text for part in w._reference_parts(block, ()) for t in part.tokens]


def _write(labels, i, ref, reason):
    label = labels[i]
    token = w.TokenAlignment(
        0, label.tokens[0].text, ref.operation, ref.region_id, ref.page, ref.token_index, ref.text
    )
    correct = int(ref.operation == "equal")
    labels[i] = replace(
        label,
        status="predicted",
        reason=reason,
        correctness=correct,
        matched_tokens=correct,
        incorrect_tokens=1 - correct,
        reference_ids=(ref.region_id,),
        tokens=(token,),
    )


def _table_end(i, j, words, source):
    a, b, parent = words[i - 1].bbox, words[i].bbox, source.bbox
    return (
        j >= 2
        and all(map(w._page_box, (a, b, parent)))
        and 0.25 <= overlap(b, parent) / area(b) < 0.5
        and b[0] < parent[2] < b[2]
        and 0 <= b[0] - a[2] <= a[3] - a[1]
        and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * max(a[3] - a[1], b[3] - b[1])
    )


def _percent_pair(first, second):
    left, right = first.text.strip(), second.text.strip()
    return (
        right in {"%", "%)"}
        and (left.startswith("(") or right.endswith(")"))
        and w._AMOUNT.fullmatch(left.removeprefix("("))
        and w._adjacent_mark(first, second, {first.page})
    )


def _join(first, second, left, right, target):
    if (
        left + right == target
        and (left, right) == (first.text.strip(), second.text.strip())
        and _percent_pair(first, second)
    ):
        return "exact_split_punctuation"
    if left.isalpha() and left + right == target and w._punctuation_neighbors(first, second, {first.page}):
        return "exact_split_punctuation"
    if not (left.endswith("-") or right.startswith("-")) or not all(
        any(c.isalpha() for c in s) for s in (left, right)
    ):
        return None
    a, b = first.bbox, second.bbox
    if not all(map(w._page_box, (a, b))) or fold_dashes(left + right) != fold_dashes(target):
        return None
    height = max(a[3] - a[1], b[3] - b[1])
    if 0 <= b[0] - a[2] <= height and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * height:
        return "exact_dash_join"
    return None


def _partitions(words, start, end, labels, targets, context, source):
    for widths in product((1, 2), repeat=len(targets)):
        if sum(widths) != end - start:
            continue
        i = start
        plan, phrase = [], [context[0]]
        for ref, size in zip(targets, widths, strict=True):
            value = labels[i].tokens[0].text
            if size == 2:
                right = labels[i + 1].tokens[0].text
                reason = _join(words[i], words[i + 1], value, right, ref.text)
                if not reason:
                    break
                value += right
            elif value == ref.text:
                reason = "all_native_tokens_equal"
            elif (
                value.isalpha()
                and ref.text.isalpha()
                and len(value) == len(ref.text)
                and sum(x != y for x, y in zip(value, ref.text, strict=True)) == 1
            ):
                reason = "token_edit_error"
            else:
                break
            plan.append((i, size, reason))
            phrase.append(fold_dashes(value))
            i += size
        else:
            phrase.append(context[1])
            if sum(reason == "token_edit_error" for _, _, reason in plan) > 1:
                continue
            if sum(source[k : k + len(phrase)] == phrase for k in range(len(source))) == 1:
                yield plan


def _inside_region(word, region, regions):
    if not w._page_box(word.bbox) or not w._page_box(region.bbox):
        return False
    share = overlap(word.bbox, region.bbox) / area(word.bbox)
    return share >= 0.8 and all(
        share - overlap(word.bbox, other.bbox) / area(word.bbox) >= 0.2
        for other in regions
        if other.page == region.page and other is not region and w._page_box(other.bbox)
    )


def _link_omission(labels, refs, i, j, counts):
    unknown = labels[i].correctness is None
    refs[j] = replace(refs[j], operation="equal", unit_id=labels[i].unit_id, predicted_token_index=0)
    _write(labels, i, refs[j], "all_native_tokens_equal")
    counts.update(correct_units=1, prediction_equal=1, reference_equal=1, reference_delete=-1)
    if unknown:
        counts.update(unknown_units=-1, labeled_units=1, prediction_unknown=-1)
    else:
        counts.update(incorrect_units=-1, prediction_insert=-1)


def link_partial_compounds(result, regions, words, pages):
    if not pages or not result.accounting.get("reference_delete"):
        return result

    def candidates(box, page, items):
        for i, item in enumerate(items):
            b = item.bbox
            if item.page == page and w._page_box(b) and overlap(box, b) >= 0.5 * min(area(box), area(b)):
                yield i

    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    sizes = Counter((r.page, r.region_id) for r in refs)
    blocks = {(r.page, r.region_id): r for r in regions}
    for j, ref in enumerate(refs):
        key = ref.page, ref.region_id
        if ref.page not in pages or ref.operation != "delete" or sizes[key] != 1:
            continue
        sides = ref.text.removesuffix(".").split("-")
        if len(sides) != 2 or not all(s.isalpha() and len(s) >= 3 for s in sides):
            continue
        region = blocks[key]
        if (
            region.category.casefold() not in {"text", "paragraph", "caption", "title", "section_header"}
            or region.uncertain
            or region.alternatives
            or LITERAL_MARKUP.search(region.text)
            or not w._page_box(region.bbox)
        ):
            continue
        hits = list(candidates(region.bbox, ref.page, words))
        if len(hits) != 1:
            continue
        i = hits[0]
        word, label = words[i], labels[i]
        text = word.text.strip()
        if (
            text not in sides
            or label.reason != "token_edit_error"
            or label.tokens != (w.TokenAlignment(0, text, "insert"),)
            or iou(word.bbox, region.bbox) < 0.6
            or len(list(candidates(word.bbox, ref.page, regions))) != 1
        ):
            continue
        refs[j] = replace(ref, operation="replace", unit_id=word.unit_id, predicted_token_index=0)
        _write(labels, i, refs[j], "token_edit_error")
        counts.update(prediction_insert=-1, prediction_replace=1, reference_delete=-1, reference_replace=1)
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))


def _clipped_edge(edge, neighbor, leading, region, regions, source):
    a, b, box, parent = edge.bbox, neighbor.bbox, region.bbox, source.bbox
    if not all(map(w._page_box, (a, b, box, parent))):
        return False
    height = max(a[3] - a[1], b[3] - b[1])
    gap = box[0] - a[2] if leading else a[0] - box[2]
    if (
        not (a[0] < box[0] if leading else a[2] > box[2])
        or under(a, box)
        or gap > height
        or min(a[3], box[3]) - max(a[1], box[1]) < 0.5 * (a[3] - a[1])
        or overlap(b, box) < 0.5 * area(b)
        or overlap(parent, box) < 0.5 * min(area(parent), area(box))
        or not (w._word_neighbors(edge, neighbor) if leading else w._word_neighbors(neighbor, edge))
    ):
        return False
    return not any(
        other.page == region.page and other is not region and w._page_box(other.bbox) and under(a, other.bbox)
        for other in regions
    )


def _clipped_middle(group, phrase, source, sources, category):
    left, word, right = group
    box, parent = word.bbox, source.bbox
    if (
        not all(map(w._page_box, (left.bbox, box, right.bbox, parent)))
        or not w._word_neighbors(left, word)
        or not w._word_neighbors(word, right)
        or not 0.25 <= overlap(box, parent) / area(box) < 0.5
        or not parent[0] <= box[0] < box[2] <= parent[2]
        or any(
            other is not source
            and other.page == word.page
            and other.bbox
            and overlap(box, other.bbox) >= 0.25 * area(box)
            for other in sources
        )
    ):
        return False
    native = _tokens(source, category)
    return sum(native[k : k + 3] == phrase for k in range(len(native) - 2)) == 1


def recover(result, regions, words, sources, pages):
    parents = result.source_assignments
    if not sources or not parents:
        return result
    labels, refs = list(result.labels), list(result.reference_tokens)
    counts = Counter(result.accounting)
    blocks = {(r.page, r.region_id): r for r in regions}
    by_region = defaultdict(list)
    anchors = {}
    for j, ref in enumerate(refs):
        by_region[ref.page, ref.region_id].append(j)
        if ref.operation == "equal" and not (ref.suffix_unit_id or ref.continuation_unit_ids):
            anchors[ref.unit_id] = j

    def anchor(i):
        label = labels[i]
        if label.reason == "all_native_tokens_equal" and label.token_count == 1:
            return anchors.get(label.unit_id)
        return None

    members = defaultdict(list)
    for i, parent in enumerate(parents):
        if words[i].page in pages and parent.source_region_index is not None:
            members[parent.source_region_index].append(i)
    for index, group in members.items():
        if len(group) < 3 or group[-1] - group[0] + 1 != len(group):
            continue
        leading = labels[group[0]].reason == "token_edit_error"
        i, neighbor = group[:2] if leading else (group[-1], group[-2])
        label = labels[i]
        a = anchor(neighbor)
        if (
            label.reason != "token_edit_error"
            or label.token_count != 1
            or label.tokens[0].operation != "insert"
            or a is None
            or refs[a].page != words[i].page
        ):
            continue
        key = refs[a].page, refs[a].region_id
        region, source, indices = blocks[key], sources[index], by_region[key]
        category = region.category.casefold().replace("-", "_")
        j = indices[0] if leading else indices[-1]
        if (
            region.uncertain
            or region.alternatives
            or category
            not in {"text", "paragraph", "caption", "section_header", "page_header", "page_footer", "title"}
            or len(indices) != len(group)
            or refs[j].operation != "delete"
            or label.tokens[0].text != refs[j].text
            or not _clipped_edge(words[i], words[neighbor], leading, region, regions, source)
            or any(
                parents[k].tied_candidates != 1
                or (k != i and anchor(k) != target)
                or not w._page_box(words[k].bbox)
                or overlap(words[k].bbox, source.bbox) < 0.95 * area(words[k].bbox)
                for k, target in zip(group, indices, strict=True)
            )
            or LITERAL_MARKUP.search(region.text)
            or LITERAL_MARKUP.search(source.text or "")
            or _tokens(source, category) != [refs[t].text for t in indices]
        ):
            continue
        _link_omission(labels, refs, i, j, counts)

    for i in range(1, len(words)):
        if labels[i].reason != "token_edit_error":
            continue
        trusted = words[i].page in pages
        a = anchor(i - 1)
        if a is None or refs[a].page != words[i].page:
            continue
        key = refs[a].page, refs[a].region_id
        region = blocks[key]
        index = parents[i - 1].source_region_index
        if index is None or region.uncertain:
            continue
        source = sources[index]
        category = region.category.casefold().replace("-", "_")
        indices = by_region[key]
        if category == "table":
            if trusted and not _inside_region(words[i], region, regions):
                continue
            j = indices[-1]
            ref = refs[j]
            if (
                ref.operation != "delete"
                or not ref.text.isdecimal()
                or ref.text != words[i].text.strip()
                or labels[i].token_count != 1
                or labels[i].tokens[0].operation != "insert"
                or parents[i].candidate_count
                or len(indices) < 3
                or i < len(indices) - 1
                or not _table_end(i, ref.token_index, words, source)
                or any(
                    anchor(k) != r
                    or parents[k].source_region_index != index
                    or parents[k].tied_candidates != 1
                    for k, r in enumerate(indices[:-1], i - len(indices) + 1)
                )
                or not (source.text or "").lstrip().casefold().startswith("<table")
                or _tokens(source, category) != [refs[t].text for t in indices]
                or (
                    region.alternatives
                    and any(
                        len(reading) != len(indices) or reading[-1] != ref.text
                        for reading in (
                            _tokens(replace(region, text=text, alternatives=()), category)
                            for text in (region.text, *region.alternatives)
                        )
                    )
                )
            ):
                continue
            if i + 1 < len(words) and words[i + 1].page == ref.page:
                nxt = anchor(i + 1)
                if (
                    nxt != j + 1
                    or refs[nxt].token_index
                    or parents[i + 1].source_region_index in (None, index)
                    or parents[i + 1].tied_candidates != 1
                ):
                    continue
            _link_omission(labels, refs, i, j, counts)
            continue
        if region.alternatives or category not in {
            "text",
            "paragraph",
            "caption",
            "list_item",
            "title",
            "section_header",
        }:
            continue
        if LITERAL_MARKUP.search(region.text) or LITERAL_MARKUP.search(source.text or ""):
            continue
        if trusted and not parents[i].candidate_count and i + 1 < len(words) and anchor(i + 1) == a + 2:
            target = refs[a + 1]
            if (
                (refs[a + 2].page, refs[a + 2].region_id) == (target.page, target.region_id) == key
                and target.operation == "delete"
                and labels[i].token_count == 1
                and labels[i].tokens[0].operation == "insert"
                and labels[i].tokens[0].text == words[i].text.strip() == target.text
                and target.text.isalpha()
                and parents[i + 1].source_region_index == index
                and parents[i - 1].tied_candidates == parents[i + 1].tied_candidates == 1
                and _inside_region(words[i], region, regions)
                and _clipped_middle(
                    words[i - 1 : i + 2], [r.text for r in refs[a : a + 3]], source, sources, category
                )
            ):
                _link_omission(labels, refs, i, a + 1, counts)
            continue
        end = i
        while end < len(words) and end - i < 6 and labels[end].reason == "token_edit_error":
            end += 1
        if end >= len(words) or end - i < 2:
            continue
        if trusted and not all(_inside_region(word, region, regions) for word in words[i:end]):
            continue
        b = anchor(end)
        if b is None or (refs[b].page, refs[b].region_id) != key or not 1 <= b - a - 1 < end - i:
            continue
        if any(p.source_region_index != index or p.tied_candidates != 1 for p in parents[i - 1 : end + 1]):
            continue
        if any(
            label.token_count != 1 or label.tokens[0].operation not in {"insert", "replace"}
            for label in labels[i:end]
        ):
            continue
        targets = refs[a + 1 : b]
        if any(r.operation != "replace" or (r.page, r.region_id) != key for r in targets):
            continue
        if {r.unit_id for r in targets} != {
            label.unit_id for label in labels[i:end] if label.tokens[0].operation == "replace"
        }:
            continue
        context = fold_dashes(refs[a].text), fold_dashes(refs[b].text)
        native = list(map(fold_dashes, _tokens(source, category)))
        plans = list(_partitions(words, i, end, labels, targets, context, native))
        if len(plans) != 1:
            continue
        for j, (first, size, reason) in enumerate(plans[0], a + 1):
            extra = (words[first + 1].unit_id,) if size == 2 else ()
            correct = reason != "token_edit_error"
            ref = refs[j] = replace(
                refs[j],
                operation="equal" if correct else "replace",
                unit_id=words[first].unit_id,
                predicted_token_index=0,
                suffix_unit_id=extra[0] if reason == "exact_split_punctuation" else None,
                continuation_unit_ids=extra if reason == "exact_dash_join" else (),
            )
            for k in range(first, first + size):
                _write(labels, k, ref, reason)
            if correct:
                counts.update(
                    correct_units=size,
                    incorrect_units=-size,
                    prediction_equal=size,
                    prediction_replace=-1,
                    prediction_insert=1 - size,
                    reference_equal=1,
                    reference_replace=-1,
                )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
