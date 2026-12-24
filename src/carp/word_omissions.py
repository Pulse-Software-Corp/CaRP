import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

from carp import word_alignment as w
from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _clipped_edge, _link_omission, _tokens, _write


def _number(region, group, refs, box):
    lines = region.text.strip().splitlines()
    text = refs[group[0]].text
    x, y, right, bottom = region.bbox
    return (
        region.category.casefold() in {"text", "paragraph"}
        and len(lines) == 2
        and len(group) <= 6
        and lines[0].strip() == text
        and len(text) >= 4
        and text.isdecimal()
        and all(refs[j].operation == "delete" for j in group)
        and overlap(box, region.bbox) >= 0.9 * area(box)
        and box[2] - box[0] >= 0.7 * (right - x)
        and (box[1] + box[3]) / 2 < (y + bottom) / 2
    )


def _heading(region, group, refs, sources, local, labels, words):
    if (
        region.category.casefold() not in {"title", "section_header"}
        or len(local) < 4
        or len(local) != len(group)
        or local[-1] - local[0] + 1 != len(local)
        or any(words[i].bbox[2] > words[k].bbox[0] for i, k in pairwise(local))
        or any(
            refs[j].operation != "equal"
            or refs[j].unit_id != words[i].unit_id
            or labels[i].token_count != 1
            or labels[i].reason != "all_native_tokens_equal"
            for i, j in zip(local[:-1], group[:-1], strict=True)
        )
    ):
        return False
    source = _confirmed_source(region, group, refs, sources)
    return source is not None and all(
        overlap(words[i].bbox, source.bbox) >= 0.8 * area(words[i].bbox) for i in local
    )


def _confirmed_source(region, group, refs, sources):
    expected = [refs[j].text for j in group]
    candidates = [
        s
        for s in sources
        if s.page == region.page
        and w._page_box(s.bbox)
        and overlap(region.bbox, s.bbox) >= 0.8 * max(area(region.bbox), area(s.bbox))
        and _tokens(s, region.category.casefold()) == expected
    ]
    return candidates[0] if len(candidates) == 1 else None


def _ending(region, group, refs, sources, page, labels, words, boxes):
    if len(group) < 4 or len(page) < 4 or page[-1] - page[-4] != 3 or not sources:
        return False
    i = page[-1]
    text = refs[group[-1]].text
    anchors = page[-4:-1]
    if (
        labels[i].reason != "token_edit_error"
        or labels[i].tokens != (w.TokenAlignment(0, text, "insert"),)
        or any(
            refs[j].operation != "equal"
            or refs[j].unit_id != words[k].unit_id
            or labels[k].reason != "all_native_tokens_equal"
            or labels[k].token_count != 1
            or not w._word_neighbors(words[k], words[k + 1])
            for k, j in zip(anchors, group[-4:-1], strict=True)
        )
        or sum(t.text == text for k in page for t in labels[k].tokens) != 1
    ):
        return False
    source = _confirmed_source(region, group, refs, sources)
    return (
        source is not None
        and not LITERAL_MARKUP.search(source.text)
        and all(
            words[k].source_region_id == source.region_id
            and overlap(words[k].bbox, source.bbox) >= 0.95 * area(words[k].bbox)
            for k in page[-4:]
        )
        and _clipped_edge(words[i], words[i - 1], False, region, boxes, source)
    )


def _in_gap(left, right, page, words):
    a, b = words[left].bbox, words[right].bbox
    gap = a[2], max(a[1], b[1]), b[0], min(a[3], b[3])
    if gap[0] >= gap[2] or gap[3] - gap[1] < 0.75 * max(a[3] - a[1], b[3] - b[1]):
        return []
    run = []
    for k in page:
        box = words[k].bbox
        shared = overlap(box, gap)
        if shared <= 0.1 * min(area(box), area(gap)):
            continue
        if shared < 0.75 * area(box):
            return []
        run.append(k)
    return run


def _flattened_subscript(region, group, refs, j, word, label):
    value = word.text.strip()
    target = refs[j].text
    if (
        label.reason != "token_edit_error"
        or label.tokens != (w.TokenAlignment(0, value, "insert"),)
        or not re.fullmatch(r"[^\W\d_]+_[^\W_]+", target)
        or value != target.replace("_", "")
    ):
        return False
    expected = [refs[k].text for k in group]
    return all(
        "<sub>" in text.casefold()
        and "_" not in text
        and not LITERAL_MARKUP.search(text)
        and _tokens(replace(region, text=text, alternatives=()), region.category) == expected
        for text in (region.text, *region.alternatives)
    )


def _between_anchors(region, group, refs, page, labels, words, boxes, positions):
    for start in range(1, len(group) - 1):
        before = refs[group[start - 1]]
        if before.operation != "equal" or refs[group[start]].operation != "delete":
            continue
        end = start + 1
        while end < len(group) and refs[group[end]].operation == "delete":
            end += 1
        if end == len(group) or end - start > 6:
            continue
        if end == start + 1:
            if "_" not in refs[group[start]].text:
                continue
        elif region.alternatives:
            continue
        after = refs[group[end]]
        left, right = positions.get(before.unit_id), positions.get(after.unit_id)
        if (
            left is None
            or right != left + 1
            or any(
                ref.operation != "equal"
                or ref.suffix_unit_id
                or ref.continuation_unit_ids
                or words[k].page != region.page
                or labels[k].reason != "all_native_tokens_equal"
                or labels[k].token_count != 1
                for k, ref in ((left, before), (right, after))
            )
        ):
            continue
        run = _in_gap(left, right, page, words)
        targets = group[start:end]
        span = [left, *run, right]
        if (
            len(run) != len(targets)
            or run[-1] - run[0] + 1 != len(run)
            or any(not w._word_neighbors(words[k], words[t]) for k, t in pairwise(span))
            or any(
                overlap(words[k].bbox, region.bbox) < 0.8 * area(words[k].bbox)
                or any(
                    other is not region and overlap(words[k].bbox, other.bbox) >= 0.3 * area(words[k].bbox)
                    for other in boxes
                )
                for k in span
            )
        ):
            continue
        if len(run) == 1:
            i, j = run[0], targets[0]
            if _flattened_subscript(region, group, refs, j, words[i], labels[i]):
                yield i, j
            continue
        phrase = [refs[j].text for j in targets]
        if not any(ch.isalpha() for text in phrase for ch in text) or any(
            labels[k].reason != "token_edit_error"
            or labels[k].tokens != (w.TokenAlignment(0, text, "insert"),)
            or words[k].text.strip() != text
            for k, text in zip(run, phrase, strict=True)
        ):
            continue
        native = [words[k].text.strip() for k in page]
        expected = [refs[j].text for j in group]
        if all(
            sum(seq[k : k + len(phrase)] == phrase for k in range(len(seq))) == 1
            for seq in (native, expected)
        ):
            yield from zip(run, targets, strict=True)


def _inside_figure(region, group, refs, page, labels, words, boxes, native_count):
    if not all(refs[j].operation == "delete" for j in group):
        return
    local = [i for i in page if overlap(words[i].bbox, region.bbox)]
    if len(local) != 1:
        return
    i = local[0]
    box, text = words[i].bbox, words[i].text.strip()
    label = labels[i]
    others = [r for r in boxes if r is not region and overlap(box, r.bbox)]
    if (
        label.reason != "excluded_reference_region"
        or label.tokens != (w.TokenAlignment(0, text, "unknown"),)
        or sum(c.isalpha() for c in text) < 4
        or native_count[region.page, text] != 1
        or sum(r.page == region.page and r.operation == "delete" and r.text == text for r in refs) != 1
        or overlap(box, region.bbox) < 0.95 * area(box)
        or len(others) != 1
    ):
        return
    figure = others[0]
    if (
        figure.category.casefold() != "figure"
        or figure.uncertain
        or figure.text.strip()
        or figure.alternatives
        or overlap(figure.bbox, region.bbox) < 0.95 * area(region.bbox)
        or area(figure.bbox) < 3 * area(region.bbox)
    ):
        return
    for j in group:
        if refs[j].text == text:
            return i, j
    return None


def recover(regions, words, sources, pages, labels, refs, counts):
    if not pages or not counts["reference_delete"]:
        return
    insertions = counts["prediction_insert"]
    if not insertions and (sources or not counts["prediction_unknown"]):
        return
    groups, native, boxes = defaultdict(list), defaultdict(list), defaultdict(list)
    positions = {word.unit_id: i for i, word in enumerate(words)} if not sources else {}
    reference_count = Counter((r.page, r.text) for r in refs)
    native_count = Counter((word.page, word.text.strip()) for word in words)
    for j, ref in enumerate(refs):
        groups[ref.page, ref.region_id].append(j)
    for i, word in enumerate(words):
        native[word.page].append(i)
    for region in regions:
        boxes[region.page].append(region)
    for page in pages:
        if any(not w._page_box(words[i].bbox) for i in native[page]) or any(
            not w._page_box(r.bbox) for r in boxes[page]
        ):
            continue
        word_only = not sources and all(not words[i].source_region_id for i in native[page])
        for region in boxes[page]:
            group = groups[page, region.region_id]
            if (
                region.uncertain
                or region.category.casefold()
                not in {
                    "title",
                    "section_header",
                    "paragraph",
                    "text",
                    "caption",
                    "list_item",
                    "page_header",
                    "page_footer",
                }
                or len(group) < 2
                or LITERAL_MARKUP.search(region.text)
            ):
                continue
            if (
                word_only
                and not region.alternatives
                and region.category.casefold() in {"title", "section_header"}
            ):
                pair = _inside_figure(
                    region,
                    group,
                    refs,
                    native[page],
                    labels,
                    words,
                    boxes[page],
                    native_count,
                )
                if pair:
                    _link_omission(labels, refs, *pair, counts)
            if not insertions:
                continue
            if (
                word_only
                and region.category.casefold() in {"text", "paragraph", "caption", "list_item"}
                and "<table" not in region.text.casefold()
            ):
                proposals = list(
                    _between_anchors(region, group, refs, native[page], labels, words, boxes[page], positions)
                )
                claims = Counter(i for i, _ in proposals)
                for i, j in proposals:
                    if claims[i] != 1:
                        continue
                    if labels[i].tokens[0].text == refs[j].text:
                        _link_omission(labels, refs, i, j, counts)
                    else:
                        refs[j] = replace(
                            refs[j], operation="replace", unit_id=words[i].unit_id, predicted_token_index=0
                        )
                        _write(labels, i, refs[j], "flattened_subscript")
                        counts.update(
                            prediction_insert=-1,
                            reference_delete=-1,
                            prediction_replace=1,
                            reference_replace=1,
                        )
            if region.alternatives or refs[group[-1]].operation != "delete":
                continue
            if reference_count[page, refs[group[-1]].text] == 1 and _ending(
                region, group, refs, sources, native[page], labels, words, boxes[page]
            ):
                _link_omission(labels, refs, native[page][-1], group[-1], counts)
                continue
            local = [i for i in native[page] if overlap(words[i].bbox, region.bbox)]
            if not local:
                continue
            number = len(local) == 1
            i, j = local[-1], group[0] if number else group[-1]
            text = refs[j].text
            if (
                reference_count[page, text] != 1
                or native_count[page, text] != 1
                or words[i].text.strip() != text
                or labels[i].reason != "token_edit_error"
                or labels[i].tokens != (w.TokenAlignment(0, text, "insert"),)
                or any(overlap(words[k].bbox, region.bbox) < 0.8 * area(words[k].bbox) for k in local)
                or any(
                    other is not region
                    and overlap(other.bbox, words[i].bbox)
                    and (number or other.category.casefold() != "figure" or other.text.strip())
                    for other in boxes[page]
                )
            ):
                continue
            if number:
                if not _number(region, group, refs, words[i].bbox):
                    continue
            elif not sources or not _heading(region, group, refs, sources, local, labels, words):
                continue
            _link_omission(labels, refs, i, j, counts)
