import re
from collections import Counter

from carp.study import block_geometry as geometry
from carp.study import block_wraps, blocks
from carp.study.nested_blocks import _coverage, _prose
from carp.study.printed_splits import _PENDING


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _windows(tokens, target):
    for start, first in enumerate(tokens):
        if not first or first[0] != target[0]:
            continue
        opening = first[:2]
        if len(opening) < 2 and start + 1 < len(tokens):
            opening += tokens[start + 1][:1]
        if opening != target[:2]:
            continue
        count = 0
        for end in range(start, len(tokens)):
            last = tokens[end]
            if not last:
                break
            count += len(last)
            if count > 2 * len(target):
                break
            closing = last[-2:]
            if len(closing) < 2 and end > start:
                closing = tokens[end - 1][-1:] + closing
            if closing == target[-2:] and count * 2 >= len(target):
                yield list(range(start, end + 1))


def _candidates(references, predictions, labels, rb, pb):
    used = geometry._claimed_references(labels)
    free = _PENDING | {"missing_or_invalid_block_box"}
    tokens = [
        _words(blocks.normalized(p)) if row["reason"] in free and _prose(p) else []
        for p, row in zip(predictions, labels, strict=True)
    ]
    if not any(tokens):
        return
    targets = [_words(blocks.normalized(r, reference=r)) if _prose(r) else [] for r in references]
    ends = Counter(tuple(t[:2] + t[-2:]) for t in targets if len(t) >= 6)
    for j, target in enumerate(targets):
        if j in used or len(target) < 6 or ends[tuple(target[:2] + target[-2:])] != 1:
            continue
        for members in _windows(tokens, target):
            if any(predictions[i].get("page") != references[j].get("page") for i in members):
                continue
            missing = [i for i in members if not geometry._page_box(pb[i])]
            misplaced = [i for i in members if i not in missing and not geometry.overlap(pb[i], rb[j])[1]]
            if len(members) == 1:
                if not missing or tokens[members[0]] != target:
                    continue
            else:
                if not geometry._page_box(rb[j]):
                    continue
                inside = sum(geometry._page_box(pb[i]) and _coverage(pb[i], rb[j]) >= 0.7 for i in members)
                if inside < max(2, len(members) - 1):
                    continue
            yield j, members, missing, misplaced


def comparisons(references, predictions, labels, rb, pb):
    runs = list(_candidates(references, predictions, labels, rb, pb))
    owners = Counter(i for _, members, *_ in runs for i in members)
    counts = Counter(j for j, *_ in runs)
    for j, members, missing, misplaced in runs:
        if counts[j] != 1 or any(owners[i] != 1 for i in members):
            continue
        ref = references[j]
        parts = [predictions[i] for i in members]
        positions = blocks._marker_positions(ref)
        score, reading, _, text = blocks._best_reading(
            ref,
            parts,
            blocks.normalized(ref, reference=ref),
            blocks._split_text(parts, positions),
            project=blocks._split_text,
        )
        chosen = blocks.comparison_reference(blocks.reading_element(ref, reading), parts)
        reference, text = block_wraps.compare(
            [chosen], parts, blocks.normalized(chosen, reference=chosen), text
        )
        yield dict(
            reference=j,
            members=members,
            missing=missing,
            misplaced=misplaced,
            similarity=score,
            referenceText=reference,
            text=text,
        )
