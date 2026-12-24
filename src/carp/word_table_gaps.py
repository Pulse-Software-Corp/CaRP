from itertools import groupby

from carp import word_alignment as w
from carp.study import word_positions as pdf


def _anchor(ref, word, chars):
    if (
        ref.operation != "equal"
        or ref.predicted_token_index != 0
        or ref.suffix_unit_id
        or ref.continuation_unit_ids
        or not word
        or word.page != ref.page
        or word.text.strip() != ref.text
        or not pdf._box(word.bbox)
    ):
        return None
    positions = [i for i, (_, g) in enumerate(chars) if pdf._interior(g, word.bbox)]
    if len(positions) != len(ref.text) or not positions or positions[-1] - positions[0] + 1 != len(positions):
        return None
    return positions[0]


def positions(refs, glyphs, free, words):
    native = {word.unit_id: word for word in words}
    chars = [(c, g) for g in glyphs for c in pdf._visible(g[0])]
    boxes = {}
    for deleted, group in groupby(enumerate(refs), key=lambda item: item[1].operation == "delete"):
        if not deleted:
            continue
        missing = list(group)
        first, last = missing[0][0], missing[-1][0]
        if first == 0 or last + 1 == len(refs) or not all(t.text in free for _, t in missing):
            continue
        run = refs[first - 1 : last + 2]
        left, right = run[0], run[-1]
        if any(
            t.page != left.page or t.region_id != left.region_id or t.token_index != left.token_index + k
            for k, t in enumerate(run)
        ):
            continue
        start = _anchor(left, native.get(left.unit_id), chars)
        end = _anchor(right, native.get(right.unit_id), chars)
        if start is None or end is None or start >= end:
            continue
        local = _run_boxes(run, chars[start : end + len(right.text)])
        if local and _confirmed(words, left, right, local):
            boxes.update((t.token_index, local[t.token_index]) for _, t in missing)
    return boxes


def _run_boxes(run, span):
    if "".join(c for c, _ in span) != "".join(t.text for t in run):
        return None
    boxes, offset = {}, 0
    for t in run:
        if offset and pdf._touch(span[offset - 1][1], span[offset][1]):
            return None
        box = pdf._word([g for _, g in span[offset : offset + len(t.text)]])
        if not box:
            return None
        boxes[t.token_index] = box
        offset += len(t.text)
    return boxes if pdf._connected(list(boxes.values())) else None


def _confirmed(words, left, right, boxes):
    anchors = {a.token_index: a for a in (left, right)}
    pairs = w._spatial_pairs(words, anchors, {left.page}, lambda p, r, k, text: boxes[k])
    return {k: words[i].unit_id for i, k in pairs.items()} == {k: a.unit_id for k, a in anchors.items()}
