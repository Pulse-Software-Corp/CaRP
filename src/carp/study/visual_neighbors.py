from itertools import chain, combinations

from carp.study import block_geometry as b
from carp.study import native_geometry
from carp.study.isolated_pairs import _evidence, _regular, _rivals
from carp.study.nested_blocks import _coverage, _prose, _role
from carp.study.overlap_lines import _rival_rows
from carp.study.spatial_blocks import _SUBDIVISIONS, _apart


def _visual(item):
    return (
        _regular(item)
        and _role(item) in b.NON_TEXT
        and b._single_box(item, visual=True)
        and "support" not in item
        and _SUBDIVISIONS.isdisjoint(item)
    )


def _disjoint_parts(item, pair, native_parts):
    if "item_boxes" not in item or "support" in item or not _SUBDIVISIONS.isdisjoint(item):
        return False
    parts = native_parts(item)
    return _prose(item) and bool(parts) and _apart(parts, pair, limit=0)


def _clear(boxes, index, pair, ink):
    for k, box in enumerate(boxes):
        if k == index or not any(b.overlap(box, target)[0] for target in pair):
            continue
        if any(b._inside(mark, box) for mark in ink):
            return False
    return True


def _margin(figure, pair, words, label_ink):
    if any(_coverage(box, figure) > 0.25 for box in pair) or any(
        _coverage(word, figure) > 0.1 for word in words
    ):
        return False
    if label_ink:
        return not any(b.overlap(ink, figure)[0] for ink in label_ink)
    return (
        b.overlap(*pair)[0] >= 0.9
        and len(words) >= 3
        and all(b.overlap(a, c)[1] <= 0.2 for a, c in combinations(words, 2))
        and all(b.overlap(b._bounds(words), box)[0] >= 0.5 for box in pair)
        and all(_coverage(word, box) >= 0.9 for word in words for box in pair)
    )


def _side_icon(icon, native, target):
    if icon[2] <= native[0]:
        side = 0
    elif native[2] <= icon[0]:
        side = 2
    else:
        return None
    height = target[3] - target[1]
    if (
        b._area(icon) > 0.2 * b._area(target)
        or _coverage(icon, target) < 0.8
        or (icon[3] - icon[1]) < 0.5 * height
        or min(icon[3], native[3]) - max(icon[1], native[1]) < 0.5 * height
        or abs(icon[side] - target[side]) > 0.2 * (icon[2] - icon[0])
        or b.overlap(b._bounds((native, icon)), target)[0] < 0.8
    ):
        return None
    return side


def _aligned(first, second):
    width = min(box[2] - box[0] for box in (first, second))
    height = max(box[3] - box[1] for box in (first, second))
    return (
        min(first[2], second[2]) - max(first[0], second[0]) >= 0.5 * width
        and abs(first[1] - second[1]) <= 3 * height
        and not b.overlap(first, second)[0]
    )


def pairs(references, predictions, rb, pb, intersections, printed, pt, output, load_print, native_parts):
    pending = [
        i
        for i, row in enumerate(output)
        if row["reason"] == "split_merge_overlap_ambiguity" and row["reference_index"] is None
    ]
    if not pending or not all(map(b._page_box, chain(rb, pb))):
        return
    if len({e.get("page") for e in chain(references, predictions)}) > 1:
        return
    claimed = b._claimed_references(output)
    icons = []
    for i in pending:
        j = b._unique_peer(intersections[i])
        if (
            j is None
            or j in claimed
            or not printed[j]
            or b._unique_peer(row[j] for row in intersections) != i
        ):
            continue
        native, ref = predictions[i], references[j]
        field = ref.get("source_category") in {"form_field", "checkbox"} and _role(ref) in {
            "text",
            "list-item",
        }
        if (
            not _regular(native)
            or not _regular(ref)
            or not _prose(native)
            or not (_prose(ref) or field)
            or "caption" in {_role(ref), _role(native)}
            or not _SUBDIVISIONS.isdisjoint(native)
        ):
            continue
        pair = pb[i], rb[j]
        refs = list(_rivals(references, rb, j, pair))
        preds = _rival_rows(predictions, pb, i, pair)
        distant = {k for k in preds if _disjoint_parts(predictions[k], pair, native_parts)}
        preds -= distant
        if len(refs) + len(preds) != 1:
            continue
        k = next(iter(preds), None)
        visual = refs[0][1] if refs else predictions[k]
        if not _visual(visual):
            continue
        words = _evidence(native, pb[i])
        if words is None or any(not b._inside(word, rb[j]) for word in words):
            continue
        if words and (
            not native_geometry._children(native, pt[i]) or b.overlap(b._bounds(words), pb[i])[0] < 0.5
        ):
            continue
        glyphs = load_print()
        if glyphs and not b._enclosed_label(glyphs, rb[j], pb[i], printed[j]):
            continue
        label_ink = [ink for _, ink, _ in glyphs or () if b._inside(ink, rb[j])]
        marks = [*words, *label_ink]
        neighbors = [None if m in distant else box for m, box in enumerate(pb)]
        if not _clear(rb, j, pair, marks) or not _clear(neighbors, i, pair, marks):
            continue
        if refs:
            if _margin(refs[0][2], pair, words, label_ink):
                yield i, j, "figure_padding"
            continue
        icon = pb[k]
        side = _side_icon(icon, *pair)
        if (
            side is None
            or not glyphs
            or output[k]["reason"] != "nontext_target"
            or any(b.overlap(ink, icon)[0] for _, ink, _ in glyphs)
            or any(b.overlap(icon, box)[1] > 0.2 for m, box in enumerate(rb) if m != j)
            or any(
                b.overlap(icon, box)[1] > 0.2
                for m, box in enumerate(pb)
                if m not in (i, k) and m not in distant
            )
            or any(not _disjoint_parts(predictions[m], (icon,), native_parts) for m in distant)
        ):
            continue
        icons.append((i, j, icon, side, field or bool(words)))
    for i, j, icon, side, anchored in icons:
        if anchored or any(
            other_side == side and _aligned(icon, other) for _, _, other, other_side, _ in icons
        ):
            yield i, j, "icon_column"
