from itertools import chain, pairwise

from carp.study import block_geometry as b
from carp.study import native_geometry
from carp.study.isolated_pairs import _evidence, _rivals
from carp.study.nested_blocks import _coverage, _prose, _role, _unboxed
from carp.study.overlap_lines import _rival_rows
from carp.study.spatial_blocks import _SUBDIVISIONS
from carp.study.stacked_pairs import _ordered_rows


def _peer(i, j, pb, rb, intersections):
    return (
        b._unique_peer(intersections[i]) == j
        and b._unique_peer(row[j] for row in intersections) == i
        and b._inside(pb[i], rb[j])
        and b._inside(rb[j], pb[i])
    )


def _separate(box, pair):
    return all(
        b.overlap(box, target)[1] < 0.5 and not b._inside(box, target) and not b._inside(target, box)
        for target in pair
    )


def _consistent_edges(native, targets):
    if not _ordered_rows(native):
        return False
    before, after = native
    height = min(box[3] - box[1] for box in native)
    gap = max(0, targets[1][1] - targets[0][3])
    return after[1] - before[3] <= gap + 0.05 * height


def _words(item, text, native, target):
    words = _evidence(item, native)
    if not words:
        return words
    if (
        not native_geometry._children(item, text)
        or b.overlap(b._bounds(words), native)[0] < 0.5
        or any(_coverage(w, box) < 0.5 for w in words for box in (native, target))
        or any(not b._inside(w, target) for w in words)
    ):
        return None
    return words


def _clear(i, j, references, predictions, rb, pb, words, glyphs, text):
    pair = pb[i], rb[j]
    for k, _, box, _ in _rivals(references, rb, j, pair):
        if abs(k - j) != 1 or not _separate(box, pair):
            return False
    for k in _rival_rows(predictions, pb, i, pair):
        if abs(k - i) != 1 or not _separate(pb[k], pair):
            return False
        if any(b._inside(word, rb[j]) for word in words[k]):
            return False
    marks = words[i]
    if glyphs:
        anchor = b._field_anchor(glyphs, rb[j], text)
        if not anchor:
            return False
        if not marks and any(b._inside(ink, pb[i]) != b._inside(ink, rb[j]) for _, ink, _ in glyphs):
            return False
        marks = [*marks, *anchor[0]]
    return not any(
        b._inside(mark, box)
        for k, box in enumerate(rb)
        if k != j and b.overlap(box, rb[j])[0]
        for mark in marks
    )


def _interval(
    first, last, references, predictions, rb, pb, intersections, output, rt, native_text, claimed, load_print
):
    start, left = first
    stop, right = last
    if stop - start < 2 or stop - start != right - left:
        return ()
    if not any(row["reason"] == "split_merge_overlap_ambiguity" for row in output[start + 1 : stop]):
        return ()
    if not _ordered_rows(rb[left : right + 1]):
        return ()
    words = {}
    proposals = []
    for i in range(start, stop + 1):
        j = left + i - start
        pred, ref, row = predictions[i], references[j], output[i]
        if (
            not rt[j]
            or not native_text[i]
            or not all(_prose(item) and b._single_box(item) for item in (ref, pred))
            or "caption" in (_role(ref), _role(pred))
            or not _SUBDIVISIONS.isdisjoint(pred)
            or "reference_indices" in row
            or "group_members" in row
        ):
            return ()
        anchor = i in (start, stop)
        if anchor and row["correctness"] is None:
            return ()
        if not anchor and (j in claimed or row["reference_index"] is not None):
            return ()
        if pb[i] is None:
            if (
                anchor
                or not _unboxed(pred)
                or row["reason"] != "missing_or_invalid_block_box"
                or _role(ref) != _role(pred)
            ):
                return ()
            words[i] = ()
            continue
        if not _peer(i, j, pb, rb, intersections):
            return ()
        if (
            i > start
            and pb[i - 1] is not None
            and not _consistent_edges(pb[i - 1 : i + 1], rb[j - 1 : j + 1])
        ):
            return ()
        words[i] = _words(pred, native_text[i], pb[i], rb[j])
        if words[i] is None:
            return ()
        if not anchor:
            if row["reason"] != "split_merge_overlap_ambiguity":
                return ()
            proposals.append((i, j))
    if any(words.values()) and not all(words.values()):
        return ()
    glyphs = load_print()
    if not all(_clear(i, j, references, predictions, rb, pb, words, glyphs, rt[j]) for i, j in proposals):
        return ()
    return proposals


def pairs(references, predictions, rb, pb, intersections, rt, native_text, output, load_print):
    if not any(row["reason"] == "split_merge_overlap_ambiguity" for row in output):
        return
    if not all(map(b._page_box, rb)) or any(box is not None and not b._page_box(box) for box in pb):
        return
    if len({e.get("page") for e in chain(references, predictions)}) != 1:
        return
    anchors = [
        (i, row["reference_index"]) for i, row in enumerate(output) if row["reference_index"] is not None
    ]
    claimed = b._claimed_references(output)
    for first, last in pairwise(anchors):
        yield from _interval(
            first,
            last,
            references,
            predictions,
            rb,
            pb,
            intersections,
            output,
            rt,
            native_text,
            claimed,
            load_print,
        )
