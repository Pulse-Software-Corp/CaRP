from itertools import chain

from carp.scoring.pulse.text.clean import text as clean_text
from carp.study import block_geometry as b
from carp.study.nested_blocks import _coverage, _prose, _role, _word_boxes
from carp.study.printed_splits import _PENDING, _compact, owned_print
from carp.study.word_groups import _components, _owns


def _candidates(references, predictions, rb, pb, intersections, output):
    for indices, targets in _components(intersections, output):
        if (
            len(targets) == 2
            and targets[1] == targets[0] + 1
            and rb[targets[0]][3] <= rb[targets[1]][1]
            and len(indices) >= 2
            and indices[-1] - indices[0] + 1 == len(indices)
            and all(_role(references[j]) in {"text", "section-header"} for j in targets)
            and all(_role(predictions[i]) in {"text", "section-header"} for i in indices)
        ):
            yield indices, targets, None

    for j, ref in enumerate(references):
        if _role(ref) != "page-footer":
            continue
        peers = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if len(peers) != 2:
            continue
        i, k = sorted(peers, key=lambda n: -intersections[n][j][0])
        icon = predictions[k]
        if (
            output[k]["reason"] == "nontext_target"
            and not icon.get("uncertain")
            and not icon.get("support")
            and b._single_box(icon, visual=True)
            and b._area(pb[k]) <= 0.3 * b._area(rb[j])
            and min(pb[i][3], pb[k][3]) - max(pb[i][1], pb[k][1]) >= 0.5 * (pb[k][3] - pb[k][1])
            and b.overlap(pb[i], pb[k])[1] <= 0.2
            and intersections[i][j][0] >= 0.5
            and all(m == j or max(intersections[n][m][1] for n in peers) <= 0.2 for m in range(len(rb)))
        ):
            yield [i], [j], k


def _assign(indices, targets, predictions, pb, rb, intersections, output):
    groups = {j: [] for j in targets}
    previous = None
    for i in indices:
        words = _word_boxes(predictions[i])
        if (
            not words
            or output[i]["reason"] not in _PENDING
            or not output[i]["prediction_characters"]
            or not _prose(predictions[i])
            or not b._single_box(predictions[i])
        ):
            return
        envelope = b._bounds(words)
        j = max(targets, key=lambda k: _coverage(words[0], rb[k]))
        if (
            intersections[i][j][1] < 0.5
            or b.overlap(envelope, pb[i])[0] < 0.4
            or (previous and previous[3] > envelope[1])
        ):
            return
        rivals = [box for k, box in enumerate(pb) if i != k and b.overlap(envelope, box)[0]]
        others = [box for k, box in enumerate(rb) if j != k and b.overlap(envelope, box)[0]]
        for word in words:
            own = _coverage(word, pb[i])
            if (
                own < 0.6
                or any(own - _coverage(word, other) < 0.2 for other in rivals)
                or not _owns(word, rb[j], others)
            ):
                return
        groups[j].append(i)
        previous = envelope
    if all(groups.values()) and list(chain.from_iterable(groups.values())) == indices:
        return groups


def _verified(parts, target, others, glyphs, text):
    words = list(chain.from_iterable(parts))
    envelope = b._bounds(words)
    ink = owned_print(words, target, envelope, others, glyphs)
    if not ink:
        return False
    expected = _compact(text)
    if ink == expected and b.overlap(envelope, target)[0] >= 0.5:
        return True
    return (
        b._enclosed_label(glyphs, target, envelope, text) is not None
        and _compact(clean_text(ink)) == expected
    )


def groups(references, predictions, rb, pb, intersections, rt, output, load_print):
    if (
        not any(row["reason"] in _PENDING for row in output)
        or not all(map(b._page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = b._claimed_references(output)
    for indices, targets, icon in _candidates(references, predictions, rb, pb, intersections, output):
        if any(
            j in used or not rt[j] or not _prose(references[j]) or b._alternatives(references[j])
            for j in targets
        ):
            continue
        assigned = _assign(indices, targets, predictions, pb, rb, intersections, output)
        if not assigned:
            continue
        glyphs = load_print()
        if not glyphs:
            return
        if icon is not None and any(b._inside(ink, pb[icon]) for _, ink, _ in glyphs):
            continue
        matches = []
        for j, members in assigned.items():
            parts = [_word_boxes(predictions[i]) for i in members]
            boxes = list(map(b._bounds, parts))
            others = [box for k, box in enumerate(rb) if k != j and b.overlap(box, rb[j])[0]]
            for k, other in enumerate(predictions):
                if k not in members and b.overlap(pb[k], rb[j])[0]:
                    others.extend(w for w in _word_boxes(other) if b.overlap(w, rb[j])[0])
            if not _verified(parts, rb[j], others, glyphs, rt[j]):
                break
            if len(members) == 1:
                i = members[0]
                iou = intersections[i][j][0]
                if any(k != j and value >= iou for k, (value, _) in enumerate(intersections[i])) or any(
                    k != i and row[j][0] >= iou for k, row in enumerate(intersections)
                ):
                    break
                matches.append((members, j, None, None))
            else:
                geometry = b._split_geometry(boxes, rb[j], others)
                if not geometry:
                    break
                matches.append((members, j, geometry, parts))
        else:
            used.update(targets)
            yield from matches
