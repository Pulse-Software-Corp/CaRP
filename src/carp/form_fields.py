from collections import defaultdict
from itertools import pairwise

from carp.scoring.pulse.geometry import area, overlap, union


def _height(box):
    return box[3] - box[1]


def _reading_order(items, boxes):
    rows = []
    for i in sorted(items, key=lambda i: boxes[i][1]):
        box = boxes[i]
        if rows:
            first = boxes[rows[-1][0]]
            common = min(first[3], box[3]) - box[1]
            if common >= 0.5 * min(_height(first), _height(box)):
                rows[-1].append(i)
                continue
        rows.append([i])

    for row in rows:
        row.sort(key=lambda i: boxes[i][0])
        for left, right in pairwise(boxes[i] for i in row):
            if left[2] - right[0] > 0.2 * min(left[2] - left[0], right[2] - right[0]):
                return None
    lines = [union([boxes[i] for i in row]) for row in rows]
    for a, b in pairwise(lines):
        if a[3] - b[1] >= 0.5 * min(_height(a), _height(b)):
            return None
        if b[1] - a[1] > 2.5 * max(_height(a), _height(b)) or min(a[2], b[2]) <= max(a[0], b[0]):
            return None

    gap = 2 * max(map(_height, lines))
    right = min(line[0] for line in lines)
    for box in sorted((boxes[i] for i in items), key=lambda b: b[0]):
        if box[0] - right > gap:
            return None
        right = max(right, box[2])
    return [i for row in rows for i in row]


def _covers(ordered, centers, words, controls):
    if not centers:
        return False
    native = [j for i in ordered for j in controls.get(i, (i,))]
    boxes = [(i, words[i].bbox) for i in native]
    runs = []
    for x, y in centers:
        hits = [i for i, (left, top, right, bottom) in boxes if left <= x <= right and top <= y <= bottom]
        if len(hits) != 1:
            return False
        if not runs or runs[-1] != hits[0]:
            runs.append(hits[0])
    return runs == native


def order_fields(regions, words, geometry, active, assignments, controls, resolve):
    if resolve is None:
        return ()
    candidates = {
        (r.page, r.region_id): r
        for r in regions
        if r.page in geometry and r.bbox and r.category == "form_field"
    }
    fields = {key for key, r in candidates.items() if not r.uncertain and not r.alternatives}
    if not fields:
        return ()
    pages = {page for page, _ in fields}
    by_page = defaultdict(list)
    for r in regions:
        if r.bbox and r.page in pages:
            by_page[r.page].append(r)

    def owner(i):
        w = words[i]
        if not w.bbox:
            return None
        required = 0.5 * area(w.bbox)
        hits = [(w.page, r.region_id) for r in by_page[w.page] if overlap(w.bbox, r.bbox) >= required]
        if len(hits) != 1:
            fields.difference_update(hits)
            return None
        return hits[0]

    def parent(i):
        if not assignments:
            return (words[i].page, None)
        a = assignments[i]
        if a.source_region_index is None or a.tied_candidates > 1:
            return None
        return (words[i].page, a.source_region_index)

    members = defaultdict(list)
    boxes = {}
    runs = {}
    run = 0
    previous = None
    for i in active:
        if words[i].page not in pages:
            continue
        key, source = owner(i), parent(i)
        group = controls.get(i, (i,))
        if not key or not source or any(owner(j) != key or parent(j) != source for j in group[1:]):
            fields.discard(key)
            previous = None
            continue
        if source != previous:
            run += 1
            previous = source
        if key in candidates:
            if runs.setdefault(key, run) != run:
                fields.discard(key)
            members[key].append(i)
            boxes[i] = union([words[j].bbox for j in group])

    positions = {i: pos for pos, i in enumerate(active)}
    components = []
    last = -1
    plans = {}
    for key, items in members.items():
        if len(items) < 2:
            continue
        first, end = positions[items[0]], positions[items[-1]]
        interleaved = end - first + 1 != len(items)
        if interleaved:
            if first > last:
                components.append([])
            components[-1].append(key)
            last = max(last, end)
        if key not in fields:
            continue
        ordered = _reading_order(items, boxes)
        if not ordered or (not interleaved and ordered == items):
            continue
        if _covers(ordered, resolve(candidates[key]), words, controls):
            plans[key] = ordered
    for component in components:
        if any(key not in plans for key in component):
            for key in component:
                plans.pop(key, None)

    replacements = {}
    moved = []
    for key, ordered in plans.items():
        items = members[key]
        replacements[items[0]] = ordered
        for i in items[1:]:
            replacements[i] = ()
        moved.extend(words[j].unit_id for i in ordered for j in controls.get(i, (i,)))
    if moved:
        active[:] = [j for i in active for j in replacements.get(i, (i,))]
    return tuple(moved)
