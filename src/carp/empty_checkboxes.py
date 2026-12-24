from __future__ import annotations

import re
from collections import Counter, defaultdict
from html import unescape
from itertools import groupby, pairwise

from carp.scoring.pulse.geometry import area, overlap

_PROTECTED = {"code", "formula", "math", "equation", "figure", "chart", "image", "picture"}
_BOX = re.compile(r"(?<!\S)(?:☐|□|▢|\[[ \t]{1,3}\])(?!\S)")
_PAIR = re.compile(r"\([ \t]{0,3}\)|\[[ \t]{0,3}\]")
_ISOLATED_PAIR = re.compile(rf"(?<!\w){_PAIR.pattern}(?!\w)")
_MARK = rf"(?:{_PAIR.pattern}|[☐□▢])"
_LEADING = re.compile(rf"{_MARK}(\w\S*)")
_TRAILING = re.compile(rf"(\w\S*?){_MARK}")
_TAG = re.compile(r"<[^>]+>")
_LITERAL = re.compile(
    r"`[^`]*`|\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|<(code|math|pre)\b[^>]*>.*?</\1>",
    re.I | re.S,
)
_FORM = {"checkbox", "form_field", "form-field", "form", "table"}
_CONTROL = re.compile(
    rf"(?:{_LITERAL.pattern}|{_TAG.pattern})|(?<![^\s>])(?P<control>{_PAIR.pattern})(?![^\s<])",
    re.I | re.S,
)
_TERMS = re.compile(r"\w+")


def is_empty_control(text: str) -> bool:
    return _BOX.fullmatch(text.strip()) is not None


def canonical_controls(region, text: str) -> str:
    if (
        not region.uncertain
        and region.category.casefold() in {"text", "paragraph"}
        and _PAIR.fullmatch(text.strip())
    ):
        return "☐"
    if region.uncertain or region.category.casefold() not in _FORM or ("(" not in text and "[" not in text):
        return text
    return _CONTROL.sub(lambda m: "☐" if m["control"] else m[0], text)


def _plain(region):
    if region.uncertain or region.category.casefold() in _PROTECTED:
        return ""
    if not any(mark in region.text for mark in ("(", "[", "☐", "▢", "□", "&")):
        return ""
    text = canonical_controls(region, region.text)
    return unescape(_TAG.sub(" ", _LITERAL.sub(" ", text)))


def has_empty_control(region) -> bool:
    return _BOX.search(_plain(region)) is not None


def checked_control(region, text: str) -> bool:
    anchor = text.strip()
    if not _PAIR.fullmatch(anchor):
        return is_empty_control(anchor) and has_empty_control(region)
    if not has_empty_control(region):
        return False

    def contains_pair(value: str) -> bool:
        return any(m[0][0] == anchor[0] for m in _ISOLATED_PAIR.finditer(value))

    plain = unescape(_TAG.sub(" ", _LITERAL.sub(" ", region.text)))
    if any(m[0] in {"☐", "□", "▢"} for m in _BOX.finditer(plain)):
        return False
    projected = unescape(_TAG.sub(" ", canonical_controls(region, region.text)))
    return contains_pair(plain) and not contains_pair(projected)


def _adjacent(left, right, geometry):
    if left.page != right.page or left.source_region_id != right.source_region_id:
        return False
    a, b = left.bbox, right.bbox
    if left.page not in geometry or not a or not b:
        return True
    height = min(a[3] - a[1], b[3] - b[1])
    return min(a[3], b[3]) - max(a[1], b[1]) >= height / 2 and 0 <= b[0] - a[2] <= 2 * height


def _markers(words, geometry):
    for i, word in enumerate(words):
        text = word.text.strip()
        if is_empty_control(text) or _PAIR.fullmatch(text):
            yield i, i, "", ""
        elif match := _LEADING.fullmatch(text):
            yield i, i, "", match[1]
        elif match := _TRAILING.fullmatch(text):
            yield i, i, match[1], ""
        elif text in ("(", "[") and i + 1 < len(words):
            other = words[i + 1]
            if text + other.text.strip() in ("()", "[]") and _adjacent(word, other, geometry):
                yield i, i + 1, "", ""


def _anchor(text, edge):
    terms = _TERMS.findall(text.casefold())
    return terms[edge] if terms else None


def _anchors(text):
    for match in _BOX.finditer(text):
        yield _anchor(text[: match.start()], -1), _anchor(text[match.end() :], 0)


def _owner(box, regions):
    hits = [r.region_id for r in regions if overlap(box, r.bbox) >= 0.5 * area(box)]
    return hits[0] if len(hits) == 1 else None


def _groups(regions, words, geometry_pages):
    controls = defaultdict(dict)
    boxes = defaultdict(list)
    for region in regions:
        if region.bbox:
            boxes[region.page].append(region)
        text = _plain(region)
        if anchors := list(_anchors(text)):
            controls[region.page][region.region_id] = anchors
    if not controls:
        return
    markers = list(_markers(words, geometry_pages))
    counts = Counter(words[i].page for i, *_ in markers)
    for i, j, prefix, suffix in markers:
        page = words[i].page
        if page not in controls:
            continue
        options = controls[page]
        located = page in geometry_pages and boxes[page] and words[i].bbox and words[j].bbox
        if located:
            owner = _owner(words[i].bbox, boxes[page])
            if owner not in options or (i != j and _owner(words[j].bbox, boxes[page]) != owner):
                continue
            options = {owner: options[owner]}

        previous = words[i - 1].text if i and words[i - 1].page == page else ""
        following = words[j + 1].text if j + 1 < len(words) and words[j + 1].page == page else ""
        left, right = _anchor(prefix or previous, -1), _anchor(suffix or following, 0)
        matches = []
        for owner, anchors in options.items():
            for index, (before, after) in enumerate(anchors):
                if before is None and after is None:
                    if prefix or suffix or len(anchors) != 1 or (not located and counts[page] != 1):
                        continue
                elif prefix:
                    if not before or before != left or (after and after != right):
                        continue
                elif suffix or after:
                    if not after or after != right:
                        continue
                elif before != left:
                    continue
                matches.append((owner, index))
        if len({owner for owner, _ in matches}) == 1:
            owner, index = matches[0]
            controls[page][owner].pop(index)
            yield i, j, prefix, suffix, owner


def control_plan(regions, words, geometry_pages):
    pairs, attached, claims = {}, {}, defaultdict(set)
    for i, j, prefix, suffix, owner in _groups(regions, words, geometry_pages):
        claims[words[i].page, owner].add(i)
        if prefix or suffix:
            attached[i] = f"{prefix} ☐ {suffix}".strip()
        else:
            pairs[i] = tuple(range(i, j + 1))
    complete = {
        (r.page, r.region_id)
        for r in regions
        if (r.page, r.region_id) in claims
        and len(claims[r.page, r.region_id]) == len(list(_anchors(_plain(r))))
    }
    protected = {i for k in complete for i in claims[k]}
    return pairs, attached, complete, protected


def _grid_shapes(region):
    for cell in re.split(r"</t[dh]>", canonical_controls(region, region.text), flags=re.I):
        lines = []
        for line in re.split(r"<br\s*/?>", cell, flags=re.I):
            tokens = unescape(_TAG.sub(" ", line)).split()
            if len(tokens) >= 4 and len(tokens) % 2 == 0 and set(tokens[::2]) == {"☐"}:
                lines.append(tokens[1::2])
            else:
                if len(lines) > 1:
                    yield lines
                lines = []
        if len(lines) > 1:
            yield lines


def _grid_words(sequence, words, controls, grids):
    offset = 0
    while offset < len(sequence):
        groups = []
        stop = offset
        while stop < len(sequence):
            i = sequence[stop]
            if i in controls:
                count = 2
            elif stop + 1 < len(sequence) and words[i].text.strip() + words[
                sequence[stop + 1]
            ].text.strip() in ("()", "[]"):
                count = 3
            else:
                break
            if stop + count > len(sequence):
                break
            group = sequence[stop : stop + count]
            if not words[group[-1]].text.isalpha():
                break
            groups.append(group)
            stop += count
        offset0 = offset
        offset = max(offset + 1, stop)
        if len(groups) < 4:
            continue
        lines = []
        for g in sorted(groups, key=lambda g: words[g[-1]].bbox[1]):
            a = words[g[-1]].bbox
            if lines:
                b = words[lines[-1][0][-1]].bbox
                if min(a[3], b[3]) - max(a[1], b[1]) >= min(a[3] - a[1], b[3] - b[1]) / 2:
                    lines[-1].append(g)
                    continue
                if b[3] - a[1] > 0.2 * min(a[3] - a[1], b[3] - b[1]):
                    break
            lines.append([g])
        else:
            for row in lines:
                row.sort(key=lambda g: words[g[-1]].bbox[0])
            labels = [[words[g[-1]].text for g in row] for row in lines]
            if labels in grids:
                sequence[offset0:stop] = [k for row in lines for g in row for k in g]
    return sequence


def order_controls(regions, words, geometry, active, assignments, controls):
    if not controls or not geometry:
        return ()
    by_page = defaultdict(list)
    for r in regions:
        if r.bbox and r.page in geometry:
            by_page[r.page].append(r)
    eligible = {(r.page, r.region_id): r for rows in by_page.values() for r in rows if has_empty_control(r)}
    if not eligible:
        return ()
    grids = {key: list(_grid_shapes(r)) for key, r in eligible.items() if r.category.casefold() == "table"}

    def group(index):
        w = words[index]
        if w.page not in by_page or not w.bbox:
            return None
        owner = _owner(w.bbox, by_page[w.page])
        r = eligible.get((w.page, owner))
        if not r:
            return None
        parent = assignments[index].source_region_index if assignments else w.source_region_id
        if r.category.casefold() == "table":
            return (w.page, parent, owner) if grids[w.page, owner] else None
        if r.category.casefold() in ("form_field", "form-field", "form", "checkbox"):
            return (w.page, parent, None)
        return None

    offset = 0
    moved = []
    for key, iterator in groupby(active, key=group):
        seq = list(iterator)
        start = offset
        offset += len(seq)
        if not key or not any(i in controls for i in seq):
            continue
        page, _, table = key
        if table:
            new = _grid_words(seq[:], words, controls, grids[page, table])
        else:
            ids = [_owner(words[i].bbox, by_page[page]) for i in seq]
            boxes = {rid: eligible[page, rid].bbox for rid in ids}
            if len(boxes) < 2 or len(list(groupby(ids))) <= len(boxes):
                continue
            ordered = sorted(boxes.values(), key=lambda b: b[1])
            if any(b[3] > c[1] for b, c in pairwise(ordered)):
                continue
            if {rid for i, rid in zip(seq, ids, strict=True) if i in controls} != boxes.keys():
                continue
            new = [i for i, rid in sorted(zip(seq, ids, strict=True), key=lambda x: boxes[x[1]][1])]
        if new != seq:
            active[start:offset] = new
            moved.extend(words[i].unit_id for i in new)
    return tuple(moved)
