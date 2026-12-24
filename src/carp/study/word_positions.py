import unicodedata
from collections import Counter, defaultdict
from itertools import pairwise

from carp import word_alignment as alignment
from carp.scoring.pulse.text.clean import fold_quotes

_WIDE_QUOTES = str.maketrans({char: '""' for char in '"“”'})
_PRINT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‐": "-"})


def _visible(text):
    return unicodedata.normalize("NFKC", text).translate(_PRINT)


def _box(b):
    return (
        isinstance(b, (list, tuple))
        and len(b) == 4
        and all(type(n) in (int, float) for n in b)
        and 0 <= b[0] < b[2] <= 1
        and 0 <= b[1] < b[3] <= 1
    )


def _bounds(boxes):
    left, top, right, bottom = zip(*boxes, strict=True)
    return min(left), min(top), max(right), max(bottom)


def _height(box):
    return box[3] - box[1]


def _same_line(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(_height(a), _height(b))


def _word(chars):
    for a, b in pairwise(chars):
        if a is b:
            continue
        left, right = a[2], b[2]
        if not _same_line(left, right) or right[0] + right[2] <= left[0] + left[2]:
            return None
        if right[0] - left[2] > 0.8 * max(_height(left), _height(right)):
            return None
    return _bounds([g[2] for g in chars])


def _connected(boxes, *, table_page=None):
    lines = []
    for box in boxes:
        if lines and _same_line(lines[-1], box):
            line = lines[-1]
            step = box[0] - line[2]
            if step < -0.2 * _height(line) or step > 2 * max(_height(line), _height(box)):
                return False
            lines[-1] = _bounds([line, box])
        else:
            lines.append(box)
    for a, b in pairwise(lines):
        spacing = (b[1] - a[1]) / max(_height(a), _height(b))
        if not 0 < spacing <= 2.5:
            if (
                table_page is None
                or len(lines) != 2
                or a != boxes[0]
                or not 2.5 < spacing <= 3
                or not b[0] <= a[0] < a[2] <= b[2]
                or any(_interior(g, (b[0], a[3], b[2], b[1])) for g in table_page)
            ):
                return False
        if max(a[0], b[0]) >= min(a[2], b[2]):
            return False
    return True


def _interior(glyph, region):
    x0, y0, x1, y1 = glyph[1]
    left, top, right, bottom = region
    return left <= (x0 + x1) / 2 <= right and top <= (y0 + y1) / 2 <= bottom


def _touch(a, b):
    if a is b:
        return True
    x, y = a[2], b[2]
    return _same_line(x, y) and 0 <= y[0] - x[0] and y[0] - x[2] < 0.12 * min(_height(x), _height(y))


def _anchors(region, page, *, margin=0.0, retries=None):
    x, y, right, bottom = region.bbox
    bounds = x - margin, y - margin, right + margin, bottom + margin
    stream, glyphs = [], []
    for g in page:
        if _interior(g, bounds):
            value = unicodedata.normalize("NFKC", g[0]).translate(_WIDE_QUOTES)
            stream.append(value)
            glyphs.extend([g] * len(value))
    if not stream:
        return
    text = fold_quotes("".join(stream), double='""').translate(_PRINT)
    parts = alignment._reference_parts(region, {region.page})
    readings = [[_visible(t.text).translate(_WIDE_QUOTES) for t in part.tokens] for part in parts]
    counts = Counter("".join(words) for words in readings)
    for part, words in zip(parts, readings, strict=True):
        phrase = "".join(words)
        if not phrase or counts[phrase] != 1:
            continue
        if region.category.casefold() != "table" and text != phrase:
            continue
        start = text.find(phrase)
        if start < 0 or text.find(phrase, start + 1) >= 0:
            continue
        end = start + len(phrase)
        if start and _touch(glyphs[start - 1], glyphs[start]):
            continue
        if end < len(text) and _touch(glyphs[end - 1], glyphs[end]):
            continue
        locations = []
        for token, word in zip(part.tokens, words, strict=True):
            chars = glyphs[start : start + len(word)]
            box = _word(chars)
            if not box:
                break
            key = (region.page, region.region_id, part.token_offset + len(locations), token.text)
            locations.append((key, box, {id(ch) for ch in chars}))
            start += len(word)
        else:
            boxes = [b for _, b, _ in locations]
            if _connected(boxes):
                yield from locations
            elif (
                retries is not None
                and region.category.casefold() == "table"
                and _connected(boxes, table_page=page)
            ):
                retries.append(locations)


def make_resolver(regions, glyphs):
    eligible = defaultdict(list)
    for r in regions:
        if (
            _box(r.bbox)
            and not r.uncertain
            and not r.alternatives
            and r.category.casefold() not in alignment._NONTEXT
        ):
            eligible[r.page].append(r)
    positions = {}
    for page, candidates in eligible.items():
        printed = glyphs.get(page, ())
        if not printed or any(not _box(g[1]) or not _box(g[2]) for g in printed):
            continue
        matches, retries = [], []
        for region in candidates:
            hits = list(_anchors(region, printed, retries=retries))
            if hits:
                matches.extend(hits)
            elif region.category.casefold() != "table":
                retries.append(list(_anchors(region, printed, margin=0.001)))
        occupied = {i for _, _, ids in matches for i in ids}
        pending = Counter(i for group in retries for _, _, ids in group for i in ids)
        for group in retries:
            if all(i not in occupied and pending[i] == 1 for _, _, ids in group for i in ids):
                matches.extend(group)
        claims = Counter(i for _, _, ids in matches for i in ids)
        keys = Counter(key[:3] for key, _, _ in matches)
        for key, box, ids in matches:
            if keys[key[:3]] == 1 and all(claims[i] == 1 for i in ids):
                positions[key] = box

    def resolve(page, region_id, token_index, text):
        return positions.get((page, region_id, token_index, text))

    return resolve


def make_field_resolver(regions, glyphs):
    fields = {
        (r.page, r.region_id): r
        for r in regions
        if r.category == "form_field" and _box(r.bbox) and not r.uncertain and not r.alternatives
    }
    eligible = {
        page: printed
        for page in {page for page, _ in fields}
        if (printed := glyphs.get(page)) and all(_box(g[1]) for g in printed)
    }

    def resolve(region):
        if fields.get((region.page, region.region_id)) != region:
            return None
        source = [g for g in eligible.get(region.page, ()) if _interior(g, region.bbox)]
        if not source or "".join(g[0] for g in source) != "".join(region.text.split()):
            return None
        return tuple(((x0 + x1) / 2, (y0 + y1) / 2) for _, (x0, y0, x1, y1), _ in source)

    return resolve
