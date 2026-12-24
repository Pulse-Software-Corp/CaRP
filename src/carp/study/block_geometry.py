import math
import unicodedata
from collections import Counter
from itertools import combinations, pairwise

EXCLUDED_CATEGORIES = {"Figure", "Picture", "Image", "Chart", "Formula", "Equation"}
NON_TEXT = frozenset(category.casefold() for category in EXCLUDED_CATEGORIES)
_PRINTED_GROUP_ROLES = {
    "title",
    "section_header",
    "paragraph",
    "list_item",
    "form_field",
    "page_header",
    "page_footer",
    "footnote",
}


def overlap(a, b):
    if a is None or b is None:
        return 0.0, 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    aa, bb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (aa + bb - intersection), intersection / min(aa, bb)


def _alternatives(reference):
    region = reference.get("source_region") or {}
    options = region.get("alternatives", reference.get("alternatives", []))
    if not isinstance(options, list) or any(not isinstance(raw, str) for raw in options):
        raise ValueError("Region alternatives must be a list of full reading strings.")
    return options


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _bounds(boxes):
    return tuple(
        fn(values) for fn, values in zip((min, min, max, max), zip(*boxes, strict=True), strict=True)
    )


def _union_area(boxes):
    area = 0.0
    for left, right in pairwise(sorted({x for box in boxes for x in box[::2]})):
        bottom = -math.inf
        for y0, y1 in sorted((b, d) for a, b, c, d in boxes if a <= left and c >= right):
            area += (right - left) * max(0, y1 - max(y0, bottom))
            bottom = max(bottom, y1)
    return area


def _unique_peer(row):
    hits = [k for k, (iou, _) in enumerate(row) if iou >= 0.5]
    return hits[0] if len(hits) == 1 else None


def _inside(box, outer):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def _field_anchor(glyphs, field, text):
    def letters(value):
        return Counter(c for c in unicodedata.normalize("NFKC", value) if c.isalnum())

    chars = [(c, ink, font) for c, ink, font in glyphs if _inside(ink, field)]
    key = letters(text)
    if not key or letters("".join(c for c, _, _ in chars)) != key:
        return None
    ink = [box for _, box, _ in chars]
    fonts = [box for _, _, box in chars]
    return ink, _bounds(ink), _bounds(fonts)


def _claimed_references(output):
    return {
        j
        for row in output
        if row["reference_index"] is not None
        for j in row.get("reference_indices", [row["reference_index"]])
    }


def _page_box(box):
    return (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _enclosed_label(glyphs, box, target, text):
    printed = []
    overprints = 0
    for char, ink, font in glyphs:
        inside = _inside(ink, target)
        if inside != _inside(ink, box):
            return None
        if not inside:
            continue
        if any(c == char and overlap(ink, other)[0] > 0.98 for c, other, _ in printed):
            overprints += 1
        else:
            printed.append((char, ink, font))
    anchor = _field_anchor(printed, target, text)
    if anchor is None:
        return None
    ink, ink_box, font_box = anchor
    iou = max(overlap(target, bounds)[0] for bounds in (ink_box, font_box))
    if iou < 0.5:
        return None
    return dict(
        label_iou=iou,
        ink_box=list(ink_box),
        font_box=list(font_box),
        glyph_count=len(ink),
        overprints=overprints,
    )


def _single_box(prediction, *, visual=False):
    support = prediction.get("support")
    if (
        prediction.get("source_multipart")
        or "item_boxes" in prediction
        or (isinstance(support, dict) and support.get("source") == "item_parts")
    ):
        return False
    source = prediction.get("source_item") or {}
    bounds = source.get("bbox") if isinstance(source, dict) else None
    if isinstance(bounds, list) and any(isinstance(b, dict) for b in bounds):
        if len(bounds) != 1:
            return False
        bounds = bounds[0]
    if visual:
        kinds = [prediction.get("category"), prediction.get("source_category")]
        if isinstance(source, dict):
            kinds.extend((source.get("category"), source.get("block_type")))
        if isinstance(bounds, dict):
            kinds.append(bounds.get("label"))
        return all(str(k).casefold() in {"figure", "image", "picture"} for k in kinds if k)
    return True


def _split_geometry(boxes, target, others):
    clipped = []
    for a, b, c, d in boxes:
        clip = max(a, target[0]), max(b, target[1]), min(c, target[2]), min(d, target[3])
        if _area(clip) < 0.8 * _area((a, b, c, d)):
            return None
        clipped.append(clip)
    if any(overlap(a, b)[1] > 0.2 for a, b in combinations(boxes, 2)):
        return None
    for a, b in pairwise(boxes):
        for axis in (0, 1):
            gap = max(a[axis], b[axis]) - min(a[axis + 2], b[axis + 2])
            if gap > 2 * max(a[axis + 2] - a[axis], b[axis + 2] - b[axis]):
                return None
    envelope = _bounds(boxes)
    iou = overlap(envelope, target)[0]
    if iou < 0.5 or any(overlap(envelope, other)[1] > 0.2 for other in others):
        return None
    coverage = _union_area(clipped) / _area(target)
    return (iou, coverage) if coverage >= 0.3 else None
