import re
from collections import Counter, defaultdict
from dataclasses import replace

from bs4 import BeautifulSoup

from carp import word_alignment as w
from carp.study import word_positions as pdf
from carp.word_boundaries import _write


def _header(region):
    soup = BeautifulSoup(region.text, "html.parser")
    try:
        if len(soup.find_all("table")) != 1 or soup.find("caption"):
            return []
        rows, suffixes, order = [], [], []
        for row in soup.find_all("tr"):
            if not row.find("th") or row.find("td"):
                break
            if "^" in row.get_text():
                return []
            suffixes.extend(tag.get_text() for tag in row.find_all("sup"))
            order.extend(len(rows) for cell in row.find_all("th") if cell.get_text(strip=True))
            rows.append(str(row))
        if not rows:
            return []
        prefix = replace(region, text="<table>" + "".join(rows) + "</table>")
        parts = w._reference_parts(prefix, {region.page})
        marked = [t.text for part in parts for t in part.tokens if "^" in t.text]
        if any(not re.fullmatch(r"[^^]+\^[A-Za-z]", text) for text in marked):
            return []
        if suffixes != [text[-1] for text in marked]:
            return []
        return list(zip(order, parts, strict=True)) if len(order) == len(parts) else []
    finally:
        soup.decompose()


def positions(region, glyphs):
    if (
        region.category.casefold() != "table"
        or not pdf._box(region.bbox)
        or region.uncertain
        or region.alternatives
        or not glyphs
        or any(
            not isinstance(g, (tuple, list))
            or len(g) != 3
            or not isinstance(g[0], str)
            or not pdf._box(g[1])
            or not pdf._box(g[2])
            for g in glyphs
        )
    ):
        return {}
    parts = _header(region)
    if len(parts) < 2:
        return {}
    page = [g for g in glyphs if pdf._interior(g, region.bbox)]
    text = "".join(pdf._visible(g[0]) for g in page)
    prefix = "".join(pdf._visible(t.text).replace("^", "") for _, part in parts for t in part.tokens)
    if not prefix or not text.startswith(prefix) or text.find(prefix, 1) >= 0:
        return {}
    expanded = [g for g in page for _ in pdf._visible(g[0])]
    result = {}
    offset = 0
    row_top, row_right = {}, {}
    for row, part in parts:
        boxes = []
        if offset and pdf._touch(expanded[offset - 1], expanded[offset]):
            return {}
        for token in part.tokens:
            visible = token.text.replace("^", "")
            length = len(pdf._visible(visible))
            chars = expanded[offset : offset + length]
            offset += length
            box = pdf._word(chars) if chars else None
            if not box:
                return {}
            if token.text != visible:
                a, b = chars[-2][2], chars[-1][2]
                height = pdf._height(a)
                if not (0.4 * height <= pdf._height(b) <= 0.85 * height and b[3] < a[3] - 0.15 * height):
                    return {}
            boxes.append(box)
            result[len(result)] = box, visible
        left, top, right, _ = pdf._bounds(boxes)
        if left < row_right.get(row, 0):
            return {}
        row_right[row] = right
        row_top[row] = min(row_top.get(row, 1), top)
        if not pdf._connected(boxes):
            return {}
    if list(row_top.values()) != sorted(set(row_top.values())):
        return {}
    if offset < len(expanded) and pdf._touch(expanded[offset - 1], expanded[offset]):
        return {}
    return result


def _closed(pairs, labels, refs, visible):
    by_id = {labels[i].unit_id: i for i in pairs}
    inverse = {j: i for i, j in pairs.items()}
    valid = set()
    for i, j in pairs.items():
        label, target = labels[i], refs[j]
        if (
            label.correctness is None
            or label.token_count != 1
            or label.reason not in {"all_native_tokens_equal", "token_edit_error"}
            or target.operation not in {"equal", "replace", "delete"}
            or target.suffix_unit_id
            or target.continuation_unit_ids
            or target.superscript_text
        ):
            continue
        token = label.tokens[0]
        if token.operation not in {"insert", "replace", "equal"}:
            continue
        if token.operation != "insert":
            prev = token.reference_token_index
            if (
                token.reference_id != target.region_id
                or token.reference_page != target.page
                or prev not in refs
                or refs[prev].unit_id != label.unit_id
                or refs[prev].operation != token.operation
            ):
                continue
        if token.text != visible[j] and not (
            target.text != visible[j]
            and token.text.casefold() == visible[j].casefold()
            and label.correctness == 0
        ):
            continue
        valid.add(i)
    while True:
        remove = set()
        for i in valid:
            target = refs[pairs[i]]
            token = labels[i].tokens[0]
            if target.unit_id is not None and by_id.get(target.unit_id) not in valid:
                remove.add(i)
            if token.operation != "insert" and inverse.get(token.reference_token_index) not in valid:
                remove.add(i)
        if not remove:
            return valid
        valid -= remove


def recover(result, regions, words, pages, printed):
    if not printed or not pages:
        return result
    by_region = defaultdict(list)
    for j, ref in enumerate(result.reference_tokens):
        by_region[ref.page, ref.region_id].append(j)
    refs, labels = list(result.reference_tokens), list(result.labels)
    counts = Counter(result.accounting)
    spatial = set(result.spatial_unit_ids)
    for region in regions:
        page = region.page
        if page not in pages or region.category.casefold() != "table" or "<th" not in region.text.lower():
            continue
        indices = by_region[page, region.region_id]
        if all(refs[j].operation == "equal" for j in indices):
            continue
        proof = positions(region, printed.get(page))
        if not proof or len(indices) < len(proof):
            continue
        header = {k: refs[indices[k]] for k in proof}
        if any(t.token_index != k or t.text.replace("^", "") != proof[k][1] for k, t in header.items()):
            continue
        if any(
            other is not region
            and other.page == page
            and (not pdf._box(other.bbox) or any(w.overlap(box, other.bbox) for box, _ in proof.values()))
            for other in regions
        ):
            continue

        def resolve(_page, _rid, k, _text, proof=proof):
            return proof[k][0]

        pairs = w._spatial_pairs(words, header, {page}, resolve)
        visible = {k: text for k, (_, text) in proof.items()}
        for i in _closed(pairs, labels, header, visible):
            k = pairs[i]
            label, target = labels[i], header[k]
            token = label.tokens[0]
            equal = token.text == visible[k]
            if target.unit_id == label.unit_id and label.correctness == int(equal):
                continue
            op = "equal" if equal else "replace"
            raised = equal and visible[k] != target.text
            ref = refs[indices[k]] = replace(
                target,
                operation=op,
                unit_id=label.unit_id,
                predicted_token_index=0,
                superscript_text=visible[k] if raised else None,
            )
            reason = (
                "exact_superscript" if raised else "all_native_tokens_equal" if equal else "token_edit_error"
            )
            _write(labels, i, ref, reason)
            spatial.add(label.unit_id)
            gain = int(equal) - label.correctness
            counts.update(correct_units=gain, incorrect_units=-gain)
            counts["prediction_" + token.operation] -= 1
            counts["prediction_" + op] += 1
            counts["reference_" + target.operation] -= 1
            counts["reference_" + op] += 1
    return replace(
        result,
        labels=tuple(labels),
        reference_tokens=tuple(refs),
        accounting=dict(counts),
        spatial_unit_ids=tuple(label.unit_id for label in labels if label.unit_id in spatial),
    )
