import re
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise

from carp import empty_checkboxes as controls
from carp import word_alignment as w
from carp.form_markers import MARK, SQUARE
from carp.scoring.pulse.text.tokens import BOX_MARKS, TICKED
from carp.word_boundaries import _write

POLICY = "separate_selection_v2"
_FORMS = {"checkbox", "form_field", "form", "table"}
_GLYPH = r"[☐□▢☑☒][\ufe0e\ufe0f]?"
_EXTRA = re.compile(rf"(?<!\S)(?:{SQUARE}|{_GLYPH})(?!\S)")
_MARK = re.compile(rf"{MARK.pattern}|\([ \t]*\)")
_PRINTED = re.compile(rf"(?<![^\s>])(?:{SQUARE}|{_GLYPH}|\([ \t]*\))(?![^\s<])")
_FORM_PRINTED = re.compile(rf"(?<![^\s>])(?:{_MARK.pattern})(?![^\s<])")
_ATTACHED = re.compile(rf"({SQUARE}|{_GLYPH})(\w[^\s]*)|([\w.,!?-]+)({SQUARE}|{_GLYPH})")
_EDGE = re.compile(r"[^\[\]]*\](\w\S*)|([\w.,!?-]+)\[[^\[\]]*")
_NORMALIZED = re.compile(_MARK.pattern + r"|\[☑[\ufe0e\ufe0f]?\]")


def _locate(region, raw, pattern, indices, refs):
    masked = replace(region, text=pattern.sub("CarpControl", raw), alternatives=())
    tokens = [token.text for part in w._reference_parts(masked, ()) for token in part.tokens]
    marks = []
    offset = 0
    for text in tokens:
        if offset >= len(indices):
            return None
        if text == "CarpControl":
            for stop in range(min(len(indices), offset + 4), offset, -1):
                if _NORMALIZED.fullmatch("".join(refs[k].text for k in indices[offset:stop])):
                    marks.extend(indices[offset:stop])
                    offset = stop
                    break
            else:
                return None
        elif text == refs[indices[offset]].text:
            offset += 1
        else:
            return None
    return marks if offset == len(indices) else None


def _table_slots(region, raw, marks, refs):
    slots = {refs[j].token_index for j in marks}
    neighbors = {}
    capacity = len(_PRINTED.findall(raw))
    for part in w._reference_parts(replace(region, text=raw, alternatives=()), ()):
        for index, token in enumerate(part.tokens, part.token_offset):
            if index not in slots and token.text in BOX_MARKS:
                capacity = 0
            for step in (-1, 1):
                other = index + step
                if (
                    index not in slots
                    and other in slots
                    and part.token_offset <= other < part.token_offset + len(part.tokens)
                ):
                    neighbors[index, step] = token.text
    return slots, neighbors, capacity


def _fields(result, regions, extras, tables):
    readings = {(page, rid): index for page, rid, index in result.selected_readings}
    refs = defaultdict(list)
    for j, ref in enumerate(result.reference_tokens):
        refs[ref.page, ref.region_id].append(j)
    for region in regions:
        key = region.page, region.region_id
        role = region.category.casefold().replace("-", "_")
        if region.uncertain or role not in _FORMS or key not in refs:
            continue
        raw = (region.text, *region.alternatives)[readings.get(key, 0)]
        if controls._LITERAL.search(raw) or "CarpControl" in raw:
            continue
        if role == "checkbox":
            raw = _ATTACHED.sub(r"\1 \2\3 \4", raw)
        pattern = _PRINTED if role == "table" else _FORM_PRINTED
        if not pattern.search(raw) and role != "checkbox":
            if role in {"form_field", "form"} and "[" not in raw and "]" not in raw:
                extras[key] = [result.reference_tokens[j] for j in refs[key]]
            continue
        marks = _locate(region, raw, pattern, refs[key], result.reference_tokens)
        if marks is not None and (marks or role == "checkbox"):
            if role == "table":
                tables[key] = _table_slots(region, raw, marks, result.reference_tokens)
            yield key, (refs[key], marks)


def _adjacent(left, right, geometry):
    if controls._adjacent(left, right, geometry):
        return True
    a, b = left.bbox, right.bbox
    return (
        left.page == right.page
        and left.source_region_id == right.source_region_id
        and a
        and b
        and min(a[2], b[2]) >= max(a[0], b[0])
        and min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])
    )


def _groups(words, geometry):
    for i, word in enumerate(words):
        raw = word.text.strip()
        if re.fullmatch(r"[✓✔√][\ufe0e\ufe0f]?", raw):
            continue
        if _MARK.fullmatch(raw) or _ATTACHED.fullmatch(raw):
            yield range(i, i + 1)
        elif raw == "(" or re.fullmatch(r"\w*\[(?:[xX✓✔✗✘√❌][\ufe0e\ufe0f]?)?", raw):
            for j in range(i + 1, min(len(words), i + 3)):
                if not _adjacent(words[j - 1], words[j], geometry):
                    break
                raw += words[j].text.strip()
                if _MARK.fullmatch(raw) or _ATTACHED.fullmatch(raw):
                    yield range(i, j + 1)
                    break


def _table_mark(indices, key, labels, words, table, count):
    slots, neighbors, capacity = table
    tokens = [t for i in indices for t in labels[i].tokens]
    if any(t.reference_token_index in slots for t in tokens):
        return True
    attached = _ATTACHED.fullmatch("".join(words[i].text.strip() for i in indices))
    if attached:
        value = attached[2] or attached[3]
        linked = {t.reference_token_index for t in tokens if t.operation == "equal"}
        return any(
            text == value and (not linked or index in linked) for (index, _), text in neighbors.items()
        )
    if count <= capacity:
        return True
    for i, step in ((indices.start - 1, 1), (indices.stop, -1)):
        if 0 <= i < len(labels):
            for token in labels[i].tokens:
                if (
                    token.operation == "equal"
                    and (token.reference_page, token.reference_id) == key
                    and (token.reference_token_index, step) in neighbors
                ):
                    return True
    return False


def _native(result, regions, words, fields, tables, geometry):
    by_page = defaultdict(list)
    groups = defaultdict(list)
    for r in regions:
        by_page[r.page].append(r)
    for indices in _groups(words, geometry):
        page = words[indices.start].page
        assignments = result.source_assignments[indices.start : indices.stop]
        if len({a.source_region_index for a in assignments}) > 1:
            continue
        owners = {(page, rid) for i in indices for rid in result.labels[i].reference_ids}
        peers = by_page[page]
        if page in geometry and all(words[i].bbox for i in indices) and any(r.bbox for r in peers):
            boxes = [r for r in peers if r.bbox]
            owners.update((page, controls._owner(words[i].bbox, boxes)) for i in indices)
        elif not owners:
            if len(peers) == 1:
                owners.add((page, peers[0].region_id))
            else:
                for i in (indices.start - 1, indices.stop):
                    if 0 <= i < len(words) and words[i].page == page and result.labels[i].correctness == 1:
                        owners.update((page, rid) for rid in result.labels[i].reference_ids)
        if len(owners) == 1 and next(iter(owners)) in fields:
            groups[next(iter(owners))].append(indices)
    for key, candidates in groups.items():
        for indices in candidates:
            if key in tables and not _table_mark(
                indices, key, result.labels, words, tables[key], len(candidates)
            ):
                continue
            for i in indices:
                yield i, key


def _extra_controls(result, words, regions, geometry, extras):
    if not extras:
        return
    eligible = {page for page, _ in extras} & {
        word.page for word in words if re.search(r"[\[☐□▢☑☒]", word.text)
    }
    if not eligible:
        return
    pages, boxes, members = defaultdict(list), defaultdict(list), defaultdict(list)
    for region in regions:
        pages[region.page].append(region)
        if region.bbox:
            boxes[region.page].append(region)
    for i, word in enumerate(words):
        if word.page not in eligible:
            continue
        peers = pages[word.page]
        if word.bbox and word.page in geometry and boxes[word.page]:
            owner = controls._owner(word.bbox, boxes[word.page])
        elif len(peers) == 1:
            owner = peers[0].region_id
        else:
            continue
        key = word.page, owner
        if key in extras:
            members[key].append(i)
    for key, indices in members.items():
        refs = extras[key]
        units = {words[i].unit_id for i in indices}
        if any(r.operation != "equal" or r.unit_id not in units for r in refs):
            continue
        if len({a.source_region_index for a in result.source_assignments[indices[0] : indices[-1] + 1]}) > 1:
            continue
        text = " ".join(words[i].text.strip() for i in indices)
        label, count = _EXTRA.subn(" ", text)
        if count != 1 or label.split() != [r.text for r in refs]:
            continue
        group = [i for i in indices if any(t.operation == "insert" for t in result.labels[i].tokens)]
        if any(i + 1 != j or not _adjacent(words[i], words[j], geometry) for i, j in pairwise(group)):
            continue
        for i in group:
            yield i, key


def _fragments(result, words, fields, geometry):
    for i, word in enumerate(words):
        raw = word.text.strip()
        if raw not in ("X", "x", "[", "]") or result.labels[i].correctness != 0:
            continue
        if (i and words[i - 1].text.strip() in ("[", "x", "X")) or (
            i + 1 < len(words) and words[i + 1].text.strip() in ("]", "x", "X")
        ):
            continue
        for k in (i + 1, i - 1):
            if not 0 <= k < len(words) or not _adjacent(words[min(i, k)], words[max(i, k)], geometry):
                continue
            if result.source_assignments and (
                result.source_assignments[i].source_region_index
                != result.source_assignments[k].source_region_index
            ):
                continue
            neighbor = result.labels[k]
            if neighbor.correctness != 1 or neighbor.token_count != 1:
                continue
            token = neighbor.tokens[0]
            key = word.page, token.reference_id
            if key not in fields:
                continue
            for j in fields[key][1]:
                ref = result.reference_tokens[j]
                if (
                    ref.token_index == token.reference_token_index + i - k
                    and ref.unit_id in (None, word.unit_id)
                    and (raw not in ("X", "x") or ref.text == TICKED)
                ):
                    yield i, key


def _repair_choices(marked, fields, refs, labels, parents, positions):
    for i, key in marked.items():
        if (
            key not in fields
            or marked.get(i + 1) != key
            or (parents and parents[i].source_region_index != parents[i + 1].source_region_index)
        ):
            continue
        pair = labels[i : i + 2]
        if not all(lab.token_count == 1 and lab.tokens[0].operation in ("replace", "insert") for lab in pair):
            continue
        marks = set(fields[key][1])
        hits = [
            (a - 1, a + 1)
            for a in marks
            if a + 2 in marks
            and a - 1 in fields[key][0]
            and all(
                refs[j].operation == "delete" and refs[j].text == lab.tokens[0].text
                for j, lab in zip((a - 1, a + 1), pair, strict=True)
            )
        ]
        if len(hits) != 1:
            continue
        previous = []
        for lab in pair:
            t = lab.tokens[0]
            if t.operation == "replace":
                old = positions[t.reference_page, t.reference_id, t.reference_token_index]
                ref = refs[old]
                if (
                    old not in fields[key][0]
                    or ref.unit_id != lab.unit_id
                    or ref.continuation_unit_ids
                    or ref.suffix_unit_id
                ):
                    break
                previous.append(old)
        else:
            for old in previous:
                refs[old] = replace(refs[old], operation="delete", unit_id=None, predicted_token_index=None)
            for k, j in enumerate(hits[0], i):
                refs[j] = replace(
                    refs[j], operation="equal", unit_id=labels[k].unit_id, predicted_token_index=0
                )
                _write(labels, k, refs[j], "all_native_tokens_equal")


def _repair_field(indices, refs, labels, members, parents):
    target = [j for j in indices if refs[j].operation != "excluded"]
    if not members or not any(refs[j].operation == "delete" for j in target):
        return
    lo, hi = min(members), max(members)
    if len({p.source_region_index for p in parents[lo : hi + 1]}) > 1:
        return
    active = [i for i in range(lo, hi + 1) if labels[i].reason != "unscored_checkbox"]
    if len(active) != len(target):
        return
    for i, j in zip(active, target, strict=True):
        label, ref = labels[i], refs[j]
        if (
            label.page != ref.page
            or label.token_count != 1
            or label.tokens[0].text != ref.text
            or label.tokens[0].operation not in ("equal", "insert")
            or ref.operation not in ("equal", "delete")
            or ref.unit_id not in (None, label.unit_id)
            or (label.tokens[0].operation == "equal") != (ref.operation == "equal")
        ):
            return
    for i, j in zip(active, target, strict=True):
        if refs[j].operation == "delete":
            refs[j] = replace(refs[j], operation="equal", unit_id=labels[i].unit_id, predicted_token_index=0)
            _write(labels, i, refs[j], "all_native_tokens_equal")


def exclude(result, regions, words, geometry):
    extras, tables = {}, {}
    fields = dict(_fields(result, regions, extras, tables))
    extra_marks = dict(_extra_controls(result, words, regions, geometry, extras))
    if not fields and not extra_marks:
        return result
    refs, labels = list(result.reference_tokens), list(result.labels)
    omitted = {
        (refs[j].page, refs[j].region_id, refs[j].token_index) for _, marks in fields.values() for j in marks
    }
    marked = dict(_native(result, regions, words, fields, tables, geometry))
    marked.update(_fragments(result, words, fields, geometry))
    marked.update(extra_marks)
    for _, marks in fields.values():
        for j in marks:
            ref = refs[j]
            refs[j] = w.ReferenceTokenAlignment(
                ref.region_id, ref.page, ref.token_index, ref.text, "excluded"
            )
    positions = {(r.page, r.region_id, r.token_index): j for j, r in enumerate(refs)}
    shifted = {}
    members = defaultdict(list)
    for i, label in enumerate(labels):
        tokens = []
        raw = words[i].text.strip()
        edge = i in marked and _EDGE.fullmatch(raw)
        whole = i in marked and _ATTACHED.fullmatch(raw)
        attached = edge or whole
        for token in label.tokens:
            key = token.reference_page, token.reference_id, token.reference_token_index
            if attached and (token.text == raw or _EDGE.fullmatch(token.text)):
                value = (edge[1] or edge[2]) if edge else (whole[2] or whole[3])
                token = replace(token, text=value)
                if key in positions and token.operation == "replace" and token.reference_text == value:
                    index = positions[key]
                    if refs[index].unit_id == label.unit_id:
                        refs[index] = replace(refs[index], operation="equal")
                        token = replace(token, operation="equal")
            if (
                i in marked
                and (not attached or token.text in BOX_MARKS)
                and key in positions
                and token.operation == "replace"
                and key not in omitted
            ):
                index = positions[key]
                ref = refs[index]
                if ref.unit_id == label.unit_id and not ref.continuation_unit_ids and not ref.suffix_unit_id:
                    refs[index] = replace(ref, operation="delete", unit_id=None, predicted_token_index=None)
                    continue
            if key in omitted:
                if token.text in BOX_MARKS or (i in marked and not attached):
                    continue
                token = w.TokenAlignment(token.token_index, token.text, "insert")
            if i in marked and token.reference_id is None and (not attached or token.text in BOX_MARKS):
                continue
            if token.token_index != len(tokens):
                shifted[label.unit_id, token.token_index] = len(tokens)
                token = replace(token, token_index=len(tokens))
            tokens.append(token)
        if tuple(tokens) == label.tokens:
            continue
        if not tokens:
            labels[i] = w.WordAlignment(
                label.unit_id, label.page, None, "predicted", "unscored_checkbox", 0, 0, 0, (), ()
            )
            continue
        errors = sum(t.operation in ("replace", "insert") for t in tokens)
        matches = sum(t.operation == "equal" for t in tokens)
        correct = 0 if errors else (1 if matches == len(tokens) else None)
        reason = "token_edit_error" if errors else "all_native_tokens_equal" if correct else label.reason
        labels[i] = replace(
            label,
            tokens=tuple(tokens),
            token_count=len(tokens),
            incorrect_tokens=errors,
            matched_tokens=matches,
            reference_ids=tuple(dict.fromkeys(t.reference_id for t in tokens if t.reference_id is not None)),
            status="spurious" if all(t.operation == "insert" for t in tokens) else "predicted",
            correctness=correct,
            reason=reason,
        )
    for j, ref in enumerate(refs):
        if (ref.unit_id, ref.predicted_token_index) in shifted:
            refs[j] = replace(ref, predicted_token_index=shifted[ref.unit_id, ref.predicted_token_index])
    _repair_choices(marked, fields, refs, labels, result.source_assignments, positions)
    for i, label in enumerate(labels):
        for rid in label.reference_ids:
            members[label.page, rid].append(i)
    for i, key in marked.items():
        members[key].append(i)
    for key, (indices, _) in fields.items():
        if len(regions) == 1 and not geometry:
            members[key] = list(range(len(words)))
        _repair_field(indices, refs, labels, members[key], result.source_assignments)
    counts = dict(result.accounting)
    units = Counter(label.correctness for label in labels)
    predictions = Counter(t.operation for label in labels for t in label.tokens)
    references = Counter(r.operation for r in refs)
    counts.update(
        correct_units=units[1],
        incorrect_units=units[0],
        unknown_units=units[None],
        labeled_units=units[1] + units[0],
        native_normalized_tokens=sum(predictions.values()),
    )
    for prefix, ops in (("prediction", predictions), ("reference", references)):
        counts.update(
            {
                k: ops[k.removeprefix(prefix + "_")]
                for k in counts
                if k.startswith(prefix + "_") and k != "reference_tokens"
            }
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=counts)
