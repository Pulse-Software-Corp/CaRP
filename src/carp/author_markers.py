import re
import unicodedata
from collections import Counter
from dataclasses import replace
from itertools import pairwise

from carp import word_alignment as w
from carp.scoring.pulse.geometry import area, overlap
from carp.word_boundaries import _write

_NAME = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_AUTHOR = re.compile(rf"({_NAME})<sup>([0-9]{{1,3}}(?:,[0-9]{{1,3}})*[*∗]{{0,2}})</sup>([*∗]{{0,2}}†?[,;]?)")
_LETTERED = re.compile(rf"({_NAME})<sup>([a-z](?:,[a-z])*)</sup>([,;]?)")
_AFFILIATION = re.compile(r"<sup>([a-z])</sup>\s+\S")
_GIVEN = re.compile(rf"{_NAME}\.?")


def _byline(region, *, lettered=False):
    if region.uncertain or region.alternatives or region.category.casefold() not in {"paragraph", "text"}:
        return {}
    text = region.text.strip()
    count = text.count("<sup>")
    if count < (1 if lettered else 2):
        return {}
    if lettered:
        text = re.sub(r"(?<!\S)\*\*([^*]+)\*\*(?=<sup>)", r"\1", text)
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2]
    tokens = re.sub(r"</?strong>", "", text).split()
    names = {}
    given = []
    for i, value in enumerate(tokens):
        author = (_LETTERED if lettered else _AUTHOR).fullmatch(value)
        if not author:
            if not _GIVEN.fullmatch(value) or len(given) >= 6:
                return {}
            given.append(value)
            continue
        name, marker, punct = author.groups()
        if (
            not name[0].isupper()
            or not any(c.islower() for c in name)
            or not any(t[0].isupper() for t in given)
            or any(
                not t[0].isupper() and t not in {"and", "de", "di", "van", "von", "la", "da", "del"}
                for t in given
            )
        ):
            return {}
        names[i] = (name, marker, punct)
        given.clear()
        if lettered and len(names) == count:
            break
    if given or len(names) != count:
        return {}
    parts = w._reference_parts(region, ())
    if len(parts) != 1 or len(parts[0].tokens) != len(tokens):
        return {}
    forms = {
        i: (parts[0].tokens[i].text, fields)
        for i, fields in names.items()
        if parts[0].tokens[i].text.startswith(fields[0] + "^" + fields[1].rstrip("*∗"))
    }
    return forms if not lettered or len(forms) == count else {}


def _lettered_rows(regions, pages):
    for i, region in enumerate(regions):
        if region.page not in pages or not w._page_box(region.bbox) or "<sup>" not in region.text:
            continue
        names = _byline(region, lettered=True)
        if not names:
            continue
        letters = {c for _, (_, marker, _) in names.values() for c in marker.split(",")}
        labels = {}
        prior = region.bbox
        for row in regions[i + 1 : i + 1 + len(letters)]:
            match = _AFFILIATION.match(row.text.strip())
            if (
                not match
                or match[1] not in letters
                or match[1] in labels
                or row.page != region.page
                or row.category.casefold() not in {"paragraph", "text"}
                or row.uncertain
                or row.alternatives
                or not w._page_box(row.bbox)
            ):
                break
            left, top, right, bottom = row.bbox
            if (
                top < prior[1]
                or bottom <= prior[3]
                or top - prior[3] > 2 * (bottom - top)
                or left >= region.bbox[2]
                or right <= region.bbox[0]
            ):
                break
            labels[match[1]] = row
            prior = row.bbox
        if labels.keys() == letters:
            yield (region.page, region.region_id), (region, names)
            for letter, row in labels.items():
                yield (row.page, row.region_id), (row, {0: ("^" + letter, ("", letter, ""))})


def _local(indices, region, regions, words, parents, *, leading=False):
    if parents:
        selected = [parents[k] for k in indices]
        if len({p.source_region_index for p in selected}) > 1 or any(p.tied_candidates > 1 for p in selected):
            return False
    for k in indices:
        word = words[k]
        if word.page != region.page or not w._page_box(word.bbox):
            return False
        owners = [
            r
            for r in regions
            if r.page == word.page and r.bbox and overlap(r.bbox, word.bbox) >= 0.5 * area(word.bbox)
        ]
        if not owners and leading and k == indices[0]:
            left, top, right, bottom = word.bbox
            x, y = (left + right) / 2, (top + bottom) / 2
            owners = [
                r
                for r in regions
                if r.page == word.page and r.bbox and r.bbox[0] < x < r.bbox[2] and r.bbox[1] < y < r.bbox[3]
            ]
        if owners != [region]:
            return False
    if leading:
        first, second = (words[k].bbox for k in indices)
        return (
            first[3] < second[3]
            and 0 <= second[0] - first[2] <= second[3] - second[1]
            and first[3] - max(first[1], second[1]) >= 0.5 * (first[3] - first[1])
        )
    return all(w._superscript_neighbors(words[a], words[b]) for a, b in pairwise(indices))


def _matches(value, part, name, marker):
    if marker[0].isdigit():
        return value.replace("∗", "*") == part.replace("∗", "*")
    if name and part.startswith(name):
        if not value.startswith(name):
            return False
        value, part = value[len(name) :], part[len(name) :]
    return (
        "".join(
            unicodedata.normalize("NFKC", c) if unicodedata.decomposition(c).startswith("<super> ") else c
            for c in value
        )
        == part
    )


def _span(i, fields, labels, words):
    name, marker, punct = fields
    target = name + marker + punct
    forms = [(target,)]
    if name:
        forms.append((name, marker + punct))
    if punct:
        forms.extend(((name + marker, punct), (name, marker, punct)))
    for form in forms:
        for start in range(max(0, i + 1 - len(form)), min(i, len(words) - len(form)) + 1):
            indices = range(start, start + len(form))
            if any(
                labels[k].reason != "token_edit_error"
                or labels[k].token_count != 1
                or labels[k].tokens[0].operation != ("replace" if k == i else "insert")
                or not _matches(words[k].text.strip(), part, name, marker)
                for k, part in zip(indices, form, strict=True)
            ):
                continue
            yield indices


def recover(result, regions, words, pages):
    bylines = {
        (r.page, r.region_id): (r, names)
        for r in regions
        if r.page in pages and w._page_box(r.bbox) and (names := _byline(r))
    }
    bylines.update(_lettered_rows(regions, pages))
    if not bylines:
        return result
    labels, refs = list(result.labels), list(result.reference_tokens)
    positions = {word.unit_id: i for i, word in enumerate(words)}
    counts = Counter(result.accounting)
    for j, ref in enumerate(refs):
        key = (ref.page, ref.region_id)
        if (
            key not in bylines
            or ref.operation != "replace"
            or ref.predicted_token_index != 0
            or ref.continuation_unit_ids
            or ref.suffix_unit_id
        ):
            continue
        region, names = bylines[key]
        form = names.get(ref.token_index)
        if not form or form[0] != ref.text:
            continue
        i = positions[ref.unit_id]
        token = labels[i].tokens[0]
        if (token.reference_page, token.reference_id, token.reference_token_index, token.reference_text) != (
            ref.page,
            ref.region_id,
            ref.token_index,
            ref.text,
        ):
            continue
        fields = form[1]
        spans = list(_span(i, fields, labels, words))
        if len(spans) != 1:
            continue
        indices = spans[0]
        name, marker, _ = fields
        leading = not name
        if leading:
            if (
                i + 1 >= len(labels)
                or labels[i + 1].reason != "all_native_tokens_equal"
                or labels[i + 1].token_count != 1
            ):
                continue
            neighbor = labels[i + 1].tokens[0]
            if (neighbor.reference_id, neighbor.reference_token_index) != (ref.region_id, 1):
                continue
        check = range(i, i + 2) if leading else indices
        if not _local(check, region, regions, words, result.source_assignments, leading=leading):
            continue
        if (
            marker[0].isalpha()
            and len(indices) > 1
            and words[indices[0]].text.strip() == name
            and words[indices[1]].bbox[3] >= words[indices[0]].bbox[3]
        ):
            continue
        refs[j] = replace(
            ref,
            operation="equal",
            unit_id=words[indices[0]].unit_id,
            continuation_unit_ids=tuple(words[k].unit_id for k in indices[1:]),
            superscript_text="".join(fields),
        )
        for k in indices:
            _write(labels, k, refs[j], "exact_superscript")
        n = len(indices)
        counts.update(
            correct_units=n,
            incorrect_units=-n,
            prediction_equal=n,
            prediction_insert=1 - n,
            prediction_replace=-1,
            reference_equal=1,
            reference_replace=-1,
        )
    return replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=dict(counts))
