import html
import math
import re
import unicodedata
from collections import Counter
from itertools import chain, combinations, pairwise, product

from bs4 import BeautifulSoup
from rapidfuzz.distance import Levenshtein

from carp import form_markers
from carp.footnotes import marker_positions, normalize_markers
from carp.placeholders import visible_arguments
from carp.prose_dashes import LITERAL_MARKUP, PLAIN_FRACTION, fold_dashes, fold_dots
from carp.scoring.pulse.text.cells import element_parts
from carp.scoring.pulse.text.clean import text as clean_text
from carp.scoring.pulse.text.tokens import EMPTY, TICKED
from carp.study import (
    anchored_splits,
    block_spacing,
    block_wraps,
    caption_tails,
    checkbox_groups,
    code_rows,
    distinct_blocks,
    figure_labels,
    footer_markers,
    form_blanks,
    form_options,
    framed_text,
    isolated_groups,
    isolated_pairs,
    list_rows,
    native_geometry,
    nested_blocks,
    ordered_regions,
    overlap_lines,
    overlapping_rows,
    panel_captions,
    panel_fragments,
    pdf_scale,
    printed_fields,
    printed_margins,
    printed_pairs,
    printed_splits,
    printed_words,
    scan_anchors,
    scan_rows,
    short_headings,
    signature_groups,
    spaced_rows,
    spatial_blocks,
    stacked_pairs,
    stacked_tables,
    table_parts,
    visual_neighbors,
    word_groups,
)
from carp.study.annotations import annotation_elements
from carp.study.block_geometry import (
    _PRINTED_GROUP_ROLES,
    NON_TEXT,
    _alternatives,
    _area,
    _bounds,
    _claimed_references,
    _enclosed_label,
    _field_anchor,
    _inside,
    _page_box,
    _single_box,
    _split_geometry,
    _union_area,
    _unique_peer,
    overlap,
)
from carp.study.block_geometry import (
    EXCLUDED_CATEGORIES as EXCLUDED_CATEGORIES,
)
from carp.study.table_rows import TABLE_TAGS, cell_text, multiline_reading, side_by_side_reading
from carp.study.visible_links import visible_links
from carp.table_markers import cell_markup

_HEADING_TYPES = {"title", "section-header", "sectionheader", "heading"}
_HEADING_PREFIX = re.compile(r" {0,3}(#{1,6})(?:[ \t]+|(?=\r?\n))")
BLOCK_POLICY = "ordered_regions_v26"
PARAGRAPH_BOUNDARY_POLICY = "paragraph_boundaries_v25"
VERIFIED_NEIGHBORS_POLICY = "verified_neighbors_v24"
FORM_LABELS_POLICY = "form_labels_v23"
FORM_GROUPS_POLICY = "form_groups_v22"
VERIFIED_ROWS_POLICY = "verified_rows_v21"
ISOLATED_PAIR_POLICY = "isolated_pairs_v20"
SPATIAL_BLOCK_POLICY = "spatial_blocks_v19"
FORM_CONTROLS_POLICY = "form_controls_v18"
LOCAL_BLOCK_POLICY = "local_blocks_v17"
BLOCK_SPACING_POLICY = "block_spacing_v16"
TABLE_ROW_POLICY = "table_rows_v15"
TABLE_ROWS_POLICY = TABLE_ROW_POLICY
WORD_GROUP_POLICY = "word_groups_v14"
WORD_SPLIT_POLICY = "word_splits_v13"
EVIDENCE_POLICY = "block_evidence_v12"
PRINTED_POLICY = "printed_groups_v11"
ICON_POLICY = "inline_icons_v10"
CAPTION_POLICY = "caption_lines_v9"
ENCLOSED_FORM_POLICY = "form_labels_v8"
FORM_POLICY = "form_labels_v7"
PADDING_POLICY = "word_padding_v6"
OVERLAP_POLICY = "overlap_aware_v5"
SUPPORTED_POLICY = "supported_boxes_v4"
GROUP_POLICY = "bidirectional_groups_v3"
SPLIT_POLICY = "consecutive_splits_v2"
LEGACY_POLICY = "reciprocal_v1"


def _marker_positions(reference):
    if reference is None:
        return ()
    raw = reference.get("source_region") or {}
    text = raw.get("text", reference.get("content")) or ""
    category = raw.get("category") or reference.get("source_category") or reference.get("category", "")
    return marker_positions(text, category)


_FRACTION = re.compile(
    r"(?<![\\$])\$\s*(\d*)\s*\\[dt]?frac\s*"
    r"(?:\{\s*(\d+)\s*\}\s*\{\s*([1-9]\d*)\s*\}|(\d)\s*([1-9]))\s*\$(?![\d$])"
)
_SMALL_CAPS = re.compile(r"<sc>([^<>]+)</sc>", re.I)


def _fraction(match):
    whole, top, bottom, a, b = match.groups()
    prefix = whole + " " if whole else ""
    if match.start() and match.string[match.start() - 1].isdecimal():
        prefix = " " + prefix
    return f"{prefix}{top or a}/{bottom or b}"


def _literal(element):
    category = (element.get("source_category") or "").casefold().replace("_", "-")
    content = element.get("content") or ""
    return (
        element.get("_literal_dashes")
        or nested_blocks._role(element) not in nested_blocks._PROSE
        or category in {"code", "formula", "math", "equation", "table"}
        or TABLE_TAGS.search(content)
        or LITERAL_MARKUP.search(_FRACTION.sub(_fraction, content) if "frac" in content else content)
    )


_STRAIGHT_QUOTATION = re.compile(r"(?<![\w'])''([^\W\d_]\w*(?:[ \t]+\w+)*[.,!?]?)''(?![\w'])")


def _form_text(references, prediction):
    content = prediction.get("content") or ""
    if "[___" not in content or _literal(prediction) or any(map(_literal, references)):
        return prediction
    fields = [
        normalized(r)
        for r in references
        if r.get("source_category") == "form_field" and not re.search(r"\[|_{2,}", r.get("content") or "")
    ]
    if not fields:
        return prediction
    headings = {normalized(r) for r in references if r.get("source_category") == "section_header"}
    lines = content.splitlines(keepends=True)
    changed = False
    for i, line in enumerate(lines):
        if prefix := _HEADING_PREFIX.match(line):
            rest = line[prefix.end() :]
            if len(prefix[1]) > 1 and clean_text(rest).strip() in headings:
                lines[i] = rest
            continue
        label, sep, response = line.partition(":")
        if not sep or response.count("[") != 1 or not form_blanks.BLANK.search(response):
            continue
        key = clean_text(label).strip()
        matches = [f for f in fields if f == key or f.startswith((key + " ", key + ". "))]
        if key and len(matches) == 1:
            fields.remove(matches[0])
            lines[i] = label + sep + form_blanks.BLANK.sub("", response)
            changed = True
    if fields and not any(r.get("_literal_fields") for r in references):
        changed |= form_blanks.project(lines, fields)
    return dict(prediction, content="".join(lines)) if changed else prediction


def _form_parts(reference, parts):
    if len(parts) == 1:
        return [_form_text([reference], parts[0])]
    if reference.get("source_category") != "form_field":
        return parts
    raw = " ".join(p.get("content") or "" for p in parts)
    if "[___" not in raw or raw.count("[") != 1 or any(map(_literal, parts)):
        return parts
    combined = dict(parts[0], content=raw)
    if _form_text([reference], combined) is combined:
        return parts
    return [dict(p, content=form_blanks.BLANK.sub("", p.get("content") or "")) for p in parts]


def normalized(element, *, reference=None):
    if reference is not None and reference is not element:
        element = _form_text([reference], element)
        if _literal(reference):
            element = dict(element, _literal_dashes=True)
    return _normalized(element, _marker_positions(reference))


def _normalized(element, positions):
    if not positions:
        return _clean(element)
    content = element.get("content") or ""
    token = next((chr(i) for i in range(0xE020, 0xF900) if chr(i) not in content), None)
    if token is None:
        return _clean(element)
    guarded = normalize_markers(content, marker=token, positions=positions)
    return _clean(dict(element, content=guarded)).replace(token, "*")


def _heading_lines(element, content):
    if "#" not in content or "\n" not in content:
        return content
    category = (element.get("category") or "Text").casefold().replace("_", "-")
    source = (element.get("source_category") or "").casefold().replace("_", "-")
    if category == "text":
        category = source
    if category not in _HEADING_TYPES or source == "code" or re.search(r"`|<(?:code|pre)\b", content, re.I):
        return content
    lines = content.splitlines(keepends=True)
    first = leading = True
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        prefix = _HEADING_PREFIX.match(line)
        if not prefix:
            if element.get("_leading_headings_only"):
                break
            first = leading = False
            continue
        if first:
            first = False
            continue
        rest = line[prefix.end() :]
        if not rest.strip().strip("#"):
            break
        if leading or len(prefix[1]) > 1:
            lines[i] = rest
    return "".join(lines)


def _clean(element):
    if element.get("category") in EXCLUDED_CATEGORIES:
        return ""
    content = element.get("content") or ""
    if (
        not element.get("_literal_arguments")
        and "&lt;" in content
        and element.get("category") != "Table"
        and not TABLE_TAGS.search(content)
    ):
        content = visible_arguments(content)
    if (
        not element.get("_literal_links")
        and element.get("category") != "Code"
        and element.get("source_category") != "code"
    ):
        prose = (
            not element.get("_legacy_markup")
            and nested_blocks._role(element) in nested_blocks._PROSE
            and (element.get("source_category") or "").casefold()
            not in {"math", "formula", "equation", "code"}
        )
        content = visible_links(_heading_lines(element, content), prose=prose)
        if prose and element.get("source_category") == "form_field" and "*" in content:
            content = "\n".join(cell_markup(line) for line in content.split("\n"))
    if element.get("category") == "Table" or TABLE_TAGS.search(content):
        captions, tables, rest = element_parts(content)
        values = [clean_text(html.unescape(caption), "Caption") for caption in captions]
        for table in tables:
            soup = BeautifulSoup(table, "html.parser")
            for cell in soup.find_all(["td", "th"]):
                if cell.find_parent(["td", "th"]) is None:
                    values.append(cell_text(cell, legacy=element.get("_legacy_markup", False)))
            soup.decompose()
        if rest:
            values.append(clean_text(html.unescape(rest)))
        return " ".join(" ".join(values).split())
    category = "Code" if element.get("source_category") == "code" else element.get("category", "Text")
    if ("frac" in content or "<sc>" in content.lower()) and not _literal(element):
        content = _FRACTION.sub(_fraction, content)
        content = PLAIN_FRACTION.sub(r"\1 \2/\3", content)
        content = _SMALL_CAPS.sub(lambda m: m[1].upper(), content)
    if "''" in content and not _literal(element):
        content = _STRAIGHT_QUOTATION.sub(r'"\1"', content)
    if "·" in content and not _literal(element):
        content = fold_dots(content)
    cleaned = clean_text(content, category).strip()
    if "--" in cleaned and not _literal(element):
        return fold_dashes(cleaned)
    return cleaned


def rectangle(element):
    value = element.get("bbox")
    if (
        not isinstance(value, list)
        or len(value) != 8
        or any(not isinstance(x, (float, int)) or not math.isfinite(x) for x in value)
    ):
        return None
    xs, ys = value[::2], value[1::2]
    a, b, c, d = min(xs), min(ys), max(xs), max(ys)
    if (
        c <= a
        or d <= b
        or any(min(abs(x - a), abs(x - c)) > 1e-8 for x in xs)
        or any(min(abs(y - b), abs(y - d)) > 1e-8 for y in ys)
    ):
        return None
    return a, b, c, d


def reading_element(reference, index):
    if index == 0:
        return reference
    if type(index) is not int or index < 1:
        raise ValueError("Invalid reference reading index.")
    text = _alternatives(reference)[index - 1]
    source = reference.get("source_region")
    if source is None:
        return dict(reference, content=text)
    region = dict(source, text=text)
    region.pop("alternatives", None)
    result = annotation_elements({"regions": [region]}, reference["page"])[0]
    for flag in (
        "_literal_links",
        "_leading_headings_only",
        "_literal_dashes",
        "_literal_boxes",
        "_literal_arguments",
        "_legacy_markup",
        "_literal_fields",
        "_legacy_selections",
    ):
        if reference.get(flag):
            result[flag] = True
    return result


def comparison_reference(reference, predictions):
    if not _literal(reference) and any(_literal(p) for p in predictions):
        return dict(reference, _literal_dashes=True)
    return reference


_EMPTY_CONTROL = re.compile(r"\[[ \t]{0,3}\]|[☐□▢]")
_ROUND_CONTROL = re.compile(r"(?<!\S)(?:\( *[xX•●⊙]? *\)|[○◯◉●⊙])(?!\S)")


def _standalone_boxes(element):
    raw = element.get("content") or ""
    marker = "\ue020"
    if marker in raw or not _EMPTY_CONTROL.search(raw):
        return 0
    guarded = dict(element, content=_EMPTY_CONTROL.sub(marker, raw))
    return normalized(guarded).split().count(marker)


def _empty_form_controls(references, predictions, target, text):
    if EMPTY not in target or TICKED in target or TICKED in text:
        return False
    if _ROUND_CONTROL.search(target) or _ROUND_CONTROL.search(text):
        return False
    for part in chain(references, predictions):
        if (
            part.get("_literal_boxes")
            or part.get("selected")
            or any(mark.get("selected") for mark in part.get("selection_marks") or ())
        ):
            return False
    if any(map(_literal, chain(references, predictions))):
        return (
            len(references) == 1
            and references[0].get("source_category") == "form_field"
            and not references[0].get("_literal_fields")
            and not _literal(dict(references[0], _literal_dashes=False))
            and _standalone_boxes(references[0]) == target.count(EMPTY) >= 2
            and EMPTY not in text
            and bool(predictions)
            and not any(map(_literal, predictions[:-1]))
            and form_options.matches(predictions[-1], target)
        )
    count = 0
    for ref in references:
        if boxes := _standalone_boxes(ref):
            if ref.get("source_category") not in {"form_field", "checkbox"} or not any(
                c.isalnum() for c in normalized(ref)
            ):
                return False
            count += boxes
    return count == target.count(EMPTY) and (
        EMPTY not in text or text.count(EMPTY) == sum(map(_standalone_boxes, predictions))
    )


_SCORED_MARK = re.compile(
    r"(?<!\S)(?:\[ *(?:[✗✘☑❌](?: *[\ufe0e\ufe0f])?)? *\]|[☐☑▫✗✘](?: *[\ufe0e\ufe0f])?)(?!\S)"
)
_LONG_BLANK = re.compile(r"\[[ \t]{4,}\]")
_FORM_ROLES = {"form_field", "form", "checkbox"}
_TICK_HEADING = re.compile(
    r"<(?:th\b[^>]*|td\b[^>]*\bcolspan\s*=\s*['\"]?[2-9][^>]*)>\s*([√✓✔])\s*</t[hd]>", re.I
)


def _literal_ticks(raw):
    headings = {match.start(1) for match in _TICK_HEADING.finditer(raw)}
    return [mark.start() in headings for mark in form_markers.MARK.finditer(raw)]


def _control_marks(element):
    raw = element.get("content") or ""
    selected = element.get("selected")
    if not form_markers.MARK.search(raw):
        flags = [m.get("selected") for m in element.get("selection_marks") or ()]
        if any(type(flag) is bool for flag in flags) and all(
            flag is None or type(flag) is bool for flag in flags
        ):
            return flags
        return [selected] if type(selected) is bool else []
    markers = "\ue020", "\ue021"
    if any(marker in raw for marker in markers) or LITERAL_MARKUP.search(raw):
        return None
    guarded, count = form_markers.MARK.subn(lambda m: markers[bool(form_markers.CHECKED.search(m[0]))], raw)
    tokens = normalized(dict(element, content=guarded)).split()
    states = [word == markers[1] for word in tokens if word in markers]
    if len(states) != count:
        return None
    return [state for state, keep in zip(states, _literal_ticks(raw), strict=True) if not keep]


_LABEL_WORD = r"[^\W\d_][^\W_]+[.,!?]?"
_LABEL_BOX = rf"(?:{form_markers.SQUARE}|[☐□▢☑☒](?: *[\ufe0e\ufe0f])?|\[ *☑ *(?:[\ufe0e\ufe0f] *)?\])"
_ATTACHED_BOX = re.compile(rf"(?<!\S)(?:({_LABEL_BOX})({_LABEL_WORD})|({_LABEL_WORD})({_LABEL_BOX}))(?!\S)")


def _separate_boxes(text):
    return _ATTACHED_BOX.sub(lambda m: " ".join(filter(None, m.groups())), text)


def _attached_marks(element, other, roles):
    raw = element.get("content") or ""
    if (
        not roles <= _FORM_ROLES
        or nested_blocks._role(element) == "table"
        or TABLE_TAGS.search(raw)
        or re.search(r"[=+*/^\\$]", raw)
    ):
        return None
    separated = _separate_boxes(raw)
    if separated == raw:
        return None
    anchors = [p for p in other if form_markers.MARK.search(p.get("content") or "") and _control_marks(p)]
    if roles != {"checkbox"} and not anchors:
        return None
    for label in re.findall(r"(?<!\S)(\w+)\[[xX]\](?!\S)", raw):
        if not any(label in normalized(p).split() for p in anchors):
            return None
    return _control_marks(dict(element, content=separated))


_ESCAPED_BOX = re.compile(rf"(?<![^\s>])\\({form_markers.SQUARE})(?![^\s<])")


def _control_markup(raw):
    spans = raw.split("`")
    if len(spans) % 2 == 0 or any(form_markers.MARK.search(span) for span in spans[1::2]):
        return raw
    raw = _ESCAPED_BOX.sub(r"\1", "".join(spans))
    return re.sub(r"\\\[(?:\\_){3,}\\?\]", "[___]", raw)


def _without_controls(text, elements):
    if "\\" in text and any(_ESCAPED_BOX.search(e.get("content") or "") for e in elements):
        text = re.sub(r"(?<!\S)\\ *(?=[☐☑](?!\S))", "", text)
    if re.search(r"\[|[\ufe0e\ufe0f]", text) and all(
        nested_blocks._role(e) != "table" and not TABLE_TAGS.search(e.get("content") or "") for e in elements
    ):
        text = _separate_boxes(text)
    blanks = sum(len(_LONG_BLANK.findall(e.get("content") or "")) for e in elements)
    literal = not blanks or text.count("[ ]") != blanks
    headings = [keep for e in elements for keep in _literal_ticks(e.get("content") or "")]
    if any(headings):
        marks = [m for m in _SCORED_MARK.finditer(text) if not (literal and m[0] == "[ ]")]
        if len(marks) != len(headings):
            return text
        protected = {m.start() for m, keep in zip(marks, headings, strict=True) if keep}
    else:
        protected = set()
    value = _SCORED_MARK.sub(
        lambda m: m[0] if m.start() in protected or (literal and m[0] == "[ ]") else "", text
    )
    return " ".join(value.split())


def control_only(element):
    return bool(_control_marks(element)) and not _without_controls(normalized(element), [element])


def _bare_x(references, predictions, sides):
    if len(references) != 1 or len(predictions) != 1 or len(sides[0]) != 1 or sides[1]:
        return None
    if references[0].get("source_category") not in _FORM_ROLES:
        return None
    left = normalized(references[0]).split()
    right = normalized(predictions[0]).split()
    if len(left) < 2 or len(left) != len(right):
        return None
    positions = [i for i, token in enumerate(left) if token in {EMPTY, TICKED}]
    if len(positions) != 1:
        return None
    i = positions[0]
    if right[i] in {"x", "X"} and left[:i] == right[:i] and left[i + 1 :] == right[i + 1 :]:
        return i
    return None


def _control_reading(references, predictions):
    if not references or not predictions or any(r.get("_legacy_selections") for r in references):
        return None
    roles = {r.get("source_category") for r in references}
    if not roles.intersection(_FORM_ROLES | {"table"}):
        return None
    sides = [], []
    for elements, states in zip((references, predictions), sides, strict=True):
        for e in elements:
            raw = e.get("content") or ""
            role = e.get("source_category")
            if elements is predictions and sides[0] and LITERAL_MARKUP.search(raw):
                raw = _control_markup(raw)
                e = dict(e, content=raw)
            if (
                role in {"code", "formula", "math", "equation"}
                or nested_blocks._role(e) not in nested_blocks._PROSE | {"table"}
                or LITERAL_MARKUP.search(raw)
                or (re.search(r"[(&○◯◉●⊙]", raw) and _ROUND_CONTROL.search(normalized(e)))
            ):
                return None
            if (
                elements is predictions
                and e.get("cells")
                and len(references) == len(predictions) == 1
                and roles == {"table"}
            ):
                e = form_options.marked_table(references[0], e)
            marks = _control_marks(e)
            if marks is None:
                other = predictions if elements is references else references
                marks = _attached_marks(e, other, roles)
                if marks is None:
                    return None
            if not marks:
                continue
            if elements is references and role not in _FORM_ROLES:
                if role != "table" or not TABLE_TAGS.search(raw) or not re.search(r"\[|[☐□▢☑☒]", raw):
                    return None
            states.extend(marks)
    if not any(sides):
        return None
    if not sides[0] and not roles <= _FORM_ROLES:
        return None
    if any(TABLE_TAGS.search(p.get("content") or "") for p in predictions) and not sides[1]:
        if len(references) == 1 and "table" not in roles:
            if roles != {"form_field"} or len(sides[0]) < 2 or any(map(_literal, predictions[:-1])):
                return None
            target = normalized(references[0]).replace(TICKED, EMPTY)
            choices = form_options.states(predictions[-1], target)
            if choices is None:
                return None
            sides[1].extend(choices)
    index = _bare_x(references, predictions, sides)
    if index is not None:
        sides[1].append(True)
    return sides, index


def control_states(references, predictions):
    reading = _control_reading(references, predictions)
    return reading[0] if reading else None


def compare_text(references, predictions, target, text):
    if len(references) == 1 and len(predictions) == 2 and " # " in target:
        ref = references[0]
        left = target.partition(" # ")[0]
        if (
            not ref.get("_literal_arguments")
            and re.search(r"\n[ \t]*# ", ref.get("content") or "")
            and (predictions[1].get("content") or "").lstrip().startswith("# ")
            and normalized(predictions[0]) == left
            and not text.startswith(left + " #")
            and text == left + " " + normalized(predictions[1])
        ):
            text = left + " # " + text[len(left) + 1 :]
    if len(references) == len(predictions) == 1 and not references[0].get("_legacy_markup"):
        reading = multiline_reading(references[0], predictions[0])
        if reading and Counter(reading.split()) == Counter(text.split()):
            text = reading
    if reading := _control_reading(references, predictions):
        index = reading[1]
        if index is not None and text == normalized(predictions[0]):
            words = text.split()
            del words[index]
            text = " ".join(words)
        target = _without_controls(target, references)
        text = _without_controls(text, predictions)
    elif _empty_form_controls(references, predictions, target, text):
        target = " ".join(word for word in target.split() if word != EMPTY)
        text = " ".join(word for word in text.split() if word != EMPTY)
    return block_wraps.compare(references, predictions, target, text)


def _best_reading(reference, prediction, primary, predicted, *, project=_normalized):
    def for_reading(reading):
        if reference.get("_literal_dashes") or not _literal(reading):
            if not isinstance(prediction, list):
                return _form_text([reading], prediction)
            return _form_parts(reading, prediction)
        if isinstance(prediction, list):
            return [dict(p, _literal_dashes=True) for p in prediction]
        return dict(prediction, _literal_dashes=True)

    parts = prediction if isinstance(prediction, list) else [prediction]
    selected = comparison_reference(reference, parts)
    if selected is not reference:
        primary = _normalized(selected, _marker_positions(reference))
    projected = for_reading(selected)
    if projected is not prediction:
        predicted = project(projected, _marker_positions(reference))
    primary, predicted = compare_text([selected], parts, primary, predicted)
    best = float(Levenshtein.normalized_similarity(predicted, primary))
    winner, length = 0, len(primary)
    for index, text in enumerate(_alternatives(reference), 1):
        if not text.strip():
            continue
        alternative = reading_element(reference, index)
        positions = _marker_positions(alternative)
        target = _normalized(comparison_reference(alternative, parts), positions)
        if not target:
            continue
        candidate = project(for_reading(comparison_reference(alternative, parts)), positions)
        target, candidate = compare_text([alternative], parts, target, candidate)
        score = float(Levenshtein.normalized_similarity(candidate, target))
        if score > best:
            best, winner, length, predicted = score, index, len(target), candidate
    return best, winner, length, predicted


def _split_text(parts, positions):
    texts = []
    for i, part in enumerate(parts):
        allowed = tuple(
            pos
            for pos in positions
            if (pos != "prefix" or i == 0) and (pos != "suffix" or i == len(parts) - 1)
        )
        texts.append(_normalized(part, allowed))
    return " ".join(t for t in texts if t)


def _label_splits(references, predictions, rb, pb, intersections, rt, positions, output):
    for j, ref in enumerate(references):
        if rb[j] is None or ref.get("uncertain") or not rt[j]:
            continue
        members = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
        if len(members) < 2 or members[-1] - members[0] + 1 != len(members):
            continue
        if any(
            output[i]["correctness"] is not None
            or predictions[i].get("category", "").casefold() in NON_TEXT
            or any(k != j and pair[1] > 0.2 for k, pair in enumerate(intersections[i]))
            for i in members
        ):
            continue
        geometry = _split_geometry([pb[i] for i in members], rb[j], (b for k, b in enumerate(rb) if k != j))
        if geometry is None:
            continue
        _score_split(j, ref, members, geometry, predictions, rt, positions, output)


def _score_split(j, ref, members, geometry, predictions, rt, positions, output):
    iou, coverage = geometry
    parts = [predictions[i] for i in members]
    score, reading, length, text = _best_reading(
        ref, parts, rt[j], _split_text(parts, positions[j]), project=_split_text
    )
    for i in members:
        output[i].update(
            reason="consecutive_split_match",
            reference_index=j,
            correctness=score,
            reference_characters=length,
            group_members=members.copy(),
            group_iou=iou,
            group_coverage=coverage,
            group_text=text,
            **({"reading": reading} if reading else {}),
        )


def _merged_prediction(prediction, markers):
    if not any(markers):
        return normalized(prediction)
    lines = (prediction.get("content") or "").splitlines()
    if len(lines) == len(markers) and prediction.get("category") != "Table":
        return " ".join(
            filter(
                None,
                (
                    _normalized(dict(prediction, content=line), pos)
                    for line, pos in zip(lines, markers, strict=True)
                ),
            )
        )
    allowed = set(markers[0]) & {"prefix", "asterism"}
    if "suffix" in markers[-1]:
        allowed.add("suffix")
    if any("internal" in pos for pos in markers):
        allowed.add("internal")
    return _normalized(prediction, allowed)


def _merge_reading(references, prediction, members, rt, positions):
    options = []
    for j in members:
        choices = [(0, rt[j], positions[j], _literal(references[j]))]
        for index, raw in enumerate(_alternatives(references[j]), 1):
            if not raw.strip():
                continue
            element = reading_element(references[j], index)
            pos = _marker_positions(element)
            if text := _normalized(element, pos):
                choices.append((index, text, pos, _literal(element)))
        options.append(choices)

    def compare(selection):
        ids, targets, markers, literals = zip(*selection, strict=True)
        candidate = prediction
        if any(literals) or _literal(prediction):
            candidate = dict(prediction, _literal_dashes=True)
            targets = [
                _normalized(dict(reading_element(references[j], index), _literal_dashes=True), pos)
                for j, index, pos in zip(members, ids, markers, strict=True)
            ]
        target = " ".join(targets)
        selected = [reading_element(references[j], index) for j, index in zip(members, ids, strict=True)]
        text = _merged_prediction(_form_text(selected, candidate), markers)
        target, text = compare_text(selected, [candidate], target, text)
        return float(Levenshtein.normalized_similarity(text, target)), list(ids), target, text

    if math.prod(map(len, options)) <= 256:
        return max(map(compare, product(*options)), key=lambda result: result[0])
    chosen = [row[0] for row in options]
    best = compare(chosen)
    for k, row in enumerate(options):
        for candidate in row[1:]:
            result = compare([*chosen[:k], candidate, *chosen[k + 1 :]])
            if result[0] > best[0]:
                chosen[k], best = candidate, result
    return best


def _printed_text(reference):
    return normalized(dict(reference, _literal_dashes=True), reference=reference)


def _printed_merge(boxes, target, others, texts, glyphs, *, rounded=False):
    envelope = _bounds(boxes)
    iou = overlap(envelope, target)[0]
    if iou < 0.5:
        return None
    neighbors = [b for b in others if overlap(envelope, b)[0] or overlap(target, b)[0]]
    if any(max(overlap(envelope, b)[1], overlap(target, b)[1]) > 0.2 for b in neighbors):
        return None
    if rounded and (
        any(overlap(a, b)[0] for a, b in combinations(boxes, 2))
        or any(overlap(a, b)[1] > 0.2 for a in boxes for b in neighbors)
    ):
        return None
    clipped = []
    for a, b, c, d in boxes:
        clip = max(a, target[0]), max(b, target[1]), min(c, target[2]), min(d, target[3])
        if _area(clip) < 0.5 * _area((a, b, c, d)):
            return None
        clipped.append(clip)

    printed = [[] for _ in boxes]
    for char, ink, font in glyphs:
        if not _inside(ink, envelope) and not _inside(ink, target):
            if rounded and _inside(font, envelope):
                return None
            continue
        if not _inside(ink, target) or any(_inside(ink, box) for box in neighbors):
            return None
        owners = [j for j, box in enumerate(boxes) if _inside(ink, box)]
        if rounded:
            lines = [j for j, box in enumerate(boxes) if _inside(font, box)]
            if (
                len(lines) != 1
                or (owners and owners != lines)
                or any(_inside(font, box) for box in neighbors)
            ):
                return None
            if not owners:
                box = boxes[lines[0]]
                a, b, c, d = box
                if not overlap(ink, box)[0] or not _inside(
                    ink, (a - 0.0005, b - 0.0005, c + 0.0005, d + 0.0005)
                ):
                    return None
            printed[lines[0]].append(char)
            continue
        if not owners:
            return None
        owner = min(owners, key=lambda j: _area(boxes[j]))
        if any(
            j != owner and (boxes[j] == boxes[owner] or overlap(boxes[j], boxes[owner])[1] != 1)
            for j in owners
        ):
            return None
        printed[owner].append(char)

    def compact(text):
        return "".join(unicodedata.normalize("NFKC", text).split())

    for chars, text in zip(printed, texts, strict=True):
        if not chars or compact("".join(chars)) != compact(text):
            return None
    return iou, _union_area(clipped) / _area(target)


def _label_merges(
    references, predictions, rb, pb, intersections, rt, positions, output, *, glyphs=None, rounded=False
):
    if glyphs and (
        not all(map(_page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = _claimed_references(output)
    parts = [native_parts(p) or [b] for p, b in zip(predictions, pb, strict=True)] if glyphs else None
    for i, prediction in enumerate(predictions):
        if (
            pb[i] is None
            or output[i]["correctness"] is not None
            or prediction.get("category", "").casefold() in NON_TEXT
        ):
            continue
        members = [j for j, pair in enumerate(intersections[i]) if pair[1] > 0.2]
        if len(members) < 2 or members[-1] - members[0] + 1 != len(members):
            continue
        if any(
            j in used
            or references[j].get("uncertain")
            or not rt[j]
            or references[j].get("category", "").casefold() in NON_TEXT
            or any(
                k != i
                and row[j][1] > 0.2
                and (not parts or any(overlap(part, rb[j])[1] > 0.2 for part in parts[k]))
                for k, row in enumerate(intersections)
            )
            for j in members
        ):
            continue
        competitors = (
            (part for k, pieces in enumerate(parts) if k != i for part in pieces)
            if parts
            else (b for k, b in enumerate(pb) if k != i)
        )
        others = chain(competitors, rb[: members[0]], rb[members[-1] + 1 :])
        boxes = [rb[j] for j in members]
        if glyphs:
            if (
                output[i]["reason"] not in {"split_merge_overlap_ambiguity", "no_unambiguous_geometry_match"}
                or prediction.get("uncertain")
                or prediction.get("category", "").casefold() == "table"
                or not _single_box(prediction)
                or any(
                    references[j].get("source_category") not in _PRINTED_GROUP_ROLES
                    or _alternatives(references[j])
                    for j in members
                )
            ):
                continue
            if callable(glyphs):
                glyphs = glyphs()
                if not glyphs or not _valid_glyphs(glyphs):
                    return
            if rounded and (
                not nested_blocks._prose(prediction)
                or any(
                    not nested_blocks._prose(references[j]) or not _single_box(references[j]) for j in members
                )
            ):
                continue
            printed = [_printed_text(references[j]) for j in members]
            geometry = _printed_merge(boxes, pb[i], others, printed, glyphs, rounded=rounded)
        else:
            geometry = _split_geometry(boxes, pb[i], others)
        if geometry is None:
            continue
        _score_merge(i, prediction, members, geometry, references, rt, positions, output)
        if glyphs:
            output[i]["overlap_rule"] = "printed_group"
        used.update(members)


def _score_merge(i, prediction, members, geometry, references, rt, positions, output):
    iou, coverage = geometry
    score, readings, target, text = _merge_reading(references, prediction, members, rt, positions)
    output[i].update(
        reason="consecutive_reference_match",
        reference_index=members[0],
        reference_indices=members,
        reference_readings=readings,
        reference_text=target,
        prediction_text=text,
        correctness=score,
        prediction_characters=len(text),
        reference_characters=len(target),
        group_iou=iou,
        group_coverage=coverage,
    )


def _margin_line(prediction, references, boxes):
    role = prediction.get("category")
    if role not in {"Page-header", "Page-footer"} or any(r.get("category") != role for r in references):
        return False
    line = min(b[3] for b in boxes) - max(b[1] for b in boxes)
    return line >= 0.5 * max(b[3] - b[1] for b in boxes)


def _support_geometry(i, prediction, references, rb, pb, intersections, rt, occupied):
    support = prediction["support"]
    if not isinstance(support, dict) or support.get("source") not in {
        "item_parts",
        "word_boxes",
        "raw_words",
    }:
        return None
    pieces = support.get("boxes")
    if not isinstance(pieces, (tuple, list)) or not pieces:
        return None
    if any(
        not isinstance(a, (tuple, list))
        or len(a) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in a)
        or a[0] >= a[2]
        or a[1] >= a[3]
        for a in pieces
    ):
        return None
    native = pb[i]
    outer = _bounds(pieces)
    raw = support["source"] == "raw_words"
    if not raw and overlap(native, outer)[0] < 0.30:
        return None
    members = [j for j, box in enumerate(rb) if intersections[i][j][1] > 0.2 or overlap(outer, box)[1] > 0.2]
    if not members or members[-1] - members[0] + 1 != len(members):
        return None
    if any(
        j in occupied
        or not rt[j]
        or references[j].get("uncertain")
        or references[j].get("category", "").casefold() in NON_TEXT | {"table"}
        or any(k != i and row[j][1] > 0.2 for k, row in enumerate(intersections))
        for j in members
    ):
        return None
    pages = {obj.get("page") for obj in (prediction, support, *(references[j] for j in members))}
    if len(pages - {None}) > 1:
        return None
    boxes = [rb[j] for j in members]
    target = _bounds(boxes)
    parent_iou = overlap(native, target)[0]
    envelope_iou = overlap(outer, target)[0]
    if envelope_iou < 0.60:
        return None
    margin = len(members) > 1 and _margin_line(prediction, [references[j] for j in members], boxes)
    if raw:
        if not margin or not any(overlap(native, box)[0] >= 0.5 for box in boxes):
            return None
    elif parent_iou < 0.30:
        return None
    if any(
        k != i and max(overlap(other, outer)[1], overlap(other, target)[1]) > 0.2
        for k, other in enumerate(pb)
    ):
        return None
    if any(k not in members and overlap(other, target)[1] > 0.2 for k, other in enumerate(rb)):
        return None
    if any(overlap(a, b)[1] > 0.2 for a, b in combinations(boxes, 2)):
        return None

    buckets = [[] for _ in boxes]
    for piece in pieces:
        hits = [k for k, box in enumerate(boxes) if overlap(piece, box)[1] > 0.2]
        if len(hits) != 1:
            return None
        k = hits[0]
        if overlap(piece, boxes[k])[1] * min(_area(piece), _area(boxes[k])) < 0.5 * _area(piece):
            return None
        buckets[k].append(piece)
    if not all(buckets):
        return None
    ious = [overlap(_bounds(parts), box)[0] for parts, box in zip(buckets, boxes, strict=True)]
    if min(ious) < 0.6:
        return None
    if len(members) > 1 and not margin and _split_geometry(boxes, outer, ()) is None:
        return None
    evidence = dict(
        source=support["source"], boxes=pieces, ious=ious, parent_iou=parent_iou, envelope_iou=envelope_iou
    )
    return members, evidence


def _column_run(i, references, predictions, rb, pb, rt, occupied):
    prediction = predictions[i]
    support = prediction["support"]
    parts = native_parts(prediction)
    if not parts or support.get("source") != "item_parts" or support.get("boxes") != parts:
        return None
    pages = {e.get("page") for e in (*references, *predictions, support)}
    if len(pages - {None}) > 1:
        return None
    if not (
        all(a[2] <= b[0] and b[3] <= a[1] for a, b in pairwise(parts))
        or all(a[0] >= b[2] and b[3] <= a[1] for a, b in pairwise(parts))
    ):
        return None
    others = [native_parts(p) or [pb[k]] for k, p in enumerate(predictions) if k != i]
    members, ious = [], []
    for part in parts:
        hits = [j for j, box in enumerate(rb) if overlap(part, box)[1] > 0.2]
        if len(hits) != 1:
            return None
        j = hits[0]
        if (
            j in occupied
            or references[j].get("uncertain")
            or not rt[j]
            or references[j].get("category", "").casefold() in NON_TEXT | {"table"}
            or (members and j != members[-1] + 1)
        ):
            return None
        iou = overlap(part, rb[j])[0]
        if iou < 0.6 or any(
            max(overlap(part, b)[1], overlap(rb[j], b)[1]) > 0.2 for boxes in others for b in boxes
        ):
            return None
        members.append(j)
        ious.append(iou)
    combined = overlap(pb[i], _bounds([rb[j] for j in members]))[0]
    if combined < 0.6:
        return None
    return members, dict(
        source="item_parts", boxes=parts, ious=ious, parent_iou=combined, envelope_iou=combined
    )


def _form_panel(i, references, predictions, rb, pb, intersections, rt, occupied):
    item = predictions[i]
    parts = native_parts(item)
    if (
        len(parts) < 3
        or tuple(parts[0]) != pb[i]
        or not nested_blocks._prose(item)
        or any(key in item for key in ("grounded_lines", "grounded_words", "line_boxes"))
        or not all(map(_page_box, chain(rb, pb)))
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
        or any(k != i and overlap(other, pb[i])[1] > 0.2 for k, other in enumerate(pb))
    ):
        return None
    support = item.get("support")
    if support is not None and (
        not isinstance(support, dict)
        or support.get("source") != "item_parts"
        or support.get("boxes") != parts
        or support.get("item_boxes", parts) != parts
        or support.get("page", item.get("page")) != item.get("page")
    ):
        return None
    children = parts[1:]
    if any(upper[3] > lower[1] for upper, lower in pairwise(children)):
        return None
    candidate = dict(item, support=dict(source="item_parts", boxes=children))
    result = _support_geometry(i, candidate, references, rb, pb, intersections, rt, occupied)
    if result is None:
        return None
    members, _ = result
    roles = {references[j].get("source_category") for j in members}
    if (
        len(members) < 2
        or not roles & {"form_field", "checkbox"}
        or not roles <= {"section_header", "form_field", "checkbox"}
        or any((references[j].get("source_region") or {}).get("quad") for j in members)
        or any(rb[j][3] > rb[k][1] for j, k in pairwise(members))
    ):
        return None
    return result


def _label_supported(
    references, predictions, rb, pb, intersections, rt, positions, output, *, columns=False, form_panels=False
):
    occupied = set()
    for row in output:
        if row["reference_index"] is not None:
            occupied.update(row.get("reference_indices", [row["reference_index"]]))
    for i, prediction in enumerate(predictions):
        support = prediction.get("support")
        if pb[i] is None or prediction.get("category", "").casefold() in NON_TEXT | {"table"}:
            continue
        prior = output[i]
        if prior["correctness"] is not None and (
            not isinstance(support, dict)
            or support.get("source") != "raw_words"
            or "group_members" in prior
            or "reference_indices" in prior
        ):
            continue
        anchor = prior["reference_index"]
        result = None
        if support:
            result = _support_geometry(
                i, prediction, references, rb, pb, intersections, rt, occupied - {anchor}
            )
            if result is None and columns and anchor is None and isinstance(support, dict):
                result = _column_run(i, references, predictions, rb, pb, rt, occupied)
        if (
            result is None
            and form_panels
            and prior["reason"] in printed_splits._PENDING
            and prior["prediction_characters"]
        ):
            result = _form_panel(i, references, predictions, rb, pb, intersections, rt, occupied)
            if result:
                prior["overlap_rule"] = "form_panel"
        if result is None:
            continue
        members, evidence = result
        if anchor is not None and anchor not in members:
            continue
        j = members[0]
        if len(members) == 1:
            text = _normalized(prediction, positions[j])
            score, reading, length, text = _best_reading(references[j], prediction, rt[j], text)
            prior.update(
                reason="supported_box_match",
                reference_index=j,
                correctness=score,
                reference_characters=length,
                prediction_characters=len(text),
                **({"reading": reading} if reading else {}),
            )
        else:
            score, readings, target, text = _merge_reading(references, prediction, members, rt, positions)
            prior.pop("reading", None)
            prior.update(
                reason="consecutive_reference_match",
                reference_index=j,
                reference_indices=members,
                reference_readings=readings,
                reference_text=target,
                prediction_text=text,
                correctness=score,
                prediction_characters=len(text),
                reference_characters=len(target),
                group_iou=evidence["envelope_iou"],
            )
        prior["support"] = evidence
        occupied.update(members)


def native_parts(prediction):
    support = prediction.get("support")
    if "item_boxes" in prediction:
        support = {"source": "item_parts", "boxes": prediction["item_boxes"]}
    if not isinstance(support, dict) or support.get("source") != "item_parts":
        return ()
    if support.get("page", prediction.get("page")) != prediction.get("page"):
        return ()
    parts = support.get("boxes")
    parent = rectangle(prediction)
    if parent is None or not isinstance(parts, (list, tuple)) or len(parts) < 2:
        return ()
    for b in parts:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            return ()
        if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in b):
            return ()
        if b[0] >= b[2] or b[1] >= b[3]:
            return ()
    if any(abs(x - y) > 1e-8 for x, y in zip(_bounds(parts), parent, strict=True)):
        return ()
    return parts


def _watermark(reference, box):
    source = reference.get("source_region") or {}
    if box is None or source.get("category") != "other":
        return False
    quad = source.get("quad")
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return False
    if any(
        not isinstance(p, (list, tuple))
        or len(p) != 2
        or not all(type(x) in (int, float) and 0 <= x <= 1000 for x in p)
        for p in quad
    ):
        return False
    points = [(x / 1000, y / 1000) for x, y in quad]
    bounds = _bounds([(*p, *p) for p in points])
    if min(box[2] - box[0], box[3] - box[1]) < 0.35 or overlap(bounds, box)[0] < 0.95:
        return False
    turns = []
    for i, (x, y) in enumerate(points):
        a, b = points[i - 1]
        c, d = points[i - 2]
        turns.append((x - a) * (b - d) - (y - b) * (a - c))
    if min(turns) <= 0 <= max(turns):
        return False
    area = abs(sum(x * points[i - 1][1] - y * points[i - 1][0] for i, (x, y) in enumerate(points))) / 2
    return area < 0.5 * _area(box) and any(
        min(abs(x - points[i - 1][0]), abs(y - points[i - 1][1])) >= 0.30 for i, (x, y) in enumerate(points)
    )


def _word_envelope(prediction, reference, native, target, adjacent):
    support = prediction.get("support")
    if not isinstance(support, dict) or support.get("source") != "word_boxes":
        return None
    if any(e.get("category", "").casefold() in NON_TEXT | {"table"} for e in (prediction, reference)):
        return None
    pages = {obj.get("page") for obj in (prediction, reference, support)}
    if len(pages - {None}) > 1:
        return None
    boxes = support.get("boxes")
    if not isinstance(boxes, (tuple, list)) or len(boxes) < 2:
        return None
    for box in boxes:
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            return None
        if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in box):
            return None
        if box[0] >= box[2] or box[1] >= box[3]:
            return None
        for own in (native, target):
            area = overlap(box, own)[1] * min(_area(box), _area(own))
            if area < 0.6 * _area(box):
                return None
        if overlap(box, adjacent)[1] > 0.2:
            return None
    if len({tuple(box) for box in boxes}) != len(boxes):
        return None
    outer = _bounds(boxes)
    if min(overlap(outer, native)[0], overlap(outer, target)[0]) < 0.6:
        return None
    if overlap(outer, adjacent)[1] > 0.2:
        return None
    return outer


def _resolve_overlaps(references, predictions, rb, pb, intersections, rt, positions, output, *, padding):
    pending = {i for i, r in enumerate(output) if r["reason"] == "split_merge_overlap_ambiguity"}
    if (
        not pending
        or len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1
    ):
        return
    used = {
        j
        for r in output
        if r["reference_index"] is not None
        for j in r.get("reference_indices", [r["reference_index"]])
    }
    reverse = list(zip(*intersections, strict=True))
    rev = [_unique_peer(row) for row in reverse]
    pairs = {
        i: j for i, row in enumerate(intersections) if (j := _unique_peer(row)) is not None and rev[j] == i
    }
    inverse = {j: i for i, j in pairs.items()}
    marks = {j for j, ref in enumerate(references) if _watermark(ref, rb[j])}
    parts = {i: boxes for i, p in enumerate(predictions) if (boxes := native_parts(p))}

    evidence = {}

    def distinct(i, j, k, m, side):
        if m is None or k is None or m in marks or references[m].get("uncertain") or not rt[m]:
            return False
        if k not in pending or m in used or k in parts:
            return False
        cross = max(intersections[i][m][0], intersections[k][j][0])
        weaker = min(intersections[i][j][0], intersections[k][m][0])
        if weaker >= 0.80 and cross <= 0.25:
            return True
        mirrored = min(overlap(rb[j], rb[m])[1], overlap(pb[i], pb[k])[1]) > 0.20
        if mirrored and cross <= 0.20:
            return True
        if not padding or cross > 0.20 or overlap(rb[j], rb[m])[1] > 0.20:
            return False
        outer = _word_envelope(predictions[i], references[j], pb[i], rb[j], rb[m])
        other = _word_envelope(predictions[k], references[m], pb[k], rb[m], rb[j])
        if outer is None or other is None:
            return False
        pred, ref, envelope = (i, m, outer) if side == "ref" else (k, j, other)
        evidence.setdefault(i, []).append(
            (
                k,
                dict(
                    prediction_index=pred,
                    reference_index=ref,
                    original_overlap=intersections[pred][ref][1],
                    trimmed_overlap=overlap(envelope, rb[ref])[1],
                ),
            )
        )
        return True

    def exception(i, j, side, k):
        if side == "ref":
            if k in marks:
                return "watermark"
            other, box, small = references[k], rb[k], pb[i]
        else:
            if pairs.get(k) in marks and intersections[k][pairs[k]][0] >= 0.80:
                return "watermark"
            if k in parts and all(overlap(b, rb[j])[1] == 0 for b in parts[k]):
                return "disjoint_parts"
            other, box, small = predictions[k], pb[k], rb[j]
        if (
            references[j].get("category") == "Caption"
            and other.get("category") in {"Figure", "Picture", "Image", "Chart"}
            and _area(box) > _area(small)
            and overlap(small, box)[1] >= 0.5
        ):
            return "nested_caption"
        neighbour, target = (inverse.get(k), k) if side == "ref" else (k, pairs.get(k))
        if distinct(i, j, neighbour, target, side):
            return "distinct_pairs"
        return None

    accepted = {}
    for i, j in pairs.items():
        if i not in pending or j in used or j in marks or references[j].get("uncertain") or not rt[j]:
            continue
        if i in parts:
            continue
        reasons = {
            exception(i, j, side, k)
            for side, row, skip in (("ref", intersections[i], j), ("pred", reverse[j], i))
            for k, (_, fraction) in enumerate(row)
            if k != skip and fraction > 0.2
        }
        if None not in reasons and reasons:
            accepted[i] = "word_padding" if i in evidence else sorted(reasons)[0]

    while blocked := {i for i in accepted if any(k not in accepted for k, _ in evidence.get(i, ()))}:
        for i in blocked:
            del accepted[i]
    for i, rule in accepted.items():
        j = pairs[i]
        if i in evidence:
            output[i]["padding_evidence"] = [record for _, record in evidence[i]]
        _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])


def _accept_overlap(row, rule, j, ref, prediction, primary, positions):
    score, reading, length, text = _best_reading(ref, prediction, primary, _normalized(prediction, positions))
    row.update(
        reason="resolved_overlap_match" if text else "accepted_empty_text_prediction",
        overlap_rule=rule,
        reference_index=j,
        correctness=score,
        reference_characters=length,
        prediction_characters=len(text),
        **({"reading": reading} if reading else {}),
    )


def _field_parts(j, predictions, rb, pb, intersections, output, anchor):
    ink, ink_box, font_box = anchor
    indices = [i for i, row in enumerate(intersections) if row[j][1] > 0.2]
    if not indices or indices[-1] - indices[0] + 1 != len(indices):
        return None
    members, blanks = [], []
    for i in indices:
        box = pb[i]
        if (
            output[i]["reason"] not in {"no_unambiguous_geometry_match", "split_merge_overlap_ambiguity"}
            or predictions[i].get("category", "").casefold() in NON_TEXT | {"table"}
            or not _inside(box, rb[j])
            or any(k != j and pair[1] > 0.2 for k, pair in enumerate(intersections[i]))
        ):
            return None
        area = intersections[i][j][1] * min(_area(rb[j]), _area(box))
        if area < 0.5 * _area(box):
            return None
        printed = any(_inside(g, box) for g in ink)
        if (predictions[i].get("content") or "").strip():
            if not printed:
                return None
            members.append(i)
        elif printed or area < 0.8 * _area(box) or any(overlap(g, box)[1] > 0.2 for g in ink):
            return None
        else:
            blanks.append(i)
    if not members or members[-1] - members[0] + 1 != len(members):
        return None
    if any(overlap(pb[a], pb[b])[1] > 0.2 for a, b in combinations(indices, 2)):
        return None
    boxes = [pb[i] for i in members]

    def covered(g, box):
        dx, dy = min(0.002, (g[2] - g[0]) / 3), min(0.002, (g[3] - g[1]) / 3)
        return _inside(g, (box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy))

    if any(not any(covered(g, box) for box in boxes) for g in ink):
        return None
    envelope = _bounds(boxes)
    iou = max(overlap(envelope, bounds)[0] for bounds in (ink_box, font_box))
    if iou < 0.5:
        return None
    if any(k != j and overlap(envelope, other)[1] > 0.2 for k, other in enumerate(rb)):
        return None
    return (
        members,
        blanks,
        dict(
            field_index=j,
            label_iou=iou,
            field_iou=overlap(envelope, rb[j])[0],
            ink_box=list(ink_box),
            font_box=list(font_box),
            response_indices=blanks,
        ),
    )


def _label_fields(references, predictions, rb, pb, intersections, rt, positions, output, glyphs):
    used = _claimed_references(output)
    for j, ref in enumerate(references):
        if (
            j in used
            or rb[j] is None
            or ref.get("source_category") != "form_field"
            or ref.get("uncertain")
            or not rt[j]
        ):
            continue
        anchor = _field_anchor(glyphs, rb[j], _printed_text(ref))
        if anchor is None:
            continue
        match = _field_parts(j, predictions, rb, pb, intersections, output, anchor)
        if match is None:
            continue
        members, blanks, evidence = match
        if any(predictions[i].get("page", ref.get("page")) != ref.get("page") for i in members + blanks):
            continue
        _score_field(j, ref, members, blanks, evidence, predictions, rt, positions, output)


def _score_field(j, ref, members, blanks, evidence, predictions, rt, positions, output):
    parts = [predictions[i] for i in members]
    score, reading, length, text = _best_reading(
        ref, parts, rt[j], _split_text(parts, positions[j]), project=_split_text
    )
    for i in members:
        output[i].update(
            reason="form_label_match",
            reference_index=j,
            correctness=score,
            reference_characters=length,
            prediction_characters=len(text),
            form_evidence=evidence,
            **({"reading": reading} if reading else {}),
        )
        if len(members) > 1:
            output[i].update(group_members=members.copy(), group_iou=evidence["label_iou"], group_text=text)
    for i in blanks:
        output[i].update(reason="form_response_area", form_evidence=evidence)


def _valid_glyphs(glyphs):
    return isinstance(glyphs, (tuple, list)) and all(
        isinstance(g, (tuple, list))
        and len(g) == 3
        and isinstance(g[0], str)
        and len(g[0]) == 1
        and g[0].isprintable()
        and not g[0].isspace()
        and _page_box(g[1])
        and _page_box(g[2])
        for g in glyphs
    )


def _label_enclosed_fields(references, predictions, rb, pb, intersections, rt, positions, output, glyphs):
    if not references or not all(map(_page_box, chain(rb, pb))):
        return
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = _claimed_references(output)
    for i, prediction in enumerate(predictions):
        if (
            output[i]["reason"] != "no_unambiguous_geometry_match"
            or prediction.get("category", "").casefold() in NON_TEXT | {"table"}
            or not (prediction.get("content") or "").strip()
            or native_parts(prediction)
        ):
            continue
        row = intersections[i]
        j = max(range(len(row)), key=lambda k: row[k][0])
        ref = references[j]
        box, target = pb[i], rb[j]
        iou, containment = row[j]
        if (
            j in used
            or ref.get("source_category") != "form_field"
            or ref.get("category", "").casefold() in NON_TEXT | {"table"}
            or ref.get("uncertain")
            or not rt[j]
            or _area(target) >= _area(box)
            or containment < 0.99999
        ):
            continue
        if any(k != j and (v >= iou or fraction > 0.2) for k, (v, fraction) in enumerate(row)):
            continue
        if any(
            k != i and (other[j][0] >= iou or other[j][1] > 0.2 or overlap(pb[k], box)[1] > 0.2)
            for k, other in enumerate(intersections)
        ):
            continue
        evidence = _enclosed_label(glyphs, box, target, _printed_text(ref))
        if evidence is None:
            continue
        score, reading, length, text = _best_reading(
            ref, prediction, rt[j], _normalized(prediction, positions[j])
        )
        output[i].update(
            reason="enclosed_form_label_match",
            reference_index=j,
            correctness=score,
            reference_characters=length,
            prediction_characters=len(text),
            form_evidence=dict(
                field_index=j, field_iou=iou, containment=containment, response_indices=[], **evidence
            ),
            **({"reading": reading} if reading else {}),
        )
        used.add(j)


def _detached_icon(icon, text, reference):
    vertical = min(icon[3], text[3]) - max(icon[1], text[1])
    return (
        _area(icon) <= 0.1 * _area(reference)
        and overlap(icon, reference)[1] == 1
        and (icon[2] <= text[0] or text[2] <= icon[0])
        and vertical >= 0.5 * max(icon[3] - icon[1], text[3] - text[1])
    )


def _label_inline_icons(references, predictions, rb, pb, intersections, rt, positions, output, glyphs):
    if not all(map(_page_box, chain(rb, pb))):
        return
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = _claimed_references(output)
    for i, prediction in enumerate(predictions):
        if (
            output[i]["reason"] != "split_merge_overlap_ambiguity"
            or prediction.get("category", "").casefold() != "text"
            or prediction.get("uncertain")
            or not output[i]["prediction_characters"]
            or not _single_box(prediction)
        ):
            continue
        j = _unique_peer(intersections[i])
        if j is None or j in used:
            continue
        ref = references[j]
        if (
            ref.get("source_category") != "paragraph"
            or ref.get("category", "").casefold() != "text"
            or ref.get("uncertain")
            or not rt[j]
        ):
            continue
        rivals = [k for k, row in enumerate(intersections) if k != i and row[j][1] > 0.2]
        if len(rivals) != 1:
            continue
        k = rivals[0]
        icon = predictions[k]
        if (
            output[k]["reason"] != "nontext_target"
            or icon.get("uncertain")
            or not _single_box(icon, visual=True)
            or not _detached_icon(pb[k], pb[i], rb[j])
        ):
            continue
        if any(
            m != j and max(intersections[i][m][1], intersections[k][m][1]) > 0.2 for m in range(len(rb))
        ) or any(
            m not in (i, k) and max(overlap(pb[i], box)[1], overlap(pb[k], box)[1]) > 0.2
            for m, box in enumerate(pb)
        ):
            continue
        if any(_inside(ink, pb[k]) for _, ink, _ in glyphs):
            continue
        if _enclosed_label(glyphs, rb[j], pb[i], _printed_text(ref)) is None:
            continue
        _accept_overlap(output[i], "detached_icon", j, ref, prediction, rt[j], positions[j])
        used.add(j)


def _caption_pieces(heading, caption, heading_box, caption_box, glyphs):
    lines = (caption.get("content") or "").splitlines()
    if len(lines) != 2 or not all(line.strip() for line in lines) or _alternatives(caption):
        return None
    if not overlap(heading_box, caption_box)[0]:
        return None
    rows = [[], [], []]
    for char, ink, font in glyphs:
        if _inside(ink, heading_box):
            rows[0].append((char, ink, font))
        elif _inside(ink, caption_box):
            below = (ink[1] + ink[3]) / 2 > heading_box[3]
            rows[2 if below else 1].append((char, ink, font))

    def compact(text):
        return "".join(unicodedata.normalize("NFKC", text).split())

    boxes = []
    for row, text in zip(rows, (_printed_text(heading), *lines), strict=True):
        if not row or max(font[1] for _, _, font in row) >= min(font[3] for _, _, font in row):
            return None
        printed = "".join(char for char, _, _ in sorted(row, key=lambda g: g[1][0]))
        if compact(printed) != compact(text):
            return None
        boxes.append(_bounds([font for _, _, font in row]))
    title, first, second = boxes
    if (
        overlap(title, heading_box)[0] < 0.5
        or overlap(_bounds([first, second]), caption_box)[0] < 0.5
        or first[0] <= heading_box[2]
        or max(first[1], title[1]) >= min(first[3], title[3])
        or second[1] <= max(first[3], title[3])
    ):
        return None
    pieces = []
    for line, box, row in zip(lines, (first, second), rows[1:], strict=True):
        if sum(_inside(ink, box) for _, ink, _ in glyphs) != len(row) or any(
            not _inside(ink, box) for _, ink, _ in row
        ):
            return None
        x, y, right, bottom = box
        region = dict(caption.get("source_region") or {}, text=line, bbox=[1000 * v for v in box])
        pieces.append(
            dict(caption, source_region=region, content=line, bbox=[x, y, right, y, right, bottom, x, bottom])
        )
    if " ".join(normalized(p, reference=p) for p in pieces) != normalized(caption, reference=caption):
        return None
    return pieces


def _caption_group(j, references, predictions, pieces, glyphs, output, used):
    expanded = [*references[:j], *pieces, *references[j + 1 :]]
    trial = label_page(
        expanded, predictions, geometry_eligible=True, policy=ENCLOSED_FORM_POLICY, page_glyphs=glyphs
    )
    required = {j - 1, j, j + 1}
    covered = set()
    updates = {}
    for i, row in enumerate(trial):
        if row["reference_index"] is None:
            continue
        indices = row.get("reference_indices", [row["reference_index"]])
        if required.isdisjoint(indices):
            continue
        original = [k if k <= j else k - 1 for k in indices]
        if (
            output[i]["reason"] not in {"no_unambiguous_geometry_match", "split_merge_overlap_ambiguity"}
            or row["reason"]
            not in {
                "reciprocal_iou_ge_0_5_nonoverlapping_match",
                "accepted_empty_text_prediction",
                "consecutive_reference_match",
            }
            or "support" in row
            or "overlap_rule" in row
            or not used.isdisjoint(original)
            or not covered.isdisjoint(indices)
            or any(
                k not in required
                and not (k == j - 2 and expanded[k].get("source_category") == "title")
                and not (k == j + 2 and expanded[k].get("source_category") == "table")
                for k in indices
            )
        ):
            return {}
        covered.update(indices)
        readings = row.get("reference_readings", [row.get("reading", 0)])
        selected = [reading_element(expanded[k], n) for k, n in zip(indices, readings, strict=True)]
        pred = predictions[i]
        if any(_literal(r) for r in selected) or _literal(pred):
            pred = dict(pred, _literal_dashes=True)
            selected = [dict(r, _literal_dashes=True) for r in selected]
        texts = [normalized(r, reference=r) for r in selected]
        lines = [k - j + 1 if k in (j, j + 1) else 0 for k in indices]
        if "reference_indices" in row:
            text = _merged_prediction(pred, [_marker_positions(r) for r in selected])
            iou, coverage = row["group_iou"], row["group_coverage"]
        else:
            text = normalized(pred, reference=selected[0])
            box, target = rectangle(predictions[i]), rectangle(selected[0])
            iou, fraction = overlap(box, target)
            coverage = fraction * min(_area(target), _area(box)) / _area(box)
        if 1 in lines and 2 in lines:
            at = lines.index(1)
            texts[at : at + 2] = [" ".join(texts[at : at + 2])]
            lines[at : at + 2] = [0]
            selected[at : at + 2] = [references[j]]
            del original[at + 1], readings[at + 1]
        joined, text = block_wraps.compare(selected, [pred], "\n".join(texts), text)
        texts = joined.split("\n")
        target_text = " ".join(texts)
        updates[i] = dict(
            reason="caption_line_match",
            reference_index=original[0],
            reference_indices=original,
            reference_readings=readings,
            reference_pieces=texts,
            caption_lines=lines,
            reference_text=target_text,
            prediction_text=text,
            correctness=float(Levenshtein.normalized_similarity(text, target_text)),
            reference_characters=len(target_text),
            prediction_characters=len(text),
            group_iou=iou,
            group_coverage=coverage,
        )
    return updates if required <= covered else {}


def _label_caption_lines(references, predictions, rb, pb, output, glyphs):
    if not all(map(_page_box, chain(rb, pb))):
        return
    if len({e["page"] for e in chain(references, predictions) if e.get("page") is not None}) > 1:
        return
    used = _claimed_references(output)
    for j in range(1, len(references)):
        heading, caption = references[j - 1 : j + 1]
        if (
            j - 1 in used
            or j in used
            or caption.get("source_category") != "caption"
            or heading.get("source_category") != "section_header"
            or heading.get("uncertain")
            or caption.get("uncertain")
        ):
            continue
        pieces = _caption_pieces(heading, caption, rb[j - 1], rb[j], glyphs)
        if pieces is None:
            continue
        updates = _caption_group(j, references, predictions, pieces, glyphs, output, used)
        for i, record in updates.items():
            output[i].update(record)
            used.update(record["reference_indices"])


def _size_grid(element):
    content = element.get("content") or ""
    if element.get("category") != "Table" or "by" not in content:
        return None
    table = BeautifulSoup(content, "html.parser")
    if len(table.find_all("table")) != 1 or any(
        tag.name not in {"table", "tbody", "tr", "td", "br"}
        or "colspan" in tag.attrs
        or "rowspan" in tag.attrs
        for tag in table.find_all(True)
    ):
        return None
    rows = []
    for tr in table.find_all("tr"):
        cells = []
        for td in tr.find_all("td", recursive=False):
            lines = tuple(" ".join(s.split()) for s in td.stripped_strings)
            if any(not re.fullmatch(r"[0-9]+ by [0-9]+", line) for line in lines):
                return None
            cells.append(lines)
        if not any(cells) or (rows and len(cells) != len(rows[0])):
            return None
        rows.append(cells)
    return rows


def _label_table_rows(references, predictions, rb, output):
    for prediction, row in zip(predictions, output, strict=True):
        if (
            row["reason"] != "consecutive_reference_match"
            or row["correctness"] == 1
            or prediction.get("category") != "Table"
            or prediction.get("uncertain")
        ):
            continue
        members = row["reference_indices"]
        roles = [references[j].get("category") for j in members]
        start = int(roles[0] in {"Title", "Section-header", "Caption", "Text"})
        end = len(roles) - int(roles[-1] in {"Text", "Caption", "Footnote"})
        if roles[start:end] != ["Table", "Table"]:
            continue
        selected = [
            reading_element(references[j], index)
            for j, index in zip(members, row["reference_readings"], strict=True)
        ]
        heading = _printed_text(selected[0]) if start else ""
        note = _printed_text(selected[-1]) if end < len(roles) else ""
        target = side_by_side_reading(
            selected, [rb[j] for j in members], prediction, heading, note, row["reference_text"]
        )
        if target and target == row["prediction_text"]:
            row.update(correctness=1.0, reference_text=target, side_by_side=True)


def _label_dimension_columns(references, predictions, output):
    for prediction, row in zip(predictions, output, strict=True):
        if row["correctness"] in (None, 1) or "group_members" in row or "reference_indices" in row:
            continue
        if prediction.get("category") != "Table" or "by" not in (prediction.get("content") or ""):
            continue
        reference = reading_element(references[row["reference_index"]], row.get("reading", 0))
        grid = _size_grid(reference)
        if not grid or len(grid) < 2 or len(grid[0]) < 2:
            continue
        if any(len(cell) > 1 for cells in grid for cell in cells):
            continue
        columns = [tuple(chain.from_iterable(cells)) for cells in zip(*grid, strict=True)]
        if any(
            not sizes or any(not cells[j] for cells in grid[: len(sizes)]) for j, sizes in enumerate(columns)
        ):
            continue
        if _size_grid(prediction) != [columns]:
            continue
        primary = " ".join(cell[0] for cells in grid for cell in cells if cell)
        if primary != normalized(reference, reference=reference):
            continue
        text = " ".join(chain.from_iterable(columns))
        if text == normalized(prediction, reference=reference):
            row.update(correctness=1.0, dimension_columns=text)


def _recover_blocks(
    references,
    predictions,
    rb,
    pb,
    intersections,
    rt,
    positions,
    output,
    load_print,
    printed,
    *,
    allow_spacing,
    local,
):
    if not any(
        row["reason"] in {"no_unambiguous_geometry_match", "split_merge_overlap_ambiguity"} for row in output
    ):
        return
    for i, j, rule in nested_blocks.pairs(references, predictions, rb, pb, intersections, output):
        if rt[j]:
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])

    for i, j, evidence in printed_pairs.pairs(
        references, predictions, rb, pb, intersections, printed, output, load_print
    ):
        _accept_overlap(output[i], "printed_pair", j, references[j], predictions[i], rt[j], positions[j])
        output[i].update(reason="printed_extent_match", print_evidence=evidence)

    for members, j, iou, coverage in printed_splits.groups(
        references,
        predictions,
        rb,
        pb,
        intersections,
        printed,
        output,
        load_print,
        allow_spacing=allow_spacing,
    ):
        _score_split(j, references[j], members, (iou, coverage), predictions, rt, positions, output)
        for i in members:
            output[i]["overlap_rule"] = "printed_split"

    for i, members, geometry, rule in nested_blocks.groups(
        references, predictions, rb, pb, intersections, rt, output, split=False, local=local
    ):
        _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
        output[i]["overlap_rule"] = rule
        if rule == "interleaved_regions":
            output[i]["reason"] = "interleaved_reference_match"

    for j, members, geometry, rule in nested_blocks.groups(
        references, predictions, rb, pb, intersections, rt, output, split=True, local=local
    ):
        _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
        for i in members:
            output[i].update(reason="interleaved_split_match", overlap_rule=rule)


def label_page(references, predictions, *, geometry_eligible, policy=BLOCK_POLICY, page_glyphs=None):
    if policy not in (
        BLOCK_POLICY,
        PARAGRAPH_BOUNDARY_POLICY,
        VERIFIED_NEIGHBORS_POLICY,
        FORM_LABELS_POLICY,
        FORM_GROUPS_POLICY,
        VERIFIED_ROWS_POLICY,
        ISOLATED_PAIR_POLICY,
        SPATIAL_BLOCK_POLICY,
        FORM_CONTROLS_POLICY,
        LOCAL_BLOCK_POLICY,
        BLOCK_SPACING_POLICY,
        TABLE_ROW_POLICY,
        WORD_GROUP_POLICY,
        WORD_SPLIT_POLICY,
        EVIDENCE_POLICY,
        PRINTED_POLICY,
        ICON_POLICY,
        CAPTION_POLICY,
        ENCLOSED_FORM_POLICY,
        FORM_POLICY,
        PADDING_POLICY,
        OVERLAP_POLICY,
        SUPPORTED_POLICY,
        GROUP_POLICY,
        SPLIT_POLICY,
        LEGACY_POLICY,
    ):
        raise ValueError("Unknown block matching policy")
    if type(geometry_eligible) is not bool:
        raise TypeError("geometry_eligible must be a boolean")
    ordered = policy == BLOCK_POLICY
    paragraph_boundaries = policy == PARAGRAPH_BOUNDARY_POLICY
    verified_neighbors = ordered or paragraph_boundaries or policy == VERIFIED_NEIGHBORS_POLICY
    selections = verified_neighbors or policy == FORM_LABELS_POLICY
    form_groups = selections or policy == FORM_GROUPS_POLICY
    verified_rows = form_groups or policy == VERIFIED_ROWS_POLICY
    isolated = verified_rows or policy == ISOLATED_PAIR_POLICY
    spatial = isolated or policy == SPATIAL_BLOCK_POLICY
    controls = spatial or policy == FORM_CONTROLS_POLICY
    local_blocks = controls or policy == LOCAL_BLOCK_POLICY
    spacing = local_blocks or policy == BLOCK_SPACING_POLICY
    table_rows = spacing or policy == TABLE_ROW_POLICY
    word_groups_enabled = table_rows or policy == WORD_GROUP_POLICY
    word_splits = word_groups_enabled or policy == WORD_SPLIT_POLICY
    evidence = word_splits or policy == EVIDENCE_POLICY
    printed_groups = evidence or policy == PRINTED_POLICY
    inline_icons = printed_groups or policy == ICON_POLICY
    caption_lines = inline_icons or policy == CAPTION_POLICY
    enclosed_fields = caption_lines or policy == ENCLOSED_FORM_POLICY
    form_aware = enclosed_fields or policy == FORM_POLICY
    overlap_aware = form_aware or policy in (OVERLAP_POLICY, PADDING_POLICY)
    if not selections:
        references = [dict(e, _legacy_selections=True) for e in references]
    if not form_groups:
        references = [dict(e, _literal_fields=True) for e in references]
    if not isolated:
        references = [dict(e, _legacy_markup=True) for e in references]
        predictions = [dict(e, _legacy_markup=True) for e in predictions]
    if not spatial:
        references = [dict(e, _literal_arguments=True) for e in references]
        predictions = [dict(e, _literal_arguments=True) for e in predictions]
    if not controls:
        references = [dict(e, _literal_boxes=True) for e in references]
    if not word_groups_enabled:
        references = [dict(e, _literal_dashes=True) for e in references]
        predictions = [dict(e, _literal_dashes=True) for e in predictions]
    if not overlap_aware:
        references = [dict(e, _literal_links=True) for e in references]
        predictions = [dict(e, _literal_links=True) for e in predictions]
    elif not printed_groups:
        references = [dict(e, _leading_headings_only=True) for e in references]
        predictions = [dict(e, _leading_headings_only=True) for e in predictions]
    positions = [_marker_positions(r) for r in references]
    rt = [_normalized(r, pos) for r, pos in zip(references, positions, strict=True)]
    native_text = tuple(normalized(p) for p in predictions)
    pt = list(native_text)
    rb, pb = [rectangle(r) for r in references], [rectangle(p) for p in predictions]
    if spatial and any(
        box is None and not nested_blocks._unboxed(item)
        for item, box in zip(chain(references, predictions), chain(rb, pb), strict=True)
    ):
        local_blocks = False
    intersections = [[overlap(pbox, rbox) for rbox in rb] for pbox in pb]
    output = []
    for i, prediction in enumerate(predictions):
        index, score, best_iou = None, None, None
        reading, reference_length = 0, None
        reason = "no_unambiguous_geometry_match"
        if not geometry_eligible:
            reason = "geometry_frame_not_verified"
        elif pb[i] is None:
            reason = "missing_or_invalid_block_box"
        elif prediction.get("category", "").casefold() in NON_TEXT:
            reason = "nontext_target"
        elif references:
            j = max(range(len(references)), key=lambda index: intersections[i][index][0])
            best_iou = intersections[i][j][0]
            reverse = max(range(len(predictions)), key=lambda index: intersections[index][j][0])
            if best_iou >= 0.5 and reverse == i:
                competing_refs = any(k != j and pair[1] > 0.2 for k, pair in enumerate(intersections[i]))
                competing_preds = any(
                    k != i and intersections[k][j][1] > 0.2 for k in range(len(predictions))
                )
                if competing_refs or competing_preds:
                    reason = "split_merge_overlap_ambiguity"
                elif references[j].get("uncertain"):
                    reason = "uncertain_reference"
                elif not rt[j] and not (
                    selections
                    and references[j].get("source_category") == "checkbox"
                    and type(references[j].get("selected")) is bool
                    and control_states([references[j]], [prediction])
                ):
                    reason = "nontext_or_empty_reference"
                else:
                    index = j
                    if positions[j]:
                        pt[i] = _normalized(prediction, positions[j])
                    score, reading, reference_length, pt[i] = _best_reading(
                        references[j], prediction, rt[j], pt[i]
                    )
                    reason = (
                        "reciprocal_iou_ge_0_5_nonoverlapping_match"
                        if pt[i]
                        else "accepted_empty_text_prediction"
                    )
        output.append(
            {
                "correctness": score,
                "reason": reason,
                "reference_index": index,
                "best_iou": best_iou,
                "prediction_characters": len(pt[i]),
                "reference_characters": reference_length,
                **({"reading": reading} if reading else {}),
            }
        )
    deferred = None
    if callable(page_glyphs):
        roles = {r.get("source_category") for r in references}
        need_print = roles.intersection({"form_field", "caption"}) or (
            "paragraph" in roles and any(p.get("category", "").casefold() in NON_TEXT for p in predictions)
        )
        if geometry_eligible and form_aware and need_print:
            page_glyphs = page_glyphs()
        else:
            deferred, page_glyphs = page_glyphs, None
    if enclosed_fields and page_glyphs and not _valid_glyphs(page_glyphs):
        page_glyphs = None
    if geometry_eligible and form_aware and page_glyphs:
        _label_fields(references, predictions, rb, pb, intersections, rt, positions, output, page_glyphs)
    if geometry_eligible and table_rows and not page_glyphs and not deferred:
        for members, j, geometry, tail in caption_tails.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            output[tail].update(reason="no_unambiguous_geometry_match", overlap_rule="detached_caption_line")
    if geometry_eligible and policy != LEGACY_POLICY:
        _label_splits(references, predictions, rb, pb, intersections, rt, positions, output)
    if geometry_eligible and (overlap_aware or policy in (GROUP_POLICY, SUPPORTED_POLICY)):
        _label_merges(references, predictions, rb, pb, intersections, rt, positions, output)
    if geometry_eligible and (overlap_aware or policy == SUPPORTED_POLICY):
        _label_supported(
            references,
            predictions,
            rb,
            pb,
            intersections,
            rt,
            positions,
            output,
            columns=overlap_aware,
            form_panels=form_groups,
        )
    if geometry_eligible and overlap_aware:
        _resolve_overlaps(
            references,
            predictions,
            rb,
            pb,
            intersections,
            rt,
            positions,
            output,
            padding=form_aware or policy == PADDING_POLICY,
        )
    if geometry_eligible and enclosed_fields and page_glyphs:
        _label_enclosed_fields(
            references, predictions, rb, pb, intersections, rt, positions, output, page_glyphs
        )
    if geometry_eligible and caption_lines and page_glyphs:
        _label_caption_lines(references, predictions, rb, pb, output, page_glyphs)
    if geometry_eligible and caption_lines:
        _label_dimension_columns(references, predictions, output)
    if geometry_eligible and inline_icons and page_glyphs:
        _label_inline_icons(
            references, predictions, rb, pb, intersections, rt, positions, output, page_glyphs
        )

    def load_print():
        nonlocal deferred, page_glyphs
        if deferred:
            value = deferred()
            deferred = None
            page_glyphs = value if value and _valid_glyphs(value) else None
        return page_glyphs

    if geometry_eligible and printed_groups and (page_glyphs or deferred):
        _label_merges(
            references,
            predictions,
            rb,
            pb,
            intersections,
            rt,
            positions,
            output,
            glyphs=page_glyphs or load_print,
        )
    if geometry_eligible and evidence:
        printed = [
            _printed_text(ref) if "-" in text and not _literal(ref) else text
            for ref, text in zip(references, rt, strict=True)
        ]
        _recover_blocks(
            references,
            predictions,
            rb,
            pb,
            intersections,
            rt,
            positions,
            output,
            load_print,
            printed,
            allow_spacing=word_groups_enabled,
            local=local_blocks,
        )
    if geometry_eligible and word_splits:
        for members, j, geometry, proof in printed_splits.word_groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            for i in members:
                output[i].update(overlap_rule="word_supported_split", split_evidence=proof)
    if geometry_eligible and word_groups_enabled:
        for members, j, geometry in anchored_splits.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            for i in members:
                output[i]["overlap_rule"] = "anchored_split"
        for i, members, geometry, counts in word_groups.groups(
            references, predictions, rb, pb, intersections, rt, output, headed_tables=table_rows
        ):
            if len(members) == 1:
                j = members[0]
                _accept_overlap(
                    output[i], "word_supported_pair", j, references[j], predictions[i], rt[j], positions[j]
                )
            else:
                _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
                output[i]["overlap_rule"] = "word_supported_group"
            output[i]["words_per_reference"] = counts
        if table_rows:
            _label_table_rows(references, predictions, rb, output)
        for i, j in nested_blocks.margin_figures(
            references, predictions, rb, pb, intersections, printed, output, load_print
        ):
            _accept_overlap(output[i], "margin_figure", j, references[j], predictions[i], rt[j], positions[j])
        if page_glyphs and any(
            row["reason"] in {"split_merge_overlap_ambiguity", "no_unambiguous_geometry_match"}
            for row in output
        ):
            _label_merges(
                references,
                predictions,
                rb,
                pb,
                intersections,
                rt,
                positions,
                output,
                glyphs=page_glyphs,
                rounded=True,
            )
        for i, j, members, target, geometry in word_groups.adjacent_splits(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _accept_overlap(
                output[i], "adjacent_word_split", j, references[j], predictions[i], rt[j], positions[j]
            )
            _score_split(target, references[target], members, geometry, predictions, rt, positions, output)
            for k in members:
                output[k]["overlap_rule"] = "adjacent_word_split"
        for i, j in short_headings.pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "short_heading", j, references[j], predictions[i], rt[j], positions[j])
        for i, j in stacked_pairs.candidates(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "stacked_pair", j, references[j], predictions[i], rt[j], positions[j])
        for i, members, geometry, counts in word_groups.stacked_merges(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i].update(overlap_rule="stacked_merge", words_per_reference=counts)
        for i, members, j, geometry in stacked_tables.groups(
            references, predictions, rb, pb, intersections, rt, output, native_parts
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "stacked_tables"
            _accept_overlap(
                output[i + 1], "stacked_tables", j, references[j], predictions[i + 1], rt[j], positions[j]
            )
        for i, members, geometry, neighbors in stacked_tables.sections(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "table_sections"
            for k, j in neighbors:
                _accept_overlap(
                    output[k], "table_sections", j, references[j], predictions[k], rt[j], positions[j]
                )
        for members, j, geometry in overlapping_rows.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            if geometry:
                _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
                for i in members:
                    output[i]["overlap_rule"] = "overlapping_rows"
            else:
                i = members[0]
                _accept_overlap(
                    output[i], "overlapping_rows", j, references[j], predictions[i], rt[j], positions[j]
                )
        for i, j in stacked_pairs.edge_pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "edge_pair", j, references[j], predictions[i], rt[j], positions[j])
        for i, j in stacked_pairs.anchored_rows(
            references, predictions, rb, pb, intersections, rt, output, native_parts
        ):
            _accept_overlap(output[i], "anchored_rows", j, references[j], predictions[i], rt[j], positions[j])
        for i, j in nested_blocks.illustrated_headings(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _accept_overlap(
                output[i], "illustrated_heading", j, references[j], predictions[i], rt[j], positions[j]
            )
        for i, j, rule in nested_blocks.figure_captions(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])
        for split, i, members, geometry, rule in isolated_groups.groups(
            references, predictions, rb, pb, intersections, rt, output, _literal
        ):
            if split:
                _score_split(i, references[i], members, geometry, predictions, rt, positions, output)
                for k in members:
                    output[k]["overlap_rule"] = rule
            else:
                _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
                output[i]["overlap_rule"] = rule
        for i, j, rule in distinct_blocks.pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])
        for i, members, geometry, k, j in isolated_groups.signed_groups(
            references, predictions, rb, pb, intersections, rt, output, _literal
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "signed_rows"
            _accept_overlap(output[k], "signature", j, references[j], predictions[k], rt[j], positions[j])
        for i, members, geometry in framed_text.groups(
            references, predictions, rb, pb, intersections, rt, output, _literal
        ):
            if geometry:
                _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
                output[i]["overlap_rule"] = "framed_text"
            else:
                j = members[0]
                _accept_overlap(
                    output[i], "framed_text", j, references[j], predictions[i], rt[j], positions[j]
                )
        for members, j, geometry, i, k in anchored_splits.row_splits(
            references, predictions, rb, pb, intersections, rt, output, _literal
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            for n in members:
                output[n]["overlap_rule"] = "anchored_row_split"
            _accept_overlap(
                output[i], "anchored_row_split", k, references[k], predictions[i], rt[k], positions[k]
            )
        for i, members, geometry in signature_groups.groups(
            references, predictions, rb, pb, intersections, rt, output, _literal
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "embedded_signature"
        captions = panel_captions.pairs(
            references, predictions, rb, pb, intersections, rt, output, word_panels=table_rows
        )
        if table_rows:
            captions = chain(captions, panel_fragments.pairs(references, predictions, rb, pb, rt, output))
        for i, j, line, rule in captions:
            output[i].pop("reading", None)
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])
            line_iou = overlap(line, rb[j])[0]
            output[i]["support"] = dict(
                source=rule,
                boxes=[line],
                ious=[line_iou],
                parent_iou=intersections[i][j][0],
                envelope_iou=line_iou,
            )
        for j, members, blanks, evidence in printed_fields.groups(
            references, predictions, rb, pb, intersections, printed, output, page_glyphs
        ):
            _score_field(j, references[j], members, blanks, evidence, predictions, rt, positions, output)
        for members, j, geometry, parts in printed_words.groups(
            references, predictions, rb, pb, intersections, printed, output, load_print
        ):
            if geometry:
                _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
                proof = printed_splits.split_evidence(
                    [pb[i] for i in members], rb[j], list(map(_bounds, parts)), parts
                )
                for i in members:
                    output[i].update(overlap_rule="printed_words", split_evidence=proof)
            else:
                i = members[0]
                _accept_overlap(
                    output[i], "printed_words", j, references[j], predictions[i], rt[j], positions[j]
                )
        for i, j in printed_margins.pairs(
            references, predictions, rb, pb, intersections, printed, output, load_print
        ):
            _accept_overlap(
                output[i], "printed_margins", j, references[j], predictions[i], rt[j], positions[j]
            )
        for i, members, geometry in table_parts.groups(
            references, predictions, rb, pb, intersections, rt, output, native_parts
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "table_parts"
        for i, j in footer_markers.pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "footer_marker", j, references[j], predictions[i], rt[j], positions[j])
        for i, j in scan_rows.pairs(references, predictions, rb, pb, intersections, rt, output, load_print):
            _accept_overlap(output[i], "scan_rows", j, references[j], predictions[i], rt[j], positions[j])
        for members, j, geometry in scan_anchors.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            if geometry:
                _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
                for i in members:
                    output[i]["overlap_rule"] = "scan_anchor"
            else:
                i = members[0]
                _accept_overlap(
                    output[i], "scan_anchor", j, references[j], predictions[i], rt[j], positions[j]
                )
        for i, j in figure_labels.pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "figure_labels", j, references[j], predictions[i], rt[j], positions[j])
        for i in nested_blocks.split_figure_text(references, predictions, rb, pb, intersections, output):
            output[i]["reason"] = "split_figure_text"
    if geometry_eligible and local_blocks:
        for i, j, proof in native_geometry.pairs(
            references, predictions, rb, pb, intersections, rt, pt, output
        ):
            _accept_overlap(output[i], proof["source"], j, references[j], predictions[i], rt[j], positions[j])
            output[i]["support"] = proof
        for members, j, geometry in spaced_rows.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            for i in members:
                output[i]["overlap_rule"] = "spaced_rows"
    if geometry_eligible and table_rows:
        for i, j in list_rows.pairs(references, predictions, rb, pb, intersections, rt, output, load_print):
            _accept_overlap(output[i], "list_row", j, references[j], predictions[i], rt[j], positions[j])
        for i in panel_captions.figure_text(references, predictions, rb, pb, intersections, output):
            output[i]["reason"] = "split_figure_text"
    if geometry_eligible and spatial and local_blocks:
        for i, j, rule in spatial_blocks.pairs(
            references, predictions, rb, pb, intersections, rt, output, native_parts
        ):
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])
        for split, i, members, geometry, rule in spatial_blocks.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            interrupted = members[-1] - members[0] + 1 != len(members)
            if split:
                _score_split(i, references[i], members, geometry, predictions, rt, positions, output)
                for k in members:
                    output[k]["overlap_rule"] = rule
                    if interrupted:
                        output[k]["reason"] = "interleaved_split_match"
            else:
                _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
                output[i]["overlap_rule"] = rule
                if interrupted:
                    output[i]["reason"] = "interleaved_reference_match"
    if geometry_eligible and local_blocks and isolated:
        for i, j in isolated_pairs.pairs(
            references, predictions, rb, pb, intersections, rt, output, native_parts
        ):
            _accept_overlap(output[i], "isolated_pair", j, references[j], predictions[i], rt[j], positions[j])
    if geometry_eligible and verified_rows:
        for i, j in overlap_lines.pairs(references, predictions, rb, pb, intersections, rt, output):
            _accept_overlap(output[i], "overlap_lines", j, references[j], predictions[i], rt[j], positions[j])
        for members, j, geometry in code_rows.groups(
            references, predictions, rb, pb, intersections, rt, output
        ):
            _score_split(j, references[j], members, geometry, predictions, rt, positions, output)
            for i in members:
                output[i]["overlap_rule"] = "code_rows"
        for i, members, geometry, proof in pdf_scale.groups(
            references, predictions, rb, pb, output, rt, load_print
        ):
            if len(members) == 1:
                j = members[0]
                _accept_overlap(output[i], "pdf_scale", j, references[j], predictions[i], rt[j], positions[j])
            else:
                _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
                output[i]["overlap_rule"] = "pdf_scale"
            output[i]["scale_evidence"] = proof
    if geometry_eligible and form_groups:
        for i, members, geometry in checkbox_groups.groups(
            references, predictions, rb, pb, intersections, rt, output, load_print
        ):
            _score_merge(i, predictions[i], members, geometry, references, rt, positions, output)
            output[i]["overlap_rule"] = "checkbox_list"
    if geometry_eligible and verified_neighbors and local_blocks:
        for i, j in overlap_lines.pairs(
            references, predictions, rb, pb, intersections, rt, output, padded_text=pt
        ):
            _accept_overlap(output[i], "padded_lines", j, references[j], predictions[i], rt[j], positions[j])
        for i, j, rule in visual_neighbors.pairs(
            references, predictions, rb, pb, intersections, printed, pt, output, load_print, native_parts
        ):
            _accept_overlap(output[i], rule, j, references[j], predictions[i], rt[j], positions[j])
    if geometry_eligible and local_blocks and ordered:
        for i, j in ordered_regions.pairs(
            references, predictions, rb, pb, intersections, printed, native_text, output, load_print
        ):
            _accept_overlap(
                output[i], "ordered_regions", j, references[j], predictions[i], rt[j], positions[j]
            )
    elif geometry_eligible and local_blocks and paragraph_boundaries:
        for pair in stacked_pairs.paragraphs(
            references, predictions, rb, pb, intersections, rt, output, load_print
        ):
            for i in pair:
                _accept_overlap(
                    output[i], "paragraph_boundary", i, references[i], predictions[i], rt[i], positions[i]
                )
    if geometry_eligible and spacing:
        block_spacing.annotate(references, predictions, rb, pb, rt, pt, output)
    if geometry_eligible and selections:
        for i, row in enumerate(output):
            j = row["reference_index"]
            if j is None or row["correctness"] is None:
                continue
            empty = not row["reference_characters"] and not row.get(
                "group_text", row["prediction_characters"]
            )
            if not empty and not (row.get("group_text") and control_only(predictions[i])):
                continue
            chosen = [
                reading_element(references[k], reading)
                for k, reading in zip(
                    row.get("reference_indices", [j]),
                    row.get("reference_readings", [row.get("reading", 0)]),
                    strict=True,
                )
            ]
            parts = [predictions[k] for k in row.get("group_members", [i])]
            if control_states(chosen, parts):
                row.update(correctness=None, reason="unscored_checkbox")
    return output


def alternative_pair(prediction: dict, ground_truth: dict) -> tuple[str, str]:
    def visible(element):
        content = element.get("content") or ""
        if "<table" in content.lower():
            return BeautifulSoup(content, "html.parser").get_text(" ", strip=True)
        return content

    return visible(prediction), visible(ground_truth)


def parsebench(prediction: str, ground_truth: str) -> float | None:
    from parse_bench.evaluation.metrics.parse.text_next import score_text_next

    result = score_text_next(ground_truth, prediction)
    return result.score if result.n_ref else None


def omnidocbench(prediction: str, ground_truth: str, *, normalized_text) -> float | None:
    truth = normalized_text(ground_truth) or ground_truth
    predicted = normalized_text(prediction) or prediction
    return Levenshtein.normalized_similarity(predicted, truth) if truth else None
