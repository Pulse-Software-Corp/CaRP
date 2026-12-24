from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from carp.scoring.pulse.text.clean import text as graded_text
from carp.scoring.pulse.text.tokens import EMPTY, TICKED

_CATEGORIES = {
    "title": "Title",
    "section_header": "Section-header",
    "paragraph": "Text",
    "code": "Text",
    "form_field": "Text",
    "other": "Text",
    "list_item": "List-item",
    "checkbox": "List-item",
    "table": "Table",
    "caption": "Caption",
    "footnote": "Footnote",
    "page_header": "Page-header",
    "page_footer": "Page-footer",
    "formula": "Formula",
    "chart": "Figure",
    "figure": "Figure",
    "stamp": "Figure",
    "signature": "Figure",
}
_HEADINGS = {"title", "section_header"}
_TRANSCRIBED_VISUALS = {"stamp", "signature"}
_HEADING = re.compile(r"^\s*(#{1,6})\s+")
_MATH_DELIMITER = re.compile(r"\\[()\[\]]")
_MATH_CONTENT = re.compile(r"\\[A-Za-z]+|[\^=]|(?<![A-Za-z0-9_])[A-Za-z]_")


def annotation_elements(annotation: Mapping[str, Any], page: int) -> list[dict[str, Any]]:
    if type(page) is not int or page < 1:
        raise ValueError("Annotation page must be a positive integer.")
    if not isinstance(annotation, Mapping) or not isinstance(annotation.get("regions"), list):
        raise ValueError("Annotation must contain a regions list.")
    elements = []
    identifiers = set()
    for index, region in enumerate(annotation["regions"]):
        if not isinstance(region, Mapping):
            raise ValueError(f"Region {index} must be an object.")
        identifier = region.get("id")
        if identifier is not None:
            if not isinstance(identifier, str) or not identifier or identifier in identifiers:
                raise ValueError(f"Region {index} must have a unique nonempty string ID.")
            identifiers.add(identifier)
        elements.append(_element(region, page, index))
    return elements


def _element(region: Mapping[str, Any], page: int, index: int) -> dict[str, Any]:
    kind, original = region.get("category"), region.get("text")
    if not isinstance(kind, str) or kind not in _CATEGORIES:
        raise ValueError(f"Region {index} has an unsupported annotation category.")
    if not isinstance(original, str):
        raise ValueError(f"Region {index} text must be a string.")
    selected = region.get("selected")
    if selected is not None and type(selected) is not bool:
        raise ValueError(f"Region {index} selected must be true, false, or null.")
    warnings: list[dict[str, str]] = []
    category = _CATEGORIES[kind]
    if kind in _TRANSCRIBED_VISUALS and original.strip():
        category = "Text"
    content = original if kind in {"code", "formula", "figure", "chart"} else _inline_math(original)
    if kind in _HEADINGS:
        content = _heading(content, region.get("heading_level"), index)
    if kind == "checkbox":
        marks = _mark_states(content)
        if selected is None:
            _warn(warnings, "unknown_checkbox_state", "Unknown checkbox state is not a negative label.")
        elif marks and (len(marks) != 1 or marks[0] is not selected):
            _warn(warnings, "checkbox_state_conflict", "Written and structured checkbox states disagree.")
        elif not content.strip():
            content = "[x]" if selected else "[ ]"
    if category == "Figure" and original.strip():
        warn_visual_text(warnings)
    if region.get("uncertain") is True:
        _warn(warnings, "reference_uncertainty", "The source region is marked uncertain.")

    result: dict[str, Any] = {
        "category": category,
        "content": content,
        "page": page,
        "bbox": _box(region.get("bbox"), f"Region {index}"),
        "source_index": index,
        "source_category": kind,
        "source_region": deepcopy(dict(region)),
        "conversion_warnings": warnings,
    }
    if kind == "other" and not original.strip():
        result.pop("bbox")
        _warn(
            warnings,
            "empty_other_unscored",
            "An empty other region may be a placeholder or a visual. Its source box stays unscored.",
        )
    if kind == "form_field" and not original.strip():
        _warn(
            warnings, "empty_form_field_geometry_only", "An empty form field has geometry but no text target."
        )
    if "id" in region:
        result["source_id"] = region["id"]
    if "selected" in region:
        result["selected"] = selected
    if "uncertain" in region:
        result["uncertain"] = region["uncertain"]
    if "heading_level" in region:
        result["heading_level"] = region["heading_level"]
    if "selection_marks" in region:
        result["selection_marks"] = _selection_marks(region["selection_marks"], page, index)
        if result["selection_marks"]:
            states = [mark.get("selected") for mark in result["selection_marks"]]
            if None in states or Counter(states) != Counter(_mark_states(content)):
                _warn(
                    warnings,
                    "unprojected_selection_marks",
                    "Nested checkbox states lack a clear text or cell mapping. Metadata is retained.",
                )
    return result


def _box(value: Any, owner: str) -> list[float]:
    if not isinstance(value, list | tuple) or len(value) != 4:
        raise ValueError(f"{owner} bbox must contain four XYXY coordinates.")
    if any(type(v) not in {int, float} or not math.isfinite(v) or not 0 <= v <= 1000 for v in value):
        raise ValueError(f"{owner} bbox coordinates must be finite numbers in [0, 1000].")
    left, top, right, bottom = (v / 1000 for v in value)
    if right <= left or bottom <= top:
        raise ValueError(f"{owner} bbox must have positive area.")
    return [left, top, right, top, right, bottom, left, bottom]


def _selection_marks(value: Any, page: int, index: int) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"Region {index} selection_marks must be a list.")
    result = []
    for offset, mark in enumerate(value):
        if not isinstance(mark, Mapping):
            raise ValueError(f"Region {index} selection mark {offset} must be an object.")
        selected = mark.get("selected")
        if selected is not None and type(selected) is not bool:
            raise ValueError(f"Region {index} selection mark {offset} has an invalid selected state.")
        result.append(
            {
                **deepcopy(dict(mark)),
                "bbox": _box(mark.get("bbox"), f"Region {index} selection mark {offset}"),
                "page": page,
            }
        )
    return result


def _heading(content: str, level: Any, index: int) -> str:
    if level is None:
        return content
    if type(level) is not int or not 1 <= level <= 6:
        raise ValueError(f"Region {index} heading_level must be an integer in [1, 6].")
    existing = _HEADING.match(content)
    if existing:
        if len(existing.group(1)) != level:
            raise ValueError(f"Region {index} heading_level conflicts with its written heading.")
        return content
    return f"{'#' * level} {content}" if content.strip() else content


def _mark_states(content: str) -> list[bool]:
    return [mark == TICKED for mark in graded_text(content, "Text") if mark in {TICKED, EMPTY}]


def _warn(warnings: list[dict[str, str]], code: str, message: str) -> None:
    warnings.append({"code": code, "message": message})


def warn_visual_text(warnings: list[dict[str, str]]) -> None:
    code = "visual_text_unscored"
    message = "Figure geometry is retained. Figure text is unscored."
    matches = [i for i, warning in enumerate(warnings) if re.sub(r"^v[0-9]+_", "", warning["code"]) == code]
    if not matches:
        _warn(warnings, code, message)
        return
    warnings[matches[0]].update(code=code, message=message)
    for i in reversed(matches[1:]):
        del warnings[i]


def _inline_math(content: str) -> str:
    tokens = []
    for match in _MATH_DELIMITER.finditer(content):
        start = match.start()
        while start and content[start - 1] == "\\":
            start -= 1
        if (match.start() - start) % 2 == 0:
            tokens.append(match)
    stack: list[int] = []
    pairs = []
    closers = {r"\(": r"\)", r"\[": r"\]"}
    for position, match in enumerate(tokens):
        if match.group() in closers:
            stack.append(position)
        elif stack and closers[tokens[stack[-1]].group()] == match.group():
            opened = stack.pop()
            if not stack and position == opened + 1:
                pairs.append((tokens[opened], match))
    pieces, offset = [], 0
    for left, right in pairs:
        inner = content[left.end() : right.start()]
        if not inner.strip() or (left.group() == r"\[" and not _MATH_CONTENT.search(inner)):
            continue
        delimiter = "$" if left.group() == r"\(" else "$$"
        pieces.extend((content[offset : left.start()], delimiter, inner, delimiter))
        offset = right.end()
    return "".join((*pieces, content[offset:]))
