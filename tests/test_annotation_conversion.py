import json
from copy import deepcopy
from pathlib import Path

import pytest

from carp.scoring.pulse.api import grade_parse
from carp.study.annotations import annotation_elements


def region(category="paragraph", text="Example", **extra):
    return {"id": "r1", "category": category, "text": text, "bbox": [100, 200, 400, 300], **extra}


def convert(*regions):
    return annotation_elements({"schema_version": "1.1", "regions": list(regions)}, 1)


def score(tmp_path: Path, reference, prediction):
    paths = tmp_path / "truth.json", tmp_path / "prediction.json"
    for path, elements in zip(paths, (reference, prediction), strict=True):
        path.write_text(json.dumps({"elements": elements}))
    return grade_parse(*paths)


@pytest.mark.parametrize("category", ["stamp", "signature"])
def test_transcribed_visuals_are_scored_as_text_instead_of_false_extras(tmp_path, category):
    source = region(category, "RECEIVED")
    reference = convert(source)
    prediction = [{"category": "Text", "content": "RECEIVED", "page": 1, "bbox": reference[0]["bbox"]}]
    assert reference[0]["category"] == "Text"
    assert reference[0]["source_region"] == source
    assert set(score(tmp_path, reference, prediction).values()) == {1.0}


@pytest.mark.parametrize("category", ["stamp", "signature", "figure", "chart"])
def test_untranscribed_visuals_remain_figures(category):
    element = convert(region(category, ""))[0]
    assert element["category"] == "Figure"
    assert element["content"] == ""
    assert element["bbox"] == [0.1, 0.2, 0.4, 0.2, 0.4, 0.3, 0.1, 0.3]


@pytest.mark.parametrize("category", ["figure", "chart"])
def test_visual_text_is_preserved_and_scored_only_for_layout(tmp_path, category):
    element = convert(region(category, "Example plot: 5, 10, 15"))[0]
    assert element["category"] == "Figure"
    assert element["content"] == "Example plot: 5, 10, 15"
    assert element["conversion_warnings"] == [
        {"code": "visual_text_unscored", "message": "Figure geometry is retained. Figure text is unscored."}
    ]
    assert score(tmp_path, [element], [element]) == {"layout": 1.0}


def test_empty_form_field_retains_geometry_but_other_does_not_invent_a_layout_target(tmp_path):
    reference = convert(region("form_field", ""), region("other", "  ", id="r2"))
    assert len(reference) == 2
    assert [element["source_index"] for element in reference] == [0, 1]
    assert [element["content"] for element in reference] == ["", "  "]
    assert "bbox" in reference[0] and "bbox" not in reference[1]
    assert reference[1]["source_region"]["bbox"] == [100, 200, 400, 300]
    assert "empty_other_unscored" in {w["code"] for w in reference[1]["conversion_warnings"]}
    assert score(tmp_path, reference[1:], []) == {}
    assert score(tmp_path, reference, reference)["layout"] == 1.0


@pytest.mark.parametrize(("selected", "mark"), [(True, "[x]"), (False, "[ ]")])
def test_empty_checkboxes_do_not_lose_their_explicit_state(tmp_path, selected, mark):
    reference = convert(region("checkbox", "", selected=selected))
    assert reference[0]["content"] == mark
    assert reference[0]["selected"] is selected
    assert reference[0]["source_region"]["text"] == ""
    prediction = [{**reference[0], "content": mark}]
    assert score(tmp_path, reference, prediction)["checkboxes"] == 1.0


@pytest.mark.parametrize(("selected", "mark"), [(True, "[x]"), (False, "[ ]")])
def test_written_checkbox_is_not_duplicated(tmp_path, selected, mark):
    reference = convert(region("checkbox", f"{mark} Choice", selected=selected))
    assert reference[0]["content"] == f"{mark} Choice"
    prediction = [{**reference[0], "content": "Choice"}]
    assert score(tmp_path, reference, prediction)["checkboxes"] == 1.0


def test_unknown_or_conflicting_checkbox_states_are_not_silently_resolved():
    unknown = convert(region("checkbox", "[?] Choice", selected=None, uncertain=True))[0]
    conflict = convert(region("checkbox", "[ ] Choice", selected=True))[0]
    assert unknown["selected"] is None
    assert unknown["content"] == "[?] Choice"
    assert unknown["uncertain"] is True
    assert {w["code"] for w in unknown["conversion_warnings"]} == {
        "unknown_checkbox_state",
        "reference_uncertainty",
    }
    assert conflict["selected"] is True and conflict["content"] == "[ ] Choice"
    assert "checkbox_state_conflict" in {w["code"] for w in conflict["conversion_warnings"]}


def test_nested_marks_preserve_false_true_and_boxes_without_duplicate_text():
    marks = [
        {"id": "m1", "label": "Alpha", "selected": False, "bbox": [110, 210, 120, 220]},
        {"id": "m2", "label": "Beta", "selected": True, "bbox": [210, 210, 220, 220]},
    ]
    source = region("form_field", "[ ] Alpha [x] Beta", selection_marks=marks)
    original = deepcopy(source)
    element = convert(source)[0]
    assert element["content"] == original["text"]
    assert element["selection_marks"][0]["selected"] is False
    assert element["selection_marks"][1]["selected"] is True
    assert element["selection_marks"][0]["bbox"] == [0.11, 0.21, 0.12, 0.21, 0.12, 0.22, 0.11, 0.22]
    assert element["conversion_warnings"] == []
    element["selection_marks"][0]["label"] = "Changed output"
    element["source_region"]["selection_marks"][0]["label"] = "Changed provenance copy"
    assert source == original


def test_unaligned_table_marks_are_retained_and_reported_without_guessing_cells():
    mark = {"id": "m1", "label": "Choice", "selected": False, "bbox": [110, 210, 120, 220]}
    content = "<table><tr><td>Choice</td><td>Other</td></tr></table>"
    element = convert(region("table", content, selection_marks=[mark]))[0]
    assert element["content"] == content
    assert "cells" not in element
    assert element["selection_marks"][0]["selected"] is False
    assert "unprojected_selection_marks" in {w["code"] for w in element["conversion_warnings"]}


@pytest.mark.parametrize("text", ["x + y = 3", "α ≤ β", r"\[x^{2} + y = 3\]"])
def test_explicit_formula_category_survives_without_a_latex_command(tmp_path, text):
    element = convert(region("formula", text))[0]
    assert element["category"] == "Formula"
    assert element["content"] == text
    assert score(tmp_path, [element], [element])["formulas"] == 1.0


@pytest.mark.parametrize(
    ("category", "text"),
    [
        ("paragraph", "**Bold** and <u>underlined</u>"),
        ("code", r"literal\(x\) **pattern** first_name"),
        ("table", '<table><tr><td colspan="2">**Example**</td></tr></table>'),
    ],
)
def test_existing_markup_and_code_are_preserved(category, text):
    source = region(category, text, uncertain=True, notes="Review this region", custom={"key": "value"})
    element = convert(source)[0]
    assert element["content"] == text
    assert element["source_region"] == source
    assert element["source_id"] == "r1"
    assert element["uncertain"] is True


def test_explicit_heading_level_projects_once_and_preserves_original():
    source = region("section_header", "Example title", heading_level=3)
    element = convert(source)[0]
    assert element["content"] == "### Example title"
    assert element["source_region"]["text"] == "Example title"
    assert (
        convert(region("section_header", "### Example title", heading_level=3))[0]["content"]
        == element["content"]
    )
    with pytest.raises(ValueError, match="conflicts"):
        convert(region("section_header", "## Example title", heading_level=3))


def test_inline_math_projection_is_equivalent_and_keeps_literal_escapes(tmp_path):
    source = region("paragraph", r"Let \(x_1\) be \[y=2\]; reference \[1\], literal \\(z\\).")
    reference = convert(source)
    assert reference[0]["content"] == r"Let $x_1$ be $$y=2$$; reference \[1\], literal \\(z\\)."
    assert reference[0]["source_region"]["text"] == source["text"]
    prediction = [{**reference[0]}]
    assert score(tmp_path, reference, prediction)["words"] == 1.0


@pytest.mark.parametrize(
    "box",
    [[0, 1, 2], [0, 0, 0, 1], [1, 0, 0, 1], [0, 0, 1001, 1], [False, 0, 1, 1], [0, 0, float("nan"), 1]],
)
def test_invalid_annotation_geometry_fails_explicitly(box):
    with pytest.raises(ValueError, match="bbox"):
        convert(region(bbox=box))


@pytest.mark.parametrize("page", [0, -1, True, 1.5, "1"])
def test_invalid_page_is_not_silently_attributed_to_page_one(page):
    with pytest.raises(ValueError, match="page"):
        annotation_elements({"regions": [region()]}, page)


@pytest.mark.parametrize("value", ["false", 0, 1, []])
def test_nonboolean_checkbox_state_is_not_coerced(value):
    with pytest.raises(ValueError, match="selected"):
        convert(region("checkbox", "Choice", selected=value))


def test_unknown_category_and_duplicate_source_id_are_explicit_errors():
    with pytest.raises(ValueError, match="category"):
        convert(region("unknown_kind"))
    with pytest.raises(ValueError, match="unique"):
        convert(region(), region())
