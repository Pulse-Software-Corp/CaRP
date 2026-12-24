import json
from copy import deepcopy

import pytest

from carp.scoring.pulse.api import grade_parse
from carp.scoring.pulse.conversion import convert_file
from carp.scoring.pulse.conversion.providers import provider_elements


def codes(element):
    return {warning["code"] for warning in element.get("conversion_warnings", [])}


def test_pulse_keeps_native_content_cells_and_false_state_without_mutating_input():
    native = {
        "elements": [
            {
                "category": "Table",
                "content": "<table><tr><td>Option</td></tr></table>",
                "page": 1,
                "cells": [{"selected": False}],
                "selected": False,
            }
        ]
    }
    before = deepcopy(native)
    result = provider_elements("pulse", {"native_response": native})
    assert native == before
    assert result[0]["cells"] == [{"selected": False}]
    assert result[0]["selected"] is False
    assert result[0]["content"] == native["elements"][0]["content"]
    assert result[0]["source_item"] == native["elements"][0]


def test_native_and_runner_envelopes_are_equivalent():
    raw = {"elements": [{"category": "Text", "content": "**Label**", "page": 2}]}
    direct = provider_elements("pulse", raw)
    assert direct == provider_elements("pulse", {"raw_output": raw})
    assert direct == provider_elements("pulse", {"raw_output": {"native_response": raw}})
    assert direct[0]["content"] == "**Label**"


@pytest.mark.parametrize("kind", ["Stamp", "Signature"])
def test_transcribed_pulse_visual_marks_are_text_without_a_duplicate_box(kind):
    raw = {
        "elements": [
            {"category": kind, "content": "APPROVED", "page": 1},
            {"category": kind, "content": "", "page": 1},
        ]
    }
    result = provider_elements("pulse", raw)
    assert [element["category"] for element in result] == ["Text", "Figure"]
    assert result[0]["source_item"]["category"] == kind


@pytest.mark.parametrize(
    "existing",
    [
        [],
        ["visual_text_unscored"],
        ["v2_visual_text_unscored"],
        ["v2_visual_text_unscored", "visual_text_unscored"],
        ["visual_text_unscored", "v2_visual_text_unscored"],
    ],
)
def test_pulse_reconversion_reports_figure_text_once_and_preserves_source(tmp_path, existing):
    other = {"code": "custom_visual_text_unscored", "message": "Provider note"}
    element = {
        "category": "Figure",
        "content": "Plot",
        "page": 1,
        "conversion_warnings": [other, *({"code": code, "message": "Earlier wording"} for code in existing)],
    }
    source, output = tmp_path / "source.json", tmp_path / "converted.json"
    source.write_text(json.dumps({"elements": [element]}))
    summary = convert_file("pulse", source, output)
    converted = json.loads(output.read_text())
    [figure] = converted["elements"]
    warning = {
        "code": "visual_text_unscored",
        "message": "Figure geometry is retained. Figure text is unscored.",
    }
    assert figure["conversion_warnings"] == [other, warning]
    assert figure["source_item"] == element
    assert summary["warnings"] == {other["code"]: 1, warning["code"]: 1}
    [again] = provider_elements("pulse", converted)
    assert again["conversion_warnings"] == [other, warning]


def test_explicit_empty_results_remain_empty():
    assert provider_elements("pulse", {"elements": []}) == []


@pytest.mark.parametrize(
    "raw",
    [None, {}, {"raw_output": "output.json"}, {"native_response": None}, {"elements": {}}, {"elements": [1]}],
)
def test_missing_or_unmaterialized_data_is_not_silently_treated_as_empty(raw):
    with pytest.raises(ValueError):
        provider_elements("pulse", raw)


def test_unknown_provider_is_not_assumed_to_be_pulse():
    with pytest.raises(ValueError, match="Unknown provider"):
        provider_elements("other", {"elements": []})


@pytest.mark.parametrize("page", [None, 0, -1, 2.5, True, "1"])
def test_bad_pages_are_flagged_without_erasing_content_or_inventing_geometry(page):
    item = {"category": "Text", "content": "Keep me", "page": page}
    [result] = provider_elements("pulse", {"elements": [item]})
    assert result["content"] == item["content"]
    assert "bbox" not in result
    assert codes(result) == {"page_unavailable"}
    [again] = provider_elements("pulse", {"elements": [result]})
    assert len(again["conversion_warnings"]) == 1


def test_source_order_and_original_objects_are_preserved():
    items = [{"category": "Text", "content": text, "page": 3.0} for text in ("First", "Second")]
    before = deepcopy(items)
    result = provider_elements("pulse", {"elements": items})
    for index, element in enumerate(result):
        assert element["source_index"] == index
        assert element["source_path"] == f"/elements/{index}"
        assert element["source_item"] == items[index]
        assert element["page"] == 3
        assert "page_unavailable" not in codes(element)
        element["source_item"]["content"] = "changed"
    assert items == before


@pytest.mark.parametrize("prefix", ["* ", "- ", "2. "])
@pytest.mark.parametrize("selected", [True, False])
def test_native_checkbox_follows_list_prefix_without_extra_word_penalty(tmp_path, prefix, selected):
    expected_content = prefix + ("[x] " if selected else "[ ] ") + "Option"
    truth = {"elements": [{"category": "List-item", "content": expected_content, "page": 1}]}
    result = provider_elements("pulse", truth)
    assert result[0]["content"] == expected_content
    truth_path, prediction_path = tmp_path / "truth.json", tmp_path / "prediction.json"
    truth_path.write_text(json.dumps(truth))
    prediction_path.write_text(json.dumps({"elements": result}))
    scores = grade_parse(truth_path, prediction_path)
    assert scores["words"] == scores["checkboxes"] == 1
