from copy import deepcopy

import pytest
from rapidfuzz.distance import Levenshtein

from carp.study.annotations import annotation_elements
from carp.study.blocks import label_page, normalized, reading_element


def element(text, alternatives, category="paragraph", **metadata):
    region = dict(
        id="r001",
        text=text,
        alternatives=alternatives,
        category=category,
        bbox=[50, 80, 700, 360],
        **metadata,
    )
    return annotation_elements({"regions": [region]}, 2)[0]


def prediction(ref, text):
    return {"category": "Text", "content": text, "bbox": list(ref["bbox"])}


def label(ref, text):
    pred = prediction(ref, text)
    before = deepcopy((ref, pred))
    result = label_page([ref], [pred], geometry_eligible=True)[0]
    assert (ref, pred) == before
    return result


def test_choose_whole_reading_preserving_primary_and_tie_order():
    ref = element("cat", ["dog", "dig", "dog"])
    assert label(ref, "dog")["reading"] == 1
    assert label(ref, "dig")["reading"] == 2
    assert label(ref, "dug")["reading"] == 1
    assert "reading" not in label(ref, "cat")
    assert "reading" not in label(element("dog", ["dig"]), "dug")
    assert "reading" not in label(element("dog", ["<strong>dog</strong>"]), "dog")
    assert label(ref, "dog")["best_iou"] == 1
    assert label(ref, "dog")["reference_index"] == 0


def test_no_word_or_character_mixing():
    ref = element("AB CD", ["EF GH"])
    result = label(ref, "AB GH")
    assert result["correctness"] == Levenshtein.normalized_similarity("AB CD", "AB GH")
    assert "reading" not in result
    assert result["correctness"] < 1


def test_normalized_similarity_not_distance_and_updated_lengths():
    result = label(element("ab", ["abcdxyz"]), "abcd")
    assert result["reading"] == 1
    assert result["reference_characters"] == 7
    assert result["prediction_characters"] == 4
    assert result["correctness"] == Levenshtein.normalized_similarity("abcdxyz", "abcd")


def test_alternate_reuses_annotation_conversion_and_its_own_marker_context():
    ref = element("Old heading", ["<b>New heading</b>"], "section_header", heading_level=2)
    alt = reading_element(ref, 1)
    assert alt["content"].startswith("## ")
    assert alt["page"] == ref["page"]
    assert alt["bbox"] == ref["bbox"]
    assert alt["source_id"] == ref["source_id"]
    assert alt["source_region"]["text"] == "<b>New heading</b>"
    assert normalized(alt, reference=alt) == "New heading"
    assert label(ref, "New heading")["correctness"] == 1
    ref = element("Dish", ["<sup>*</sup>ROAST OSTRICH."], "list_item")
    result = label(ref, "• ROAST OSTRICH.")
    assert result["correctness"] == 1 and result["reading"] == 1
    assert label(ref, "ROAST OSTRICH.")["correctness"] < 1
    assert label(ref, "• Roast Ostrich.")["correctness"] < 1


@pytest.mark.parametrize(
    ("ref", "reason"),
    [
        (element("text", ["alternate"], uncertain=True), "uncertain_reference"),
        (element("", ["alternate"]), "nontext_or_empty_reference"),
        (element("x", ["alternate"], "formula"), "nontext_or_empty_reference"),
    ],
)
def test_alternatives_do_not_override_exclusions(ref, reason):
    result = label(ref, "alternate")
    assert result["reason"] == reason
    assert result["correctness"] is None and "reading" not in result


def test_geometry_and_content_exclusions_remain_unchanged():
    ref = element("cat", ["dog"])
    pred = prediction(ref, "dog")
    for verified, preds in (
        (False, [pred]),
        (True, [dict(pred, category="Figure")]),
        (True, [dict(pred, bbox=None)]),
        (True, [dict(pred, bbox=[0, 0, 0.01, 0, 0.01, 0.01, 0, 0.01])]),
        (True, [pred, pred]),
    ):
        for row in label_page([ref], preds, geometry_eligible=verified):
            assert row["correctness"] is None and "reading" not in row
    empty = label(element("cat", ["", " ", "<em></em>"]), "")
    assert empty["correctness"] == 0 and "reading" not in empty


@pytest.mark.parametrize("options", ["dog", [123], [{"text": "dog"}]])
def test_reject_malformed_readings(options):
    with pytest.raises(ValueError, match="alternatives"):
        label(element("cat", options), "dog")
