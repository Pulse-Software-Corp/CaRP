import numpy as np
import pytest

from carp.study.blocks import GROUP_POLICY, LEGACY_POLICY, SPLIT_POLICY, label_page
from carp.study.statistics import common_regions


def line(text, top=0, bottom=1, **extra):
    return dict(content=text, bbox=[0, top, 1, top, 1, bottom, 0, bottom], **extra)


def test_signature_is_one_label_in_annotation_order():
    refs = [
        line("Unrelated", 2, 3),
        line("Pentru Comisie", 0, 0.25),
        line("Președinta", 0.375, 0.625),
        line("Marina VON DER SONNE", 0.75, 1),
    ]
    pred = line(" *Pentru Comisie*\n*Președinta*\nMarina VON DER SONNE", confidence=0.01)
    assert GROUP_POLICY == "bidirectional_groups_v3"
    (row,) = label_page(refs, [pred], geometry_eligible=True)
    assert row["reason"] == "consecutive_reference_match"
    assert row["reference_index"] == 1
    assert row["reference_indices"] == [1, 2, 3]
    assert row["reference_readings"] == [0, 0, 0]
    assert row["best_iou"] == 0.25
    assert row["group_iou"] == 1
    assert row["group_coverage"] == 0.75
    expected = "Pentru Comisie Președinta Marina VON DER SONNE"
    assert row["reference_text"] == row["prediction_text"] == expected
    assert row["reference_characters"] == row["prediction_characters"] == len(expected)
    assert row["correctness"] == 1
    pred["confidence"] = 1
    assert label_page(refs, [pred], geometry_eligible=True) == [row]
    assert label_page(refs, [pred], geometry_eligible=False)[0]["correctness"] is None
    for policy in (SPLIT_POLICY, LEGACY_POLICY):
        assert label_page(refs, [pred], geometry_eligible=True, policy=policy)[0]["correctness"] is None

    pred["content"] = expected.replace("VON", "Von")
    (changed,) = label_page(refs, [pred], geometry_eligible=True)
    assert changed["correctness"] == pytest.approx(1 - 2 / len(expected))
    (reordered,) = label_page(refs[::-1], [pred], geometry_eligible=True)
    assert reordered["reference_text"] == "Marina VON DER SONNE Președinta Pentru Comisie"
    assert reordered["correctness"] < changed["correctness"]


def test_merge_chooses_whole_readings_per_reference():
    refs = [
        line("Red cat", 0, 0.5, alternatives=["Blue dog"]),
        line("sleeps", 0.5, 1, alternatives=["rests", "runs"]),
    ]
    (row,) = label_page(refs, [line("Blue dog runs")], geometry_eligible=True)
    assert row["reference_readings"] == [1, 2]
    assert row["reference_text"] == "Blue dog runs"
    assert row["correctness"] == 1
    (mixed,) = label_page(refs, [line("Blue cat runs")], geometry_eligible=True)
    assert mixed["reference_text"] in {"Red cat runs", "Blue dog runs"}
    assert mixed["correctness"] < 1


@pytest.mark.parametrize(
    "refs",
    [
        [line("A", 0, 0.5), line("B", 0.5, 1, uncertain=True)],
        [line("A", 0, 0.5), line("B", 0.5, 1, category="Figure")],
        [line("A", 0, 0.5), line("", 0.5, 1)],
        [line("A", 0, 0.5), line("X", 2, 3), line("B", 0.5, 1)],
        [line("A", 0, 0.5), dict(content="X"), line("B", 0.5, 1)],
        [line("A", 0, 0.5), line("A", 0, 0.5), line("B", 0.5, 1)],
        [line("A", 0, 0.6), line("B", 0.4, 1)],
        [line("A", 0, 0.1), line("B", 0.9, 1)],
        [line("A", 0, 0.2), line("B", 0.2, 0.45)],
        [line("A", 0, 0.5), line("B", 0.5, 1.2)],
    ],
)
def test_no_merge_for_unusable_nonconsecutive_or_ambiguous_refs(refs):
    (row,) = label_page(refs, [line("A B")], geometry_eligible=True)
    assert row["correctness"] is None
    assert row["reference_index"] is None


def test_competing_predictions_and_nontext_cannot_claim_a_group():
    refs = [line("A", 0, 0.5), line("B", 0.5, 1)]
    for predictions in ([line("A B"), refs[0]], [line("A B", category="Figure")]):
        rows = label_page(refs, predictions, geometry_eligible=True)
        assert all(row["correctness"] is None for row in rows)
    split = label_page([line("A B")], refs, geometry_eligible=True, policy=SPLIT_POLICY)
    assert label_page([line("A B")], refs, geometry_eligible=True) == split
    assert [row["correctness"] for row in split] == [1, 1]


def test_merged_blocks_are_pooled_only_and_missing_region_is_still_invalid():
    arrays = dict(d=np.zeros(2, dtype=int), c=np.ones(2), pulse=np.ones(2), region=np.array([-2, 7]))
    other = dict(arrays, region=np.array([-2, 7]))
    assert common_regions({"a": arrays, "b": other}) == [7]
    arrays["region"][0] = -1
    with pytest.raises(ValueError, match="region"):
        common_regions({"a": arrays, "b": other})


def test_merge_keeps_ambiguous_readings_bounded_and_marker_positions_local():
    refs = [line("abc", i, i + 1, alternatives=["ABC"]) for i in range(9)]
    (result,) = label_page(refs, [line(" ".join(["ABC"] * 9), bottom=9)], geometry_eligible=True)
    assert result["reference_readings"] == [1] * 9
    assert result["correctness"] == 1
    notes = [line("Title", 0, 0.5), line("* Note", 0.5, 1, category="Footnote")]
    (result,) = label_page(notes, [line("Title\n• Note")], geometry_eligible=True)
    assert result["correctness"] == 1 and result["reference_text"] == "Title * Note"
    (result,) = label_page(notes, [line("Title\nNote")], geometry_eligible=True)
    assert result["correctness"] < 1


def test_merged_text_keeps_romanian_case_and_normalizes_canonical_unicode():
    refs = [line("În", 0, 0.5), line("vigoare", 0.5, 1)]
    for content, expected in [("I\u0302n vigoare", 1), ("în vigoare", 0.9)]:
        (row,) = label_page(refs, [line(content)], geometry_eligible=True)
        assert row["correctness"] == pytest.approx(expected)
