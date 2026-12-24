from copy import deepcopy

import pytest
from rapidfuzz.distance import Levenshtein

from carp.study.block_wraps import compare
from carp.study.blocks import label_page, normalized


def block(text, left=0, right=1, **extra):
    return dict(page=1, category="Text", content=text, bbox=[left, 0, right, 0, right, 1, left, 1], **extra)


@pytest.mark.parametrize(
    "wrapped,plain",
    [
        ("Cross-\nborder sales.", "Cross-border sales."),
        ("Air-\nBalloon flight", "Air-Balloon flight"),
        ("THE WIND- \r\n  MILL!", "THE WINDMILL!"),
        ("An exam‐\nple here.", "An example here."),
        ("Two appli-\ncations for self-\nservice", "Two applications for self-service"),
    ],
)
def test_explicit_wraps_match_either_exact_spelling_symmetrically(wrapped, plain):
    for ref, pred in ((block(wrapped), block(plain)), (block(plain), block(wrapped))):
        before = deepcopy((ref, pred))
        (old,) = label_page([ref], [pred], geometry_eligible=True, policy="word_splits_v13")
        (row,) = label_page([ref], [pred], geometry_eligible=True)
        assert old["correctness"] < 1 and row["correctness"] == 1
        assert old["best_iou"] == row["best_iou"]
        assert row["reference_characters"] == row["prediction_characters"] == len(plain)
        assert compare([ref], [pred], normalized(ref), normalized(pred)) == (plain, plain)
        assert (ref, pred) == before


@pytest.mark.parametrize(
    "raw,other",
    [
        ("wind-mill", "windmill"),
        ("wind- mill", "windmill"),
        ("wind-\n\nMill", "windMill"),
        ("wind-\nMill", "windmill"),
        ("wind-\nMill", "windMilk"),
        ("wind-\nMill", "wind Mill"),
        ("Wind—\nMill", "WindMill"),
        ("Wind--\nMill", "WindMill"),
        ("A-\nBox", "ABox"),
        ("40-\n50", "4050"),
        ("https://vendor.test/long-\nName", "https://vendor.test/longName"),
        ("long-\nName@example.com", "longName@example.com"),
        ("long-\nName.org", "longName.org"),
        ("long-\nName long- Name", "longName long- Name"),
        ("long-\nName", "longName longName"),
        ("`long-\nName`", "`longName`"),
    ],
)
def test_unproven_or_different_tokens_are_unchanged(raw, other):
    ref, pred = block(raw), block(other)
    left, right = normalized(ref), normalized(pred)
    assert left != right
    assert compare([ref], [pred], left, right) == (left, right)
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == pytest.approx(Levenshtein.normalized_similarity(left, right))


@pytest.mark.parametrize(
    "metadata", [dict(category="Code"), dict(source_category="math"), dict(category="Table")]
)
def test_one_literal_side_protects_both_sides(metadata):
    ref, pred = block("North-\nWest"), block("NorthWest")
    for index in (0, 1):
        (ref, pred)[index].update(metadata)
        (previous,) = label_page([ref], [pred], geometry_eligible=True, policy="word_splits_v13")
        (current,) = label_page([ref], [pred], geometry_eligible=True)
        assert previous == current and current["correctness"] < 1
        ref, pred = block("North-\nWest"), block("NorthWest")


def test_wrap_cleanup_preserves_other_errors_and_alternate_reading():
    ref = block("Unrelated", alternatives=["A cross-\nborder trip."])
    pred = block("A cross-border trap.")
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert row["reading"] == 1
    assert row["reference_characters"] == len("A cross-border trip.")
    assert row["correctness"] == pytest.approx(1 - 1 / len("A cross-border trip."))


def test_split_and_merge_show_only_the_scored_spelling():
    parts = [block("Cross-\nborder", 0, 0.5), block("sales", 0.5, 1)]
    whole = block("Cross-border sales")
    rows = label_page([whole], parts, geometry_eligible=True)
    assert all(row["group_text"] == whole["content"] and row["correctness"] == 1 for row in rows)
    (merged,) = label_page(parts, [whole], geometry_eligible=True)
    assert merged["reference_text"] == merged["prediction_text"] == whole["content"]
    assert merged["correctness"] == 1
