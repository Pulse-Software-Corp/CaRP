from copy import deepcopy

import pytest

from carp.study.blocks import label_page, overlap, rectangle
from carp.study.nested_blocks import pairs


def block(role, text, x, y, r, b):
    return dict(category=role, content=text, page=1, bbox=[x, y, r, y, r, b, x, b])


def wrapped(*, words=False):
    refs = [
        block("Title", "Map key", 0.10, 0.10, 0.43, 0.15),
        block("Text", "Refer to", 0.49, 0.10, 0.91, 0.15),
        block("Text", "the legend.", 0.09, 0.16, 0.91, 0.21),
    ]
    preds = [dict(refs[0]), block("Text", "Refer to the legend.", 0.09, 0.10, 0.91, 0.21)]
    if words:
        preds[0]["support"] = dict(
            source="word_boxes", boxes=[[0.1, 0.1, 0.26, 0.15], [0.27, 0.1, 0.43, 0.15]]
        )
        preds[1]["support"] = dict(
            source="word_boxes",
            boxes=[
                [0.49, 0.1, 0.62, 0.15],
                [0.63, 0.1, 0.91, 0.15],
                [0.09, 0.16, 0.46, 0.21],
                [0.47, 0.16, 0.91, 0.21],
            ],
        )
    return refs, preds


def candidates(refs, preds, claimed=False):
    rows = label_page(refs, preds, geometry_eligible=True, policy="printed_groups_v11")
    if claimed:
        rows[1].update(reference_index=1, reference_indices=[1, 0], correctness=1)
    rb, pb = list(map(rectangle, refs)), list(map(rectangle, preds))
    intersections = [[overlap(p, r) for r in rb] for p in pb]
    return list(pairs(refs, preds, rb, pb, intersections, rows))


@pytest.mark.parametrize("words,rule", [(False, "nested_heading"), (True, "disjoint_words")])
def test_nested_pair_keeps_native_text_and_confidence_blind_geometry(words, rule):
    refs, preds = wrapped(words=words)
    if words:
        refs[0]["category"] = preds[0]["category"] = "Text"
    preds[0].update(content="XYZ", confidence=1)
    before = deepcopy((refs, preds))
    assert candidates(refs, preds) == [(0, 0, rule)]
    assert not candidates(refs, preds, claimed=True)
    assert label_page(refs, preds, geometry_eligible=False)[0]["correctness"] is None
    old = label_page(refs, preds, geometry_eligible=True, policy="printed_groups_v11")
    assert old[0]["reason"] == "split_merge_overlap_ambiguity"
    row = label_page(refs, preds, geometry_eligible=True)[0]
    assert row["reference_index"] == 0 and row["overlap_rule"] == rule and row["correctness"] == 0
    assert (refs, preds) == before
    preds[0].update(content="Map key", confidence=0)
    assert label_page(refs, preds[::-1], geometry_eligible=True)[1]["correctness"] == 1


def test_without_words_require_a_heading_and_both_arms_of_the_wrap():
    refs, preds = wrapped()
    assert not candidates(refs[:2], preds)
    assert not candidates(refs, [*preds, refs[1]])
    assert not candidates(refs, [*preds, refs[2]])
    assert not candidates([refs[0], refs[2]], preds)
    assert not candidates(refs, [dict(preds[0], category="Text"), preds[1]])
    assert not candidates([*refs[:2], block("Text", "short", 0.49, 0.16, 0.91, 0.21)], preds)
    assert not candidates(refs, [*preds[:1], block("Text", "offset", 0.09, 0.12, 0.91, 0.21)])
    assert not candidates(refs, [*preds[:1], block("Text", "giant", 0, 0, 1, 1)])


@pytest.mark.parametrize("words", [False, True])
def test_abstain_on_duplicates_splits_and_ineligible_boxes(words):
    refs, preds = wrapped(words=words)
    assert not candidates(refs, [*preds, preds[0]])
    assert not candidates(refs, [*preds, preds[1]])
    assert not candidates([*refs, refs[0]], preds)
    assert not candidates(refs, [*preds, block("Text", "key", 0.27, 0.10, 0.43, 0.15)])
    assert not candidates(refs, [*preds, dict(preds[0], bbox=None)])
    assert not candidates([dict(refs[0], uncertain=True), *refs[1:]], preds)
    assert not candidates([dict(refs[0], source_region={"quad": [[0, 1]]}), *refs[1:]], preds)
    for change in (
        {"category": "Table"},
        {"category": "Figure"},
        {"page": 2},
        {"source_multipart": True},
        {"uncertain": True},
    ):
        for i in (0, 1):
            invalid = list(preds)
            invalid[i] = dict(preds[i], **change)
            assert not candidates(refs, invalid)


def test_bad_word_support_never_falls_back_to_enclosing_geometry():
    refs, preds = wrapped(words=True)
    support = preds[1]["support"]
    boxes = support["boxes"]
    for invalid in (
        None,
        dict(support, page=2),
        dict(support, source="raw_words"),
        dict(support, boxes=boxes[:2]),
        dict(support, boxes=[*boxes, None]),
        dict(support, boxes=[*boxes, boxes[0]]),
        dict(support, boxes=[*boxes, [0.13, 0.1, 0.18, 0.15]]),
    ):
        assert not candidates(refs, [preds[0], dict(preds[1], support=invalid)])


def columns():
    left = block("Text", "Red Blue", 0.10, 0.10, 0.40, 0.21)
    right = block("Text", "East", 0.55, 0.10, 0.85, 0.15)
    pieces = [
        block("Text", "Red", 0.10, 0.10, 0.40, 0.15),
        right,
        block("Text", "Blue", 0.10, 0.16, 0.40, 0.21),
    ]
    return pieces, [left, dict(right)]


@pytest.mark.parametrize("split", [False, True])
def test_interleaved_fragments_preserve_native_order_and_the_other_column(split):
    pieces, whole = columns()
    refs, preds = (whole, pieces) if split else (pieces, whole)
    before = deepcopy((refs, preds))
    old = label_page(refs, preds, geometry_eligible=True, policy="printed_groups_v11")
    rows = label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert rows[1] == old[1] and rows[1]["reference_index"] == 1
    assert old[0]["correctness"] is None
    assert rows[0]["overlap_rule"] == "interleaved_regions" and rows[0]["correctness"] == 1
    if split:
        for i in (0, 2):
            assert rows[i]["reason"] == "interleaved_split_match"
            assert rows[i]["group_members"] == [0, 2] and rows[i]["group_text"] == "Red Blue"
    else:
        assert rows[0]["reason"] == "interleaved_reference_match"
        assert rows[0]["reference_indices"] == [0, 2] and rows[0]["reference_text"] == "Red Blue"
    pieces.reverse()
    reversed_row = label_page(refs, preds, geometry_eligible=True)[0]
    assert reversed_row["overlap_rule"] == "interleaved_regions" and reversed_row["correctness"] < 1


@pytest.mark.parametrize("split", [False, True])
def test_interleaved_groups_cannot_skip_a_competitor_or_bridge_multiple_items(split):
    def check(pieces, whole):
        refs, preds = (whole, pieces) if split else (pieces, whole)
        assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] is None

    pieces, whole = columns()
    check([pieces[0], block("Text", "East", 0.39, 0.10, 0.85, 0.15), pieces[2]], whole[:1])
    check([*pieces[:2], block("Text", "West", 0.55, 0.16, 0.85, 0.21), pieces[2]], whole)
    check(pieces, [*whole, whole[0]])
    check(pieces, [dict(whole[0], category="Table"), whole[1]])
    check([dict(pieces[0], uncertain=True), *pieces[1:]], whole)
    check([*pieces[:2], dict(pieces[2], page=2)], whole)
    check([pieces[0], dict(pieces[1], bbox=None), pieces[2]], whole[:1])


def merged_with_rival():
    refs = [
        block("Text", "Red", 0.25, 0.25, 0.375, 0.375),
        block("Text", "Blue", 0.375, 0.25, 0.50, 0.375),
    ]
    merged = block("Text", "Red Blue", 0.25, 0.25, 0.50, 0.375)
    merged["support"] = dict(source="word_boxes", boxes=list(map(rectangle, refs)))
    rival = block("Text", "Two columns", 0.10, 0.10, 0.90, 0.60)
    rival["support"] = dict(source="word_boxes", boxes=[[0.1, 0.5, 0.3, 0.6], [0.7, 0.1, 0.9, 0.2]])
    return refs, [merged, rival]


def test_competing_envelope_cannot_veto_a_word_supported_merge():
    refs, preds = merged_with_rival()
    old = label_page(refs, preds, geometry_eligible=True, policy="printed_groups_v11")
    assert old[0]["correctness"] is None
    preds[0].update(content="XYZ", confidence=1)
    before = deepcopy((refs, preds))
    row, rival = label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before and rival == old[1]
    assert row["overlap_rule"] == "disjoint_words" and row["reference_indices"] == [0, 1]
    assert row["reference_text"] == "Red Blue" and row["correctness"] == 0
    assert label_page(refs, preds, geometry_eligible=False)[0]["correctness"] is None


def test_merged_words_must_be_unique_to_their_fragments_and_rival_words_must_miss():
    refs, preds = merged_with_rival()
    for i in (0, 1):
        invalid = deepcopy(preds)
        del invalid[i]["support"]
        assert label_page(refs, invalid, geometry_eligible=True)[0]["correctness"] is None
    invalid = deepcopy(preds)
    invalid[0]["support"]["boxes"] = [rectangle(invalid[0])]
    assert label_page(refs, invalid, geometry_eligible=True)[0]["correctness"] is None
    preds[1]["support"]["boxes"].append(rectangle(refs[1]))
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] is None


def test_empty_interleaved_fragment_cannot_inherit_the_whole_score():
    pieces, whole = columns()
    pieces[0]["content"] = "Red Blue"
    pieces[2]["content"] = " "
    rows = label_page(whole, pieces, geometry_eligible=True)
    assert rows[0]["correctness"] is None and rows[2]["correctness"] is None
