from copy import deepcopy

import pytest

from carp.study.blocks import label_page

TIGHT = (0.1, 0.2, 0.3, 0.25)
WIDE = (0.08, 0.18, 0.95, 0.28)


def element(box, **changes):
    lft, top, right, bottom = box
    return (
        dict(
            page=1,
            category="Section-header",
            content="TEST",
            bbox=[lft, top, right, top, right, bottom, lft, bottom],
        )
        | changes
    )


def printed():
    glyphs = []
    for i, char in enumerate("TEST"):
        x = 0.1 + i * 0.05
        ink = (x, 0.2, x + 0.05, 0.25)
        glyphs.append((char, ink, ink))
    return glyphs


@pytest.mark.parametrize("padded", ["reference", "prediction"])
def test_reciprocal_pair_with_different_padding(padded):
    ref = element(WIDE if padded == "reference" else TIGHT, source_category="section_header")
    pred = element(WIDE if padded == "prediction" else TIGHT, confidence=0.0)
    glyphs = printed()
    original = deepcopy((ref, pred, glyphs))
    (old,) = label_page(
        [ref], [pred], geometry_eligible=True, page_glyphs=glyphs, policy="printed_groups_v11"
    )
    assert old["reference_index"] is None
    (row,) = label_page([ref], [pred], geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert row["reference_index"] == 0 and row["correctness"] == 1
    assert row["reason"] == "printed_extent_match"
    assert row["overlap_rule"] == "printed_pair"
    assert row["best_iou"] == old["best_iou"] < 0.5
    evidence = row["print_evidence"]
    assert evidence["label_iou"] == pytest.approx(1)
    assert evidence["glyph_count"] == 4 and evidence["tighter_box"] != padded
    wrong = dict(pred, content="XXXX", confidence=1.0)
    (error,) = label_page([ref], [wrong], geometry_eligible=True, page_glyphs=glyphs)
    assert error["print_evidence"] == evidence and error["correctness"] == 0
    assert original == (ref, pred, glyphs)


def test_requires_complete_shared_ink_and_a_tight_anchor():
    ref, pred = element(TIGHT, source_category="paragraph"), element(WIDE)
    ink = (0.7, 0.2, 0.75, 0.25)
    tiny = (0.11, 0.21, 0.12, 0.22)
    for glyphs in (
        None,
        [],
        printed()[:-1],
        [("X", *printed()[0][1:]), *printed()[1:]],
        [*printed(), (".", ink, ink)],
        [*printed(), None],
        [(char, tiny, tiny) for char in "TEST"],
    ):
        (row,) = label_page([ref], [pred], geometry_eligible=True, page_glyphs=glyphs)
        assert row["reference_index"] is None
    (row,) = label_page([ref], [pred], geometry_eligible=False, page_glyphs=printed())
    assert row["reason"] == "geometry_frame_not_verified"


def test_competing_or_missing_boxes_prevent_recovery():
    ref, pred = element(TIGHT, source_category="page_header"), element(WIDE)
    extra = element((0.7, 0.2, 0.75, 0.25), category="Figure")
    edge = element((0.01, 0.01, 0.13, 0.31), category="Figure")
    for other in (extra, edge, dict(extra, bbox=None), ref, pred):
        for refs, preds in (([ref], [pred, other]), ([ref, other], [pred])):
            result = label_page(refs, preds, geometry_eligible=True, page_glyphs=printed())
            assert result[0]["reference_index"] is None


def test_protected_regions_and_multipart_predictions_stay_unmatched():
    ref, pred = element(TIGHT, source_category="title"), element(WIDE)
    for region, prediction in (
        (dict(ref, uncertain=True), pred),
        (dict(ref, source_category="figure"), pred),
        (dict(ref, category="Table"), pred),
        (ref, dict(pred, category="Table")),
        (ref, dict(pred, page=2)),
        (ref, dict(pred, source_multipart=True)),
        (ref, dict(pred, item_boxes=[])),
        (ref, dict(pred, content="")),
        (ref, element((0, 0, 1, 1))),
    ):
        (row,) = label_page([region], [prediction], geometry_eligible=True, page_glyphs=printed())
        assert row["reference_index"] is None
