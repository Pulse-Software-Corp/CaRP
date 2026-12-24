import pytest

from carp.study.blocks import VERIFIED_ROWS_POLICY, label_page


def box(text, bounds, **extra):
    x, y, r, b = bounds
    return dict(page=1, category="Text", content=text, bbox=[x, y, r, y, r, b, x, b], **extra)


def panel():
    parent = [0.05, 0.05, 0.45, 0.65]
    title = [0.08, 0.07, 0.42, 0.09]
    first = [0.08, 0.11, 0.42, 0.18]
    second = [0.08, 0.20, 0.42, 0.31]
    refs = [
        box("Details", title, source_category="section_header"),
        box("First Yes [ ]", first, source_category="form_field"),
        box("Second No [ ]", second, source_category="form_field"),
    ]
    parts = [
        parent,
        title,
        [0.08, 0.11, 0.42, 0.13],
        [0.09, 0.16, 0.15, 0.18],
        [0.08, 0.20, 0.42, 0.24],
        [0.09, 0.29, 0.15, 0.31],
    ]
    return refs, box("Details First Yes [ ] Second No [ ]", parent, item_boxes=parts)


def test_complete_panel_uses_child_bounds_and_scores_the_whole_transcript():
    refs, pred = panel()
    parts = pred["item_boxes"]
    (old,) = label_page(refs, [pred], geometry_eligible=True, policy=VERIFIED_ROWS_POLICY)
    assert old["correctness"] is None
    (row,) = label_page(refs, [pred], geometry_eligible=True)
    assert row["overlap_rule"] == "form_panel"
    assert row["reference_indices"] == [0, 1, 2]
    assert row["support"]["source"] == "item_parts"
    assert row["support"]["boxes"] == parts[1:]
    assert row["support"]["ious"] == pytest.approx([1, 1, 1])
    assert row["support"]["parent_iou"] < 0.5
    assert row["group_iou"] == row["support"]["envelope_iou"] == 1
    assert row["correctness"] == 1
    assert row["prediction_text"] == row["reference_text"] == "Details First Yes Second No"
    assert label_page(refs, [pred], geometry_eligible=False)[0]["correctness"] is None

    pred["support"] = dict(source="item_parts", boxes=pred.pop("item_boxes"))
    assert label_page(refs, [pred], geometry_eligible=True) == [row]
    wrong = dict(pred, confidence=1.0, content="other words")
    (error,) = label_page(refs, [wrong], geometry_eligible=True)
    assert error["support"] == row["support"]
    assert error["correctness"] < 0.95


def test_container_and_every_child_are_required_in_order():
    refs, pred = panel()
    outer, header, *rows = pred["item_boxes"]
    for parts in (
        [header, *rows],
        [outer, header, *rows[:-1]],
        [outer, header, *rows, [0.10, 0.45, 0.30, 0.48]],
        [outer, header, header, *rows],
        [outer, header, *reversed(rows)],
        [outer, outer, header, *rows],
        [header, outer, *rows],
        [outer, header, *rows, [0, 0, 0, 0]],
    ):
        (row,) = label_page(refs, [dict(pred, item_boxes=parts)], geometry_eligible=True)
        assert row["correctness"] is None


def test_ambiguous_or_nonform_panels_stay_unmatched():
    refs, pred = panel()
    competitor = box("Other", [0.10, 0.59, 0.30, 0.62])
    for truth, items in (
        (refs, [pred, competitor]),
        ([*refs, dict(competitor, source_category="form_field")], [pred]),
        ([dict(r, source_category="paragraph") for r in refs], [pred]),
        ([refs[0], dict(refs[1], uncertain=True), refs[2]], [pred]),
        ([refs[0], dict(refs[1], page=2), refs[2]], [pred]),
        ([refs[0], refs[2], refs[1]], [pred]),
        (refs, [dict(pred, support=dict(source="item_parts", page=2, boxes=pred["item_boxes"]))]),
        (refs, [dict(pred, support=dict(source="word_boxes", boxes=pred["item_boxes"][1:2]))]),
        (refs, [dict(pred, grounded_lines=pred["item_boxes"][1:2])]),
    ):
        assert label_page(truth, items, geometry_eligible=True)[0]["correctness"] is None
