from copy import deepcopy

import pytest

from carp.study.blocks import SUPPORTED_POLICY, label_page, native_parts


def box(text, x, y, r, b, *, kind="Text", **kwargs):
    return dict(content=text, bbox=[x, y, r, y, r, b, x, b], category=kind, page=1, **kwargs)


def run(refs, preds, **kw):
    before = deepcopy((refs, preds))
    rows = label_page(refs, preds, geometry_eligible=True, **kw)
    assert (refs, preds) == before
    return rows


def test_independent_nested_pairs_and_false_text():
    refs = [box("Dedication", 0, 0.75, 1, 0.97), box("price", 0.90, 0.94, 1, 0.98)]
    preds = [dict(refs[1], content="ERROR", confidence=1), dict(refs[0], confidence=0)]
    assert all(r["correctness"] is None for r in run(refs, preds, policy=SUPPORTED_POLICY))
    price, footer = run(refs, preds)
    assert price["reference_index"] == 1 and price["correctness"] == 0
    assert footer["reference_index"] == 0 and footer["correctness"] == 1
    assert price["overlap_rule"] == footer["overlap_rule"] == "distinct_pairs"
    assert run(refs, [dict(r, confidence=0.1) for r in preds]) == [price, footer]
    assert all(r["correctness"] is None for r in label_page(refs, preds, geometry_eligible=False))
    for bad in [dict(refs[1], uncertain=True), dict(refs[1], page=2), dict(refs[1], content="")]:
        assert all(r["correctness"] is None for r in run([refs[0], bad], preds))
    assert all(r["correctness"] is None for r in run(refs, [*preds, preds[1]]))


def test_genuine_competition_still_blocks_matching():
    refs = [box("A", 0, 0, 1, 0.65), box("B", 0, 0.35, 1, 1)]
    assert all(r["correctness"] is None for r in run(refs, refs))
    assert all(r["correctness"] is None for r in run(refs[:1], refs))
    assert all(r["correctness"] is None for r in run(refs, refs[:1]))


def test_nested_caption_only():
    fig = box("", 0, 0, 1, 1, kind="Figure")
    cap = box("ABC", 0.1, 0.8, 0.8, 0.91, kind="Caption")
    pred = box("abc", 0.1, 0.8, 0.8, 0.91)
    rows = run([fig, cap], [pred, fig])
    assert rows[0]["overlap_rule"] == "nested_caption" and rows[0]["correctness"] == 0
    assert rows[1]["correctness"] is None
    for bad in (dict(cap, uncertain=True), dict(cap, category="Text"), dict(cap, category="Formula")):
        assert run([fig, bad], [pred, fig])[0]["correctness"] is None
    assert run([fig, cap, cap], [pred, fig])[0]["correctness"] is None
    assert run([fig, cap], [pred, pred, fig])[0]["correctness"] is None


@pytest.mark.parametrize("also_predicted", [False, True])
def test_diagonal_overlay(also_predicted):
    quad = [[0, 900], [900, 0], [1000, 100], [100, 1000]]
    mark = box("Stamp", 0, 0, 1, 1, source_region={"category": "other", "quad": quad}, uncertain=True)
    para = box("prose", 0.1, 0.2, 0.8, 0.3)
    preds = [para, mark] if also_predicted else [para]
    rows = run([mark, para], preds)
    assert rows[0]["overlap_rule"] == "watermark" and rows[0]["correctness"] == 1
    assert all(r["correctness"] is None for r in rows[1:])
    for invalid in [None, quad[1:], [[0, 0], [1000, 0], [1000, 1000], [0, 1000]], quad[::-1][:2] * 2]:
        ref = dict(mark, source_region=dict(mark["source_region"], quad=invalid))
        assert run([ref, para], preds)[0]["correctness"] is None
    assert (
        run([dict(mark, source_region={"category": "paragraph", "quad": quad}), para], preds)[0][
            "correctness"
        ]
        is None
    )


def test_gap_between_two_columns_is_not_a_competitor():
    boxes = [[0, 0.8, 0.4, 1], [0.6, 0, 1, 0.2]]
    para = box("body", 0.05, 0.25, 0.4, 0.38)
    multi = box("column jump", 0, 0, 1, 1, item_boxes=boxes)
    for pred in [multi, box("column jump", 0, 0, 1, 1, support={"source": "item_parts", "boxes": boxes})]:
        assert run([para], [para, pred], policy=SUPPORTED_POLICY)[0]["correctness"] is None
        hit, other = run([para], [para, pred])
        assert hit["overlap_rule"] == "disjoint_parts" and hit["correctness"] == 1
        assert other["correctness"] is None
    for p in (
        boxes[:1],
        [[0, 0.37, 0.4, 1], boxes[1]],
        [[0, 0.9, 0.4, 0.99], boxes[1]],
        [[0, 0.9, 0.4, float("nan")], boxes[1]],
    ):
        assert run([para], [para, dict(multi, item_boxes=p)])[0]["correctness"] is None
    assert not native_parts(dict(multi, item_boxes=[[0, 0.9, -0.2, 1], boxes[1]]))
    assert not native_parts(
        box("jump", 0, 0, 1, 1, support={"page": 2, "source": "item_parts", "boxes": boxes})
    )


def test_legacy_link_content_and_alternatives_unchanged():
    refs = [box("Repo", 0, 0, 1, 1, alternatives=["Alt"])]
    preds = [box("[Alt](https://example.org)", 0, 0, 1, 1)]
    assert run(refs, preds, policy=SUPPORTED_POLICY)[0]["correctness"] < 0.5
    assert run(refs, preds)[0]["correctness"] == 1


def test_parallel_rows_with_incidental_padding():
    refs = [box("First", 0, 0, 1, 0.49), box("Second", 0, 0.31, 1, 0.8)]
    rows = run(refs, refs)
    assert [r["reference_index"] for r in rows] == [0, 1]
    assert all(r["overlap_rule"] == "distinct_pairs" for r in rows)


def test_column_continuation_uses_each_native_part_once():
    parts = [[0.04, 0.9, 0.28, 0.95], [0.32, 0.06, 0.60, 0.1]]
    left, right = box("The", *parts[0]), box("end", *parts[1])
    jump = box("The END", 0.04, 0.06, 0.6, 0.95, support={"source": "item_parts", "boxes": parts})
    middle = box("text", 0.1, 0.4, 0.2, 0.5)
    refs = [left, right, middle]
    merged, hit = run(refs, [jump, middle])
    assert merged["reference_indices"] == [0, 1]
    assert merged["support"]["ious"] == [1, 1] and 0 < merged["correctness"] < 1
    assert hit["reference_index"] == 2
    assert all(r["correctness"] is None for r in run(refs, [jump, middle], policy=SUPPORTED_POLICY))
    for other in [[right, left], [left, middle, right], [left, dict(right, uncertain=True)]]:
        assert run(other, [jump])[0]["correctness"] is None
    assert run(refs, [jump, right])[0]["correctness"] is None
    assert run(refs, [dict(jump, item_boxes=list(reversed(parts)))])[0]["correctness"] is None
