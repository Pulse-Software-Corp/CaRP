from copy import deepcopy

import pytest

from carp.study.blocks import label_page, rectangle


def block(text, x, y, right, bottom):
    return dict(content=text, bbox=[x, y, right, y, right, bottom, x, bottom], page=1, category="Text")


def example():
    refs = [block("Open daily from 10 am until noon.", 0.1, 0.3, 0.9, 0.4)]
    preds = [
        block("*Open daily*", 0.10, 0.300, 0.25, 0.332),
        block("from", 0.83, 0.308, 0.90, 0.342),
        block("10 am until noon.", 0.25, 0.36, 0.75, 0.40),
    ]
    return refs, preds


@pytest.mark.parametrize("support", [False, True])
def test_local_group_uses_every_piece_and_retains_real_errors(support):
    refs, preds = example()
    if support:
        for pred in preds:
            pred["support"] = dict(source="word_boxes", boxes=[rectangle(pred)])
    neighbor = block("Next paragraph", 0.1, 0.44, 0.9, 0.62)
    refs.append(neighbor)
    preds.append(dict(neighbor))
    before = deepcopy((refs, preds))
    old = label_page(refs, preds, geometry_eligible=True, policy="table_rows_v15")
    assert all(row["correctness"] is None for row in old[:3])
    result = label_page(refs, preds, geometry_eligible=True)
    assert result[3] == old[3] and result[3]["reference_index"] == 1
    for row in result[:3]:
        assert row["reason"] == "consecutive_split_match" and row["overlap_rule"] == "spaced_rows"
        assert row["reference_index"] == 0 and row["group_members"] == [0, 1, 2]
        assert row["group_iou"] == pytest.approx(1)
        assert row["group_coverage"] == pytest.approx((0.15 * 0.032 + 0.07 * 0.034 + 0.5 * 0.04) / 0.08)
        assert row["group_text"] == refs[0]["content"] and row["correctness"] == 1
    assert before == (refs, preds)
    preds[0]["confidence"] = 0.01
    preds[1]["confidence"] = 1.0
    assert label_page(refs, preds, geometry_eligible=True) == result
    preds[2]["content"] = "10 am until midnight."
    for row in label_page(refs, preds, geometry_eligible=True)[:3]:
        assert row["group_members"] == [0, 1, 2] and 0 < row["correctness"] < 0.95
    assert all(r["correctness"] is None for r in label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p.reverse(),
        lambda r, p: p.insert(1, p.pop(0)),
        lambda r, p: p.insert(1, block("Other", 0.41, 0.30, 0.62, 0.33)),
        lambda r, p: p.insert(1, block("Other", 0.41, 0.81, 0.62, 0.83)),
        lambda r, p: r.append(block("Other", 0.41, 0.30, 0.62, 0.33)),
        lambda r, p: p[2].update(bbox=block("", 0.12, 0.36, 0.62, 0.40)["bbox"]),
        lambda r, p: p[2].update(bbox=block("", 0.20, 0.33, 0.80, 0.40)["bbox"]),
        lambda r, p: p[2].update(bbox=block("", 0.25, 0.36, 0.75, 0.39)["bbox"]),
        lambda r, p: p[1].update(bbox=block("", 0.83, 0.32, 0.9, 0.354)["bbox"]),
        lambda r, p: p[1].update(content=""),
        lambda r, p: p[1].update(page=2),
        lambda r, p: p[1].update(category="Table"),
        lambda r, p: p[1].update(source_multipart=True),
        lambda r, p: p[1].update(uncertain=True),
        lambda r, p: r[0].update(uncertain=True),
        lambda r, p: r[0].update(source_category="form_field"),
        lambda r, p: p[1].update(support=dict(source="word_boxes", boxes=[rectangle(p[0])])),
    ],
)
def test_incomplete_competing_or_off_center_rows_cannot_use_the_wide_gap_exception(change):
    refs, preds = example()
    change(refs, preds)
    assert all(
        row.get("overlap_rule") != "spaced_rows" for row in label_page(refs, preds, geometry_eligible=True)
    )
