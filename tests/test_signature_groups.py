from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, box, category="Text", **kw):
    a, b, c, d = box
    return dict(content=text, bbox=[a, b, c, b, c, d, a, d], page=1, category=category, **kw)


def signed():
    refs = [
        item("Game", (0.1, 0.1, 0.48, 0.145), "Title"),
        item("Read the rules", (0.52, 0.1, 0.89, 0.14)),
        item("before playing", (0.08, 0.15, 0.91, 0.2), alternatives=["before starting"]),
        item("", (0.876, 0.178, 0.905, 0.195), "Figure", source_category="signature"),
        item("A. Writer", (0.87, 0.175, 0.925, 0.195), source_category="signature"),
    ]
    pred = item("Game Read the rules\nbefore starting\nA. Writer", (0.08, 0.1, 0.91, 0.2))
    return refs, [pred]


def test_signature_is_scored_once_with_prose_and_its_approved_reading():
    refs, preds = signed()
    preds.append(dict(preds[0], content="Unplaced", bbox=None))
    before = deepcopy((refs, preds))
    group, missing = blocks.label_page(refs, preds, geometry_eligible=True)
    assert before == (refs, preds)
    assert missing["reason"] == "missing_or_invalid_block_box"
    assert group["overlap_rule"] == "embedded_signature"
    assert group["reference_indices"] == [0, 1, 2, 4]
    assert group["reference_readings"] == [0, 0, 1, 0]
    assert group["reference_text"] == "Game Read the rules before starting A. Writer"
    assert group["correctness"] == 1
    assert group["group_iou"] == pytest.approx(0.83 / 0.845)
    assert group["group_coverage"] == pytest.approx((0.38 * 0.045 + 0.37 * 0.04 + 0.83 * 0.05) / 0.083)
    preds[0].update(content="XYZ")
    wrong, _ = blocks.label_page(refs, preds, geometry_eligible=True)
    assert wrong["reference_indices"] == group["reference_indices"]
    assert wrong["correctness"] == 0


@pytest.mark.parametrize(
    "options",
    [dict(geometry_eligible=False), dict(geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)],
)
def test_unverified_pages_and_older_policies_unchanged(options):
    refs, preds = signed()
    (row,) = blocks.label_page(refs, preds, **options)
    assert row["reference_index"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: r[3].update(content="Another reading"),
        lambda r, p: r[3].update(alternatives=["Another reading"]),
        lambda r, p: r[3].update(source_category="figure"),
        lambda r, p: r[3].update(bbox=item("", (0.76, 0.17, 0.9, 0.19))["bbox"]),
        lambda r, p: r[4].update(bbox=item("", (0.75, 0.16, 0.95, 0.2))["bbox"]),
        lambda r, p: r[4].update(uncertain=True),
        lambda r, p: r[2].update(uncertain=True),
        lambda r, p: r[1].update(source_category="code"),
        lambda r, p: r[1].update(page=2),
        lambda r, p: r.append(dict(r[4])),
        lambda r, p: p.append(dict(r[4])),
        lambda r, p: p.append(dict(r[0])),
        lambda r, p: p[0].update(bbox=item("", (0.08, 0.1, 0.88, 0.2))["bbox"]),
        lambda r, p: p[0].update(source_multipart=True),
        lambda r, p: p[0].update(support=dict(source="word_boxes", boxes=[[0.1, 0.1, 0.3, 0.12]])),
    ],
)
def test_conflicting_or_incomplete_groups_abstain(change):
    refs, preds = signed()
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row.get("overlap_rule") != "embedded_signature" for row in rows)
