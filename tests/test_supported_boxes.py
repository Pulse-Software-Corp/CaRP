import pytest

from carp.study.blocks import GROUP_POLICY, label_page


def block(text, box, category="Text", **extra):
    a, b, c, d = box
    return dict(content=text, bbox=[a, b, c, b, c, d, a, d], category=category, page=2, **extra)


def header(category="Page-header"):
    left = [0.072, 0.056, 0.106, 0.070]
    right = [0.814, 0.058, 0.928, 0.069]
    refs = [block("RO", left, category), block("JO L, 14.12.2026", right, category)]
    pred = block(
        "RO JO L, 14.12.2026",
        [0.071, 0.055, 0.929, 0.0701],
        category,
        support={"source": "item_parts", "boxes": [left, right]},
    )
    return refs, pred


def article():
    ref = block("Articolul 2", [0.468, 0.578, 0.532, 0.590])
    words = [[0.468, 0.578, 0.520, 0.5879], [0.525, 0.578, 0.5319, 0.5879]]
    pred = block(
        "Articolul 2",
        [0.46053, 0.57188, 0.53195, 0.58795],
        support={"source": "word_boxes", "boxes": words},
    )
    return [ref], pred


def signature():
    refs = [
        block("Pentru Comisie", [0.632, 0.720, 0.720, 0.731]),
        block("Președinta", [0.646, 0.736, 0.706, 0.748]),
        block("Marina VON DER SONNE", [0.597, 0.753, 0.754, 0.764]),
    ]
    words = [
        [0.632, 0.720, 0.670, 0.731],
        [0.675, 0.720, 0.720, 0.731],
        [0.646, 0.736, 0.706, 0.748],
        [0.598, 0.753, 0.641, 0.7622],
        [0.645, 0.753, 0.673, 0.7622],
        [0.678, 0.753, 0.705, 0.7622],
        [0.710, 0.753, 0.749, 0.7622],
    ]
    pred = block(
        "Pentru Comisie\nPreședinta\nMarina VON DER SONNE",
        [0.58772, 0.71473, 0.750, 0.76161],
        support={"source": "word_boxes", "boxes": words},
    )
    return refs, pred


@pytest.mark.parametrize("case", [header, signature, article])
def test_support_only_rescues_verified_unmatched_geometry(case):
    refs, pred = case()
    assert GROUP_POLICY == "bidirectional_groups_v3"
    (legacy,) = label_page(refs, [pred], geometry_eligible=True, policy=GROUP_POLICY)
    assert legacy["correctness"] is None
    assert label_page(refs, [pred], geometry_eligible=False)[0]["reason"] == "geometry_frame_not_verified"

    (row,) = label_page(refs, [pred], geometry_eligible=True)
    assert row["correctness"] == 1
    assert row["reference_index"] == 0
    assert row["best_iou"] == legacy["best_iou"] < 0.5
    assert row["support"]["source"] == pred["support"]["source"]
    assert len(row["support"]["ious"]) == len(refs)
    assert min(row["support"]["ious"]) >= 0.60
    if len(refs) == 1:
        assert row["reason"] == "supported_box_match"
    else:
        assert row["reason"] == "consecutive_reference_match"
        assert row["reference_indices"] == list(range(len(refs)))
        assert row["reference_text"] == " ".join(ref["content"] for ref in refs)

    for confidence in (0.0, 1.0):
        assert label_page(refs, [dict(pred, confidence=confidence)], geometry_eligible=True) == [row]
    (wrong,) = label_page(refs, [dict(pred, content="zzzzz")], geometry_eligible=True)
    assert wrong["correctness"] == 0
    assert wrong["support"] == row["support"]
    assert wrong.get("reference_indices") == row.get("reference_indices")
    pred.pop("support")
    assert label_page(refs, [pred], geometry_eligible=True) == [legacy]


def assert_unmatched(refs, pred):
    (row,) = label_page(refs, [pred], geometry_eligible=True)
    assert row["correctness"] is None
    assert row["reference_index"] is None


def test_wide_gap_requires_matching_running_roles_on_one_line():
    refs, pred = header("Page-footer")
    assert label_page(refs, [pred], geometry_eligible=True)[0]["correctness"] == 1
    body, text = header("Text")
    assert_unmatched(body, text)
    assert_unmatched(refs, dict(pred, category="Page-header"))
    refs[1]["category"] = "Text"
    assert_unmatched(refs, pred)
    refs, pred = header()
    lower = [0.814, 0.074, 0.928, 0.085]
    refs[1] = block(refs[1]["content"], lower, "Page-header")
    pred["bbox"][5] = pred["bbox"][7] = 0.086
    pred["support"]["boxes"][1] = lower
    assert_unmatched(refs, pred)


def test_support_cannot_skip_or_share_references():
    refs, pred = signature()
    distant = block("Intervening", [0.2, 0.2, 0.3, 0.3])
    for extra in (distant, dict(refs[1], content="competing")):
        assert_unmatched([refs[0], extra, *refs[1:]], pred)
    assert label_page(refs, [pred, refs[1]], geometry_eligible=True)[0]["correctness"] is None


@pytest.mark.parametrize("case", [article, signature])
def test_no_rescue_for_uncertain_unusable_or_wrong_page_data(case):
    refs, pred = case()
    for invalid in (
        dict(uncertain=True),
        dict(content=""),
        dict(category="Table"),
        dict(bbox=None),
        dict(page=1),
    ):
        assert_unmatched([dict(refs[0], **invalid), *refs[1:]], pred)
    for invalid in (dict(category="Table"), dict(bbox=None), dict(page=1)):
        assert_unmatched(refs, dict(pred, **invalid))
    assert_unmatched(refs, dict(pred, support=dict(pred["support"], page=1)))


def test_support_requires_all_parts_and_per_region_iou():
    refs, pred = header()
    left, right = pred["support"]["boxes"]
    for boxes in (
        [],
        [left],
        [left, [0.814, 0.058, 0.880, 0.069]],
        [left, right, [0.40, 0.058, 0.43, 0.069]],
        [left, right, [0.40, 0.058, float("nan"), 0.069]],
    ):
        pred["support"]["boxes"] = boxes
        assert_unmatched(refs, pred)


def test_raw_words_can_extend_an_anchored_header_even_when_the_score_drops():
    refs, pred = header()
    pred.update(bbox=refs[1]["bbox"], content=refs[1]["content"])
    pred["support"]["source"] = "raw_words"
    (prior,) = label_page(refs, [pred], geometry_eligible=True, policy=GROUP_POLICY)
    assert prior["reference_index"] == 1 and prior["correctness"] == 1
    (joined,) = label_page(refs, [pred], geometry_eligible=True)
    assert joined["reference_indices"] == [0, 1]
    assert joined["prediction_text"] == pred["content"]
    assert joined["correctness"] < 1
    refs[0]["category"] = "Text"
    assert label_page(refs, [pred], geometry_eligible=True) == [prior]


def test_support_does_not_override_an_existing_reciprocal_match():
    refs, pred = article()
    pred["bbox"] = refs[0]["bbox"]
    assert label_page(refs, [pred], geometry_eligible=True) == label_page(
        refs, [pred], geometry_eligible=True, policy=GROUP_POLICY
    )
