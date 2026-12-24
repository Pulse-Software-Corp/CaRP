from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def block(text, left, top, right, bottom, *, category="Text", **extra):
    return dict(
        page=1,
        category=category,
        content=text,
        bbox=[left, top, right, top, right, bottom, left, bottom],
        **extra,
    )


def sample(*, footer=True):
    refs = [
        block("With thanks from the team", 0.1, 0.2, 0.7, 0.46, source_category="paragraph"),
        block("River Moon Studio", 0.2, 0.35, 0.9, 0.55, source_category="signature"),
    ]
    words = [
        [0.1, 0.21, 0.2, 0.34],
        [0.21, 0.21, 0.32, 0.34],
        [0.33, 0.21, 0.44, 0.34],
        [0.45, 0.21, 0.56, 0.34],
        [0.57, 0.21, 0.7, 0.34],
        [0.2, 0.39, 0.38, 0.525],
        [0.39, 0.39, 0.55, 0.525],
        [0.57, 0.39, 0.83, 0.525],
    ]
    text = "\n".join(r["content"] for r in refs)
    preds = [block(text, 0.1, 0.2, 0.85, 0.54, support=dict(source="word_boxes", boxes=words))]
    if footer:
        refs.append(
            block("127", 0.8, 0.53, 0.88, 0.64, category="Page-footer", source_category="page_footer")
        )
        support = dict(source="word_boxes", boxes=[[0.805, 0.53, 0.875, 0.64]])
        preds.append(block("127", 0.8, 0.52, 0.88, 0.62, category="Page-footer", support=support))
    return refs, preds


def replay(refs, preds, *, geometry_eligible=True, **options):
    before = deepcopy((refs, preds))
    rows = label_page(refs, preds, geometry_eligible=geometry_eligible, **options)
    assert (refs, preds) == before
    return rows


@pytest.mark.parametrize("footer", [False, True])
def test_resolve_overlapping_references_and_optional_neighbor_together(footer):
    refs, preds = sample(footer=footer)
    old = replay(refs, preds, policy="word_splits_v13")
    assert all(row["correctness"] is None for row in old)
    rows = replay(refs, preds)
    assert len(rows) == len(preds)
    assert [row["best_iou"] for row in rows] == [row["best_iou"] for row in old]
    group = rows[0]
    assert group["reason"] == "consecutive_reference_match"
    assert group["overlap_rule"] == "word_supported_group"
    assert group["reference_index"] == 0 and group["reference_indices"] == [0, 1]
    assert group["reference_readings"] == [0, 0] and group["correctness"] == 1
    assert group["words_per_reference"] == [5, 3]
    assert group["group_iou"] == pytest.approx(0.75 * 0.34 / (0.8 * 0.35))
    assert group["group_coverage"] == pytest.approx((0.6 * 0.26 + 0.65 * 0.19 - 0.5 * 0.11) / (0.75 * 0.34))
    text = "With thanks from the team River Moon Studio"
    assert group["reference_text"] == group["prediction_text"] == text
    assert group["reference_characters"] == group["prediction_characters"] == len(text)
    if footer:
        pair = rows[1]
        assert pair["reason"] == "resolved_overlap_match" and pair["overlap_rule"] == "word_supported_pair"
        assert pair["reference_index"] == 2 and pair["correctness"] == 1
        assert pair["words_per_reference"] == [1]
        assert pair["reference_characters"] == pair["prediction_characters"] == 3


def test_substitutions_change_scores_without_changing_word_ownership():
    refs, preds = sample()
    preds[0].update(content=preds[0]["content"].replace("team", "teal"), confidence=0)
    preds[1].update(content="128", confidence=1)
    group, pair = replay(refs, preds)
    assert group["reference_indices"] == [0, 1] and pair["reference_index"] == 2
    assert group["correctness"] == pytest.approx(1 - 1 / len(group["reference_text"]))
    assert pair["correctness"] == pytest.approx(2 / 3)
    preds[0]["confidence"], preds[1]["confidence"] = 1, 0
    assert replay(refs, preds) == [group, pair]


def test_one_independent_word_per_region_is_sufficient():
    refs, preds = sample(footer=False)
    refs[0]["content"], refs[1]["content"] = "Greetings", "River"
    preds[0]["content"] = "Greetings River"
    preds[0]["support"]["boxes"] = [[0.1, 0.21, 0.7, 0.34], [0.2, 0.39, 0.83, 0.525]]
    (group,) = replay(refs, preds)
    assert group["reference_indices"] == [0, 1] and group["correctness"] == 1


def abstain(refs, preds):
    rows = replay(refs, preds)
    assert all(row["reference_index"] is None and row["correctness"] is None for row in rows)


def test_requires_verified_geometry_and_consecutive_references():
    refs, preds = sample()
    rows = replay(refs, preds, geometry_eligible=False)
    assert all(row["reason"] == "geometry_frame_not_verified" for row in rows)
    refs.insert(1, block("Unrelated", 0.1, 0.7, 0.9, 0.8))
    abstain(refs, preds)


@pytest.mark.parametrize("index", [0, 1])
def test_every_competing_prediction_needs_complete_native_word_support(index):
    refs, preds = sample()
    support = preds[index].pop("support")
    abstain(refs, preds)
    boxes = support["boxes"]
    for invalid in (
        dict(support, source="raw_words"),
        dict(support, page=2),
        dict(support, boxes=[]),
        dict(support, boxes=[*boxes, list(boxes[0])]),
        dict(support, boxes=[*boxes, [0.1, 0.23, 0.3]]),
        dict(support, boxes=[*boxes, [0.1, 0.23, 0.1, 0.3]]),
        dict(support, boxes=[*boxes, [0.1, 0.23, float("nan"), 0.3]]),
    ):
        preds[index]["support"] = invalid
        abstain(refs, preds)


def test_existing_pairs_and_unpadded_merges_keep_their_labels():
    refs, preds = sample()
    title = block("Title", 0.1, 0.02, 0.9, 0.09)
    refs.insert(0, title)
    preds.insert(0, dict(title))
    old = replay(refs, preds, policy="word_splits_v13")
    kept, group, pair = replay(refs, preds)
    assert kept == old[0] and kept["correctness"] == 1
    assert group["reference_indices"] == [1, 2] and pair["reference_index"] == 3

    refs, preds = sample(footer=False)
    refs[0]["bbox"] = block("", 0.1, 0.2, 0.7, 0.35)["bbox"]
    refs[1]["bbox"] = block("", 0.2, 0.36, 0.85, 0.54)["bbox"]
    old = replay(refs, preds, policy="word_splits_v13")
    assert old[0]["reason"] == "consecutive_reference_match"
    assert replay(refs, preds) == old


def test_reference_coverage_and_ownership_lead_are_independent_requirements():
    refs, preds = sample(footer=False)
    words = preds[0]["support"]["boxes"]
    for word in words[:5]:
        word[1] = 0.201
    words[4][2] = 0.742
    assert replay(refs, preds)[0]["correctness"] == 1
    words[4][2] = 0.75
    abstain(refs, preds)
    words[4][2] = 0.7
    words[5][1], words[5][3] = 0.36, 0.486
    assert replay(refs, preds)[0]["correctness"] == 1
    words[5][3] = 0.484
    abstain(refs, preds)


def test_all_regions_need_distinct_words_and_unambiguous_coverage():
    refs, preds = sample()
    words = preds[0]["support"]["boxes"]
    for invalid in (
        words[:1],
        words[:5],
        words[5:],
        [*words, [0.32, 0.36, 0.43, 0.44]],
        [*words, *preds[1]["support"]["boxes"]],
        [*words, [0.05, 0.68, 0.13, 0.74]],
    ):
        preds[0]["support"]["boxes"] = invalid
        abstain(refs, preds)


def test_separately_owned_words_cannot_overlap_each_other_by_more_than_a_fifth():
    refs, preds = sample(footer=False)
    words = preds[0]["support"]["boxes"]
    words[3][1], words[3][3] = 0.3, 0.397
    words[6][1], words[6][3] = 0.375, 0.49
    abstain(refs, preds)


def test_incomplete_coverage_of_a_reference_vetoes_the_whole_group():
    refs, preds = sample()
    refs[1]["bbox"] = block("", 0.2, 0.35, 0.98, 0.55)["bbox"]
    abstain(refs, preds)


def test_sparse_corners_do_not_prove_a_complete_group():
    refs, preds = sample(footer=False)
    preds[0]["support"]["boxes"] = [[0.1, 0.21, 0.101, 0.211], [0.829, 0.524, 0.83, 0.525]]
    abstain(refs, preds)


def test_neighbor_needs_its_own_word_and_reciprocal_box_match():
    refs, preds = sample()
    wrong = dict(source="word_boxes", boxes=[[0.805, 0.52, 0.875, 0.56]])
    abstain(refs, [preds[0], dict(preds[1], support=wrong)])
    preds[1]["support"]["boxes"] = [[0.8, 0.53, 0.88, 0.64]]
    refs[2]["bbox"] = block("", 0.8, 0.53, 0.88, 0.705)["bbox"]
    abstain(refs, preds)


@pytest.mark.parametrize(
    "change",
    [
        {"content": " "},
        {"category": "Figure"},
        {"category": "Table"},
        {"uncertain": True},
        {"page": 2},
    ],
)
def test_ineligible_reference_or_prediction_blocks_both_decisions(change):
    for index in range(5):
        refs, preds = sample()
        (refs + preds)[index].update(change)
        abstain(refs, preds)


def test_no_alternatives_structured_references_or_multipart_predictions():
    for index in range(3):
        for change in (
            {"alternatives": ["Another reading"]},
            {"source_region": {"quad": [[0, 1]]}},
            {"source_category": "table"},
        ):
            refs, preds = sample()
            refs[index].update(change)
            abstain(refs, preds)
    for index in range(2):
        refs, preds = sample()
        preds[index]["source_multipart"] = True
        abstain(refs, preds)


def test_do_not_choose_a_clean_subset_of_competing_rows():
    refs, preds = sample()
    for rival in preds:
        abstain(refs, [*preds, deepcopy(rival)])
    for rival in refs:
        abstain([*refs, deepcopy(rival)], preds)
    rival = block("Intruder", 0.13, 0.24, 0.19, 0.29)
    abstain(refs, [*preds, rival])
    abstain([*refs, rival], preds)


def adjacent_pairs():
    refs = [
        block("Near bank", 0.1, 0.2, 0.7, 0.4, source_category="paragraph"),
        block("Far bank", 0.1, 0.35, 0.7, 0.55, source_category="paragraph"),
    ]
    preds = [block("Near bank", 0.1, 0.2, 0.7, 0.35), block("Far bank", 0.1, 0.34, 0.7, 0.55)]
    for pred, (top, bottom) in zip(preds, [(0.205, 0.345), (0.39, 0.545)], strict=True):
        boxes = [[0.1, top, 0.38, bottom], [0.4, top, 0.7, bottom]]
        pred["support"] = dict(source="word_boxes", boxes=boxes)
    return refs, preds


def test_reciprocal_pairs_with_overlapping_reference_margins():
    refs, preds = adjacent_pairs()
    for policy in ("word_padding_v6", "word_splits_v13"):
        assert all(row["correctness"] is None for row in replay(refs, preds, policy=policy))
    rows = replay(refs, preds)
    assert [row["reference_index"] for row in rows] == [0, 1]
    for row in rows:
        assert row["reason"] == "resolved_overlap_match" and row["overlap_rule"] == "word_supported_pair"
        assert row["words_per_reference"] == [2] and row["correctness"] == 1


def test_adjacent_pairs_abstain_together_for_unknown_or_shared_words():
    refs, preds = adjacent_pairs()
    support = preds[1].pop("support")
    abstain(refs, preds)
    preds[1]["support"] = support
    for word in (preds[0]["support"]["boxes"][0], [0.1, 0.36, 0.36, 0.39]):
        support["boxes"].append(word)
        abstain(refs, preds)
        support["boxes"].pop()


def test_pair_envelope_must_reach_sixty_percent_of_both_boxes():
    refs, preds = adjacent_pairs()
    for box in preds[0]["support"]["boxes"]:
        box[3] = 0.32
    abstain(refs, preds)
    refs, preds = adjacent_pairs()
    for box in preds[1]["support"]["boxes"]:
        box[1] = 0.422
    abstain(refs, preds)
