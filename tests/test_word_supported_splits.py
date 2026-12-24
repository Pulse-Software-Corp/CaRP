from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def item(text, left, right, top=0.2, bottom=0.4, **extra):
    return dict(
        page=1,
        category="Text",
        content=text,
        bbox=[left, top, right, top, right, bottom, left, bottom],
        **extra,
    )


def sample(padding="overlap"):
    refs = [item("Blue lake Red hill", 0.1, 0.9, source_category="paragraph")]
    if padding == "overlap":
        preds = [item("Blue lake", 0.1, 0.56), item("Red hill", 0.44, 0.9)]
    else:
        preds = [item("Blue lake", 0.1, 0.5, top=0.13), item("Red hill", 0.5, 0.9)]
    words = [
        [[0.1, 0.205, 0.28, 0.395], [0.3, 0.205, 0.48, 0.395]],
        [[0.52, 0.205, 0.7, 0.395], [0.72, 0.205, 0.9, 0.395]],
    ]
    for pred, boxes in zip(preds, words, strict=True):
        pred["support"] = dict(source="word_boxes", boxes=boxes)
    return refs, preds


def replay(refs, preds, *, geometry_eligible=True, **options):
    snapshot = deepcopy((refs, preds))
    rows = label_page(refs, preds, geometry_eligible=geometry_eligible, **options)
    assert (refs, preds) == snapshot
    return rows


@pytest.mark.parametrize("padding", ["overlap", "edge"])
def test_word_envelopes_establish_a_complete_split_and_keep_both_native_rows(padding):
    refs, preds = sample(padding)
    previous = replay(refs, preds, policy="block_evidence_v12")
    assert all(row["correctness"] is None for row in previous)
    rows = replay(refs, preds)
    assert len(rows) == 2
    for row, old in zip(rows, previous, strict=True):
        assert row["reason"] == "consecutive_split_match"
        assert row["overlap_rule"] == "word_supported_split"
        assert row["reference_index"] == 0 and row["correctness"] == 1
        assert row["group_members"] == [0, 1] and row["group_text"] == refs[0]["content"]
        assert row["group_iou"] == pytest.approx(0.95)
        assert row["group_coverage"] == pytest.approx(0.95 * 0.95)
        assert row["reference_characters"] == len(refs[0]["content"])
        assert row["prediction_characters"] == old["prediction_characters"]
        assert row["best_iou"] == old["best_iou"]
        proof = row["split_evidence"]
        assert proof["word_counts"] == [2, 2] and proof["trimmed_overlap"] == 0
        assert proof["original_iou"] == pytest.approx(1 if padding == "overlap" else 0.2 / 0.27)
        assert proof["original_overlap"] == pytest.approx(0.12 / 0.46 if padding == "overlap" else 0)
    assert all(
        row["reason"] == "geometry_frame_not_verified" for row in replay(refs, preds, geometry_eligible=False)
    )


@pytest.mark.parametrize("fraction", [0.1999, 0.2001, 0.30, 0.40])
def test_padding_threshold_preserves_legacy_split_or_requires_word_support(fraction):
    refs, preds = sample()
    width = 0.8 / (2 - fraction)
    preds[0]["bbox"] = item("", 0.1, 0.1 + width)["bbox"]
    preds[1]["bbox"] = item("", 0.9 - width, 0.9)["bbox"]
    old = replay(refs, preds, policy="block_evidence_v12")
    rows = replay(refs, preds)
    assert all(row["reason"] == "consecutive_split_match" and row["correctness"] == 1 for row in rows)
    if fraction < 0.2:
        assert rows == old
    else:
        assert all(row["correctness"] is None for row in old)
        assert all(row["overlap_rule"] == "word_supported_split" for row in rows)
        del preds[0]["support"]
        abstain(refs, preds)


def test_half_overlap_is_too_ambiguous_even_with_separate_words():
    refs, preds = sample()
    preds[0]["bbox"] = item("", 0.125, 0.625)["bbox"]
    preds[1]["bbox"] = item("", 0.375, 0.875)["bbox"]
    preds[0]["support"]["boxes"][0][0] = 0.125
    preds[1]["support"]["boxes"][1][2] = 0.875
    abstain(refs, preds)


def test_three_stacked_fragments_need_all_of_their_word_evidence():
    refs = [item("Blue lake Red hill Green valley", 0.1, 0.9, 0.12, 0.78, source_category="caption")]
    preds = [
        item("Blue lake", 0.1, 0.9, 0.12, 0.378),
        item("Red hill", 0.1, 0.9, 0.308, 0.592),
        item("Green valley", 0.1, 0.9, 0.522, 0.78),
    ]
    for i, pred in enumerate(preds):
        y = 0.123 + 0.22 * i
        boxes = [[0.11, y, 0.49, y + 0.214], [0.51, y, 0.89, y + 0.214]]
        pred["support"] = dict(source="word_boxes", page=1, boxes=boxes)
    for row in replay(refs, preds):
        assert row["group_members"] == [0, 1, 2] and row["correctness"] == 1
        assert row["overlap_rule"] == "word_supported_split"
    del preds[1]["support"]
    abstain(refs, preds)


def test_transcription_changes_the_grade_but_never_reorders_fragments():
    refs, preds = sample()
    preds[1].update(content="Red bill", confidence=0)
    rows = replay(refs, preds)
    for row in rows:
        assert row["overlap_rule"] == "word_supported_split"
        assert row["group_text"] == "Blue lake Red bill"
        assert row["correctness"] == pytest.approx(1 - 1 / len(refs[0]["content"]))
    preds[1]["confidence"] = 1
    assert replay(refs, preds) == rows
    for row in replay(refs, preds[::-1]):
        assert row["group_text"] == "Red bill Blue lake"
        assert row["correctness"] < rows[0]["correctness"]


def test_preserve_existing_native_matches_and_group_indices():
    refs, preds = sample()
    other = item("Independent", 0.1, 0.6, 0.7, 0.8)
    refs.insert(0, other)
    preds.insert(0, dict(other))
    old = replay(refs, preds, policy="block_evidence_v12")
    rows = replay(refs, preds)
    assert old[0]["correctness"] == 1 and rows[0] == old[0]
    assert all(row["group_members"] == [1, 2] and row["reference_index"] == 1 for row in rows[1:])
    preds[1]["bbox"] = item("", 0.1, 0.5)["bbox"]
    preds[2]["bbox"] = item("", 0.5, 0.9)["bbox"]
    assert replay(refs, preds) == replay(refs, preds, policy="block_evidence_v12")


def abstain(refs, preds):
    rows = replay(refs, preds)
    assert all(row["correctness"] is None and row["reference_index"] is None for row in rows)


@pytest.mark.parametrize("side", [0, 1])
def test_each_fragment_needs_all_of_its_valid_native_words(side):
    refs, preds = sample()
    support = preds[side].pop("support")
    boxes = support["boxes"]
    abstain(refs, preds)
    for invalid in (
        dict(support, page=2),
        dict(support, source="raw_words"),
        dict(support, boxes=[]),
        dict(support, boxes=boxes[:1]),
        dict(support, boxes=[*boxes, list(boxes[0])]),
        dict(support, boxes=[*boxes, [0.2, 0.2, 0.3]]),
        dict(support, boxes=[*boxes, [0.2, 0.2, float("nan"), 0.3]]),
        dict(support, boxes=[*boxes, [0.2, 0.2, 0.2, 0.3]]),
    ):
        preds[side]["support"] = invalid
        abstain(refs, preds)


def test_word_support_must_not_be_shared_between_parents():
    refs, preds = sample()
    preds[0]["support"]["boxes"].append([0.49, 0.21, 0.51, 0.39])
    preds[1]["support"]["boxes"].append([0.49, 0.21, 0.51, 0.39])
    abstain(refs, preds)
    preds[1]["support"]["boxes"][-1][0] = 0.495
    abstain(refs, preds)


def test_overlapping_words_veto_even_when_parent_ownership_is_clear():
    refs, preds = sample()
    preds[0]["support"]["boxes"][0][2] = 0.39
    preds[0]["support"]["boxes"][1][0::2] = [0.4, 0.54]
    preds[1]["support"]["boxes"][0][0::2] = [0.46, 0.6]
    preds[1]["support"]["boxes"][1][0] = 0.61
    abstain(refs, preds)


def test_an_ambiguous_word_vetoes_otherwise_disjoint_fragments():
    refs, preds = sample()
    preds[0]["support"]["boxes"][1:] = [[0.3, 0.205, 0.43, 0.395], [0.435, 0.205, 0.48, 0.395]]
    abstain(refs, preds)


def test_disallow_words_outside_their_parent_or_reference():
    refs, preds = sample("edge")
    boxes = preds[0]["support"]["boxes"]
    boxes.append([0.505, 0.22, 0.515, 0.34])
    abstain(refs, preds)
    boxes[-1] = [0.2, 0.17, 0.3, 0.19]
    abstain(refs, preds)


def test_word_inside_a_competing_region_vetoes_the_group_despite_small_parent_overlap():
    refs, preds = sample()
    refs.append(item("neighbor", 0.69, 0.9, 0.37, 0.9))
    preds[1]["support"]["boxes"][1][1] = 0.375
    abstain(refs, preds)


def test_tiny_words_at_opposite_corners_do_not_establish_a_dense_fragment():
    refs, preds = sample()
    preds[0]["support"]["boxes"] = [[0.1, 0.205, 0.101, 0.206], [0.479, 0.394, 0.48, 0.395]]
    abstain(refs, preds)


def test_dense_group_envelope_cannot_compensate_for_sparse_parent_support():
    refs, preds = sample()
    preds[0]["support"]["boxes"][1][2] = 0.34
    abstain(refs, preds)


@pytest.mark.parametrize(
    "change",
    [
        {"page": 2},
        {"content": " "},
        {"content": "<br>"},
        {"source_multipart": True},
        {"category": "Figure"},
        {"category": "Table"},
        {"uncertain": True},
    ],
)
def test_ineligible_fragment_cannot_inherit_a_score(change):
    refs, preds = sample()
    preds[1].update(change)
    abstain(refs, preds)


@pytest.mark.parametrize(
    "change",
    [
        {"uncertain": True},
        {"content": ""},
        {"page": 2},
        {"source_category": "table"},
        {"alternatives": ["New lake Bright hill"]},
        {"category": "Figure"},
        {"source_region": {"quad": [[0, 1]]}},
    ],
)
def test_requires_one_certain_prose_reference(change):
    refs, preds = sample()
    refs[0].update(change)
    abstain(refs, preds)


def test_all_competitors_count_and_the_original_parts_must_be_consecutive():
    refs, preds = sample()
    rival = item("rival", 0.45, 0.55)
    abstain([*refs, rival], preds)
    abstain(refs, [*preds, rival])
    abstain(refs, [*preds, preds[0]])
    other = item("separate", 0.1, 0.4, 0.7, 0.8)
    abstain(refs, [preds[0], other, preds[1]])


def padded_neighbor():
    refs, preds = sample()
    preds[0]["support"]["boxes"][0][3] = 0.335
    boxes = [[0.1, 0.04, 0.28, 0.19], [0.3, 0.04, 0.48, 0.19]]
    support = dict(source="word_boxes", boxes=boxes)
    preds.append(item("Earlier line", 0.1, 0.48, 0.03, 0.237, support=support))
    return refs, preds


@pytest.mark.parametrize("neighbor", [0, 2])
def test_separate_neighbor_words_establish_empty_padding_without_absorbing_the_neighbor(neighbor):
    refs, preds = padded_neighbor()
    if neighbor == 0:
        preds.insert(0, preds.pop())
    old = replay(refs, preds, policy="block_evidence_v12")
    rows = replay(refs, preds)
    assert rows[neighbor] == old[neighbor] and rows[neighbor]["correctness"] is None
    members = [i for i in range(3) if i != neighbor]
    for i in members:
        assert rows[i]["overlap_rule"] == "word_supported_split"
        assert rows[i]["group_members"] == members and rows[i]["correctness"] == 1
        assert rows[i]["split_evidence"]["trimmed_neighbors"] == [neighbor]


def test_neighbor_padding_needs_dense_independent_word_evidence():
    refs, preds = padded_neighbor()
    support = preds[-1].pop("support")
    boxes = support["boxes"]
    abstain(refs, preds)
    for invalid in (
        boxes[:1],
        [*boxes, boxes[0]],
        [[0.1, 0.04, 0.101, 0.041], [0.479, 0.189, 0.48, 0.19]],
        [[0.1, 0.04, 0.28, 0.11], [0.3, 0.04, 0.48, 0.11]],
        [*boxes, [0.11, 0.21, 0.26, 0.23]],
    ):
        preds[-1]["support"] = dict(support, boxes=invalid)
        abstain(refs, preds)


def test_neighbor_padding_cannot_override_ambiguous_word_ownership():
    refs, preds = padded_neighbor()
    preds[0]["support"]["boxes"][0][3] = 0.24
    abstain(refs, preds)


def test_opposite_margins_can_push_only_the_original_envelope_below_half_iou():
    refs, preds = sample("edge")
    preds[0]["bbox"] = item("", 0.1, 0.5, top=0.055)["bbox"]
    preds[1]["bbox"] = item("", 0.5, 0.9, bottom=0.545)["bbox"]
    assert all(row["correctness"] is None for row in replay(refs, preds, policy="block_evidence_v12"))
    for row in replay(refs, preds):
        assert row["split_evidence"]["original_iou"] < 0.5
        assert row["group_iou"] == pytest.approx(0.95)
        assert row["correctness"] == 1
    del preds[1]["support"]
    abstain(refs, preds)


def test_neighbor_in_an_empty_margin_does_not_compete_with_the_word_bounds():
    refs, preds = sample("edge")
    neighbor = item("Other text", 0.6, 0.9, 0.1, 0.19)
    refs.append(dict(neighbor))
    preds.append(neighbor)
    old = replay(refs, preds, policy="block_evidence_v12")
    rows = replay(refs, preds)
    assert rows[2] == old[2]
    for row in rows[:2]:
        assert row["group_members"] == [0, 1]
        assert row["overlap_rule"] == "word_supported_split"
