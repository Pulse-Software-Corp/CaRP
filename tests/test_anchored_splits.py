from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def item(text, left, top, right, bottom, category="Text", **extra):
    return dict(
        page=1,
        category=category,
        content=text,
        bbox=[left, top, right, top, right, bottom, left, bottom],
        **extra,
    )


def sample():
    heading = item("Heading", 0.35, 0.18, 0.45, 0.24, "Section-header")
    paragraph = item("One two three four", 0.15, 0.22, 0.75, 0.40, source_category="paragraph")
    first = item("One two", 0.15, 0.22, 0.75, 0.33)
    second = item("three four", 0.15, 0.32, 0.58, 0.40)
    return [heading, paragraph], [dict(heading), first, second]


def replay(refs, preds, **options):
    snapshot = deepcopy((refs, preds))
    rows = label_page(refs, preds, geometry_eligible=True, **options)
    assert snapshot == (refs, preds)
    return rows


def test_neighbor_is_preserved_and_both_fragments_keep_their_provenance():
    refs, preds = sample()
    refs.append(item("Next", 0.50, 0.382, 0.70, 0.462, "Section-header"))
    preds.append(item("Next", 0.50, 0.385, 0.70, 0.465, "Section-header"))
    old = replay(refs, preds, policy="word_splits_v13")
    assert old[0]["reference_index"] == 0 and old[3]["reference_index"] == 2
    assert all(row["reference_index"] is None for row in old[1:3])
    rows = replay(refs, preds)
    assert rows[0] == old[0] and rows[3] == old[3]
    for i in (1, 2):
        row = rows[i]
        assert row["reason"] == "consecutive_split_match" and row["overlap_rule"] == "anchored_split"
        assert row["reference_index"] == 1 and row["group_members"] == [1, 2]
        assert row["group_text"] == refs[1]["content"] and row["correctness"] == 1
        assert row["group_iou"] == pytest.approx(1)
        assert row["group_coverage"] == pytest.approx((0.11 * 0.60 + 0.07 * 0.43) / (0.18 * 0.60))
        assert row["best_iou"] == old[i]["best_iou"]
        assert row["prediction_characters"] == old[i]["prediction_characters"]
    assert all(
        row["reason"] == "geometry_frame_not_verified"
        for row in label_page(refs, preds, geometry_eligible=False)
    )


def test_readings_transcription_and_confidence_do_not_choose_the_boxes():
    refs, preds = sample()
    refs[1].update(content="Other reading", alternatives=["One two three four"])
    preds[0].update(content="Wrong", confidence=1)
    preds[1].update(confidence=0)
    rows = replay(refs, preds)
    assert rows[0]["correctness"] < 0.95
    assert rows[1]["reading"] == 1 and rows[1]["correctness"] == 1
    preds[1].update(content="Wrong text", confidence=1)
    changed = replay(refs, preds)
    assert changed[0] == rows[0]
    for i in (1, 2):
        assert changed[i]["correctness"] < 0.95
        assert changed[i]["group_members"] == rows[i]["group_members"] == [1, 2]
        assert changed[i]["overlap_rule"] == "anchored_split"


@pytest.mark.parametrize(
    "change",
    [
        "unclaimed",
        "weak",
        "unmirrored",
        "wide",
        "alternative_owner",
        "extra_reference",
        "nonconsecutive",
        "overlapping_fragments",
        "gap",
        "small_envelope",
        "empty_word",
        "uncertain",
        "table",
        "multipart",
        "support",
        "page",
    ],
)
def test_reject_unexplained_competition_or_incomplete_geometry(change):
    refs, preds = sample()
    if change == "unclaimed":
        preds.pop(0)
    elif change == "weak":
        preds[0] = item("Heading", 0.35, 0.18, 0.415, 0.24, "Section-header")
    elif change == "unmirrored":
        preds[0] = item("Heading", 0.35, 0.18, 0.45, 0.232, "Section-header")
    elif change == "wide":
        refs[0] = item("Heading", 0.35, 0.18, 0.45, 0.26, "Section-header")
        preds[0] = dict(refs[0])
    elif change == "alternative_owner":
        preds.append(dict(preds[0]))
    elif change == "extra_reference":
        refs.append(item("Note", 0.57, 0.24, 0.66, 0.25))
    elif change == "nonconsecutive":
        preds.insert(2, item("Elsewhere", 0.10, 0.80, 0.20, 0.90))
    elif change == "overlapping_fragments":
        preds[2] = item("three four", 0.15, 0.28, 0.58, 0.4)
    elif change == "gap":
        preds[2] = item("three four", 0.15, 0.36, 0.25, 0.4)
    elif change == "small_envelope":
        preds[1] = item("One two", 0.15, 0.22, 0.67, 0.33)
    elif change == "empty_word":
        preds[2]["content"] = ""
    elif change == "uncertain":
        refs[1]["uncertain"] = True
    elif change == "table":
        preds[2]["category"] = "Table"
    elif change == "multipart":
        preds[1]["source_multipart"] = True
    elif change == "support":
        preds[1]["support"] = {"source": "word_boxes", "boxes": []}
    elif change == "page":
        preds[2]["page"] = 2
    assert replay(refs, preds) == replay(refs, preds, policy="word_splits_v13")


def stacked():
    refs = [
        item("Previous", 0.1, 0.30, 0.9, 0.47),
        item("First line Second line", 0.2, 0.48, 0.8, 0.59),
        item("Next paragraph", 0.1, 0.584, 0.9, 0.644),
        item("Following", 0.1, 0.65, 0.9, 0.74),
    ]
    preds = [
        dict(refs[0]),
        item("First line", 0.2, 0.478, 0.8, 0.547),
        item("Second line", 0.25, 0.53, 0.75, 0.599),
        item("Next paragraph", 0.1, 0.582, 0.9, 0.644),
        dict(refs[-1]),
    ]
    return refs, preds


def test_overlapping_lines_and_intact_successor_keep_their_own_scores():
    refs, preds = stacked()
    old = replay(refs, preds, policy="word_splits_v13")
    rows = replay(refs, preds)
    assert all(old[i]["reference_index"] is None for i in (1, 2, 3))
    assert rows[0] == old[0] and rows[-1] == old[-1]
    for i in (1, 2, 3):
        assert rows[i]["overlap_rule"] == "anchored_row_split" and rows[i]["correctness"] == 1
        assert rows[i]["best_iou"] == old[i]["best_iou"]
    for i in (1, 2):
        assert rows[i]["group_members"] == [1, 2] and rows[i]["reference_index"] == 1
        assert rows[i]["group_iou"] == pytest.approx(0.11 / 0.121)
        assert rows[i]["group_coverage"] == pytest.approx((0.067 * 0.6 + 0.043 * 0.5) / (0.11 * 0.6))
    assert rows[3]["reference_index"] == 2 and "group_members" not in rows[3]
    preds[1].update(content="Wrong", confidence=1)
    changed = replay(refs, preds)
    assert all(changed[i]["reference_index"] == 1 and changed[i]["correctness"] < 0.95 for i in (1, 2))
    assert changed[3] == rows[3]
    assert all(r["reference_index"] is None for r in label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize(
    "issue",
    [
        "missing_upper",
        "missing_lower",
        "weak_anchor",
        "extra_claim",
        "extra_ref",
        "wrong_order",
        "too_much",
        "narrow",
        "weak_pair",
        "mixed_page",
        "unsupported",
        "multipart",
        "quad",
        "uncertain",
        "table",
        "empty",
        "out_of_order",
        "nonconsecutive",
    ],
)
def test_stacked_lines_need_a_closed_ordered_group_between_strong_anchors(issue):
    refs, preds = stacked()
    if issue == "missing_upper":
        preds.pop(0)
    if issue == "missing_lower":
        preds.pop()
    if issue == "weak_anchor":
        preds[-1] = item("Following", 0.1, 0.65, 0.6, 0.74)
    if issue == "extra_claim":
        preds.append(dict(preds[2]))
    if issue == "extra_ref":
        refs.append(item("Other", 0.48, 0.5, 0.6, 0.52))
    if issue == "wrong_order":
        preds[1], preds[2] = preds[2], preds[1]
    if issue == "too_much":
        preds[2] = item("Second line", 0.25, 0.515, 0.75, 0.599)
    if issue == "narrow":
        preds[2] = item("Second line", 0.40, 0.53, 0.60, 0.599)
    if issue == "weak_pair":
        preds[3] = item("Next paragraph", 0.1, 0.582, 0.78, 0.644)
    if issue == "mixed_page":
        preds[3]["page"] = 2
    if issue == "unsupported":
        preds[1]["support"] = {"source": "word_boxes", "boxes": []}
    if issue == "multipart":
        preds[1]["source_multipart"] = True
    if issue == "quad":
        refs[1]["source_region"] = dict(quad=[(1, 2)])
    if issue == "uncertain":
        refs[2]["uncertain"] = True
    if issue == "table":
        preds[2]["category"] = "Table"
    if issue == "empty":
        preds[1]["content"] = ""
    if issue == "out_of_order":
        refs[1], refs[2] = refs[2], refs[1]
    if issue == "nonconsecutive":
        preds.insert(2, item("Aside", 0.05, 0.1, 0.9, 0.2))
    assert all(r.get("overlap_rule") != "anchored_row_split" for r in replay(refs, preds))
