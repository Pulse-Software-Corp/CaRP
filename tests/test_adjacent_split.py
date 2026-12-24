from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def block(text, top, bottom, *, ink=None, **extra):
    if ink:
        y, end = ink
        extra["support"] = dict(source="word_boxes", boxes=[[0.1, y, 0.3, end], [0.32, y, 0.5, end]])
    return dict(
        page=1, category="Text", content=text, bbox=[0.1, top, 0.5, top, 0.5, bottom, 0.1, bottom], **extra
    )


def sample(*, below=False):
    refs = [
        block("Signed today", 0.10, 0.30, source_category="paragraph"),
        block("River North Hazel Cedar Lake West", 0.30, 0.60, source_category="paragraph"),
    ]
    preds = [
        block("Signed today", 0.08, 0.31, ink=(0.105, 0.29)),
        block("River North", 0.27, 0.40, ink=(0.305, 0.395)),
        block("Hazel Cedar", 0.37, 0.50, ink=(0.405, 0.495)),
        block("Lake West", 0.47, 0.60, ink=(0.505, 0.595)),
    ]
    if below:
        refs = [refs[1], block("Signed today", 0.60, 0.80, source_category="paragraph")]
        preds = preds[1:3] + [
            block("Lake West", 0.47, 0.64, ink=(0.505, 0.595)),
            block("Signed today", 0.59, 0.82, ink=(0.61, 0.795)),
        ]
    return refs, preds


@pytest.mark.parametrize("below", [False, True])
def test_tight_lines_resolve_neighbor_and_split_in_one_step(below):
    refs, preds = sample(below=below)
    original = deepcopy((refs, preds))
    old = label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    assert all(row["correctness"] is None for row in old)
    rows = label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == original
    assert all(row["overlap_rule"] == "adjacent_word_split" and row["correctness"] == 1 for row in rows)
    assert [row["best_iou"] for row in rows] == [row["best_iou"] for row in old]
    pair = rows.pop(-1 if below else 0)
    assert pair["reason"] == "resolved_overlap_match"
    assert pair["reference_index"] == (1 if below else 0)
    for row in rows:
        assert row["reason"] == "consecutive_split_match"
        assert row["reference_index"] == (0 if below else 1)
        assert row["group_members"] == ([0, 1, 2] if below else [1, 2, 3])
        assert row["group_iou"] == pytest.approx(0.29 / 0.30)
        assert row["group_coverage"] == pytest.approx(0.90)


def test_match_uses_geometry_and_grades_the_original_text():
    refs, preds = sample()
    preds[2].update(content="Other label", confidence=1)
    pair, *group = label_page(refs, preds, geometry_eligible=True)
    assert pair["correctness"] == 1
    for row in group:
        assert row["group_text"] == "River North Other label Lake West"
        assert row["reference_index"] == 1 and row["correctness"] < 0.95


@pytest.mark.parametrize(
    "change",
    [
        "unverified",
        "heading",
        "source_heading",
        "table",
        "uncertain",
        "alternative",
        "blank",
        "bad_page",
        "missing_neighbor",
        "missing_line",
        "one_word",
        "duplicate",
        "overlap",
        "shared_margin",
        "outside_reference",
        "sparse",
        "reordered",
        "interrupted",
        "extra_prediction",
        "extra_reference",
    ],
)
def test_missing_or_contested_evidence_abstains_for_both_sides(change):
    refs, preds = sample()
    words = preds[1]["support"]["boxes"]
    if change == "heading":
        preds[0]["category"] = "Section-header"
    elif change == "source_heading":
        refs[1]["source_category"] = "section_header"
    elif change == "table":
        preds[1]["category"] = "Table"
    elif change == "uncertain":
        refs[0]["uncertain"] = True
    elif change == "alternative":
        refs[1]["alternatives"] = ["Other reading"]
    elif change == "blank":
        preds[3]["content"] = ""
    elif change == "bad_page":
        preds[3]["support"]["page"] = 2
    elif change == "missing_neighbor":
        del preds[0]["support"]
    elif change == "missing_line":
        del preds[3]["support"]
    elif change == "one_word":
        words.pop()
    elif change == "duplicate":
        words.append(words[0])
    elif change == "overlap":
        words[0][1] = 0.285
    elif change == "shared_margin":
        words.append([0.1, 0.305, 0.13, 0.31])
    elif change == "outside_reference":
        words.append([0.1, 0.275, 0.13, 0.295])
    elif change == "sparse":
        words[0][2], words[1][0] = 0.11, 0.49
    elif change == "reordered":
        preds[1], preds[2] = preds[2], preds[1]
    elif change == "interrupted":
        preds.insert(2, block("Other", 0.75, 0.85))
    elif change == "extra_prediction":
        preds.append(deepcopy(preds[-1]))
    elif change == "extra_reference":
        refs.append(deepcopy(refs[-1]))
    rows = label_page(refs, preds, geometry_eligible=change != "unverified")
    assert all(row.get("overlap_rule") != "adjacent_word_split" for row in rows)
