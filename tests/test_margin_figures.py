from copy import deepcopy

import pytest

from carp.study.blocks import label_page, normalized, overlap, rectangle
from carp.study.nested_blocks import margin_figures


def box(left, top, right, bottom):
    return [left, top, right, top, right, bottom, left, bottom]


def sample(*, above=True):
    text = "The survey recorded an increase in attendance during spring."
    paragraph = dict(
        content=text,
        category="Text",
        source_category="paragraph",
        page=1,
        bbox=box(0.1, 0.25, 0.9, 0.4) if above else box(0.1, 0.2, 0.9, 0.35),
    )
    figure = dict(
        content="Sample logo",
        category="Figure",
        source_category="figure",
        page=1,
        bbox=box(0.75, 0.2, 0.89, 0.22) if above else box(0.75, 0.38, 0.89, 0.4),
    )
    pred = dict(content=text, category="Text", page=1, bbox=box(0.1, 0.2, 0.9, 0.4))
    return paragraph, figure, pred


def replay(refs, preds, *, geometry_eligible=True, **options):
    before = deepcopy((refs, preds))
    rows = label_page(refs, preds, geometry_eligible=geometry_eligible, **options)
    assert (refs, preds) == before
    return rows


@pytest.mark.parametrize("above", [True, False])
def test_small_margin_figure_leaves_only_the_paragraph_as_the_scored_reference(above):
    paragraph, figure, pred = sample(above=above)
    refs = [figure, paragraph] if above else [paragraph, figure]
    (before,) = replay(refs, [pred], policy="word_splits_v13")
    assert before["correctness"] is None and before["reason"] == "split_merge_overlap_ambiguity"
    (row,) = replay(refs, [pred])
    assert row["reason"] == "resolved_overlap_match" and row["overlap_rule"] == "margin_figure"
    assert row["reference_index"] == refs.index(paragraph) and row["correctness"] == 1
    assert row["best_iou"] == before["best_iou"]
    assert row["reference_characters"] == row["prediction_characters"] == len(paragraph["content"])


def test_extra_native_text_is_still_scored_in_full():
    paragraph, figure, pred = sample()
    pred.update(content=figure["content"] + " " + pred["content"], confidence=0)
    (row,) = replay([paragraph, figure], [pred])
    assert row["overlap_rule"] == "margin_figure" and row["reference_index"] == 0
    assert row["prediction_characters"] == len(pred["content"])
    assert row["correctness"] == pytest.approx(len(paragraph["content"]) / len(pred["content"]))
    pred["confidence"] = 1
    assert replay([paragraph, figure], [pred]) == [row]


def test_preserve_claimed_pairs_and_real_text_groups():
    paragraph, figure, pred = sample()
    other = dict(paragraph, content="Independent", bbox=box(0.1, 0.7, 0.9, 0.8))
    refs, preds = [other, figure, paragraph], [dict(other), pred]
    old = replay(refs, preds, policy="word_splits_v13")
    kept, current = replay(refs, preds)
    assert kept == old[0] and kept["correctness"] == 1
    assert current["reference_index"] == 2 and current["overlap_rule"] == "margin_figure"
    refs = [dict(figure, category="Text", source_category="paragraph"), paragraph]
    (merged,) = replay(refs, [pred])
    assert merged["reference_indices"] == [0, 1] and merged["correctness"] < 1
    assert [merged] == replay(refs, [pred], policy="word_splits_v13")


def abstain(refs, preds):
    (row, *_) = replay(refs, preds)
    assert row["reference_index"] is None and row["correctness"] is None


def test_requires_verified_geometry_and_an_uncontested_paragraph():
    paragraph, figure, pred = sample()
    refs = [paragraph, figure]
    (unverified,) = replay(refs, [pred], geometry_eligible=False)
    assert unverified["reason"] == "geometry_frame_not_verified" and unverified["correctness"] is None
    rival = dict(paragraph, content="Competing text", bbox=box(0.15, 0.27, 0.35, 0.33))
    abstain([*refs, rival], [pred])
    abstain([*refs, paragraph], [pred])
    abstain(refs, [pred, rival])
    abstain(refs, [pred, dict(pred)])
    abstain(refs, [pred, dict(pred, bbox=figure["bbox"])])


@pytest.mark.parametrize(
    "change",
    [
        {"bbox": box(0.1, 0.2, 0.9, 0.245)},
        {"bbox": box(0.75, 0.245, 0.89, 0.265)},
        {"bbox": box(0.75, 0.29, 0.89, 0.31)},
        {"source_category": "chart"},
        {"source_region": {"quad": [[0, 1]]}},
        {"category": "Formula"},
        {"uncertain": True},
        {"page": 2},
    ],
)
def test_only_a_small_separate_margin_figure_can_be_excluded(change):
    paragraph, figure, pred = sample()
    abstain([paragraph, dict(figure, **change)], [pred])


def test_ineligible_text_or_weak_native_box_must_not_receive_a_score():
    paragraph, figure, pred = sample()
    for change in (
        {"uncertain": True},
        {"category": "Table"},
        {"content": " "},
        {"page": 2},
    ):
        abstain([dict(paragraph, **change), figure], [pred])
        abstain([paragraph, figure], [dict(pred, **change)])
    abstain([dict(paragraph, source_category="code"), figure], [pred])
    abstain([paragraph, figure], [dict(pred, source_multipart=True)])
    abstain([paragraph, figure], [dict(pred, bbox=box(0.1, 0.05, 0.9, 0.4))])


def test_two_figures_or_a_side_illustration_do_not_explain_vertical_padding():
    paragraph, figure, pred = sample()
    second = dict(figure, bbox=box(0.12, 0.21, 0.24, 0.23))
    abstain([paragraph, figure, second], [pred])
    side = dict(figure, bbox=box(0.12, 0.27, 0.14, 0.35))
    narrower = dict(paragraph, bbox=box(0.28, 0.2, 0.9, 0.4))
    abstain([narrower, side], [pred])


def test_recovery_cannot_reuse_a_reference_already_claimed_by_a_group():
    paragraph, figure, pred = sample()
    other = dict(paragraph, content="Independent", bbox=box(0.1, 0.7, 0.9, 0.8))
    refs, preds = [other, figure, paragraph], [dict(other), pred]
    rows = replay(refs, preds, policy="word_splits_v13")
    rb, pb = list(map(rectangle, refs)), list(map(rectangle, preds))
    intersections = [[overlap(p, r) for r in rb] for p in pb]
    texts = [normalized(r, reference=r) for r in refs]

    def candidates():
        return list(margin_figures(refs, preds, rb, pb, intersections, texts, rows))

    assert candidates() == [(1, 2)]
    for j in (1, 2):
        rows[0]["reference_indices"] = [0, j]
        assert not candidates()


def side_sample():
    paragraph, figure, pred = sample()
    paragraph.update(content="Spring", bbox=box(0.25, 0.2, 0.85, 0.3))
    figure.update(content="", source_category="chart", bbox=box(0.11, 0.2, 0.24, 0.3))
    pred.update(content="Spring", bbox=box(0.207, 0.2, 0.85, 0.3))
    icon = dict(figure, source_category="figure", bbox=box(0.08, 0.2, 0.21, 0.3))
    glyphs = []
    for n, c in enumerate(paragraph["content"]):
        ink = (0.25 + n / 10, 0.2, 0.35 + n / 10, 0.3)
        glyphs.append((c, ink, ink))
    return [figure, paragraph], [pred, icon], glyphs


@pytest.mark.parametrize("role", ["figure", "chart"])
def test_separate_side_icon_and_matching_print_leave_paragraph_text_scored_in_full(role):
    refs, preds, glyphs = side_sample()
    refs[0]["source_category"] = role
    old = replay(refs, preds, page_glyphs=glyphs, policy="word_splits_v13")
    assert old[0]["reason"] == "split_merge_overlap_ambiguity"
    row, visual = replay(refs, preds, page_glyphs=lambda: glyphs)
    assert visual == old[1] and visual["reason"] == "nontext_target"
    assert row["overlap_rule"] == "margin_figure" and row["reference_index"] == 1
    assert row["correctness"] == 1
    preds[0].update(content="String", confidence=0)
    changed, _ = replay(refs, preds, page_glyphs=glyphs)
    assert changed["reference_index"] == 1 and changed["correctness"] == pytest.approx(5 / 6)
    preds[0]["confidence"] = 1
    assert replay(refs, preds, page_glyphs=glyphs) == [changed, visual]


def test_side_icon_requires_complete_print_and_no_ink_in_either_visual_box():
    refs, preds, glyphs = side_sample()
    for x in (0.09, 0.22, 0.242):
        ink = (x, 0.21, x + 0.005, 0.25)
        row, _ = replay(refs, preds, page_glyphs=[*glyphs, ("X", ink, ink)])
        assert row["reference_index"] is None
    for missing in (None, glyphs[1:]):
        row, _ = replay(refs, preds, page_glyphs=missing)
        assert row["reference_index"] is None


def test_side_icon_requires_an_isolated_visual_match_and_a_shallow_overlap():
    refs, (pred, icon), glyphs = side_sample()
    for preds in (
        [pred],
        [pred, icon, dict(icon)],
        [pred, dict(icon, uncertain=True)],
        [pred, dict(icon, source_multipart=True)],
        [pred, dict(icon, category="Formula")],
        [pred, dict(icon, bbox=box(0.08, 0.2, 0.15, 0.3))],
        [dict(pred, bbox=box(0.16, 0.2, 0.85, 0.3)), icon],
    ):
        row, *_ = replay(refs, preds, page_glyphs=glyphs)
        assert row["reference_index"] is None and row["correctness"] is None
