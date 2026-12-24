from copy import deepcopy

import pytest

from carp.study.blocks import BLOCK_POLICY, CAPTION_POLICY, ICON_POLICY, label_page


def box(left, top, right, bottom):
    return [left, top, right, top, right, bottom, left, bottom]


def example(right=False, kind="Figure"):
    ref = dict(
        page=1, category="Text", source_category="paragraph", content="TEST", bbox=box(0.1, 0.2, 0.9, 0.3)
    )
    x, end = (0.11, 0.79) if right else (0.21, 0.89)
    text = dict(page=1, category="Text", content="TEST", bbox=box(x, 0.21, end, 0.29))
    bounds = box(0.83, 0.21, 0.9, 0.29) if right else box(0.1, 0.21, 0.17, 0.29)
    icon = dict(page=1, category=kind, content="Icon", bbox=bounds)
    glyphs = []
    for i, char in enumerate(ref["content"]):
        ink = (x + 0.17 * i, 0.21, x + 0.17 * (i + 1), 0.29)
        glyphs.append((char, ink, ink))
    return ref, text, icon, glyphs


@pytest.mark.parametrize(("right", "kind"), [(False, "Figure"), (True, "image"), (False, "PICTURE")])
def test_detached_icon_preserves_only_the_text_pair(right, kind):
    ref, text, icon, glyphs = example(right, kind)
    preds = [text, icon] if right else [icon, text]
    original = deepcopy((ref, preds, glyphs))
    rows = label_page([ref], preds, geometry_eligible=True, page_glyphs=glyphs)
    assert (ref, preds, glyphs) == original
    hit, visual = rows if right else rows[::-1]
    assert hit["reason"] == "resolved_overlap_match" and hit["overlap_rule"] == "detached_icon"
    assert hit["reference_index"] == 0 and hit["correctness"] == 1
    assert hit["best_iou"] == pytest.approx(0.68)
    assert visual["reason"] == "nontext_target" and visual["correctness"] is None
    assert visual["reference_index"] is None

    text.update(content="XXXX", confidence=1.0)
    wrong = label_page([ref], preds, geometry_eligible=True, page_glyphs=glyphs)[preds.index(text)]
    assert wrong["reference_index"] == 0 and wrong["correctness"] == 0


def test_detached_icon_requires_current_policy_verified_frame_and_same_page():
    assert BLOCK_POLICY == "ordered_regions_v26" and ICON_POLICY == "inline_icons_v10"
    ref, text, icon, glyphs = example()
    assert label_page(
        [ref], [text, icon], geometry_eligible=True, policy=ICON_POLICY, page_glyphs=glyphs
    ) == label_page([ref], [text, icon], geometry_eligible=True, page_glyphs=glyphs)
    old = label_page([ref], [text, icon], geometry_eligible=True, policy=CAPTION_POLICY, page_glyphs=glyphs)
    assert old[0]["reason"] == "split_merge_overlap_ambiguity" and old[0]["correctness"] is None
    assert (
        label_page([ref], [text, icon], geometry_eligible=False, page_glyphs=glyphs)[0]["correctness"] is None
    )
    icon["page"] = 2
    assert (
        label_page([ref], [text, icon], geometry_eligible=True, page_glyphs=glyphs)[0]["correctness"] is None
    )


def test_missing_incomplete_or_conflicting_print_cannot_release_the_match():
    ref, text, icon, glyphs = example()
    mark = (0.12, 0.22, 0.14, 0.28)
    for printed in (None, [], glyphs[:-1], glyphs + [("*", mark, mark)]):
        row = label_page([ref], [text, icon], geometry_eligible=True, page_glyphs=printed)[0]
        assert row["correctness"] is None


def test_glyph_center_on_a_shared_edge_is_also_inside_the_icon():
    ref, text, icon, glyphs = example()
    icon["bbox"] = box(0.18, 0.21, 0.25, 0.29)
    text["bbox"] = box(0.25, 0.21, 0.89, 0.29)
    ink = (0.21, 0.21, 0.29, 0.29)
    glyphs[0] = ("T", ink, ink)
    row = label_page([ref], [text, icon], geometry_eligible=True, page_glyphs=glyphs)[0]
    assert row["correctness"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"category": "Formula"},
        {"category": "Chart"},
        {"uncertain": True},
        {"item_boxes": [[0.1, 0.21, 0.13, 0.29], [0.14, 0.21, 0.17, 0.29]]},
        {"bbox": box(0.1, 0.2, 0.2, 0.3)},
        {"bbox": box(0.099, 0.21, 0.17, 0.29)},
        {"bbox": box(0.16, 0.21, 0.22, 0.29)},
        {"bbox": box(0.1, 0.2, 0.17, 0.245)},
    ],
)
def test_only_a_small_isolated_inline_visual_qualifies(changes):
    ref, text, icon, glyphs = example()
    row = label_page([ref], [text, icon | changes], geometry_eligible=True, page_glyphs=glyphs)[0]
    assert row["correctness"] is None


def test_ambiguous_or_ineligible_text_stays_unmatched():
    ref, text, icon, glyphs = example()
    parts = [[0.21, 0.21, 0.5, 0.29], [0.52, 0.21, 0.89, 0.29]]
    for refs, preds in (
        ([ref, ref], [text, icon]),
        ([ref], [text, icon, text]),
        ([ref], [text, icon, icon]),
        ([dict(ref, uncertain=True)], [text, icon]),
        ([dict(ref, source_category="code")], [text, icon]),
        ([ref], [dict(text, content=" "), icon]),
        ([ref], [dict(text, category="Table"), icon]),
        ([ref], [dict(text, source_multipart=True), icon]),
        ([ref], [text, dict(icon, source_category="chart")]),
        ([ref], [dict(text, item_boxes=parts), icon]),
        ([ref], [dict(text, item_boxes=[parts[0], [0.65, 0.21, 0.88, 0.29]]), icon]),
        ([ref], [text, dict(icon, support={"source": "item_parts", "page": 2, "boxes": parts})]),
    ):
        row = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]
        assert row["correctness"] is None


def test_native_segments_and_chart_labels_prevent_icon_matches():
    ref, text, icon, glyphs = example()

    def score(label, segments):
        visual = dict(icon, source_item={"bbox": [{"label": label}]})
        prediction = dict(text, source_item={"bbox": segments})
        row = label_page([ref], [prediction, visual], geometry_eligible=True, page_glyphs=glyphs)[0]
        return row["correctness"]

    single = [{"x": 210, "y": 210, "w": 680, "h": 80}]
    split = [{"x": 210, "y": 210, "w": 120, "h": 80}, {"x": 650, "y": 210, "w": 240, "h": 80}]
    assert score("image", single) == 1
    assert score("chart", single) is None
    assert score("image", split) is None
