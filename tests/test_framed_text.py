from copy import deepcopy

import pytest

from carp.study import blocks


def item(role, box, text=""):
    x, y, r, d = box
    return dict(category=role, page=1, bbox=[x, y, r, y, r, d, x, d], content=text)


def layout():
    refs = [
        item("Figure", (0.1, 0.1, 0.9, 0.3)),
        item("Figure", (0.1, 0.3, 0.25, 0.6)),
        item("Figure", (0.75, 0.3, 0.9, 0.6)),
        item("Section-header", (0.35, 0.35, 0.65, 0.37), "The heading"),
        item("Text", (0.26, 0.46, 0.74, 0.60), "The first paragraph"),
        item("Text", (0.12, 0.61, 0.88, 0.65), "continues below."),
        item("Text", (0.12, 0.655, 0.88, 0.73), "More text."),
    ]
    preds = [
        item("Figure", (0.1, 0.1, 0.9, 0.6)),
        deepcopy(refs[3]),
        item("Text", (0.12, 0.46, 0.88, 0.73), "The first paragraph continues below. More text."),
    ]
    return refs, preds


def score(refs, preds):
    return blocks.label_page(refs, preds, geometry_eligible=True)


def words(*boxes):
    return dict(source="word_boxes", boxes=list(boxes))


def test_frame_leaves_text_eligible_and_art_unscored():
    refs, preds = layout()
    art, heading, group = score(refs, preds)
    assert art["reason"] == "nontext_target"
    assert heading["reference_index"] == 3 and heading["correctness"] == 1
    assert heading["overlap_rule"] == group["overlap_rule"] == "framed_text"
    assert group["reference_indices"] == [4, 5, 6] and group["correctness"] == 1
    assert group["group_iou"] == 1 and group["best_iou"] < 0.5
    preds[1]["content"] = preds[2]["content"] = "Wrong"
    _, heading, group = score(refs, preds)
    assert heading["reference_index"] == 3 and heading["correctness"] < 0.95
    assert group["reference_indices"] == [4, 5, 6] and group["correctness"] < 0.95
    assert all(r["reference_index"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize("picture", [False, True])
def test_complete_two_region_group_with_separate_continuation(picture):
    refs, preds = layout()
    preds[2] = item("Text", (0.12, 0.46, 0.88, 0.65), "The first paragraph continues below.")
    preds[2]["support"] = words((0.26, 0.46, 0.74, 0.60), (0.12, 0.61, 0.88, 0.65))
    preds.append(deepcopy(refs[6]))
    if not picture:
        preds.pop(0)
    group, separate = score(refs, preds)[-2:]
    assert group["reference_indices"] == [4, 5] and group["correctness"] == 1
    assert group["overlap_rule"] == "framed_text" and separate["reference_index"] == 6


def test_single_paragraph_and_padded_heading_require_independent_anchors():
    refs, preds = layout()
    preds[1] = item("Text", (0.35, 0.344, 0.65, 0.376), "The heading")
    preds[2] = deepcopy(refs[4])
    assert score(refs, preds)[1]["reference_index"] is None
    preds[1]["support"] = words((0.35, 0.348, 0.4, 0.372), (0.41, 0.348, 0.65, 0.372))
    _, heading, first = score(refs, preds)
    assert heading["reference_index"] == 3 and heading["correctness"] == 1
    assert first["reference_index"] == 4 and first["correctness"] == 1
    assert heading["overlap_rule"] == first["overlap_rule"] == "framed_text"
    preds[1]["support"] = words((0.35, 0.348, 0.36, 0.372), (0.64, 0.348, 0.65, 0.372))
    assert score(refs, preds)[1]["reference_index"] is None


@pytest.mark.parametrize(
    "issue",
    [
        "unrelated_art",
        "uncertain",
        "incomplete",
        "quad",
        "multipart",
        "rival",
        "rival_ref",
        "other_page",
        "word_missing",
        "word_in_art",
        "figure_words",
        "gap",
        "wrong_width",
        "order",
        "nonconsecutive",
        "table",
        "narrow",
        "literal",
        "tiny",
    ],
)
def test_ambiguous_or_incomplete_layout_stays_unresolved(issue):
    refs, preds = layout()
    if issue == "unrelated_art":
        preds[0] = item("Figure", (0.1, 0.1, 0.9, 0.5))
    elif issue == "uncertain":
        refs[1]["uncertain"] = True
    elif issue == "incomplete":
        refs.pop(0)
    elif issue == "quad":
        refs[4]["source_region"] = dict(quad=[(1, 2)])
    elif issue == "multipart":
        preds[2]["source_multipart"] = True
    elif issue == "rival":
        preds.append(deepcopy(refs[4]))
    elif issue == "rival_ref":
        refs.append(deepcopy(refs[4]))
    elif issue == "other_page":
        preds[2]["page"] = 2
    elif issue == "word_missing":
        preds[2]["support"] = words((0.26, 0.46, 0.74, 0.60), (0.12, 0.655, 0.88, 0.73))
    elif issue == "word_in_art":
        preds[2]["support"] = words(
            (0.26, 0.46, 0.74, 0.60),
            (0.12, 0.61, 0.88, 0.65),
            (0.12, 0.655, 0.88, 0.73),
            (0.15, 0.51, 0.21, 0.57),
        )
    elif issue == "figure_words":
        preds[0]["support"] = words((0.3, 0.48, 0.4, 0.55))
    elif issue == "gap":
        refs[4] = item("Text", (0.26, 0.46, 0.74, 0.53), "The first paragraph")
    elif issue == "wrong_width":
        refs[5] = item("Text", (0.26, 0.61, 0.8, 0.65), "continues below.")
    elif issue == "order":
        refs[5], refs[6] = refs[6], refs[5]
    elif issue == "nonconsecutive":
        refs.insert(5, item("Text", (0.1, 0.8, 0.7, 0.9), "Elsewhere."))
    elif issue == "table":
        refs[4]["category"] = "Table"
    elif issue == "narrow":
        refs[4] = item("Text", (0.26, 0.46, 0.62, 0.60), "The first paragraph")
    elif issue == "literal":
        preds[2]["content"] = "<code>text</code>"
    elif issue == "tiny":
        preds[2] = item("Text", (0.32, 0.46, 0.39, 0.48), "The")
    assert score(refs, preds)[2].get("overlap_rule") != "framed_text"
