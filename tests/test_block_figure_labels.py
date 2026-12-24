from copy import deepcopy

import pytest

from carp.study import blocks


def item(box, category, text):
    x, y, r, d = box
    return dict(page=1, category=category, content=text, bbox=[x, y, r, y, r, d, x, d])


def sample():
    refs, preds = [], []
    for x, name in zip((200, 400, 600), ("East", "South", "North"), strict=True):
        label = item((x / 1000, 0.12, (x + 10) / 1000, 0.24), "Text", name)
        preds.append(deepcopy(label))
        label.update(
            source_category="other",
            source_region={"quad": [[x, 240], [x, 120], [x + 10, 120], [x + 10, 240]]},
        )
        refs.append(label)
    refs.append(item((0.1, 0.25, 0.9, 0.9), "Figure", "Illustration"))
    preds.append(item((0.1, 0.1, 0.9, 0.9), "Figure", ""))
    return refs, preds


def test_separate_labels_still_use_the_normal_text_score():
    refs, preds = sample()
    preds[1].update(content="Wrong", confidence=1)
    preds.insert(0, dict(page=1, category="Text", content="No coordinates"))
    preds.append(item((0.13, 0.4, 0.21, 0.5), "Text", "Inside the illustration"))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [r["reference_index"] for r in rows] == [None, 0, 1, 2, None, None]
    assert all(r.get("overlap_rule") == "figure_labels" for r in rows[1:4])
    assert rows[1]["correctness"] == rows[3]["correctness"] == 1
    assert rows[2]["correctness"] < 1
    assert rows[4]["reason"] == "nontext_target" and rows[4]["correctness"] is None


@pytest.mark.parametrize(
    "issue",
    [
        "unverified",
        "mixed",
        "chart",
        "prediction_chart",
        "multipart",
        "skew",
        "uncertain",
        "rival",
        "word_support",
        "inside",
        "no_image",
        "weak",
        "two",
    ],
)
def test_no_visual_or_ambiguous_text_override(issue):
    refs, preds = sample()
    if issue == "mixed":
        preds[-1]["page"] = 2
    if issue == "chart":
        refs[-1]["source_category"] = "chart"
    if issue == "prediction_chart":
        preds[-1]["source_category"] = "Chart"
    if issue == "multipart":
        preds[-1]["source_multipart"] = True
    if issue == "skew":
        refs[1]["source_region"]["quad"][0][0] += 1
    if issue == "uncertain":
        refs[1]["uncertain"] = True
    if issue == "rival":
        preds.append(preds[1])
    if issue == "word_support":
        preds[0]["support"] = dict(source="word_boxes", boxes=[[0.1, 0.11, 0.21, 0.15]])
    if issue == "inside":
        refs[-1] = deepcopy(preds[-1])
    if issue == "no_image":
        refs.pop()
    if issue == "weak":
        refs[-1] = item((0.1, 0.38, 0.9, 0.9), "Figure", "")
    if issue == "two":
        refs.pop(0)
        preds.pop(0)
    rows = blocks.label_page(refs, preds, geometry_eligible=issue != "unverified")
    assert all(row.get("overlap_rule") != "figure_labels" for row in rows)
