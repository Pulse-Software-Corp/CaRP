from copy import deepcopy

import pytest

from carp.study import blocks


def item(category, content, box, **extra):
    x, y, r, d = box
    return dict(page=1, category=category, content=content, bbox=[x, y, r, y, r, d, x, d], **extra)


def grid(caption=""):
    title = f"<caption>{caption}</caption>" if caption else ""
    rows = "<tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr>"
    return f"<table>{title}{rows}</table>"


def sample():
    caption = (0.47, 0.66, 0.55, 0.668)
    body = (0.16, 0.67, 0.40, 0.725)
    refs = [
        item("Section-header", "Sizes", (0.34, 0.624, 0.67, 0.66)),
        item("Section-header", "Prices", caption),
        item("Table", grid(), (0.156, 0.674, 0.46, 0.726)),
        item("Table", grid(), (0.55, 0.674, 0.85, 0.726)),
    ]
    preds = [
        dict(page=1, category="Text", content="Unlocated"),
        item("Text", "Sizes", (0.33, 0.615, 0.68, 0.673)),
        item("Text", "Prices", (0.55, 0.671, 0.85, 0.725)),
        item(
            "Table",
            grid("Prices"),
            (0.16, 0.66, 0.55, 0.725),
            source_multipart=True,
            item_boxes=[body, caption],
        ),
        item("Table", grid(), (0.55, 0.671, 0.63, 0.685)),
    ]
    return refs, preds


def test_separate_caption_and_table_do_not_credit_neighbor_or_duplicate():
    refs, preds = sample()
    before = deepcopy((refs, preds))
    previous = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)
    assert previous[3]["correctness"] is None
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert before == (refs, preds)
    assert rows[3]["reference_indices"] == [1, 2]
    assert rows[3]["correctness"] == 1 and rows[3]["group_iou"] > 0.9
    assert rows[3]["prediction_text"] == rows[3]["reference_text"] == "Prices A 1 B 2"
    assert rows[2]["reference_index"] is None and rows[4]["reference_index"] is None
    assert all(r["correctness"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))


def test_body_and_caption_errors_still_count():
    refs, preds = sample()
    preds[3]["content"] = grid("Costs").replace("2", "200")
    preds[3]["item_boxes"].reverse()
    preds[3]["confidence"] = 1
    row = blocks.label_page(refs, preds, geometry_eligible=True)[3]
    assert row["reference_indices"] == [1, 2] and row["correctness"] < 1
    assert row["prediction_text"] == "Costs A 1 B 200"


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "competing_table",
        "missing_heading",
        "missing_part",
        "other_page",
        "unknown_table",
        "uncertain",
        "extra_heading",
        "extra_grid",
        "wrong_shape",
        "unanchored",
        "clipped",
        "wrong_category",
    ],
)
def test_abstain_on_unverified_parts_or_competing_claims(problem):
    refs, preds = sample()
    if problem == "duplicate":
        preds.append(dict(preds[3]))
    if problem == "competing_table":
        preds.append(dict(refs[2]))
    if problem == "missing_heading":
        preds[3]["content"] = grid()
    if problem == "missing_part":
        preds[3].pop("item_boxes")
    if problem == "other_page":
        preds[3]["page"] = 2
    if problem == "unknown_table":
        preds[0]["category"] = "Table"
    if problem == "uncertain":
        refs[1]["uncertain"] = True
    if problem == "extra_heading":
        preds.append(dict(refs[1]))
    if problem == "extra_grid":
        preds[3]["content"] += grid()
    if problem == "wrong_shape":
        preds[3]["content"] = preds[3]["content"].replace("<td>2</td>", "")
    if problem == "unanchored":
        refs[0] = item("Text", "Sizes", (0.05, 0.1, 0.3, 0.2))
    if problem == "clipped":
        preds[3]["item_boxes"][0] = (0.16, 0.67, 0.2, 0.725)
    if problem == "wrong_category":
        refs[1]["category"] = "Text"
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert not any(r.get("reference_indices") == [1, 2] for r in rows)
