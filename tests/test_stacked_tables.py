from copy import deepcopy

import pytest

from carp.study import blocks


def item(category, content, box, **fields):
    x, y, r, b = box
    return dict(page=1, category=category, content=content, bbox=[x, y, r, y, r, b, x, b], **fields)


def grid(columns, caption=""):
    title = f"<caption>{caption}</caption>" if caption else ""
    cells = "".join(f"<td>{n}</td>" for n in range(columns))
    return f"<table>{title}<tr>{cells}</tr><tr>{cells}</tr></table>"


def example():
    caption = (0.25, 0.10, 0.75, 0.14)
    refs = [
        item("Caption", "Sample data", caption),
        item("Table", grid(3), (0.18, 0.16, 0.82, 0.45)),
        item("Table", grid(2), (0.22, 0.45, 0.78, 0.76)),
    ]
    preds = [
        item(
            "Table",
            grid(3, "Sample data"),
            (0.18, 0.10, 0.82, 0.76),
            source_multipart=True,
            item_boxes=[(0.18, 0.16, 0.82, 0.76), caption],
        ),
        dict(refs[2]),
    ]
    return refs, preds


def test_native_caption_and_distinct_stacked_grids():
    refs, preds = example()
    before = deepcopy((refs, preds))
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)
    assert all(row["correctness"] is None for row in old)
    upper, lower = blocks.label_page(refs, preds, geometry_eligible=True)
    assert before == (refs, preds)
    assert upper["overlap_rule"] == lower["overlap_rule"] == "stacked_tables"
    assert upper["reference_indices"] == [0, 1]
    assert lower["reference_index"] == 2
    assert upper["correctness"] == lower["correctness"] == 1
    assert upper["group_iou"] == pytest.approx(0.35 / 0.66)
    assert all(row["correctness"] is None for row in blocks.label_page(refs, preds, geometry_eligible=False))


def test_all_caption_and_cell_errors_still_count():
    refs, preds = example()
    preds[0]["content"] = grid(3, "Other caption").replace("2", "999")
    preds[1]["content"] = grid(2).replace("1", "333")
    upper, lower = blocks.label_page(refs, preds, geometry_eligible=True)
    assert upper["overlap_rule"] == lower["overlap_rule"] == "stacked_tables"
    assert "Other caption" in upper["prediction_text"] and "999" in upper["prediction_text"]
    assert upper["correctness"] < 0.95 and lower["correctness"] < 0.95


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p[0].update(content=grid(3)),
        lambda r, p: p[0].update(content=grid(2, "Sample data")),
        lambda r, p: p[0].update(content=grid(3, "Sample data") + grid(2)),
        lambda r, p: p[1].update(content=grid(2).replace("<td>1</td>", "", 1)),
        lambda r, p: p[1].update(content=grid(2).replace("<td>", '<td colspan="2">', 1)),
        lambda r, p: p[1].update(content=""),
        lambda r, p: p[1].update(page=2),
        lambda r, p: r[1].update(uncertain=True),
        lambda r, p: p[1].update(source_multipart=True),
        lambda r, p: p[0].update(item_boxes=[(0.18, 0.16, 0.82, 0.76), (0.4, 0.1, 0.75, 0.14)]),
        lambda r, p: p[0].pop("item_boxes"),
        lambda r, p: p.append(dict(p[1])),
        lambda r, p: r.append(dict(r[0])),
        lambda r, p: (r[2].update(content=grid(3)), p[1].update(content=grid(3))),
    ],
)
def test_reject_ambiguous_or_incomplete_tables(change):
    refs, preds = example()
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row.get("overlap_rule") != "stacked_tables" for row in rows)


def test_separate_lower_table_can_be_taller_than_the_upper_group():
    refs, preds = example()
    refs[1] = item("Table", grid(3), (0.18, 0.16, 0.82, 0.30))
    refs[2] = item("Table", grid(2), (0.22, 0.30, 0.78, 0.76))
    preds[1] = dict(refs[2])
    upper, lower = blocks.label_page(refs, preds, geometry_eligible=True)
    assert upper["reference_indices"] == [0, 1] and lower["reference_index"] == 2
    assert upper["group_iou"] == pytest.approx(0.20 / 0.66)
    assert upper["correctness"] == lower["correctness"] == 1


def test_lower_box_cannot_explain_a_large_gap_above_it():
    refs, preds = example()
    refs[1] = item("Table", grid(3), (0.18, 0.16, 0.82, 0.30))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row.get("overlap_rule") != "stacked_tables" for row in rows)
