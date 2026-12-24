from copy import deepcopy

import pytest

from carp.study import blocks


def item(category, content, box):
    x, y, r, b = box
    return dict(page=1, category=category, content=content, bbox=[x, y, r, y, r, b, x, b])


def example():
    first = "<tr><td>Red</td><td>Green</td></tr><tr><td>Yellow</td><td>Blue</td></tr>"
    last = "<tr><td>Brown</td><td>Gold</td></tr>"
    divider = '<tr><td colspan="2">Other colors</td></tr>'
    refs = [
        item("Text", "Basic colors", (0.2, 0.20, 0.6, 0.24)),
        item("Table", f"<table>{first}</table>", (0.2, 0.23, 0.8, 0.29)),
        item("Section-header", "Other colors", (0.4, 0.285, 0.6, 0.31)),
        item("Table", f"<table>{last}</table>", (0.2, 0.30, 0.8, 0.34)),
        item("Text", "Available in sizes", (0.3, 0.33, 0.7, 0.37)),
    ]
    preds = [
        dict(refs[0]),
        item("Table", f"<table>{first}{divider}{last}</table>", (0.27, 0.234, 0.8, 0.34)),
        item("Text", "Other colors", (0.2, 0.24, 0.25, 0.32)),
        dict(refs[-1]),
    ]
    return refs, preds


@pytest.mark.parametrize("duplicate", [True, False])
def test_match_table_and_neighbors_without_absorbing_an_extra_box(duplicate):
    refs, preds = example()
    if not duplicate:
        del preds[2]
    original = deepcopy((refs, preds))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert original == (refs, preds)
    assert [rows[i]["reference_index"] for i in (0, -1)] == [0, 4]
    assert all(rows[i]["overlap_rule"] == "table_sections" for i in (0, 1, -1))
    assert all(rows[i]["correctness"] == 1 for i in (0, 1, -1))
    assert rows[1]["reference_indices"] == [1, 2, 3]
    assert rows[1]["group_iou"] == pytest.approx(0.53 * 0.106 / (0.6 * 0.11))
    assert 0.8 < rows[1]["group_coverage"] <= 1
    if duplicate:
        assert rows[2]["reference_index"] is None
        assert rows[2]["correctness"] is None
    for opts in (
        dict(geometry_eligible=False),
        dict(geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY),
    ):
        assert all(r.get("overlap_rule") != "table_sections" for r in blocks.label_page(refs, preds, **opts))


def test_errors_in_the_table_and_surrounding_text_still_count():
    refs, preds = example()
    preds[0]["content"] = "Basic"
    preds[1]["content"] = preds[1]["content"].replace("Other", "Extra").replace("Green", "")
    preds[-1]["content"] = "Other sizes"
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(0 < rows[i]["correctness"] < 1 for i in (0, 1, -1))
    assert "Extra" in rows[1]["prediction_text"]
    assert "Green" not in rows[1]["prediction_text"]
    assert "Green" in rows[1]["reference_text"]


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p[1].update(content=p[1]["content"].replace('colspan="2"', 'colspan="3"')),
        lambda r, p: p[1].update(content=p[1]["content"].replace('colspan="2"', 'rowspan="2"')),
        lambda r, p: p[1].update(content=p[1]["content"].replace("Other colors", "")),
        lambda r, p: p[1].update(content=p[1]["content"].replace("<td>Gold</td>", "")),
        lambda r, p: p[1].update(content=p[1]["content"] + r[1]["content"]),
        lambda r, p: r[3].update(content=r[1]["content"]),
        lambda r, p: r[2].update(uncertain=True),
        lambda r, p: p[1].update(source_multipart=True),
        lambda r, p: p[1].update(page=2),
        lambda r, p: p[2].update(bbox=r[2]["bbox"]),
        lambda r, p: p[2].update(bbox=r[1]["bbox"]),
        lambda r, p: p[1].update(bbox=r[1]["bbox"]),
        lambda r, p: p[-1].update(bbox=r[3]["bbox"]),
        lambda r, p: r.append(dict(r[2])),
        lambda r, p: p.append(dict(p[1])),
        lambda r, p: p.append(dict(p[0])),
    ],
)
def test_table_sections_require_the_grid_and_all_boundaries(change):
    refs, preds = example()
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r.get("overlap_rule") != "table_sections" for r in rows)


def test_flanking_lines_must_be_in_reading_order():
    refs, preds = example()
    for group in (refs, preds):
        group[0], group[-1] = group[-1], group[0]
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r.get("overlap_rule") != "table_sections" for r in rows)
