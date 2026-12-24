from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, box, category="Text", **kw):
    a, b, c, d = box
    return dict(content=text, bbox=[a, b, c, b, c, d, a, d], page=1, category=category, **kw)


def paragraph():
    whole = item("Blue skies and green hills", (0.2, 0.3, 0.8, 0.5))
    parts = [item("Blue skies", (0.2, 0.3, 0.8, 0.42)), item("and green hills", (0.2, 0.38, 0.8, 0.5))]
    return whole, parts


@pytest.mark.parametrize("split", [False, True])
def test_overlapping_lines_score_in_order_without_using_text_to_select_links(split):
    whole, parts = paragraph()
    refs, preds = ([whole], parts) if split else (parts, [whole])
    before = deepcopy((refs, preds))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert all(row["overlap_rule"] == "isolated_rows" for row in rows)
    assert all(row["group_coverage"] == pytest.approx(1) and row["correctness"] == 1 for row in rows)
    assert rows[0]["group_members" if split else "reference_indices"] == [0, 1]
    for options in (
        dict(geometry_eligible=False),
        dict(geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY),
    ):
        assert all(row["correctness"] is None for row in blocks.label_page(refs, preds, **options))
    whole.update(content="Red skies and grey hills")
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row["overlap_rule"] == "isolated_rows" and 0 < row["correctness"] < 1 for row in changed)


@pytest.mark.parametrize(
    "change",
    [
        lambda w, p: p.reverse(),
        lambda w, p: p[0].update(page=2),
        lambda w, p: p[1].update(uncertain=True),
        lambda w, p: p[1].update(source_multipart=True),
        lambda w, p: p[0].update(category="Caption"),
        lambda w, p: w.update(category="Table"),
        lambda w, p: w.update(source_category="code"),
        lambda w, p: w.update(content="<code>red</code>"),
        lambda w, p: p[1].update(source_region={"quad": [[0, 1]]}),
        lambda w, p: p[1].update(bbox=p[0]["bbox"]),
        lambda w, p: p.append(dict(p[0])),
        lambda w, p: p.insert(1, item("Other", (0.1, 0.7, 0.4, 0.8))),
    ],
)
def test_reject_foreign_content_and_competing_geometry(change):
    whole, parts = paragraph()
    change(whole, parts)
    for refs, preds in (([whole], parts), (parts, [whole])):
        rows = blocks.label_page(refs, preds, geometry_eligible=True)
        assert all(row.get("overlap_rule") != "isolated_rows" for row in rows)


def form():
    fields = [
        item("Name", (0.1, 0.2, 0.4, 0.22), source_category="form_field"),
        item("Age", (0.5, 0.2, 0.8, 0.22), source_category="form_field"),
        item("Notes", (0.1, 0.3, 0.8, 0.32), source_category="form_field"),
    ]
    native = item(
        '<table><tr><td>Name</td><td>Age</td></tr><tr><td colspan="2">Notes</td></tr></table>',
        (0.1, 0.2, 0.8, 0.32),
        "Table",
    )
    return fields, native


def test_form_grid_requires_all_occupied_cells_and_counts_label_errors():
    fields, native = form()
    (row,) = blocks.label_page(fields, [native], geometry_eligible=True)
    assert row["reference_indices"] == [0, 1, 2]
    assert row["overlap_rule"] == "field_grid" and row["correctness"] == 1
    native["content"] = native["content"].replace("Age", "Date")
    (row,) = blocks.label_page(fields, [native], geometry_eligible=True)
    assert row["overlap_rule"] == "field_grid" and 0 < row["correctness"] < 1


@pytest.mark.parametrize(
    "change",
    [
        lambda f, n: f[2].update(source_category="paragraph"),
        lambda f, n: f[2].update(bbox=item("", (0.1, 0.3, 0.6, 0.32))["bbox"]),
        lambda f, n: n.update(content=n["content"].replace("Age", "")),
        lambda f, n: n.update(content=n["content"].replace("colspan", "rowspan")),
        lambda f, n: n.update(content=n["content"].replace('colspan="2"', 'colspan="3"')),
        lambda f, n: n.update(content=n["content"].replace("Notes", "<code>Notes</code>")),
        lambda f, n: n.update(content=n["content"] + n["content"]),
    ],
)
def test_form_grid_abstains_on_ambiguous_cells(change):
    fields, native = form()
    change(fields, native)
    (row,) = blocks.label_page(fields, [native], geometry_eligible=True)
    assert row.get("overlap_rule") != "field_grid"


def test_partial_word_evidence_cannot_be_replaced_by_box_layout():
    whole, parts = paragraph()
    parts[0]["support"] = dict(source="word_boxes", boxes=[[0.21, 0.31, 0.76, 0.38]])
    rows = blocks.label_page([whole], parts, geometry_eligible=True)
    assert all(row["reference_index"] is None for row in rows)


def signed_header():
    title = item("A map", (0.1, 0.1, 0.48, 0.145), "Title")
    refs = [
        title,
        item("Read", (0.52, 0.1, 0.62, 0.14), "Section-header"),
        item("these rules", (0.63, 0.1, 0.89, 0.14)),
        item("before playing", (0.08, 0.15, 0.91, 0.2), alternatives=["before starting"]),
        item("", (0.876, 0.178, 0.905, 0.195), "Figure", source_category="signature"),
        item("A. Writer", (0.87, 0.175, 0.925, 0.195), source_category="signature"),
    ]
    preds = [
        dict(title),
        item("Read these rules before starting", (0.08, 0.1, 0.9, 0.2)),
        item("A. Writer", (0.87, 0.175, 0.925, 0.195)),
    ]
    return refs, preds


def test_signed_rows_credit_the_title_and_signature_only_once():
    refs, preds = signed_header()
    before = deepcopy((refs, preds))
    title, group, signature = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert title["reference_index"] == 0 and title["overlap_rule"] == "nested_heading"
    assert group["overlap_rule"] == "signed_rows" and group["reference_indices"] == [1, 2, 3]
    assert group["correctness"] == 1 and group["reference_readings"] == [0, 0, 1]
    assert signature["overlap_rule"] == "signature" and signature["reference_index"] == 5
    assert signature["correctness"] == 1
    preds[1].update(content="XYZ", confidence=1)
    preds[2].update(content="ZZZ", confidence=0)
    _, wrong, sig = blocks.label_page(refs, preds, geometry_eligible=True)
    assert wrong["reference_indices"] == [1, 2, 3] and wrong["correctness"] == 0
    assert sig["reference_index"] == 5 and sig["correctness"] == 0
    for options in (
        dict(geometry_eligible=False),
        dict(geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY),
    ):
        assert all(r["correctness"] is None for r in blocks.label_page(refs, preds, **options)[1:])


def test_signature_and_combined_title_require_consistent_word_locations():
    refs, preds = signed_header()
    combined = dict(preds[1], category="Title", content="A map " + preds[1]["content"])
    combined["support"] = dict(
        source="word_boxes",
        boxes=[
            [0.1, 0.1, 0.47, 0.14],
            [0.52, 0.1, 0.62, 0.14],
            [0.63, 0.1, 0.89, 0.14],
            [0.08, 0.15, 0.85, 0.2],
        ],
    )
    signature = dict(preds[2], support=dict(source="word_boxes", boxes=[[0.87, 0.175, 0.925, 0.195]]))
    group, mark = blocks.label_page(refs, [combined, signature], geometry_eligible=True)
    assert group["reference_indices"] == [0, 1, 2, 3] and group["correctness"] == 1
    assert mark["reference_index"] == 5
    for extra in [[0.1, 0.12, 0.3, 0.13], [0.875, 0.18, 0.9, 0.195]]:
        combined["support"]["boxes"].append(extra)
        assert all(
            row["correctness"] is None
            for row in blocks.label_page(refs, [combined, signature], geometry_eligible=True)
        )
        combined["support"]["boxes"].pop()


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: r[2].update(uncertain=True),
        lambda r, p: r[3].update(source_multipart=True),
        lambda r, p: r[4].update(source_category="figure"),
        lambda r, p: r[5].update(uncertain=True),
        lambda r, p: r[5].update(source_category="paragraph"),
        lambda r, p: r.append(dict(r[5])),
        lambda r, p: p.append(dict(p[2])),
        lambda r, p: p.append(dict(r[1])),
        lambda r, p: p[1].update(page=2),
        lambda r, p: p[2].update(bbox=None),
        lambda r, p: p[2].update(support=None),
        lambda r, p: p[1].update(category="Table"),
        lambda r, p: p[1].update(source_multipart=True),
    ],
)
def test_signed_rows_leave_competing_or_unsupported_pairs_unresolved(change):
    refs, preds = signed_header()
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row.get("overlap_rule") not in {"signature", "signed_rows"} for row in rows)
