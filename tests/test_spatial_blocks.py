from copy import deepcopy

import pytest

from carp.study.blocks import FORM_CONTROLS_POLICY, label_page


def item(text, box, category="Text", *, words=None, **attrs):
    a, b, c, d = box
    row = dict(page=1, category=category, bbox=[a, b, c, b, c, d, a, d], content=text, **attrs)
    if words:
        row["support"] = dict(source="word_boxes", boxes=words)
    return row


def check(refs, preds, index, rule):
    before = deepcopy((refs, preds))
    old = label_page(refs, preds, geometry_eligible=True, policy=FORM_CONTROLS_POLICY)
    assert old[index]["reference_index"] is None
    rows = label_page(refs, preds, geometry_eligible=True)
    assert rows[index]["overlap_rule"] == rule
    for previous, current in zip(old, rows, strict=True):
        if previous["reference_index"] is not None:
            assert current == previous
    assert before == (refs, preds)
    assert all(r["reference_index"] is None for r in label_page(refs, preds, geometry_eligible=False))
    preds[index]["confidence"] = 0.01
    assert label_page(refs, preds, geometry_eligible=True) == rows
    return rows


def columns():
    parts = [(0.1, 0.7, 0.4, 0.9), (0.6, 0.1, 0.9, 0.401)]
    references = [item("Left", parts[0]), item("Right", parts[1]), item("Contact", (0.6, 0.4, 0.9, 0.6))]
    outer = item("Left Right", (0.1, 0.1, 0.9, 0.9), support=dict(source="item_parts", boxes=parts))
    return references, [outer, dict(references[2])]


@pytest.mark.parametrize("multipart", [True, False])
def test_only_proven_column_ownership_clears_the_space_between_parts(multipart):
    refs, preds = columns()
    if multipart:
        preds[1]["item_boxes"] = [(0.6, 0.4, 0.88, 0.45), (0.6, 0.46, 0.9, 0.6)]
    first, second = check(refs, preds, 1, "multipart_margin")
    assert first["reference_indices"] == [0, 1]
    assert second["reference_index"] == 2 and second["correctness"] == 1
    preds[1]["content"] = "Wrong"
    row = label_page(refs, preds, geometry_eligible=True)[1]
    assert row["reference_index"] == 2 and row["correctness"] < 0.95


@pytest.mark.parametrize("problem", ["unowned", "crossing", "conflict", "duplicate", "uncertain", "page"])
def test_an_envelope_cannot_clear_itself(problem):
    refs, preds = columns()
    if problem == "unowned":
        del preds[0]["support"]
    elif problem == "crossing":
        preds[0]["support"]["boxes"][1] = (0.6, 0.1, 0.9, 0.5)
    elif problem == "conflict":
        preds[1]["grounded_lines"] = [(0.6, 0.1, 0.9, 0.2)]
    elif problem == "duplicate":
        preds.append(dict(preds[1]))
    elif problem == "page":
        preds[1]["page"] = 2
    else:
        refs[2]["uncertain"] = True
    assert label_page(refs, preds, geometry_eligible=True)[1]["reference_index"] is None


def table_note():
    table = item("<table><tr><td>First</td><td>Last</td></tr></table>", (0.1, 0.1, 0.9, 0.7), "Table")
    note = item("My note", (0.1, 0.71, 0.65, 0.77), "Footnote")
    words = [(0.1, 0.12, 0.4, 0.18), (0.5, 0.64, 0.85, 0.69)]
    padded = item(
        "My note",
        (0.1, 0.67, 0.65, 0.77),
        "Footnote",
        words=[(0.1, 0.71, 0.25, 0.76), (0.3, 0.71, 0.65, 0.76)],
    )
    return [table, note], [dict(table, support=dict(source="word_boxes", boxes=words)), padded]


def test_table_and_note_are_scored_separately():
    refs, preds = table_note()
    preds[1]["content"] = "My typo"
    table, note = check(refs, preds, 0, "table_margin")
    assert table["reference_index"] == 0 and table["correctness"] == 1
    assert note["reference_index"] == 1 and note["correctness"] < 0.95


@pytest.mark.parametrize("problem", ["other", "missing", "wrong_page", "crossing"])
def test_table_margin_requires_separate_word_support(problem):
    refs, preds = table_note()
    if problem == "other":
        preds.append(dict(preds[1]))
    elif problem == "missing":
        preds[1].pop("support")
    elif problem == "wrong_page":
        preds[1]["support"]["page"] = 2
    else:
        preds[1]["support"]["boxes"][0] = (0.1, 0.67, 0.25, 0.69)
    assert all(
        row.get("overlap_rule") != "table_margin" for row in label_page(refs, preds, geometry_eligible=True)
    )


def test_form_rows_cross_an_independently_placed_neighbor():
    refs = [
        item("Open Monday Tuesday", (0.1, 0.1, 0.5, 0.4), source_category="form_field"),
        item("East", (0.6, 0.1, 0.9, 0.2)),
    ]
    boxes = [(0.1, 0.1, 0.5, 0.15), (0.1, 0.2, 0.3, 0.25), (0.1, 0.35, 0.3, 0.4)]
    preds = [
        item(text, box, words=[box]) for text, box in zip(("Open", "Monday", "Friday"), boxes, strict=True)
    ]
    preds.insert(1, dict(refs[1]))
    rows = check(refs, preds, 0, "spatial_rows")
    assert rows[1]["reference_index"] == 1
    for k in (0, 2, 3):
        assert rows[k]["reason"] == "interleaved_split_match"
        assert rows[k]["group_members"] == [0, 2, 3] and rows[k]["correctness"] < 0.95
    preds[2].pop("support")
    assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


def chart_gap():
    boxes = [(0.3, 0.1, 0.7, 0.2), (0.3, 0.24, 0.7, 0.38)]
    refs = [
        item("Draw", boxes[0], source_category="code"),
        item("", (0.1, 0.24, 0.31, 0.38), "Figure", source_category="chart"),
        item("Axes", boxes[1]),
    ]
    return refs, [item("Draw Axes", (0.3, 0.1, 0.7, 0.38), words=boxes)]


def test_chart_in_separate_column_can_interrupt_supported_rows():
    refs, preds = chart_gap()
    [row] = check(refs, preds, 0, "spatial_rows")
    assert row["reason"] == "interleaved_reference_match"
    assert row["reference_indices"] == [0, 2] and row["correctness"] == 1


@pytest.mark.parametrize("problem", ["empty", "reversed", "duplicate", "conflict", "missing", "uncertain"])
def test_every_individual_row_needs_a_unique_supporting_word(problem):
    refs, preds = chart_gap()
    boxes = preds[0]["support"]["boxes"]
    if problem == "empty":
        boxes.pop()
    elif problem == "reversed":
        boxes.reverse()
    elif problem == "duplicate":
        boxes.append(boxes[-1])
    elif problem == "conflict":
        boxes.append((0.3, 0.24, 0.31, 0.38))
    elif problem == "missing":
        refs[1].pop("bbox")
    else:
        refs[1]["uncertain"] = True
    assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


def test_regular_indentation_with_a_small_amount_of_padding():
    refs = [item("One Two Three", (0.1, 0.1, 0.52, 0.245), "List-item")]
    preds = [
        item("One", (0.1, 0.1, 0.25, 0.145), "List-item"),
        item("Two", (0.2, 0.155, 0.375, 0.20), "List-item"),
        item("Three", (0.27, 0.21, 0.52, 0.255), "List-item"),
    ]
    rows = check(refs, preds, 0, "indented_list")
    assert all(row["group_members"] == [0, 1, 2] and row["correctness"] == 1 for row in rows)
    preds.reverse()
    assert all(row["reference_index"] is None for row in label_page(refs, preds, geometry_eligible=True))


def test_unboxed_caption_evidence_is_not_empty_space():
    refs = [item("Two lines", (0.1, 0.1, 0.5, 0.3)), item("Neighbour", (0.55, 0.1, 0.95, 0.3))]
    lines = [(0.1, 0.1, 0.5, 0.19), (0.1, 0.21, 0.49, 0.3)]
    preds = [
        item("Two lines", (0.1, 0.1, 0.74, 0.3), grounded_lines=lines),
        dict(content="Competing", page=1, category="Text", caption_fragment=lines[0]),
    ]
    for policy in ("local_blocks_v17", "form_controls_v18"):
        assert label_page(refs, preds, geometry_eligible=True, policy=policy)[0]["reference_index"] == 0
    assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


@pytest.mark.parametrize("irregular", [False, True])
def test_regular_form_fields_have_their_own_line_spacing(irregular):
    rows = [0.1, 0.28 if irregular else 0.3, 0.5]
    refs = [
        item(text, (0.1, y, 0.6, y + 0.05), source_category="form_field")
        for text, y in zip(("Name", "Date", "Town"), rows, strict=True)
    ]
    words = [(0.1, y, 0.25, y + 0.05) for y in rows]
    preds = [item("Name Date Town", (0.1, 0.1, 0.6, 0.55), words=words)]
    if irregular:
        assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None
    else:
        [row] = check(refs, preds, 0, "spatial_rows")
        assert row["reference_indices"] == [0, 1, 2] and row["correctness"] == 1


def test_only_an_independently_printed_margin_can_clear_a_stack():
    boxes = [(0.1, 0.1, 0.5, 0.2), (0.1, 0.22, 0.5, 0.32), (0.1, 0.34, 0.5, 0.4)]
    refs = [item(text, box, "List-item") for text, box in zip(("A", "B", "C"), boxes, strict=True)]
    refs.append(item("X Y", (0.1, 0.41, 0.5, 0.49)))
    words = [(0.1, 0.42, 0.25, 0.48), (0.3, 0.42, 0.5, 0.48)]
    preds = [
        item("A B C", (0.1, 0.1, 0.5, 0.4), "List-item", words=boxes),
        item("X Y", (0.1, 0.385, 0.5, 0.49), words=words),
    ]
    glyphs = [(letter, box, box) for letter, box in zip("XY", words, strict=True)]
    before = label_page(refs, preds, geometry_eligible=True, policy=FORM_CONTROLS_POLICY, page_glyphs=glyphs)
    assert before[0]["reference_index"] is None and before[1]["overlap_rule"] == "printed_margins"
    rows = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert rows[1] == before[1]
    assert rows[0]["overlap_rule"] == "spatial_rows" and rows[0]["reference_indices"] == [0, 1, 2]
    assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


@pytest.mark.parametrize("spaced", [False, True])
def test_competing_caption_fragment_blocks_local_splits(spaced):
    if spaced:
        refs = [item("One Two Three", (0.1, 0.3, 0.9, 0.4))]
        preds = [
            item("One", (0.1, 0.3, 0.25, 0.332)),
            item("Two", (0.83, 0.308, 0.9, 0.342)),
            item("Three", (0.25, 0.36, 0.75, 0.4)),
        ]
    else:
        neighbor = item("East", (0.6, 0.2, 0.9, 0.3))
        refs = [item("North South", (0.1, 0.2, 0.4, 0.41)), neighbor]
        preds = [item("North", (0.1, 0.2, 0.4, 0.3)), neighbor, item("South", (0.1, 0.31, 0.4, 0.41))]
    preds.append(dict(content="Other", category="Text", page=1, caption_fragment=(0.1, 0.3, 0.25, 0.332)))
    assert (
        label_page(refs, preds, geometry_eligible=True, policy=FORM_CONTROLS_POLICY)[0]["reference_index"]
        == 0
    )
    assert label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None
