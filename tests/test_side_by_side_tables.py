from copy import deepcopy

import pytest

from carp.study.blocks import label_page, normalized


def block(kind, content, x0, y0, x1, y1):
    return dict(category=kind, content=content, bbox=[x0, y0, x1, y0, x1, y1, x0, y1])


def table(*rows):
    return (
        "<table>"
        + "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
        + "</table>"
    )


LEFT = table(["Small", "4½ in.", "1<em>s</em>."], ["Second", "6 in.", "3s."])
RIGHT = table(["Third", "9 in.", "6s."], ["Fourth", "12 in.", "10s."])
ROWS = table(["Small 4½ in.", "1s.", "Third 9 in. 6s."], ["Second 6 in.", "3s.", "Fourth 12 in. 10s."])
TITLE = '<tr><th colspan="3">Price list</th></tr>'
NOTE = '<tr><td colspan="3">Other sizes available.</td></tr>'


def example(heading=TITLE, note=NOTE, rows=ROWS):
    refs = [block("Table", LEFT, 0, 0.2, 0.47, 0.8), block("Table", RIGHT, 0.53, 0.2, 1, 0.8)]
    if heading:
        refs.insert(0, block("Section-header", "*Price list*", 0.3, 0, 0.7, 0.18))
    if note:
        refs.append(block("Text", "Other sizes available.", 0.25, 0.82, 0.75, 1))
    content = rows.replace("<table>", "<table>" + heading).replace("</table>", note + "</table>")
    return refs, block("Table", content, 0, 0 if heading else 0.2, 1, 1 if note else 0.8)


def score(refs, pred, **options):
    return label_page(refs, [pred], geometry_eligible=True, **options)[0]


@pytest.mark.parametrize(
    ("heading", "note", "rows"),
    [
        (TITLE, NOTE, ROWS),
        ("<caption>Price list</caption>", "", ROWS),
        ("", "", table(["Small 4½ in. 1s.", "Third 9 in. 6s."], ["Second 6 in. 3s.", "Fourth 12 in. 10s."])),
    ],
)
def test_exact_rows_keep_the_original_group_and_confidence(heading, note, rows):
    refs, pred = example(heading, note, rows)
    pred["confidence"] = 0.2
    before = deepcopy((refs, pred))
    old = score(refs, pred, policy="word_groups_v14")
    assert old["reason"] == "consecutive_reference_match" and old["correctness"] < 0.95
    row = score(refs, pred)
    assert row == score(refs, pred, policy="table_rows_v15")
    assert row == dict(old, correctness=1.0, reference_text=normalized(pred), side_by_side=True)
    assert (refs, pred) == before
    assert score(refs, dict(pred, confidence=0.99)) == row
    assert label_page(refs, [pred], geometry_eligible=False)[0]["correctness"] is None


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("10s.", "11s."),
        ("1s.</td><td>Third 9 in. 6s.", "6s.</td><td>Third 9 in. 1s."),
        ("Second 6 in.</td><td>3s.</td><td>Fourth 12 in.", "Second 6 in. 3s.</td><td>Fourth</td><td>12 in."),
        ("3s.", ""),
        ("Third 9 in. 6s.", "Fourth 12 in. 10s."),
        ("Second 6 in.", "Second 6 in. 6 in."),
        ("Price list", "Price"),
        ("Other sizes available.", ""),
        ("<td>1s.</td><td>Third", "<td>1s. Third</td><td>"),
        ("<td>1s.</td><td>Third", "<td>1s.</td></tr><tr><td>Third"),
        ("<td>3s.", '<td rowspan="2">3s.'),
        ('colspan="3"', 'colspan="2"'),
        ("</table>", "</table> extra"),
    ],
)
def test_imperfect_rows_or_ambiguous_cells_keep_the_original_score(before, after):
    refs, pred = example()
    pred["content"] = pred["content"].replace(before, after)
    old = score(refs, pred, policy="word_groups_v14")
    assert old["correctness"] < 1
    assert score(refs, pred) == old


@pytest.mark.parametrize(("index", "text"), [(0, "Price list"), (-1, "Other sizes available.")])
def test_heading_and_note_keep_the_literal_punctuation_of_the_table(index, text):
    refs, pred = example()
    literal = text.replace(" ", "--", 1)
    refs[index]["content"] = refs[index]["content"].replace(text, literal)
    pred["content"] = pred["content"].replace(text, literal)
    row = score(refs, pred)
    assert row["correctness"] == 1 and literal in row["reference_text"]
    pred["content"] = pred["content"].replace("--", "-")
    assert score(refs, pred) == score(refs, pred, policy="word_groups_v14")


def test_stacked_or_uneven_tables_are_not_read_across():
    refs, pred = example("", "")
    for boxes in [((0, 0.2, 1, 0.5), (0, 0.5, 1, 0.8)), ((0, 0.2, 0.47, 0.8), (0.53, 0.4, 1, 0.8))]:
        parts = [block("Table", ref["content"], *box) for ref, box in zip(refs, boxes, strict=True)]
        old = score(parts, pred, policy="word_groups_v14")
        assert old["reason"] == "consecutive_reference_match" and old["correctness"] < 1
        assert score(parts, pred) == old


def test_keep_normal_reading_and_reject_incomplete_or_uncertain_references():
    refs, pred = example("", "")
    normal = dict(pred, content=LEFT + RIGHT)
    assert score(refs, normal)["correctness"] == 1
    assert score(refs, normal) == score(refs, normal, policy="word_groups_v14")
    for content in (
        LEFT.replace("</tr><tr>", ""),
        LEFT.replace("<td>", '<td colspan="2">', 1),
        LEFT + " extra",
    ):
        modified = [dict(refs[0], content=content), refs[1]]
        assert score(modified, pred) == score(modified, pred, policy="word_groups_v14")
    refs[0]["uncertain"] = True
    assert score(refs, pred)["correctness"] is None


def test_only_the_chosen_full_reference_readings_are_used():
    refs, pred = example("", "")
    refs[0].update(content=LEFT.replace("Small", "Unavailable"), alternatives=[LEFT])
    row = score(refs, pred)
    assert row["reference_readings"] == [1, 0]
    assert row["side_by_side"] and row["correctness"] == 1
    refs[0]["alternatives"] = [LEFT.replace("Second", "Other")]
    assert score(refs, pred) == score(refs, pred, policy="word_groups_v14")


def padded_table():
    refs, _ = example(TITLE, "")
    heading = block("Section-header", "## Price list", 0.3, 0, 0.7, 0.18)
    heading["support"] = dict(source="word_boxes", boxes=[[0.3, 0.02, 0.49, 0.16], [0.5, 0.02, 0.7, 0.16]])
    pred = block("Table", ROWS, 0, 0.135, 1, 0.8)
    pred["support"] = dict(
        source="word_boxes",
        boxes=[[x, y, x + 0.2, y + 0.24] for y in (0.21, 0.54) for x in (0, 0.26, 0.53, 0.79)],
    )
    return refs, [heading, pred]


def test_word_boxes_resolve_the_heading_and_both_tables_together():
    refs, preds = padded_table()
    old = label_page(refs, preds, geometry_eligible=True, policy="word_groups_v14")
    assert [r["reason"] for r in old] == ["split_merge_overlap_ambiguity", "no_unambiguous_geometry_match"]
    heading, group = label_page(refs, preds, geometry_eligible=True)
    assert heading["reference_index"] == 0 and heading["words_per_reference"] == [2]
    assert group["reference_indices"] == [1, 2] and group["words_per_reference"] == [4, 4]
    assert group["group_iou"] == pytest.approx(0.6 / 0.665)
    assert group["side_by_side"] and heading["correctness"] == group["correctness"] == 1
    preds[1].update(content=ROWS.replace("10s.", "11s."), confidence=0.99)
    same, changed = label_page(refs, preds, geometry_eligible=True)
    assert same == heading
    assert changed["reference_indices"] == [1, 2]
    assert "side_by_side" not in changed and changed["correctness"] < 0.95
    assert all(r["correctness"] is None for r in label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize("issue", ["missing", "rival", "crossing", "uncertain", "extra_row", "wrong_page"])
def test_no_partial_recovery_when_table_ownership_is_unclear(issue):
    refs, preds = padded_table()
    if issue == "missing":
        del preds[0]["support"]
    elif issue == "rival":
        preds.append(block("Text", "Other", 0.1, 0.35, 0.4, 0.55))
    elif issue == "crossing":
        preds[1]["support"]["boxes"].append([0.4, 0.14, 0.6, 0.22])
    elif issue == "uncertain":
        refs[2]["uncertain"] = True
    elif issue == "extra_row":
        preds[1]["content"] = ROWS.replace("</table>", "<tr><td>A</td><td>B</td><td>C</td></tr></table>")
    else:
        preds[1]["support"]["page"] = 2
    rows = label_page(refs, preds, geometry_eligible=True)
    assert all(r["correctness"] is None for r in rows[:2])


def test_a_narrow_table_must_cover_enough_of_the_heading_itself():
    refs = [
        block("Section-header", "Price list", 0, 0, 1, 0.4),
        block("Table", LEFT, 0.28, 0.42, 0.48, 0.8),
        block("Table", RIGHT, 0.52, 0.42, 0.72, 0.8),
    ]
    heading = dict(
        refs[0], support=dict(source="word_boxes", boxes=[[0, 0.01, 0.49, 0.27], [0.51, 0.01, 1, 0.27]])
    )
    pred = block("Table", ROWS, 0.28, 0.27, 0.72, 0.8)
    pred["support"] = dict(
        source="word_boxes",
        boxes=[[x, y, x + 0.19, y + 0.16] for y in (0.43, 0.62) for x in (0.28, 0.52)],
    )
    rows = label_page(refs, [heading, pred], geometry_eligible=True)
    assert all(row["correctness"] is None for row in rows)
