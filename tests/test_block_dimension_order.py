import pytest

from carp.study.blocks import BLOCK_POLICY, CAPTION_POLICY, ENCLOSED_FORM_POLICY, label_page, normalized


def table(*rows):
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f"<table>{body}</table>"


A, B, C = "52 by 31", "47 by 26", "45 by 26"
D, E, F = "30 by 17", "28 by 16", "26 by 16"
GRID = table([A, B, C], [D, E, F], ["", D, ""])
COLUMNS = table([f"{A}<br>{D}", f"{B}<br>{E}<br>{D}", f"{C}<br>{F}"])
BOX = [0.1, 0.2, 0.9, 0.2, 0.9, 0.4, 0.1, 0.4]


def score(ref=GRID, pred=COLUMNS, *, policy=BLOCK_POLICY, verified=True, **extra):
    reference = dict(category="Table", bbox=BOX, content=ref, **extra)
    prediction = dict(category="Table", bbox=BOX, content=pred)
    return label_page([reference], [prediction], geometry_eligible=verified, policy=policy)[0]


def test_exact_column_reading_keeps_the_same_pair_and_duplicate_size():
    old = score(policy=ENCLOSED_FORM_POLICY)
    assert old["correctness"] < 0.95
    row = score()
    assert score(policy=CAPTION_POLICY) == row
    text = normalized(dict(category="Table", content=COLUMNS))
    assert text == f"{A} {D} {B} {E} {D} {C} {F}"
    assert row == dict(old, correctness=1.0, dimension_columns=text)
    assert score(pred=GRID) == score(pred=GRID, policy=ENCLOSED_FORM_POLICY)
    assert score(verified=False)["correctness"] is None
    assert score(uncertain=True)["correctness"] is None


@pytest.mark.parametrize(
    ("ref", "pred"),
    [
        (GRID, COLUMNS.replace("52 by 31", "52 by 37")),
        (GRID, COLUMNS.replace("52 by 31<br>30 by 17", "52 by 17<br>30 by 31")),
        (GRID, COLUMNS.replace("28 by 16<br>30 by 17", "28 by 16")),
        (GRID, COLUMNS.replace("28 by 16<br>30 by 17", "30 by 17<br>28 by 16")),
        (GRID, COLUMNS.replace("28 by 16", "28 by 16<br>30 by 17")),
        (GRID, COLUMNS.replace("<br>", "</td><td>", 1)),
        (GRID, COLUMNS + " extra"),
        (GRID + " extra", COLUMNS),
        (GRID.replace("<td>", '<td colspan="2">', 1), COLUMNS),
        (GRID.replace("<td>", "<th>", 1).replace("</td>", "</th>", 1), COLUMNS),
        (GRID.replace(A, "Title"), COLUMNS.replace(A, "Title")),
        (table([A, B, C], [D, "", F], ["", E, ""], ["", D, ""]), COLUMNS),
        (table([A, B, C], [D, E, F], ["", D]), COLUMNS),
    ],
)
def test_imperfect_or_ambiguous_table_keeps_the_original_score(ref, pred):
    old = score(ref, pred, policy=ENCLOSED_FORM_POLICY)
    assert score(ref, pred) == old
    assert old["correctness"] < 1


def test_only_the_selected_reading_is_used():
    alternative = COLUMNS.replace(A, "99 by 99")
    assert score(alternatives=[alternative]) == score(alternatives=[alternative], policy=ENCLOSED_FORM_POLICY)
    row = score(ref="<table><tr><td>other</td></tr></table>", alternatives=[GRID])
    assert row["reading"] == 1 and row["correctness"] == 1 and row["dimension_columns"]
