import pytest

from carp import table_markers
from carp.scoring.pulse.text.cells import styled_cells
from carp.scoring.pulse.text.styles import BOLD, ITALIC
from carp.study.blocks import label_page
from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


def table(value):
    return f"<table><tr><td>{value}</td></tr></table>"


def test_second_significance_marker_is_scored_in_blocks_and_words():
    box = dict(category="Table", page=1, bbox=[0.1, 0.1, 0.9, 0.1, 0.9, 0.2, 0.1, 0.2])
    content = table("2.5*<br>7.3*<br>note")
    ref = ReferenceRegion("table", 1, content, "Table")
    for token in ("7.3*", "7.3"):
        prediction = table(f"2.5*<br>{token}<br>note")
        (block,) = label_page(
            [dict(**box, content=content)], [dict(**box, content=prediction)], geometry_eligible=True
        )
        assert block["correctness"] == (1 if token.endswith("*") else pytest.approx(13 / 14))
        words = [NativeWord(str(i), 1, t) for i, t in enumerate(("2.5*", token, "note"))]
        result = align_words([ref], words)
        assert [w.correctness for w in result.labels] == [1, int(token.endswith("*")), 1]
        assert [r.text for r in result.reference_tokens] == ["2.5*", "7.3*", "note"]


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("2.5*<br>7.3**<br/>8.2***<br>note", "2.5* 7.3** 8.2*** note"),
        ("2.5<sup>***</sup><br>0.9**<br>note", "2.5*** 0.9** note"),
        (r"2.5\*<br>7.3**<br>note", "2.5* 7.3** note"),
    ],
)
def test_repeated_markers_are_literal_and_escaping_is_idempotent(inner, expected):
    comparison = table_markers._table(table(inner))
    assert table_markers._table(comparison) == comparison
    ((value, styles),) = styled_cells(comparison)
    assert value == expected
    assert not any(styles)


@pytest.mark.parametrize(("mark", "style"), [("*", ITALIC), ("**", BOLD), ("***", ITALIC | BOLD)])
@pytest.mark.parametrize("middle", [" ", "<br>"])
def test_emphasis_after_a_marker_keeps_its_closing_delimiter(mark, style, middle):
    phrase = f"{mark}value{middle}units{mark}<br>note"
    assert table_markers.cell_markup(phrase) == phrase
    comparison = table_markers._table(table("2.5*<br>" + phrase))
    ((value, styles),) = styled_cells(comparison)
    assert value == "2.5* value units note"
    assert styles == bytes([0] * 5 + [style] * 5 + [0] + [style] * 5 + [0] * 5)


def test_html_emphasis_preserves_literal_markers():
    comparison = table_markers._table(table("<em>ENF**</em> <b>Count*</b>"))
    ((value, styles),) = styled_cells(comparison)
    assert value == "ENF** Count*"
    assert styles == bytes([ITALIC] * 5 + [0] + [BOLD] * 6)


@pytest.mark.parametrize("prefix", ["**A**", "*A*", "***A***", "**A<br>B**", "**A** plus *B*"])
def test_closed_emphasis_cannot_hide_a_later_literal_marker(prefix):
    box = dict(category="Table", page=1, bbox=[0.1, 0.1, 0.9, 0.1, 0.9, 0.2, 0.1, 0.2])
    content = table(f"{prefix}<br>2.5*<br>note")
    ref = ReferenceRegion("table", 1, content, "Table")
    comparison = table_markers._table(content)
    assert comparison == table(prefix + r"<br>2.5\*<br>note")
    assert table_markers._table(comparison) == comparison
    for token in ("2.5*", "2.5"):
        prediction = table(f"{prefix}<br>{token}<br>note")
        (block,) = label_page(
            [dict(**box, content=content)], [dict(**box, content=prediction)], geometry_eligible=True
        )
        assert (block["correctness"] == 1) == token.endswith("*")
        text = prefix.replace("*", "").replace("<br>", " ").split()
        words = [NativeWord(str(i), 1, t) for i, t in enumerate([*text, token, "note"])]
        result = align_words([ref], words)
        assert result.labels[-2].correctness == int(token.endswith("*"))
        assert result.reference_tokens[-2].text == "2.5*"


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("1<b>*a*</b>", [0, BOLD | ITALIC]),
        ("<b>1</b>*a*", [BOLD, ITALIC]),
        ("1*<b>a*</b>", [0, BOLD | ITALIC]),
        ("1*a*", [0, ITALIC]),
    ],
)
def test_inline_emphasis_after_a_number_keeps_its_closing_star(prefix, expected):
    comparison = table_markers._table(table(prefix + "<br>2.5*<br>note"))
    assert comparison == table(prefix + r"<br>2.5\*<br>note")
    ((value, styles),) = styled_cells(comparison)
    assert value == "1a 2.5* note"
    assert styles == bytes(expected + [0] * (len(value) - 2))
