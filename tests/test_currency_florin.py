import pytest

from carp.scoring.pulse.text.cells import styled_cells
from carp.scoring.pulse.text.clean import cleaned, normalize_florin, text
from carp.scoring.pulse.text.styles import BOLD, HIGHLIGHT
from carp.study.blocks import label_page, normalized


def block(value, category="Text", **options):
    return dict(content=value, category=category, bbox=[0, 0, 1, 0, 1, 1, 0, 1], **options)


@pytest.mark.parametrize(
    "source",
    [
        "ad ƒ 1.00 en",
        "de som van ƒ 12,000. koper",
        "som van ƒ12000 koper",
        "Van ƒ 1.— tot en met ƒ 199.—",
        "ƒ 4 50",
        "ƒ 1 —",
        "de eerste ƒ 600.—, 50 ten honderd",
        "van ƒ5000.- (vijf duizend)",
        "van ƒ 500. = (vijfhonderd)",
        "ƒ 5.00",
        "ƒ5000",
        "ƒ\u00a05,00",
        "Kosten (ƒ 12.000,50).",
    ],
)
def test_florin_amounts(source):
    expected = source.replace("ƒ", "f")
    assert normalize_florin(source) == expected
    assert normalize_florin(expected) == expected
    assert cleaned(source, "Text") == cleaned(expected, "Text")
    for left, right in [(source, expected), (expected, source)]:
        ref, pred = block(left), block(right)
        assert label_page([ref], [pred], geometry_eligible=True)[0]["correctness"] == 1
        assert (ref["content"], pred["content"]) == (left, right)


@pytest.mark.parametrize(
    "literal",
    [
        "ƒ",
        "Ƒ 5",
        "woƒe",
        "ƒe 5",
        "afƒ500",
        "Ƒafe",
        "ƒ5A",
        "ƒ500_2",
        "ƒ 2.0x",
        "ƒ 1,2,3",
        "52 ¾ ƒ",
        "ƒ(x) = 5",
        "ƒ/2.8",
        "ƒ(5)",
        "ƒ 5^2",
        "ƒ 5 + x",
        "x − ƒ 5",
        "ƒ 3 × 2",
        "ƒ 3 / 2",
        "ƒ 3 - 2",
        "ƒ 2 = x",
        "ƒ 4%",
        "ƒ\n2",
        "ƒ 5 + 3",
        "ƒ5²",
        "ƒ₃",
        "ƒ. 5",
        "ƒ 4.12345",
        "ƒ 4,2x",
        "/ƒ4",
        "file:abcƒ5",
        "ƒ 2.1.3",
    ],
)
def test_letters_math_and_ambiguous_context_do_not_fold(literal):
    assert normalize_florin(literal) == literal
    assert text(literal) == text(literal.replace("ƒ", "§")).replace("§", "ƒ")


@pytest.mark.parametrize(
    "source", ["$ƒ 5$", r"\(ƒ 5\)", r"\[ƒ 5\]", "<code>ƒ 5</code>", "<math>ƒ 5</math>", "\x60ƒ 5\x60"]
)
def test_protected_spans(source):
    assert normalize_florin(source) == source
    assert "ƒ" in text(source)


def test_code_and_style_boundaries():
    assert normalized(block("ƒ 5", source_category="code")) == "ƒ 5"
    for category in ["Code", "Equation", "Formula", "Math"]:
        assert text("ƒ 5", category) == "ƒ 5"
    assert cleaned("<b>ƒ</b> 5", "Text") == ("f 5", bytes([BOLD, 0, 0]))
    assert cleaned("<mark>ƒ</mark>1.00", "Text") == ("f1.00", bytes([HIGHLIGHT, 0, 0, 0, 0]))
    assert cleaned("*ƒ* 1.00", "Text") == cleaned("*f* 1.00", "Text")
    assert text("ƒ 3") != text("f3")
    assert text("ƒ 12,000.") != text("f 12000.")
    assert text("ƒ 3") != text("F 3")
    assert text("ƒ 3") != text("f 5")
    assert text("ƒ 3") != text("£ 3")


def test_cell_boundaries_and_visibility():
    raw = (
        "<table><tr><td>Van ƒ 1.— tot en met ƒ 199.—</td>"
        "<td>ƒ 4</td><td>50</td><td>ƒ</td><td>5</td></tr></table>"
    )
    assert [s for s, _ in styled_cells(raw)] == ["Van f 1.- tot en met f 199.-", "f 4", "50", "ƒ", "5"]
    assert normalized(block(raw, "Table")) == "Van f 1.- tot en met f 199.- f 4 50 ƒ 5"
