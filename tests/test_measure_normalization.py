import pytest

from carp.scoring.pulse.text.clean import cleaned, text
from carp.scoring.pulse.text.styles import BOLD, HIGHLIGHT
from carp.study.blocks import label_page
from carp.word_alignment import NativeWord, ReferenceRegion, align_words


def block(value, **fields):
    return {"content": value, "bbox": [0, 0, 1, 0, 1, 1, 0, 1], **fields}


def words(reference, *outputs):
    return align_words(
        [ReferenceRegion("r", 1, reference)],
        [NativeWord(str(i), 1, s) for i, s in enumerate(outputs)],
        annotated_pages={1},
    ).labels


@pytest.mark.parametrize(
    "symbol, equivalent",
    [
        ("℔", "lb"),
        ("6℔.", "6lb."),
        ("½", "1/2"),
        ("1⁄2", "1/2"),
        ("½℔", "1/2lb"),
        ("12½", "12 1/2"),
        ("1<b>½</b>", "1 1/2"),
        ("<b>2</b>½", "2 1/2"),
    ],
)
def test_symmetric_measure_equivalence(symbol, equivalent):
    for a, b in ((symbol, equivalent), (equivalent, symbol)):
        ref, pred = block(a), block(b)
        assert label_page([ref], [pred], geometry_eligible=True)[0]["correctness"] == 1
        assert (ref["content"], pred["content"]) == (a, b)
        assert [r.correctness for r in words(a, b)] == [1]


@pytest.mark.parametrize(
    "a,b",
    [
        ("℔", "LB"),
        ("℔", "lb."),
        ("℔", "lbs"),
        ("℔", "£"),
        ("1½", "11/2"),
        ("1½", "11⁄2"),
        ("½2", "1/22"),
        ("½", "1/3"),
    ],
)
def test_unequal_measures(a, b):
    assert label_page([block(a)], [block(b)], geometry_eligible=True)[0]["correctness"] < 1
    assert [r.correctness for r in words(a, b)] == [0]


def test_mixed_number_tokens_and_styles():
    assert [r.correctness for r in words("6000 ½ ℔", "6000", "1/2", "lb")] == [1, 1, 1]
    assert [r.correctness for r in words("6½", "6", "1/2")] == [1, 1]
    (native,) = words("6 1/2", "6½")
    assert (native.token_count, native.correctness) == (2, 1)
    assert cleaned("6<b>½</b> <mark>℔</mark>", "Text") == (
        "6 1/2 lb",
        bytes([0, 0, BOLD, BOLD, BOLD, 0, HIGHLIGHT, HIGHLIGHT]),
    )
    assert cleaned("1<mark>½</mark>", "Text") == ("1 1/2", bytes([0, 0, HIGHLIGHT, HIGHLIGHT, HIGHLIGHT]))
    assert text("3⁄4") == "3⁄4"


def test_table_cells_and_eligibility():
    raw = "<table><tr><td>2&frac12;</td><td>℔</td></tr></table>"
    ref = block(raw, category="Table")
    pred = block("2 1/2 lb")
    assert label_page([ref], [pred], geometry_eligible=True)[0]["correctness"] == 1
    assert label_page([ref], [pred], geometry_eligible=False)[0]["correctness"] is None
    assert label_page([dict(ref, uncertain=True)], [pred], geometry_eligible=True)[0]["correctness"] is None


def test_mixed_number_does_not_take_part_of_the_previous_cell():
    table = "<table><tr><th>2nd,</th><td>4½ in. by 6</td><td>right</td><td>right</td></tr></table>"
    ref = ReferenceRegion("r", 1, table, category="table", bbox=(0, 0, 1, 1))
    output = ["2nd,", "4/2", "in.", "by", "6", "right", "right"]
    native = [NativeWord(str(i), 1, t, bbox=(i / 7, 0, (i + 1) / 7, 1)) for i, t in enumerate(output)]
    result = align_words([ref], native, geometry_pages={1})
    assert result.labels[0].correctness == 1
    assert result.labels[1].correctness == 0
    assert result.reference_tokens[0].unit_id == "0"
    assert result.reference_tokens[1].operation == "delete" and result.reference_tokens[1].unit_id is None
    assert result.reference_tokens[2].operation == "replace"
