from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words


def _compare(reference, records):
    native = [NativeWord(str(i), 1, v) for i, v in enumerate(["Invoice", "total", *records, "due", "today"])]
    result = align_words([ReferenceRegion("r", 1, f"Invoice total {reference} due today")], native)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in native]
    return result, [label.correctness for label in result.labels[2:-2]]


@pytest.mark.parametrize(
    ("reference", "records"),
    [
        ("ƒ 1.00", ["f", "1.00"]),
        ("f 1.00", ["ƒ", "1.00"]),
        ("*f* 600.—,", ["ƒ", "600.—,"]),
        ("ƒ 12,000.", ["f", "12,000:"]),
        ("f 12,000.", ["ƒ", "12,000:"]),
        ("f5000.-", ["ƒ5000.-"]),
        ("ƒ12000", ["f12000"]),
        ("ƒ 1.—", ["ƒ", "1.—"]),
    ],
)
def test_florin_marker_spelling(reference, records):
    result, scores = _compare(reference, records)
    assert scores == [1] * len(records)
    assert not result.omissions


@pytest.mark.parametrize(
    ("reference", "records", "scores"),
    [
        ("ƒ 1.00", ["F", "1.00"], [0, 1]),
        ("f 1.00", ["ƒ", "1.01"], [1, 0]),
        ("ƒ 12,000", ["f", "12000"], [1, 0]),
        ("f5000.-", ["ƒ3000.-"], [0]),
        ("ƒ 5", ["d", "5"], [0, 1]),
        ("52 ¾ d", ["52", "¾", "ƒ"], [1, 1, 0]),
        ("f", ["ƒ"], [0]),
        ("f(x)", ["ƒ(x)"], [0]),
        ("foo", ["ƒoo"], [0]),
        ("f5bar", ["ƒ5bar"], [0]),
        ("f 5 + x", ["ƒ", "5", "+", "x"], [0, 1, 1, 1]),
    ],
)
def test_no_other_equivalences(reference, records, scores):
    _, actual = _compare(reference, records)
    assert actual == scores


def test_missing_florin_stays_an_omission():
    result, scores = _compare("ƒ 125", ["125"])
    assert scores == [1]
    assert [t.text for t in result.omissions] == ["f"]


@pytest.mark.parametrize(("reference", "prediction"), [("ƒ", "f"), ("f", "ƒ"), ("ƒ", "ƒ")])
def test_currency_in_table_cells(reference, prediction):
    table = (
        "<table><tr><td>Van @ 1.— tot en met @ 199.—</td>"
        "<td>@ 4</td><td>50</td><td>@ 1</td><td>—</td><td>@ 1</td></tr></table>"
    ).replace("@", reference)
    words = "Van @ 1.— tot en met @ 199.— @ 4 50 @ 1 — @ 1".replace("@", prediction).split()
    output = [NativeWord(str(i), 1, text) for i, text in enumerate(words)]
    result = align_words([ReferenceRegion("t", 1, table, "table")], output)
    assert all(label.correctness == 1 for label in result.labels)
    assert not result.omissions


def test_do_not_use_another_parent_or_line_for_a_number():
    marker = NativeWord("marker", 1, "ƒ", (0, 0, 1, 1), "a")
    number = NativeWord("number", 1, "1.00", (1, 0, 3, 1), "b")
    truth = [ReferenceRegion("r", 1, "Invoice total f 1.00")]
    head = [
        NativeWord("inv", 1, "Invoice", source_region_id="a"),
        NativeWord("total", 1, "total", source_region_id="a"),
    ]
    sources = [SourceRegion("a", 1), SourceRegion("b", 1)]
    for other in [number, replace(number, bbox=(0, 2, 3, 3), source_region_id="a")]:
        result = align_words(truth, [*head, marker, other], source_regions=sources)
        assert result.labels[-2].correctness == 0


def test_operator_after_joined_amount_prevents_currency_rewrite():
    assert _compare("f5 + 2", ["ƒ5", "+", "2"])[1] == [0, 1, 1]
    assert _compare("ƒ5 + 2", ["ƒ5", "+", "2"])[1] == [1, 1, 1]
