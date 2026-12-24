import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words


def align(reference, predictions, category="footnote"):
    return align_words(
        [ReferenceRegion("note", 1, reference, category=category)],
        [NativeWord(f"w{i}", 1, text) for i, text in enumerate(predictions)],
    )


@pytest.mark.parametrize("marker", ["*", "•", "^*", "<sup>*</sup>", r"\*"])
def test_detached_marker_matches_the_explicit_reference(marker):
    result = align(
        "<sup>*</sup>ROAST OSTRICH—A L’ALLEMANDE.",
        [marker, "ROAST", "OSTRICH—A", "L'ALLEMANDE."],
        category="list_item",
    )
    assert [label.correctness for label in result.labels] == [1] * 4
    first = result.reference_tokens[0]
    assert (first.text, first.operation, first.unit_id, first.predicted_token_index) == (
        "^*",
        "equal",
        "w0",
        0,
    )
    assert result.labels[0].tokens[0].reference_token_index == 0
    assert not result.omissions


@pytest.mark.parametrize("prediction", ["*THE", "•THE", "^*THE", "<sup>*</sup>THE"])
def test_fused_marker_stays_in_one_word_with_its_source_parent(prediction):
    box = (0, 0, 30, 15)
    note = ReferenceRegion("note", 1, "<strong><sup>*</sup>THE NOTE.</strong>", "footnote", box)
    words = [
        NativeWord("first", 1, prediction, (0, 0, 15, 15), "parent"),
        NativeWord("second", 1, "NOTE.", (15, 0, 30, 15), "parent"),
    ]
    result = align_words([note], words, geometry_pages={1}, source_regions=[SourceRegion("parent", 1, box)])
    assert result.accounting["native_units"] == result.accounting["correct_units"] == 2
    assert result.accounting["native_normalized_tokens"] == 3
    assert [(t.unit_id, t.source_region_id) for t in result.source_assignments] == [
        ("first", "parent"),
        ("second", "parent"),
    ]
    assert [(t.unit_id, t.predicted_token_index) for t in result.reference_tokens] == [
        ("first", 0),
        ("first", 1),
        ("second", 0),
    ]
    assert [t.text for t in result.labels[0].tokens] == ["^*", "THE"]
    assert words[0].text == prediction and words[0].bbox == (0, 0, 15, 15)


def test_fused_marker_does_not_excuse_incorrect_case_or_punctuation():
    result = align("<sup>*</sup>The whole page.", ["*THE", "whole", "page"])
    assert [label.correctness for label in result.labels] == [0, 1, 0]
    assert [t.operation for t in result.labels[0].tokens] == ["equal", "replace"]
    assert result.labels[0].tokens[1].reference_text == "The"


def test_absent_symbol_stays_an_omission_without_an_invented_native_word():
    result = align("<sup>*</sup>ROAST OSTRICH", ["ROAST", "OSTRICH"], category="list_item")
    assert [label.correctness for label in result.labels] == [1, 1]
    assert [(t.text, t.unit_id) for t in result.omissions] == [("^*", None)]
    assert result.accounting["reference_delete"] == 1
    assert result.accounting["native_units"] == result.accounting["reference_equal"] == 2


@pytest.mark.parametrize("count", [1, 2, 3])
def test_footnote_marker_multiplicity_is_significant(count):
    reference = "*" * count + " Footnote text."
    right = align(reference, ["•" * count, "Footnote", "text."])
    assert [t.text for t in right.reference_tokens] == ["^" + "*" * count, "Footnote", "text."]
    assert [label.correctness for label in right.labels] == [1, 1, 1]
    wrong = align(reference, ["*" * (count + 1), "Footnote", "text."])
    assert wrong.labels[0].correctness == 0


@pytest.mark.parametrize(
    ("reference", "predictions"),
    [
        ("<sup>*</sup>12 authors", ["•12", "authors"]),
        ("Northern Liberties<sup>*</sup>", ["Northern", "Liberties•"]),
        ("Northern Liberties<sup>*</sup>", ["Northern", "Liberties", "*"]),
        ("August 2018<sup>*</sup>, adjusted", ["August", "2018*,", "adjusted"]),
    ],
)
def test_explicit_markers_next_to_letters_and_digits(reference, predictions):
    result = align(reference, predictions, category="caption")
    assert all(label.correctness == 1 for label in result.labels)
    assert not result.omissions
    assert sum(t.text == "^*" for t in result.reference_tokens) == 1


@pytest.mark.parametrize(
    ("category", "reference", "normalized"),
    [
        ("footnote", "**Footnote:** text", ["Footnote:", "text"]),
        ("footnote", "*NB.* More", ["NB.", "More"]),
        ("paragraph", "*q*<sup>*</sup>", ["q^*"]),
        ("paragraph", "2 * 3", ["2", "*", "3"]),
        ("table", "<table><tr><td>.26<sup>**</sup></td></tr></table>", [".26^**"]),
    ],
)
def test_math_and_formatting_preserve_original_tokenization(category, reference, normalized):
    result = align(reference, [], category)
    assert [t.text for t in result.reference_tokens] == normalized


@pytest.mark.parametrize("geometry", [set(), {1}])
def test_a_marked_note_does_not_make_an_unrelated_list_bullet_equal(geometry):
    upper = (0, 0, 100, 10)
    lower = (0, 20, 100, 30)
    refs = [
        ReferenceRegion("item", 1, "* Ordinary list item", "list_item", upper),
        ReferenceRegion("note", 1, "<sup>*</sup>Corresponding author", "footnote", lower),
    ]
    predictions = ["•", "Ordinary", "list", "item", "•", "Corresponding", "author"]
    words = [NativeWord(str(i), 1, text, upper if i < 4 else lower) for i, text in enumerate(predictions)]
    result = align_words(refs, words, geometry_pages=geometry)
    assert result.labels[0].correctness == 0
    assert result.labels[0].tokens[0].text == "•"
    assert result.labels[4].correctness == 1
    assert result.labels[4].tokens[0].reference_id == "note"
