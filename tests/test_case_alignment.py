import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, align_words

BOX = (0, 0, 100, 10)
DISH = ReferenceRegion("dish", 1, "Siege Bread.", bbox=BOX)
WORDS = [NativeWord("s", 1, "SIEGE", (1, 0, 44, 10)), NativeWord("b", 1, "BREAD.", (47, 0, 99, 10))]


def test_case_only_misses_become_paired_errors():
    result = align_words([DISH], WORDS, geometry_pages={1})
    assert not result.omissions
    assert [t.text for t in result.reference_tokens] == ["Siege", "Bread."]
    assert [t.unit_id for t in result.reference_tokens] == ["s", "b"]
    for i, word in enumerate(result.labels):
        assert word.correctness == 0 and word.status == "predicted"
        assert word.reference_ids == ("dish",)
        (token,) = word.tokens
        assert token.operation == "replace" and token.reference_token_index == i
        assert token.text == WORDS[i].text
        assert token.reference_text == result.reference_tokens[i].text
    assert result.accounting["reference_replace"] == result.accounting["prediction_replace"] == 2
    assert result.accounting["prediction_insert"] == 0


def test_repeated_tokens_and_exact_number_in_shifted_passage():
    ref = ReferenceRegion("note", 1, "<sup>*</sup>The rate of 25 Francs and the fee", bbox=BOX)
    words = [NativeWord(str(i), 1, w, BOX) for i, w in enumerate("THE RATE OF 25 FRANCS AND THE FEE".split())]
    result = align_words([ref], words, geometry_pages={1})
    assert [t.text for t in result.omissions] == ["^*"]
    assert [w.correctness for w in result.labels] == [0, 0, 0, 1, 0, 0, 0, 0]
    assert [w.tokens[0].reference_token_index for w in result.labels] == list(range(1, 9))


@pytest.mark.parametrize(
    ("references", "words", "pages"),
    [
        ([DISH], WORDS, set()),
        ([DISH], [NativeWord("s", 1, "SIEGE")], {1}),
        ([ReferenceRegion("dish", 1, "Siege Bread.")], WORDS, {1}),
        ([DISH], [NativeWord("s", 1, "SIEGE", (0, 6, 40, 16))], {1}),
        ([DISH], [NativeWord("s", 2, "SIEGE", BOX)], {1, 2}),
        ([DISH, ReferenceRegion("overlap", 1, "Other", bbox=BOX)], WORDS, {1}),
        ([DISH, ReferenceRegion("mask", 1, "", bbox=BOX, uncertain=True)], WORDS, {1}),
        ([DISH], [*WORDS[:1], NativeWord("extra", 1, "SIEGE", BOX)], {1}),
        ([DISH], WORDS[::-1], {1}),
        ([ReferenceRegion("twice", 1, "Siege Siege", bbox=BOX)], WORDS[:1], {1}),
        ([ReferenceRegion("table", 1, "Siege Bread.", category="Table", bbox=BOX)], WORDS, {1}),
    ],
)
def test_no_recovery_without_unambiguous_position_and_sequence(references, words, pages):
    result = align_words(references, words, annotated_pages={1, 2}, geometry_pages=pages)
    assert not any(label.reference_ids for label in result.labels)


def test_existing_link_cannot_be_claimed_again():
    words = [NativeWord("original", 1, "Siege Bread.", BOX), *WORDS]
    result = align_words([DISH], words, geometry_pages={1})
    assert [w.correctness for w in result.labels] == [1, 0, 0]
    assert all(t.unit_id == "original" for t in result.reference_tokens)
    assert not any(w.reference_ids for w in result.labels[1:])


def test_unplaced_mixed_case_run_leaves_unrelated_tokens_alone():
    ref = ReferenceRegion("line", 1, "Siege Bread. Missing 25", bbox=BOX)
    words = WORDS + [NativeWord("other", 1, "OTHER", BOX), NativeWord("value", 1, "25", BOX)]
    result = align_words([ref], words, geometry_pages={1})
    assert [w.tokens[0].operation for w in result.labels] == ["replace", "replace", "insert", "insert"]
    assert [t.text for t in result.omissions] == ["Missing", "25"]


def test_case_recovery_uses_normalized_token_owners_and_strict_equality():
    word = NativeWord("both", 1, "SIEGE BREAD.", BOX)
    result = align_words([DISH], [word], geometry_pages={1})
    assert [t.predicted_token_index for t in result.reference_tokens] == [0, 1]
    assert result.labels[0].correctness == 0 and result.labels[0].incorrect_tokens == 2


def test_case_recovery_does_not_use_a_word_masked_as_unknown():
    uncertain = ReferenceRegion("unlocated", 1, "illegible", uncertain=True)
    result = align_words([DISH, uncertain], WORDS, geometry_pages={1})
    assert all(w.correctness is None and not w.reference_ids for w in result.labels)
