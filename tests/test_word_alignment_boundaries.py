import pytest

from carp.scoring.pulse.text.tokens import words as scorer_words
from carp.word_alignment import NativeWord, ReferenceRegion, align_words


def align_value(reference, records):
    words = [
        NativeWord(f"word-{i}", 1, text)
        for i, text in enumerate(["Invoice", "amount", *records, "due", "today"])
    ]
    result = align_words([ReferenceRegion("reference", 1, f"Invoice amount {reference} due today")], words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    return result, result.labels[2:-2]


@pytest.mark.parametrize(
    ("reference", "records"),
    [
        ("$ 1,923.50", ["$", "1,923.50"]),
        ("$1,923.50", ["$", "1,923.50"]),
        ("$ 1,923.50", ["$1,923.50"]),
        ("$-1.5", ["$", "-1.5"]),
        ("$+1.5", ["$", "+1.5"]),
        ("$+1.5,", ["$", "+1.5"]),
        ("$+1.5%", ["$", "+1.5%"]),
        ("$+1.5%,", ["$", "+1.5", "%"]),
        ("US$1,923.50", ["US$", "1,923.50"]),
        ("US$1,923.50", ["US", "$", "1,923.50"]),
        ("US $ 1,923.50", ["US$1,923.50"]),
        ("₹1,923.50", ["₹", "1,923.50"]),
        ("€1.923,50", ["€", "1.923,50"]),
        ("1,923.50€", ["1,923.50", "€"]),
        ("5¢", ["5", "¢"]),
        ("$.50", ["$", ".50"]),
        ("10%", ["10", "%"]),
        ("-12.5 %", ["-12.5%"]),
        ("12.5%", ["12.5", "%"]),
    ],
)
def test_currency_and_percent_accept_equivalent_native_record_boundaries(reference, records):
    result, labels = align_value(reference, records)
    assert [label.correctness for label in labels] == [1] * len(records)
    assert all(token.operation == "equal" for token in result.reference_tokens)
    assert not result.omissions


@pytest.mark.parametrize(
    ("reference", "records", "expected", "deleted"),
    [
        ("$1,923.50", ["$", "1,924.50"], [1, 0], []),
        ("$-1.5", ["$", "1.5"], [1, 0], []),
        ("$+1.5", ["$", "1.5"], [1, 0], []),
        ("$+1.5", ["$", "-1.5"], [1, 0], []),
        ("$1.5", ["$", "+1.5"], [1, 0], []),
        ("$+1.5%", ["$", "1.5%"], [1, 0], []),
        ("$+1.5%", ["$", "-1.5%"], [1, 0], []),
        ("$1,923.50", ["$", "1923.50"], [1, 0], []),
        ("$1,923.50", ["€", "1,923.50"], [0, 1], []),
        ("$1,923.50", ["1,923.50"], [1], ["$"]),
        ("1,923.50", ["$", "1,923.50"], [0, 1], []),
        ("10%", ["11", "%"], [0, 1], []),
        ("10%", ["10"], [1], ["%"]),
        ("10", ["10", "%"], [1, 0], []),
        ("10%", ["10", "%%"], [1, 0], []),
    ],
)
def test_atomic_amounts_retain_wrong_digits_signs_and_missing_or_extra_symbols(
    reference, records, expected, deleted
):
    result, labels = align_value(reference, records)
    assert [label.correctness for label in labels] == expected
    assert [token.text for token in result.omissions] == deleted
    assert all(token.unit_id is None for token in result.omissions)


@pytest.mark.parametrize("records", [["€100"], ["$101"], ["$100%"]])
def test_joined_native_amount_is_wrong_if_any_atom_is_wrong(records):
    _, labels = align_value("$100", records)
    assert len(labels) == 1
    assert labels[0].correctness == 0
    assert labels[0].matched_tokens >= 1
    assert labels[0].incorrect_tokens >= 1


@pytest.mark.parametrize(
    ("reference", "records", "symbol"), [("$100", ["$", "$", "100"], "$"), ("10%", ["10", "%", "%"], "%")]
)
def test_duplicate_symbol_cannot_reuse_one_reference_occurrence(reference, records, symbol):
    result, labels = align_value(reference, records)
    symbols = [label for label in labels if label.tokens[0].text == symbol]
    assert sorted(label.correctness for label in symbols) == [0, 1]
    assert sum(token.text == symbol and token.operation == "equal" for token in result.reference_tokens) == 1


@pytest.mark.parametrize(
    ("reference", "records"),
    [
        ("안녕하세요", list("안녕하세요")),
        ("안녕하세요", ["안녕", "하세요"]),
        ("안 녕 하 세 요", ["안녕하세요"]),
        ("한국어 English 문장", ["한국", "어", "English", "문", "장"]),
    ],
)
def test_hangul_grouping_preserves_native_word_identity(reference, records):
    result, labels = align_value(reference, records)
    assert [label.correctness for label in labels] == [1] * len(records)
    assert not result.omissions
    assert all(token.operation == "equal" for token in result.reference_tokens)


def test_hangul_substitution_is_charged_to_its_native_record():
    _, labels = align_value("안녕하세요", list("안녕하새요"))
    assert [label.correctness for label in labels] == [1, 1, 1, 0, 1]
    assert labels[3].tokens[0].reference_text == "세"


def test_grouped_hangul_record_requires_every_syllable_to_match():
    _, labels = align_value("안녕하세요", ["안녕", "하새요"])
    assert [label.correctness for label in labels] == [1, 0]
    assert [token.operation for token in labels[1].tokens] == ["equal", "replace", "equal"]


def test_duplicate_hangul_syllable_cannot_reuse_one_reference_occurrence():
    result, labels = align_value("안녕하세요", list("안녕하하세요"))
    assert sum(label.correctness == 0 for label in labels) == 1
    assert sum(token.operation == "equal" for token in result.reference_tokens if token.text == "하") == 1


@pytest.mark.parametrize("text", ["value%name", "rate%", "foo$bar", "abc$123", "100%APR"])
def test_non_amount_embedded_symbols_are_not_atomized(text):
    _, labels = align_value(text, [text])
    assert labels[0].correctness == 1
    assert [token.text for token in labels[0].tokens] == [text]


def test_currency_plus_repair_does_not_join_an_arithmetic_operator():
    _, labels = align_value("2 + 1.5", ["2", "+1.5"])
    assert [label.correctness for label in labels] == [1, 0]


def test_adapter_does_not_change_shared_scorer_tokenization():
    before = scorer_words("$1,923.50 12.5% 안녕하세요")
    align_value("$1,923.50 12.5% 안녕하세요", ["$", "1,923.50", "12.5", "%", "안녕", "하세요"])
    assert before == scorer_words("$1,923.50 12.5% 안녕하세요")
    assert before == [("$1,923.50", "numbers"), ("12.5%", "numbers"), ("안녕하세요", "words")]
