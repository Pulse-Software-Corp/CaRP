from __future__ import annotations

import pytest

from carp.scoring.pulse.text.clean import cleaned
from carp.scoring.pulse.text.styles import BOLD, HIGHLIGHT, ITALIC


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(r"Read \*(carefully)\* first", "Read *(carefully)* first", id="asterisks"),
        pytest.param(r"\*\*literal\*\*", "**literal**", id="bold marks"),
        pytest.param(r"\~\~literal\~\~", "~~literal~~", id="strike marks"),
        pytest.param(r"\`literal\`", "`literal`", id="backticks"),
        pytest.param(r"\_literal\_", "_literal_", id="underscores"),
        pytest.param(r"\_literal_", "_literal_", id="escaped italic opener"),
        pytest.param(r"_literal\_", "_literal_", id="escaped italic closer"),
        pytest.param(r"\__literal__", "__literal__", id="escaped bold opener"),
        pytest.param(r"__literal\__", "__literal__", id="escaped bold closer"),
        pytest.param(r"C:\notes\file", r"C:\notes\file", id="non-mark backslashes"),
    ],
)
def test_escaped_style_marks_remain_literal_text(content: str, expected: str) -> None:
    assert cleaned(content, "Text") == (expected, bytes(len(expected)))


@pytest.mark.parametrize(
    ("content", "expected", "italic_suffix"),
    [
        pytest.param(r"\*word\*", "*word*", 0, id="one backslash"),
        pytest.param(r"\\*word*", "\\word", 4, id="two backslashes"),
        pytest.param(r"\\\*word\*", "\\*word*", 0, id="three backslashes"),
        pytest.param(r"\\\\*word*", "\\\\word", 4, id="four backslashes"),
        pytest.param(r"\\_word_", "\\word", 4, id="underscore after two backslashes"),
        pytest.param(r"\\\_word\_", "\\_word_", 0, id="underscore after three backslashes"),
    ],
)
def test_backslash_pairs_leave_following_style_marks_active(
    content: str, expected: str, italic_suffix: int
) -> None:
    styles = bytes(len(expected) - italic_suffix) + bytes([ITALIC]) * italic_suffix
    assert cleaned(content, "Text") == (expected, styles)


def test_escaped_marks_preserve_surrounding_style_ranges() -> None:
    content = r"**bold \* literal** and \*plain\* and *italic*"
    text, styles = cleaned(content, "Text")
    assert text == "bold * literal and *plain* and italic"
    expected = bytes(BOLD if char != " " else 0 for char in "bold * literal")
    expected += bytes(len(" and *plain* and ")) + bytes([ITALIC]) * len("italic")
    assert styles == expected


def test_escaped_style_marks_do_not_change_inline_math() -> None:
    assert cleaned(r"Use \*literal\* beside $x^{2}$", "Text") == (
        "Use *literal* beside x^2",
        bytes(len("Use *literal* beside x^2")),
    )


def test_escaped_asterisk_retains_its_highlight() -> None:
    assert cleaned(r"Use ==\*== here", "Text") == (
        "Use * here",
        bytes(4) + bytes([HIGHLIGHT]) + bytes(5),
    )


@pytest.mark.parametrize(
    ("content", "expected", "style"),
    [
        (r"_literal\_literal_", "literal_literal", ITALIC),
        (r"__literal\_literal__", "literal_literal", BOLD),
        (r"_\_literal\__", "_literal_", ITALIC),
        (r"__\_literal\___", "_literal_", BOLD),
        (r"_a\\b_", "a\\b", ITALIC),
        (r"__a\\b__", "a\\b", BOLD),
        (r"__one\_two\_three__", "one_two_three", BOLD),
    ],
)
def test_escaped_underscores_preserve_enclosing_underscore_styles(
    content: str, expected: str, style: int
) -> None:
    assert cleaned(content, "Text") == (expected, bytes([style]) * len(expected))


@pytest.mark.parametrize(
    "product", ["A*100", "5*6*7", "5*6*x", "A*100*B", "2*x*5", "5*x", "2.62*10^-4", "C = (B/A*100)"]
)
def test_products_preserve_the_operator_and_neighboring_emphasis(product):
    assert cleaned(product + " *text*", "Text") == (
        product + " text",
        bytes(len(product) + 1) + bytes([ITALIC]) * 4,
    )


@pytest.mark.parametrize(("mark", "style"), [("*", ITALIC), ("**", BOLD)])
def test_emphasized_products(mark, style):
    for product in ("2*3", "5*6*x", "A*100*B"):
        assert cleaned(mark + product + mark, "Text") == (product, bytes([style]) * len(product))
    assert cleaned(mark + "100" + mark, "Text") == ("100", bytes([style]) * 3)


def test_italic_closer_before_a_number_is_not_multiplication():
    assert cleaned("*x*2 now", "Text") == ("x2 now", bytes([ITALIC]) + bytes(5))


def test_adjacent_emphasis_does_not_form_a_product():
    assert cleaned("A*text*", "Text") == ("Atext", bytes(1) + bytes([ITALIC]) * 4)
    assert cleaned("a*b*", "Text") == ("ab", bytes([0, ITALIC]))
    assert cleaned("*x*2*3", "Text") == ("x2*3", bytes([ITALIC]) + bytes(3))


def test_price_abbreviations_keep_their_emphasis_and_period():
    assert cleaned("1*s.* 6*d.*", "Text") == ("1s. 6d.", bytes([0, ITALIC, ITALIC, 0, 0, ITALIC, ITALIC]))


def test_stereochemistry_after_a_locant_is_not_a_product():
    assert cleaned("(2*S*,7*a*S*)-7*a*-hydroxy", "Text")[0] == "(2S,7aS)-7a-hydroxy"
