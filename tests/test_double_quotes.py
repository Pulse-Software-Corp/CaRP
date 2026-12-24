import pytest

from carp.scoring.pulse.text.clean import cleaned, text
from carp.scoring.pulse.text.styles import BOLD, HIGHLIGHT
from carp.study.blocks import label_page, normalized
from carp.word_alignment import NativeWord, ReferenceRegion, align_words


@pytest.mark.parametrize(
    ("printed", "canonical"),
    [
        ("’’", '"'),
        ("Policy’’)", 'Policy")'),
        ("‘‘eLibrary’’", '"eLibrary"'),
        ("‘‘Public Comments’’", "“Public Comments”"),
        ("‘‘I said.’’", '"I said."'),
        ("‘‘A.’’", '"A."'),
        ("''I said.''", "''I said.''"),
    ],
)
def test_block_and_word_quotes_in_both_directions(printed, canonical):
    def block(value):
        return dict(content=value, category="Text", bbox=[0, 0, 1, 0, 1, 1, 0, 1])

    for left, right in ((printed, canonical), (canonical, printed)):
        ref, pred = block(left), block(right)
        assert label_page([ref], [pred], geometry_eligible=True)[0]["correctness"] == 1
        assert (ref["content"], pred["content"]) == (left, right)
        region = ReferenceRegion("r", 1, left, bbox=(0, 0, 1, 1))
        words = [
            NativeWord(str(i), 1, word, (0.1 + i * 0.3, 0.1, 0.3 + i * 0.3, 0.2))
            for i, word in enumerate(right.split())
        ]
        result = align_words([region], words, geometry_pages=[1])
        assert result.accounting["correct_units"] == len(words)
        assert not result.omissions
        assert [t.text for t in result.reference_tokens] == text(canonical).split()


def test_fold_preserves_style_offsets_and_real_differences():
    assert cleaned("**‘‘A’’**<mark>B</mark>", "Text") == ('"A"B', bytes([BOLD] * 3 + [HIGHLIGHT]))
    assert text("O’Brien’s") == "O'Brien's"
    assert text("Policy’") != text('Policy"')
    assert text("’ ’") != text('"')
    assert text("’’’") != text('"')
    assert text("‘‘Narth’’") != text('"North"')
    assert text("x = ''", "Code") == "x = ''"
    assert text("f''(x)") == "f''(x)"
    assert text("O''Brien") == "O''Brien"
    assert text("5′′") == "5''"


@pytest.mark.parametrize("literal", ["5''", "12''", "sin''(x)", "f''(x)", "''I", "said.''"])
def test_straight_pairs_stay_literal(literal):
    assert text(literal) == literal
    assert text(literal.replace("''", "′′")) == literal


def test_balanced_straight_pairs_require_a_complete_prose_block():
    phrase = "''I said.'' and ''A.''"
    assert normalized(dict(category="Text", content=phrase)) == '"I said." and "A."'
    assert normalized(dict(category="Code", content=phrase)) == phrase
    assert normalized(dict(category="Text", content="sin''(x)")) == "sin''(x)"
