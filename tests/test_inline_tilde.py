import pytest

from carp.scoring.pulse.text.clean import cleaned, text
from carp.scoring.pulse.text.latex import lines
from carp.study.blocks import label_page
from carp.word_alignment import NativeWord, ReferenceRegion, align_words


def compare(a, b):
    def block(s):
        return dict(content=s, bbox=[0, 0, 1, 0, 1, 1, 0, 1])

    ref, pred = block(a), block(b)
    score = label_page([ref], [pred], geometry_eligible=True)[0]["correctness"]
    assert ref["content"] == a and pred["content"] == b
    word = align_words([ReferenceRegion("r", 1, a)], [NativeWord("w", 1, b)], annotated_pages=[1]).labels[0]
    return score, word.correctness


@pytest.mark.parametrize(
    "notation",
    [r"$\tilde{x}_i$", r"$\tilde x_{i}$", r"$\widetilde{x}_i$", r"$\tilde{\mathbf{x}}_i$", "x̃ᵢ", "x̃_i"],
)
def test_inline_tilde_and_explicit_subscript(notation):
    reference = "*x̃*<sub>*i*</sub>"
    assert text(notation) == text(reference) == "x̃_i"
    assert compare(reference, notation) == (1, 1)
    assert compare(notation, reference) == (1, 1)


@pytest.mark.parametrize("other", ["x_i", "x̃i", "x̃_j", "X̃_i", "x̃", "~x_i", r"$\tilde{xy}_i$"])
def test_accent_case_and_index_matter(other):
    block, word = compare("x̃_i", other)
    assert block < 1 and word == 0


def test_printed_inline_accent_preserves_formula_tokens_and_literal_identifiers():
    assert lines(r"\tilde{x}_i") == [[r"\tilde", "{", "x", "}", "_", "{", "i", "}"]]
    assert text(r"$\tilde{x}+\tilde{y}$") == text("x̃+ỹ")
    assert text("tildex models_tildex y~x") == "tildex models_tildex y~x"
    assert text(r"$\tilde{xy}$") != text("x̃y")
    s, styles = cleaned(r"Where $\tilde{x}_i$ appears", "Text")
    assert s == "Where x̃_i appears" and len(s) == len(styles)
    assert text("Cᵢₙ") == text("C<sub>in</sub>") == "C_in"


def test_unicode_modifier_letters_in_an_explicit_superscript_run():
    tagged = "n<sub>e</sub><sup>ori</sup>"
    assert text("nₑᵒʳⁱ") == text(tagged) == "n_e^ori"
    assert compare(tagged, "nₑᵒʳⁱ") == (1, 1)
    assert text("x⁽ᵗ⁾") == "x^(t)"
    assert text("MᶜClure") == "McClure"
    for other in ("neori", "nₑori", "nₑorⁱ", "nₑᵒʳ", "nₑᵒˢⁱ"):
        assert text(other) != text(tagged)
