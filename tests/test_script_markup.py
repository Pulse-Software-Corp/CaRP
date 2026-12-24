import pytest

from carp.scoring.pulse.text.clean import cleaned, text
from carp.scoring.pulse.text.styles import BOLD, ITALIC, UNDERLINE
from carp.study.blocks import label_page, normalized
from carp.word_alignment import NativeWord, ReferenceRegion, align_words


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("<sup>*</sup>Roast Ostrich", "^* Roast Ostrich"),
        ("<sup>*</sup><strong>Word</strong>", "^* Word"),
        (r"<sup>\*</sup>Roast", "^* Roast"),
        ("x<sup><i>b</i><sub>9</sub></sup>", "x^b_9"),
        ("<sup>*</sup> Footnote", "^* Footnote"),
        ("p<sup>**</sup><br>value", "p^** value"),
        ("Author<sup>1,2*¶</sup>, next", "Author^1,2*¶, next"),
        ("Author<sup>1**</sup>", "Author^1**"),
        (r"x<sup>\*</sup>", "x^*"),
        ("x<sup>**1,2***</sup>", "x^1,2*"),
        ("a<sub>*i*</sub><sup>*max*</sup>", "a_i^max"),
        ("x<SUB class='index'>i</SUB>", "x_i"),
        ("H<sub>2</sub>O and x<sup>2</sup>", "H_2O and x^2"),
        ("H₂O and x²", "H_2O and x^2"),
        ("1<sup>st</sup> 22<sup>nd</sup>", "1st 22nd"),
        ("x<y and a>b", "x < y and a > b"),
    ],
)
def test_script_normalization(source, expected):
    assert text(source) == expected
    assert cleaned(source, "Text")[0] == expected


def test_script_styles_remain_local_and_asterisk_keeps_surrounding_style():
    assert cleaned("<strong><sup>*</sup>The</strong> end", "Text") == (
        "^* The end",
        bytes([BOLD, BOLD, 0, BOLD, BOLD, BOLD, 0, 0, 0, 0]),
    )
    assert cleaned("x<sub>*i*</sub> y<sup><em>k</em></sup>", "Text") == (
        "x_i y^k",
        bytes([0, 0, ITALIC, 0, 0, 0, ITALIC]),
    )
    assert cleaned("*N*<sub>*eK*</sub>**l**<sub>*K*</sub>", "Text") == (
        "N_eKl_K",
        bytes([ITALIC, 0, ITALIC, ITALIC, BOLD, 0, ITALIC]),
    )
    assert cleaned("24<sup><u>th</u></sup>.", "Text") == ("24th.", bytes([0, 0, UNDERLINE, UNDERLINE, 0]))


def test_no_html_tokens_in_word_alignment_and_case_still_matters():
    content = "<sup>*</sup>Roast Ostrich—<strong>a l’allemande.</strong>"
    expected = ["^*", "Roast", "Ostrich-a", "l'allemande."]
    words = [NativeWord(str(i), 1, value) for i, value in enumerate(expected)]
    reference = ReferenceRegion("dish", 1, content)
    result = align_words([reference], words)
    assert [t.text for t in result.reference_tokens] == expected
    assert all(t.correctness == 1 for t in result.labels)
    assert not result.omissions
    words[1] = NativeWord("1", 1, "ROAST")
    assert align_words([reference], words).labels[1].correctness == 0


def test_table_cell_markers_and_styled_indices_in_block_comparisons():
    table = {"category": "Table", "content": "<table><tr><td>.26<sup>**</sup></td></tr></table>"}
    assert normalized(table) == ".26^**"
    ref = {"category": "Text", "bbox": [0, 0, 1, 0, 1, 1, 0, 1], "content": "x<sub>*obs*</sub>"}
    plain = dict(ref, content="x_obs")
    for left, right in [(ref, plain), (plain, ref)]:
        assert label_page([left], [right], geometry_eligible=True)[0]["correctness"] == 1.0
