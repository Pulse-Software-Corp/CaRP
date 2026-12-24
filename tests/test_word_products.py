import pytest

from carp import word_alignment as w
from carp.word_joins import align_words


@pytest.mark.parametrize(("native", "correct"), [("C=(B/A*100)", 1), ("C=(B/A100)", 0), ("C=(B/A+100)", 0)])
def test_table_product(native, correct):
    box = (0.1, 0.1, 0.8, 0.3)
    ref = w.ReferenceRegion(
        "t",
        1,
        r"<table><tr><td>$\mathbf{C} = (\mathbf{B}/\mathbf{A} \ast \mathbf{100})$</td></tr></table>",
        "table",
        box,
    )
    result = align_words([ref], [w.NativeWord("x", 1, native, box)], geometry_pages={1})
    assert result.labels[0].correctness == correct
    assert result.labels[0].tokens[-1].reference_text == "(B/A*100)"
