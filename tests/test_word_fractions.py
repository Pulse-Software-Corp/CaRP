import pytest

from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


def sample(target, native, category="Text"):
    ref = ReferenceRegion("r", 1, f"Measure both panes {target} by seven inches", category)
    parts = f"Measure both panes {native} by seven inches".split()
    words = [NativeWord(str(i), 1, token) for i, token in enumerate(parts)]
    result = align_words([ref], words)
    assert [w.text for w in words] == parts
    assert [w.unit_id for w in words] == [label.unit_id for label in result.labels]
    return result


@pytest.mark.parametrize(
    "compact,plain", [("14frac12", "14½"), ("14 frac12", "14 1/2"), ("7frac34,", "7 3/4,")]
)
def test_native_fraction_agreement_is_symmetric(compact, plain):
    for ref, pred in ((compact, plain), (plain, compact)):
        result = sample(ref, pred)
        assert all(t.correctness == 1 for t in result.labels)
        assert result.accounting["prediction_equal"] == result.accounting["reference_equal"] == 8
        assert result.accounting["native_units"] == len(pred.split()) + 6
        assert not result.omissions


@pytest.mark.parametrize(
    "native", ["14frac13", "14frac10", "14frac123", "14frac12x", "id14frac12", "frac12", "14"]
)
def test_changed_or_missing_fraction_is_still_an_error(native):
    result = sample("14 1/2", native)
    assert result.omissions or any(label.correctness == 0 for label in result.labels)


@pytest.mark.parametrize("category", ["Code", "Equation", "Table"])
def test_literal_fraction_text_is_preserved(category):
    result = sample("14 1/2", "14frac12", category)
    assert any(t.text == "14frac12" for label in result.labels for t in label.tokens)
