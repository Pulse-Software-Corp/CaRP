from dataclasses import asdict

import pytest

from carp.study.blocks import normalized
from carp.word_alignment import NativeWord, ReferenceRegion, align_words
from carp.word_alignment_io import label_document


def score(main, options, output, **kwargs):
    region = ReferenceRegion("r", 1, main, alternatives=options, **kwargs)
    words = [NativeWord(str(i), 1, text) for i, text in enumerate(output.split())]
    result = align_words([region], words)
    assert len(result.labels) == len(words)
    assert region.text == main
    return result


def test_accepted_case_is_scoped_to_the_approved_region():
    regions = [
        ReferenceRegion("menu", 1, "&c., &c., &c.", alternatives=["&C., &C., &C."]),
        ReferenceRegion("other", 2, "The rest of the Menu."),
    ]
    words = [
        NativeWord(str(i), 1 if i < 3 else 2, token)
        for i, token in enumerate("&C., &C., &C. The rest of the MENU.".split())
    ]
    result = align_words(regions, words)
    assert result.selected_readings == ((1, "menu", 1),)
    assert [word.correctness for word in result.labels] == [1] * 7 + [0]
    assert len(result.reference_tokens) == 8


def test_no_splicing_or_duplicate_credit():
    result = score("The house is blue", ["The House is Blue"], "The House is blue")
    assert not result.selected_readings
    assert sum(label.correctness == 1 for label in result.labels) == 3
    result = score("A day", ["The night"], "The night night")
    assert sum(label.correctness == 1 for label in result.labels) == 2
    assert len(result.reference_tokens) == 2


def test_tie_primary_then_order_and_no_evidence():
    assert not score("The court", ["<b>The</b> court"], "The court").selected_readings
    assert not score("Court", ["court"], "").selected_readings
    assert not score("The court", ["The Court"], "The Court", uncertain=True).selected_readings
    result = score("unused", ["The Court", "The <b>Court</b>"], "The Court")
    assert result.selected_readings == ((1, "r", 1),)


def test_long_s_keeps_case_distinction():
    assert score("houſe", [], "house").labels[0].correctness == 1
    assert score("ſtate", [], "State").labels[0].correctness == 0
    assert normalized({"category": "Text", "content": "ſtate"}) == "state"


@pytest.mark.parametrize("bad", ["s", [""], ["a", " a "], ["word"], [None], [False]])
def test_invalid_alternatives(bad):
    with pytest.raises(ValueError):
        ReferenceRegion("r", 1, "word", alternatives=bad)


def test_multiple_regions_use_one_replay_and_keep_confidence():
    inputs = dict(
        provider="test",
        document_id="d",
        signal="probability",
        cohort="challenge",
        annotated_pages=[1, 2],
        references=[
            asdict(ReferenceRegion("r1", 1, "hello", alternatives=["hi", "HI"])),
            asdict(ReferenceRegion("r2", 2, "x", alternatives=["Good morning"])),
        ],
        words=[
            dict(unit_id=str(i), page=1 if i == 0 else 2, text=text, confidence=0.95)
            for i, text in enumerate(["HI", "Good", "morning"])
        ],
    )
    result = label_document(inputs)
    assert result["alignment"]["selected_readings"] == ((1, "r1", 2), (2, "r2", 1))
    assert [label["correctness"] for label in result["labels"]] == [1, 1, 1]
    assert [label["confidence"] for label in result["labels"]] == [0.95] * 3
