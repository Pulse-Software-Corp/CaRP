from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, TokenAlignment
from carp.word_joins import PROTOCOL, align_words


def example():
    field = ReferenceRegion(
        "date", 1, "County Court Orders June 22<sup>nd</sup> 1901", "form_field", (0.05, 0.05, 0.95, 0.2)
    )
    rows = [
        ("County", (0.06, 0.1, 0.15, 0.15)),
        ("Court", (0.17, 0.1, 0.24, 0.15)),
        ("Orders", (0.26, 0.1, 0.35, 0.15)),
        ("x.", (0.36, 0.06, 0.43, 0.11)),
        ("April", (0.41, 0.1, 0.50, 0.15)),
        ("22", (0.54, 0.1, 0.60, 0.15)),
        ("nd", (0.62, 0.08, 0.66, 0.14)),
        ("1901", (0.68, 0.1, 0.78, 0.15)),
    ]
    words = [NativeWord(str(i), 1, text, box, "header") for i, (text, box) in enumerate(rows)]
    refs = [field]
    for i, name in enumerate(("Fall", "Winter", "Spring")):
        box = (0, 0.6 + i * 0.1, 0.25, 0.65 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words, [SourceRegion("header", 1, field.bbox)]


def test_restore_ordinal_without_forgiving_substitution_or_extra_word():
    refs, words, sources = example()
    before = word_alignment.align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert before.labels[5].tokens[0].reference_text == "June"
    assert before.labels[6].tokens[0].reference_text == "22nd"

    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.labels[:4] == before.labels[:4]
    assert result.labels[7:] == before.labels[7:]
    extra, month, number, suffix = result.labels[3:7]
    assert extra.correctness == 0 and extra.status == "spurious"
    assert month.correctness == 0 and month.status == "predicted" and month.reference_ids == ("date",)
    assert month.tokens == (TokenAlignment(0, "April", "replace", "date", 1, 3, "June"),)
    for piece, text in [(number, "22"), (suffix, "nd")]:
        assert piece.correctness == 1 and piece.reason == "exact_superscript"
        assert piece.tokens == (TokenAlignment(0, text, "equal", "date", 1, 4, "22nd"),)
    previous, target = result.reference_tokens[3:5]
    assert previous.unit_id == month.unit_id and previous.operation == "replace"
    assert target.unit_id == number.unit_id and target.continuation_unit_ids == (suffix.unit_id,)
    assert target.operation == "equal" and target.superscript_text == "22nd"
    assert not result.omissions
    counts = result.accounting
    assert counts["native_units"] == counts["labeled_units"] == len(words)
    assert counts["correct_units"] == counts["prediction_equal"] == len(words) - 2
    assert counts["incorrect_units"] == 2
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 1
    assert counts["reference_equal"] == counts["reference_tokens"] - 1


@pytest.mark.parametrize(
    "change",
    [
        "unapproved",
        "untrusted",
        "plain",
        "wrong_suffix",
        "wrong_digit",
        "changed_case",
        "table",
        "alternative",
        "parent",
        "rival",
        "missing",
        "distant",
        "competing",
        "duplicate",
        "already_correct",
    ],
)
def test_ordinal_repair_requires_unambiguous_adjacent_substitutions(change):
    refs, words, sources = example()
    if change == "untrusted":
        refs, words = refs[:1], words[:8]
    elif change == "plain":
        refs[0] = replace(refs[0], text=refs[0].text.replace("<sup>nd</sup>", "nd"))
    elif change == "wrong_suffix":
        words[6] = replace(words[6], text="nd.")
    elif change == "wrong_digit":
        words[5] = replace(words[5], text="23")
    elif change == "changed_case":
        words[6] = replace(words[6], text="ND")
    elif change == "table":
        refs[0] = replace(refs[0], category="table")
    elif change == "alternative":
        refs[0] = replace(refs[0], alternatives=("County Court Orders May",))
    elif change == "parent":
        sources.append(SourceRegion("other", 1, refs[0].bbox))
        words[6] = replace(words[6], source_region_id="other")
    elif change == "rival":
        refs.append(ReferenceRegion("image", 1, "", "figure", words[4].bbox))
    elif change == "missing":
        words[4] = replace(words[4], bbox=None)
    elif change == "distant":
        words[6] = replace(words[6], bbox=(0.64, 0.08, 0.67, 0.14))
    elif change == "competing":
        words[3] = replace(words[3], bbox=(0.48, 0.1, 0.53, 0.14))
    elif change == "duplicate":
        words[3] = replace(words[3], bbox=words[5].bbox)
    elif change == "already_correct":
        words[4] = replace(words[4], text="June")
    geometry = set() if change == "unapproved" else {1}
    before = word_alignment.align_words(refs, words, geometry_pages=geometry, source_regions=sources)
    result = align_words(refs, words, geometry_pages=geometry, source_regions=sources)
    assert result == replace(before, protocol=PROTOCOL)
