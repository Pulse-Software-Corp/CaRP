from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_wraps import recover


def example(first="envi-", second="ronrnent", target="environment"):
    refs = [w.ReferenceRegion("r", 1, f"the {target} matters", "paragraph", (0.1, 0.1, 0.9, 0.35))]
    words = [
        w.NativeWord("a", 1, "the", (0.5, 0.1, 0.6, 0.2)),
        w.NativeWord("b", 1, first, (0.63, 0.1, 0.88, 0.2)),
        w.NativeWord("c", 1, second, (0.11, 0.22, 0.29, 0.32)),
        w.NativeWord("d", 1, "matters", (0.32, 0.22, 0.5, 0.32)),
    ]
    for i, name in enumerate(("Spring", "Summer", "Winter")):
        box = (0.2, 0.6 + i * 0.1, 0.4, 0.65 + i * 0.1)
        refs.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
    return refs, words


@pytest.mark.parametrize(
    ("first", "second", "target", "correct"),
    [
        ("envi-", "ronrnent", "environment", 1),
        ("ap-", "plaxx", "applaud", 1),
        ("enui-", "ronment", "environment", 2),
        ("Envi-", "ronment", "environment", 2),
        ("envi-", "Ronment", "environment", 1),
    ],
)
def test_only_the_exact_fragment_is_credited(first, second, target, correct):
    refs, words = example(first, second, target)
    base = w.align_words(refs, words, geometry_pages={1})
    assert [row.correctness for row in base.labels[1:3]] == [0, 0]
    result = recover(base, refs, words, {1})
    assert result == recover(result, refs, words, {1})
    assert result.labels[0] == base.labels[0] and result.labels[3:] == base.labels[3:]
    for i in (1, 2):
        row = result.labels[i]
        credit = int(i == correct)
        assert row.correctness == row.matched_tokens == credit and row.incorrect_tokens == 1 - credit
        assert row.status == "predicted" and row.reference_ids == ("r",)
        assert row.reason == ("line_wrap_part" if credit else "line_wrap_error")
        operation = "equal" if credit else "replace"
        assert row.tokens == (w.TokenAlignment(0, words[i].text, operation, "r", 1, 1, target),)
    link = result.reference_tokens[1]
    assert link.operation == "replace" and link.unit_id == "b" and link.continuation_unit_ids == ("c",)
    assert link.wrapped_text == first[:-1] + second and link.text == target
    assert not result.omissions
    counts = result.accounting
    assert (
        counts["native_units"] == counts["native_normalized_tokens"] == counts["labeled_units"] == len(words)
    )
    assert counts["correct_units"] == counts["prediction_equal"] == len(words) - 1
    assert counts["incorrect_units"] == counts["prediction_replace"] == counts["reference_replace"] == 1
    assert counts["prediction_insert"] == 0
    assert counts["reference_equal"] == counts["reference_tokens"] - 1


@pytest.mark.parametrize(
    ("first", "second", "target"),
    [
        ("envi-", "ronment", "environment"),
        ("enui-", "ronrnent", "environment"),
        ("envi-", "onment", "environment"),
        ("envi-", "RonnmenT", "environment"),
        ("envi-", "accident", "environment"),
        ("envi", "ronrnent", "environment"),
        ("envi—", "ronrnent", "environment"),
        ("envi-", "ronment.", "environment"),
        ("envi-", "ronment", "environment."),
        ("envi-", "r0nment", "environment"),
        ("envi-", "ronment", "envi-ronment"),
    ],
)
def test_do_not_guess_a_split_or_drop_punctuation(first, second, target):
    refs, words = example(first, second, target)
    base = w.align_words(refs, words, geometry_pages={1})
    assert recover(base, refs, words, {1}) == base


@pytest.mark.parametrize(
    "issue",
    [
        "unapproved",
        "untrusted",
        "alternative",
        "uncertain",
        "table",
        "missing",
        "rival",
        "duplicate",
        "same_line",
        "distant",
        "mid_line",
        "different_parent",
        "before",
        "after",
    ],
)
def test_both_anchors_and_an_uncontested_line_reset_are_required(issue):
    refs, words = example()
    if issue == "untrusted":
        refs, words = refs[:1], words[:4]
    elif issue == "alternative":
        refs[0] = replace(refs[0], alternatives=("the replacement matters",))
    elif issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    elif issue == "missing":
        words[2] = replace(words[2], bbox=None)
    elif issue == "rival":
        refs.append(w.ReferenceRegion("other", 1, "", "figure", words[2].bbox))
    elif issue == "duplicate":
        words.append(replace(words[1], unit_id="other"))
    elif issue == "same_line":
        words[2] = replace(words[2], bbox=(0.11, 0.1, 0.29, 0.2))
    elif issue == "distant":
        words[2] = replace(words[2], bbox=(0.11, 0.4, 0.29, 0.5))
    elif issue == "mid_line":
        words[1] = replace(words[1], bbox=(0.63, 0.1, 0.71, 0.2))
    elif issue in ("before", "after"):
        i = 0 if issue == "before" else 3
        words[i] = replace(words[i], text="typo")
    sources = None
    if issue == "different_parent":
        sources = [w.SourceRegion(name, 1, refs[0].bbox) for name in ("left", "right")]
        words[1] = replace(words[1], source_region_id="left")
        words[2] = replace(words[2], source_region_id="right")
    pages = set() if issue == "unapproved" else {1}
    base = w.align_words(refs, words, geometry_pages=pages, source_regions=sources)
    assert recover(base, refs, words, pages) == base
