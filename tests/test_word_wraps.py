from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_wraps import recover


def example(prefix="the", native=("the",), margin=False):
    region = w.ReferenceRegion("r", 1, f"{prefix} preparation, and", "paragraph", (0.1, 0.1, 0.9, 0.4))
    x = 0.78 if margin else 0.5
    words = [
        w.NativeWord(word, 1, word, (x - 0.12 * i, 0.12, x - 0.12 * i + 0.1, 0.19))
        for i, word in zip(range(len(native), 0, -1), native, strict=True)
    ]
    words.extend(
        [
            w.NativeWord("a", 1, "prepa-", (x, 0.135, x + 0.11, 0.16)),
            w.NativeWord("b", 1, "ration,", (0.11, 0.22, 0.25, 0.3)),
            w.NativeWord("c", 1, "and", (0.27, 0.22, 0.33, 0.3)),
        ]
    )
    regions = [region]
    for i, name in enumerate(("Spring", "Summer", "Winter", "Autumn")):
        box = (0.2, 0.5 + i * 0.1, 0.4, 0.55 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
    return regions, words


def glyphs(prefix="the", y=0.22):
    printed = []
    for token, x, top in ((prefix, 0.2, 0.12), ("prepa", 0.5, 0.12), ("ration,", 0.11, y)):
        for i, char in enumerate(token):
            box = (x + 0.02 * i, top, x + 0.02 * (i + 1), top + 0.07)
            printed.append((char, box, box))
    return {1: printed}


@pytest.mark.parametrize(
    ("prefix", "native", "displaced"),
    [
        ("the", ("the",), None),
        ("the final", ("the",), "final"),
        ("the final draft", ("the", "draft"), "final"),
    ],
)
def test_printed_wrap_restores_displaced_insertions(prefix, native, displaced):
    regions, words = example(prefix, native)
    if displaced:
        words[0] = replace(words[0], bbox=(0.11, 0.12, 0.18, 0.19))
        words.append(w.NativeWord("late", 1, displaced, (0.2, 0.12, 0.3, 0.19)))
    page = glyphs(prefix.split()[-1])
    base = w.align_words(regions, words, geometry_pages={1})
    assert base.trusted_pages == (1,)
    assert sum(lab.correctness == 0 for lab in base.labels) >= 2
    result = recover(base, regions, words, {1}, page)
    assert all(lab.correctness == 1 for lab in result.labels)
    link = next(ref for ref in result.reference_tokens if ref.unit_id == "a")
    assert link.wrapped_text == "preparation," and link.continuation_unit_ids == ("b",)
    assert not result.omissions
    counts = result.accounting
    assert counts["prediction_equal"] == counts["correct_units"] == len(words)
    assert counts["reference_equal"] + len(result.omissions) == len(result.reference_tokens)
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 0
    assert recover(result, regions, words, {1}, page) == result


@pytest.mark.parametrize(
    "variant", ["no_pdf", "same_line", "other_phrase", "duplicate", "unapproved", "other_region"]
)
def test_weak_print_evidence_is_insufficient(variant):
    regions, words = example()
    base = w.align_words(regions, words, geometry_pages={1})
    page = glyphs()
    if variant == "no_pdf":
        page = {}
    elif variant == "same_line":
        page = glyphs(y=0.12)
    elif variant == "other_phrase":
        page = glyphs("our")
    elif variant == "duplicate":
        page[1] *= 2
    elif variant == "other_region":
        regions.append(replace(regions[0], region_id="other"))
    assert recover(base, regions, words, set() if variant == "unapproved" else {1}, page) == base


def test_uneven_fragment_heights_require_both_margins_and_agreeing_readings():
    regions, words = example(margin=True)
    base = w.align_words(regions, words, geometry_pages={1})
    assert [lab.correctness for lab in base.labels[1:3]] == [0, 0]
    assert all(lab.correctness == 1 for lab in recover(base, regions, words, {1}).labels)
    regions[0] = replace(regions[0], alternatives=("the preparatory work",))
    assert recover(base, regions, words, {1}) == base


def test_relink_displaced_subscript_without_granting_new_credit():
    regions, words = example("the A_2B_3", ("the", "A2B3"))
    base = w.align_words(regions, words, geometry_pages={1})
    assert base.labels[1].tokens[0].operation == "insert"
    result = recover(base, regions, words, {1}, glyphs("A2B3"))
    assert result.labels[1].tokens == (w.TokenAlignment(0, "A2B3", "replace", "r", 1, 1, "A_2B_3"),)
    assert result.reference_tokens[1].unit_id == "A2B3"
    assert [lab.correctness for lab in result.labels[1:4]] == [0, 1, 1]
    assert result.accounting["prediction_replace"] == result.accounting["reference_replace"] == 1
    assert result.accounting["prediction_insert"] == 0 and not result.omissions


@pytest.mark.parametrize("variant", ["absent", "wrong_row", "duplicate", "different"])
def test_never_displace_a_previous_link_without_a_unique_insertion(variant):
    regions, words = example("the final")
    words[0] = replace(words[0], bbox=(0.11, 0.12, 0.18, 0.19))
    if variant != "absent":
        y = 0.24 if variant == "wrong_row" else 0.12
        text = "formal" if variant == "different" else "final"
        words.append(w.NativeWord("late", 1, text, (0.2, y, 0.3, y + 0.07)))
        if variant == "duplicate":
            words.append(replace(words[-1], unit_id="later"))
    base = w.align_words(regions, words, geometry_pages={1})
    assert recover(base, regions, words, {1}, glyphs("final")) == base


@pytest.mark.parametrize("parent", ["other", "tied", "same"])
def test_displaced_word_must_belong_to_the_wrap_parent(parent):
    regions, words = example("the final")
    words[0] = replace(words[0], bbox=(0.11, 0.12, 0.18, 0.19))
    words.append(w.NativeWord("late", 1, "final", (0.2, 0.12, 0.3, 0.19)))
    base = w.align_words(regions, words, geometry_pages={1})
    sources = [w.SourceRegion("source", 1, regions[0].bbox)]
    parents = list(w._source_assignments(words, sources))
    if parent == "other":
        parents[-1] = replace(parents[-1], source_region_id="other", source_region_index=1)
    if parent == "tied":
        parents[-1] = replace(parents[-1], tied_candidates=2)
    base = replace(base, source_assignments=tuple(parents))
    result = recover(base, regions, words, {1}, glyphs("final"))
    if parent == "same":
        assert result.labels[-1].correctness == 1
    else:
        assert result == base
