from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import PROTOCOL, align_words

PREFIX = "Read the full report on".split()
SUFFIX = "at the next town meeting".split()
INDEX = len(PREFIX)


def sample(target="north--east", parts=("north—", "east")):
    text = " ".join([*PREFIX, target, *SUFFIX])
    refs = [ReferenceRegion("body", 1, text, bbox=(0, 0.1, 1, 0.2))]
    words = []
    for i, raw in enumerate([*PREFIX, *parts, *SUFFIX]):
        x = 0.03 + i * 0.07
        words.append(NativeWord(f"w{i}", 1, raw, (x, 0.12, x + 0.06, 0.18)))
    for i, name in enumerate(("Spring", "Autumn", "Winter")):
        box = (0.1, 0.5 + i * 0.1, 0.25, 0.55 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words


def unchanged(refs, words, **options):
    before = word_alignment.align_words(refs, words, **options)
    assert align_words(refs, words, **options) == replace(before, protocol=PROTOCOL)


@pytest.mark.parametrize(
    ("target", "native"),
    [
        ("north--east", "north—east"),
        ("north-east", "north——east"),
        ("north——east", "north-east"),
        ("north—east", "north--east"),
        ("chapter--2", "chapter—2"),
        ("chapter--", "chapter—"),
        ("--Winter--Spring", "-Winter—Spring"),
    ],
)
def test_reciprocal_prose_tokens_compare_printed_dashes_without_reassigning_words(target, native):
    refs, words = sample(target, (native,))
    before = word_alignment.align_words(refs, words)
    result = align_words(refs, words)
    old, new = before.labels[INDEX], result.labels[INDEX]
    assert old.correctness == 0 and new.correctness == 1
    assert new.reason == "equivalent_dash"
    assert new.tokens == (replace(old.tokens[0], operation="equal"),)
    assert result.reference_tokens[INDEX] == replace(before.reference_tokens[INDEX], operation="equal")
    assert result.accounting["correct_units"] == len(words)
    assert result.accounting["reference_replace"] == result.accounting["prediction_replace"] == 0


@pytest.mark.parametrize(
    ("target", "parts"),
    [
        ("north--east", ("north—", "east")),
        ("north--east", ("north", "—east")),
        ("north--east", ("north-", "-east")),
        ("north-east.", ("north-", "east.")),
        ("chapter--2", ("chapter——", "2")),
    ],
)
def test_split_separators_keep_both_native_confidences_and_one_reference(target, parts):
    refs, words = sample(target, parts)
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    result = align_words(refs, words, geometry_pages={1})
    assert [w.unit_id for w in result.labels] == [w.unit_id for w in words]
    ref = result.reference_tokens[INDEX]
    assert ref.operation == "equal" and ref.text == target
    assert ref.unit_id == words[INDEX].unit_id and ref.predicted_token_index == 0
    assert ref.continuation_unit_ids == (words[INDEX + 1].unit_id,)
    for i in (INDEX, INDEX + 1):
        label = result.labels[i]
        assert label.reason == "exact_dash_join" and label.correctness == 1
        assert label.status == "predicted" and label.reference_ids == ("body",)
        assert label.matched_tokens == 1 and label.incorrect_tokens == 0
        assert label.tokens == (
            word_alignment.TokenAlignment(
                0, before.labels[i].tokens[0].text, "equal", "body", 1, INDEX, target
            ),
        )
    counts = result.accounting
    assert counts["native_units"] == counts["correct_units"] == counts["prediction_equal"] == len(words)
    assert counts["reference_tokens"] == counts["reference_equal"] == len(words) - 1
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 0
    assert counts["incorrect_units"] == 0 and not result.omissions


def test_imprint_split_across_two_dashes_preserves_all_three_native_units():
    refs, words = sample("ROME.-1901.--Press", ("ROME.—", "1901.—", "Press"))
    result = align_words(refs, words, geometry_pages={1})
    group = result.labels[INDEX : INDEX + 3]
    assert all(a.reason == "exact_dash_join" and a.correctness == 1 for a in group)
    ref = result.reference_tokens[INDEX]
    assert (ref.unit_id, *ref.continuation_unit_ids) == tuple(w.unit_id for w in group)
    assert result.accounting["prediction_equal"] == result.accounting["correct_units"] == len(words)
    assert result.accounting["reference_equal"] == len(words) - 2
    assert not result.accounting["prediction_insert"]
    assert not result.omissions


@pytest.mark.parametrize("middle", ["1901.", "1901.---", "1902.-", "1901-."])
def test_imprint_requires_each_separator_and_the_exact_date(middle):
    refs, words = sample("ROME.-1901.-Press", ("ROME.—", middle, "Press"))
    unchanged(refs, words, geometry_pages={1})


def test_imprint_rejects_split_between_lines_or_competing_regions():
    refs, words = sample("ROME.-1901.-Press", ("ROME.—", "1901.—", "Press"))
    unchanged(refs, words)
    rival = ReferenceRegion("nearby", 1, "another", bbox=words[INDEX].bbox)
    unchanged([*refs, rival], words, geometry_pages={1})
    words[INDEX] = replace(words[INDEX], bbox=(0.03, 0.04, 0.08, 0.08))
    unchanged(refs, words, geometry_pages={1})


def repeated_suffix():
    refs, words = sample("Leaf--note. note.", ("Leaf—", "note.", "note."))
    words[INDEX + 4] = replace(words[INDEX + 4], text="wrong")
    return refs, words


def test_identical_suffix_is_shifted_only_to_an_adjacent_identical_insertion():
    refs, words = repeated_suffix()
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    triple = slice(INDEX, INDEX + 3)
    assert [w.tokens[0].operation for w in before.labels[triple]] == ["replace", "equal", "insert"]
    result = align_words(refs, words, geometry_pages={1})
    left, right, next_word = result.labels[triple]
    assert left.reason == right.reason == "exact_dash_join"
    assert next_word.reason == "all_native_tokens_equal" and next_word.status == "predicted"
    assert next_word.tokens == before.labels[INDEX + 1].tokens
    assert all(w.correctness == 1 for w in result.labels[triple])
    joined, transferred = result.reference_tokens[INDEX : INDEX + 2]
    assert joined.unit_id == left.unit_id and joined.continuation_unit_ids == (right.unit_id,)
    assert transferred == replace(before.reference_tokens[INDEX + 1], unit_id=next_word.unit_id)
    assert result.labels[INDEX + 3 :] == before.labels[INDEX + 3 :]
    assert result.accounting["correct_units"] == len(words) - 1
    assert result.accounting["incorrect_units"] == result.accounting["prediction_replace"] == 1
    assert result.accounting["prediction_insert"] == 0


@pytest.mark.parametrize("change", ["spelling", "different_line", "missing", "rival"])
def test_dont_move_an_existing_match_to_an_unverified_suffix(change):
    refs, words = repeated_suffix()
    i = INDEX + 2
    if change == "spelling":
        words[i] = replace(words[i], text="Note.")
    elif change == "different_line":
        words[i] = replace(words[i], bbox=(0.5, 0.19, 0.56, 0.25))
    elif change == "missing":
        del words[i]
    else:
        refs.append(ReferenceRegion("rival", 1, "extra", bbox=words[i].bbox))
    unchanged(refs, words, geometry_pages={1})


def test_use_the_complete_selected_reading_only():
    refs, words = sample()
    refs[0] = replace(refs[0], text="Unrelated reading for a different meeting", alternatives=(refs[0].text,))
    result = align_words(refs, words, geometry_pages={1})
    assert result.selected_readings == ((1, "body", 1),)
    assert result.labels[INDEX].reason == "exact_dash_join"
    refs[0] = replace(
        refs[0],
        text=refs[0].alternatives[0].replace("north", "south"),
        alternatives=("Unrelated reading about north--east islands",),
    )
    unchanged(refs, words, geometry_pages={1})


@pytest.mark.parametrize(
    ("target", "parts"),
    [
        ("north--east", ("northeast",)),
        ("north--east", ("north", "east")),
        ("northeast", ("north—", "east")),
        ("north--east", ("north---east",)),
        ("north--east", ("north—", "East")),
        ("north--east", ("north—", "east.")),
        ("north--east", ("nort—east",)),
        ("north--east", ("north−east",)),
        ("north--east", ("north—", "eas")),
        ("north--east", ("north—", "east", "east.")),
        ("23--24", ("23—24",)),
        ("23--24", ("23—", "24")),
        ("--verbose", ("-verbose",)),
        ("https://host.test/a--b", ("https://host.test/a-b",)),
        ("https://host.test/a--b", ("https://host.test/a-", "b")),
        ("`north--east`", ("north-east",)),
        ("$north--east$", ("north-east",)),
        ("<code>north--east</code>", ("north-", "east")),
    ],
)
def test_missing_marks_real_spelling_differences_and_literals_stay_visible(target, parts):
    unchanged(*sample(target, parts), geometry_pages={1})


@pytest.mark.parametrize("category", ["Table", "Code", "Math", "Equation"])
def test_literal_regions_do_not_gain_dash_equivalence(category):
    refs, words = sample("north--east", ("north-east",))
    refs[0] = replace(refs[0], category=category)
    unchanged(refs, words, geometry_pages={1})


def test_join_needs_permission_trust_and_unique_source_ownership():
    refs, words = sample()
    unchanged(refs, words)
    unchanged(refs[:1], words[:-3], geometry_pages={1})
    sources = [SourceRegion("left", 1), SourceRegion("right", 1)]
    for i, source in enumerate(sources, INDEX):
        words[i] = replace(words[i], source_region_id=source.region_id)
    unchanged(refs, words, geometry_pages={1}, source_regions=sources)


@pytest.mark.parametrize("problem", ["missing", "far", "backward", "line", "duplicate", "rival"])
def test_join_requires_consecutive_ordered_boxes_in_the_same_region(problem):
    refs, words = sample()
    i = INDEX + 1
    if problem == "missing":
        words[i] = replace(words[i], bbox=None)
    elif problem == "far":
        words[i] = replace(words[i], bbox=(0.72, 0.12, 0.78, 0.18))
    elif problem == "backward":
        words[i] = replace(words[i], bbox=(0.1, 0.12, 0.16, 0.18))
    elif problem == "line":
        words[i] = replace(words[i], bbox=(0.45, 0.18, 0.51, 0.22))
    elif problem == "duplicate":
        words.append(NativeWord("duplicate", 1, "other", words[i].bbox))
    else:
        refs.append(ReferenceRegion("other", 1, "neighbor", bbox=words[i].bbox))
    unchanged(refs, words, geometry_pages={1})
