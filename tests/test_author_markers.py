from dataclasses import replace

import pytest

from carp import author_markers, word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words

TEXT = "Ada Finch<sup>1,2*</sup>, and Sam Lee<sup>1**</sup>"
BOX = (0.05, 0.1, 0.97, 0.2)


def sample(pieces=("Finch", "1,2*", ","), last=("Lee", "1**")):
    refs = [ReferenceRegion("r", 1, TEXT, "paragraph", BOX)]
    words = []
    for i, text in enumerate(("Ada", *pieces, "and", "Sam", *last)):
        top = 0.11 if text[0].isdigit() else 0.13
        words.append(NativeWord(str(i), 1, text, (0.08 + i * 0.1, top, 0.17 + i * 0.1, 0.19), "a"))
    for i, name in enumerate(("Summer", "Autumn", "Winter", "Spring", "Seasons")):
        box = (0.05, 0.35 + i * 0.1, 0.35, 0.4 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words, [SourceRegion("a", 1, BOX, TEXT)]


@pytest.mark.parametrize(
    "pieces", [("Finch", "1,2*", ","), ("Finch1,2*", ","), ("Finch", "1,2*,"), ("Finch1,2∗,",)]
)
def test_identical_author_marks_keep_all_native_links(pieces):
    refs, words, sources = sample(pieces)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert all(label.correctness == 1 for label in result.labels)
    first, last = result.reference_tokens[1], result.reference_tokens[4]
    assert first.superscript_text == "Finch1,2*,"
    assert first.continuation_unit_ids == tuple(w.unit_id for w in words[2 : 1 + len(pieces)])
    assert last.superscript_text == "Lee1**"
    assert last.continuation_unit_ids == (words[-6].unit_id,)
    for i in range(1, 1 + len(pieces)):
        assert result.labels[i].unit_id == words[i].unit_id
        assert result.labels[i].reason == "exact_superscript"
        assert result.labels[i].tokens[0].reference_token_index == 1
    assert result.accounting["correct_units"] == result.accounting["prediction_equal"] == len(words)
    assert result.accounting["reference_equal"] == len(refs) + 4
    assert result.accounting["prediction_insert"] == result.accounting["reference_replace"] == 0
    assert author_markers.recover(result, refs, words, {1}) == result


@pytest.mark.parametrize(
    "pieces",
    [
        ("Finch", "1,2", ","),
        ("Finch", "1,2*"),
        ("Finch", "1,3*", ","),
        ("Finch", "l,2*", ","),
        ("Finch", "1,2**", ","),
        ("Flnch1,2*,",),
        ("Finch1,2*;",),
    ],
)
def test_star_comma_number_and_spelling_are_significant(pieces):
    refs, words, sources = sample(pieces)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.reference_tokens[1].superscript_text is None
    assert result.accounting["incorrect_units"] >= 1


@pytest.mark.parametrize(
    "issue", ["other_parent", "other_row", "no_box", "uncertain", "alternate", "table", "unverified"]
)
def test_author_splits_require_a_single_local_reading(issue):
    refs, words, sources = sample()
    if issue == "other_parent":
        sources.append(replace(sources[0], region_id="b"))
        words[2] = replace(words[2], source_region_id="b")
    elif issue == "other_row":
        words[2] = replace(words[2], bbox=(0.28, 0.32, 0.37, 0.41))
    elif issue == "no_box":
        words[2] = replace(words[2], bbox=None)
    elif issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "alternate":
        refs[0] = replace(refs[0], alternatives=("Another author",))
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    pages = set() if issue == "unverified" else {1}
    before = word_alignment.align_words(refs, words, source_regions=sources, geometry_pages=pages)
    after = author_markers.recover(before, refs, words, pages)
    assert after.labels[1:4] == before.labels[1:4]


@pytest.mark.parametrize(
    "text",
    [
        "Ada Finch^1,2*, and Sam Lee^1**",
        "Ada Finch<sup>1</sup> and a literal Lee^1",
        "Total km<sup>2</sup>, and Area cm<sup>2</sup>",
        "Measure NO<sup>2</sup>, and Mass CO<sup>2</sup>",
        "Data from x<sup>2</sup> and y<sup>2</sup>",
    ],
)
def test_no_generic_caret_or_exponent_normalization(text):
    assert not author_markers._byline(ReferenceRegion("r", 1, text, "paragraph", BOX))


def affiliations(surname=("Finch", "a,b"), letters=("a", "b")):
    byline = "**Ada Finch**<sup>a,b</sup> **on behalf of Horizon**"
    lines = [
        (byline, ("Ada", *surname, "on", "behalf", "of", "Horizon")),
        ("<sup>a</sup> North Institute of Biology", (letters[0], "North", "Institute", "of", "Biology")),
        ("<sup>b</sup> South Institute of Physics", (letters[1], "South", "Institute", "of", "Physics")),
    ]
    refs, words, sources = [], [], []
    for j, (raw, pieces) in enumerate(lines):
        key = f"r{j}"
        y = 0.10 + 0.10 * j
        row = (0.05, y, 0.90, y + 0.08)
        refs.append(ReferenceRegion(key, 1, raw, "paragraph", row))
        sources.append(SourceRegion(key, 1, row, raw))
        for i, text in enumerate(pieces):
            x = i * 0.11 + (0 if j else 0.08)
            box = (x, y + 0.005, x + 0.10, y + 0.075)
            if j and not i:
                box = (0.04, y - 0.024, 0.08, y + 0.036)
            if not j and i == 2 and len(surname) == 2:
                box = (x, y, x + 0.06, y + 0.045)
            words.append(NativeWord(f"{key}-{i}", 1, text, box, key))
    return refs, words, sources


@pytest.mark.parametrize(
    "surname,letters",
    [
        (("Finch", "a,b"), ("a", "b")),
        (("Fincha,b",), ("a", "b")),
        (("Finchᵃ,ᵇ",), ("ᵃ", "ᵇ")),
    ],
)
def test_lettered_byline_uses_the_marked_affiliations(surname, letters):
    refs, words, sources = affiliations(surname, letters)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert all(label.correctness == 1 for label in result.labels)
    name = result.reference_tokens[1]
    assert name.text == "Finch^a,b" and name.superscript_text == "Fincha,b"
    assert name.continuation_unit_ids == tuple(w.unit_id for w in words[2 : 1 + len(surname)])
    assert [r.superscript_text for r in result.reference_tokens if r.superscript_text] == [
        "Fincha,b",
        "a",
        "b",
    ]
    assert result.accounting["correct_units"] == result.accounting["prediction_equal"] == len(words)
    assert result.accounting["reference_equal"] == len(result.reference_tokens)
    assert result.accounting["prediction_insert"] == result.accounting["reference_replace"] == 0
    assert author_markers.recover(result, refs, words, {1}) == result


@pytest.mark.parametrize(
    "surname",
    [
        ("Finch", "b,a"),
        ("Finch", "ab"),
        ("Finch", "a,B"),
        ("Finch", "a,c"),
        ("Finch", "a,b*"),
        ("Fincha,b,",),
        ("Fᶦnchᵃ,ᵇ",),
        ("Flnch", "a,b"),
    ],
)
def test_lettered_byline_preserves_spelling_and_marker_order(surname):
    refs, words, sources = affiliations(surname)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.reference_tokens[1].superscript_text is None
    assert result.accounting["incorrect_units"] >= 1


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "literal",
        "duplicate",
        "alternative",
        "distant",
        "other_column",
        "untrusted",
        "formula",
        "stars",
    ],
)
def test_lettered_byline_requires_corroboration(issue):
    refs, words, sources = affiliations()
    if issue == "missing":
        refs.pop()
    elif issue == "literal":
        refs[0] = replace(refs[0], text=refs[0].text.replace("<sup>a,b</sup>", "^a,b"))
    elif issue == "stars":
        refs[0] = replace(refs[0], text="Ada Finch<sup>a,b</sup>** on behalf of Horizon**")
    elif issue == "duplicate":
        refs[2] = replace(refs[2], text=refs[2].text.replace("<sup>b</sup>", "<sup>a</sup>"))
    elif issue == "alternative":
        refs[1] = replace(refs[1], alternatives=("Another reading",))
    elif issue == "distant":
        refs[2] = replace(refs[2], bbox=(0.05, 0.8, 0.9, 0.88))
    elif issue == "other_column":
        refs[2] = replace(refs[2], bbox=(0.92, 0.30, 0.98, 0.38))
    elif issue == "formula":
        refs[0] = replace(refs[0], category="formula")
    pages = set() if issue == "untrusted" else {1}
    before = word_alignment.align_words(refs, words, source_regions=sources, geometry_pages=pages)
    assert author_markers.recover(before, refs, words, pages) == before


@pytest.mark.parametrize("issue", ["letter", "parent", "ambiguous", "neighbor", "baseline", "distant"])
def test_leading_letter_needs_an_exact_raised_local_marker(issue):
    refs, words, sources = affiliations()
    i = 7
    if issue == "letter":
        words[i] = replace(words[i], text="c")
    elif issue == "parent":
        words[i] = replace(words[i], source_region_id="r0")
    elif issue == "ambiguous":
        refs.append(ReferenceRegion("other", 1, "Extra", bbox=words[i].bbox))
    elif issue == "neighbor":
        words[i + 1] = replace(words[i + 1], text="Nortt")
    elif issue == "baseline":
        words[i] = replace(words[i], bbox=(0.052, 0.21, 0.080, 0.276))
    elif issue == "distant":
        words[i + 1] = replace(words[i + 1], bbox=(0.30, 0.21, 0.40, 0.275))
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert result.labels[i].reason != "exact_superscript"


def test_detached_byline_letters_need_a_raised_marker():
    refs, words, sources = affiliations()
    words[2] = replace(words[2], bbox=(0.30, 0.105, 0.36, 0.175))
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert result.reference_tokens[1].superscript_text is None
