from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words


def sample(stem, mark="."):
    box = (0.1, 0.1, 0.9, 0.3)
    text = f"More information at *{stem}*{mark} Next page"
    regions = [ReferenceRegion("r", 1, text, "paragraph", box)]
    sources = [SourceRegion("b", 1, box, text)]
    words = [
        NativeWord(str(i), 1, token, (x, 0.12, right, 0.16), "b")
        for i, (token, x, right) in enumerate(
            (
                ("More", 0.11, 0.15),
                ("information", 0.16, 0.25),
                ("at", 0.26, 0.29),
                (stem, 0.30, 0.64),
                (mark, 0.63, 0.646),
                ("Next", 0.66, 0.71),
                ("page", 0.72, 0.76),
            )
        )
    ]
    for i, name in enumerate(("Hamburg", "Madrid", "Vienna")):
        box = (0.1, 0.4 + 0.1 * i, 0.35, 0.45 + 0.1 * i)
        regions.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box, name))
        sources.append(SourceRegion(name, 1, box, name))
    return regions, words, sources


@pytest.mark.parametrize(
    ("stem", "mark"),
    [
        ("https://example.org", "."),
        ("site.test", ","),
        ("hello9@example.net", "."),
        ("2026", ";"),
        ("résumé", ":"),
    ],
)
def test_mark_can_overlap_the_end_of_an_italic_or_numeric_word(stem, mark):
    refs, words, sources = sample(stem, mark)
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert [label.unit_id for label in result.labels] == [w.unit_id for w in words]
    assert result.accounting["correct_units"] == result.accounting["prediction_equal"] == len(words)
    assert result.accounting["reference_equal"] == len(words) - 1
    assert result.accounting["incorrect_units"] == result.accounting["prediction_insert"] == 0
    joined = result.reference_tokens[3]
    assert (joined.unit_id, joined.suffix_unit_id, joined.text) == ("3", "4", stem + mark)
    for i in (3, 4):
        label = result.labels[i]
        assert label.correctness == 1 and label.reason == "exact_split_punctuation"
        assert label.tokens[0].reference_text == stem + mark


@pytest.mark.parametrize(
    "variant",
    [
        "typo",
        "wrong_mark",
        "omitted_in_reference",
        "already_punctuated",
        "too_far",
        "inside",
        "competing",
        "different_parent",
        "unverified",
        "code",
        "uncertain",
        "table",
        "wrong_line",
        "wrong_case",
    ],
)
def test_detached_mark_never_uses_a_different_spelling_or_region(variant):
    refs, words, sources = sample("contact2@example.net")
    if variant == "typo":
        words[3] = replace(words[3], text="contact3@example.net")
    if variant == "wrong_case":
        words[3] = replace(words[3], text="Contact2@example.net")
    if variant == "wrong_mark":
        words[4] = replace(words[4], text=",")
    if variant == "omitted_in_reference":
        refs[0] = replace(refs[0], text=refs[0].text.replace("*.", "*"))
    if variant == "already_punctuated":
        words[3] = replace(words[3], text=words[3].text + ".")
    if variant == "too_far":
        words[4] = replace(words[4], bbox=(0.68, 0.12, 0.69, 0.16))
    if variant == "inside":
        words[4] = replace(words[4], bbox=(0.62, 0.12, 0.63, 0.16))
    if variant == "wrong_line":
        words[4] = replace(words[4], bbox=(0.63, 0.17, 0.646, 0.21))
    if variant == "competing":
        refs.append(ReferenceRegion("peer", 1, "other", bbox=words[4].bbox))
    if variant == "different_parent":
        sources.append(SourceRegion("peer", 1, words[4].bbox, "."))
        words[4] = replace(words[4], source_region_id="peer")
    if variant == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    if variant in {"code", "table"}:
        refs[0] = replace(refs[0], category=variant)
    result = align_words(
        refs, words, source_regions=sources, geometry_pages=set() if variant == "unverified" else {1}
    )
    assert result.labels[4].reason != "exact_split_punctuation"
    assert all(ref.suffix_unit_id != "4" for ref in result.reference_tokens)


def test_canonical_currency_gap_cannot_lend_a_period_to_a_repeated_number():
    refs, words, sources = sample("42")
    text = "USD $+3 then 42. 42 next"
    refs[0] = replace(refs[0], text=text)
    sources[0] = replace(sources[0], text=text)
    native = ("USD", "$", "+3", "then", "42.", "42", ".", "next")
    group = [
        NativeWord(str(i), 1, token, (0.11 + i * 0.09, 0.12, 0.19 + i * 0.09, 0.16), "b")
        for i, token in enumerate(native)
    ]
    group[6] = replace(group[6], bbox=(0.63, 0.12, 0.646, 0.16))
    result = align_words(refs, group + words[-3:], source_regions=sources, geometry_pages={1})
    assert result.labels[6].correctness == 0
    assert all(ref.suffix_unit_id != "6" for ref in result.reference_tokens)


@pytest.mark.parametrize(
    "variant", ["verified", "unprinted", "wrong_glyph", "wrong_location", "duplicate", "rival"]
)
def test_detached_period_at_the_margin_needs_unique_print_evidence(variant):
    stem = "library2.example"
    refs, words, sources = sample(stem)
    refs[0] = replace(refs[0], category="footnote", bbox=(0.1, 0.1, 0.641, 0.3))
    words[4] = replace(words[4], source_region_id=None)
    sources[0] = replace(sources[0], bbox=(0.1, 0.1, 0.629, 0.3))
    glyphs = []
    for i, letter in enumerate(stem):
        left = 0.30 + 0.33 * i / len(stem)
        box = (left, 0.12, left + 0.33 / len(stem), 0.16)
        glyphs.append((letter, box, box))
    dot = (0.63, 0.12, 0.644, 0.16)
    if variant == "wrong_location":
        dot = (0.63, 0.21, 0.644, 0.25)
    glyphs.append(("!" if variant == "wrong_glyph" else ".", dot, dot))
    if variant == "duplicate":
        glyphs *= 2
    if variant == "rival":
        sources.append(SourceRegion("other", 1, words[4].bbox, "."))
        words[4] = replace(words[4], source_region_id="other")
    result = align_words(
        refs,
        words,
        source_regions=sources,
        geometry_pages={1},
        header_glyphs={1: glyphs} if variant != "unprinted" else None,
    )
    assert result.labels[3].correctness == 1
    assert result.labels[4].correctness == int(variant == "verified")
    assert result.reference_tokens[3].suffix_unit_id == ("4" if variant == "verified" else None)


@pytest.mark.parametrize("stem, suffix", [("(-0,8", "%"), ("+2.9", "%)."), ("-7", "%),"), ("(word)", ".")])
@pytest.mark.parametrize("change", ["", "missing", "changed", "far", "unverified"])
def test_closing_punctuation_requires_the_visible_suffix(stem, suffix, change):
    refs, words, sources = sample(stem, suffix)
    if change == "missing":
        refs[0] = replace(refs[0], text=refs[0].text.replace("*" + suffix, "*"))
    if change == "changed":
        words[4] = replace(words[4], text=suffix + "!")
    if change == "far":
        words[4] = replace(words[4], bbox=(0.685, 0.12, 0.705, 0.16))
    if not change and suffix.startswith("%"):
        words[4] = replace(words[4], bbox=(0.66, 0.12, 0.704, 0.16))
        words[5] = replace(words[5], bbox=(0.71, 0.12, 0.725, 0.16))
    result = align_words(
        refs, words, source_regions=sources, geometry_pages=set() if change == "unverified" else {1}
    )
    assert (result.reference_tokens[3].suffix_unit_id == "4") == (not change)
    if not change:
        assert result.accounting["correct_units"] == len(words)
        assert result.reference_tokens[3].text == stem + suffix


@pytest.mark.parametrize("other", ["+2.9%).", "at +2.9%).", "+2.9%). Next", "at +2.9%). Next"])
def test_a_distant_percentage_cannot_validate_a_conflicting_local_reading(other):
    refs, words, sources = sample("+2.9", "%).")
    sources[0] = replace(sources[0], text=f"More information at +2.9# Next page But also {other}")
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert result.labels[4].correctness == 0
    assert result.reference_tokens[3].suffix_unit_id is None
