from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


def sample(text, native, category="paragraph"):
    regions, words = [], []
    for i, title in enumerate(("Spring", "Winter", "Autumn")):
        box = (0.03, 0.01 + 0.05 * i, 0.30, 0.04 + 0.05 * i)
        regions.append(ReferenceRegion(title, 1, title, bbox=box))
        words.append(NativeWord(title, 1, title, box))
    if category == "table":
        text = f"<table><tr><td>{text}</td></tr></table>"
    regions.append(ReferenceRegion("target", 1, text, category, (0.08, 0.29, 0.9, 0.4)))
    for i, token in enumerate(native.split()):
        x = 0.10 + i * 0.12
        words.append(NativeWord(str(i), 1, token, (x, 0.30, x + 0.11, 0.32)))
    return regions, words


@pytest.mark.parametrize(
    ("text", "native", "category"),
    [
        ("**Name :**", "Name:", "form_field"),
        ("**Tel No. :**", "Tel No.:", "form_field"),
        ("FG :", "FG:", "footnote"),
        ("• Improve", "•Improve", "list_item"),
        ("10 023", "10023", "table"),
        ("2 321,9", "2321,9", "table"),
        ("+ 2.4", "+2.4", "table"),
        ("delta[Da ]", "delta[Da]", "table"),
    ],
)
def test_exact_joins_account_for_both_reference_words(text, native, category):
    regions, words = sample(text, native, category)
    result = align_words(regions, words, geometry_pages={1})
    label = result.labels[-1]
    assert label.reason == "exact_joined_tokens"
    assert label.correctness == 1 and label.token_count == label.matched_tokens == 2
    assert len(result.labels) == len(words) == result.accounting["correct_units"]
    assert not result.omissions
    assert [r.unit_id for r in result.reference_tokens[-2:]] == [words[-1].unit_id] * 2
    assert [r.predicted_token_index for r in result.reference_tokens[-2:]] == [0, 1]
    assert result.accounting["prediction_equal"] == result.accounting["reference_equal"] == len(words) + 1


def test_repeated_abbreviation_requires_distinct_same_cell_context():
    regions, words = sample("<em>8 vo. Black</em></td><td>8 vo. Gilt", "8vo. Black 8vo. Gilt", "table")
    result = align_words(regions, words, geometry_pages={1})
    assert [label.reason for label in result.labels[3::2]] == ["exact_joined_tokens"] * 2
    assert not result.omissions
    repeated = sample("8 vo. Black</td><td>8 vo. Black", "8vo. Black 8vo. Black", "table")
    assert all(label.correctness == 0 for label in align_words(*repeated, geometry_pages={1}).labels[3::2])


@pytest.mark.parametrize(
    ("text", "native", "category"),
    [
        ("<code>Name :</code>", "Name:", "form_field"),
        ("1 234</td><td>1 234", "1234", "table"),
        ("Name\n:", "Name:", "form_field"),
        ("**Name :**", "Name!", "form_field"),
        ("+ 2.4", "+2.5", "table"),
        ("+ </td><td>2.4", "+2.4", "table"),
        ("8 </td><td>vo. Black", "8vo. Black", "table"),
        ("8 vo. Black", "8vo Black", "table"),
        ("2 </td><td>321,9", "2321,9", "table"),
        ("2<br>567", "2567", "table"),
        ("2\n567", "2567", "table"),
        ("01 234", "01234", "table"),
        ("2 1/2", "21/2", "table"),
        ("4 kg. each", "4kg. each", "table"),
        ("2 567", "2567", "paragraph"),
        ("16 kHz", "16kHz", "paragraph"),
        ("Name :", "Name:", "code"),
    ],
)
def test_no_credit_for_unverified_or_changed_text(text, native, category):
    result = align_words(*sample(text, native, category), geometry_pages={1})
    assert result.labels[3].correctness == 0


def test_short_heading_must_cover_word_horizontally_without_a_rival():
    regions, words = sample("Source :", "Source:", "caption")
    regions[-1] = replace(regions[-1], bbox=(0.102, 0.304, 0.22, 0.316))
    assert align_words(regions, words, geometry_pages={1}).labels[-1].correctness == 1
    assert align_words(regions, words).labels[-1].correctness == 0
    other = ReferenceRegion("rival", 1, "other", bbox=words[-1].bbox)
    assert align_words([*regions, other], words, geometry_pages={1}).labels[-1].correctness == 0
    regions[-1] = replace(regions[-1], uncertain=True)
    assert align_words(regions, words, geometry_pages={1}).labels[-1].correctness is None


def test_printed_gap_links_both_references_but_preserves_the_single_native_error():
    regions, words = sample("16 kHz", "16kHz")
    glyphs = []
    for i, c in enumerate("16kHz"):
        x = 0.11 + i * 0.015 + (0.006 if i >= 2 else 0)
        box = (x, 0.30, x + 0.015, 0.32)
        glyphs.append((c, box, box))
    before = align_words(regions, words, geometry_pages={1})
    assert len(before.omissions) == 1
    result = align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs})
    label = result.labels[-1]
    assert label.reason == "joined_word_spacing"
    assert label.correctness == 0 and label.token_count == label.incorrect_tokens == 2
    assert len(result.labels) == len(words) and result.accounting["incorrect_units"] == 1
    assert not result.omissions
    assert [r.operation for r in result.reference_tokens[-2:]] == ["replace", "replace"]
    assert [r.predicted_token_index for r in result.reference_tokens[-2:]] == [0, 1]
    assert result.accounting["prediction_replace"] == result.accounting["reference_replace"] == 2
    assert result.accounting["native_normalized_tokens"] == len(words) + 1
    touching = [
        (c, box, (x, 0.30, x + 0.015, 0.32))
        for i, (c, box, _) in enumerate(glyphs)
        for x in [0.11 + i * 0.015]
    ]
    for broken in (touching, glyphs[:-1], glyphs + glyphs, [("x", None, None)]):
        assert align_words(regions, words, geometry_pages={1}, header_glyphs={1: broken}) == before
