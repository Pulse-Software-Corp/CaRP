from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

PREFIX = "Hotărârea intră în vigoare la data publicării în Jurnalul Oficial al Uniunii "
TAIL = " În scopul de a acorda"


def sample(mark=".", tail=""):
    ref = ReferenceRegion(
        "r", 1, PREFIX.replace("Jurnalul", "*Jurnalul") + "Europene*" + mark + tail, bbox=(0, 0, 1, 1)
    )
    tokens = PREFIX.split() + ["Europene", mark] + tail.split()
    words = [NativeWord(str(i), 1, word, (i / 20, 0.1, (i + 1) / 20, 0.14)) for i, word in enumerate(tokens)]
    words[12] = replace(words[12], bbox=(0.6, 0.1, 0.652, 0.14))
    words[13] = replace(words[13], bbox=(0.651, 0.1, 0.656, 0.14))
    return ref, words


@pytest.mark.parametrize("mark", list(".,;:!?"))
@pytest.mark.parametrize("tail", ["", TAIL])
def test_italic_boundary_either_piece_can_anchor_the_pair(mark, tail):
    ref, words = sample(mark, tail)
    result = align_words([ref], words, geometry_pages=[1])
    assert result.protocol == "pulse_word_alignment_v13"
    assert result.accounting["reference_equal"] == len(words) - 1
    assert result.accounting["correct_units"] == result.accounting["native_units"] == len(words)
    assert not result.omissions
    target = result.reference_tokens[12]
    assert (target.unit_id, target.suffix_unit_id, target.text) == ("12", "13", "Europene" + mark)
    for i in (12, 13):
        label = result.labels[i]
        assert label.reason == "exact_split_punctuation" and label.reference_ids == ("r",)
        assert label.tokens[0].reference_token_index == 12
        assert label.tokens[0].text == words[i].text
        assert label.tokens[0].reference_text == target.text


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "wrong",
        "case",
        "far",
        "line",
        "unknown",
        "cross_page",
        "unverified",
        "intervening",
        "conflict",
        "uncertain",
        "parent",
        "reversed",
    ],
)
def test_reject_unsupported_or_wrong_pairs(change):
    ref, words = sample()
    regions = [ref]
    source = None
    if change == "missing":
        words.pop()
    if change == "wrong":
        words[13] = replace(words[13], text=",")
    if change == "case":
        words[12] = replace(words[12], text="europene")
    if change == "far":
        words[13] = replace(words[13], bbox=(0.8, 0.1, 0.81, 0.14))
    if change == "line":
        words[13] = replace(words[13], bbox=(0.652, 0.16, 0.658, 0.2))
    if change == "unknown":
        words[13] = replace(words[13], bbox=None)
    if change == "cross_page":
        words[13] = replace(words[13], page=2)
    if change == "intervening":
        words.insert(13, NativeWord("x", 1, "different"))
    if change == "conflict":
        regions.append(ReferenceRegion("second", 1, "nearby", bbox=(0.651, 0.1, 0.656, 0.14)))
    if change == "uncertain":
        regions = [replace(ref, uncertain=True)]
    if change == "parent":
        source = [SourceRegion("a", 1), SourceRegion("b", 1)]
        words = [replace(w, source_region_id="a" if i < 13 else "b") for i, w in enumerate(words)]
    if change == "reversed":
        words[12], words[13] = words[13], words[12]
    result = align_words(
        regions, words, geometry_pages=[] if change == "unverified" else [1], source_regions=source
    )
    assert not any(t.suffix_unit_id for t in result.reference_tokens)
    assert all(label.reason != "exact_split_punctuation" for label in result.labels)
    assert any(label.correctness != 1 for label in result.labels[12:])


def test_repeated_mark_and_complete_reading():
    ref, words = sample()
    alt = replace(ref, text=ref.text[:-1] + "!", alternatives=[ref.text])
    result = align_words([alt], words, geometry_pages=[1])
    assert result.selected_readings == ((1, "r", 1),)
    assert result.accounting["reference_equal"] == 13
    duplicate = replace(words[-1], unit_id="extra", bbox=(0.656, 0.1, 0.66, 0.14))
    result = align_words([ref], [*words, duplicate], geometry_pages=[1])
    assert result.labels[-1].correctness == 0
    assert result.accounting["correct_units"] <= len(words)
