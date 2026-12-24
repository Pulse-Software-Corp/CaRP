from __future__ import annotations

import random

import edlib
import pytest

from carp.scoring.pulse import edit_distance
from carp.scoring.pulse.items.text_styles import StyleCount, _compared
from carp.scoring.pulse.matching import search
from carp.scoring.pulse.text.clean import _carried
from carp.scoring.pulse.text.styles import BOLD


@pytest.mark.parametrize("size", [240, 241, 254, 256, 300])
def test_distinct_characters_keep_distinct_search_codes(size: int) -> None:
    text = "".join(chr(0x4E00 + index) for index in range(size))
    coded = search.codes(text)
    assert len(set(coded.values())) == size
    assert not {search.OTHER, search.CLAIMED, search.LEFT_OUT} & set(coded.values())


@pytest.mark.parametrize("size", [250, 300])
def test_unicode_substitution_counts_as_one_edit(size: int) -> None:
    text = "".join(chr(0x4E00 + index) for index in range(size))
    changed = text[:240] + text[0] + text[241:]
    assert search.distance_inside(text, changed) == 1


def test_exact_unicode_copy_beats_an_earlier_substitution() -> None:
    text = "".join(chr(0x4E00 + index) for index in range(300))
    changed = text[:240] + text[0] + text[241:]
    output = changed + " " + text
    assert search.places_inside(text, output, 0) == [(301, 600)]


@pytest.mark.parametrize("mode", ["HW", "SHW", "NW"])
def test_large_alphabet_fallback_preserves_distances_and_location_ties(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit_distance, "ALPHABET_LIMIT", 0)
    rng = random.Random(7183)
    pairs = [("AB", "AXXB"), ("ABC", "XBC"), ("", "AB"), ("AB", ""), ("", "")]
    pairs += [
        (
            "".join(rng.choices("ABCD", k=rng.randrange(1, 20))),
            "".join(rng.choices("ABCD", k=rng.randrange(1, 35))),
        )
        for _ in range(300)
    ]
    for query, target in pairs:
        expected = edlib.align(query, target, mode=mode, task="locations")
        actual = edit_distance.aligned(query, target, mode=mode, task="locations")
        places = tuple((first, last) for first, last in expected["locations"] if first is not None)
        assert actual.edits == expected["editDistance"], (query, target)
        assert actual.locations == places, (query, target)
        assert edit_distance.aligned(query, target, mode=mode).edits == actual.edits


def test_large_alphabet_mask_codes_do_not_match_reference_characters() -> None:
    text = "".join(chr(0x4E00 + index) for index in range(300))
    numbered = search.codes(text)
    query = "".join(numbered[char] for char in text)
    target = query[:254] + search.CLAIMED + query[255:]
    assert edit_distance.aligned(query, target, mode="NW").edits == 1
    target = query[:254] + search.OTHER + query[255:]
    assert edit_distance.aligned(query, target, mode="NW").edits == 1


def test_large_alphabet_highlight_keeps_an_unread_character_unmarked() -> None:
    text = "".join(chr(0x4E00 + index) for index in range(300))
    read = text[:240] + text[241:]
    highlighted = _carried(text, read, [True] * len(read))
    assert highlighted == [True] * 240 + [False] + [True] * 59


def test_large_alphabet_styles_charge_the_missing_character() -> None:
    text = "".join(chr(0x4E00 + index) for index in range(300))
    read = text[:240] + text[241:]
    counts = StyleCount()
    _compared(counts, (text, bytes([BOLD] * 300)), (read, bytes([BOLD] * 299)))
    assert counts.truth[BOLD] == 300
    assert counts.output[BOLD] == 299
    assert counts.both[BOLD] == 299
