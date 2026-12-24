from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_wraps
from carp.word_joins import align_words


def sample(ordered):
    text = "Sailors—Printers——Farmers——Merchants Wind—Powered."
    box = (0.2, 0.3, 0.48, 0.335)
    regions = [w.ReferenceRegion("r", 1, text, "paragraph", box)]
    anchor = w.NativeWord("a", 1, "Sailors—Printers—Farmers—Merchants", (0.215, 0.3, 0.435, 0.33))
    left = w.NativeWord("l", 1, "Wind—Po-", (0.433, 0.313, 0.48, 0.335))
    right = w.NativeWord("r", 1, "wered.", (0.2, 0.316, 0.234, 0.335))
    if ordered:
        anchor = replace(anchor, text=anchor.text.replace("Printers", "Painters"))
        words = [anchor, replace(left, text="Wind—Po"), right]
        sources = [w.SourceRegion("s", 1, box, f"{anchor.text} Wind—Powered.")]
    else:
        words = [right, anchor, left]
        sources = None
    for i, name in enumerate(("Spring", "Summer", "Winter", "Autumn", "Seasons")):
        box = (0.1, 0.4 + 0.1 * i, 0.3, 0.45 + 0.1 * i)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
    return regions, words, sources


@pytest.mark.parametrize("ordered", [True, False])
def test_terminal_wrap_owns_both_words_in_reading_order(ordered):
    regions, words, sources = sample(ordered)
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources)
    labels = {label.unit_id: label for label in result.labels}
    prior, wrap = result.reference_tokens[:2]
    assert [lab.unit_id for lab in result.labels] == [word.unit_id for word in words]
    assert result.trusted_pages == (1,) and not result.omissions
    assert wrap.unit_id == "l" and wrap.continuation_unit_ids == ("r",)
    assert wrap.wrapped_text == wrap.text == "Wind-Powered."
    for uid in ("l", "r"):
        label = labels[uid]
        assert label.reason == "exact_line_wrap" and label.correctness == 1
        assert label.tokens == (w.TokenAlignment(0, label.tokens[0].text, "equal", "r", 1, 1, wrap.text),)
    assert prior.unit_id == "a"
    if ordered:
        assert prior.operation == "replace"
        assert labels["a"].tokens == (
            w.TokenAlignment(0, "Sailors-Painters-Farmers-Merchants", "replace", "r", 1, 0, prior.text),
        )
        assert labels["a"].correctness == 0
    else:
        assert prior.operation == "equal"
        assert labels["a"].reason == "equivalent_dash" and labels["a"].correctness == 1
    counts = result.accounting
    assert counts["prediction_insert"] == 0
    assert (
        counts["incorrect_units"]
        == counts["prediction_replace"]
        == counts["reference_replace"]
        == int(ordered)
    )
    assert counts["correct_units"] == counts["prediction_equal"] == len(words) - int(ordered)
    assert counts["reference_equal"] == len(result.reference_tokens) - int(ordered)
    assert word_wraps.recover(result, regions, words, {1}, source_regions=sources) == result


def test_native_join_restores_a_displaced_word_with_equivalent_dashes():
    regions, words, sources = sample(True)
    words[0] = replace(words[0], text=words[0].text.replace("Painters", "Printers"))
    words[1] = replace(words[1], text="Wind—Po-")
    sources[0] = replace(sources[0], text=f"{words[0].text} Wind—Powered.")
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert [lab.reason for lab in result.labels[:3]] == [
        "equivalent_dash",
        "exact_line_wrap",
        "exact_line_wrap",
    ]
    assert [t.unit_id for t in result.reference_tokens[:2]] == ["a", "l"]
    assert result.reference_tokens[1].continuation_unit_ids == ("r",)
    assert result.accounting["correct_units"] == result.accounting["prediction_equal"] == len(words)
    assert result.accounting["reference_equal"] == len(result.reference_tokens)
    for key in ("incorrect_units", "prediction_replace", "prediction_insert", "reference_replace"):
        assert result.accounting[key] == 0


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize(
    "variant",
    [
        "unverified",
        "text_layer",
        "alternative",
        "uncertain",
        "table",
        "third_token",
        "extra_word",
        "rival",
        "other_page",
        "missing_box",
        "same_line",
        "short_anchor",
        "away_from_margin",
        "case",
        "punctuation",
        "wrong_anchor",
    ],
)
def test_weak_evidence_does_not_join_a_short_ending(ordered, variant):
    regions, words, sources = sample(ordered)
    a, i, k = (0, 1, 2) if ordered else (1, 2, 0)
    if variant == "alternative":
        regions[0] = replace(regions[0], alternatives=("Other text",))
    elif variant == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif variant == "table":
        regions[0] = replace(regions[0], category="table")
    elif variant == "third_token":
        regions[0] = replace(regions[0], text=regions[0].text + " Next")
    elif variant == "extra_word":
        words.append(replace(words[k], unit_id="extra"))
    elif variant == "rival":
        regions.append(w.ReferenceRegion("other", 1, "Other", bbox=words[k].bbox))
    elif variant == "other_page":
        words[k] = replace(words[k], page=2)
    elif variant == "missing_box":
        words[k] = replace(words[k], bbox=None)
    elif variant == "same_line":
        words[k] = replace(words[k], bbox=(0.2, 0.3, 0.234, 0.319))
    elif variant == "short_anchor":
        words[a] = replace(words[a], bbox=(0.35, 0.3, 0.435, 0.33))
    elif variant == "away_from_margin":
        words[i] = replace(words[i], bbox=(0.433, 0.313, 0.45, 0.335))
    elif variant == "case":
        words[k] = replace(words[k], text="Wered.")
    elif variant == "punctuation":
        words[k] = replace(words[k], text="wered")
    elif variant == "wrong_anchor":
        words[a] = replace(words[a], text="Unrelated")
    result = align_words(
        regions,
        words,
        source_regions=sources,
        geometry_pages=set() if variant == "unverified" else {1},
        header_glyphs={1: [("A", regions[0].bbox, regions[0].bbox)]} if variant == "text_layer" else {},
    )
    assert not any(t.continuation_unit_ids for t in result.reference_tokens)


@pytest.mark.parametrize("mark", ["", "—", "−"])
def test_reordered_fragments_need_a_real_break_hyphen(mark):
    regions, words, _ = sample(False)
    words[2] = replace(words[2], text="Wind—Po" + mark)
    result = align_words(regions, words, geometry_pages={1})
    assert not result.reference_tokens[1].continuation_unit_ids


@pytest.mark.parametrize("variant", ["absent", "no_join", "ambiguous", "clipped"])
def test_displaced_substitution_needs_a_corresponding_native_block(variant):
    regions, words, sources = sample(True)
    if variant == "absent":
        sources = None
    elif variant == "no_join":
        sources[0] = replace(sources[0], text=words[0].text + " Wind—Po wered.")
    elif variant == "ambiguous":
        sources.append(replace(sources[0], region_id="other"))
    elif variant == "clipped":
        sources[0] = replace(sources[0], bbox=(0.2, 0.3, 0.48, 0.328))
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert not result.reference_tokens[1].continuation_unit_ids
