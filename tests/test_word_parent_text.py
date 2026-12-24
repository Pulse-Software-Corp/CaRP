from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

WHOLE = (0, 0, 20, 10)
SMALL = (0, 0, 10, 5)
STABLE = (1, 1, 3, 4)
EDGE = (7, 1, 11, 4)


def blocks(large="", small="*price 4 Shillings.*"):
    return [SourceRegion("large", 1, WHOLE, large), SourceRegion("small", 1, SMALL, small)]


def run(*, sources=None, words=None, reference="price 4 Shillings."):
    if words is None:
        words = [
            NativeWord("word", 1, "price", STABLE),
            NativeWord("amount", 1, "4", (4, 1, 6, 4)),
            NativeWord("currency", 1, "Shillings.", EDGE),
        ]
    return align_words(
        [ReferenceRegion("a", 1, reference)],
        words,
        source_regions=blocks() if sources is None else sources,
        geometry_pages=set(),
    )


def test_text_and_adjacent_native_token_confirm_partial_overlap():
    result = run()
    assert [label.correctness for label in result.labels] == [1, 1, 1]
    assert [a.source_region_id for a in result.source_assignments] == ["small", "small", "small"]
    a = result.source_assignments[-1]
    assert a.reason == "provider_text"
    assert a.overlap_fraction == 0.75
    assert a.candidate_count == 2
    assert a.tied_candidates == 1
    assert result.accounting["source_text_units"] == 1
    assert result.accounting["source_geometry_units"] == 2
    assert result.accounting["source_assigned_units"] == 3
    disagree = run(reference="price 4 shilling.")
    assert result.source_assignments == disagree.source_assignments
    assert disagree.labels[-1].correctness == 0


def test_next_native_word_also_supports_a_move():
    words = [NativeWord("a", 1, "Sculp.", EDGE), NativeWord("b", 1, "LONDINI.", STABLE)]
    result = run(words=words, sources=blocks("", "*Sculp. LONDINI.*"))
    assert result.source_assignments[0].reason == "provider_text"


def test_without_source_text_the_old_assignment_and_accounting_are_preserved():
    result = run(sources=blocks(None, None))
    assert result.source_assignments[-1].reason == "provider_geometry"
    assert result.source_assignments[-1].source_region_id == "large"
    assert "source_text_units" not in result.accounting


@pytest.mark.parametrize(
    "large,small",
    [
        (None, "price 4 Shillings."),
        ("", None),
        ("Shillings.", "price 4 Shillings."),
        ("", "price 4 Shillings. Shillings."),
        ("", "price 4 shillings."),
        ("", "price 4 Shillings"),
        ("", "price 4 notShillings."),
        ("", "price Shillings. 4"),
        ("", "price 4 new Shillings."),
    ],
)
def test_missing_ambiguous_or_nonmatching_text_retains_geometry(large, small):
    result = run(sources=blocks(large, small))
    assert result.source_assignments[-1].source_region_id == "large"
    assert result.source_assignments[-1].reason == "provider_geometry"


def test_optional_source_text_is_typed():
    with pytest.raises(ValueError, match="text"):
        SourceRegion("r", 1, WHOLE, text=0)


def test_never_replace_explicit_parents_or_invent_geometric_candidates():
    words = [
        NativeWord("a", 1, "4", STABLE),
        NativeWord("b", 1, "Shillings.", EDGE, "large"),
    ]
    for word, reason in (
        (words[-1], "native_parent"),
        (replace(words[-1], source_region_id=None, bbox=(9, 1, 12, 4)), "provider_geometry"),
        (NativeWord("b", 1, "Shillings."), "missing_native_geometry"),
    ):
        r = run(words=[words[0], word])
        assert r.source_assignments[-1].reason == reason


def test_same_id_on_another_page_is_not_a_neighbor():
    words = [NativeWord("a", 2, "4", STABLE), NativeWord("b", 1, "Shillings.", EDGE)]
    result = run(words=words, sources=blocks() + [SourceRegion("small", 2, SMALL, "4")])
    assert result.source_assignments[-1].source_region_id == "large"


def test_no_partial_repair_of_two_displaced_words():
    words = [
        NativeWord("a", 1, "price", STABLE),
        NativeWord("b", 1, "4", EDGE),
        NativeWord("c", 1, "Shillings.", EDGE),
    ]
    result = run(words=words)
    assert [a.reason for a in result.source_assignments] == [
        "provider_geometry",
        "provider_geometry",
        "provider_geometry",
    ]


def test_complete_middle_repair_but_no_move_when_provider_phrase_is_incomplete():
    words = [
        NativeWord("a", 1, "G.", STABLE),
        NativeWord("b", 1, "Vertue", STABLE),
        NativeWord("c", 1, "Sculp.", EDGE),
        NativeWord("d", 1, "LONDINI.", STABLE),
    ]
    sources = blocks("", "*G. Vertue Sculp. LONDINI.*")
    assert run(words=words, sources=sources).source_assignments[2].reason == "provider_text"
    assert run(words=words[1:], sources=sources).accounting["source_text_units"] == 0
    assert run(words=words[:-1], sources=sources).accounting["source_text_units"] == 0


def test_repeated_predictions_cannot_both_move_to_one_occurrence():
    words = [
        NativeWord("a", 1, "4", STABLE),
        NativeWord("b", 1, "Shillings.", EDGE),
        NativeWord("c", 1, "Shillings.", EDGE),
        NativeWord("d", 1, "due", STABLE),
    ]
    sources = blocks("", "4 Shillings. due")
    assert run(words=words, sources=sources).accounting["source_text_units"] == 0
    words[2] = replace(words[2], source_region_id="small")
    assert run(words=words, sources=sources).accounting["source_text_units"] == 0


def test_do_not_reorder_words_that_share_a_provider_parent():
    words = [
        NativeWord("a", 1, "Amount", STABLE),
        NativeWord("b", 1, "paid", EDGE),
        NativeWord("c", 1, "total", EDGE),
    ]
    assert run(words=words, sources=blocks("", "Amount paid")).accounting["source_text_units"] == 0


def test_complete_repairs_from_a_single_image_can_preserve_order_together():
    words = [
        NativeWord("a", 1, "First", STABLE),
        NativeWord("b", 1, "caption", EDGE),
        NativeWord("c", 1, "Second", (1, 6, 3, 9)),
        NativeWord("d", 1, "label", (7, 6, 11, 9)),
    ]
    sources = blocks("", "First caption") + [SourceRegion("bottom", 1, (0, 5, 10, 10), "Second label")]
    assert run(words=words, sources=sources).accounting["source_text_units"] == 2
    sources[1], sources[2] = sources[2], sources[1]
    assert run(words=words, sources=sources).accounting["source_text_units"] == 0
