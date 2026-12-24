from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

PREFIX = "Textul integral se poate consulta la următoarea adresă".split()
URL = ("http://data.europa.eu/eli/", "dec_impl/2023/740/oj")
ATTACHED = (URL[0], URL[1] + ").")
DETACHED = (*URL, ").")
REGION = (0.114, 0.909, 0.886, 0.943)
TWO = [(0.74822, 0.91950, 0.8846, 0.93474), (0.13646, 0.93105, 0.26865, 0.94628)]
THREE = [
    (0.74749, 0.92098, 0.88659, 0.93259),
    (0.13471, 0.93169, 0.26378, 0.94464),
    (0.26253, 0.93169, 0.27068, 0.94375),
]


def sample(pieces=ATTACHED, target=None):
    text = " ".join([*PREFIX, target or "".join(pieces)])
    ref = ReferenceRegion("r", 1, text, category="Footnote", bbox=REGION)
    words = [
        NativeWord(f"before-{i}", 1, token, (0.12 + 0.077 * i, 0.92, 0.19 + 0.077 * i, 0.932))
        for i, token in enumerate(PREFIX)
    ]
    boxes = TWO if len(pieces) == 2 else THREE
    for i, (piece, box) in enumerate(zip(pieces, boxes, strict=True)):
        words.append(NativeWord(f"piece-{i}", 1, piece, box))
    return ref, words


@pytest.mark.parametrize("pieces", [ATTACHED, DETACHED, ("document", "ation"), ("well-", "known")])
def test_one_reference_token_preserves_each_native_label(pieces):
    ref, words = sample(pieces)
    result = align_words([ref], words, geometry_pages={1})
    assert result.protocol == "pulse_word_alignment_v13"
    assert result.accounting["reference_equal"] == result.accounting["reference_tokens"] == len(PREFIX) + 1
    assert result.accounting["correct_units"] == result.accounting["native_units"] == len(words)
    assert not result.omissions
    target = result.reference_tokens[-1]
    assert target.operation == "equal"
    assert target.wrapped_text == "".join(pieces)
    assert target.unit_id == "piece-0"
    assert target.continuation_unit_ids == tuple(w.unit_id for w in words[len(PREFIX) + 1 :])
    for label, word in zip(result.labels[len(PREFIX) :], words[len(PREFIX) :], strict=True):
        assert label.unit_id == word.unit_id
        assert label.reason == "exact_line_wrap"
        assert label.reference_ids == ("r",)
        (token,) = label.tokens
        assert token.operation == "equal"
        assert token.reference_token_index == len(PREFIX)
        assert token.reference_text == target.text


def assert_no_wrap(result):
    assert not any(t.continuation_unit_ids for t in result.reference_tokens)
    assert all(label.reason != "exact_line_wrap" for label in result.labels)
    assert any(label.correctness != 1 for label in result.labels[len(PREFIX) :])


@pytest.mark.parametrize(
    ("pieces", "target"),
    [
        (("document", "asion"), "documentation"),
        (("Document", "ation"), "documentation"),
        (("document-", "ation"), "Documentation"),
        (("document-", "asion"), "documentation"),
        (("document-", "ation"), "documentation."),
        (("document–", "ation"), "documentation"),
        (("document−", "ation"), "documentation"),
        (("document‑", "ation"), "documentation"),
        (("docu--", "ment"), "document"),
        (("x-", "y"), "xy"),
        (("ab-", "cd12"), "abcd12"),
        (("https://example.com/enve-", "lope"), "https://example.com/envelope"),
        (("well", "known"), "well-known"),
        (("123", "456"), "123456"),
        ((URL[0], URL[1] + ")"), "".join(ATTACHED)),
        ((URL[0], URL[1] + "."), "".join(ATTACHED)),
        ((*URL, "),"), "".join(ATTACHED)),
        (("http://data.europa.eu/eli", ATTACHED[1]), "".join(ATTACHED)),
    ],
)
def test_line_wrap_requires_exact_visible_spelling_and_excludes_numbers(pieces, target):
    ref, words = sample(pieces, target)
    assert_no_wrap(align_words([ref], words, geometry_pages={1}))


@pytest.mark.parametrize(
    "change",
    ["same_line", "interior_start", "interior_end", "far", "missing", "page", "intervening", "parents"],
)
def test_line_wrap_needs_adjacent_words_across_the_line_boundary(change):
    ref, words = sample()
    sources = None
    if change == "same_line":
        words[-1] = replace(words[-1], bbox=(0.136, 0.920, 0.269, 0.935))
    elif change == "interior_start":
        words[-1] = replace(words[-1], bbox=(0.410, 0.931, 0.542, 0.946))
    elif change == "interior_end":
        words[-2] = replace(words[-2], bbox=(0.450, 0.919, 0.586, 0.935))
    elif change == "far":
        ref = replace(ref, bbox=(0.114, 0.909, 0.886, 0.999))
        words[-1] = replace(words[-1], bbox=(0.136, 0.982, 0.269, 0.997))
    elif change == "missing":
        words[-1] = replace(words[-1], bbox=None)
    elif change == "page":
        words[-1] = replace(words[-1], page=2)
    elif change == "intervening":
        words.insert(-1, NativeWord("extra", 1, "unexpected"))
    elif change == "parents":
        sources = [SourceRegion("a", 1), SourceRegion("b", 1)]
        words = [replace(w, source_region_id="a") for w in words]
        words[-1] = replace(words[-1], source_region_id="b")
    assert_no_wrap(align_words([ref], words, geometry_pages={1}, source_regions=sources))


def test_third_piece_must_touch_the_continuation():
    ref, words = sample(DETACHED)
    words[-1] = replace(words[-1], bbox=(0.401, 0.932, 0.409, 0.944))
    assert_no_wrap(align_words([ref], words, geometry_pages={1}))


def test_wrap_requires_a_unique_verified_text_region():
    ref, words = sample()
    assert_no_wrap(align_words([ref], words))
    conflict = ReferenceRegion("other", 1, "competing text", bbox=words[-1].bbox)
    table = replace(ref, category="Table", text=f"<table><tr><td>{ref.text}</td></tr></table>")
    for refs in ([replace(ref, bbox=None)], [replace(ref, uncertain=True)], [ref, conflict], [table]):
        assert_no_wrap(align_words(refs, words, geometry_pages={1}))


def test_wrapped_token_counts_towards_one_complete_alternative():
    ref, words = sample(DETACHED)
    alternate = replace(ref, text=ref.text.replace("740", "741"), alternatives=(ref.text,))
    result = align_words([alternate], words, geometry_pages={1})
    assert result.selected_readings == ((1, "r", 1),)
    assert result.reference_tokens[-1].continuation_unit_ids == ("piece-1", "piece-2")
    assert result.accounting["correct_units"] == len(words)


def test_detached_punctuation_can_anchor_a_wrap_followed_by_more_words():
    ref, words = sample(DETACHED)
    tail = "Acesta este disponibil în toate limbile."
    ref = replace(ref, text=f"{ref.text} {tail}")
    words.extend(
        NativeWord(f"after-{i}", 1, token, (0.39 + 0.075 * i, 0.932, 0.46 + 0.075 * i, 0.944))
        for i, token in enumerate(tail.split())
    )
    result = align_words([ref], words, geometry_pages={1})
    target = result.reference_tokens[len(PREFIX)]
    assert target.wrapped_text == "".join(DETACHED)
    assert target.continuation_unit_ids == ("piece-1", "piece-2")
    assert result.accounting["correct_units"] == len(words)
    assert all(label.reason == "exact_line_wrap" for label in result.labels[len(PREFIX) : len(PREFIX) + 3])


@pytest.mark.parametrize(
    ("pieces", "target"),
    [
        (("enve-", "lope"), "envelope"),
        (("document-", "ation"), "documentation"),
        (("Ophi‐", "uchi."), "Ophiuchi."),
        (("enve-", "lope", "."), "envelope."),
    ],
)
def test_line_end_hyphen_can_split_a_reference_word(pieces, target):
    ref, words = sample(pieces, target)
    result = align_words([ref], words, geometry_pages={1})
    assert not result.omissions
    assert result.accounting["correct_units"] == len(words)
    assert result.reference_tokens[-1].wrapped_text == target
    assert result.reference_tokens[-1].continuation_unit_ids == tuple(
        w.unit_id for w in words[-len(pieces) + 1 :]
    )
    assert all(w.reason == "exact_line_wrap" for w in result.labels[-len(pieces) :])
    assert_no_wrap(align_words([ref], words))
    words[len(PREFIX)] = replace(words[len(PREFIX)], bbox=(0.35, 0.919, 0.49, 0.935))
    assert_no_wrap(align_words([ref], words, geometry_pages={1}))


def test_displaced_continuation_needs_unique_placement_and_both_neighboring_matches():
    ref, words = sample(("enve-", "lope"), "envelope")
    ref = replace(ref, text=ref.text + " after")
    words[-3] = replace(words[-3], bbox=(0.666, 0.920, 0.745, 0.932))
    words.append(NativeWord("after", 1, "after", (0.273, 0.931, 0.342, 0.946)))
    words.insert(0, words.pop(-2))
    result = align_words([ref], words, geometry_pages={1})
    assert result.accounting["correct_units"] == len(words)
    target = result.reference_tokens[-2]
    assert target.unit_id == words[-2].unit_id
    assert target.continuation_unit_ids == (words[0].unit_id,)
    assert target.wrapped_text == "envelope"
    assert result.labels[0].reason == result.labels[-2].reason == "exact_line_wrap"

    for changed in (
        [replace(words[0], unit_id="duplicate"), *words],
        [replace(words[0], text="l0pe"), *words[1:]],
        [*words[:-1], replace(words[-1], bbox=(0.299, 0.931, 0.342, 0.946))],
        [*words[:-1], replace(words[-1], text="wrong")],
        [*words[:-3], replace(words[-3], text="wrong"), *words[-2:]],
    ):
        assert_no_wrap(align_words([ref], changed, geometry_pages={1}))
