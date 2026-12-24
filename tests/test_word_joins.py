from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, ReferenceTokenAlignment, TokenAlignment
from carp.word_joins import PROTOCOL, align_words

START = "before summer we visited the".split()
END = "near a large quiet forest".split()
INDEX = len(START)
BOX = (0.375, 0.25, 0.6875, 0.375)
REGION = (0, 0, 1, 0.5)


def sample(text="light house", *output):
    refs = [ReferenceRegion("r", 1, " ".join([*START, text, *END]), bbox=REGION)]
    native = output or ("".join(text.split()),)
    words = [NativeWord(s, 1, s) for s in START]
    words.extend(NativeWord(f"w{i}", 1, token, BOX) for i, token in enumerate(native))
    words.extend(NativeWord(s, 1, s) for s in END)
    for i, name in enumerate(("Spring", "Winter", "Autumn")):
        box = (0, 0.6 + i * 0.1, 0.25, 0.65 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words


def unchanged(refs, words):
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    after = align_words(refs, words, geometry_pages={1})
    assert after == replace(before, protocol=PROTOCOL)
    return before


@pytest.mark.parametrize(
    "text",
    ["to day", "cat er pillar", "café\u00a0au\tlait", *(f"cat {mark}" for mark in ".,:;?!")],
)
def test_same_line_join_preserves_native_identity_and_reciprocal_ledger(text):
    refs, words = sample(text)
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    assert before.protocol == "pulse_word_alignment_v13"
    assert before.labels[INDEX].correctness == 0
    result = align_words(refs, words, geometry_pages={1})
    assert result.protocol == PROTOCOL == "pulse_word_alignment_v13_joins_v6"
    assert result.trusted_pages == (1,)
    assert [w.unit_id for w in result.labels] == [w.unit_id for w in words]
    pieces = text.split()
    n = len(pieces)
    assert result.labels[INDEX] == replace(
        before.labels[INDEX],
        correctness=1,
        reason="exact_joined_tokens",
        token_count=n,
        matched_tokens=n,
        incorrect_tokens=0,
        tokens=tuple(TokenAlignment(i, s, "equal", "r", 1, INDEX + i, s) for i, s in enumerate(pieces)),
    )
    assert result.labels[INDEX].reference_ids == ("r",)
    assert result.reference_tokens[INDEX : INDEX + n] == tuple(
        ReferenceTokenAlignment("r", 1, INDEX + i, s, "equal", "w0", i) for i, s in enumerate(pieces)
    )
    assert not result.omissions
    counts = result.accounting
    assert counts["correct_units"] == counts["native_units"] == counts["labeled_units"] == len(words)
    assert counts["native_normalized_tokens"] == counts["reference_tokens"] == len(words) + n - 1
    assert counts["prediction_equal"] == counts["reference_equal"] == counts["reference_tokens"]
    assert counts["incorrect_units"] == counts["prediction_replace"] == 0
    assert counts["reference_replace"] == counts["reference_delete"] == 0


def test_independent_joins_preserve_unrelated_errors_and_omissions():
    refs, words = sample(
        "light house by the hill top of another tower", "lighthouse", "by", "the", "hilltop", "of", "missed"
    )
    result = align_words(refs, words, geometry_pages=[1])
    assert [x.unit_id for x in result.labels if x.reason == "exact_joined_tokens"] == ["w0", "w3"]
    assert [x.unit_id for x in result.labels if x.correctness == 0] == ["w5"]
    assert [x.text for x in result.omissions] == ["tower"]
    counts = result.accounting
    assert counts["correct_units"] == len(words) - 1
    assert counts["incorrect_units"] == counts["prediction_replace"] == counts["reference_replace"] == 1
    assert counts["reference_delete"] == 1
    assert counts["prediction_equal"] == counts["reference_equal"] == len(words) + 1


def test_geometry_must_be_explicitly_permitted_and_independently_verified():
    refs, words = sample()
    before = word_alignment.align_words(refs, words)
    assert align_words(refs, words) == replace(before, protocol=PROTOCOL)
    assert before.labels[INDEX].correctness == 0
    assert unchanged(refs[:1], words[:-3]).trusted_pages == ()
    unchanged([replace(refs[0], bbox=None), *refs[1:]], words)
    words[INDEX] = replace(words[INDEX], bbox=None)
    unchanged(refs, words)


def test_identical_region_ids_on_distinct_pages_respect_geometry_permissions():
    refs, words = sample()
    refs[0] = replace(refs[0], category="Section-header")
    refs = refs + [replace(r, page=2) for r in refs]
    words = [replace(w, page=2, unit_id=f"p2-{w.unit_id}") for w in words] + words
    result = align_words(refs, words, geometry_pages={1})
    assert [x.unit_id for x in result.labels] == [w.unit_id for w in words]
    assert [x.unit_id for x in result.labels if x.reason == "exact_joined_tokens"] == ["w0"]
    assert [x.unit_id for x in result.labels if x.correctness == 0] == ["p2-w0"]
    assert [(x.page, x.text) for x in result.omissions] == [(2, "house")]


def test_coverage_includes_ninety_percent_and_rejects_half_overlap_with_any_rival():
    refs, words = sample()
    refs[0] = replace(refs[0], bbox=(0.40625, 0, 1, 0.5))
    rival = ReferenceRegion("other", 1, "other", bbox=(0.5625, 0, 1, 0.5))
    result = align_words([*refs, rival], words, geometry_pages=[1])
    assert result.labels[INDEX].reason == "exact_joined_tokens"
    unchanged([*refs, replace(rival, bbox=(0.53125, 0, 1, 0.5))], words)
    unchanged([*refs, replace(rival, bbox=None)], words)
    refs[0] = replace(refs[0], bbox=(0.41, 0, 1, 0.5))
    unchanged(refs, words)


def test_attached_mark_can_reach_the_margin_but_cannot_cross_into_another_region():
    refs, words = sample("house .")
    refs[0] = replace(refs[0], bbox=(0, 0, 0.625, 0.5))
    region = ReferenceRegion("other", 1, "other", bbox=(0.65625, 0, 1, 0.5))
    result = align_words([*refs, region], words, geometry_pages=[1])
    assert result.labels[INDEX].reason == "exact_joined_tokens"
    unchanged([*refs, replace(region, bbox=(0.625, 0, 1, 0.5))], words)
    unchanged([replace(refs[0], bbox=(0, 0, 0.62, 0.5)), *refs[1:]], words)
    unchanged(*sample("house .", "house!"))
    unchanged(*sample("house .", "house"))


def _clipped_caption(text="bird ,", start=(0.15, 0.30, 0.24, 0.40)):
    refs, words = sample(text)
    refs[0] = replace(refs[0], category="caption", bbox=(0.20, 0.10, 0.85, 0.40))
    for k, box in enumerate(
        [(0.65, 0.16, 0.81, 0.26), start, (0.26, 0.30, 0.33, 0.40), (0.34, 0.30, 0.39, 0.40)], INDEX - 1
    ):
        words[k] = replace(words[k], bbox=box)
    return refs, words


@pytest.mark.parametrize("start", [(0.15, 0.30, 0.24, 0.40), (0.20, 0.325, 0.24, 0.425)])
def test_caption_line_start_can_clip_a_word_with_an_attached_mark(start):
    refs, words = _clipped_caption(start=start)
    result = align_words(refs, words, geometry_pages={1})
    assert result.labels[INDEX].reason == "exact_joined_tokens"
    assert [r.unit_id for r in result.reference_tokens[INDEX : INDEX + 2]] == ["w0", "w0"]
    assert not result.omissions
    assert result.accounting["correct_units"] == len(words)


@pytest.mark.parametrize(
    "issue", ["letters", "paragraph", "rival", "clipped", "no_break", "wrong_neighbor", "next_row"]
)
def test_clipped_caption_requires_line_break_and_exact_uncontested_neighbors(issue):
    refs, words = _clipped_caption("blue bird" if issue == "letters" else "bird ,")
    if issue == "paragraph":
        refs[0] = replace(refs[0], category="paragraph")
    elif issue == "rival":
        refs.append(ReferenceRegion("other", 1, "other", bbox=(0.10, 0.30, 0.18, 0.40)))
    elif issue == "clipped":
        words[INDEX] = replace(words[INDEX], bbox=(0.15, 0.30, 0.23, 0.40))
    elif issue == "no_break":
        words[INDEX - 1] = replace(words[INDEX - 1], bbox=(0.65, 0.30, 0.81, 0.40))
    elif issue == "wrong_neighbor":
        words[INDEX + 1] = replace(words[INDEX + 1], text="nearly")
    elif issue == "next_row":
        words[INDEX + 2] = replace(words[INDEX + 2], bbox=(0.34, 0.15, 0.39, 0.25))
    before = unchanged(refs, words)
    assert before.trusted_pages == (1,)
    assert before.labels[INDEX].correctness == 0


def test_only_unambiguous_prose_can_supply_a_join():
    refs, words = sample()
    ref = refs[0]
    for other in (
        replace(ref, uncertain=True),
        replace(ref, alternatives=(ref.text.replace("summer", "fall"),)),
        replace(ref, category="Table", text=f"<table><tr><td>{ref.text}</td></tr></table>"),
        replace(ref, category="Formula"),
    ):
        unchanged([other, *refs[1:]], words)


@pytest.mark.parametrize(
    ("text", "native"),
    [
        ("on ly", "only"),
        ("an in to", "aninto"),
        ("sun fl ow er", "sunflower"),
        ("01 234", "01234"),
        ("part 12", "part12"),
        ("hi .", "hi."),
        ("cat %", "cat%"),
        ("! cat", "!cat"),
        ("cat ! !", "cat!!"),
        ("ever green !", "evergreen!"),
        ("light house", "lightHouse"),
        ("light house", "lighthose"),
        ("light **house**", "lighthouse"),
        ("light house", "**lighthouse**"),
        ("light old house", "lighthouse"),
        ("light\nhouse", "lighthouse"),
        ("light house light house", "lighthouse"),
        ("light\nhouse light house", "lighthouse"),
        ('light\nhouse <span title=" light house ">beautiful</span>', "lighthouse"),
        ("door door door", "doordoor"),
    ],
)
def test_rejects_short_nonliteral_or_ambiguous_phrases(text, native):
    before = unchanged(*sample(text, native))
    assert before.trusted_pages == (1,)
    assert before.labels[INDEX].correctness == 0


@pytest.mark.parametrize(
    "native", [("light", "lighthouse"), ("lighthouse", "house"), ("lighthouse", "lighthouse")]
)
def test_join_cannot_reuse_a_claimed_token(native):
    unchanged(*sample("light house", *native))


def test_multiple_tokens_in_one_native_record_are_ineligible():
    before = unchanged(*sample("light house orange", "lighthouse orange"))
    assert before.labels[INDEX].token_count == 2
    assert before.labels[INDEX].incorrect_tokens == 1


def test_partial_native_alignment_must_not_join_across_regions():
    refs, words = sample()
    refs[:1] = [
        ReferenceRegion("r", 1, " ".join([*START, "light"]), bbox=REGION),
        ReferenceRegion("z", 1, " ".join(["house", *END]), bbox=(0.75, 0.25, 0.95, 0.375)),
    ]
    before = unchanged(refs, words)
    assert before.labels[INDEX].reason == "partial_native_token_alignment"


def _number_sample(target, number, name):
    refs, words = sample(target, number, name)
    words[INDEX] = replace(words[INDEX], bbox=(0.40, 0.20, 0.48, 0.24))
    words[INDEX + 1] = replace(words[INDEX + 1], bbox=(0.49, 0.20, 0.56, 0.24))
    return refs, words


@pytest.mark.parametrize("number", ["12200.", "12200,", "12200"])
def test_missing_space_after_integer_comma_keeps_both_native_words(number):
    refs, words = _number_sample("12200,Cascades", number, "Cascades")
    result = align_words(refs, words, geometry_pages={1})
    target = result.reference_tokens[INDEX]
    assert (target.operation, target.unit_id, target.suffix_unit_id) == ("equal", "w0", "w1")
    for i, text in enumerate(("12200", "Cascades"), INDEX):
        label = result.labels[i]
        assert label.reason == "exact_split_punctuation" and label.correctness == 1
        assert label.tokens == (TokenAlignment(0, text, "equal", "r", 1, INDEX, target.text),)
    counts = result.accounting
    assert counts["correct_units"] == counts["prediction_equal"] == len(words)
    assert counts["reference_equal"] == counts["reference_tokens"] == len(words) - 1
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 0


def test_omitted_separator_stays_omitted_across_numeric_and_case_errors():
    refs, words = _number_sample("- 130000. figured", "13000.", "Figured")
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    result = align_words(refs, words, geometry_pages={1})
    assert [r.text for r in result.omissions] == ["-"]
    assert result.accounting == before.accounting
    for i, (actual, expected) in enumerate((("13000", "130000"), ("Figured", "figured")), INDEX):
        label = result.labels[i]
        assert label.reason == "token_edit_error" and label.correctness == 0
        assert label.tokens == (TokenAlignment(0, actual, "replace", "r", 1, i + 1, expected),)
        assert result.reference_tokens[i + 1].unit_id == words[i].unit_id


@pytest.mark.parametrize(
    "target,number,name",
    [
        ("12200,Cascades", "1220.", "Cascades"),
        ("12200,Cascades", "12200.", "cascades"),
        ("12200,Cascades", "-12200.", "Cascades"),
        ("12,200", "12,", "200"),
        ("12.2,Cascades", "12,2", "Cascades"),
        ("12200.Cascades", "12200.", "Cascades"),
        ("- 130000. figured", "13000.", "unrelated"),
        ("- 130000. figured", "76543.", "Figured"),
    ],
)
def test_integer_boundary_keeps_unrelated_edits_and_decimal_separators(target, number, name):
    unchanged(*_number_sample(target, number, name))


@pytest.mark.parametrize("change", ["far", "line", "left", "right", "code", "table", "untrusted"])
def test_integer_boundary_needs_an_anchored_pair_in_trusted_prose(change):
    refs, words = _number_sample("12200,Cascades", "12200.", "Cascades")
    if change == "far":
        words[INDEX + 1] = replace(words[INDEX + 1], bbox=(0.8, 0.2, 0.9, 0.24))
    elif change == "line":
        words[INDEX + 1] = replace(words[INDEX + 1], bbox=(0.49, 0.3, 0.56, 0.34))
    elif change == "left":
        words[INDEX - 1] = replace(words[INDEX - 1], text="our")
    elif change == "right":
        words[INDEX + 2] = replace(words[INDEX + 2], text="by")
    elif change in {"code", "table"}:
        refs[0] = replace(refs[0], category=change)
    elif change == "untrusted":
        refs, words = refs[:-3], words[:-3]
    unchanged(refs, words)


def _unit_amount(target="lb 10650.", prediction="tb.10650.", previous="6"):
    return _number_sample(previous + " " + target, previous, prediction)


def test_unit_error_leaves_the_amount_matched_without_adding_native_words():
    refs, words = _unit_amount()
    result = align_words(refs, words, geometry_pages={1})
    label = result.labels[INDEX + 1]
    assert label.correctness == 0 and label.reason == "token_edit_error"
    assert label.token_count == 2 and label.matched_tokens == label.incorrect_tokens == 1
    assert label.tokens == (
        TokenAlignment(0, "tb.", "replace", "r", 1, INDEX + 1, "lb"),
        TokenAlignment(1, "10650", "equal", "r", 1, INDEX + 2, "10650"),
    )
    for offset in (0, 1):
        ref = result.reference_tokens[INDEX + 1 + offset]
        assert ref.unit_id == label.unit_id and ref.predicted_token_index == offset
    assert not result.omissions
    counts = result.accounting
    assert counts["native_units"] == len(words)
    assert counts["native_normalized_tokens"] == counts["reference_tokens"] == len(words) + 1
    assert counts["prediction_equal"] == counts["reference_equal"] == len(words)
    assert counts["prediction_replace"] == counts["reference_replace"] == counts["incorrect_units"] == 1


def test_exact_unit_and_amount_both_match_when_the_period_is_present():
    refs, words = _unit_amount("oz. 123.", "oz.123.")
    result = align_words(refs, words, geometry_pages={1})
    label = result.labels[INDEX + 1]
    assert label.correctness == 1 and label.reason == "exact_joined_tokens"
    assert [token.text for token in label.tokens] == ["oz.", "123"]
    assert not result.omissions


@pytest.mark.parametrize(
    "target,prediction,previous",
    [
        ("lb 10650.", "tb.1065.", "6"),
        ("lb 10650.", "tb.10,650.", "6"),
        ("lb 10650.", "tb.106.50.", "6"),
        ("lb 10650.", "kg.10650.", "6"),
        ("lb 10650.", "tb10650.", "6"),
        ("lb 10650.", "tb.10650.", "item"),
        ("lb -10650.", "tb.10650.", "6"),
    ],
)
def test_merged_unit_requires_matching_integer_and_quantity_context(target, prediction, previous):
    unchanged(*_unit_amount(target, prediction, previous))


def _bracket_cell(cell, *native):
    refs, words = sample("value", *native)
    refs[0] = replace(refs[0], category="Table", text=f"<table><tr><td>{cell}</td></tr></table>")
    return refs, words[INDEX : INDEX + len(native)] + words[INDEX + len(native) + len(END) :]


@pytest.mark.parametrize("native", [("[", "9.327E-5]"), ("[9.327E-5", "]"), ("[9.327E-5]",)])
def test_brackets_share_a_numeric_token_only_in_the_selected_table_cell(native):
    refs, words = _bracket_cell("Estimate [ 9.327E-5 ]", "Estimate", *native)
    refs[0] = replace(refs[0], text=refs[0].text.replace("Estimate", "Other"), alternatives=(refs[0].text,))
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    result = align_words(refs, words, geometry_pages={1})
    assert before.accounting["incorrect_units"] == 1
    assert result.selected_readings == before.selected_readings == ((1, "r", 1),)
    assert result.accounting["correct_units"] == result.accounting["native_units"] == len(words)
    assert result.accounting["reference_equal"] == result.accounting["prediction_equal"] == 7
    assert not result.omissions
    (joined,) = [label for label in result.labels if label.reason == "exact_joined_tokens"]
    for token in joined.tokens:
        ref = result.reference_tokens[token.reference_token_index]
        assert ref.operation == token.operation == "equal"
        assert ref.unit_id == joined.unit_id
        assert ref.text == token.text


@pytest.mark.parametrize(
    ("cell", "native"),
    [
        ("[ 9.327E-5 ]", ("[", "9.327E-6]")),
        ("[ 9.327E-5 ]", ("[", "9.327e-5]")),
        ("[ 9.327E-5 ]", ("[", "9.327E-5")),
        ("[ 9.327E-5 ]", ("[", "9.327E-5)")),
        ("[ 9.327E-5</td><td>]", ("[", "9.327E-5]")),
        ("[ 9.327, ]", ("[", "9.327]")),
        ("[ 12 34 ]", ("[", "1234]")),
        ("[ 12 ]</td><td>[ 12 ]", ("[", "12]")),
    ],
)
def test_bracket_join_requires_exact_unclaimed_parts_in_one_cell(cell, native):
    unchanged(*_bracket_cell(cell, *native))


def test_a_duplicate_bracket_still_counts_as_an_extra_word():
    refs, words = _bracket_cell("[ 9.327E-5 ]", "[", "9.327E-5]", "]")
    result = align_words(refs, words, geometry_pages={1})
    assert [label.correctness for label in result.labels[:3]] == [1, 1, 0]
    assert result.reference_tokens[2].unit_id == words[1].unit_id
    assert result.labels[2].tokens == (TokenAlignment(0, "]", "insert"),)
    assert result.accounting["incorrect_units"] == 1
    assert not result.omissions


def test_terminal_mark_in_footnote_and_bracket_in_prose():
    refs, words = sample("estimate :")
    refs[0] = replace(refs[0], category="footnote")
    assert align_words(refs, words, geometry_pages={1}).labels[INDEX].reason == "exact_joined_tokens"
    refs, words = sample("0 ]")
    words[INDEX] = replace(words[INDEX], bbox=(0.4, 0.35, 0.5, 0.54))
    assert align_words(refs, words, geometry_pages={1}).labels[INDEX].reason == "exact_joined_tokens"
    unchanged(*sample("0 ]", "0)"))
