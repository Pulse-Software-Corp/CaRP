import pytest

from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_location import ReferenceWord, match_word_locations

LEFT = (0.10, 0.10, 0.30, 0.20)
RIGHT = (0.40, 0.10, 0.60, 0.20)
PAGE = (0.0, 0.0, 1.0, 1.0)
REGION = ReferenceRegion("line", 1, "Baker 13", bbox=PAGE)


def match(words, refs, regions=(REGION,), *, geometry=(1,), annotated=(1,)):
    return match_word_locations(regions, words, refs, geometry_pages=geometry, annotated_pages=annotated)


def reference(text="Baker", box=LEFT, word_id="r", page=1, region_id="line"):
    return ReferenceWord(word_id, region_id, page, text, box)


def test_same_region_word_swap_uses_location_even_if_transcript_contains_both_spellings():
    refs = [reference(), reference("13", RIGHT, "r2")]
    words = [NativeWord("a", 1, "13", LEFT), NativeWord("b", 1, "Baker", RIGHT)]
    results = match(words, refs)
    assert [(results[w.unit_id].correctness, results[w.unit_id].reference_word_id) for w in words] == [
        (0.0, "r"),
        (0.0, "r2"),
    ]
    assert match(list(reversed(words)), list(reversed(refs))) == results


def test_unique_distinct_words_can_agree_after_benchmark_normalization():
    refs = [reference("ofﬁce"), reference("ofﬁce", RIGHT, "r2")]
    words = [NativeWord("a", 1, "office", LEFT), NativeWord("b", 1, "office", RIGHT)]
    results = match(words, refs)
    assert [results[key].correctness for key in ("a", "b")] == [1.0, 1.0]
    assert [results[key].reference_word_id for key in ("a", "b")] == ["r", "r2"]


def test_ambiguity_is_detected_before_spelling_and_counts_all_competitors():
    refs = [reference(), reference("13", RIGHT, "r2")]
    words = [NativeWord("spanning", 1, "Baker", (0.10, 0.10, 0.60, 0.20)), NativeWord("a", 1, "13", RIGHT)]
    results = match(words, refs)
    assert results["spanning"].reason == "ambiguous_reference_words"
    assert results["a"].reason == "multiple_native_claims"
    assert all(r.correctness is None and r.reference_word_id is None for r in results.values())


def test_native_split_and_partial_overlap_remain_unknown():
    pieces = [NativeWord("a", 1, "Ba", (0.10, 0.10, 0.20, 0.20)), NativeWord("b", 1, "ker", LEFT)]
    assert {r.reason for r in match(pieces, [reference()]).values()} == {"multiple_native_claims"}
    assert match(pieces[:1], [reference()])["a"].reason == "partial_word_overlap"
    assert (
        match([NativeWord("a", 1, "Baker", (0.10, 0.10, 0.30, 0.14))], [reference()])["a"].correctness is None
    )


def test_region_only_geometry_and_unverified_pages_cannot_supply_location_labels():
    words = [NativeWord("a", 1, "Baker", LEFT), NativeWord("b", 1, "13"), NativeWord("c", 2, "Baker", LEFT)]
    results = match(words, [])
    assert {key: result.reason for key, result in results.items()} == {
        "a": "no_reference_word_at_location",
        "b": "missing_native_word_box",
        "c": "unannotated_page",
    }
    assert match(words, [reference()], geometry=())["a"].reason == "unverified_page_geometry"
    assert match([NativeWord("x", 1, "Baker", RIGHT)], [reference()])["x"].correctness is None


@pytest.mark.parametrize(
    ("region", "reason"),
    [
        (ReferenceRegion("line", 1, "", bbox=RIGHT), "word_outside_reference_region"),
        (ReferenceRegion("line", 1, "Baker", bbox=PAGE, uncertain=True), "excluded_reference_region"),
        (ReferenceRegion("line", 1, "", category="Picture", bbox=PAGE), "excluded_reference_region"),
    ],
)
def test_parent_scope_and_geometry_are_respected(region, reason):
    outcome = match([NativeWord("a", 1, "Baker", LEFT)], [reference()], [region])["a"]
    assert outcome.correctness is None
    assert outcome.reason == reason


@pytest.mark.parametrize(("predicted", "expected"), [("", "Baker"), ("Baker", "")])
def test_empty_normalized_text_cannot_supply_a_label(predicted, expected):
    result = match([NativeWord("a", 1, predicted, LEFT)], [reference(expected)])["a"]
    assert result.reason == "empty_normalized_word"
    assert result.correctness is None


def test_identifier_scope_and_word_box_validation():
    with pytest.raises(ValueError, match="parent region"):
        match([], [reference(page=2)])
    with pytest.raises(ValueError, match="unique within a page"):
        match([], [reference(), reference()])
    with pytest.raises(ValueError, match="unique within a document"):
        match([NativeWord("a", 1, "", LEFT), NativeWord("a", 2, "")], [])
    with pytest.raises(ValueError, match="subset"):
        match([], [], geometry=(1, 2))
    with pytest.raises(ValueError, match="word box"):
        reference(box=None)
    with pytest.raises(ValueError, match="finite"):
        reference(box=(0, 0, 1, float("nan")))


def test_page_local_reference_ids_can_repeat():
    region2 = ReferenceRegion("line", 2, "other", bbox=PAGE)
    regions = [REGION, region2]
    words = [NativeWord("a", 1, "Baker", LEFT), NativeWord("b", 2, "other", LEFT)]
    results = match(
        words, [reference(), reference("other", page=2)], regions, geometry=(1, 2), annotated=(1, 2)
    )
    assert results["a"].correctness == results["b"].correctness == 1.0


@pytest.mark.parametrize(
    ("category", "region_text", "anchor", "observed", "expected"),
    [
        ("footnote", "<sup>*</sup>Note", "*", "•", 1),
        ("footnote", "<sup>*</sup>Note", "*", "••", 0),
        ("form_field", "☐ Yes", "☐", "()", 1),
        ("Caption", "☐ Note", "☐", "()", 1),
        ("Text", "Yes", "☐", "[]", 0),
        ("code", "[]", "[]", "☐", 0),
        ("form_field", "☐ Yes", "☐", "[x]", 0),
        ("code", "()", "()", "☐", 0),
        ("Text", "f", "f", "ƒ", 0),
    ],
)
def test_location_comparison_applies_only_authorized_equivalences(
    category, region_text, anchor, observed, expected
):
    region = ReferenceRegion("line", 1, region_text, category=category, bbox=PAGE)
    words = [NativeWord("a", 1, observed, LEFT)]
    assert match(words, [reference(anchor)], [region])["a"].correctness == expected


@pytest.mark.parametrize(("checked", "observed"), [("ƒ", "f"), ("f", "ƒ")])
def test_location_florin_requires_its_own_amount_context(checked, observed):
    region = ReferenceRegion("line", 1, checked + " 12.00", bbox=PAGE)
    words = [NativeWord("a", 1, observed, LEFT), NativeWord("b", 1, "12.05", RIGHT)]
    refs = [reference(checked), reference("12.00", RIGHT, "second")]
    result = match(words, refs, [region])
    assert [result[w.unit_id].correctness for w in words] == [1, 0]


@pytest.mark.parametrize("literal", ["()", "[]", "[ ]", "[  ]"])
def test_location_checkbox_equivalence_requires_a_control_at_the_checked_box(literal):
    region = ReferenceRegion("line", 1, f"☐ Yes and literal {literal}", category="form_field", bbox=PAGE)
    refs = [reference("☐"), reference(literal, RIGHT, "r2")]
    words = [NativeWord("a", 1, literal, LEFT), NativeWord("b", 1, "☐", RIGHT)]
    result = match(words, refs, [region])
    assert [result[key].correctness for key in ("a", "b")] == [1, 0]
    assert match([NativeWord("b", 1, literal, RIGHT)], refs, [region])["b"].correctness == 1


@pytest.mark.parametrize("category", ["Code", "math", "equation"])
@pytest.mark.parametrize(("checked", "observed"), [("ƒ", "f"), ("f", "ƒ"), ("ƒ", "ƒ")])
@pytest.mark.parametrize("attached", [False, True])
def test_location_florin_stays_literal_in_protected_regions(category, checked, observed, attached):
    amount = "12.00"
    suffix = amount if attached else ""
    region = ReferenceRegion(
        "line", 1, checked + (amount if attached else " " + amount), category=category, bbox=PAGE
    )
    refs = [reference(checked + suffix)]
    words = [NativeWord("a", 1, observed + suffix, LEFT)]
    if not attached:
        refs.append(reference(amount, RIGHT, "r2"))
        words.append(NativeWord("b", 1, amount, RIGHT))
    assert match(words, refs, [region])["a"].correctness == float(checked == observed)


@pytest.mark.parametrize("pair", ["()", "[]", "(  )"])
@pytest.mark.parametrize("category", ["form_field", "checkbox", "table"])
def test_checked_pairs_use_the_form_control_notation(pair, category):
    parent = ReferenceRegion("line", 1, f"{pair} Agree", category=category, bbox=PAGE)
    for observed in ("☐", "[]", "()"):
        result = match([NativeWord("w", 1, observed, LEFT)], [reference(pair)], [parent])
        assert result["w"].correctness == 1


@pytest.mark.parametrize(
    ("category", "text"),
    [("form_field", "Use `[]` then ()"), ("paragraph", "[] is literal in prose"), ("Code", "[]")],
)
def test_checked_pairs_keep_their_literal_meaning_in_prose_and_code(category, text):
    parent = ReferenceRegion("line", 1, text, category=category, bbox=PAGE)
    result = match([NativeWord("w", 1, "☐", LEFT)], [reference("[]")], [parent])
    assert result["w"].correctness == 0


@pytest.mark.parametrize(
    ("text", "anchor", "expected"),
    [
        ("( ) Agree", "()", 1),
        ("() Agree", "(  )", 1),
        ("[ ] Agree", "[]", 1),
        ("[] Agree", "[ ]", 1),
        ("[ ] Agree", "[  ]", 1),
        ("Use `[ ]` then () Agree", "[ ]", 0),
        ("&#91; &#93; literal [ ] Agree", "[ ]", 0),
        ("Name[ ] then () Agree", "[ ]", 0),
        ("Employee() () Agree", "()", 1),
        ("[ ] Agree []suffix", "[]", 1),
        ("Employee() [] Agree", "()", 0),
        ("&#40;&#41; literal ( ) Agree", "()", 0),
        ("Use `[]` then ( ) Agree", "[]", 0),
        ("Use `[]` then [] Agree", "[]", 0),
        ("Use <code>()</code> then ( ) Agree", "()", 0),
    ],
)
def test_location_checks_standalone_pairs_in_the_parent(text, anchor, expected):
    parent = ReferenceRegion("line", 1, text, category="form_field", bbox=PAGE)
    result = match([NativeWord("w", 1, "☐", LEFT)], [reference(anchor)], [parent])
    assert result["w"].correctness == expected


@pytest.mark.parametrize(
    ("anchor", "observed", "expected"),
    [("( )", "(  )", 1), ("[ ]", "[\t]", 1), ("( )", "()", 0), ("[ ]", "☐", 0), ("[]", "()", 0)],
)
def test_literal_pairs_fold_whitespace_but_keep_token_boundaries(anchor, observed, expected):
    parent = ReferenceRegion("line", 1, anchor, category="Code", bbox=PAGE)
    result = match([NativeWord("w", 1, observed, LEFT)], [reference(anchor)], [parent])
    assert result["w"].correctness == expected
