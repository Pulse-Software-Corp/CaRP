from dataclasses import replace

import pytest

from carp import word_joins
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

PARENT = SourceRegion("line", 1, (0.05, 0.1, 0.95, 0.16))
PREFIX = "By order of the".split()
TAIL = "John Smith and his officers".split()
AT = len(PREFIX)


def sample(spelling, pieces, category="Text"):
    text = " ".join([*PREFIX, spelling, *TAIL])
    ref = ReferenceRegion("prose", 1, text, category=category, bbox=PARENT.bbox)
    boxes = [(0.4, 0.12, 0.51, 0.15), (0.509, 0.109, 0.54, 0.138)]
    if len(pieces) == 1:
        boxes = [(0.4, 0.109, 0.54, 0.15)]
    words = [
        NativeWord(f"before{i}", 1, word, (0.06 + i * 0.08, 0.12, 0.13 + i * 0.08, 0.15), "line")
        for i, word in enumerate(PREFIX)
    ]
    words.extend(
        NativeWord(f"native{i}", 1, word, bbox, "line")
        for i, (word, bbox) in enumerate(zip(pieces, boxes, strict=True))
    )
    words.extend(
        NativeWord(f"after{i}", 1, word, (0.55 + i * 0.08, 0.12, 0.62 + i * 0.08, 0.15), "line")
        for i, word in enumerate(TAIL)
    )
    return ref, words


@pytest.mark.parametrize(("stem", "suffix"), [("Hon.", "ble"), ("L.", "t"), ("Rev.", "d"), ("jun.", "or")])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("geometry", [set(), {1}])
def test_dotted_prose_preserves_the_exact_visible_abbreviation(stem, suffix, split, geometry):
    pieces = (stem, suffix) if split else (stem + suffix,)
    ref, words = sample(f"{stem}<sup>{suffix}</sup>", pieces)
    result = align_words([ref], words, geometry_pages=geometry, source_regions=[PARENT])
    assert result.accounting["correct_units"] == result.accounting["native_units"] == len(words)
    assert result.accounting["reference_equal"] == len(PREFIX) + len(TAIL) + 1
    assert not result.omissions
    target = result.reference_tokens[AT]
    assert target.operation == "equal" and target.unit_id == "native0"
    assert target.superscript_text == stem + suffix
    assert target.continuation_unit_ids == (("native1",) if split else ())
    for i in range(AT, AT + len(pieces)):
        label = result.labels[i]
        assert label.unit_id == words[i].unit_id and label.reason == "exact_superscript"
        assert label.reference_ids == (ref.region_id,)
        (token,) = label.tokens
        assert token.operation == "equal" and token.reference_token_index == AT
        assert token.reference_text == target.text


@pytest.mark.parametrize(
    ("reference", "pieces"),
    [
        ("Hon.<sup>ble</sup>", ("Hon", "ble")),
        ("Hon.<sup>ble</sup>", ("Hon", "ble.")),
        ("Hon.<sup>ble</sup>", ("hon.ble",)),
        ("Hon.<sup>ble</sup>", ("Hon.", "Ble")),
        ("5.<sup>th</sup>", ("5th",)),
        ("5.<sup>th</sup>", ("5", "th")),
        ("5.<sup>th</sup>", ("5", "th.")),
        ("5<sup>th</sup>.", ("5.", "th")),
        ("Hon.^ble", ("Hon.ble",)),
        ("Hon.<sup>Ble</sup>", ("Hon.", "Ble")),
        ("Hon.<sup>able</sup>", ("Hon.", "able")),
        ("Hon<sup>ble</sup>", ("Hon", "ble")),
        ("H2.<sup>ble</sup>", ("H2.", "ble")),
        ("5.<sup>ble</sup>", ("5.", "ble")),
        ("x<sup>n</sup>", ("x", "n")),
        ("x.<sup>2</sup>", ("x.2",)),
    ],
)
def test_visible_punctuation_case_and_mathematical_scripts_stay_significant(reference, pieces):
    ref, words = sample(reference, pieces)
    result = align_words([ref], words, geometry_pages={1}, source_regions=[PARENT])
    assert result.reference_tokens[AT].operation != "equal"
    assert all(label.reason != "exact_superscript" for label in result.labels)
    assert any(label.correctness == 0 for label in result.labels[AT : AT + len(pieces)])


def test_a_correct_suffix_cannot_excuse_the_misspelled_stem():
    ref, words = sample("Esq.<sup>r</sup>", ("Eiq.", "r"))
    result = align_words([ref], words, geometry_pages=set(), source_regions=[PARENT])
    stem = result.labels[AT]
    assert stem.unit_id == "native0" and stem.correctness == 0
    assert stem.tokens[0].text == "Eiq."
    assert result.reference_tokens[AT].operation != "equal"


@pytest.mark.parametrize("category", ["Math", "Equation", "Code"])
def test_prose_rule_does_not_apply_to_identical_notation_in_math_or_code(category):
    ref, words = sample("L.<sup>t</sup>", ("L.", "t"), category)
    result = align_words([ref], words, geometry_pages={1}, source_regions=[PARENT])
    assert result.reference_tokens[AT].operation != "equal"
    assert all(label.reason != "exact_superscript" for label in result.labels)


@pytest.mark.parametrize("change", ["distant", "different_parent", "unowned", "intervening"])
def test_a_split_abbreviation_needs_local_evidence_in_an_unverified_frame(change):
    ref, words = sample("Hon.<sup>ble</sup>", ("Hon.", "ble"))
    sources = [PARENT]
    if change == "distant":
        words[AT + 1] = replace(words[AT + 1], bbox=(0.65, 0.109, 0.68, 0.138))
    elif change == "different_parent":
        sources.append(SourceRegion("second", 1))
        words[AT + 1 :] = [replace(word, source_region_id="second") for word in words[AT + 1 :]]
    elif change == "unowned":
        sources = None
        words = [replace(word, source_region_id=None) for word in words]
    elif change == "intervening":
        words.insert(AT + 1, NativeWord("extra", 1, "extra", source_region_id="line"))
    result = align_words([ref], words, geometry_pages=set(), source_regions=sources)
    assert result.reference_tokens[AT].operation != "equal"
    assert all(label.reason != "exact_superscript" for label in result.labels)


def test_a_large_enclosing_figure_does_not_hide_its_caption():
    caption, words = sample("Chev.<sup>r</sup>", ("Chev.r",), category="Caption")
    figure = ReferenceRegion("art", 1, "", "Figure", (0.01, 0.02, 0.99, 0.9))
    result = align_words([figure, caption], words, geometry_pages={1}, source_regions=[PARENT])
    assert result.labels[AT].reason == "exact_superscript"
    assert result.labels[AT].reference_ids == (caption.region_id,)
    assert result.reference_tokens[AT].superscript_text == "Chev.r"
    assert result.accounting["correct_units"] == len(words)


def test_uncertain_text_overlapping_the_caption_still_blocks_recovery():
    caption, words = sample("Chev.<sup>r</sup>", ("Chev.r",), category="Caption")
    figure = ReferenceRegion("art", 1, "", "Figure", (0.01, 0.02, 0.99, 0.9))
    conflict = ReferenceRegion("conflict", 1, "other", bbox=words[AT].bbox, uncertain=True)
    result = align_words([figure, caption, conflict], words, geometry_pages={1}, source_regions=[PARENT])
    assert result.labels[AT].reason != "exact_superscript" and result.labels[AT].correctness != 1
    assert result.reference_tokens[AT].operation != "equal"


def partial_sample(spelling, stem, suffix):
    region, words = sample(spelling, (stem, suffix))
    words[AT] = replace(words[AT], bbox=(0.395, 0.12, 0.51, 0.15))
    source = " ".join([*PREFIX, f"{stem}<sup>{suffix}</sup>", *TAIL])
    refs = [region]
    for i, name in enumerate(("Summer", "Winter", "Autumn", "Spring", "Seasons")):
        box = (0.05, 0.35 + i * 0.1, 0.35, 0.40 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words, [replace(PARENT, text=source)]


@pytest.mark.parametrize(
    "expected,stem,suffix", [("5.", "5", "th"), ("Esq.", "Eiq.", "r"), ("Hon.", "Hon", "ble")]
)
def test_partial_dotted_superscript_keeps_one_stem_error(expected, stem, suffix):
    refs, words, sources = partial_sample(f"{expected}<sup>{suffix}</sup>", stem, suffix)
    before = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    result = word_joins.align_words(refs, words, geometry_pages={1}, source_regions=sources)
    target = result.reference_tokens[AT]
    assert target.unit_id == "native0" and target.continuation_unit_ids == ("native1",)
    assert target.operation == "replace" and target.text == expected + "^" + suffix
    assert target.superscript_text == stem + suffix
    first, second = result.labels[AT : AT + 2]
    assert (first.reason, first.correctness, first.tokens[0].operation) == ("superscript_error", 0, "replace")
    assert (second.reason, second.correctness, second.tokens[0].operation) == ("superscript_part", 1, "equal")
    for label in (first, second):
        assert label.reference_ids == ("prose",)
        assert label.tokens[0].reference_token_index == AT
        assert label.tokens[0].reference_text == target.text
    assert (
        result.accounting["incorrect_units"]
        == result.accounting["reference_replace"]
        == result.accounting["prediction_replace"]
        == 1
    )
    assert result.accounting["prediction_insert"] == 0
    assert result.accounting["reference_equal"] == before.accounting["reference_equal"]
    assert result.omissions == before.omissions


@pytest.mark.parametrize(
    "issue",
    [
        "plain",
        "literal",
        "parent",
        "repeated",
        "wrong_suffix",
        "two_letters",
        "untrusted",
        "rival",
        "different_line",
        "before",
        "after",
        "alternate",
        "table",
    ],
)
def test_partial_superscript_needs_two_explicit_spans_and_anchors(issue):
    refs, words, sources = partial_sample("Esq.<sup>r</sup>", "Eiq.", "r")
    if issue == "plain":
        sources[0] = replace(sources[0], text=sources[0].text.replace("Eiq.<sup>r</sup>", "Eiq.r"))
    elif issue == "literal":
        refs[0] = replace(refs[0], text=refs[0].text.replace("Esq.<sup>r</sup>", "Esq.^r"))
    elif issue == "parent":
        sources.append(replace(sources[0], region_id="other"))
        words[AT] = replace(words[AT], source_region_id="other")
    elif issue == "repeated":
        sources[0] = replace(sources[0], text=sources[0].text + " Eiq.<sup>r</sup>")
    elif issue == "wrong_suffix":
        refs, words, sources = partial_sample("Esq.<sup>r</sup>", "Eiq.", "t")
    elif issue == "two_letters":
        refs, words, sources = partial_sample("Esq.<sup>r</sup>", "Eik.", "r")
    elif issue == "rival":
        refs.append(ReferenceRegion("rival", 1, "Other", bbox=words[AT + 1].bbox))
    elif issue == "different_line":
        words[AT + 1] = replace(words[AT + 1], bbox=(0.509, 0.20, 0.54, 0.23))
    elif issue in {"before", "after"}:
        i = AT - 1 if issue == "before" else AT + 2
        words[i] = replace(words[i], text="Changed")
    elif issue == "alternate":
        refs[0] = replace(refs[0], alternatives=("Another spelling",))
    elif issue == "table":
        refs[0] = replace(refs[0], category="Table")
    result = word_joins.align_words(
        refs, words, geometry_pages=set() if issue == "untrusted" else {1}, source_regions=sources
    )
    assert all(label.reason not in {"superscript_part", "superscript_error"} for label in result.labels)
