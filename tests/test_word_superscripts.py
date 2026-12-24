from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

TITLE = (0.036, 0.023, 0.968, 0.082)
NUMBER = (0.1985714, 0.0526634, 0.2228571, 0.0799031)
SUFFIX = (0.22, 0.0508475, 0.23, 0.0677966)
DATE = "27.<sup>th</sup>"


def title_case(reference=DATE, pieces=("27.", "th")):
    tail = "1749. on Account of the GENERAL PEACE"
    ref = ReferenceRegion("title", 1, f"April the {reference} {tail}", "Title", TITLE)
    items = [("April", (0.05, 0.052, 0.13, 0.08)), ("the", (0.14, 0.052, 0.19, 0.08))]
    boxes = [NUMBER, SUFFIX] if len(pieces) == 2 else [(NUMBER[0], SUFFIX[1], SUFFIX[2], NUMBER[3])]
    items.extend(zip(pieces, boxes, strict=True))
    items.extend((text, (0.25 + 0.1 * i, 0.052, 0.34 + 0.1 * i, 0.08)) for i, text in enumerate(tail.split()))
    words = [NativeWord(str(i), 1, word, box, "parent") for i, (word, box) in enumerate(items, 16)]
    return ref, words, [SourceRegion("parent", 1, TITLE)]


@pytest.mark.parametrize("geometry", [set(), {1}])
@pytest.mark.parametrize(
    ("reference", "pieces"),
    [
        (DATE, ("27.", "th")),
        (DATE, ("27.th",)),
        ("27<sup>th</sup>", ("27", "th")),
        ("S.<sup>t</sup>", ("S.", "t")),
        ("Oct.<sup>r</sup>", ("Oct.", "r")),
    ],
)
def test_exact_prose_superscript_preserves_each_native_unit(reference, pieces, geometry):
    ref, words, sources = title_case(reference, pieces)
    result = align_words([ref], words, geometry_pages=geometry, source_regions=sources)
    assert result.accounting["correct_units"] == result.accounting["native_units"] == len(words)
    assert result.accounting["reference_equal"] == len(words) - len(pieces) + 1
    assert not result.omissions
    target = result.reference_tokens[2]
    assert target.operation == "equal"
    assert target.superscript_text == "".join(pieces)
    assert target.unit_id == "18"
    assert target.continuation_unit_ids == (("19",) if len(pieces) == 2 else ())
    for i in range(2, 2 + len(pieces)):
        label = result.labels[i]
        assert label.unit_id == words[i].unit_id
        assert label.reason == "exact_superscript" and label.reference_ids == ("title",)
        (token,) = label.tokens
        assert token.operation == "equal" and token.reference_token_index == 2
        assert token.reference_text == target.text


@pytest.mark.parametrize(
    ("reference", "pieces"),
    [
        (DATE, ("27", "th")),
        (DATE, ("27,", "th")),
        (DATE, ("27.", "Th")),
        (DATE, ("27th",)),
        (DATE, ("27.th,",)),
        ("27.^th", ("27.th",)),
        ("x^2", ("x2",)),
        ("x<sup>2</sup>", ("x", "2")),
        ("x<sup>n</sup>", ("xn",)),
        ("x<sub>2</sub>", ("x2",)),
    ],
)
def test_no_punctuation_case_caret_or_math_relaxation(reference, pieces):
    ref, words, sources = title_case(reference, pieces)
    result = align_words([ref], words, geometry_pages={1}, source_regions=sources)
    assert result.reference_tokens[2].operation != "equal"
    assert all(label.reason != "exact_superscript" for label in result.labels)
    assert any(label.correctness == 0 for label in result.labels[2 : 2 + len(pieces)])


@pytest.mark.parametrize("change", ["unowned", "mixed", "intervening", "distant", "page"])
def test_split_ordinal_needs_adjacent_native_evidence_without_verified_geometry(change):
    ref, words, sources = title_case()
    if change == "unowned":
        words = [replace(w, source_region_id=None) for w in words]
        sources = None
    elif change == "mixed":
        sources.append(SourceRegion("next", 1))
        words[3:] = [replace(w, source_region_id="next") for w in words[3:]]
    elif change == "intervening":
        words.insert(3, NativeWord("extra", 1, "extra", source_region_id="parent"))
    elif change == "distant":
        words[3] = replace(words[3], bbox=(0.36, 0.05, 0.37, 0.068))
    elif change == "page":
        sources.append(SourceRegion("parent", 2))
        words[3] = replace(words[3], page=2)
    result = align_words([ref], words, geometry_pages=set(), source_regions=sources)
    assert all(label.reason != "exact_superscript" for label in result.labels)
    assert result.reference_tokens[2].operation != "equal"


def note_case(call):
    region = (0.1, 0.1, 0.9, 0.2)
    note = (0.1, 0.8, 0.9, 0.9)
    refs = [
        ReferenceRegion(
            "body",
            1,
            "Conform dispozițiilor în vigoare (<sup>1</sup>), această decizie se aplică.",
            bbox=region,
        ),
        ReferenceRegion("note", 1, "(<sup>1</sup>) Jurnalul Oficial al Uniunii Europene.", "Footnote", note),
    ]
    words = [
        NativeWord(f"w{i}", 1, text, (0.1 + i * 0.08, 0.12, 0.17 + i * 0.08, 0.16), "body")
        for i, text in enumerate(
            ["Conform", "dispozițiilor", "în", "vigoare", *call, "această", "decizie", "se", "aplică."]
        )
    ]
    words[4] = replace(words[4], bbox=(0.42, 0.12, 0.465, 0.16))
    if len(call) == 2:
        words[5] = replace(words[5], bbox=(0.465, 0.14, 0.475, 0.16))
    words.extend(
        NativeWord(f"note{i}", 1, text, (0.1 + i * 0.1, 0.82, 0.19 + i * 0.1, 0.86), "foot")
        for i, text in enumerate("(1) Jurnalul Oficial al Uniunii Europene.".split())
    )
    return refs, words, [SourceRegion("body", 1, region), SourceRegion("foot", 1, note)]


@pytest.mark.parametrize("call", [("(1),",), ("(1)", ",")])
def test_the_numbered_footnote_label_and_its_call_keep_punctuation(call):
    refs, words, sources = note_case(call)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.accounting["correct_units"] == len(words)
    assert result.accounting["reference_equal"] == len(words) - len(call) + 1
    marker = result.reference_tokens[4]
    assert marker.superscript_text == "(1)," and marker.unit_id == "w4"
    assert marker.continuation_unit_ids == (("w5",) if len(call) == 2 else ())
    for label in result.labels[4 : 4 + len(call)]:
        assert label.reason == "exact_superscript" and label.reference_ids == ("body",)
    note = next(t for t in result.reference_tokens if t.region_id == "note")
    assert note.unit_id == "note0" and note.superscript_text == "(1)"
    assert result.labels[-6].reason == "exact_superscript"


@pytest.mark.parametrize("call", [("(1)",), ("(1);",), ("(2),",), ("1,",)])
def test_note_call_requires_every_visible_character(call):
    refs, words, sources = note_case(call)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.labels[4].correctness == 0
    assert result.reference_tokens[4].operation != "equal"


@pytest.mark.parametrize("change", ["missing", "different_number", "other_page", "not_a_note"])
def test_parenthesized_superscript_requires_its_own_note_on_the_page(change):
    refs, words, sources = note_case(("(1),",))
    if change == "missing":
        refs.pop()
    elif change == "different_number":
        refs[1] = replace(refs[1], text=refs[1].text.replace(">1<", ">2<"))
    elif change == "other_page":
        refs[1] = replace(refs[1], page=2)
    elif change == "not_a_note":
        refs[1] = replace(refs[1], category="Text")
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert result.labels[4].correctness == 0
    assert result.reference_tokens[4].operation != "equal"


def test_shifted_abbreviation_keeps_the_preceding_punctuation_error():
    ref = ReferenceRegion(
        "title", 1, "The general peace concluded at Aix la Chapelle, Oct.<sup>r</sup> 7.", "Title", TITLE
    )
    words = [
        NativeWord(str(i), 1, text, (0.05 + 0.09 * i, 0.055, 0.13 + 0.09 * i, 0.081), "parent")
        for i, text in enumerate("The general peace concluded at Aix la".split())
    ]
    words.extend(
        [
            NativeWord("place", 1, "Chapelle.", (0.7157, 0.0557, 0.78, 0.0817), "parent"),
            NativeWord("month", 1, "Oct.", (0.7829, 0.0557, 0.8076, 0.0817), "parent"),
            NativeWord("suffix", 1, "r", (0.8067, 0.0557, 0.8138, 0.0775), "parent"),
            NativeWord("day", 1, "7.", (0.82, 0.0557, 0.84, 0.0817), "parent"),
        ]
    )
    result = align_words(
        [ref], words, geometry_pages=set(), source_regions=[SourceRegion("parent", 1, TITLE)]
    )
    place, month, suffix, day = result.labels[-4:]
    assert place.correctness == 0
    assert place.tokens[0].operation == "replace" and place.tokens[0].reference_text == "Chapelle,"
    assert result.reference_tokens[-3].unit_id == "place"
    assert month.reason == suffix.reason == "exact_superscript"
    assert month.correctness == suffix.correctness == day.correctness == 1
    target = result.reference_tokens[-2]
    assert target.unit_id == "month" and target.continuation_unit_ids == ("suffix",)
    assert target.superscript_text == "Oct.r"
    assert result.accounting["incorrect_units"] == 1
    assert not result.omissions


def test_another_ordinal_does_not_enable_a_literal_caret():
    ref, words, sources = title_case("27.^th", ("27.th",))
    ref = replace(ref, text=ref.text + " 21<sup>st</sup>.")
    result = align_words([ref], words, geometry_pages={1}, source_regions=sources)
    assert result.labels[2].correctness == 0
    assert result.labels[2].reason != "exact_superscript"


def test_a_malformed_or_missing_number_cannot_gain_credit():
    ref, words, sources = title_case(DATE, ("21.", "th"))
    result = align_words([ref], words, geometry_pages={1}, source_regions=sources)
    assert result.reference_tokens[2].operation != "equal"
    assert all(label.reason != "exact_superscript" for label in result.labels)
