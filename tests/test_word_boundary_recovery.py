from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, TokenAlignment
from carp.word_joins import PROTOCOL, align_words


def table_edge():
    table = (
        "<table><tr><td>Reference number</td><td>Width by height</td></tr>"
        "<tr><td>Blue frame</td><td>36 by 7</td></tr></table>"
    )
    tail = "The next chapter is about leaves"
    refs = [ReferenceRegion("tab", 1, table, "table"), ReferenceRegion("after", 1, tail)]
    sources = [
        SourceRegion("sheet", 1, (0.06, 0.06, 0.81, 0.30), text=table),
        SourceRegion("body", 1, (0.06, 0.50, 0.96, 0.56), text=tail),
    ]
    words = [
        NativeWord(f"a{i}", 1, text, (0.08 + i * 0.1, 0.09, 0.15 + i * 0.1, 0.13))
        for i, text in enumerate("Reference number Width by height".split())
    ]
    words.extend(
        [
            NativeWord("blue", 1, "Blue", (0.38, 0.21, 0.46, 0.25)),
            NativeWord("frame", 1, "frame", (0.48, 0.21, 0.56, 0.25)),
            NativeWord("width", 1, "36", (0.58, 0.21, 0.66, 0.25)),
            NativeWord("by", 1, "by", (0.71, 0.21, 0.77, 0.25)),
            NativeWord("height", 1, "7", (0.79, 0.21, 0.84, 0.25)),
        ]
    )
    words.extend(
        NativeWord(f"b{i}", 1, text, (0.10 + i * 0.1, 0.51, 0.19 + i * 0.1, 0.55))
        for i, text in enumerate(tail.split())
    )
    return refs, words, sources


def punctuation():
    text = "the small oak Frame, made from wood"
    refs = [ReferenceRegion("description", 1, text, "paragraph")]
    sources = [SourceRegion("body", 1, (0.06, 0.08, 0.96, 0.16), text=text)]
    words = [
        NativeWord(f"p{i}", 1, token, (0.08 + i * 0.1, 0.10, 0.16 + i * 0.1, 0.14))
        for i, token in enumerate("the small oak Frame , made from wood".split())
    ]
    words[4] = replace(words[4], bbox=(0.46, 0.10, 0.47, 0.14))
    return refs, words, sources


def compare(refs, words, sources):
    options = dict(geometry_pages=set(), source_regions=sources)
    before = word_alignment.align_words(refs, words, **options)
    after = align_words(refs, words, **options)
    assert not before.trusted_pages and not after.trusted_pages
    assert [w.unit_id for w in words] == [label.unit_id for label in after.labels]
    return before, after


def check_counts(result, native, reference):
    counts = result.accounting
    assert counts["native_units"] == counts["labeled_units"] == counts["correct_units"] == native
    assert counts["native_normalized_tokens"] == counts["prediction_equal"] == native
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["incorrect_units"] == 0
    assert counts["reference_tokens"] == counts["reference_equal"] == reference
    assert counts["reference_delete"] == counts["reference_replace"] == 0
    assert not result.omissions


@pytest.mark.parametrize("alternative", [False, True])
def test_unassigned_final_table_digit_recovers_its_unique_omission(alternative):
    refs, words, sources = table_edge()
    if alternative:
        refs[0] = replace(refs[0], alternatives=(refs[0].text.replace("Blue", "Green"),))
    before, after = compare(refs, words, sources)
    assert before.source_assignments[9].source_region_id is None
    assert before.labels[9].tokens[0].operation == "insert"
    assert before.omissions == (before.reference_tokens[9],)
    assert before.selected_readings == after.selected_readings
    assert before.labels[:9] + before.labels[10:] == after.labels[:9] + after.labels[10:]
    assert before.reference_tokens[:9] + before.reference_tokens[10:] == (
        after.reference_tokens[:9] + after.reference_tokens[10:]
    )
    digit = after.labels[9]
    assert digit.reason == "all_native_tokens_equal" and digit.status == "predicted"
    assert digit.tokens == (TokenAlignment(0, "7", "equal", "tab", 1, 9, "7"),)
    ref = after.reference_tokens[9]
    assert ref.unit_id == digit.unit_id and ref.predicted_token_index == 0 and ref.operation == "equal"
    check_counts(after, len(words), len(words))


def test_table_digit_already_matched_at_page_end_is_never_counted_twice():
    refs, words, sources = table_edge()
    before, after = compare(refs[:1], words[:10], sources[:1])
    assert before.labels[-1].correctness == 1
    assert after == replace(before, protocol=PROTOCOL)
    check_counts(after, 10, 10)


@pytest.mark.parametrize(
    "change",
    [
        "non_table",
        "prior",
        "missing_source",
        "plain_source",
        "source_mismatch",
        "tied_table",
        "different_tail",
        "different_length",
        "digit",
        "distant",
        "outside",
        "next",
        "tied_next",
    ],
)
def test_table_digit_requires_complete_local_evidence(change):
    refs, words, sources = table_edge()
    if change == "non_table":
        refs[0] = replace(refs[0], category="paragraph")
    elif change == "prior":
        words[8] = replace(words[8], text="near")
    elif change == "missing_source":
        sources[0] = replace(sources[0], text=None)
    elif change == "plain_source":
        sources[0] = replace(sources[0], text="Reference number Width by height Blue frame 36 by 7")
    elif change == "source_mismatch":
        sources[0] = replace(sources[0], text=sources[0].text.replace("Blue", "Red"))
    elif change == "tied_table":
        sources.append(replace(sources[0], region_id="second_table"))
    elif change == "different_tail":
        refs[0] = replace(refs[0], alternatives=(refs[0].text.replace("36 by 7", "36 by 8"),))
    elif change == "different_length":
        refs[0] = replace(refs[0], alternatives=(refs[0].text.replace("Blue", "Light blue"),))
    elif change == "digit":
        words[9] = replace(words[9], text="8")
    elif change == "distant":
        words[8] = replace(words[8], bbox=(0.67, 0.21, 0.71, 0.25))
    elif change == "outside":
        words[9] = replace(words[9], bbox=(0.805, 0.21, 0.855, 0.25))
    elif change == "next":
        words[10] = replace(words[10], text="Some")
    elif change == "tied_next":
        sources.append(replace(sources[1], region_id="second_body"))
    before, after = compare(refs, words, sources)
    assert after == replace(before, protocol=PROTOCOL)


def test_an_exact_next_word_without_a_source_parent_cannot_bound_the_table():
    refs, words, sources = table_edge()
    words[10:] = [replace(word, bbox=None) for word in words[10:]]
    tail = "The final order goes here"
    refs.append(ReferenceRegion("last", 1, tail))
    sources.append(SourceRegion("final", 1, (0.05, 0.7, 0.95, 0.8), text=tail))
    words.extend(
        NativeWord(f"c{i}", 1, token, (0.06 + i * 0.1, 0.72, 0.15 + i * 0.1, 0.76))
        for i, token in enumerate(tail.split())
    )
    before, after = compare(refs, words, sources)
    assert before.labels[9].tokens[0].operation == "insert"
    assert before.labels[10].correctness == 1 and before.source_assignments[10].source_region_id is None
    assert after == replace(before, protocol=PROTOCOL)


@pytest.mark.parametrize("provider_phrase", ["oak Frame,", "*oak Frame*,"])
def test_detached_comma_has_two_native_labels_and_one_reference(provider_phrase):
    refs, words, sources = punctuation()
    sources[0] = replace(sources[0], text=sources[0].text.replace("oak Frame,", provider_phrase))
    before, after = compare(refs, words, sources)
    assert {x.tokens[0].operation for x in before.labels[3:5]} == {"insert", "replace"}
    assert before.labels[:3] + before.labels[5:] == after.labels[:3] + after.labels[5:]
    assert before.reference_tokens[:3] + before.reference_tokens[4:] == (
        after.reference_tokens[:3] + after.reference_tokens[4:]
    )
    for i in (3, 4):
        piece = after.labels[i]
        assert piece.correctness == 1 and piece.reason == "exact_split_punctuation"
        assert piece.tokens == (TokenAlignment(0, words[i].text, "equal", "description", 1, 3, "Frame,"),)
    ref = after.reference_tokens[3]
    assert ref.operation == "equal" and ref.unit_id == "p3" and ref.suffix_unit_id == "p4"
    check_counts(after, len(words), len(words) - 1)


@pytest.mark.parametrize(
    "change",
    ["mark", "stem", "missing", "other_parent", "distant", "duplicate", "left", "right", "other_reference"],
)
def test_detached_mark_needs_both_anchors_and_one_unambiguous_provider_phrase(change):
    refs, words, sources = punctuation()
    if change == "mark":
        words[4] = replace(words[4], text=".")
    elif change == "stem":
        words[3] = replace(words[3], text="frame")
    elif change == "missing":
        sources[0] = replace(sources[0], text=None)
    elif change == "other_parent":
        sources.append(SourceRegion("other", 1, text=","))
        words[4] = replace(words[4], source_region_id="other")
    elif change == "distant":
        words[4] = replace(words[4], bbox=(0.48, 0.1, 0.49, 0.14))
    elif change == "duplicate":
        sources[0] = replace(sources[0], text=sources[0].text + " oak Frame, made")
    elif change == "left":
        words[2] = replace(words[2], text="ash")
    elif change == "right":
        words[5] = replace(words[5], text="built")
    elif change == "other_reference":
        refs = [
            ReferenceRegion("left", 1, "the small oak"),
            ReferenceRegion("right", 1, "Frame, made from wood"),
        ]
    before, after = compare(refs, words, sources)
    assert after == replace(before, protocol=PROTOCOL)


@pytest.mark.parametrize(
    "index,anchor,provider,recover",
    [
        (2, "oak--veneer", "oak--veneer", True),
        (5, "hand--made", "hand—made", True),
        (2, "oak--veneer", "oakveneer", False),
        (2, "10--12", "10-12", False),
        (5, "--flag", "-flag", False),
    ],
)
def test_detached_comma_with_dash_in_exact_anchor(index, anchor, provider, recover):
    refs, words, sources = punctuation()
    old = words[index].text
    refs[0] = replace(refs[0], text=refs[0].text.replace(old, anchor))
    sources[0] = replace(sources[0], text=sources[0].text.replace(old, provider))
    words[index] = replace(words[index], text=anchor)
    before, after = compare(refs, words, sources)
    assert before.labels[index].correctness == 1
    assert {label.tokens[0].operation for label in before.labels[3:5]} == {"insert", "replace"}
    if not recover:
        assert after == replace(before, protocol=PROTOCOL)
        return
    assert after.labels[index] == before.labels[index]
    assert all(label.reason == "exact_split_punctuation" for label in after.labels[3:5])
    assert after.reference_tokens[3].suffix_unit_id == "p4"
    check_counts(after, len(words), len(words) - 1)


@pytest.mark.parametrize("confirmed", [False, True])
def test_shifted_substitution_stays_incorrect_when_a_dash_and_comma_are_rejoined(confirmed):
    reference = "Orders accepted in cash or opproved credit.--COUNTRY TRADERS, who request delivery"
    source = "Orders accepted in cash or approved credit.—COUNTRY TRADERS, who request delivery"
    native = source.replace("—", "— ").replace(",", " ,").split()
    refs = [ReferenceRegion("terms", 1, reference, "paragraph")]
    sources = [SourceRegion("order", 1, (0.05, 0.15, 0.95, 0.25), text=source)]
    words = [
        NativeWord(f"t{i}", 1, token, (0.06 + i * 0.06, 0.17, 0.115 + i * 0.06, 0.21))
        for i, token in enumerate(native)
    ]
    if confirmed:
        refs[0] = replace(refs[0], bbox=sources[0].bbox)
        for k, line in enumerate(("All orders arrive tomorrow", "Delivery by noon", "Please sign here")):
            y = 0.4 + k * 0.15
            box = (0.05, y, 0.95, y + 0.1)
            refs.append(ReferenceRegion(f"terms{k}", 1, line, "paragraph", box))
            sources.append(SourceRegion(f"order{k}", 1, box, text=line))
            words.extend(
                NativeWord(f"s{k}-{i}", 1, t, (0.06 + i * 0.1, y, 0.14 + i * 0.1, y + 0.08))
                for i, t in enumerate(line.split())
            )
        before = word_alignment.align_words(refs, words, geometry_pages={1}, source_regions=sources)
        after = align_words(refs, words, geometry_pages={1}, source_regions=sources)
        assert after.trusted_pages
    else:
        before, after = compare(refs, words, sources)
    assert before.labels[7].tokens[0].reference_text == "opproved"
    assert before.labels[:5] + before.labels[10:] == after.labels[:5] + after.labels[10:]
    typo = after.labels[5]
    assert typo.status == "predicted" and typo.correctness == 0
    assert typo.tokens == (TokenAlignment(0, "approved", "replace", "terms", 1, 5, "opproved"),)
    for i, reason, index in (
        (6, "exact_dash_join", 6),
        (7, "exact_dash_join", 6),
        (8, "exact_split_punctuation", 7),
        (9, "exact_split_punctuation", 7),
    ):
        label = after.labels[i]
        assert label.reason == reason and label.correctness == 1
        assert label.tokens[0].reference_token_index == index
    error, dash, mark = after.reference_tokens[5:8]
    assert error.unit_id == "t5" and error.operation == "replace"
    assert dash.unit_id == "t6" and dash.continuation_unit_ids == ("t7",)
    assert mark.unit_id == "t8" and mark.suffix_unit_id == "t9"
    assert not after.omissions
    counts = after.accounting
    assert counts["native_units"] == counts["labeled_units"] == len(words)
    assert counts["correct_units"] == counts["prediction_equal"] == len(words) - 1
    assert counts["incorrect_units"] == counts["prediction_replace"] == counts["reference_replace"] == 1
    assert counts["reference_equal"] == counts["reference_tokens"] - 1
    assert counts["prediction_insert"] == counts["reference_delete"] == 0


@pytest.mark.parametrize("left, right", [("(-0,2", "%"), ("+3.4", "%)"), ("(1", "%)")])
@pytest.mark.parametrize("change", ["", "digit", "sign", "bracket", "distance", "source"])
def test_percentage_requires_the_complete_original_token(left, right, change):
    box = (0.06, 0.08, 0.96, 0.16)
    literal = left + right
    text = f"growth was {literal} last quarter"
    refs = [ReferenceRegion("growth", 1, text, "paragraph", box)]
    sources = [SourceRegion("body", 1, box, text=text if change != "source" else "unrelated")]
    if change == "digit":
        left = left[:-1] + "9"
    if change == "sign":
        left = "+" + left
    if change == "bracket":
        right += ")"
    words = [
        NativeWord(f"w{i}", 1, value, (0.08 + i * 0.12, 0.10, 0.19 + i * 0.12, 0.14))
        for i, value in enumerate(["growth", "was", left, right, "last", "quarter"])
    ]
    if change == "distance":
        words[3] = replace(words[3], bbox=(0.51, 0.10, 0.54, 0.14))
    options = dict(geometry_pages={1}, source_regions=sources)
    before = word_alignment.align_words(refs, words, **options)
    after = align_words(refs, words, **options)
    if change:
        assert after == replace(before, protocol=PROTOCOL)
    else:
        assert before.labels[2].correctness == 0
        assert after.reference_tokens[2].suffix_unit_id == "w3"
        assert all(label.correctness == 1 for label in after.labels)
        assert after.accounting["prediction_equal"] == len(words)


@pytest.mark.parametrize("edge,correct", [(0.84, 1), (0.82, 0)])
def test_verified_table_end_needs_reference_coverage(edge, correct):
    refs, words, sources = table_edge()
    refs[0] = replace(refs[0], bbox=(0.06, 0.06, edge, 0.30))
    refs[1] = replace(refs[1], bbox=sources[1].bbox)
    after = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert after.trusted_pages
    assert after.labels[9].correctness == correct
    assert len(after.omissions) == 1 - correct
