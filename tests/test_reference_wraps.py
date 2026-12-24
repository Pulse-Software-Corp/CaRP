from dataclasses import replace

import pytest

from carp import reference_wraps, word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion


def sample(left="docu-", right="mentation", target="documentation", *, source=None):
    text = f"Read the {target} carefully"
    refs = [ReferenceRegion("r", 1, text, "paragraph")]
    sources = [SourceRegion("s", 1, (0.1, 0.1, 0.9, 0.4), source or text)]
    words = [
        NativeWord("a", 1, "Read", (0.3, 0.1, 0.5, 0.2), "s"),
        NativeWord("b", 1, "the", (0.51, 0.1, 0.7, 0.2), "s"),
        NativeWord("c", 1, left, (0.72, 0.1, 0.9, 0.2), "s"),
        NativeWord("d", 1, right, (0.1, 0.22, 0.3, 0.32), "s"),
        NativeWord("e", 1, "carefully", (0.31, 0.22, 0.6, 0.32), "s"),
    ]
    return refs, words, sources


def replay(refs, words, sources):
    before = word_alignment.align_words(refs, words, source_regions=sources, geometry_pages=[])
    assert not before.trusted_pages
    return before, reference_wraps.recover(before, refs, words, sources)


@pytest.mark.parametrize(
    ("left", "right", "target"),
    [
        ("docu-", "mentation", "documentation"),
        ("depend‐", "ence,", "dependence,"),
        ("socio-", "economic", "socio-economic"),
        ("high-en-", "ergy", "high-energy"),
        ("naturel-", "lement", "naturellement"),
    ],
)
def test_exact_wrap_preserves_reciprocal_ownership_without_reference_geometry(left, right, target):
    refs, words, sources = sample(left, right, target)
    before, after = replay(refs, words, sources)
    assert [label.correctness for label in before.labels] == [1, 1, 0, 0, 1]
    assert before.labels[2].tokens[0].text == left.replace("‐", "-").replace("—", "-")
    assert after.labels[:2] == before.labels[:2] and after.labels[-1] == before.labels[-1]
    assert after.selected_readings == before.selected_readings
    assert after.source_assignments == before.source_assignments
    ref = after.reference_tokens[2]
    assert ref.text == ref.wrapped_text == target and ref.operation == "equal"
    assert ref.unit_id == "c" and ref.continuation_unit_ids == ("d",)
    for i in (2, 3):
        label = after.labels[i]
        assert label.unit_id == words[i].unit_id and label.reason == "exact_line_wrap"
        assert label.correctness == label.matched_tokens == label.token_count == 1
        assert label.incorrect_tokens == 0 and label.reference_ids == ("r",)
        assert label.tokens[0] == replace(
            before.labels[i].tokens[0],
            operation="equal",
            reference_id="r",
            reference_page=1,
            reference_token_index=2,
            reference_text=target,
        )
    counts = after.accounting
    assert counts["correct_units"] == counts["native_units"] == counts["prediction_equal"] == 5
    assert counts["incorrect_units"] == counts["prediction_insert"] == counts["prediction_replace"] == 0
    assert counts["reference_tokens"] == counts["reference_equal"] == 4
    assert counts["reference_replace"] == 0 and not after.omissions
    assert reference_wraps.recover(after, refs, words, sources) == after


def test_skewed_short_parent_requires_literal_newline_and_complete_text():
    refs, words, sources = sample("Engine—Cy-", "linder.", "Engine-Cylinder.")
    refs[0] = replace(refs[0], text="Common Engine—Cylinder.")
    words = [replace(words[1], text="Common"), words[2], replace(words[3], bbox=(0.1, 0.11, 0.3, 0.21))]
    sources[0] = replace(sources[0], text="Common Engine—Cy-\nlinder.")
    before, after = replay(refs, words, sources)
    assert after.reference_tokens[-1].wrapped_text == "Engine-Cylinder."
    assert after.accounting["correct_units"] == 3
    for source in (
        "Common Engine—Cylinder.",
        "Common Engine—Cy- linder.",
        "Extra Common Engine—Cy-\nlinder.",
    ):
        prior, current = replay(refs, words, [replace(sources[0], text=source)])
        assert current == prior and current.labels[-1].correctness == before.labels[-1].correctness
    refs[0] = replace(refs[0], text="A Engine—Cylinder.")
    words[0] = replace(words[0], text="A")
    sources[0] = replace(sources[0], text="A Engine—Cy-\nlinder.")
    prior, current = replay(refs, words, sources)
    assert current == prior


def test_two_preceding_links_can_prove_an_end_of_parent_wrap():
    refs, words, sources = sample()
    refs[0] = replace(refs[0], text="Read the documentation")
    sources[0] = replace(sources[0], text=refs[0].text)
    _, after = replay(refs, words[:-1], sources)
    assert after.reference_tokens[-1].wrapped_text == "documentation"


@pytest.mark.parametrize(
    ("left", "right", "target"),
    [
        ("docu-", "mentotion", "documentation"),
        ("docu-", "Mentation", "documentation"),
        ("docu-", "mentation", "documentation."),
        ("docu—", "mentation", "documentation"),
        ("docu−", "mentation", "documentation"),
        ("docu‑", "mentation", "documentation"),
        ("docu--", "mentation", "documentation"),
        ("high-", "energy", "high-energy,"),
        ("high-en-", "ergy", "highenergy"),
        ("high−en-", "ergy", "high-energy"),
        ("`high-en`-", "ergy", "high-energy"),
        ("abc-", "12", "abc12"),
        ("a-", "bank", "abank"),
        ("https://host/docu-", "ment", "https://host/document"),
    ],
)
def test_preserve_spelling_case_lexical_dashes_and_punctuation(left, right, target):
    before, after = replay(*sample(left, right, target))
    assert before == after


@pytest.mark.parametrize(
    "issue",
    [
        "flat",
        "inverted",
        "far",
        "interior",
        "missing",
        "parents",
        "uncertain",
        "table",
        "math",
        "literal",
        "duplicate",
        "different",
        "blank",
        "alternate",
        "unknown",
        "code",
    ],
)
def test_skip_unsupported_lines_and_ambiguous_phrases(issue):
    refs, words, sources = sample()
    if issue == "flat":
        words[3] = replace(words[3], bbox=(0.1, 0.1, 0.3, 0.2))
    elif issue == "inverted":
        words[2], words[3] = replace(words[2], bbox=words[3].bbox), replace(words[3], bbox=words[2].bbox)
    elif issue == "far":
        words[3] = replace(words[3], bbox=(0.1, 0.65, 0.3, 0.75))
        sources[0] = replace(sources[0], bbox=(0.1, 0.1, 0.9, 0.8))
    elif issue == "interior":
        words[2] = replace(words[2], bbox=(0.4, 0.1, 0.5, 0.2))
    elif issue == "missing":
        words[3] = replace(words[3], bbox=None)
    elif issue == "parents":
        sources.append(replace(sources[0], region_id="other"))
        words[3] = replace(words[3], source_region_id="other")
    elif issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue in {"table", "math", "code"}:
        refs[0] = replace(refs[0], category=issue)
    elif issue == "literal":
        refs[0] = replace(refs[0], text=f"`{refs[0].text}`")
    elif issue == "duplicate":
        sources[0] = replace(sources[0], text=" ".join([sources[0].text] * 2))
    elif issue == "different":
        sources[0] = replace(sources[0], text="Read the docu-mentation carefully")
    elif issue == "blank":
        sources[0] = replace(sources[0], text="")
    elif issue == "alternate":
        refs[0] = replace(refs[0], alternatives=("Read the documents carefully",))
    elif issue == "unknown":
        sources[0] = replace(sources[0], bbox=None)
    before, after = replay(refs, words, sources)
    assert before == after


@pytest.mark.parametrize(
    "case",
    [
        "exact",
        "spelling",
        "punctuation",
        "missing",
        "gap",
        "prior_link",
        "duplicate",
        "second_wrap",
        "false_wrap",
    ],
)
def test_wrap_can_restore_only_a_complete_unlinked_final_line(case):
    refs, words, sources = sample()
    tail = "for the new version.".split()
    refs[0] = replace(refs[0], text="Read the documentation for the new version.")
    if case == "spelling":
        tail[-1] = "verzion."
    if case == "punctuation":
        tail[-1] = "version!"
    sources[0] = replace(sources[0], text="Read the documentation " + " ".join(tail))
    words[4:] = [
        NativeWord(f"x{i}", 1, t, (0.32 + 0.13 * i, 0.22, 0.44 + 0.13 * i, 0.32), "s")
        for i, t in enumerate(tail)
    ]
    if case in {"second_wrap", "false_wrap"}:
        sources[0] = replace(sources[0], bbox=(0.1, 0.1, 0.9, 0.45))
        words[-1] = replace(words[-1], text="ver-")
        y = 0.34 if case == "second_wrap" else 0.22
        words.append(NativeWord("more", 1, "sion.", (0.11, y, 0.29, y + 0.1), "s"))
    base = word_alignment.align_words(refs, words, source_regions=sources, geometry_pages=[])
    labels = list(base.labels)
    targets = list(base.reference_tokens)
    for i in range(4, len(words)):
        labels[i] = replace(
            labels[2],
            unit_id=words[i].unit_id,
            tokens=(word_alignment.TokenAlignment(0, words[i].text, "insert"),),
        )
    for i in range(3, len(targets)):
        targets[i] = replace(targets[i], operation="delete", unit_id=None, predicted_token_index=None)
    if case == "gap":
        words[-1] = replace(words[-1], bbox=(0.72, 0.35, 0.82, 0.39))
    if case == "missing":
        sources[0] = replace(sources[0], text=sources[0].text + " tomorrow")
    if case == "prior_link":
        labels[5] = base.labels[5]
        targets[4] = base.reference_tokens[4]
    if case == "duplicate":
        sources[0] = replace(sources[0], text=sources[0].text + " " + sources[0].text)
    counts = dict(base.accounting)
    counts.update(correct_units=sum(label.correctness for label in labels))
    counts["incorrect_units"] = len(labels) - counts["correct_units"]
    for op in ("equal", "replace", "insert"):
        counts["prediction_" + op] = sum(label.tokens[0].operation == op for label in labels)
    for op in ("equal", "replace", "delete"):
        counts["reference_" + op] = sum(token.operation == op for token in targets)
    before = replace(base, labels=tuple(labels), reference_tokens=tuple(targets), accounting=counts)
    after = reference_wraps.recover(before, refs, words, sources)
    if case == "second_wrap":
        assert after.reference_tokens[-1].continuation_unit_ids == ("more",)
        assert after.labels[-1].tokens[0].reference_text == "version."
        assert after.accounting["correct_units"] == len(words)
    elif case not in {"exact", "spelling"}:
        assert after.labels[4:] == before.labels[4:]
        assert after.reference_tokens[3:] == before.reference_tokens[3:]
        return
    for i in range(4, 8):
        token = after.labels[i].tokens[0]
        assert token.reference_token_index == i - 1
        assert after.reference_tokens[i - 1].unit_id == words[i].unit_id
        assert after.labels[i].correctness == int(i != 7 or case != "spelling")
    assert after.accounting["reference_delete"] == after.accounting["prediction_insert"] == 0
    assert after.accounting["incorrect_units"] == int(case == "spelling")


@pytest.mark.parametrize(
    "left,right,target,first,second",
    [
        ("assum-", "ing", "assuming", (0.155, 0.195), (0.225, 0.33)),
        ("ap-", "prove", "approve", (0.16, 0.23), (0.20, 0.35)),
        ("hand-", "writing", "handwriting", (0.16, 0.23), (0.18, 0.35)),
        ("utter-", "ances", "utterances", (0.13, 0.17), (0.25, 0.29)),
    ],
)
def test_explicit_break_with_uneven_handwriting(left, right, target, first, second):
    refs, words, sources = sample(left, right, target, source=f"Read the {left}\n{right} carefully")
    words[2] = replace(words[2], bbox=(0.72, first[0], 0.9, first[1]))
    words[3] = replace(words[3], bbox=(0.1, second[0], 0.3, second[1]))
    before, after = replay(refs, words, sources)
    assert [label.correctness for label in before.labels] == [1, 1, 0, 0, 1]
    assert [label.correctness for label in after.labels] == [1] * 5
    assert [label.reason for label in after.labels[2:4]] == ["exact_line_wrap"] * 2
    ref = after.reference_tokens[2]
    assert (ref.unit_id, ref.continuation_unit_ids, ref.wrapped_text) == ("c", ("d",), target)
    assert after.accounting["reference_equal"] == 4
    assert after.accounting["correct_units"] == 5
    assert after.accounting["incorrect_units"] == 0


@pytest.mark.parametrize(
    "issue",
    ["newline", "duplicate", "gap", "same_row", "tiny", "spelling", "missing_anchor", "different_parent"],
)
def test_uneven_wrap_requires_explicit_break_and_both_neighboring_lines(issue):
    text = "Read the docu-\nmentation carefully"
    refs, words, sources = sample(source=text)
    words[2] = replace(words[2], bbox=(0.72, 0.15, 0.9, 0.19))
    if issue == "newline":
        sources[0] = replace(sources[0], text=refs[0].text)
    elif issue == "duplicate":
        sources[0] = replace(sources[0], text=text + " docu-\nmentation")
    elif issue == "gap":
        words[4] = replace(words[4], bbox=(0.6, 0.22, 0.9, 0.32))
    elif issue == "same_row":
        words[4] = replace(words[4], bbox=(0.31, 0.1, 0.6, 0.2))
    elif issue == "tiny":
        words[2] = replace(words[2], bbox=(0.72, 0.15, 0.9, 0.151))
    elif issue == "spelling":
        words[3] = replace(words[3], text="mentatlon")
    elif issue == "missing_anchor":
        words[4] = replace(words[4], bbox=None)
    elif issue == "different_parent":
        sources.append(replace(sources[0], region_id="other", text="carefully"))
        words[4] = replace(words[4], source_region_id="other")
    before, after = replay(refs, words, sources)
    assert before == after


@pytest.mark.parametrize("case", ["ragged", "short_letters"])
def test_neighboring_lines_can_confirm_an_explicit_break(case):
    refs, words, sources = sample(source="Read the docu-\nmentation carefully")
    if case == "ragged":
        words[0] = replace(words[0], bbox=(0.2, 0.1, 0.33, 0.2))
        words[1] = replace(words[1], bbox=(0.34, 0.1, 0.46, 0.2))
        words[2] = replace(words[2], bbox=(0.47, 0.1, 0.63, 0.2))
    else:
        words[2] = replace(words[2], bbox=(0.72, 0.13, 0.9, 0.17))
        words[3] = replace(words[3], bbox=(0.1, 0.25, 0.3, 0.28))
        words[4] = replace(words[4], bbox=(0.38, 0.23, 0.6, 0.30))
    before, after = replay(refs, words, sources)
    assert after.reference_tokens[2].wrapped_text == "documentation"
    assert after.accounting["correct_units"] == 5
    sources[0] = replace(sources[0], text=refs[0].text)
    assert replay(refs, words, sources)[1] == before


def test_long_neighbor_can_start_left_of_the_next_lines_second_word():
    refs, words, sources = sample(source="Read the docu-\nmentation carefully")
    words[0] = replace(words[0], bbox=(0.1, 0.1, 0.22, 0.2))
    words[1] = replace(words[1], bbox=(0.23, 0.1, 0.70, 0.2))
    words[2] = replace(words[2], bbox=(0.72, 0.15, 0.9, 0.19))
    words[3] = replace(words[3], bbox=(0.1, 0.22, 0.43, 0.32))
    words[4] = replace(words[4], bbox=(0.44, 0.22, 0.75, 0.32))
    _, after = replay(refs, words, sources)
    assert after.reference_tokens[2].wrapped_text == "documentation"


def test_tall_fragment_must_still_fit_its_own_row_best():
    refs, words, sources = sample(source="Read the docu-\nmentation carefully")
    words[2] = replace(words[2], bbox=(0.72, 0.18, 0.9, 0.255))
    words[3] = replace(words[3], bbox=(0.1, 0.18, 0.3, 0.35))
    before, after = replay(refs, words, sources)
    assert before == after


@pytest.mark.parametrize("case", ["clipped", "no_break", "different_row", "outside", "too_far", "missing"])
def test_clipped_line_end_requires_a_recorded_break_and_two_line_anchors(case):
    refs, words, sources = sample(source="Read the docu-\nmentation carefully")
    sources[0] = replace(sources[0], bbox=(0.1, 0.1, 0.76, 0.4))
    if case == "no_break":
        sources[0] = replace(sources[0], text=refs[0].text)
    if case == "different_row":
        words[2] = replace(words[2], bbox=(0.72, 0.22, 0.9, 0.31))
    if case == "outside":
        words[2] = replace(words[2], bbox=(0.77, 0.1, 0.9, 0.2))
    if case == "too_far":
        words[2] = replace(words[2], bbox=(0.72, 0.1, 0.99, 0.2))
    if case == "missing":
        words[4] = replace(words[4], bbox=None)
    before, after = replay(refs, words, sources)
    if case == "clipped":
        assert after.reference_tokens[2].wrapped_text == "documentation"
        assert [t.correctness for t in after.labels] == [1] * 5
    else:
        assert before == after


@pytest.mark.parametrize("case", ["retained", "newline", "room", "no_neighbor", "different_spelling"])
def test_hyphenated_compound_keeps_its_line_end_hyphen(case):
    refs, words, sources = sample("extra-", "ordinary", "extra-ordinary")
    if case == "newline":
        sources[0] = replace(sources[0], text="Read the extra-\nordinary carefully")
    else:
        words[0] = replace(words[0], bbox=(0.1, 0.1, 0.20, 0.2))
        words[1] = replace(words[1], bbox=(0.21, 0.1, 0.41, 0.2))
        words[2] = replace(words[2], bbox=(0.46, 0.1, 0.66, 0.2))
        words[3] = replace(words[3], bbox=(0.1, 0.22, 0.43, 0.32))
        words[4] = replace(words[4], bbox=(0.44, 0.22, 0.75, 0.32))
    if case == "room":
        words[3] = replace(words[3], bbox=(0.1, 0.22, 0.32, 0.32))
    if case == "no_neighbor":
        words[4] = replace(words[4], bbox=None)
    if case == "different_spelling":
        sources[0] = replace(sources[0], text="Read the extraordinary carefully")
    before, after = replay(refs, words, sources)
    if case in {"retained", "newline"}:
        assert after.reference_tokens[2].wrapped_text == "extra-ordinary"
        assert after.accounting["correct_units"] == 5
    else:
        assert before == after


@pytest.mark.parametrize(
    "case",
    ["heading", "centered", "not_heading", "untrusted", "missing", "spelling", "competing", "cross_parent"],
)
def test_verified_region_indents_and_stacked_headings(case):
    refs, words, sources = sample()
    refs[0] = replace(refs[0], bbox=sources[0].bbox, category="section_header")
    words[3] = replace(words[3], bbox=(0.33, 0.22, 0.54, 0.32))
    words[4] = replace(words[4], bbox=(0.55, 0.22, 0.71, 0.32))
    if case in {"centered", "not_heading"}:
        refs[0] = replace(
            refs[0],
            text="Read the documentation",
            category="paragraph" if case == "not_heading" else "section_header",
        )
        words.pop()
        words[2] = replace(words[2], bbox=(0.23, 0.21, 0.76, 0.29))
        words[3] = replace(words[3], bbox=(0.24, 0.30, 0.77, 0.39))
        sources[0] = replace(sources[0], text=refs[0].text)
    if case == "missing":
        words[4] = replace(words[4], bbox=None)
    if case == "spelling":
        words[3] = replace(words[3], text="menation")
    if case == "competing":
        refs.append(ReferenceRegion("other", 1, "Other", bbox=words[2].bbox))
    if case == "cross_parent":
        sources.append(replace(sources[0], region_id="other"))
        words[3] = replace(words[3], source_region_id="other")
    before, _ = replay(refs, words, sources)
    after = reference_wraps.recover_anchored(
        before, refs, words, sources, set() if case == "untrusted" else {1}
    )
    if case in {"heading", "centered"}:
        assert all(t.correctness == 1 for t in after.labels)
        assert after.reference_tokens[2].continuation_unit_ids == ("d",)
        assert after.accounting["prediction_equal"] == len(words)
    else:
        assert before == after


@pytest.mark.parametrize(
    "case",
    ["substitution", "unrelated", "competing", "omitted", "merged", "quote", "outside_quote", "unboxed_word"],
)
def test_wrap_moves_only_a_verified_preceding_error(case):
    box = (0.1, 0.1, 0.9, 0.4)
    text = {
        "substitution": "Read the complete documentation carefully",
        "unrelated": "Read the complete documentation carefully",
        "competing": "Read the complete documentation carefully",
        "merged": "Read the complete text documentation carefully",
        "omitted": "Read the text documentation carefully",
        "quote": 'Read possibly " the documentation carefully now',
    }[{"outside_quote": "quote", "unboxed_word": "omitted"}.get(case, case)]
    prefix = {"merged": "completetext", "unrelated": "extreme"}.get(case, "completé")
    before_line = ["Read", "the", prefix]
    after_line = ["mentation", "carefully"]
    if case in {"omitted", "unboxed_word"}:
        before_line.pop()
    if case in {"quote", "outside_quote"}:
        before_line = ["Read", "possibli”", "the"]
        after_line.append("now")
    refs = [ReferenceRegion("r", 1, text, "paragraph", box)]
    words = [
        NativeWord(str(i), 1, s, (0.11 + i * 0.18, 0.11, 0.27 + i * 0.18, 0.21))
        for i, s in enumerate(before_line)
    ]
    words.append(NativeWord("first", 1, "docu-", (0.72, 0.11, 0.89, 0.21)))
    words.extend(
        NativeWord("after" + str(i), 1, s, (0.11 + i * 0.18, 0.23, 0.27 + i * 0.18, 0.33))
        for i, s in enumerate(after_line)
    )
    if case == "outside_quote":
        words[1] = replace(words[1], bbox=(0.1, 0.5, 0.2, 0.6))
    if case == "unboxed_word":
        words.append(NativeWord("late", 1, "text"))
    if case == "competing":
        refs.append(ReferenceRegion("r2", 1, "Other", bbox=words[3].bbox))
    before, _ = replay(refs, words, [])
    after = reference_wraps.recover_anchored(before, refs, words, [], {1})
    if case in {"unrelated", "competing", "outside_quote", "unboxed_word"}:
        assert before == after
        return
    target = next(r for r in after.reference_tokens if r.text == "documentation")
    assert target.unit_id == "first" and target.continuation_unit_ids == ("after0",)
    assert after.accounting["correct_units"] == sum(t.correctness == 1 for t in after.labels)
    if case == "substitution":
        assert after.labels[2].tokens[0].reference_text == "complete"
        assert after.labels[2].correctness == 0
    elif case == "quote":
        assert after.labels[1].correctness == 0
        assert [t.operation for t in after.labels[1].tokens] == ["replace", "equal"]
        assert not after.omissions
    else:
        assert any(
            r.operation == "delete" and not r.unit_id and r.text == "text" for r in after.reference_tokens
        )


@pytest.mark.parametrize(
    "case", ["final", "aligned_error", "same_row", "tall_region", "more_text", "missing_anchor", "two_errors"]
)
def test_tilted_last_line_measured_against_full_preceding_line(case):
    text = "Many more eagles can fly above forests"
    if case == "more_text":
        text += " again"
    bottom = 0.30 if case == "tall_region" else 0.198
    refs = [ReferenceRegion("r", 1, text, "paragraph", (0.1, 0.1, 0.90, bottom))]
    words = []
    for col, fragment in enumerate("Many more eagles can fly above for-".split()):
        x = 0.105 + 0.113 * col
        y = 0.113 + 0.007 * col
        if (col == 1 and case in {"aligned_error", "two_errors"}) or (col == 3 and case == "two_errors"):
            fragment = fragment + "z"
        box = None if case == "missing_anchor" and col == 3 else (x, y, x + 0.103, y + 0.04)
        words.append(NativeWord(str(col), 1, fragment, box))
    y = 0.113 if case == "same_row" else 0.155
    words.append(NativeWord("last", 1, "ests", (0.105, y, 0.208, y + 0.04)))
    before, _ = replay(refs, words, [])
    after = reference_wraps.recover_skewed(before, refs, words, {1})
    if case in {"final", "aligned_error"}:
        assert after.reference_tokens[-1].wrapped_text == "forests"
        assert after.reference_tokens[-1].continuation_unit_ids == ("last",)
        assert after.accounting["incorrect_units"] == int(case == "aligned_error")
    else:
        assert before == after


@pytest.mark.parametrize("seam", ["", "\n", " ", "wrong"])
def test_boxless_compound_requires_literal_provider_context(seam):
    text = f"Read the light-{seam}blue carefully"
    refs, words, sources = sample("light-", "blue", "light-blue", source=text)
    words = [replace(word, bbox=None) for word in words]
    before, after = replay(refs, words, sources)
    if seam in {"", "\n"}:
        assert after.reference_tokens[2].wrapped_text == "light-blue"
        assert after.accounting["correct_units"] == 5
    else:
        assert after == before


@pytest.mark.parametrize("case", ["intact", "final", "typo", "dropped", "same_row", "parent", "duplicate"])
def test_native_only_compounds_need_both_anchors_and_all_letters(case):
    refs, words, _ = sample("light-", "blue", "light-blue")
    words = [replace(word, source_region_id=None) for word in words]
    if case == "same_row":
        words[3] = replace(words[3], bbox=(0.1, 0.1, 0.3, 0.2))
    if case == "typo":
        words[2] = replace(words[2], text="liight-")
    if case == "parent":
        words[2] = replace(words[2], source_region_id="elsewhere")
    if case == "final":
        refs[0] = replace(refs[0], text="Read the light-blue")
        words.pop()
    if case == "dropped":
        refs[0] = replace(refs[0], text="Read the lightblue carefully")
    if case == "duplicate":
        refs[0] = replace(refs[0], text="Read the light-blue carefully in light-blue")
    sources = [SourceRegion("elsewhere", 1, (0.1, 0.1, 0.9, 0.2), "light-")] if case == "parent" else []
    before = word_alignment.align_words(refs, words, geometry_pages=[], source_regions=sources)
    after = reference_wraps.recover_anchored(before, refs, words, sources, set())
    assert not after.trusted_pages
    if case in {"intact", "final"}:
        assert after.reference_tokens[2].wrapped_text == "light-blue"
        assert after.accounting["correct_units"] == len(words)
    else:
        assert before == after
