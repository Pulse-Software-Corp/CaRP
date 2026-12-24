from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import PROTOCOL, align_words


def score(raw, words, category="checkbox"):
    regions = [w.ReferenceRegion("field", 1, raw, category)]
    native = [w.NativeWord(str(i), 1, word) for i, word in enumerate(words)]
    result = align_words(regions, native)
    counts = result.accounting
    assert counts["labeled_units"] + counts["unknown_units"] == len(native)
    assert counts["correct_units"] + counts["incorrect_units"] == counts["labeled_units"]
    assert sum(counts["reference_" + op] for op in ("equal", "replace", "delete", "excluded")) == len(
        result.reference_tokens
    )
    assert (
        sum(counts["prediction_" + op] for op in ("equal", "replace", "insert", "unknown"))
        == counts["native_normalized_tokens"]
    )
    assert [label.unit_id for label in result.labels] == [t.unit_id for t in native]
    for item in result.reference_tokens:
        if item.unit_id is not None:
            label = result.labels[int(item.unit_id)]
            assert label.tokens[item.predicted_token_index].reference_token_index == item.token_index
    return result


@pytest.mark.parametrize(
    "marker",
    [
        "[ ]",
        "[]",
        "[x]",
        "[ x ]",
        "[X]",
        "[✓]",
        "[✗]",
        "[✘]",
        "[❌]",
        "[ ✔️ ]",
        "☑️",
        "[√]",
        "[      ]",
        "☐",
        "☑",
        "☒",
        "□",
    ],
)
@pytest.mark.parametrize(
    "native", [["[", "x", "]"], ["[X", "]"], ["[", "]"], ["☑"], ["□"], ["[ x ]"], ["()"], []]
)
def test_control_is_neither_a_transcription_error_nor_a_success(marker, native):
    result = score(f"{marker} Yes", ["Yes", *native])
    assert [label.correctness for label in result.labels] == [1] + [None] * len(native)
    for label in result.labels[1:]:
        assert label.reason == "unscored_checkbox" and not label.tokens
    assert not result.omissions
    assert result.reference_tokens[0].operation == "excluded"
    assert result.reference_tokens[1].token_index == 1


@pytest.mark.parametrize("word", ["[x]Yes", "Yes[]", "Yes☑", "☐Yes", "[✘]Yes", "Yes[✗]"])
def test_attached_label_keeps_its_spelling(word):
    result = score("[ ] Yes", [word])
    assert result.labels[0].correctness == 1
    assert result.labels[0].tokens[0].text == "Yes"
    assert score("[ ] Yes", [word.replace("Yes", "yes")]).labels[0].correctness == 0


def test_short_option_labels_can_survive_a_split_checkbox():
    result = score("Yes [ ] No [ ]", ["Yes", "[", "x", "]", "No", "[]"], "form_field")
    assert [label.correctness for label in result.labels] == [1, None, None, None, 1, None]
    assert not result.omissions


@pytest.mark.parametrize(
    "words,index",
    [
        (["Yes[x", "]"], 0),
        (["Yes[✓", "]"], 0),
        (["[", "x]Yes"], 1),
        (["[", "✓]Yes"], 1),
        (["[", "x", "]Yes"], 2),
    ],
)
def test_label_attached_to_a_split_mark_stays_with_its_native_id(words, index):
    result = score("Yes [ ]", words, "form_field")
    assert result.labels[index].tokens[0].text == "Yes"
    assert result.reference_tokens[0].unit_id == str(index)
    assert [lab.correctness for lab in result.labels] == [
        1 if i == index else None for i in range(len(words))
    ]
    wrong = score("Yes [ ]", [s.replace("Yes", "No") for s in words], "form_field")
    assert wrong.labels[index].correctness == 0
    assert wrong.labels[index].tokens[0].text == "No"


def test_extra_option_and_punctuation_cannot_hide_in_split_brackets():
    result = score("Yes [ ]", ["Yes", "No[x", "]"], "form_field")
    assert [label.correctness for label in result.labels] == [1, 0, None]
    assert result.labels[1].tokens[0].text == "No"
    result = score("Yes [ ]", ["[", "]Yes."], "form_field")
    assert result.labels[1].correctness == 0
    assert result.labels[1].tokens[0].text == "Yes."


def test_wrong_option_cannot_hide_behind_a_mark():
    result = score("[x] Yes", ["No", "[", "x", "]"])
    assert result.labels[0].correctness == 0
    assert all(label.reason == "unscored_checkbox" for label in result.labels[1:])


def test_plain_text_and_literal_brackets_retain_original_ledger():
    for role, text in [
        ("code", "[]"),
        ("paragraph", "[x]"),
        ("formula", "[ ]"),
        ("form_field", "<code>[]</code>"),
        ("table", "<table><tr><td>arr[x]</td></tr></table>"),
    ]:
        refs = [w.ReferenceRegion("r", 1, text, role)]
        words = [w.NativeWord("a", 1, "[]")]
        assert align_words(refs, words) == replace(w.align_words(refs, words), protocol=PROTOCOL)


def test_table_control_does_not_erase_legend():
    result = score("<table><tr><td>√</td><td>Yes [ ]</td></tr></table>", ["√", "Yes"], "table")
    assert [ref.operation for ref in result.reference_tokens] == ["equal", "equal", "excluded"]


@pytest.mark.parametrize(
    "literal,words,expected",
    [
        ("arr[x]", ["arr[]"], [0]),
        ("arr[]", ["arr[x]"], [0]),
        ("arr[x]", ["arr[x]"], [1]),
        ("arr[x]", ["arr", "[]"], [1, 0]),
        ("arr", ["arr[x]"], [0]),
        ("arr", ["arr", "[", "]"], [1, 0, 0]),
        ("arr", ["[]"], [0]),
    ],
)
def test_table_control_does_not_license_brackets_in_another_cell(literal, words, expected):
    raw = f"<table><tr><td>{literal}</td><td>Option [ ]</td></tr></table>"
    result = score(raw, [*words, "Option", "[]"], "table")
    assert [label.correctness for label in result.labels] == [*expected, 1, None]
    assert result.reference_tokens[-1].operation == "excluded"
    if literal == "arr[x]" and words == ["arr[]"]:
        assert result.reference_tokens[1].operation == "replace"


def test_table_literal_index_keeps_a_bracket_only_prediction_when_option_is_missing():
    raw = "<table><tr><td>arr[x]</td><td>Option [ ]</td></tr></table>"
    result = score(raw, ["arr", "[]", "Option"], "table")
    assert [label.correctness for label in result.labels] == [1, 0, 1]
    assert result.reference_tokens[-1].operation == "excluded"


def test_table_row_of_boxes_may_precede_its_labels():
    raw = "<table><tr><td>Red [ ]</td><td>Blue [ ]</td></tr></table>"
    result = score(raw, ["[", "]", "[", "]", "Red", "Blue"], "table")
    assert [label.correctness for label in result.labels[:4]] == [None] * 4


def test_native_split_cannot_cross_provider_parents():
    refs = [w.ReferenceRegion("r", 1, "[ ] Yes", "form_field")]
    words = [
        w.NativeWord("a", 1, "[", None, "a"),
        w.NativeWord("b", 1, "x", None, "b"),
        w.NativeWord("c", 1, "]", None, "b"),
        w.NativeWord("d", 1, "Yes", None, "b"),
    ]
    result = align_words(refs, words, source_regions=[w.SourceRegion("a", 1), w.SourceRegion("b", 1)])
    assert all(label.reason != "unscored_checkbox" for label in result.labels[:3])


def test_bare_cross_at_checked_slot_keeps_the_printed_x():
    result = score("[x] Mark your choice with an X", "X Mark your choice with an X".split())
    assert [lab.correctness for lab in result.labels] == [None, 1, 1, 1, 1, 1, 1]
    assert score("[ ] Option", ["X", "Option"]).labels[0].correctness == 0


def test_bracket_fragment_requires_a_neighboring_slot():
    assert score("One [ ] Two", ["One", "]", "Two"]).labels[1].reason == "unscored_checkbox"
    assert score("One Two [ ]", ["One", "]", "Two"]).labels[1].correctness == 0


def test_table_wrapped_question_preserves_options():
    text = (
        "<table><tr><td>Which options are available now? (check one)</td>"
        "<td>Yes [ ]</td><td>No [ ]</td><td>Unknown [ ]</td></tr></table>"
    )
    result = score(
        text,
        [
            "Which",
            "options",
            "are",
            "available",
            "Yes[]",
            "No[",
            "]",
            "Unknown",
            "[]",
            "now?",
            "(check",
            "one)",
        ],
        "table",
    )
    assert [lab.correctness for lab in result.labels[4:7]] == [1, 1, None]


@pytest.mark.parametrize("raw", ["Yes[]", "[x]Yes", "Yes☒"])
def test_annotated_attached_choice_still_scores_the_label(raw):
    result = score(raw, ["Yes"])
    assert result.labels[0].correctness == 1 and not result.omissions
    assert [ref.text for ref in result.reference_tokens if ref.operation == "equal"] == ["Yes"]


@pytest.mark.parametrize("mark", ["[❌]", "[ ✔️ ]", "☑️", "[√]", "[✗]", "[✘]"])
def test_unscored_emoji_and_other_mark_variants(mark):
    result = score("[x] Yes", [mark, "Yes"])
    assert [lab.correctness for lab in result.labels] == [None, 1]
    assert not result.omissions


@pytest.mark.parametrize(
    "native",
    [
        ["[x]", "Accept"],
        ["Accept", "[ ]"],
        ["☑️", "Accept"],
        ["Accept", "[", "x", "]"],
        ["[", "x", "]", "Accept"],
        ["[x] Accept"],
        ["Accept [ ]"],
    ],
)
def test_extra_box_in_a_plain_field_needs_exact_label(native):
    result = score("Accept", native, "form_field")
    assert result.accounting["correct_units"] == 1
    assert result.accounting["incorrect_units"] == 0
    assert not result.omissions
    assert [token.text for lab in result.labels for token in lab.tokens] == ["Accept"]
    assert all(lab.correctness == 1 or lab.reason == "unscored_checkbox" for lab in result.labels)


@pytest.mark.parametrize(
    "role,text,native",
    [
        ("form_field", "Accept", ["[x]", "Reject"]),
        ("form_field", "Accept", ["[]", "Accept", "[]"]),
        ("form_field", "Accept", ["[x]", "Accept", "extra"]),
        ("form_field", "Accept", ["Accept[x]"]),
        ("form_field", "Accept", ["()", "Accept"]),
        ("form_field", "<code>Accept</code>", ["[x]", "Accept"]),
        ("paragraph", "Accept", ["[x]", "Accept"]),
        ("table", "Accept", ["[x]", "Accept"]),
        ("formula", "Accept", ["[x]", "Accept"]),
    ],
)
def test_unconfirmed_provider_box_does_not_suppress_an_error(role, text, native):
    result = score(text, native, role)
    assert not any(lab.reason == "unscored_checkbox" for lab in result.labels)


@pytest.mark.parametrize("right_edge,expected", [(0.4, None), (0.7, 0)])
def test_extra_box_needs_one_unambiguous_field_owner(right_edge, expected):
    refs = [
        w.ReferenceRegion("a", 1, "Decline", "form_field", (0.0, 0.0, right_edge, 0.1)),
        w.ReferenceRegion("b", 1, "Accept", "form_field", (0.5, 0.0, 1.0, 0.1)),
    ]
    words = [
        w.NativeWord("a", 1, "Decline", (0.0, 0.0, 0.3, 0.1)),
        w.NativeWord("b", 1, "[x]", (0.55, 0.0, 0.65, 0.1)),
        w.NativeWord("c", 1, "Accept", (0.75, 0.0, 1.0, 0.1)),
    ]
    result = align_words(refs, words, geometry_pages={1})
    assert [lab.correctness for lab in result.labels] == [1, expected, 1]


@pytest.mark.parametrize("tick", ["✓", "✔", "√"])
def test_extra_legend_tick_outside_a_control_is_still_an_error(tick):
    ref = "<table><tr><td>Legend</td><td>Option [ ]</td></tr></table>"
    result = score(ref, [tick, "Legend", "Option", "[]"], "table")
    assert result.labels[0].correctness == 0
    assert result.labels[-1].reason == "unscored_checkbox"
    checked = score("[x] Yes", [tick, "Yes"])
    assert checked.labels[0].reason == "unscored_checkbox"
