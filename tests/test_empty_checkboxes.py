from dataclasses import replace

import pytest

from carp.empty_checkboxes import (
    canonical_controls,
    checked_control,
    control_plan,
    has_empty_control,
    is_empty_control,
)
from carp.word_alignment import NativeWord, ReferenceRegion


def control_groups(*args):
    return control_plan(*args)[0]


def attached_controls(*args):
    return control_plan(*args)[1]


def field(text, **kwargs):
    return ReferenceRegion("field", 1, text, category="form_field", **kwargs)


def native(*texts):
    return [NativeWord(str(i), 1, text) for i, text in enumerate(texts)]


def test_canonical_surface_forms_and_matched_native_indices():
    ref = field("( ) Yes, [] Maybe [ ] No () Other")
    assert has_empty_control(ref)
    assert canonical_controls(ref, ref.text) == "☐ Yes, ☐ Maybe ☐ No ☐ Other"
    words = native("(", ")", "Yes,", "( )", "Maybe", "[", "]", "No", "□", "Other")
    assert control_groups([ref], words, ()) == {0: (0, 1), 3: (3,), 5: (5, 6), 8: (8,)}


@pytest.mark.parametrize(
    ("encoded", "literal", "control"),
    [("&#91;&#93;", "[]", "()"), ("&#40;&#41;", "()", "[]")],
)
def test_encoded_literal_cannot_borrow_a_neighboring_control(encoded, literal, control):
    ref = field(f"{encoded} literal {control} Yes")
    assert not checked_control(ref, literal)
    assert checked_control(ref, control)
    assert not checked_control(field(f"{encoded} literal {literal} Yes"), literal)


def test_table_cells_and_line_breaks_preserve_repeated_labels():
    row = "<tr><td>( ) Yes</td><td>( ) DOE<br>( ) Non-DOD</td></tr>"
    ref = ReferenceRegion("r", 1, f"<table>{row}{row}</table>", "Table")
    assert canonical_controls(ref, ref.text) == ref.text.replace("( )", "☐")
    words = native(*(["()", "Yes", "(", ")", "DOE", "[ ]", "Non-DOD"] * 2))
    assert control_groups([ref], words, ()) == {0: (0,), 2: (2, 3), 5: (5,), 7: (7,), 9: (9, 10), 12: (12,)}


def test_standalone_only_and_no_changed_checked_states():
    assert all(is_empty_control(token) for token in ("☐", "□", "▢", "[ ]"))
    ref = field("[x] Yes ☐ No")
    for token in ("[x]", "[X]", "☑", "☒", "■", "[✓]", "(x)", "No()", "()No", "( ])No", "Employee()"):
        assert not is_empty_control(token)
        assert not control_groups([ref], native(token, "No"), ())
    assert not control_groups([ref], native("[", "x", "]", "No"), ())
    assert not control_groups([ref], native("(", ")", "Yes"), ())
    assert not control_groups([field("[x] Yes")], native("()", "Yes"), ())


def test_only_well_formed_pairs_match():
    ref = field("23. ( ) Yes ( ])No, Is this part of the trip?")
    assert canonical_controls(ref, ref.text) == "23. ☐ Yes ( ])No, Is this part of the trip?"
    assert control_groups([ref], native("23.", "(", ")", "Yes", "(", ")", "No,"), ()) == {1: (1, 2)}


def test_ordinary_parentheses_phone_slots_regex_code_and_latex_survive():
    text = (
        "Employee() ggplot( ) @[]^ (      )-(      )-(      ) ( )-( )-( ) "
        r"`( ) Yes` $x [] + ( )$ <code>[ ] Yes</code> <math>( )</math> "
        r"\( ( ) + [ ] \) \[ ( ) + [ ] \] $$ ( ) $$"
    )
    ref = field(text)
    assert not has_empty_control(ref)
    assert canonical_controls(ref, text) == text
    assert not control_groups([ref], native("(", ")", "Yes"), ())
    for category in ("Text", "paragraph", "Code", "Math", "formula", "equation"):
        literal = ReferenceRegion("r", 1, "() Yes option () Employee()", category)
        assert canonical_controls(literal, literal.text) == literal.text
        assert not has_empty_control(literal)


def test_inventory_is_local_and_consumed_once():
    words = native("(", ")", "Yes")
    assert not control_groups([field("( ) Yes", uncertain=True)], words, ())
    assert not control_groups([replace(field("( ) Yes"), page=2)], words, ())
    assert not control_groups([field("( ) No")], words, ())
    assert not control_groups([field("( ) Yes"), replace(field("( ) Yes"), region_id="other")], words, ())
    assert control_groups([field("( ) Yes")], words + words, ()) == {0: (0, 1)}
    assert control_groups([field("Confirm [ ]")], native("Confirm", "[]"), ()) == {1: (1,)}


@pytest.mark.parametrize(
    "change",
    [
        {"bbox": (25, 30, 30, 40)},
        {"bbox": (70, 10, 75, 20)},
        {"bbox": (1, 10, 5, 20)},
        {"source_region_id": "other"},
        {"page": 2},
    ],
)
def test_split_halves_need_verified_adjacency_and_a_common_source(change):
    ref = field("( ) Yes", bbox=(0, 0, 100, 50))
    words = [
        NativeWord("a", 1, "(", (10, 10, 15, 20), "s"),
        NativeWord("b", 1, ")", (25, 10, 30, 20), "s"),
        NativeWord("c", 1, "Yes", (31, 10, 45, 20), "s"),
    ]
    assert control_groups([ref], words, {1}) == {0: (0, 1)}
    words[1] = replace(words[1], **change)
    assert not control_groups([ref], words, {1})


def test_different_owners_and_competing_regions_do_not_license_pairs():
    words = [
        NativeWord("a", 1, "(", (10, 10, 15, 20)),
        NativeWord("b", 1, ")", (25, 10, 30, 20)),
        NativeWord("c", 1, "Yes"),
    ]
    first = field("[ ] Yes", bbox=(0, 0, 20, 30))
    second = ReferenceRegion("other", 1, "other", bbox=(20, 0, 50, 30))
    assert not control_groups([first], words, {1})
    assert not control_groups([first, second], words, {1})
    full = replace(first, bbox=(0, 0, 50, 30))
    assert not control_groups([full, second], words, {1})
    assert control_groups([full], words, {1}) == {0: (0, 1)}
    assert control_groups([replace(full, text="( )")], words[:2], {1}) == {0: (0, 1)}


@pytest.mark.parametrize("text", ("[ ]", "[]", "()", "( )"))
def test_single_bare_field_can_match_without_coordinates(text):
    ref = field(text)
    assert canonical_controls(ref, text) == "☐"
    assert control_groups([ref], native(text), ()) == {0: (0,)}
    assert control_groups([ref], native("(", ")"), ()) == {0: (0, 1)}
    assert not control_groups([ref], native("()", "[]"), ())
    assert not control_groups([ref], native("[x]"), ())


def test_adjacent_option_text_is_retained_exactly():
    ref = field("( ) DOE Federal Employee ( ) Other ( ) Meeting(s) ( ) Procurement-related")
    words = native("(", ")", "DOE", "Federal", "Employee()", "Other", "()Meeting(s)", "[]Procurement-related")
    assert control_groups([ref], words, ()) == {0: (0, 1)}
    assert attached_controls([ref], words, ()) == {
        4: "Employee ☐",
        6: "☐ Meeting(s)",
        7: "☐ Procurement-related",
    }
    assert attached_controls([field("( ) Professional")], native("()professional"), ()) == {
        0: "☐ professional"
    }


def test_attached_marks_are_not_inferred_from_an_unrelated_label_or_call():
    ref = field("Employee [ ] Other")
    assert not attached_controls([ref], native("Employee()", "Missing"), ())
    assert not attached_controls([ref], native("()", "()Unrelated"), ())
    assert not attached_controls([field("Employee() [ ] Other")], native("Employee()"), ())
    assert not attached_controls([field("[x] Other")], native("()Other"), ())
    assert not attached_controls([field("( ) Other")], native("[x]Other"), ())
    assert not attached_controls([field("( ) Other")], native("☑Other"), ())
    assert not attached_controls([field("( ) Other")], native("(", ")", "Other", "()Other"), ())


@pytest.mark.parametrize("ref", ["[ ]", "[]", "()", "( )"])
@pytest.mark.parametrize("prediction", [("[ ]",), ("[]",), ("()",), ("( )",), ("(", ")"), ("[", "]")])
def test_checkbox_symmetry_and_native_confidence_units(ref, prediction):
    from carp.word_alignment import align_words

    words = native(*prediction, "Yes", *prediction, "No")
    result = align_words([field(f"{ref} Yes {ref} No")], words)
    assert [x.unit_id for x in result.labels] == [x.unit_id for x in words]
    assert all(x.correctness == 1 for x in result.labels)
    assert not result.omissions
    assert len(result.reference_tokens) == 4
    assert result.reference_tokens[0].continuation_unit_ids == tuple(
        w.unit_id for w in words[1 : len(prediction)]
    )


def test_marks_are_required_and_checked_state_and_option_text_matter():
    from carp.word_alignment import align_words

    ref = field("Select [ ] Emergency assistance")
    missing = align_words([ref], native("Select", "Emergency", "assistance"))
    assert any(t.text == "☐" for t in missing.omissions)
    for mark in ("[x]", "☑", "☒", "(", "]"):
        result = align_words([ref], native("Select", mark, "Emergency", "assistance"))
        assert result.labels[1].correctness == 0
    assert align_words([ref], native("Select", "()emergency", "assistance")).labels[1].correctness == 0
    assert align_words([ref], native("Select", "()Emergency", "assistance")).labels[1].correctness == 1


def test_verified_interleaved_rows_keep_native_order_in_results():
    from carp.word_alignment import align_words

    refs = [
        ReferenceRegion(str(i), 1, f"[] Yes [] No {name}", "form_field", (0, i, 10, i + 1))
        for i, name in enumerate(("Lab", "International"))
    ]
    words = [
        NativeWord(str(i), 1, t, (x, y, x + 0.9, y + 0.9))
        for i, (x, y, t) in enumerate(
            [(x, y, t) for y in (0, 1) for x, t in enumerate(["()", "Yes", "()", "No"])]
            + [(5, 0, "Lab"), (5, 1, "International")]
        )
    ]
    result = align_words(refs, words, geometry_pages=[1])
    assert all(w.correctness == 1 for w in result.labels)
    assert result.labels[8].reference_ids == ("0",)
    assert result.form_order_unit_ids
    assert not align_words(refs, words).form_order_unit_ids


def test_column_first_grid_requires_whole_printed_option_rows():
    from carp.word_alignment import align_words

    ref = ReferenceRegion(
        "r",
        1,
        "<table><tr><td>[] East [] West<br>[] North [] South</td></tr></table>",
        "Table",
        (0, 0, 10, 10),
    )
    words = [
        NativeWord(str(i), 1, t, (x, y, x + 0.9, y + 0.8))
        for i, (x, y, t) in enumerate(
            [
                (x + offset, y, t)
                for x, y, name in [(0, 0, "East"), (0, 1, "North"), (5, 0, "West"), (5, 1, "South")]
                for offset, t in enumerate(("()", name))
            ]
        )
    ]
    result = align_words([ref], words, geometry_pages=[1])
    assert result.form_order_unit_ids
    assert all(w.correctness == 1 for w in result.labels)
    assert not align_words([ref], words[:-1], geometry_pages=[1]).form_order_unit_ids
