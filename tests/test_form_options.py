from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, role="form_field", top=0, bottom=1):
    box = [0, top, 1, top, 1, bottom, 0, bottom]
    return dict(page=1, content=text, source_category=role, category="Text", bbox=box)


def table(*rows, top=0):
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return dict(item(f"<table><tbody>{body}</tbody></table>", "table", top), category="Table")


@pytest.mark.parametrize(
    "ref,preds,expected",
    [
        (
            item("Pick a colour\n[ ] Orange [ ] Red"),
            [table(["<b>Pick a colour</b>", "", "Orange", "", "Red"])],
            "Pick a colour Orange Red",
        ),
        (
            item("Pick a colour\nOrange [ ]\nRed [ ]"),
            [item("Pick a colour", "paragraph", 0, 0.4), table(["Orange", ""], ["Red", ""], top=0.4)],
            "Pick a colour Orange Red",
        ),
        (
            item("Available?\nToday ☐ Yes ☐ No\nTomorrow ☐ Yes ☐ No"),
            [
                item("Available?", "paragraph", 0, 0.3),
                table(["Today", "Yes", "No"], ["Tomorrow", "Yes", "No"], top=0.3),
            ],
            "Available? Today Yes No Tomorrow Yes No",
        ),
    ],
)
def test_cell_positions_explain_every_control_in_reading_order(ref, preds, expected):
    before = deepcopy((ref, preds))
    old = blocks.label_page([ref], preds, geometry_eligible=True, policy=blocks.VERIFIED_ROWS_POLICY)
    result = blocks.label_page([ref], preds, geometry_eligible=True)
    for prior, row in zip(old, result, strict=True):
        assert prior["correctness"] < 1 and row["correctness"] == 1
        assert prior["reference_index"] == row["reference_index"] == 0
        assert row["reference_characters"] == len(expected)
        if len(preds) > 1:
            assert row["group_text"] == expected
    assert before == (ref, preds)


def test_broken_prompt_stays_wrong_when_the_choices_are_identifiable():
    ref = item("Pick a colour\n[ ] Orange [ ] Red")
    pred = table(["Return an invoice", "", "Orange", "", "Red"])
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True)
    assert row["reference_characters"] == len("Pick a colour Orange Red")
    assert row["correctness"] < 0.95


@pytest.mark.parametrize(
    "ref,pred",
    [
        (item("[ ] Orange [ ] Red"), table(["", "Red", "", "Orange"])),
        (item("[ ] Orange [ ] Red"), table(["Orange", "Red"])),
        (item("[ ] Orange [ ] Red"), table(["", "Orange", "Red", ""])),
        (item("[ ] Orange [ ] Red"), table(["", "Orange", "<input checked>", "Red"])),
        (item("[ ] Orange [ ] Red"), table(["☑", "Orange", "", "Red"])),
        (item("[ ] Orange [ ] Red"), table(["", "Orange", "●", "Red"])),
        (item("[ ] Orange [ ] Red"), dict(table(["", "Orange", "", "Red"]), selected=True)),
        (item("[ ] Orange [ ] Red", "paragraph"), table(["", "Orange", "", "Red"])),
        (item("[ ] Orange [ ] Red", "table"), table(["", "Orange", "", "Red"])),
        (item("[ ] Orange [ ] Red", "code"), table(["", "Orange", "", "Red"])),
        (item("[ ] Orange [ ] Red ( ) Blue"), table(["", "Orange", "", "Red"])),
        (item("[x] Blue [ ] Orange [ ] Red"), table(["", "Orange", "", "Red"])),
        (item("[ ] Red [ ] Red"), table(["", "Red", "", "Red"])),
        (item("[ ] Red"), table(["", "Red"])),
        (item("Today [ ] Yes [ ] No"), table(["Today", "Yes", "No"])),
        (
            item("Today ☐ Yes ☐ No Tomorrow ☐ Yes ☐ No"),
            table(["Today", "Yes", "No"], ["Tomorrow", "No", "Yes"]),
        ),
    ],
)
def test_v22_unproven_tables_keep_the_original_scoring(ref, pred):
    old = blocks.label_page([ref], [pred], geometry_eligible=True, policy=blocks.VERIFIED_ROWS_POLICY)
    assert blocks.label_page([ref], [pred], geometry_eligible=True, policy="form_groups_v22") == old


@pytest.mark.parametrize(("index", "expected"), [(1, [True, False]), (3, [False, True])])
def test_selected_cell_keeps_its_option_index_outside_the_text_score(index, expected):
    ref = item("Pick a colour\n[ ] Orange [ ] Red")
    pred = table(["Pick a colour", "", "Orange", "", "Red"])
    pred["cells"] = [{} for _ in range(5)]
    pred["cells"][index]["selected"] = True
    (old,) = blocks.label_page([ref], [pred], geometry_eligible=True, policy=blocks.FORM_GROUPS_POLICY)
    assert old["correctness"] < 1
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == 1
    assert blocks.control_states([ref], [pred]) == ([False, False], expected)


def test_misaligned_cell_flags_are_not_assigned_to_a_neighbor():
    ref = item("Pick a colour\n[ ] Orange [ ] Red")
    pred = table(["Pick a colour", "", "Orange", "", "Red"])
    for flags in [[{}, {"selected": True}], [{}, {}, {"selected": True}, {}, {}]]:
        pred["cells"] = flags
        assert blocks.control_states([ref], [pred]) is None
        (row,) = blocks.label_page([ref], [pred], geometry_eligible=True)
        assert row["correctness"] < 1


def test_native_table_states_respect_visible_marks_and_cell_order():
    ref = table(["[x] Orange", "[ ] Red"])
    pred = table(["[x] Orange", "Red"])
    pred["cells"] = [{"selected": True}, {"selected": False}]
    before = deepcopy(pred)
    assert blocks.control_states([ref], [pred]) == ([True, False], [True, False])
    assert pred == before
    pred["cells"][1]["selected"] = True
    assert blocks.control_states([ref], [pred]) == ([True, False], [True, True])
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == 1


@pytest.mark.parametrize("selected", [False, True])
def test_v22_empty_cell_uses_provider_selection_state(selected):
    ref = item("Pick a colour\n[ ] Orange [ ] Red")
    pred = table(["<b>Pick a colour</b>", "", "Orange", "", "Red"])
    pred["cells"] = [{}, {"selected": selected}, {}, {}, {}]
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True, policy=blocks.FORM_GROUPS_POLICY)
    assert row["correctness"] == pytest.approx(6 / 7 if selected else 1)


@pytest.mark.parametrize("cells", [[{"selected": False}], [{}, {}], [None, {}, {}, {}, {}]])
@pytest.mark.parametrize("policy", [blocks.FORM_GROUPS_POLICY, blocks.BLOCK_POLICY])
def test_incomplete_unselected_metadata_preserves_an_empty_layout(cells, policy):
    ref = item("Pick a colour\n[ ] Orange [ ] Red")
    pred = table(["Pick a colour", "", "Orange", "", "Red"])
    pred["cells"] = cells
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True, policy=policy)
    assert row["correctness"] == 1


def test_several_printed_fields_can_share_one_table_without_marks():
    refs = [item("[x] North", bottom=0.5), item("South [ ]", top=0.5)]
    pred = table(["North", "South"])
    assert blocks.control_states(refs, [pred]) == ([True, False], [])
    (row,) = blocks.label_page(refs, [pred], geometry_eligible=True)
    assert row["reference_text"] == row["prediction_text"] == "North South"
    assert row["correctness"] == 1


def test_selected_headers_and_prompts_cannot_shift_table_answers():
    def grid(option):
        raw = f"<table><tr><th>Answer</th><th>Yes</th></tr><tr><td>Choose</td><td>{option}</td></tr></table>"
        return dict(item(raw, "table"), category="Table")

    ref, pred = grid("[ ]"), grid("")
    pred["cells"] = [{"selected": True}, {}, {"selected": True}, {"selected": False}]
    assert blocks.control_states([ref], [pred]) == ([False], [False])
    pred["cells"][3]["selected"] = True
    assert blocks.control_states([ref], [pred]) == ([False], [True])
    pred["cells"].pop()
    assert blocks.control_states([ref], [pred]) == ([False], [])


def test_explicit_unchecked_options_are_distinct_from_missing_states():
    ref = item("Pick a colour\n[x] Orange [ ] Red")
    pred = table(["Pick a colour", "", "Orange", "", "Red"])
    pred["cells"] = [{}, {"selected": False}, {}, {"selected": False}, {}]
    assert blocks.control_states([ref], [pred]) == ([True, False], [False, False])
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == 1
    pred["cells"] = [{"selected": False}, {}, {}, {}, {}]
    assert blocks.control_states([ref], [pred]) == ([True, False], [])
    pred["cells"] = [{}, {"selected": False}]
    assert blocks.control_states([ref], [pred]) == ([True, False], [])
