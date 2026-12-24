import pytest

from carp.study import blocks


def element(text, role="checkbox", top=0, bottom=1, **metadata):
    return dict(
        category="Text",
        content=text,
        source_category=role,
        bbox=[0, top, 1, top, 1, bottom, 0, bottom],
        **metadata,
    )


def pair(ref, pred, policy=blocks.BLOCK_POLICY):
    (row,) = blocks.label_page([ref], [pred], geometry_eligible=True, policy=policy)
    return row


@pytest.mark.parametrize(
    ("mark", "selected"),
    [
        (m, True)
        for m in (
            "[x]",
            "[ x ]",
            "[X]",
            "[  x  ]",
            "[ X ]",
            "[❌]",
            "[√]",
            "[ ✔️ ]",
            "☑",
            "☒",
            "☑️",
            "[✓]",
            "[✗]",
            "[✘]",
        )
    ]
    + [(m, False) for m in ("[]", "[ ]", "[     ]", "☐", "▢", "□")],
)
def test_control_spelling_position_and_presence(mark, selected):
    ref, pred = element(f"{mark} Accept"), element("Accept [ ]", "paragraph")
    assert blocks.control_states([ref], [pred]) == ([selected], [False])
    for left, right in ((ref, pred), (ref, element("Accept")), (element("Accept"), ref)):
        row = pair(left, right)
        assert row["correctness"] == 1
        assert row["reference_characters"] == row["prediction_characters"] == len("Accept")
    assert ref["content"] == f"{mark} Accept"


def test_preserve_legacy_state_penalty_and_label_errors():
    ref = element("[x] Amount 500")
    assert pair(ref, element("Amount 500"), blocks.FORM_GROUPS_POLICY)["correctness"] < 0.95
    assert pair(ref, element("Amount 900 []"))["correctness"] < 0.95
    assert pair(ref, element("📝 Amount 500"))["correctness"] < 0.95


@pytest.mark.parametrize("selected", [True, False])
def test_structured_selection_without_glyph(selected):
    ref, pred = element("Accept", selected=selected), element("Accept", selected=not selected)
    assert blocks.control_states([ref], [pred]) == ([selected], [not selected])
    assert pair(ref, pred)["correctness"] == 1


def test_partial_selection_metadata_preserves_the_known_answer_and_missing_position():
    ref = element("[ ] Yes [x] No")
    pred = element("Yes No", selection_marks=[{}, {"selected": True}])
    assert blocks.control_states([ref], [pred]) == ([False, True], [None, True])
    assert pair(ref, pred)["correctness"] == 1


def test_merge_keeps_order_and_answers():
    refs = [element("☐ North", bottom=0.5), element("South [x]", top=0.5)]
    pred = element("North [x] [] South", "paragraph")
    assert blocks.control_states(refs, [pred]) == ([False, True], [True, False])
    (row,) = blocks.label_page(refs, [pred], geometry_eligible=True)
    assert row["correctness"] == 1
    assert row["reference_indices"] == [0, 1]


def test_marker_only_keeps_its_association_but_gets_no_text_credit():
    row = pair(element("☐"), element("☑"))
    assert row["reference_index"] == 0
    assert row["correctness"] is None
    assert row["reason"] == "unscored_checkbox"


def test_checkbox_x_requires_exact_other_words():
    ref, pred = element("[x] Mark your choice with an X"), element("X Mark your choice with an X")
    assert blocks.control_states([ref], [pred]) == ([True], [True])
    row = pair(ref, pred)
    assert row["correctness"] == 1
    assert row["prediction_characters"] == len("Mark your choice with an X")
    for other in (
        "X Mark your choice with an O",
        "Mark your choice with an X X",
        "Mark your choice with an X",
    ):
        assert blocks.control_states([ref], [element(other)]) == ([True], [])


@pytest.mark.parametrize(
    ("role", "text"),
    [
        ("form_field", "parameter[x]"),
        ("form_field", "a[x]"),
        ("form_field", "A[]B"),
        ("form", "`a[]`"),
        ("math", "☐ x"),
        ("code", "array = []"),
        ("paragraph", "[ ] literal"),
        ("list_item", "✓ Test"),
        ("list_item", "☑ Test"),
        ("form_field", "◯ Yes ☐ No"),
    ],
)
def test_noncontrols_remain_visible(role, text):
    assert blocks.control_states([element(text, role)], [element("Test")]) is None


def test_table_preserves_labels_and_detects_nested_square_variants():
    def table(text):
        return dict(element(f"<table><tr><td>{text}</td></tr></table>", "table"), category="Table")

    ref, pred = table("☐ A<br>☐ B"), table("☑ A<br>▫ B")
    assert blocks.control_states([ref], [pred]) == ([False, False], [True, False])
    assert pair(ref, pred)["correctness"] == 1
    assert pair(ref, table("☑ A<br>▫ C"))["correctness"] < 0.95


@pytest.mark.parametrize(("left", "right"), [("☐ Yes", "[x]"), ("[x]", "☐ Yes")])
def test_missing_or_extra_label_is_still_scored(left, right):
    row = pair(element(left), element(right))
    assert row["reference_index"] == 0
    assert row["correctness"] == 0


def test_structured_selection_without_glyph_or_label():
    ref, pred = element("", selected=True), element("", selected=False)
    row = pair(ref, pred)
    assert blocks.control_states([ref], [pred]) == ([True], [False])
    assert row["reference_index"] == 0
    assert row["correctness"] is None and row["reason"] == "unscored_checkbox"


@pytest.mark.parametrize(("label", "correct"), [("North", True), ("South", False)])
def test_split_marker_does_not_escape_label_errors(label, correct):
    ref = element("☐ North")
    parts = [element("☑", bottom=0.5), element(label, top=0.5)]
    marker, text = blocks.label_page([ref], parts, geometry_eligible=True)
    assert marker["reference_index"] == text["reference_index"] == 0
    assert marker["correctness"] is None and marker["reason"] == "unscored_checkbox"
    assert (text["correctness"] == 1) is correct


@pytest.mark.parametrize("tag", ["th", "td"])
def test_table_tick_heading_is_printed_guidance_not_a_checked_option(tag):
    def answer(mark, heading="√"):
        html = (
            f'<table><tr><{tag} colspan="2">{heading}</{tag}></tr>'
            "<tr><th>Yes</th><th>No</th></tr>"
            f"<tr><td>{mark}</td><td>[ ]</td></tr></table>"
        )
        return dict(element(html, "table"), category="Table")

    ref, pred = answer("[ ]"), answer("[x]")
    assert blocks.control_states([ref], [pred]) == ([False, False], [True, False])
    assert pair(ref, pred)["correctness"] == 1
    assert pair(ref, answer("[x]", ""))["correctness"] < 0.95


@pytest.mark.parametrize("options", ["( ) Yes<br>( ) No", "Yes ( )<br>No ( )", "● Yes<br>○ No"])
def test_table_round_controls_keep_the_square_reference(options):
    def table(content):
        return dict(element(f"<table><tr><td>{content}</td></tr></table>", "table"), category="Table")

    ref, pred = table("[ ] Yes<br>[ ] No"), table(options)
    assert blocks.control_states([ref], [pred]) is None
    assert pair(ref, pred) == pair(ref, pred, blocks.FORM_GROUPS_POLICY)
    assert pair(ref, pred)["correctness"] < 0.95


@pytest.mark.parametrize(
    ("role", "left", "right", "states"),
    [
        ("checkbox", "[x]Yes", "Yes[]", ([True], [False])),
        ("checkbox", "[x]Yes", "Yes", ([True], [])),
        ("checkbox", "Yes", "Yes[]", ([], [False])),
        ("checkbox", "☑Yes", "Yes☐", ([True], [False])),
        ("checkbox", "[✗]Yes", "Yes[     ]", ([True], [False])),
        ("checkbox", "☑️Yes", "Yes☐", ([True], [False])),
        ("form_field", "[x] Yes", "Yes[]", ([True], [False])),
        ("form_field", "[ ] Yes", "Yes[x]", ([False], [True])),
        ("form_field", "Yes[]", "[x] Yes", ([False], [True])),
    ],
)
def test_attached_mark_needs_a_checkbox_role_or_separate_printed_mark(role, left, right, states):
    ref, pred = element(left, role), element(right, "paragraph")
    assert blocks.control_states([ref], [pred]) == states
    row = pair(ref, pred)
    assert row["correctness"] == 1
    assert row["prediction_characters"] == row["reference_characters"] == len("Yes")
    assert pair(ref, pred, blocks.FORM_GROUPS_POLICY)["correctness"] < 1


@pytest.mark.parametrize(
    ("role", "left", "right"),
    [
        ("checkbox", "[x] Yes", "a[x]"),
        ("checkbox", "[x] Yes", "parameter[x]"),
        ("checkbox", "parameter[x]", "parameter"),
        ("checkbox", "[x] Yes", "A[]B"),
        ("checkbox", "[x] Yes", "total = amount[x]"),
        ("checkbox", "[x] Yes", "charge[x] + 5"),
        ("checkbox", "[x] Yes", "`charge[x]`"),
        ("checkbox", "[x] Yes", "$[x]Yes$"),
        ("form_field", "parameter[x]", "parameter"),
        ("form_field", "[x]Yes", "Yes[]"),
        ("form_field", "Yes", "Yes[]"),
        ("paragraph", "[x] Yes", "Yes[]"),
    ],
)
def test_attached_marks_do_not_excuse_literal_indices_or_unconfirmed_fields(role, left, right):
    ref, pred = element(left, role), element(right, "paragraph")
    assert blocks.control_states([ref], [pred]) is None
    assert pair(ref, pred)["correctness"] < 1


def test_escaped_markdown_boxes_with_breaks_leave_no_backslash_in_the_score():
    ref = element("☐ East ☐ West")
    pred = element(r"\[ ] East<br/>\[x] West", "paragraph")
    assert blocks.control_states([ref], [pred]) == ([False, False], [False, True])
    assert pair(ref, pred)["correctness"] == 1


def test_inline_code_and_escaped_fill_ins_do_not_mask_adjacent_checkboxes():
    ref = element("[ ] Next")
    pred = element(r"[x] Next `tool` \[\_\_\_]", "paragraph")
    assert blocks.control_states([ref], [pred]) == ([False], [True])
    assert pair(ref, pred)["correctness"] < 1
    assert blocks.control_states([ref], [element("`[x]` Next")]) is None


def test_failed_bare_x_candidate_cannot_change_another_position():
    ref = element("<table><tr><th>√</th><td>☐</td><td>Accept</td></tr></table>", "form_field")
    pred = element("X X Accept", "paragraph")
    assert blocks.control_states([ref], [pred]) == ([False], [])
    assert pair(ref, pred)["correctness"] < 1
