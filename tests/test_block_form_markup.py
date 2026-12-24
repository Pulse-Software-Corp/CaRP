import pytest

from carp.study.blocks import VERIFIED_ROWS_POLICY, WORD_SPLIT_POLICY, label_page, normalized


def line(text, top=0, bottom=1, role="form_field"):
    return dict(
        category="Text", content=text, source_category=role, bbox=[0, top, 1, top, 1, bottom, 0, bottom]
    )


def test_form_projection_preserves_answers_and_scoring_threshold():
    refs = [
        line("Statement", 0, 0.2, "section_header"),
        line("Part 1", 0.2, 0.4, "section_header"),
        line("Total relief for this period\n£ A", 0.4, 0.7),
        line("Net payments for this period\n£ B", 0.7, 1),
    ]
    raw = (
        "## Statement\n### Part 1\nTotal relief for this period: £ [___] A\n"
        "Net payments for this period: £ [___] B"
    )
    pred = line(raw, role="paragraph")
    (prev,) = label_page(refs, [pred], geometry_eligible=True, policy=WORD_SPLIT_POLICY)
    (row,) = label_page(refs, [pred], geometry_eligible=True)
    assert row["reference_indices"] == prev["reference_indices"] == [0, 1, 2, 3]
    assert (
        row["prediction_text"]
        == "Statement Part 1 Total relief for this period: £ A Net payments for this period: £ B"
    )
    assert prev["correctness"] < 0.95 < row["correctness"] < 1
    assert pred["content"] == raw
    pred["content"] = raw.replace("[___] B", "9000 B")
    (wrong,) = label_page(refs, [pred], geometry_eligible=True)
    assert wrong["correctness"] < 0.95 and "9000" in wrong["prediction_text"]


def test_single_field_display_uses_the_scored_projection():
    ref, pred = line("Account holder"), line("**Account holder**: [___]", role="paragraph")
    assert normalized(pred, reference=ref) == "Account holder:"
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert row["prediction_characters"] == len("Account holder:")
    assert row["correctness"] == pytest.approx(len("Account holder") / len("Account holder:"))


@pytest.mark.parametrize(
    ("label", "raw", "role"),
    [
        ("Name", "Name: [___]", "paragraph"),
        ("Name", "Name: [___]", "code"),
        ("Name [___]", "Name: [___]", "form_field"),
        ("Name", "Different: [___]", "form_field"),
        ("Name", "Name: [___] [___]", "form_field"),
        ("Name", "Name: [ ]", "form_field"),
        ("Name", "Name: [x]", "form_field"),
        ("Name", "Name: [123]", "form_field"),
        ("Name", "Name: [___](url)", "form_field"),
    ],
)
def test_ambiguous_or_literal_marks_are_preserved(label, raw, role):
    pred = line(raw, role="paragraph")
    assert normalized(pred, reference=line(label, role=role)) == normalized(pred)


@pytest.mark.parametrize(
    "predicted",
    ["[ ] Accept", "☐ Accept", "Accept ▢", "Accept", "**[ ]** Accept", "Accept<br/>[ ]", "<b>☐</b> Accept"],
)
def test_empty_box_position_and_count_do_not_grade_the_label(predicted):
    ref, pred = line("Accept [ ]", role="checkbox"), line(predicted, role="paragraph")
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == 1
    assert row["reference_characters"] == row["prediction_characters"] == len("Accept")
    assert normalized(ref) == "Accept ☐"
    assert pred["content"] == predicted


def test_only_remove_empty_controls_after_selecting_complete_readings():
    ref = dict(line("Choice [ ]"), alternatives=["Accept [ ]"])
    (row,) = label_page([ref], [line("[ ] Accept")], geometry_eligible=True)
    assert row["correctness"] == 1 and row["reading"] == 1

    refs = [line("Yes [ ]", 0, 0.5), line("No [ ]", 0.5, 1)]
    (merged,) = label_page(refs, [line("☐ Yes ☐ No")], geometry_eligible=True)
    assert merged["reference_text"] == merged["prediction_text"] == "Yes No"
    assert merged["reference_indices"] == [0, 1]

    parts = [line("☐ Yet", 0, 0.5), line("☐ No", 0.5, 1)]
    rows = label_page([line("Yes [ ] No [ ]")], parts, geometry_eligible=True)
    for row in rows:
        assert row["group_text"] == "Yet No"
        assert row["correctness"] == pytest.approx(1 - 1 / len("Yes No"))


@pytest.mark.parametrize(
    ("ref", "pred"),
    [
        (line("☐", role="checkbox"), line("")),
        (line("[ ] <br>"), line("")),
        (line("Accept [ ]"), line("☑ Accept")),
        (line("Yes [ ] No [ ]"), line("( ) Yes ( ) No")),
        (line("Yes [x] No [ ]"), line("Yes [x] No")),
        (line("Yes ● No [ ]"), line("Yes ● No")),
        (line("Yes (●) No [ ]"), line("Yes (●) No")),
        (dict(line("Accept [ ]"), selected=True), line("Accept")),
        (line("Accept [ ]"), dict(line("Accept"), selection_marks=[{"selected": True}])),
        (line("Accept [ ]", role="paragraph"), line("Accept")),
        (line("Accept [ ]", role="table"), line("Accept")),
        (line("Accept [ ]"), line("Accept", role="code")),
        (line("A[]B"), line("A B")),
        (line("A [ ] B"), line("A[] B")),
        (line("Accept"), line("Accept ☐")),
    ],
)
def test_v22_literal_or_selected_boxes_keep_the_full_reading(ref, pred):
    (row,) = label_page([ref], [pred], geometry_eligible=True, policy="form_groups_v22")
    assert row["reference_characters"] == len(normalized(ref))
    assert row["prediction_characters"] == len(normalized(pred))
    assert (row["correctness"] == 1) == (normalized(ref) == normalized(pred))


@pytest.mark.parametrize(
    "policy",
    [WORD_SPLIT_POLICY, "word_groups_v14", "table_rows_v15", "block_spacing_v16", "local_blocks_v17"],
)
def test_empty_controls_preserve_legacy_block_comparison(policy):
    (row,) = label_page([line("Yes [ ]")], [line("[ ] Yes")], geometry_eligible=True, policy=policy)
    assert row["correctness"] < 1


@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("Name", "**Name** [___]"),
        ("Current employer", "Current employer\n[_____]"),
        ("Street City", "Street [___]\nCity [___]"),
        ("Start DD MM YYYY", "Start DD MM YYYY\nDD [___]\nMM [___]\nYYYY [___]"),
        ("End MM DD YYYY", "End MM DD YYYY\nMM [___] DD [___] YYYY [___]"),
    ],
)
def test_unambiguous_input_lines_keep_the_label_once(field, raw):
    ref, pred = line(field), line(raw, role="paragraph")
    (old,) = label_page([ref], [pred], geometry_eligible=True, policy=VERIFIED_ROWS_POLICY)
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert old["correctness"] < 1
    assert row["correctness"] == 1
    assert normalized(pred, reference=ref) == normalized(ref)
    assert pred["content"] == raw


@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("Name", "Name [___] [___]"),
        ("Name", "Name [___] Smith"),
        ("Name", "Name [x]"),
        ("Street City", "Street [___]\nState [___]"),
        ("Start DD MM YYYY", "Start DD MM YYYY\nDD [___]\nMM [___]"),
        ("Start DD MM YYYY", "Start DD MM YYYY\nMM [___] DD [___] YYYY [___]"),
        ("Start DD MM YYYY", "Start DD MM YYYY\nDD [___] MM [___] YYYY [2027]"),
        ("Start DD MM YYYY", "Start DD MM YYYY\nDD [___] MM [___] YYYY [ ]"),
    ],
)
def test_real_values_and_incomplete_date_templates_stay_visible(field, raw):
    pred = line(raw, role="paragraph")
    assert normalized(pred, reference=line(field)) == normalized(pred)


def test_repeated_field_labels_cannot_identify_a_blank_response():
    refs = [line("Name", 0, 0.5), line("Name", 0.5, 1)]
    (row,) = label_page(refs, [line("Name [___]\nName")], geometry_eligible=True)
    assert row["correctness"] < 1 and "[ ]" in row["prediction_text"]


def test_selected_alternative_controls_which_label_can_own_the_blank():
    ref = dict(line("Initials"), alternatives=["Signature"])
    pred = line("Signature [___]")
    (row,) = label_page([ref], [pred], geometry_eligible=True)
    assert row["correctness"] == 1 and row["reading"] == 1
    (old,) = label_page([ref], [pred], geometry_eligible=True, policy=VERIFIED_ROWS_POLICY)
    assert old["correctness"] < 1
