from copy import deepcopy

import pytest

from carp.study.blocks import ENCLOSED_FORM_POLICY, FORM_POLICY, PADDING_POLICY, label_page


def block(text, bounds, **extra):
    x, y, right, bottom = bounds
    return dict(
        content=text,
        bbox=[x, y, right, y, right, bottom, x, bottom],
        **({"page": 1, "category": "Text"} | extra),
    )


def print_line(text, box):
    x, y, right, bottom = box
    step = (right - x) / len(text)
    return [
        (
            char,
            (x + i * step + 0.0002, y + 0.001, x + (i + 1) * step - 0.0002, bottom - 0.001),
            (x + i * step, y, x + (i + 1) * step, bottom),
        )
        for i, char in enumerate(text)
        if not char.isspace()
    ]


def full_name():
    ref = block("Full name", (0.077, 0.336, 0.441, 0.375), source_category="form_field")
    label = block("Full name", (0.0677, 0.3326, 0.1429, 0.3478), confidence=0.19)
    response = block("", (0.0695, 0.3518, 0.438, 0.3777), confidence=0.99)
    glyphs = print_line("Full name", (0.077, 0.3354, 0.1404, 0.3474))
    return ref, label, response, glyphs


def score(refs, preds, glyphs, **kwargs):
    snapshot = deepcopy((refs, preds, glyphs))
    rows = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, **kwargs)
    assert (refs, preds, glyphs) == snapshot
    return rows


def test_label_is_scored_while_blank_response_stays_unscored():
    ref, label, response, glyphs = full_name()
    printed, blank = score([ref], [label, response], glyphs)
    assert [printed, blank] == score([ref], [label, response], glyphs, policy=FORM_POLICY)
    assert printed["reason"] == "form_label_match"
    assert printed["reference_index"] == 0 and printed["correctness"] == 1
    evidence = printed["form_evidence"]
    assert evidence["field_index"] == 0 and evidence["response_indices"] == [1]
    assert evidence["field_iou"] == printed["best_iou"] < 0.1
    assert evidence["label_iou"] >= 0.5
    assert blank["best_iou"] > 0.5
    assert blank["reason"] == "form_response_area"
    assert blank["reference_index"] is None and blank["correctness"] is None
    assert blank["form_evidence"] == evidence
    assert blank["prediction_characters"] == 0 and blank["reference_characters"] is None
    assert "group_members" not in blank and "group_members" not in printed


def test_single_label_without_response_and_case_sensitive_scoring():
    ref, label, _, glyphs = full_name()
    (right,) = score([ref], [label], glyphs)
    (wrong,) = score([ref], [dict(label, content="full name", confidence=0.999)], glyphs)
    assert right["correctness"] == 1 and wrong["correctness"] == pytest.approx(8 / 9)
    assert right["form_evidence"] == wrong["form_evidence"]
    assert wrong["form_evidence"]["response_indices"] == []
    assert wrong["reference_index"] == 0 and wrong["reason"] == "form_label_match"
    (alt,) = score([dict(ref, alternatives=["full name"])], [dict(label, content="full name")], glyphs)
    assert alt["reading"] == 1 and alt["correctness"] == 1


def test_multiple_printed_blocks_get_one_reading_in_native_order():
    ref = block(
        "**Your previous address**\nOnly fill this in if you moved",
        (0.526, 0.52, 0.915, 0.638),
        source_category="form_field",
    )
    line1 = (0.526, 0.520, 0.676, 0.532)
    line2 = (0.526, 0.538, 0.756, 0.550)
    title = block("Your previous address", line1)
    instruction = block("Only fill this in if you moved", line2)
    response = block("", (0.526, 0.557, 0.915, 0.634))
    glyphs = print_line(instruction["content"], line2) + print_line(title["content"], line1)
    old = score([ref], [title, instruction, response], glyphs, policy=PADDING_POLICY)
    assert all(row["reason"] == "consecutive_split_match" for row in old)
    assert old[-1]["group_members"] == [0, 1, 2]
    a, b, blank = score([ref], [title, instruction, response], glyphs)
    for row in (a, b):
        assert row["reason"] == "form_label_match" and row["correctness"] == 1
        assert row["group_members"] == [0, 1]
        assert row["group_text"] == "Your previous address Only fill this in if you moved"
        assert row["group_iou"] == row["form_evidence"]["label_iou"]
        assert row["form_evidence"]["response_indices"] == [2]
    assert blank["reason"] == "form_response_area" and blank["correctness"] is None
    out_of_order = score([ref], [instruction, title, response], glyphs)
    assert all(0 <= row["correctness"] < 1 for row in out_of_order[:2])


@pytest.mark.parametrize(
    "problem",
    [
        "missing_value",
        "extra_value",
        "missing_glyph",
        "wrong_case",
        "missed_label",
        "hallucinated_answer",
        "printed_in_blank",
        "value_outside_prediction",
        "wrong_page",
        "duplicate",
        "competing_reference",
        "noncontiguous",
        "different_category",
        "uncertain",
        "table",
        "figure",
        "invalid_box",
        "oversized",
    ],
)
def test_field_rule_abstains_on_insufficient_or_ambiguous_evidence(problem):
    ref, label, response, glyphs = full_name()
    refs = [ref]
    preds = [label, response]
    if problem == "missing_value":
        ref["content"] = "Full name Jane"
    if problem == "extra_value":
        glyphs.extend(print_line("Jane", (0.09, 0.356, 0.12, 0.366)))
    if problem == "missing_glyph":
        glyphs.pop()
    if problem == "wrong_case":
        glyphs[0] = ("f", *glyphs[0][1:])
    if problem == "missed_label":
        preds.pop(0)
    if problem == "hallucinated_answer":
        response["content"] = "Jane Doe"
    if problem == "value_outside_prediction":
        preds.pop()
        ref["content"] = "Full name Jane"
        glyphs.extend(print_line("Jane", (0.09, 0.356, 0.12, 0.366)))
    if problem == "printed_in_blank":
        ref["content"] = "Full name Jane"
        glyphs.extend(print_line("Jane", (0.09, 0.356, 0.12, 0.366)))
    if problem == "wrong_page":
        label["page"] = 2
    if problem == "duplicate":
        preds.insert(1, dict(label))
    if problem == "competing_reference":
        refs.append(block("Full name", (0.078, 0.331, 0.18, 0.348)))
    if problem == "noncontiguous":
        preds.insert(1, block("unrelated", (0.6, 0.6, 0.7, 0.7)))
    if problem == "different_category":
        ref["source_category"] = "paragraph"
    if problem == "uncertain":
        ref["uncertain"] = True
    if problem == "table":
        label["category"] = "Table"
    if problem == "figure":
        label["category"] = "Figure"
    if problem == "invalid_box":
        label["bbox"] = None
    if problem == "oversized":
        preds[0] = block("Full name", (0.077, 0.336, 0.438, 0.35))
    assert score(refs, preds, glyphs) == score(refs, preds, glyphs, policy=PADDING_POLICY)


def test_other_fields_and_regular_matches_keep_their_own_reference_indices():
    ref, label, response, glyphs = full_name()
    other = block("Start date YYYY", (0.077, 0.756, 0.182, 0.797), source_category="form_field")
    line = (0.077, 0.756, 0.175, 0.768)
    date = block("Start date YYYY", line)
    ordinary = block("Other details", (0.61, 0.49, 0.89, 0.51))
    glyphs += print_line("Start date YYYY", line)
    rows = score([ordinary, ref, other], [date, ordinary, label, response], glyphs)
    assert [r["reference_index"] for r in rows] == [2, 0, 1, None]
    assert rows[0]["reason"] == rows[2]["reason"] == "form_label_match"
    assert rows[1]["reason"] == "reciprocal_iou_ge_0_5_nonoverlapping_match"
    assert rows[2]["form_evidence"]["response_indices"] == [3]


def test_earlier_policy_missing_glyphs_and_unverified_coordinates():
    ref, label, response, glyphs = full_name()
    refs, preds = [ref], [label, response]
    previous = score(refs, preds, glyphs, policy=PADDING_POLICY)
    assert previous == score(refs, preds, None) == score(refs, preds, [])
    assert all(row["correctness"] is None for row in previous)
    denied = label_page(refs, preds, geometry_eligible=False, page_glyphs=glyphs)
    assert all(row["reason"] == "geometry_frame_not_verified" for row in denied)
    assert all(row["correctness"] is None for row in denied)


def test_normal_full_field_match_takes_precedence():
    ref, _, _, glyphs = full_name()
    prediction = dict(ref)
    old = score([ref], [prediction], glyphs, policy=PADDING_POLICY)
    assert old == score([ref], [prediction], glyphs)
    assert old[0]["reason"] == "reciprocal_iou_ge_0_5_nonoverlapping_match"


def test_printed_date_template_is_part_of_the_score_even_in_a_different_pdf_stream_order():
    ref = block("Date of birth DD MM YYYY", (0.077, 0.384, 0.311, 0.423), source_category="form_field")
    template = print_line("DD MM YYYY", (0.167, 0.384, 0.245, 0.396))
    title = print_line("Date of birth", (0.077, 0.384, 0.157, 0.396))
    prediction = block("Date of birth", (0.077, 0.384, 0.245, 0.396))
    (missing,) = score([ref], [prediction], template + title)
    assert missing["reason"] == "form_label_match"
    assert missing["correctness"] == pytest.approx(len("Date of birth") / len(ref["content"]))
    full = dict(prediction, content=ref["content"])
    (complete,) = score([ref], [full], template + title)
    assert complete["correctness"] == 1
    assert complete["form_evidence"] == missing["form_evidence"]


def test_empty_prediction_on_the_label_is_not_a_blank_response():
    ref, label, response, glyphs = full_name()
    response["bbox"] = label["bbox"]
    (result,) = score([ref], [response], glyphs)
    assert result["reference_index"] is None and result["correctness"] is None
    assert "form_evidence" not in result


def test_quantization_margin_covers_only_a_fraction_of_the_terminal_glyph():
    ref, _, _, glyphs = full_name()
    _, (left, _, right, _), _ = glyphs[-1]
    center = (right + left) / 2
    slight = block("Full name", (0.077, 0.336, center - 0.0005, 0.347))
    clipped = block("Full name", (0.077, 0.336, left, 0.347))
    (accepted,) = score([ref], [slight], glyphs)
    (rejected,) = score([ref], [clipped], glyphs)
    assert accepted["reason"] == "form_label_match"
    assert rejected["reference_index"] is None and rejected["correctness"] is None


def enclosed_name():
    label = (0.049, 0.211, 0.214, 0.220)
    ref = block("1. Name (Last, First, Middle)", label, source_category="form_field")
    prediction = block(ref["content"], (0.042, 0.207, 0.747, 0.269), confidence=0.01)
    return ref, prediction, print_line(ref["content"], label)


def test_enclosing_field_scores_the_native_prediction_only_after_matching():
    ref, prediction, glyphs = enclosed_name()
    (old,) = score([ref], [prediction], glyphs, policy=FORM_POLICY)
    assert old["reason"] == "no_unambiguous_geometry_match" and old["correctness"] is None
    (row,) = score([ref], [prediction], glyphs)
    assert [row] == score([ref], [prediction], glyphs, policy=ENCLOSED_FORM_POLICY)
    assert row["reason"] == "enclosed_form_label_match"
    assert row["reference_index"] == 0 and row["correctness"] == 1
    assert row["best_iou"] == old["best_iou"] < 0.04
    evidence = row["form_evidence"]
    assert evidence["field_index"] == 0 and evidence["field_iou"] == row["best_iou"]
    assert evidence["label_iou"] == pytest.approx(1) and evidence["containment"] == pytest.approx(1)
    assert evidence["glyph_count"] == len(glyphs) and evidence["overprints"] == 0
    assert evidence["response_indices"] == [] and "group_members" not in row

    wrong = dict(prediction, content="ZZZ", confidence=1)
    (error,) = score([ref], [wrong], glyphs)
    assert error["form_evidence"] == evidence and error["correctness"] == 0
    assert error["prediction_characters"] == 3
    (alt,) = score([dict(ref, alternatives=["ZZZ"])], [wrong], glyphs)
    assert alt["form_evidence"] == evidence and alt["correctness"] == 1 and alt["reading"] == 1


def test_overprinted_label_requires_the_same_glyph_at_the_same_position():
    ref, prediction, glyphs = enclosed_name()
    (row,) = score([ref], [prediction], glyphs * 2)
    assert row["form_evidence"]["glyph_count"] == row["form_evidence"]["overprints"] == len(glyphs)
    for extra in [("X", *glyphs[0][1:]), (glyphs[0][0], *glyphs[1][1:])]:
        (rejected,) = score([ref], [prediction], [*glyphs, extra])
        assert rejected["reference_index"] is None


def test_existing_supported_match_takes_priority_over_an_enclosing_field():
    label = (0.1, 0.1, 0.4, 0.2)
    ref = block("Full name", label, source_category="form_field")
    prediction = block("Full name", (0.1, 0.1, 0.8, 0.2))
    glyphs = print_line(ref["content"], label)
    assert score([ref], [prediction], glyphs)[0]["reason"] == "enclosed_form_label_match"
    prediction["support"] = dict(source="word_boxes", boxes=[(0.1, 0.1, 0.23, 0.2), (0.27, 0.1, 0.4, 0.2)])
    previous = score([ref], [prediction], glyphs, policy=FORM_POLICY)
    assert previous[0]["reason"] == "supported_box_match"
    assert score([ref], [prediction], glyphs) == previous


def test_enclosing_field_requires_complete_tight_print_and_verified_geometry():
    ref, prediction, glyphs = enclosed_name()
    value = print_line(".", (0.10, 0.23, 0.11, 0.24))
    loose = print_line(ref["content"], (0.049, 0.211, 0.120, 0.220))
    malformed = ("X", (0, 0.1, 2, 0.2), (0, 0.1, 0.2, 0.2))
    for printed in (None, [], glyphs[1:], glyphs + value, loose, [*glyphs, malformed], [*glyphs, None]):
        (row,) = score([ref], [prediction], printed)
        assert row["correctness"] is None and "form_evidence" not in row
    (denied,) = label_page([ref], [prediction], geometry_eligible=False, page_glyphs=glyphs)
    assert denied["reason"] == "geometry_frame_not_verified" and denied["correctness"] is None


def test_enclosing_field_respects_reference_type_and_prediction_eligibility():
    ref, prediction, glyphs = enclosed_name()
    cases = [
        ([dict(ref, **change)], [prediction])
        for change in (dict(uncertain=True), dict(source_category="page_header"), dict(content="Name"))
    ]
    cases.extend(
        ([ref], [dict(prediction, **change)])
        for change in (dict(content="  "), dict(category="Table"), dict(category="Figure"), dict(page=2))
    )
    cases += [
        ([ref], [block("clipped", (0.050, 0.207, 0.747, 0.269))]),
        ([ref], [block("outside", (-0.01, 0.207, 0.747, 0.269))]),
        ([ref], [dict(prediction, item_boxes=[(0.042, 0.207, 0.045, 0.212), (0.6, 0.25, 0.747, 0.269)])]),
    ]
    for refs, preds in cases:
        assert score(refs, preds, glyphs) == score(refs, preds, glyphs, policy=FORM_POLICY)


def test_enclosing_field_rejects_unlocated_or_competing_boxes_even_in_the_blank_portion():
    ref, prediction, glyphs = enclosed_name()
    response = block("", (0.10, 0.23, 0.70, 0.26))
    for other in (response, dict(response, bbox=None), dict(ref, uncertain=True), dict(prediction)):
        for refs, preds in (([ref, other], [prediction]), ([ref], [prediction, other])):
            assert score(refs, preds, glyphs) == score(refs, preds, glyphs, policy=FORM_POLICY)


def test_equal_iou_cannot_be_resolved_by_input_order_even_below_the_competition_cutoff():
    label = (0.25, 0.25, 0.3125, 0.3125)
    ref = block("Name", label, source_category="form_field")
    pred = block("Name", (0.25, 0.25, 0.75, 0.375))
    glyphs = print_line("Name", label)
    assert score([ref], [pred], glyphs)[0]["correctness"] == 1
    other_pred = block("Other", (0.1875, 0.25, 0.2578125, 0.3125))
    other_ref = block("Other", (0.703125, 0.25, 1, 0.375))
    for refs, preds in (([ref, other_ref], [pred]), ([ref], [pred, other_pred])):
        for rows in (score(refs, preds, glyphs), score(refs[::-1], preds[::-1], glyphs)):
            assert all(row["reference_index"] is None for row in rows)
