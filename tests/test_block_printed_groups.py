from copy import deepcopy

import pytest

from carp.study.annotations import annotation_elements
from carp.study.blocks import ICON_POLICY, label_page

HEADING = "Part A."
BODY = "Use plain text."
FULL = HEADING + " " + BODY


def line(text, left, top, right, bottom):
    step = (right - left) / len(text)
    for i, char in enumerate(text):
        if char != " ":
            box = (left + i * step, top, left + (i + 1) * step, bottom)
            yield char, box, box


def example():
    regions = [
        dict(category="section_header", text=HEADING, bbox=[100, 100, 400, 150]),
        dict(category="paragraph", text=BODY, bbox=[100, 100, 900, 210]),
    ]
    refs = annotation_elements({"regions": regions}, 1)
    preds = [dict(page=1, category="Text", content=FULL, bbox=refs[1]["bbox"], confidence=0.1)]
    glyphs = [
        *line(HEADING, 0.11, 0.10, 0.39, 0.15),
        *line("Use plain", 0.45, 0.10, 0.89, 0.15),
        *line("text.", 0.11, 0.16, 0.36, 0.21),
    ]
    return refs, preds, glyphs


def test_nested_heading_and_wrapped_instructions_are_scored_once():
    refs, preds, glyphs = example()
    before = deepcopy((refs, preds, glyphs))
    unresolved = label_page(refs, preds, geometry_eligible=True)
    assert unresolved[0]["reason"] == "split_merge_overlap_ambiguity"
    assert unresolved == label_page(
        refs, preds, geometry_eligible=True, policy=ICON_POLICY, page_glyphs=glyphs
    )
    rows = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert (refs, preds, glyphs) == before
    assert rows == label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    (row,) = rows
    assert row["reason"] == "consecutive_reference_match"
    assert row["overlap_rule"] == "printed_group"
    assert row["reference_indices"] == [0, 1] and row["reference_readings"] == [0, 0]
    assert row["reference_text"] == row["prediction_text"] == FULL
    assert row["correctness"] == row["group_iou"] == row["group_coverage"] == 1
    preds[0].update(content="WRONG", confidence=1)
    (wrong,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert wrong["reference_indices"] == [0, 1] and wrong["correctness"] == 0


def test_separated_header_fragments_need_complete_independent_print():
    refs, preds, _ = example()
    refs = annotation_elements(
        {
            "regions": [
                dict(category="page_header", text="ABC", bbox=[100, 100, 200, 150]),
                dict(category="page_header", text="123", bbox=[800, 100, 900, 150]),
            ]
        },
        1,
    )
    preds[0].update(bbox=[0.1, 0.1, 0.9, 0.1, 0.9, 0.15, 0.1, 0.15], content="ABC 123")
    glyphs = [*line("ABC", 0.1, 0.1, 0.2, 0.15), *line("123", 0.8, 0.1, 0.9, 0.15)]
    (row,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert row["reference_indices"] == [0, 1] and row["correctness"] == 1
    assert row["group_coverage"] == pytest.approx(0.25)
    glyphs.extend(line("?", 0.4, 0.1, 0.5, 0.15))
    assert label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]["correctness"] is None


@pytest.mark.parametrize(
    "issue",
    [
        "uncertain",
        "reading",
        "code",
        "table",
        "invalid",
        "competitor",
        "other_page",
        "partial_overlap",
        "missing",
        "extra",
        "incorrect",
        "punctuation",
        "outside",
        "duplicate",
        "multipart",
        "other_reference",
    ],
)
def test_cannot_infer_a_group_from_equal_provider_text(issue):
    refs, preds, glyphs = example()
    if issue == "uncertain":
        refs[1]["uncertain"] = True
    elif issue == "reading":
        refs[0]["source_region"]["alternatives"] = ["Part B."]
    elif issue == "code":
        refs[1]["source_category"] = "code"
    elif issue == "table":
        preds[0]["category"] = "Table"
    elif issue == "invalid":
        preds.append(dict(preds[0], bbox=None))
    elif issue == "competitor":
        preds.append(dict(preds[0]))
    elif issue == "other_page":
        preds[0]["page"] = 2
    elif issue == "partial_overlap":
        refs[0]["bbox"] = [0.095, 0.1, 0.4, 0.1, 0.4, 0.15, 0.095, 0.15]
    elif issue == "missing":
        glyphs.pop()
    elif issue == "extra":
        glyphs.extend(line("?", 0.36, 0.16, 0.39, 0.21))
    elif issue == "incorrect":
        glyphs[0] = ("X", *glyphs[0][1:])
    elif issue == "punctuation":
        glyphs[-1] = ("!", *glyphs[-1][1:])
    elif issue == "outside":
        preds[0]["bbox"] = [0.1, 0.1, 0.8, 0.1, 0.8, 0.21, 0.1, 0.21]
    elif issue == "duplicate":
        refs[0]["bbox"] = refs[1]["bbox"]
    elif issue == "multipart":
        preds[0]["source_multipart"] = True
    elif issue == "other_reference":
        refs.insert(1, dict(refs[0], bbox=[0.1, 0.4, 0.9, 0.4, 0.9, 0.45, 0.1, 0.45]))
    before = label_page(refs, preds, geometry_eligible=True)
    assert before[0]["correctness"] is None
    assert before == label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert before == label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)


def test_only_validated_segments_can_clear_a_competing_envelope():
    refs, preds, glyphs = example()
    competitor = dict(preds[0], bbox=[0.1, 0.02, 0.9, 0.02, 0.9, 0.4, 0.1, 0.4])
    preds.append(competitor)
    for parts, expected in (
        ([], None),
        ([[0.1, 0.02, 0.9, 0.06], [0.1, 0.3, 0.9, 0.39]], None),
        ([[0.1, 0.02, 0.9, 0.14], [0.1, 0.3, 0.9, 0.4]], None),
        ([[0.1, 0.02, 0.9, 0.06], [0.1, 0.3, 0.9, 0.4]], 1),
    ):
        competitor["item_boxes"] = parts
        row = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]
        assert row["correctness"] == expected


def test_lazy_print_is_ignored_on_unverified_and_resolved_pages():
    refs, preds, _ = example()

    def forbidden():
        pytest.fail("unnecessary access to glyphs")

    assert label_page(refs, preds, geometry_eligible=False, page_glyphs=forbidden)[0]["correctness"] is None
    preds[0]["content"] = BODY
    assert label_page(refs[1:], preds, geometry_eligible=True, page_glyphs=forbidden)[0]["correctness"] == 1
