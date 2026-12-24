from copy import deepcopy

import pytest

from carp.study.annotations import annotation_elements
from carp.study.blocks import label_page


def sample():
    regions = [
        dict(category="footnote", text="A", bbox=[100, 100, 200, 120]),
        dict(category="footnote", text="B", bbox=[250, 100, 350, 120]),
        dict(category="footnote", text="C", bbox=[400, 100, 500, 120]),
        dict(category="paragraph", text="X_Y", bbox=[100, 180, 250, 200]),
    ]
    refs = annotation_elements({"regions": regions}, 1)
    pred = dict(
        page=1, category="Text", content="A B C X_Y", bbox=[0.1, 0.1, 0.5, 0.1, 0.5, 0.201, 0.1, 0.201]
    )
    glyphs = []
    for char, x in zip("ABC", (0.11, 0.26, 0.41), strict=True):
        ink = (x, 0.1, x + 0.08, 0.12)
        glyphs.append((char, ink, ink))
    for char, x in zip("X_Y", (0.1, 0.15, 0.2), strict=True):
        font = (x, 0.18, x + 0.05, 0.201)
        ink = (x, 0.1995, x + 0.05, 0.2009) if char == "_" else font
        glyphs.append((char, ink, font))
    return refs, [pred], glyphs


def test_font_center_explains_boundary_ink_only_after_frozen_policies():
    refs, preds, glyphs = sample()
    before = deepcopy((refs, preds, glyphs))
    unresolved = label_page(refs, preds, geometry_eligible=True)
    assert unresolved[0]["correctness"] is None
    for policy in ("printed_groups_v11", "block_evidence_v12", "word_splits_v13"):
        assert unresolved == label_page(
            refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy=policy
        )
    (row,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert [row] == label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert before == (refs, preds, glyphs)
    assert row["overlap_rule"] == "printed_group" and row["reference_indices"] == [0, 1, 2, 3]
    assert row["group_coverage"] < 0.3 and row["group_iou"] > 0.95
    assert row["reference_text"] == row["prediction_text"] == "A B C X_Y"
    assert row["correctness"] == 1
    preds[0].update(content="WRONG", confidence=1)
    (wrong,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert wrong["reference_indices"] == row["reference_indices"] and wrong["correctness"] == 0


@pytest.mark.parametrize("printed", ["X-Y", "X--Y"])
@pytest.mark.parametrize("rounded", [False, True])
def test_printed_group_requires_literal_dashes_before_prose_scoring(printed, rounded):
    refs, preds, glyphs = sample()
    refs[-1]["content"] = refs[-1]["source_region"]["text"] = "X--Y"
    preds[0]["content"] = "A B C X-Y"
    del glyphs[-3:]
    for index, char in enumerate(printed):
        x = 0.1 + index * 0.035
        font = (x, 0.18, x + 0.03, 0.201)
        ink = (x, 0.1995, x + 0.03, 0.2009) if rounded and char == "-" else font
        glyphs.append((char, ink, font))

    (prior,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="word_splits_v13")
    if rounded or printed == "X-Y":
        assert prior["correctness"] is None
    else:
        assert prior["overlap_rule"] == "printed_group" and prior["reference_text"] == "A B C X--Y"
        assert prior["correctness"] == pytest.approx(0.9)

    (row,) = label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    if printed == "X-Y":
        assert row["reference_index"] is None and row["correctness"] is None
    else:
        assert row["overlap_rule"] == "printed_group" and row["reference_indices"] == [0, 1, 2, 3]
        assert row["reference_text"] == row["prediction_text"] == "A B C X-Y"
        assert row["correctness"] == 1


@pytest.mark.parametrize("printed", ["X-Y", "X--Y"])
def test_printed_split_requires_literal_dashes_before_prose_scoring(printed):
    region = dict(category="paragraph", text="X--Y Z", bbox=[100, 200, 900, 300])
    refs = annotation_elements({"regions": [region]}, 1)
    preds = [
        dict(page=1, category="Text", content="X-Y", bbox=[0.1, 0.15, 0.45, 0.15, 0.45, 0.3, 0.1, 0.3]),
        dict(page=1, category="Text", content="Z", bbox=[0.55, 0.2, 0.9, 0.2, 0.9, 0.3, 0.55, 0.3]),
    ]
    glyphs = []
    for index, char in enumerate(printed + "Z"):
        x = 0.8 if char == "Z" else 0.15 + 0.05 * index
        box = (x, 0.24, x + 0.02, 0.26)
        glyphs.append((char, box, box))

    prior = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="word_splits_v13")
    rows = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    if printed == "X-Y":
        assert all(row["correctness"] is None for row in prior + rows)
    else:
        assert all(row["correctness"] == pytest.approx(5 / 6) for row in prior)
        assert all(row["overlap_rule"] == "printed_split" and row["group_members"] == [0, 1] for row in rows)
        assert all(row["group_text"] == "X-Y Z" and row["correctness"] == 1 for row in rows)


def test_a_previous_link_outside_the_group_stays_intact():
    refs, preds, glyphs = sample()
    heading = dict(category="Title", source_category="title", page=1, content="Heading")
    heading["bbox"] = [0.1, 0.02, 0.5, 0.02, 0.5, 0.07, 0.1, 0.07]
    refs.insert(0, heading)
    preds.insert(0, dict(heading))
    prior, _ = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="word_splits_v13")
    kept, group = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert prior == kept and kept["reference_index"] == 0
    assert group["reference_indices"] == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "issue",
    ["gap", "distant", "font", "clipped", "extra", "omitted", "wrong", "contested", "member", "quad"],
)
def test_incomplete_or_contested_print_stays_unresolved(issue):
    refs, preds, glyphs = sample()
    _, ink, font = glyphs[-2]
    if issue == "gap":
        glyphs[-2] = ("_", (0.15, 0.2001, 0.2, 0.2003), font)
    elif issue == "distant":
        preds[0]["bbox"][5] = preds[0]["bbox"][7] = 0.203
        glyphs[-2] = ("_", (0.15, 0.1995, 0.2, 0.202), font)
    elif issue == "font":
        glyphs[-2] = ("_", ink, ink)
    elif issue == "clipped":
        preds[0]["bbox"][5] = preds[0]["bbox"][7] = 0.2
    elif issue == "extra":
        mark = (0.12, 0.145, 0.13, 0.155)
        glyphs.append(("!", mark, mark))
    elif issue == "omitted":
        del glyphs[-2]
    elif issue == "wrong":
        glyphs[-2] = ("-", ink, font)
    elif issue == "contested":
        preds.append(dict(preds[0]))
    elif issue == "member":
        preds.append(dict(preds[0], content="A", bbox=refs[0]["bbox"]))
    elif issue == "quad":
        refs[-1]["source_region"]["quad"] = [[0, 1]]
    prior = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="word_splits_v13")
    assert prior[0]["reference_index"] is None
    assert prior == label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
