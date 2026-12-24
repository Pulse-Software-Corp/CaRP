from copy import deepcopy

import pytest

from carp.study.blocks import WORD_SPLIT_POLICY, label_page


def item(text, top, bottom, *, heading=False):
    a, c = (0.28, 0.34) if heading else (0.1, 0.6)
    return dict(
        content=text,
        page=1,
        category="Section-header" if heading else "Text",
        source_category="section_header" if heading else "paragraph",
        bbox=[a, top, c, top, c, bottom, a, bottom],
    )


def sample():
    refs = [
        item("First article", 0.1, 0.14),
        item("A complete paragraph", 0.16, 0.34),
        item("Part II", 0.35, 0.36, heading=True),
        item("Final paragraph", 0.38, 0.55),
    ]
    preds = deepcopy(refs)
    preds[1] = item("A complete paragraph", 0.16, 0.36)
    preds[2] = item("Part III", 0.355, 0.365, heading=True)
    return refs, preds


def test_heading_enclosed_by_an_oversized_neighbor_has_one_slot_between_anchors():
    refs, preds = sample()
    old = label_page(refs, preds, geometry_eligible=True, policy=WORD_SPLIT_POLICY)
    assert all(r["correctness"] is None for r in old[1:3])
    rows = label_page(refs, preds, geometry_eligible=True)
    assert [r["reference_index"] for r in rows] == [0, 1, 2, 3]
    assert rows[0] == old[0] and rows[3] == old[3]
    assert rows[1]["correctness"] == 1 and rows[2]["correctness"] < 1
    assert all(r["overlap_rule"] == "short_heading" for r in rows[1:3])


def test_isolated_shifted_heading_and_reverse_padding():
    refs, preds = sample()
    preds[1] = deepcopy(refs[1])
    assert label_page(refs, preds, geometry_eligible=True)[2]["overlap_rule"] == "short_heading"
    refs[1] = item("A complete paragraph", 0.16, 0.35)
    preds[1] = deepcopy(refs[1])
    preds[2] = item("Part II", 0.346, 0.359, heading=True)
    rows = label_page(refs, preds, geometry_eligible=True)
    assert all(r["overlap_rule"] == "short_heading" for r in rows[1:3])


@pytest.mark.parametrize(
    "case",
    [
        "uncertain",
        "ambiguous",
        "page",
        "role",
        "multipart",
        "order",
        "far",
        "unverified",
        "interior",
        "unanchored",
    ],
)
def test_abstain_without_unambiguous_layout(case):
    refs, preds = sample()
    if case == "uncertain":
        refs[2]["uncertain"] = True
    elif case == "ambiguous":
        preds.append(deepcopy(preds[2]))
    elif case == "page":
        preds[2]["page"] = 2
    elif case == "role":
        preds[2]["category"] = "Caption"
    elif case == "multipart":
        preds[1]["source_multipart"] = True
    elif case == "order":
        preds[1], preds[2] = preds[2], preds[1]
    elif case == "far":
        preds[2] = item("Part II", 0.359, 0.369, heading=True)
    elif case == "interior":
        preds[1] = item("A complete paragraph", 0.16, 0.39)
    elif case == "unanchored":
        preds.pop()
    rows = label_page(refs, preds, geometry_eligible=case != "unverified")
    assert all(r.get("overlap_rule") != "short_heading" for r in rows)
