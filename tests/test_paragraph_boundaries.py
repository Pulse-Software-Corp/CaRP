from copy import deepcopy

import pytest

from carp.study import blocks, stacked_pairs


def box(y, bottom, left=0.1, right=0.9):
    return [left, y, right, y, right, bottom, left, bottom]


def paragraphs(boundary=0.6):
    refs = [
        dict(page=1, category="Text", source_category="paragraph", content=text, bbox=box(y, bottom))
        for text, y, bottom in (
            ("Earlier paragraph", 0.1, 0.2),
            ("First paragraph", 0.2, 0.5),
            ("Second paragraph", 0.5, 0.75),
            ("Following paragraph", 0.75, 0.9),
        )
    ]
    preds = deepcopy(refs)
    preds[1]["bbox"] = box(0.2, boundary)
    preds[2]["bbox"] = box(boundary, 0.75)
    return refs, preds


@pytest.mark.parametrize("boundary", [0.4, 0.6])
def test_shift_in_either_direction_preserves_raw_boxes_and_incorrect_text(boundary):
    refs, preds = paragraphs(boundary)
    preds[1].update(content="XXXXXXXXXXX", confidence=1)
    before = deepcopy((refs, preds))
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="verified_neighbors_v24")
    assert all(row["reason"] == "split_merge_overlap_ambiguity" for row in old[1:3])
    rows = blocks.label_page(refs, preds, geometry_eligible=True, policy="paragraph_boundaries_v25")
    current = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row["overlap_rule"] == "ordered_regions" for row in current[1:3])
    assert current == [
        dict(row, overlap_rule="ordered_regions") if i in (1, 2) else row for i, row in enumerate(rows)
    ]
    assert [row["reference_index"] for row in rows] == [0, 1, 2, 3]
    assert [row["correctness"] for row in rows] == [1, 0, 1, 1]
    assert all(row["overlap_rule"] == "paragraph_boundary" for row in rows[1:3])
    assert rows[0] == old[0] and rows[-1] == old[-1]
    assert (refs, preds) == before
    skipped = blocks.label_page(refs, preds, geometry_eligible=False)
    assert all(row["reference_index"] is None for row in skipped)


def proposals(refs, preds, change=None, printed=None):
    rb, pb = (list(map(blocks.rectangle, items)) for items in (refs, preds))
    overlap = [[blocks.overlap(a, b) for b in rb] for a in pb]
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="verified_neighbors_v24")
    if change:
        index, values = change
        output[index].update(values)
    return list(
        stacked_pairs.paragraphs(
            refs, preds, rb, pb, overlap, list(map(blocks.normalized, refs)), output, lambda: printed
        )
    )


def test_missing_boxes_must_be_outside_the_anchored_pair_without_children():
    refs, preds = paragraphs()
    first = dict(refs[0], bbox=box(0, 0.04))
    missing = dict(refs[0], bbox=box(0.04, 0.1))
    refs[:0] = [first, missing]
    preds[:0] = [deepcopy(first), dict(missing, bbox=None)]
    assert proposals(refs, preds) == [(3, 4)]
    preds[1]["grounded_lines"] = [[0.1, 0.3, 0.88, 0.4]]
    assert not proposals(refs, preds)
    del preds[1]["grounded_lines"]
    preds.append(dict(missing, bbox=None))
    assert not proposals(refs, preds)


@pytest.mark.parametrize(
    "change",
    [
        (0, dict(reference_index=None)),
        (3, dict(overlap_rule="stacked_pair")),
        (0, dict(reference_indices=[0, 1])),
        (3, dict(group_members=[2, 3])),
        (1, dict(reference_index=1)),
        (2, dict(reason="nontext_target")),
    ],
)
def test_never_reassign_or_borrow_an_unreliable_anchor(change):
    refs, preds = paragraphs()
    assert not proposals(refs, preds, change)


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "wrong_order",
        "different_page",
        "gap",
        "outer_edge",
        "missing_anchor",
        "table",
        "uncertain",
        "words",
        "parts",
        "pdf",
    ],
)
def test_other_explanations_for_the_overlap_remain_unresolved(issue):
    refs, preds = paragraphs()
    printed = None
    if issue == "duplicate":
        preds.append(deepcopy(preds[1]))
    elif issue == "wrong_order":
        preds[1], preds[2] = preds[2], preds[1]
    elif issue == "different_page":
        preds[1]["page"] = 2
    elif issue == "gap":
        preds[2]["bbox"] = box(0.615, 0.75)
    elif issue == "outer_edge":
        preds[2]["bbox"] = box(0.6, 0.72)
    elif issue == "missing_anchor":
        preds[3].pop("bbox")
    elif issue == "table":
        refs[1]["source_category"] = "table"
    elif issue == "uncertain":
        refs[2]["uncertain"] = True
    elif issue == "words":
        preds[1]["support"] = dict(source="word_boxes", boxes=[[0.12, 0.51, 0.22, 0.55]], tokens=["First"])
    elif issue == "parts":
        preds[1]["item_boxes"] = [[0.1, 0.2, 0.9, 0.3], [0.1, 0.51, 0.9, 0.6]]
    elif issue == "pdf":
        ink = (0.12, 0.53, 0.16, 0.54)
        printed = [("B", ink, ink)]
    assert not proposals(refs, preds, printed=printed)
