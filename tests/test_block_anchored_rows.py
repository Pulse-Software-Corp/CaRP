from copy import deepcopy

import pytest

from carp.study import blocks, stacked_pairs


def item(x, y, r, b, text, role="Text"):
    return dict(page=1, category=role, content=text, bbox=[v / 1000 for v in (x, y, r, y, r, b, x, b)])


def detached():
    refs = [
        item(250, 190, 758, 238, "Letterpress"),
        item(281, 228, 786, 268, "Titles and engravings"),
        item(228, 253, 768, 292, "At the shop below, viz."),
        item(281, 290, 721, 328, "Illustrated books", "Section-header"),
    ]
    preds = [
        item(251, 186, 758, 242, "Letterpress"),
        item(279, 225, 780, 267, "Titles and engravings"),
        item(228, 250, 765, 294, "At the shop below, viz."),
        item(280, 286, 720, 332, "Illustrated books", "Section-header"),
    ]
    parts = [[0.228, 0.250, 0.650, 0.290], [0.742, 0.273, 0.765, 0.294]]
    preds[2].update(source_multipart=True, item_boxes=parts, support=dict(source="item_parts", boxes=parts))
    return refs, preds


def header():
    refs = [
        item(285, 554, 435, 580, "Maps", "Section-header"),
        item(222, 572, 497, 617, "County boundaries"),
        item(291, 608, 431, 634, "Charts", "Section-header"),
        item(221, 625, 497, 658, "Coastal navigation"),
    ]
    preds = [
        item(285, 555, 436, 582, "Maps", "Section-header"),
        item(221, 570, 498, 612, "County boundaries"),
        item(291, 612, 425, 631, "Charts", "Section-header"),
        item(219, 624, 497, 659, "Coastal navigation"),
    ]
    return refs, preds


def baseline(refs, preds):
    return blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)


@pytest.mark.parametrize("sample", [detached, header])
def test_distinct_peers_between_anchors_keep_native_scores_and_order(sample):
    refs, preds = sample()
    before = deepcopy((refs, preds))
    old = baseline(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert before == (refs, preds)
    assert rows[0] == old[0] and rows[3] == old[3]
    for k in (1, 2):
        assert old[k]["reason"] == "split_merge_overlap_ambiguity"
        assert rows[k]["overlap_rule"] == "anchored_rows"
        assert rows[k]["reference_index"] == k and rows[k]["correctness"] == 1
        assert rows[k]["best_iou"] == old[k]["best_iou"]
        preds[k].update(content="Another reading", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(changed[k]["reference_index"] == k and changed[k]["correctness"] < 0.95 for k in (1, 2))
    assert all(
        row["reference_index"] is None for row in blocks.label_page(refs, preds, geometry_eligible=False)
    )


def pairs(refs, preds, rows):
    rb, pb = list(map(blocks.rectangle, refs)), list(map(blocks.rectangle, preds))
    intersections = [[blocks.overlap(box, other) for other in rb] for box in pb]
    rt = [blocks.normalized(r, reference=r) for r in refs]
    return list(
        stacked_pairs.anchored_rows(refs, preds, rb, pb, intersections, rt, rows, blocks.native_parts)
    )


@pytest.mark.parametrize(
    "issue",
    [
        "sparse",
        "wrong_page",
        "extra_part",
        "overlap",
        "misplaced",
        "second_line",
        "wrong_source",
        "inconsistent",
        "missing",
        "reordered",
        "neighbor",
        "outside",
    ],
)
def test_a_detached_piece_needs_a_complete_and_uncontested_line(issue):
    refs, preds = detached()
    rows = baseline(refs, preds)
    parts = preds[2]["item_boxes"]
    support = preds[2]["support"]
    if issue == "sparse":
        parts[0][2] = 0.55
    if issue == "wrong_page":
        support["page"] = 2
    if issue == "extra_part":
        parts.append([0.68, 0.26, 0.7, 0.28])
    if issue == "overlap":
        parts[1][0] = 0.64
    if issue == "misplaced":
        parts[0][0] = 0.21
    if issue == "second_line":
        parts[1][1] = 0.289
    if issue == "wrong_source":
        support["source"] = "word_boxes"
    if issue == "inconsistent":
        support["boxes"] = parts[:1]
    if issue == "missing":
        del preds[2]["support"]
    if issue == "reordered":
        parts.reverse()
    if issue == "neighbor":
        parts[0][3] = 0.284
        parts[0][2] = 0.72
    if issue == "outside":
        parts[1][1] = 0.276
    assert not pairs(refs, preds, rows)


@pytest.mark.parametrize(
    "issue",
    [
        "unmatched",
        "claimed",
        "grouped",
        "other_rule",
        "empty",
        "uncertain",
        "extra_reference",
        "weak_heading",
        "wide_heading",
        "wrong_role",
        "not_heading",
        "multipart",
        "mixed_pages",
        "distant",
        "reversed",
        "rival",
        "weak_anchor",
        "other_pending",
    ],
)
def test_the_compact_heading_exception_requires_both_anchors_and_two_reciprocal_peers(issue):
    refs, preds = header()
    rows = baseline(refs, preds)
    if issue == "unmatched":
        rows[0]["reference_index"] = None
    if issue == "claimed":
        rows[3]["reference_indices"] = [1, 3]
    if issue == "grouped":
        rows[0]["group_members"] = [0, 1]
    if issue == "other_rule":
        rows[0]["overlap_rule"] = "word_padding"
    if issue == "empty":
        rows[1]["prediction_characters"] = 0
    if issue == "uncertain":
        refs[1]["uncertain"] = True
    if issue == "extra_reference":
        refs.append(dict(refs[2]))
    if issue == "weak_heading":
        preds[2] = item(291, 613, 425, 630, "Charts", "Section-header")
    if issue == "wide_heading":
        refs[2] = item(255, 608, 455, 634, "Charts", "Section-header")
        preds[2] = item(255, 612, 455, 631, "Charts", "Section-header")
    if issue == "wrong_role":
        preds[2]["category"] = "Text"
    if issue == "not_heading":
        preds[2]["category"] = refs[2]["category"] = "Text"
    if issue == "multipart":
        preds[1]["source_multipart"] = True
    if issue == "mixed_pages":
        preds[2]["page"] = 2
    if issue == "distant":
        refs[3] = preds[3] = item(221, 800, 497, 840, "Another column")
    if issue == "reversed":
        preds[1], preds[2] = preds[2], preds[1]
    if issue == "rival":
        refs.append(item(270, 575, 315, 594, "Price"))
    if issue == "weak_anchor":
        preds[0] = item(285, 555, 398, 582, "Maps", "Section-header")
    if issue == "other_pending":
        rows[1]["reason"] = "no_unambiguous_geometry_match"
    assert not pairs(refs, preds, rows)
