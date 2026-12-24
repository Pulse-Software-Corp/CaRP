from copy import deepcopy

import pytest

from carp.study import blocks, stacked_pairs


def item(text, x, y, r, b, category="Text", source="paragraph"):
    return dict(
        page=1, category=category, source_category=source, content=text, bbox=[x, y, r, y, r, b, x, b]
    )


def heading():
    refs = [
        item("Office", 0.4, 0.13, 0.6, 0.16, "Page-header", "page_header"),
        item("4 Apr", 0.45, 0.16, 0.8, 0.19),
        item("Greeting", 0.1, 0.25, 0.34, 0.3),
    ]
    preds = [
        item("Office", 0.39, 0.124, 0.58, 0.142),
        item("April 4", 0.44, 0.143, 0.784, 0.202, "Section-header", "section_header"),
        dict(refs[2]),
    ]
    return refs, preds


def closing():
    refs = [
        item("Body", 0.1, 0.18, 0.9, 0.5),
        item("Regards", 0.22, 0.48, 0.65, 0.55),
        item("P Smith", 0.52, 0.52, 0.86, 0.575, source="signature"),
        item("Address", 0.078, 0.55, 0.608, 0.647),
    ]
    refs[2]["alternatives"] = ["P. Smith"]
    preds = [
        item("Body", 0.1, 0.184, 0.9, 0.48),
        item("Regards", 0.22, 0.482, 0.65, 0.55),
        item("P. Smith", 0.52, 0.525, 0.84, 0.609),
        item("Address", 0.08, 0.57, 0.61, 0.66),
    ]
    return refs, preds


def pairs(refs, preds, rows=None):
    if rows is None:
        rows = blocks.label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    before = deepcopy((refs, preds, rows))
    rb, pb = list(map(blocks.rectangle, refs)), list(map(blocks.rectangle, preds))
    intersections = [[blocks.overlap(box, target) for target in rb] for box in pb]
    rt = [blocks.normalized(r, reference=r) for r in refs]
    result = list(stacked_pairs.candidates(refs, preds, rb, pb, intersections, rt, rows))
    assert before == (refs, preds, rows)
    return result


def test_shifted_header_and_date_use_positions_even_with_a_missing_box_after_the_anchor():
    refs, preds = heading()
    preds.append(dict(preds[0], bbox=None))
    assert pairs(refs, preds) == [(0, 0), (1, 1)]
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[0]["overlap_rule"] == rows[1]["overlap_rule"] == "stacked_pair"
    assert rows[0]["correctness"] == 1 and rows[1]["correctness"] < 1
    assert rows[-1]["reason"] == "missing_or_invalid_block_box"
    for pred in preds[:2]:
        pred.update(content="Incorrect", confidence=0)
    assert pairs(refs, preds) == [(0, 0), (1, 1)]


def test_signature_keeps_its_alternative_and_inherent_overlap_with_a_linked_paragraph():
    refs, preds = closing()
    assert pairs(refs, preds) == [(1, 1), (2, 2)]
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert old[0] == rows[0] and old[3] == rows[3]
    assert old[1]["correctness"] is old[2]["correctness"] is None
    assert rows[2]["reading"] == 1 and rows[2]["correctness"] == 1
    refs[2].pop("alternatives")
    assert pairs(refs, preds) == [(1, 1), (2, 2)]
    rows = blocks.label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    rows[0]["overlap_rule"] = "word_padding"
    assert not pairs(refs, preds, rows)


@pytest.mark.parametrize("change", ["claimed", "anchor", "order", "duplicate", "uncertain", "table", "blank"])
def test_never_take_one_member_of_a_contested_or_ineligible_pair(change):
    refs, preds = heading()
    rows = blocks.label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    if change == "claimed":
        rows[2]["reference_indices"] = [1, 2]
    elif change == "anchor":
        rows[2]["reference_index"] = None
    elif change == "order":
        preds[0], preds[1] = preds[1], preds[0]
    elif change == "duplicate":
        preds.append(dict(preds[0]))
        rows.append(dict(rows[0]))
    elif change == "uncertain":
        refs[0]["uncertain"] = True
    elif change == "table":
        preds[1]["category"] = "Table"
    elif change == "blank":
        refs[0]["content"] = ""
    assert not pairs(refs, preds, rows)


def test_same_column_or_substantial_cross_overlap_cannot_establish_distinct_lines():
    refs, preds = heading()
    rows = blocks.label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    for alternate in (
        item("Office", 0.43, 0.124, 0.62, 0.142),
        item("Office", 0.39, 0.124, 0.58, 0.185),
        dict(preds[0], source_multipart=True),
        dict(preds[0], page=2),
        dict(preds[0], bbox=None),
    ):
        assert not pairs(refs, [alternate, *preds[1:]], rows)
