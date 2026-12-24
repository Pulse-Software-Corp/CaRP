import pytest

from carp.study import blocks


def item(text, box, category="Text", **extra):
    x, y, r, d = box
    return dict(content=text, category=category, bbox=[x, y, r, y, r, d, x, d], page=1, **extra)


def adjacent():
    first = item("Trade notices", (0.36, 0.60, 0.64, 0.622))
    second = item("Next line", (0.34, 0.624, 0.67, 0.66), "Section-header")
    refs = [first, second]
    preds = [
        item("Trade notices", (0.36, 0.596, 0.64, 0.622)),
        item("Next line", (0.34, 0.614, 0.67, 0.664)),
    ]
    for n, (top, bottom) in enumerate([(0.602, 0.621), (0.633, 0.66)]):
        preds[n]["support"] = dict(
            source="word_boxes",
            tokens=preds[n]["content"].split(),
            boxes=[[0.36, top, 0.47, bottom], [0.48, top, 0.64, bottom]],
        )
    return refs, preds


def test_strong_pair_preserves_other_decisions_and_uses_original_score():
    refs, preds = adjacent()
    before = blocks.label_page(refs, preds, geometry_eligible=True, policy="spatial_blocks_v19")
    assert before[0]["reason"] == "split_merge_overlap_ambiguity"
    pair, neighbor = blocks.label_page(refs, preds, geometry_eligible=True)
    assert pair["overlap_rule"] == "isolated_pair"
    assert pair["reference_index"] == 0 and pair["correctness"] == 1
    assert neighbor == before[1]
    preds[0].update(content="Wrong content", confidence=1)
    preds[0]["support"]["tokens"] = ["Wrong", "content"]
    changed = blocks.label_page(refs, preds, geometry_eligible=True)[0]
    assert changed["reference_index"] == 0 and changed["correctness"] < 0.95
    assert blocks.label_page(refs, preds, geometry_eligible=False)[0]["reference_index"] is None


@pytest.mark.parametrize("issue", ["mixed", "uncertain", "multipart", "rival", "missing", "crossing", "weak"])
def test_strong_pair_requires_independent_boxes_and_consistent_word_ownership(issue):
    refs, preds = adjacent()
    if issue == "mixed":
        preds[1]["page"] = 2
    if issue == "uncertain":
        refs[0]["uncertain"] = True
    if issue == "multipart":
        preds[0]["source_multipart"] = True
    if issue == "rival":
        preds.append(dict(preds[0]))
    if issue == "missing":
        preds[1]["support"]["tokens"].pop()
    if issue == "crossing":
        preds[1]["support"]["boxes"][0] = [0.36, 0.614, 0.47, 0.621]
    if issue == "weak":
        preds[0]["bbox"][1] = preds[0]["bbox"][3] = 0.59
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


@pytest.mark.parametrize("key", ["grounded_lines", "grounded_words"])
def test_rival_word_support_and_grounding_must_both_clear_the_row(key):
    refs, preds = adjacent()
    expected = blocks.label_page(refs, preds, geometry_eligible=True)[0]
    assert expected["reference_index"] == 0
    rival = preds[1]
    support = rival["support"]["boxes"]
    rival[key] = list(support)
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0] == expected
    assert rival["support"]["boxes"] is support

    crossing = [0.36, 0.614, 0.47, 0.621]
    for boxes in (rival[key], support):
        original = boxes[0]
        boxes[0] = crossing
        assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None
        boxes[0] = original
    rival[key] = []
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


def test_an_unclaimed_fragment_could_belong_to_a_merge():
    first = item("First", (0.1, 0.1, 0.9, 0.40))
    fragment = item("Second", (0.1, 0.36, 0.9, 0.46))
    result = blocks.label_page([first, fragment], [first], geometry_eligible=True)
    assert result[0]["reference_index"] is None


def test_background_can_cover_an_annotated_line_without_claiming_it():
    line = item("A list entry", (0.4, 0.32, 0.64, 0.34), source_category="list_item")
    picture = item("", (0.52, 0.1, 0.95, 0.7), "Figure")
    row = blocks.label_page([line, picture], [line], geometry_eligible=True)[0]
    assert row["reference_index"] == 0 and row["overlap_rule"] == "isolated_pair"


@pytest.mark.parametrize("key", ["grounded_lines", "grounded_words"])
def test_background_checks_each_source_of_ink_before_clearing_a_margin(key):
    line = item("A list entry", (0.4, 0.32, 0.64, 0.34), source_category="list_item")
    picture = item("", (0.52, 0.1, 0.95, 0.7), "Figure")
    logo = [0.61, 0.19, 0.74, 0.22]
    support = dict(source="word_boxes", tokens=["Logo"], boxes=[logo])
    rival = dict(picture, support=support)
    rival[key] = [logo]

    def target():
        return blocks.label_page([line, picture], [line, rival], geometry_eligible=True)[0]["reference_index"]

    assert target() == 0
    for boxes in (support["boxes"], rival[key]):
        boxes[0] = [0.53, 0.321, 0.63, 0.338]
        assert target() is None
        boxes[0] = logo
    support["page"] = 2
    assert target() is None


def test_unmatched_heading_can_locate_a_margin_but_does_not_get_a_score():
    refs = [
        item("License", (0.048, 0.546, 0.098, 0.555), "Section-header"),
        item("Document", (0.048, 0.559, 0.245, 0.62)),
    ]
    heading = item("License", (0.039, 0.541, 0.099, 0.556), "Section-header")
    body = item("Document", (0.039, 0.552, 0.244, 0.622))
    first, second = blocks.label_page(refs, [heading, body], geometry_eligible=True)
    assert first["reference_index"] is None and first["best_iou"] < 0.5
    assert second["overlap_rule"] == "isolated_pair" and second["reference_index"] == 1
    for preds in ([body], [heading, heading, body]):
        assert blocks.label_page(refs, preds, geometry_eligible=True)[-1]["reference_index"] is None


@pytest.mark.parametrize("key", ["grounded_lines", "grounded_words"])
def test_padded_neighbor_must_have_its_own_distinct_target(key):
    refs = [
        item("Prior row", (0.74, 0.196, 0.94, 0.245)),
        item("Next row", (0.746, 0.246, 0.939, 0.255)),
    ]
    preds = [
        item("Prior row", (0.737, 0.194, 0.94, 0.257)),
        item("Next row", (0.746, 0.245, 0.939, 0.256)),
    ]
    first, second = blocks.label_page(refs, preds, geometry_eligible=True)
    assert first["reference_index"] is None
    assert second["overlap_rule"] == "isolated_pair" and second["reference_index"] == 1
    assert blocks.label_page(refs[1:], preds, geometry_eligible=True)[1]["reference_index"] is None
    prior = [[0.74, 0.196, 0.93, 0.226], [0.75, 0.23, 0.935, 0.247]]
    preds[0][key] = prior
    assert blocks.label_page(refs, preds, geometry_eligible=True)[1] == second
    prior[1] = [0.75, 0.246, 0.935, 0.255]
    assert blocks.label_page(refs, preds, geometry_eligible=True)[1]["reference_index"] is None


def test_column_jump_may_clip_the_margin_but_not_cover_the_line():
    line = item("Petitions", (0.6, 0.197, 0.9, 0.4))
    parts = [[0, 0.8, 0.4, 1], [0.6, 0, 1, 0.2]]
    other = item("Left to right", (0, 0, 1, 1), item_boxes=parts)
    row, _ = blocks.label_page([line], [line, other], geometry_eligible=True)
    assert row["overlap_rule"] == "isolated_pair" and row["reference_index"] == 0
    parts[1][3] = 0.25
    assert blocks.label_page([line], [line, other], geometry_eligible=True)[0]["reference_index"] is None


@pytest.mark.parametrize("source", ["support", "item_boxes", "both", "words"])
def test_multipart_rival_needs_clear_parts_and_clear_grounding(source):
    line = item("Petitions", (0.6, 0.197, 0.9, 0.4))
    parts = [[0, 0.8, 0.4, 1], [0.6, 0, 1, 0.2]]
    children = [[0.1, 0.82, 0.3, 0.9], [0.7, 0.1, 0.9, 0.15]]
    other = item("Left to right", (0, 0, 1, 1), grounded_lines=children)
    if source == "words":
        other["support"] = dict(source="word_boxes", tokens=["Left", "right"], boxes=list(children))
    elif source != "item_boxes":
        other["support"] = dict(source="item_parts", boxes=parts)
    if source != "support":
        other["item_boxes"] = parts

    def target():
        return blocks.label_page([line], [line, other], geometry_eligible=True)[0]["reference_index"]

    assert target() == 0
    children.append([0.7, 0.2, 0.8, 0.22])
    assert target() is None
    children.pop()
    if source != "item_boxes":
        other["support"]["page"] = 2
        assert target() is None
        other["support"]["page"] = 1
    if source == "words":
        other["support"]["boxes"][1] = [0.7, 0.2, 0.8, 0.22]
        assert target() is None
        other["support"]["boxes"][1] = children[1]
    if source == "both":
        other["support"]["boxes"] = [parts[0], [0.7, 0, 1, 0.15]]
        assert target() is None
        other["support"]["boxes"] = parts
    parts[1][3] = 0.25
    assert target() is None
