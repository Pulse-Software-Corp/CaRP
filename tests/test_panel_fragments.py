from copy import deepcopy

import pytest

from carp.study import blocks


def item(kind, box, text):
    x, y, r, b = box
    return dict(category=kind, page=1, bbox=[x, y, r, y, r, b, x, b], content=text)


def strip(y, title):
    refs, preds = [], []
    for x in (0.1, 0.4, 0.7):
        caption = [x, y, x + 0.2, y + 0.03]
        refs.append(item("Caption", caption, title))
        refs.append(item("Figure", (x, y + 0.03, x + 0.2, y + 0.35), "12"))
        pred = item("Text", (x, y, x + 0.2, y + 0.15), title + "\n12")
        pred["line_boxes"] = [
            [0, len(title), caption],
            [len(title) + 1, len(title) + 3, [x + 0.05, y + 0.1, x + 0.09, y + 0.15]],
        ]
        preds.append(pred)
    return refs, preds


def displaced(*, tall=False):
    refs, preds = strip(0.1, "Morning begins.")
    lower_refs, lower_preds = strip(0.55, "Evening falls.")
    refs.extend(lower_refs)
    preds.extend(lower_preds)
    parent = (0.4, 0.55, 0.6, 0.7 if tall else 0.58)
    preds[1] = dict(item("Text", parent, refs[2]["content"]), caption_fragment=blocks.rectangle(refs[2]))
    preds[4] = dict(
        category="Text", page=1, content=refs[8]["content"], caption_fragment=[0.48, 0.55, 0.6, 0.58]
    )
    return refs, preds


@pytest.mark.parametrize("tall", [False, True])
def test_displaced_and_unboxed_captions_recover_both_owners_or_neither(tall):
    refs, preds = displaced(tall=tall)
    refs[8]["alternatives"] = [preds[1]["content"]]
    before = deepcopy((refs, preds))
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_GROUP_POLICY)
    assert old[1]["reference_index"] == (None if tall else 8)
    assert old[4]["reason"] == "missing_or_invalid_block_box"
    if not tall:
        assert old[1]["reading"] == 1
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert [r["reference_index"] for r in rows] == [0, 2, 4, 6, 8, 10]
    for i, rule in ((1, "panel_raw_words"), (4, "panel_grounding")):
        row = rows[i]
        assert row["overlap_rule"] == row["support"]["source"] == rule
        assert row["support"]["boxes"] == [preds[i]["caption_fragment"]]
        assert row["support"]["parent_iou"] == 0
        assert row["correctness"] == 1 and not row.get("reading")
    preds[1].update(content="Evening falls.", confidence=1)
    preds[4].update(content="Morning begins.\n12", confidence=0)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [r["reference_index"] for r in changed] == [0, 2, 4, 6, 8, 10]
    assert changed[1]["correctness"] < 0.95 and changed[4]["correctness"] < 0.95
    assert changed[4]["prediction_characters"] == len("Morning begins. 12")
    assert all(r["reference_index"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p[0].pop("line_boxes"),
        lambda r, p: p[2].pop("line_boxes"),
        lambda r, p: p[3].pop("line_boxes"),
        lambda r, p: p[1].pop("caption_fragment"),
        lambda r, p: p[4].pop("caption_fragment"),
        lambda r, p: p[1].update(caption_fragment=[0.1, 0.55, 0.3, 0.58]),
        lambda r, p: p[1].update(caption_fragment=[0.47, 0.1, 0.6, 0.13]),
        lambda r, p: p[4].update(caption_fragment=[0.55, 0.55, 0.6, 0.58]),
        lambda r, p: p[4].update(caption_fragment=[0.48, 0.55, 0.6, float("nan")]),
        lambda r, p: p[4].update(bbox=None),
        lambda r, p: p[1].update(source_multipart=True),
        lambda r, p: p[1].update(content="Morning begins.\n12\nUnrelated text"),
        lambda r, p: p[4].update(content="Evening falls.\n12\nUnrelated text"),
        lambda r, p: p[4].update(support={"source": "word_boxes", "boxes": []}),
        lambda r, p: p[1].update(page=2),
        lambda r, p: p[4].update(category="Table"),
        lambda r, p: r[2].update(uncertain=True),
        lambda r, p: r[9].update(source_category="signature"),
        lambda r, p: r.append(r[2].copy()),
        lambda r, p: p.append(p[4].copy()),
        lambda r, p: p.append(dict(p[4], caption_fragment=p[1]["caption_fragment"])),
        lambda r, p: p.append(dict(p[4], caption_fragment=[0.48, 0.55, 0.55, 0.58])),
        lambda r, p: p.append(dict(p[4], caption_fragment=[0.45, 0.1, 0.5, 0.13])),
        lambda r, p: p.append(item("Text", (0.4, 0.1, 0.6, 0.13), "Other")),
        lambda r, p: p.append(item("Text", (0.4, 0.55, 0.6, 0.58), "Other")),
    ],
)
def test_displaced_pair_requires_unique_grounding_and_both_rows_of_anchors(change):
    refs, preds = displaced()
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r.get("overlap_rule") not in {"panel_raw_words", "panel_grounding"} for r in rows)


def test_displaced_parent_may_not_cover_an_independent_text_region():
    refs, preds = displaced(tall=True)
    refs.append(item("Text", (0.43, 0.6, 0.52, 0.66), "Other"))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[1]["reference_index"] is rows[4]["reference_index"] is None


@pytest.mark.parametrize(
    "kind,edge,allowed", [("Figure", 0.095, True), ("Text", 0.095, False), ("Figure", 0.099, False)]
)
def test_raw_words_can_only_graze_the_illustration_above(kind, edge, allowed):
    refs, preds = displaced()
    preds[1]["caption_fragment"] = [0.4, 0.083, 0.6, 0.137]
    refs.append(item(kind, (0.4, 0.01, 0.6, edge), "Other"))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (rows[1]["reference_index"] == 2) is allowed
    assert (rows[4]["reference_index"] == 8) is allowed


def test_a_split_caption_is_not_an_independent_neighbor():
    refs, preds = displaced()
    preds[:1] = [
        item("Text", (0.1, 0.1, 0.2, 0.13), "Morning"),
        item("Text", (0.2, 0.1, 0.3, 0.13), "begins."),
    ]
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[1]["group_members"] == [0, 1]
    assert rows[2]["reference_index"] == 8
    assert rows[5]["reference_index"] is None


def prefix():
    refs, preds = strip(0.1, "Morning begins.")
    preds[2] = item("Text", (0.7, 0.1, 0.795, 0.13), "Morning begins.")
    return refs, preds


def test_clipped_prefix_uses_two_previous_caption_lines_but_scores_every_character():
    refs, preds = prefix()
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_GROUP_POLICY)
    assert old[2]["reference_index"] is None
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [r["overlap_rule"] for r in rows] == ["panel_caption", "panel_caption", "panel_prefix"]
    assert rows[2]["reference_index"] == 4 and rows[2]["correctness"] == 1
    assert rows[2]["support"]["parent_iou"] == pytest.approx(0.475)
    preds[2]["content"] = "Morning"
    row = blocks.label_page(refs, preds, geometry_eligible=True)[2]
    assert row["reference_index"] == 4 and row["correctness"] == pytest.approx(7 / 15)


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p[0].pop("line_boxes"),
        lambda r, p: p[1].pop("line_boxes"),
        lambda r, p: p[2].update(content="Morning\n12"),
        lambda r, p: p[2].update(bbox=item("Text", (0.8, 0.1, 0.895, 0.13), "")["bbox"]),
        lambda r, p: p[2].update(bbox=item("Text", (0.7, 0.1, 0.77, 0.13), "")["bbox"]),
        lambda r, p: p[2].update(bbox=item("Text", (0.7, 0.1, 0.9, 0.1145), "")["bbox"]),
        lambda r, p: r.append(r[4].copy()),
        lambda r, p: p.append(p[2].copy()),
    ],
)
def test_prefix_rejects_missing_anchors_wrong_edge_and_rivals(change):
    refs, preds = prefix()
    change(refs, preds)
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["reference_index"] is None


@pytest.mark.parametrize("fragment", [[0.7, 0.1, 0.9, 0.13], [-0.1, 0.1, 0.9, 0.13]])
def test_a_later_unboxed_fragment_can_veto_a_prefix(fragment):
    refs, preds = prefix()
    preds.append(dict(page=1, category="Text", content="Other", caption_fragment=fragment))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[2]["reference_index"] is rows[3]["reference_index"] is None
