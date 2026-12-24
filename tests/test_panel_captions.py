from copy import deepcopy

import pytest

from carp.study import blocks


def item(role, box, text=""):
    x, y, r, b = box
    return dict(page=1, category=role, content=text, bbox=[x, y, r, y, r, b, x, b])


def panel(x=0.1):
    right = x + 0.2
    refs = [
        item("Caption", (x, 0.1, right, 0.13), "Morning."),
        item("Figure", (x, 0.13, right, 0.45), "12"),
    ]
    pred = item("Text", (x, 0.095, right, 0.25), "Morning.\n12")
    pred["line_boxes"] = [
        [0, 8, [x, 0.095, right, 0.14]],
        [9, 11, [x + 0.05, 0.2, x + 0.09, 0.25]],
    ]
    return refs, pred


def test_native_line_locates_caption_but_full_transcript_scores_once():
    refs, pred = panel()
    before = deepcopy((refs, pred))
    missing = dict(pred, bbox=None)
    row, unplaced = blocks.label_page(refs, [pred, missing], geometry_eligible=True)
    assert (refs, pred) == before
    assert unplaced["reason"] == "missing_or_invalid_block_box"
    assert row["reference_index"] == 0 and row["overlap_rule"] == "panel_caption"
    assert row["support"]["boxes"] == [pred["line_boxes"][0][2]]
    assert row["support"]["parent_iou"] < 0.2
    assert row["support"]["envelope_iou"] == pytest.approx(2 / 3)
    assert row["correctness"] == pytest.approx(8 / 11)
    changed = dict(deepcopy(pred), content="Evening.\n34", confidence=1)
    changed["line_boxes"][0][1] = 7
    (other,) = blocks.label_page(refs, [changed], geometry_eligible=True)
    assert other["reference_index"] == 0 and other["correctness"] < row["correctness"]
    assert blocks.label_page(refs, [pred], geometry_eligible=False)[0]["reference_index"] is None
    assert (
        blocks.label_page(refs, [pred], geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)[0][
            "reference_index"
        ]
        is None
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: r[0].update(uncertain=True),
        lambda r, p: r[1].update(uncertain=True),
        lambda r, p: r[1].update(category="Chart"),
        lambda r, p: r[1].update(source_category="signature"),
        lambda r, p: r[0].update(page=2),
        lambda r, p: r.append(r[0].copy()),
        lambda r, p: r.append(item("Text", [0.12, 0.18, 0.18, 0.2], "extra")),
        lambda r, p: p.append(p[0].copy()),
        lambda r, p: p[0].update(source_multipart=True),
        lambda r, p: p[0].pop("line_boxes"),
        lambda r, p: p[0].update(line_boxes=[[0, 8, [0.1, 0.14, 0.3, 0.17]]]),
        lambda r, p: p[0].update(line_boxes=[[0, 4, [0.1, 0.1, 0.3, 0.13]]]),
        lambda r, p: p[0].update(line_boxes=[[0, 9, [0.1, 0.1, 0.3, 0.13]]]),
        lambda r, p: p[0].update(line_boxes=[[0, 8, [0.1, 0.1, 0.3, 0.13]], [9, 11, [0.1, 0.1, 0.2, 0.12]]]),
        lambda r, p: p[0].update(line_boxes=[[0, 8, [0.1, 0.1, 0.3, 0.13]], [9, 12, [0.1, 0.2, 0.2, 0.25]]]),
        lambda r, p: p[0].update(line_boxes=[[0, 8, None]]),
    ],
)
def test_rejects_incomplete_or_conflicting_panel_evidence(change):
    refs, pred = panel()
    preds = [pred]
    change(refs, preds)
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] is None


@pytest.mark.parametrize("single", [True, False])
def test_only_independent_neighbors_can_resolve_a_padded_caption_row(single):
    left, a = panel()
    middle, b = panel(0.4)
    right, c = panel(0.7)
    if single:
        b = item("Text", (0.4, 0.095, 0.6, 0.14), "Morning.")
    else:
        b["line_boxes"][0][2] = [0.39, 0.095, 0.61, 0.153]
        for pred in (a, c):
            pred["line_boxes"][0][2][3] = 0.153
    refs = left + middle + right
    for preds in ([a, b], [b, c]):
        row = blocks.label_page(refs, preds, geometry_eligible=True)[preds.index(b)]
        assert row["reference_index"] is None
    rows = blocks.label_page(refs, [a, b, c], geometry_eligible=True)
    assert rows[1]["overlap_rule"] == "panel_row" and rows[1]["reference_index"] == 2
    assert [r["reference_index"] for r in rows] == [0, 2, 4]


def word_row(*, separate_images):
    refs, preds = [], []
    for x in (0.1, 0.4, 0.7):
        pair, _ = panel(x)
        pair[0]["content"] = "A new day."
        refs.extend(pair)
        preds.append(item("Text", (x, 0.1, x + 0.2, 0.13), "A new day."))
    if separate_images:
        refs.append(item("Figure", (0.7, 0.01, 0.9, 0.095)))
        top, bottom = 0.1, 0.13
        preds[2] = item("Text", (0.7, 0.08, 0.9, bottom), "A new day.")
        preds.append(item("Figure", (0.7, bottom, 0.9, 0.45)))
    else:
        top, bottom = 0.111, 0.141
        preds[2] = item("Text", (0.7, top, 0.9, bottom), "A new day.")
        label = item("Text", (0.76, 0.23, 0.84, 0.28), "15 Q.")
        label["support"] = dict(
            source="word_boxes", boxes=[[0.76, 0.23, 0.84, 0.25], [0.76, 0.26, 0.84, 0.28]]
        )
        preds.extend([label, item("Figure", (0.05, 0.09, 0.95, 0.46))])
    preds[2]["support"] = dict(
        source="word_boxes", boxes=[[x, top, x + 0.06, bottom] for x in (0.7, 0.77, 0.84)]
    )
    return refs, preds


@pytest.mark.parametrize("separate,rule", [(True, "panel_words"), (False, "panel_edge")])
def test_word_positions_recover_a_padded_or_shifted_caption(separate, rule):
    refs, preds = word_row(separate_images=separate)
    before = deepcopy((refs, preds))
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert [r["reference_index"] for r in rows[:3]] == [0, 2, 4]
    assert rows[2]["correctness"] == 1 and rows[2]["overlap_rule"] == rule
    assert rows[2]["support"]["source"] == rule
    if not separate:
        assert rows[2]["support"]["parent_iou"] < 0.5
        assert rows[3]["reason"] == "split_figure_text"
        assert rows[3]["reference_index"] is rows[3]["correctness"] is None
    preds[2].update(content="Wrong text here.\nExtra lettering.", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)[2]
    assert changed["reference_index"] == 4 and changed["correctness"] < 0.5
    assert changed["prediction_characters"] == len("Wrong text here. Extra lettering.")
    for kwargs in (
        dict(geometry_eligible=False),
        dict(geometry_eligible=True, policy=blocks.WORD_GROUP_POLICY),
    ):
        old = blocks.label_page(refs, preds, **kwargs)
        assert old[2]["reference_index"] is None and old[3]["reason"] != "split_figure_text"


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p.pop(0),
        lambda r, p: p[2].update(source_multipart=True),
        lambda r, p: p[2]["support"].update(page=2),
        lambda r, p: p[2]["support"]["boxes"].pop(),
        lambda r, p: p[2]["support"]["boxes"].append([0.71, 0.21, 0.75, 0.22]),
        lambda r, p: r[5].update(source_category="signature"),
        lambda r, p: r[4].update(uncertain=True),
        lambda r, p: p[-1].update(uncertain=True),
        lambda r, p: r.append(r[4].copy()),
        lambda r, p: p.append(p[2].copy()),
        lambda r, p: p.append(p[-1].copy()),
    ],
)
def test_word_panels_require_independent_anchors_and_exclusive_word_ownership(separate, change):
    refs, preds = word_row(separate_images=separate)
    target = preds[2]
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[preds.index(target)]["reference_index"] is None
    assert all(r["reason"] != "split_figure_text" for r in rows)


def test_padding_may_reach_an_isolated_signature_but_not_other_text():
    refs, preds = word_row(separate_images=True)
    refs = [item("Text", (0.8, 0.083, 0.89, 0.095), "By A."), *refs[:-1]]
    refs[0]["source_category"] = "signature"
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["overlap_rule"] == "panel_words"
    refs[0]["source_category"] = "paragraph"
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["reference_index"] is None


def test_neighbor_padding_across_last_word_requires_independent_neighbor_words():
    refs, preds = word_row(separate_images=True)
    refs.extend(
        [
            item("Caption", (0.903, 0.1, 0.995, 0.13), "The next day."),
            item("Figure", (0.903, 0.13, 0.995, 0.45)),
        ]
    )
    neighbor = item("Text", (0.897, 0.1, 0.995, 0.13), "The next day.")
    preds.append(neighbor)
    preds[2]["support"]["boxes"][-1][0] = 0.888
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["reference_index"] is None
    neighbor["support"] = dict(
        source="word_boxes", boxes=[[x, 0.1, x + 0.028, 0.13] for x in (0.905, 0.935, 0.967)]
    )
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["overlap_rule"] == "panel_words"
    neighbor["support"]["boxes"].append([0.888, 0.1, 0.9, 0.13])
    assert blocks.label_page(refs, preds, geometry_eligible=True)[2]["reference_index"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p: p[3].pop("support"),
        lambda r, p: p[3]["support"]["boxes"].append([0.75, 0.1, 0.76, 0.13]),
        lambda r, p: p.append(item("Text", (0.78, 0.32, 0.8, 0.35), "more")),
        lambda r, p: r.append(item("Text", (0.77, 0.22, 0.84, 0.25), "competing label")),
    ],
)
def test_figure_lettering_requires_one_isolated_label_in_the_illustration(change):
    refs, preds = word_row(separate_images=False)
    change(refs, preds)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[2]["reference_index"] == 4
    assert rows[3]["reason"] != "split_figure_text"
