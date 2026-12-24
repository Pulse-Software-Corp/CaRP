from copy import deepcopy

import pytest

from carp.study import blocks, distinct_blocks


def item(role, box, text):
    x, y, r, b = box
    return dict(page=1, category=role, content=text, bbox=[x, y, r, y, r, b, x, b])


def rows():
    refs = [
        item("Text", (0.1, 0.1, 0.8, 0.15), "First row"),
        item("Text", (0.1, 0.145, 0.8, 0.195), "Second row"),
    ]
    preds = [
        item("Text", (0.1, 0.09, 0.8, 0.157), "First row"),
        item("Text", (0.1, 0.138, 0.8, 0.2), "Second row"),
    ]
    return refs, preds


def tables():
    body = "<table><tr><th>Visits</th></tr><tr><td>12</td></tr></table>"
    refs = [
        item("Caption", (0.35, 0.237, 0.665, 0.247), "Table 1"),
        item("Table", (0.337, 0.247, 0.689, 0.391), body),
    ]
    preds = [
        item("Caption", (0.35, 0.235, 0.668, 0.251), "Table 1"),
        item("Table", (0.333, 0.244, 0.687, 0.392), body),
    ]
    return refs, preds


def artwork():
    refs = [item("List-item", (0.2, 0.15, 0.7, 0.18), "First item"), item("Figure", (0.1, 0.1, 0.9, 0.8), "")]
    preds = [deepcopy(refs[0]), item("Picture", (0.1, 0.1, 0.9, 0.82), "")]
    return refs, preds


def before(refs, preds):
    return blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)


def audit(refs, preds, labels):
    rb, pb = list(map(blocks.rectangle, refs)), list(map(blocks.rectangle, preds))
    intersections = [[blocks.overlap(a, b) for b in rb] for a in pb]
    rt = [blocks.normalized(e, reference=e) for e in refs]
    return list(distinct_blocks.pairs(refs, preds, rb, pb, intersections, rt, labels))


@pytest.mark.parametrize(
    ("sample", "rule", "size"),
    [(rows, "row_margins", 2), (tables, "table_caption_edge", 2), (artwork, "figure_text", 1)],
)
def test_links_only_change_the_pending_rows_and_preserve_the_normal_scorer(sample, rule, size):
    refs, preds = sample()
    original = deepcopy((refs, preds))
    old = before(refs, preds)
    labels = blocks.label_page(refs, preds, geometry_eligible=True)
    assert original == (refs, preds)
    assert labels[size:] == old[size:]
    for i in range(size):
        assert old[i]["reason"] == "split_merge_overlap_ambiguity"
        assert labels[i]["reference_index"] == i and labels[i]["overlap_rule"] == rule
        assert labels[i]["best_iou"] == old[i]["best_iou"] and labels[i]["correctness"] == 1
        preds[i].update(content="Wrong", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r["reference_index"] == i and r["correctness"] < 0.95 for i, r in enumerate(changed[:size]))
    assert all(r["reference_index"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize("sample", [rows, tables, artwork])
@pytest.mark.parametrize(
    "issue", ["mixed", "uncertain", "multipart", "claimed", "empty", "missing", "duplicate", "rival", "quad"]
)
def test_common_geometry_guards(sample, issue):
    refs, preds = sample()
    labels = before(refs, preds)
    if issue == "mixed":
        preds[1]["page"] = 2
    if issue == "uncertain":
        refs[0]["uncertain"] = True
    if issue == "multipart":
        preds[0]["source_multipart"] = True
    if issue == "claimed":
        labels[1].update(reference_index=0, reference_indices=[0, 1])
    if issue == "empty":
        labels[0]["prediction_characters"] = 0
    if issue == "missing":
        preds[1]["bbox"] = None
    if issue == "duplicate":
        refs.append(deepcopy(refs[0]))
    if issue == "rival":
        preds.append(deepcopy(preds[0]))
        labels.append(deepcopy(labels[0]))
    if issue == "quad":
        refs[0]["source_region"] = {"quad": [[1, 1], [2, 2], [3, 3], [4, 4]]}
    assert not audit(refs, preds, labels)


@pytest.mark.parametrize("issue", ["order", "weak", "cross", "not_prose", "grouped", "extra_rival"])
def test_adjacent_rows_must_be_separate_on_both_sides(issue):
    refs, preds = rows()
    labels = before(refs, preds)
    if issue == "order":
        refs.reverse()
    if issue == "weak":
        preds[1] = item("Text", (0.1, 0.139, 0.8, 0.23), "Second row")
    if issue == "cross":
        preds[1] = item("Text", (0.1, 0.129, 0.8, 0.195), "Second row")
    if issue == "not_prose":
        preds[1]["category"] = "Formula"
    if issue == "grouped":
        labels[1].update(
            reference_index=1,
            group_members=[1, 2],
            reason="resolved_overlap_match",
            overlap_rule="distinct_pairs",
        )
    if issue == "extra_rival":
        refs.append(item("Text", (0.2, 0.146, 0.3, 0.148), "Note"))
    assert not audit(refs, preds, labels)


def test_an_existing_individual_neighbor_is_never_reassigned():
    refs, preds = rows()
    labels = before(refs, preds)
    labels[1].update(reference_index=1, reason="resolved_overlap_match", overlap_rule="distinct_pairs")
    assert audit(refs, preds, labels) == [(0, 0, "row_margins")]


def test_caption_can_follow_the_table_and_have_a_native_text_role():
    refs, preds = tables()
    preds[0]["category"] = "Text"
    for items in (refs, preds):
        items.reverse()
        for e in items:
            x, y, r, b = blocks.rectangle(e)
            e.update(item(e["category"], (x, 1 - b, r, 1 - y), e["content"]))
    assert audit(refs, preds, before(refs, preds)) == [
        (1, 1, "table_caption_edge"),
        (0, 0, "table_caption_edge"),
    ]


@pytest.mark.parametrize("issue", ["merged", "weak", "missing", "wrong_role", "intrusion", "second_caption"])
def test_table_and_caption_need_two_separate_reciprocal_matches(issue):
    refs, preds = tables()
    labels = before(refs, preds)
    if issue == "merged":
        preds[1]["content"] = "<table><caption>Table 1</caption><tr><td>12</td></tr></table>"
    if issue == "weak":
        preds[1] = item("Table", (0.33, 0.245, 0.69, 0.36), "Table body")
    if issue == "missing":
        labels[1].update(reason="no_unambiguous_geometry_match")
    if issue == "wrong_role":
        refs[0]["category"] = "Text"
    if issue == "intrusion":
        preds[1] = item("Table", (0.33, 0.238, 0.69, 0.392), "Table body")
    if issue == "second_caption":
        refs.append(item("Caption", (0.36, 0.38, 0.65, 0.4), "Another caption"))
    assert not audit(refs, preds, labels)


@pytest.mark.parametrize(
    "issue", ["weak", "multipart", "unpaired", "extra", "wrong_source", "small", "generic"]
)
def test_illustration_must_be_visible_as_one_large_box_in_both_layouts(issue):
    refs, preds = artwork()
    labels = before(refs, preds)
    if issue == "weak":
        preds[1] = item("Figure", (0.1, 0.1, 0.9, 0.56), "")
    if issue == "multipart":
        refs[1]["source_multipart"] = True
    if issue == "unpaired":
        refs.pop()
    if issue == "extra":
        refs.append(deepcopy(refs[1]))
    if issue == "wrong_source":
        preds[1]["source_category"] = "table"
    if issue == "generic":
        refs[0]["category"] = preds[0]["category"] = "Text"
    if issue == "small":
        preds[1] = refs[1] = item("Figure", (0.18, 0.14, 0.72, 0.2), "")
    assert not audit(refs, preds, labels)


def test_missing_or_conflicting_word_ownership_cannot_be_overridden_by_margins():
    refs, preds = rows()
    labels = before(refs, preds)
    for entry, (top, bottom) in zip(preds, [(0.1, 0.137), (0.159, 0.195)], strict=True):
        entry["support"] = dict(
            source="word_boxes", boxes=[[0.1, top, 0.4, bottom], [0.41, top, 0.8, bottom]]
        )
    assert not audit(refs, preds, labels)
    for box in preds[0]["support"]["boxes"]:
        box[3] = 0.141
    for box in preds[1]["support"]["boxes"]:
        box[1] = 0.157
    assert len(audit(refs, preds, labels)) == 2
    support = preds[0].pop("support")
    assert not audit(refs, preds, labels)
    preds[0]["support"] = support
    support["boxes"].append([0.1, 0.146, 0.4, 0.149])
    assert not audit(refs, preds, labels)


def illustrated_table():
    text = (
        "<table><tr><th>Fruit</th><th>Icon</th></tr>"
        "<tr><td>Apple</td><td></td></tr><tr><td>Cherry</td><td></td></tr></table>"
    )
    return [
        item("Table", (0.1, 0.1, 0.8, 0.9), text),
        item("Figure", (0.53, 0.42, 0.6, 0.5), ""),
        item("Figure", (0.53, 0.68, 0.6, 0.76), ""),
    ]


@pytest.mark.parametrize("separate", [True, False])
def test_nontext_cell_pictures_do_not_compete_with_the_surrounding_table(separate):
    refs = illustrated_table()
    preds = deepcopy(refs if separate else refs[:1])
    if separate:
        preds[1:] = preds[1:][::-1]
        preds[1]["content"] = "A description of the fruit"
    old = before(refs, preds)
    assert old[0]["reason"] == "split_merge_overlap_ambiguity"
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[0]["overlap_rule"] == "table_figures"
    assert rows[0]["reference_index"] == 0 and rows[0]["correctness"] == 1
    assert rows[1:] == old[1:]
    preds[0]["content"] = preds[0]["content"].replace("Cherry", "Pear")
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert changed[0]["reference_index"] == 0 and changed[0]["correctness"] < 1
    assert changed[1:] == old[1:]


@pytest.mark.parametrize(
    "issue",
    [
        "figure_text",
        "competing_text",
        "only_one",
        "duplicate",
        "partial",
        "misplaced",
        "edge",
        "too_big",
        "wrong_grid",
        "caption",
        "extra_text",
        "weak",
        "uncertain",
        "multipart",
        "wrong_role",
        "quad",
    ],
)
def test_enclosed_table_pictures_require_complete_unambiguous_nontext_evidence(issue):
    refs = illustrated_table()
    preds = deepcopy(refs)
    labels = before(refs, preds)
    if issue == "figure_text":
        refs[1]["content"] = "Apple"
    if issue == "competing_text":
        refs.append(item("Text", (0.2, 0.4, 0.35, 0.46), "Fruit"))
    if issue == "only_one":
        refs.pop()
        preds.pop()
        labels.pop()
    if issue == "duplicate":
        preds[1] = deepcopy(preds[2])
    if issue == "partial":
        preds.pop()
        labels.pop()
    if issue == "misplaced":
        preds[2] = item("Figure", (0.4, 0.2, 0.47, 0.28), "")
    if issue == "edge":
        refs[1] = preds[1] = item("Figure", (0.78, 0.2, 0.85, 0.25), "")
    if issue == "too_big":
        refs[1] = preds[1] = item("Figure", (0.3, 0.2, 0.7, 0.34), "")
    if issue == "wrong_grid":
        preds[0]["content"] = preds[0]["content"].replace("<tr><td>Cherry</td><td></td></tr>", "")
    if issue == "caption":
        preds[0]["content"] = preds[0]["content"].replace("<table>", "<table><caption>Fruit</caption>")
    if issue == "extra_text":
        preds[0]["content"] = "Extra text " + preds[0]["content"]
    if issue == "weak":
        preds[0] = item("Table", (0.1, 0.1, 0.8, 0.79), preds[0]["content"])
    if issue == "uncertain":
        refs[1]["uncertain"] = True
    if issue == "multipart":
        preds[2]["source_multipart"] = True
    if issue == "wrong_role":
        refs[1]["source_category"] = "caption"
    if issue == "quad":
        refs[1]["source_region"] = {"quad": [[1, 1], [2, 2], [3, 3], [4, 4]]}
    assert not audit(refs, preds, labels)


def caption_above_figure():
    refs = [
        item("Caption", (0.1, 0.1, 0.4, 0.14), "A red bird"),
        item("Figure", (0.1, 0.136, 0.6, 0.55), ""),
    ]
    preds = [
        item("Text", (0.1, 0.101, 0.4, 0.14), "A blue bird"),
        item("Figure", (0.1, 0.13, 0.6, 0.55), ""),
    ]
    return refs, preds


@pytest.mark.parametrize("native_words", [False, True])
def test_caption_above_artwork_links_even_when_its_text_differs(native_words):
    refs, preds = caption_above_figure()
    if native_words:
        preds[0]["support"] = dict(
            source="word_boxes", boxes=[[0.1, 0.101, 0.24, 0.135], [0.25, 0.101, 0.4, 0.135]]
        )
    old = before(refs, preds)
    assert old[0]["reason"] == "split_merge_overlap_ambiguity"
    row, figure = blocks.label_page(refs, preds, geometry_eligible=True)
    assert row["overlap_rule"] == "figure_edge" and row["reference_index"] == 0
    assert row["correctness"] < 0.95 and row["best_iou"] == old[0]["best_iou"]
    assert figure == old[1]
    preds[0]["content"] = refs[0]["content"]
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["correctness"] == 1
    assert blocks.label_page(refs, preds, geometry_eligible=False)[0]["reference_index"] is None


@pytest.mark.parametrize(
    "change",
    [
        "inset",
        "uncertain",
        "competing",
        "multipart",
        "claimed",
        "textual",
        "small",
        "role",
        "weak",
        "word",
        "other_side",
    ],
)
def test_edge_touches_cannot_override_ambiguous_artwork_or_word_ownership(change):
    refs, preds = caption_above_figure()
    labels = before(refs, preds)
    if change == "inset":
        preds[1] = item("Figure", (0.1, 0.124, 0.6, 0.55), "")
    if change == "uncertain":
        preds[1]["uncertain"] = True
    if change == "competing":
        refs.append(item("Text", (0.1, 0.13, 0.2, 0.14), "Note"))
    if change == "multipart":
        preds[1]["source_multipart"] = True
    if change == "claimed":
        refs[1] = deepcopy(preds[1])
        labels[1].update(reference_index=1)
    if change == "textual":
        preds[1]["source_category"] = "text"
    if change == "small":
        preds[1] = item("Figure", (0.1, 0.13, 0.4, 0.175), "")
    if change == "role":
        refs[0]["category"] = "Table"
    if change == "weak":
        preds[0] = item("Text", (0.1, 0.101, 0.33, 0.14), "A red bird")
    if change == "word":
        preds[0]["support"] = dict(
            source="word_boxes", boxes=[[0.1, 0.101, 0.24, 0.135], [0.25, 0.131, 0.4, 0.14]]
        )
    if change == "other_side":
        refs[1] = item("Figure", (0.1, 0, 0.6, 0.111), "")
    assert not audit(refs, preds, labels)


def padded():
    refs = [
        item("Text", (0.15, 0.184, 0.86, 0.22), "First paragraph"),
        item("Text", (0.21, 0.222, 0.6, 0.233), "Second row"),
    ]
    preds = [
        item("Text", (0.15, 0.18, 0.86, 0.22), "First paragraph"),
        item("Text", (0.20, 0.216, 0.6, 0.234), "Second row"),
    ]
    preds[0]["support"] = dict(
        source="word_boxes", boxes=[[0.15, 0.184, 0.4, 0.22], [0.42, 0.184, 0.86, 0.22]]
    )
    preds[1]["support"] = dict(
        source="word_boxes", boxes=[[0.21, 0.222, 0.42, 0.232], [0.43, 0.222, 0.6, 0.232]]
    )
    return refs, preds


def test_only_word_boxes_support_a_padded_row_next_to_a_clear_match():
    refs, preds = padded()
    old = before(refs, preds)
    assert 0.5 <= old[1]["best_iou"] < 0.65
    assert audit(refs, preds, old) == [(0, 0, "row_margins"), (1, 1, "row_margins")]
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r.get("overlap_rule") == "row_margins" and r["correctness"] == 1 for r in rows)
    preds[1].update(content="Error", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)
    assert changed[0] == rows[0] and changed[1]["reference_index"] == 1 and changed[1]["correctness"] < 0.95


@pytest.mark.parametrize(
    "issue",
    [
        "assigned_strong",
        "assigned_weak",
        "rival",
        "support",
        "one_word",
        "ambiguous",
        "too_small",
        "weak_both",
        "type",
        "different_role",
    ],
)
def test_padded_rows_never_reuse_anchors_or_accept_unclear_word_evidence(issue):
    refs, preds = padded()
    labels = before(refs, preds)
    if issue.startswith("assigned"):
        i = 0 if issue == "assigned_strong" else 1
        labels[i].update(reason="resolved_overlap_match", overlap_rule="distinct_pairs", reference_index=i)
    elif issue == "rival":
        refs.append(item("Text", (0.1, 0.20, 0.34, 0.21), "Rival"))
    elif issue == "support":
        preds[1].pop("support")
    elif issue == "one_word":
        preds[1]["support"]["boxes"] = [[0.21, 0.222, 0.6, 0.232]]
    elif issue == "ambiguous":
        preds[1]["support"]["boxes"][0][1] = 0.216
    elif issue == "too_small":
        preds[1]["support"]["boxes"][1][2] = 0.46
    elif issue == "weak_both":
        preds[0].update(item("Text", (0.15, 0.16, 0.86, 0.22), "First paragraph"))
    elif issue == "type":
        refs[1]["category"] = preds[1]["category"] = "Table"
    elif issue == "different_role":
        refs[1]["category"] = "Section-header"
    assert not audit(refs, preds, labels)


def test_a_clear_row_cannot_anchor_two_competing_padded_neighbors():
    refs, preds = padded()
    refs.insert(0, item("Section-header", (0.21, 0.17, 0.6, 0.181), "Short heading"))
    preds.insert(0, item("Section-header", (0.2, 0.1695, 0.6, 0.1885), "Short heading"))
    preds[0]["support"] = dict(
        source="word_boxes", boxes=[[0.21, 0.17, 0.4, 0.181], [0.42, 0.17, 0.6, 0.181]]
    )
    assert audit(refs[:2], preds[:2], before(refs[:2], preds[:2])) == [
        (1, 1, "row_margins"),
        (0, 0, "row_margins"),
    ]
    assert not audit(refs, preds, before(refs, preds))
