from copy import deepcopy

import pytest

from carp.study import blocks, visual_neighbors


def box(x, y, right, bottom):
    return [x, y, right, y, right, bottom, x, bottom]


def layout(field=False):
    refs, preds, glyphs = [], [], []
    for y, text in [(0.2, "EAST"), (0.34, "WEST")]:
        ref = dict(page=1, category="Text", content=text, bbox=box(0.1, y, 0.9, y + 0.1))
        ref["source_category"] = "form_field" if field else "paragraph"
        refs.append(ref)
        preds.append(dict(page=1, category="Text", content=text, bbox=box(0.24, y, 0.9, y + 0.1)))
        preds.append(dict(page=1, category="Figure", content="", bbox=box(0.095, y, 0.2, y + 0.1)))
        for n, ch in enumerate(text):
            x = 0.25 + 0.16 * n
            ink = (x, y + 0.01, x + 0.15, y + 0.09)
            glyphs.append((ch, ink, ink))
    return refs, preds, glyphs


def test_repeated_icons_need_independent_print_and_keep_the_native_score():
    refs, preds, glyphs = layout()
    preds[0].update(content="XXXX", confidence=1)
    original = deepcopy((refs, preds, glyphs))
    old = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="form_labels_v23")
    assert old[0]["reason"] == old[2]["reason"] == "split_merge_overlap_ambiguity"
    result = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert [row["reference_index"] for row in result] == [0, None, 1, None]
    assert [row["correctness"] for row in result] == [0, None, 1, None]
    assert result[0]["overlap_rule"] == result[2]["overlap_rule"] == "icon_column"
    assert result[1] == old[1] and result[3] == old[3]
    assert (refs, preds, glyphs) == original
    for printed in (None, glyphs[:-1]):
        rows = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=printed)
        assert all(row["reference_index"] is None for row in rows)
    assert (
        blocks.label_page(refs, preds, geometry_eligible=False, page_glyphs=glyphs)[0]["correctness"] is None
    )


def test_icons_in_different_columns_cannot_confirm_each_other():
    left = (0.05, 0.2, 0.065, 0.3)
    assert not visual_neighbors._aligned(left, (0.14, 0.2, 0.155, 0.3))
    assert not visual_neighbors._aligned(left, (0.13, 0.34, 0.145, 0.44))
    assert visual_neighbors._aligned(left, (0.052, 0.34, 0.067, 0.44))


def test_partial_word_evidence_cannot_confirm_an_isolated_icon():
    refs, preds, glyphs = layout()
    preds[0]["support"] = dict(source="word_boxes", tokens=["E"], boxes=[[0.25, 0.21, 0.4, 0.29]])
    row = blocks.label_page(refs[:1], preds[:2], geometry_eligible=True, page_glyphs=glyphs)[0]
    assert row["reference_index"] is None


def test_multipart_header_must_leave_both_label_and_icon_clear():
    refs, preds, glyphs = layout(field=True)
    header = dict(
        category="Page-header",
        content="Header",
        page=1,
        bbox=box(0, 0, 1, 0.75),
        item_boxes=[[0, 0.1, 0.04, 0.75], [0.7, 0, 1, 0.1]],
    )

    def link():
        rows = blocks.label_page(refs[:1], [*preds[:2], header], geometry_eligible=True, page_glyphs=glyphs)
        return rows[0]["reference_index"]

    assert link() == 0
    for part in ([0.1, 0.23, 0.16, 0.25], [0.3, 0.23, 0.5, 0.25], [0.4, 0.4, 0.2, 0.3]):
        header["item_boxes"].append(part)
        assert link() is None
        header["item_boxes"].pop()
    header["grounded_lines"] = [[0.3, 0.23, 0.5, 0.25]]
    assert link() is None


@pytest.mark.parametrize(
    "bad",
    [
        {"category": "Chart"},
        {"source_category": "formula"},
        {"page": 2},
        {"uncertain": True},
        {"grounded_words": [[0.1, 0.22, 0.18, 0.26]]},
        {"bbox": box(0.1, 0.2, 0.25, 0.3)},
    ],
)
def test_ambiguous_or_grounded_visual_blocks_the_column(bad):
    refs, preds, glyphs = layout()
    preds[1].update(bad)
    row = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]
    assert row["reference_index"] is None


def margin():
    ref = dict(page=1, category="Text", content="A B C", bbox=box(0.1, 0.2, 0.9, 0.3))
    fig = dict(page=1, category="Figure", content="", bbox=box(0.1, 0.05, 0.9, 0.216))
    words = [[x, 0.227, x + 0.23, 0.297] for x in (0.11, 0.38, 0.65)]
    pred = dict(
        ref,
        bbox=box(0.1, 0.19, 0.9, 0.3),
        support=dict(source="word_boxes", boxes=words, tokens=["A", "B", "C"]),
    )
    return [dict(ref, source_category="paragraph"), fig], [pred]


def test_reference_figure_can_clip_blank_padding_on_a_scan():
    refs, preds = margin()

    def link():
        return blocks.label_page(refs, preds, geometry_eligible=True)[0]

    assert link()["overlap_rule"] == "figure_padding"
    preds[0]["content"] = "A B C extra"
    assert link()["reference_index"] is None
    preds[0]["content"] = "A B C"
    preds[0]["support"]["boxes"][0][1::2] = [0.2, 0.26]
    assert link()["reference_index"] is None
    del preds[0]["support"]
    assert link()["reference_index"] is None


def test_shared_or_conflicting_ink_and_existing_owners_veto_a_margin():
    refs, preds = margin()
    glyphs = [(ch, word, word) for ch, word in zip("ABC", preds[0]["support"]["boxes"], strict=True)]

    def proposals():
        rb, pb = (list(map(blocks.rectangle, items)) for items in (refs, preds))
        scores = [[blocks.overlap(a, b) for b in rb] for a in pb]
        return list(
            visual_neighbors.pairs(
                refs, preds, rb, pb, scores, ["ABC", ""], ["ABC"], output, lambda: glyphs, blocks.native_parts
            )
        )

    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="form_labels_v23")
    assert proposals() == [(0, 0, "figure_padding")]
    other = dict(preds[0], bbox=box(0, 0, 0.2, 0.05))
    preds.append(other)
    output.append(dict(reason="resolved_overlap_match", reference_index=0))
    assert not proposals()
    output[1]["reference_index"] = None
    assert not proposals()
    preds.pop()
    output.pop()
    mark = (0.2, 0.21, 0.22, 0.22)
    glyphs.append(("*", mark, mark))
    assert not proposals()


def test_figure_cannot_clip_a_glyph_even_if_its_center_stays_outside():
    refs, preds = margin()
    words = preds[0].pop("support")["boxes"]
    glyphs = [(ch, word, word) for ch, word in zip("ABC", words, strict=True)]

    def link():
        return blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]

    assert link()["overlap_rule"] == "figure_padding"
    ink = (0.11, 0.2, 0.34, 0.245)
    glyphs[0] = ("A", ink, ink)
    assert link()["reference_index"] is None


def test_detached_icon_must_not_clip_an_overhanging_glyph():
    refs, preds, glyphs = layout(field=True)
    ink = (0.18, 0.21, 0.36, 0.29)
    glyphs[0] = ("E", ink, ink)
    row = blocks.label_page(refs[:1], preds[:2], geometry_eligible=True, page_glyphs=glyphs)[0]
    assert row["reference_index"] is None
