from copy import deepcopy

import pytest

from carp.study import blocks


def block(text, top, bottom, right=0.9, role="paragraph"):
    box = [0.1, top, right, top, right, bottom, 0.1, bottom]
    return dict(content=text, bbox=box, page=1, category="Text", source_category=role)


def line(text, top):
    glyphs = []
    for n, char in enumerate(text.replace(" ", "")):
        left = 0.11 + n * 0.01
        box = (left, top, left + 0.009, top + 0.012)
        glyphs.append((char, box, box))
    return glyphs


def sample(lead=True):
    refs = [block("Select one", 0.1, 0.123, 0.3)] if lead else []
    glyphs = line("Select one", 0.105) if lead else []
    for label, top in [("Home", 0.14), ("University", 0.217), ("Office", 0.3)]:
        refs.append(block(label + " [ ]", top, top + 0.06, role="checkbox"))
        glyphs.extend(line(label, top + 0.02))
    refs.append(block("Another facility [ ]", 0.38, 0.46, role="checkbox"))
    glyphs.extend(line("Another", 0.4) + line("facility", 0.44))
    text = ("Select one\n" if lead else "") + "☐ Home\n☐ University\n☐ Office\n☐ Another facility"
    return refs, [block(text, 0.1 if lead else 0.14, 0.43)], glyphs


@pytest.mark.parametrize("lead", [False, True])
def test_clipped_list_keeps_measured_extent_and_full_comparison(lead):
    refs, preds, glyphs = sample(lead)
    neighbor = block("Next section", 0.5, 0.53)
    refs.append(neighbor)
    preds.append(dict(neighbor))
    before = deepcopy((refs, preds, glyphs))
    old = blocks.label_page(
        refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy=blocks.VERIFIED_ROWS_POLICY
    )
    assert old[0]["correctness"] is None
    row, other = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert (refs, preds, glyphs) == before and other == old[1]
    assert row["overlap_rule"] == "checkbox_list" and row["correctness"] == 1
    assert row["reference_indices"] == list(range(len(refs) - 1))
    height = 0.33 if lead else 0.29
    assert row["group_iou"] == pytest.approx(height / (height + 0.03))
    assert row["group_coverage"] == pytest.approx((0.18 + 0.05 + (0.023 / 4 if lead else 0)) / height)
    preds[0].update(content=preds[0]["content"].removesuffix(" facility"), confidence=1.0)
    missing = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]
    assert missing["reference_indices"] == row["reference_indices"]
    assert missing["reference_text"].endswith("Another facility") and missing["correctness"] < 0.95
    preds[0].update(content="Unrelated text", confidence=0)
    bad = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)[0]
    assert bad["group_iou"] == row["group_iou"] and bad["correctness"] < missing["correctness"]
    assert (
        blocks.label_page(refs, preds, geometry_eligible=False, page_glyphs=glyphs)[0]["correctness"] is None
    )


def test_clipped_label_and_state_are_scored_separately():
    refs, preds, glyphs = sample()
    refs[-1].update(content="Another facility [x]", selected=True)
    (old,) = blocks.label_page(
        refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy="form_groups_v22"
    )
    (row,) = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert old["overlap_rule"] == row["overlap_rule"] == "checkbox_list"
    assert old["reference_text"].endswith("facility ☑") and old["correctness"] < 1
    assert row["reference_text"].endswith("facility") and row["correctness"] == 1
    assert blocks.control_states(refs, preds) == ([False, False, False, True], [False] * 4)


@pytest.mark.parametrize(
    "change",
    [
        lambda r, p, g: g.clear(),
        lambda r, p, g: g.pop(),
        lambda r, p, g: g.extend(line("Extra", 0.28)),
        lambda r, p, g: g.__setitem__(-1, line("y", 0.401)[0]),
        lambda r, p, g: g.__setitem__(-1, line("y", 0.427)[0]),
        lambda r, p, g: r[-1].update(uncertain=True),
        lambda r, p, g: r[2].update(source_category="paragraph"),
        lambda r, p, g: r[2].update(alternatives=["Another option"]),
        lambda r, p, g: r[-1].update(bbox=block("", 0.38, 0.46, 0.75)["bbox"]),
        lambda r, p, g: r.insert(2, block("Elsewhere", 0.7, 0.8)),
        lambda r, p, g: r.append(block("Rival", 0.435, 0.455)),
        lambda r, p, g: r.reverse(),
        lambda r, p, g: p.append(block("Continuation", 0.435, 0.455)),
        lambda r, p, g: p[0].update(bbox=block("", 0.1, 0.413)["bbox"]),
        lambda r, p, g: p[0].update(source_multipart=True),
        lambda r, p, g: p[0].update(support=dict(source="word_boxes", boxes=[[0.2, 0.7, 0.4, 0.72]])),
        lambda r, p, g: p[0].update(page=2),
        lambda r, p, g: p[0].update(category="Table"),
    ],
)
def test_only_an_isolated_column_with_one_clipped_line_qualifies(change):
    refs, preds, glyphs = sample()
    change(refs, preds, glyphs)
    rows = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert all(row.get("overlap_rule") != "checkbox_list" for row in rows)
