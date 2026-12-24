from copy import deepcopy

import pytest

from carp.study import blocks, printed_splits


def item(text, left, right, top=0.2, bottom=0.3, **extra):
    box = [left, top, right, top, right, bottom, left, bottom]
    return dict(page=1, category="Text", content=text, bbox=box, **extra)


def letter(char, x, y=0.25):
    ink = (x - 0.01, y - 0.01, x + 0.01, y + 0.01)
    return char, ink, ink


def example():
    refs = [item("A B", 0.1, 0.9, source_category="paragraph")]
    preds = [item("A", 0.1, 0.45, top=0.15), item("B", 0.55, 0.9)]
    return refs, preds, [letter("A", 0.2), letter("B", 0.8)]


def candidates(refs, preds, glyphs, *, claimed=False):
    rb, pb = [blocks.rectangle(r) for r in refs], [blocks.rectangle(p) for p in preds]
    intersections = [[blocks.overlap(p, r) for r in rb] for p in pb]
    rt = [blocks.normalized(r, reference=r) for r in refs]
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.ICON_POLICY)
    if claimed:
        output[0].update(reference_index=0, correctness=0.95, reason="resolved_overlap_match")
    loader = glyphs if callable(glyphs) else lambda: glyphs
    return list(printed_splits.groups(refs, preds, rb, pb, intersections, rt, output, loader))


def test_printed_split_ignores_transcription_and_confidence():
    refs, preds, glyphs = example()
    inputs = deepcopy((refs, preds, glyphs))
    assert candidates(refs, preds, None) == []
    (group,) = candidates(refs, preds, glyphs)
    assert (refs, preds, glyphs) == inputs
    members, j, iou, coverage = group
    assert members == [0, 1] and j == 0
    assert iou == pytest.approx(2 / 3)
    assert coverage == pytest.approx(0.875)
    preds[0].update(content="wrong", confidence=0.0)
    preds[1].update(content="different", confidence=1.0)
    assert candidates(refs, preds, glyphs) == [group]


def test_disjoint_print_allows_intersecting_margins_but_not_shared_letters():
    refs, preds, glyphs = example()
    preds[0] = item("A", 0.1, 0.65)
    assert candidates(refs, preds, glyphs)
    glyphs[1] = letter("B", 0.6)
    assert not candidates(refs, preds, glyphs)


@pytest.mark.parametrize(
    "glyphs",
    [
        [letter("A", 0.2)],
        [letter("A", 0.2), letter("B", 0.3)],
        [letter("A", 0.2), letter("B", 0.5)],
        [letter("A", 0.2), letter("C", 0.8)],
        [letter("A", 0.2), letter("B", 0.8), letter("!", 0.2, 0.17)],
    ],
)
def test_requires_all_and_only_the_reference_print(glyphs):
    refs, preds, _ = example()
    assert not candidates(refs, preds, glyphs)


def test_excludes_competitors_nonconsecutive_parts_and_claimed_references():
    refs, preds, glyphs = example()

    def forbidden():
        pytest.fail("No glyphs needed for a disqualified group")

    assert not candidates(refs, preds, forbidden, claimed=True)
    assert not candidates(refs, preds + [preds[0]], forbidden)
    assert not candidates([*refs, item("competing", 0.1, 0.25)], preds, forbidden)
    preds.insert(1, item("other", 0.1, 0.2, top=0.6, bottom=0.7))
    assert not candidates(refs, preds, glyphs)


@pytest.mark.parametrize(
    "change",
    [
        {"category": "Table"},
        {"category": "Figure"},
        {"content": "  "},
        {"content": "<br>"},
        {"page": 2},
        {"source_multipart": True},
        {"uncertain": True},
        {"bbox": []},
    ],
)
def test_rejects_ineligible_fragments(change):
    refs, preds, glyphs = example()
    preds[1].update(change)
    assert not candidates(refs, preds, glyphs)


@pytest.mark.parametrize(
    "change",
    [
        {"uncertain": True},
        {"alternatives": ["A D"]},
        {"source_category": "table"},
        {"source_region": {"quad": [0.1, 0.2, 0.8, 0.2, 0.9, 0.3, 0.1, 0.3]}},
    ],
)
def test_rejects_ambiguous_or_structured_references(change):
    refs, preds, glyphs = example()
    refs[0].update(change)
    assert not candidates(refs, preds, glyphs)


def test_loads_the_pdf_once_for_two_padded_groups():
    refs, preds, glyphs = example()
    refs.append(item("C D", 0.1, 0.9, 0.7, 0.8, source_category="paragraph"))
    preds.extend([item("C", 0.1, 0.45, 0.65, 0.8), item("D", 0.55, 0.9, 0.7, 0.8)])
    glyphs.extend([letter("C", 0.2, 0.75), letter("D", 0.8, 0.75)])
    calls = 0

    def load():
        nonlocal calls
        calls += 1
        return glyphs

    assert [group[:2] for group in candidates(refs, preds, load)] == [([0, 1], 0), ([2, 3], 1)]
    assert calls == 1


def test_page_replay_preserves_provider_order_and_scores_every_fragment():
    refs, preds, glyphs = example()

    def replay(**kwargs):
        return blocks.label_page(refs, preds, geometry_eligible=True, **kwargs)

    assert all(row["correctness"] is None for row in replay())
    assert all(row["correctness"] is None for row in replay(page_glyphs=glyphs, policy="printed_groups_v11"))
    assert all(row["correctness"] is None for row in replay(page_glyphs=[*glyphs, ("?", None, None)]))
    rows = replay(page_glyphs=glyphs)
    assert rows == replay(page_glyphs=lambda: glyphs)
    for row in rows:
        assert row["correctness"] == 1 and row["reference_index"] == 0
        assert row["reason"] == "consecutive_split_match" and row["overlap_rule"] == "printed_split"
        assert row["group_members"] == [0, 1] and row["group_text"] == "A B"
    preds.reverse()
    for row in replay(page_glyphs=glyphs):
        assert row["group_text"] == "B A" and row["correctness"] < 1
