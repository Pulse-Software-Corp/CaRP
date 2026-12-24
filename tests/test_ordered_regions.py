from copy import deepcopy

import pytest

from carp.study import blocks, ordered_regions


def rect(top, bottom, left=0.1, right=0.9):
    return [left, top, right, top, right, bottom, left, bottom]


def run(n, *, missing=0, reverse=False, top=0.1, height=0.8):
    step = height / (n + 2)
    edges = [top + step * i for i in range(n + 3)]
    refs = [
        dict(
            page=1,
            category="Text",
            source_category="paragraph",
            content=f"Entry number {i}",
            bbox=rect(edges[i], edges[i + 1]),
        )
        for i in range(n + 2)
    ]
    preds = deepcopy(refs)
    for i in range(1, missing + 1):
        preds[i].pop("bbox")
    if missing:
        edges[missing + 1] -= 0.4 * step
    else:
        for i in range(2, n + 1, 2):
            edges[i] += 0.4 * step
    for i in range(missing + 1, n + 1):
        preds[i]["bbox"] = rect(edges[i], edges[i + 1])
    if reverse:
        for items in (refs, preds):
            items.reverse()
            for item in items:
                if "bbox" in item:
                    box = item["bbox"]
                    item["bbox"] = rect(1 - box[5], 1 - box[1])
    return refs, preds


@pytest.mark.parametrize("n", [2, 4, 6])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("top,height", [(0.1, 0.8), (0.45, 0.36)])
def test_arbitrary_runs_match_without_using_spelling_confidence_or_absolute_position(n, reverse, top, height):
    refs, preds = run(n, reverse=reverse, top=top, height=height)
    clean = blocks.label_page(refs, preds, geometry_eligible=True)
    for item in preds[1:-1]:
        item.update(content="XXXXX", confidence=1.0)
    extra = dict(preds[0], category="Figure", content="", bbox=rect(0.01, 0.04))
    original = deepcopy((refs, preds))
    rows = blocks.label_page(refs, [extra, *preds], geometry_eligible=True)[1:]
    assert (refs, preds) == original
    assert [r["reference_index"] for r in rows] == list(range(n + 2))
    assert [r["reference_index"] for r in rows] == [r["reference_index"] for r in clean]
    assert all(r.get("overlap_rule") == "ordered_regions" for r in rows[1:-1])
    assert all(r["correctness"] == 0 for r in rows[1:-1])
    assert all(r["correctness"] == 1 for r in clean)


@pytest.mark.parametrize("missing", [1, 2, 4])
@pytest.mark.parametrize("reverse", [False, True])
def test_unboxed_slots_explain_order_but_receive_no_credit(missing, reverse):
    refs, preds = run(missing + 1, missing=missing, reverse=reverse)
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    for i, (pred, row) in enumerate(zip(preds, rows, strict=True)):
        if "bbox" not in pred:
            assert row["reference_index"] is None and row["correctness"] is None
        elif i not in (0, len(preds) - 1):
            assert row["reference_index"] == i and row["overlap_rule"] == "ordered_regions"


def propose(refs, preds, output, glyphs=None):
    rb, pb = (list(map(blocks.rectangle, items)) for items in (refs, preds))
    intersections = [[blocks.overlap(p, r) for r in rb] for p in pb]
    rt, pt = (list(map(blocks.normalized, items)) for items in (refs, preds))
    return list(ordered_regions.pairs(refs, preds, rb, pb, intersections, rt, pt, output, lambda: glyphs))


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate_prediction",
        "duplicate_reference",
        "missing_anchor",
        "moved_anchor",
        "existing_group",
        "gap",
        "unboxed_child",
        "extra_slot",
        "bad_box",
        "page",
        "reversed",
        "uncertain",
        "shared_center",
        "partial_words",
        "printed",
        "displaced_word",
    ],
)
def test_conflicts_veto_the_whole_interval(issue):
    refs, preds = run(4)
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="verified_neighbors_v24")
    assert propose(refs, preds, output) == [(1, 1), (2, 2), (3, 3), (4, 4)]
    glyphs = None
    if issue == "duplicate_prediction":
        preds.append(deepcopy(preds[1]))
        output.append(dict(output[1]))
    elif issue == "duplicate_reference":
        refs.append(deepcopy(refs[1]))
    elif issue == "missing_anchor":
        output[0]["reference_index"] = None
    elif issue == "moved_anchor":
        output[0]["reference_index"] = 1
    elif issue == "existing_group":
        output[-1]["reference_indices"] = [4, 5]
    elif issue == "gap":
        preds[2]["bbox"][1] = preds[2]["bbox"][3] = preds[2]["bbox"][1] + 0.01
    elif issue == "unboxed_child":
        preds[2].update(bbox=None, grounded_words=[[0.1, 0.27, 0.3, 0.33]])
        output[2]["reason"] = "missing_or_invalid_block_box"
    elif issue == "extra_slot":
        preds.insert(2, dict(preds[1], bbox=None))
        output.insert(2, dict(output[1], reason="missing_or_invalid_block_box"))
    elif issue == "bad_box":
        preds[2]["bbox"] = [0, 0, 0, 0]
    elif issue == "page":
        preds[2]["page"] = 2
    elif issue == "reversed":
        preds[1], preds[2] = preds[2], preds[1]
    elif issue == "uncertain":
        refs[2]["uncertain"] = True
    elif issue == "shared_center":
        preds[1]["bbox"][5] = preds[1]["bbox"][7] = 0.45
    elif issue == "partial_words":
        preds[1]["support"] = dict(source="word_boxes", boxes=[[0.1, 0.25, 0.9, 0.34]], tokens=["Entry"])
    elif issue == "printed":
        mark = (0.15, 0.25, 0.17, 0.3)
        glyphs = [("X", mark, mark)]
    elif issue == "displaced_word":
        preds.append(dict(preds[0], bbox=rect(0, 0.05), grounded_words=[[0.1, 0.27, 0.3, 0.33]]))
        output.append(dict(output[1]))
    assert not propose(refs, preds, output, glyphs)


def test_complete_word_evidence_can_locate_wrong_text_but_conflicts_veto_the_run():
    refs, preds = run(2)
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="verified_neighbors_v24")
    glyphs = []
    for ref, pred in zip(refs, preds, strict=True):
        top = max(ref["bbox"][1], pred["bbox"][1]) + 0.005
        bottom = min(ref["bbox"][5], pred["bbox"][5]) - 0.005
        left, right = (0.1, top, 0.45, bottom), (0.55, top, 0.9, bottom)
        glyphs.extend((c, left, left) for c in ref["content"])
        pred.update(content="Wrong reading", confidence=0.0)
        pred["support"] = dict(source="word_boxes", boxes=[left, right], tokens=["Wrong", "reading"])
    assert propose(refs, preds, output, glyphs) == [(1, 1), (2, 2)]
    assert not propose(refs, preds, output, glyphs + [glyphs[len(refs[0]["content"])]])
    broken = deepcopy(preds)
    broken[1]["support"]["tokens"][1] = "incomplete"
    assert not propose(refs, broken, output, glyphs)
    preds[1]["support"]["boxes"][1] = (0.55, 0.51, 0.9, 0.55)
    assert not propose(refs, preds, output, glyphs)


def test_print_can_locate_boxes_without_native_words_but_must_agree_on_ink():
    refs, preds = run(2)
    glyphs = []
    for ref, pred in zip(refs, preds, strict=True):
        top = max(ref["bbox"][1], pred["bbox"][1]) + 0.01
        for k, char in enumerate(ref["content"]):
            left = 0.15 + k * 0.04
            ink = (left, top, left + 0.03, top + 0.06)
            glyphs.append((char, ink, ink))
    preds[1]["content"] = "ZZZZ"
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="verified_neighbors_v24")
    assert propose(refs, preds, output, glyphs) == [(1, 1), (2, 2)]
    rows = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert rows[1]["reference_index"] == 1 and rows[1]["correctness"] == 0
    assert rows[2]["reference_index"] == 2 and rows[2]["correctness"] == 1
    index = sum(len(ref["content"]) for ref in refs[:2])
    ink = (0.15, 0.52, 0.18, 0.55)
    glyphs[index] = (glyphs[index][0], ink, ink)
    assert not propose(refs, preds, output, glyphs)


def test_anchor_word_evidence_uses_the_native_reading_before_scoring():
    refs, preds = run(2)
    for ref, pred in zip(refs, preds, strict=True):
        top = max(ref["bbox"][1], pred["bbox"][1]) + 0.005
        bottom = min(ref["bbox"][5], pred["bbox"][5]) - 0.005
        ref["content"] = pred["content"] = "Entry"
        pred["support"] = dict(source="word_boxes", boxes=[[0.1, top, 0.9, bottom]], tokens=["Entry"])
    refs[0]["content"] = "Area $x$"
    preds[0]["content"] = r"Area $\frac{1}{2}$"
    preds[0]["support"].update(
        boxes=[[0.1, 0.12, 0.45, 0.28], [0.55, 0.12, 0.9, 0.28]], tokens=["Area", "1/2"]
    )
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows[0]["prediction_characters"] != len(blocks.normalized(preds[0]))
    assert [r["reference_index"] for r in rows] == [0, 1, 2, 3]
    assert all(r["overlap_rule"] == "ordered_regions" for r in rows[1:-1])
    preds[0]["support"]["tokens"] = ["Area", "frac12"]
    rejected = blocks.label_page(refs, preds, geometry_eligible=True)
    assert not any(r.get("overlap_rule") == "ordered_regions" for r in rejected)
