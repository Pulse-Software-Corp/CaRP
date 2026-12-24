from copy import deepcopy

import pytest

from carp.study import blocks, code_rows


def item(text, box, category="Text", *, words=None, **extra):
    x, y, r, d = box
    if words:
        extra["support"] = dict(source="word_boxes", boxes=words, tokens=text.split())
    return dict(page=1, content=text, category=category, bbox=[x, y, r, y, r, d, x, d], **extra)


def stack():
    refs = [item("load alpha select values save beta", (0.1, 0.1, 0.7, 0.5), source_category="code")]
    preds = [
        item("load alpha", (0.1, 0.1, 0.7, 0.23), words=[(0.11, 0.11, 0.3, 0.19), (0.31, 0.11, 0.69, 0.19)]),
        item(
            "select values", (0.1, 0.2, 0.6, 0.33), words=[(0.11, 0.24, 0.3, 0.31), (0.31, 0.24, 0.58, 0.31)]
        ),
        item("save beta", (0.1, 0.34, 0.56, 0.5), words=[(0.11, 0.35, 0.28, 0.49), (0.3, 0.35, 0.55, 0.49)]),
    ]
    return refs, preds


def candidates(refs, preds, labels):
    rb = list(map(blocks.rectangle, refs))
    pb = list(map(blocks.rectangle, preds))
    hits = [[blocks.overlap(x, y) for y in rb] for x in pb]
    return list(code_rows.groups(refs, preds, rb, pb, hits, list(map(blocks.normalized, refs)), labels))


def test_code_stack_preserves_all_native_members_and_the_full_reading():
    refs, preds = stack()
    neighbor = item("Elsewhere", (0.73, 0.1, 0.92, 0.3))
    refs.append(neighbor)
    preds.append(dict(neighbor))
    before = deepcopy((refs, preds))
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="isolated_pairs_v20")
    assert all(row["reference_index"] is None for row in old[:3])
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == before
    assert rows[-1] == old[-1] and rows[-1]["reference_index"] == 1
    for row in rows[:3]:
        assert row["overlap_rule"] == "code_rows" and row["reason"] == "consecutive_split_match"
        assert row["reference_index"] == 0 and row["group_members"] == [0, 1, 2]
        assert row["group_iou"] == pytest.approx(1)
        assert row["group_coverage"] == pytest.approx(0.84)
        assert row["group_text"] == refs[0]["content"] and row["correctness"] == 1
    preds[0].update(confidence=0.001)
    preds[1]["support"]["tokens"] = ["other", "spelling"]
    assert blocks.label_page(refs, preds, geometry_eligible=True) == rows
    assert all(row["correctness"] is None for row in blocks.label_page(refs, preds, geometry_eligible=False))


def test_rendered_table_and_incorrect_outputs_still_cost_edits():
    refs, preds = stack()
    preds[1].update(category="Table", content="<table><tr><td>select</td><td>wrong</td></tr></table>")
    preds[2]["category"] = "List-item"
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    for row in rows:
        assert row["overlap_rule"] == "code_rows"
        assert row["group_text"] == "load alpha select wrong save beta"
        assert 0 < row["correctness"] < 0.95


@pytest.mark.parametrize("claim", ["member", "reference"])
def test_claimed_items_cannot_be_reassigned(claim):
    refs, preds = stack()
    labels = blocks.label_page(refs, preds, geometry_eligible=True, policy="isolated_pairs_v20")
    assert candidates(refs, preds, labels)
    if claim == "member":
        labels[1].update(reference_index=1, reason="resolved_overlap_match", correctness=0.1)
    else:
        preds.append(item("Elsewhere", (0.73, 0.1, 0.92, 0.3)))
        labels.append(dict(reference_index=1, reference_indices=[1, 0], reason="consecutive_reference_match"))
    assert not candidates(refs, preds, labels)


@pytest.mark.parametrize(
    "problem",
    [
        "prose",
        "uncertain",
        "quad",
        "partial",
        "unsupported",
        "token",
        "word_page",
        "duplicate",
        "overlapping_word",
        "misplaced",
        "order",
        "multipart",
        "other_evidence",
        "cross_page",
        "interruption",
        "rival",
        "child",
        "reference",
        "sparse",
        "ragged",
        "blank",
    ],
)
def test_code_rows_require_complete_unambiguous_ownership(problem):
    refs, preds = stack()
    support = preds[1]["support"]
    if problem == "prose":
        refs[0]["source_category"] = "paragraph"
    elif problem == "uncertain":
        refs[0]["uncertain"] = True
    elif problem == "quad":
        refs[0]["source_region"] = dict(quad=[[1, 2], [3, 4], [5, 6], [7, 8]])
    elif problem == "partial":
        support["tokens"].pop()
    elif problem == "unsupported":
        preds[1].pop("support")
    elif problem == "token":
        support["tokens"][1] = ""
    elif problem == "word_page":
        support["page"] = 2
    elif problem == "duplicate":
        support["boxes"][1] = support["boxes"][0]
    elif problem == "overlapping_word":
        support["boxes"][1] = (0.31, 0.205, 0.58, 0.235)
    elif problem == "misplaced":
        support["boxes"][1] = (0.31, 0.355, 0.55, 0.42)
    elif problem == "order":
        preds.reverse()
    elif problem == "multipart":
        preds[1]["source_multipart"] = True
    elif problem == "other_evidence":
        preds[1]["grounded_words"] = [support["boxes"][0]]
    elif problem == "cross_page":
        preds[1]["page"] = 2
    elif problem == "interruption":
        preds.insert(1, item("Other", (0.8, 0.1, 0.95, 0.35)))
    elif problem == "rival":
        preds.append(dict(preds[1]))
    elif problem == "child":
        preds.append(item("Other", (0.8, 0.1, 0.95, 0.35), words=[support["boxes"][0]]))
    elif problem == "reference":
        refs.append(item("Rival", (0.6, 0.1, 0.69, 0.3)))
    elif problem == "sparse":
        preds[0]["support"]["boxes"][1] = (0.31, 0.11, 0.5, 0.19)
    elif problem == "ragged":
        preds[1]["bbox"][0] = preds[1]["bbox"][6] = 0.16
    else:
        preds[1]["content"] = " "
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="isolated_pairs_v20")
    assert not candidates(refs, preds, old)
    assert blocks.label_page(refs, preds, geometry_eligible=True) == old
