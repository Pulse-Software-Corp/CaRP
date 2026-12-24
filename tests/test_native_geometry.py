from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def block(text, left, right):
    return dict(page=1, content=text, category="Text", bbox=[left, 0.1, right, 0.1, right, 0.3, left, 0.3])


def sample(source):
    refs = [block("Two lines", 0.1, 0.5), block("Neighbour", 0.55, 0.95)]
    pred = block("Two lines", 0.1, 0.74)
    lines = [[0.1, 0.1, 0.5, 0.19], [0.1, 0.21, 0.49, 0.3]]
    if source == "support":
        pred["support"] = dict(source="word_boxes", boxes=lines, tokens=["Two", "lines"])
    else:
        pred[source] = lines
    return refs, [pred]


@pytest.mark.parametrize("source", ["grounded_lines", "grounded_words", "support"])
def test_only_complete_native_evidence_resolves_a_margin(source):
    refs, preds = sample(source)
    before = deepcopy((refs, preds))
    [old] = label_page(refs, preds, geometry_eligible=True, policy="table_rows_v15")
    assert old["correctness"] is None
    [row] = label_page(refs, preds, geometry_eligible=True)
    assert row["correctness"] == 1 and row["reference_index"] == 0
    assert row["overlap_rule"] == ("native_lines" if source == "grounded_lines" else "native_words")
    assert row["support"]["envelope_iou"] == 1 and row["support"]["parent_iou"] < 0.7
    assert (refs, preds) == before
    assert label_page(refs, preds, geometry_eligible=False)[0]["correctness"] is None
    refs[0].update(content="Bad reading")
    preds[0].update(confidence=0.0)
    [bad] = label_page(refs, preds, geometry_eligible=True)
    assert bad["support"] == row["support"] and bad["correctness"] < 0.95


@pytest.mark.parametrize(
    "problem", ["duplicate", "bad", "contradiction", "other", "page", "uncertain", "partial", "unowned"]
)
def test_reject_conflicting_or_incomplete_evidence(problem):
    refs, preds = sample("grounded_lines")
    pred = preds[0]
    if problem == "duplicate":
        pred["grounded_lines"].append(pred["grounded_lines"][0])
    if problem == "bad":
        pred["grounded_lines"][0][0] = float("nan")
    if problem == "contradiction":
        pred["grounded_words"] = [[0.1, 0.1, 0.47, 0.2], [0.56, 0.2, 0.7, 0.29]]
    if problem == "other":
        preds.append(block("Competing", 0.1, 0.2))
    if problem == "page":
        pred["page"] = 2
    if problem == "uncertain":
        refs[0]["uncertain"] = True
    if problem in {"partial", "unowned"}:
        refs, preds = sample("support")
        if problem == "partial":
            preds[0]["content"] += " with an ungrounded continuation"
        else:
            preds[0]["support"].pop("tokens")
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] is None
