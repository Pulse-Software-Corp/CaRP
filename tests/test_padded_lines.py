from copy import deepcopy

import pytest

from carp.study import blocks, overlap_lines


def _box(y, margin):
    return [0.1, y - margin, 0.495, y - margin, 0.495, y + margin, 0.1, y + margin]


def rows():
    refs, preds = [], []
    for i, text in enumerate(("North west district office", "South central district office")):
        y = 0.1 + i * 0.0154
        words = []
        for k in range(4):
            x = 0.1 + k * 0.1
            top = y - 0.0025 - 0.003 * k
            words.append([x, top, x + 0.095, top + 0.014])
        refs.append(dict(content=text, category="Text", bbox=_box(y, 0.01), page=1))
        support = dict(source="word_boxes", tokens=text.split(), boxes=words)
        preds.append(dict(content=text, category="Text", bbox=_box(y, 0.0165), page=1, support=support))
    return refs, preds


def proposals(refs, preds, **other):
    rb, pb = (list(map(blocks.rectangle, items)) for items in (refs, preds))
    intersections = [[blocks.overlap(p, r) for r in rb] for p in pb]
    rt, pt = (list(map(blocks.normalized, items)) for items in (refs, preds))
    output = [
        dict(reference_index=None, reason="split_merge_overlap_ambiguity", best_iou=max(row)[0])
        for row in intersections
    ]
    output[1].update(other)
    before = deepcopy(output)
    result = list(overlap_lines.pairs(refs, preds, rb, pb, intersections, rt, output, padded_text=pt))
    assert output == before
    return result


def test_padded_lines_preserve_native_order_and_wrong_words():
    refs, preds = rows()
    preds[0]["content"] = "<sup>3</sup> completely different words"
    preds[0]["support"]["tokens"] = ["3", "completely", "different", "words"]
    preds[0]["confidence"] = 1.0
    assert proposals(refs, preds[::-1]) == [(0, 1), (1, 0)]
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="form_labels_v23")
    assert all(row["reference_index"] is None for row in old)
    result = blocks.label_page(refs, preds[::-1], geometry_eligible=True)
    assert [row["reference_index"] for row in result] == [1, 0]
    assert all(row["overlap_rule"] == "padded_lines" for row in result)
    assert result[0]["correctness"] == 1
    assert result[1]["correctness"] < 0.5
    assert proposals(refs, preds, reference_index=1, reason="resolved_overlap_match") == [(0, 0)]
    assert not proposals(refs, preds, reference_index=1, group_members=[0, 1])


@pytest.mark.parametrize("issue", ["unverified", "wrong", "duplicate", "crossing", "truncated", "extra"])
def test_padded_line_needs_independent_and_complete_word_evidence(issue):
    refs, preds = rows()
    support = preds[1]["support"]
    if issue == "unverified":
        refs[1]["uncertain"] = True
    elif issue == "wrong":
        support["tokens"][1] = "other"
    elif issue == "duplicate":
        support["boxes"][1] = support["boxes"][0]
    elif issue == "crossing":
        support["boxes"][1] = preds[0]["support"]["boxes"][1]
    elif issue == "truncated":
        support["boxes"].pop()
    else:
        preds.append(dict(preds[1]))
    assert not proposals(refs, preds)
