from copy import deepcopy

import pytest

from carp.study import blocks


def page():
    refs, preds, glyphs = [], [], []
    for i in range(8):
        x, y = 0.19 + 0.49 * (i % 2), 0.13 + 0.18 * (i // 2)
        right, bottom = x + 0.132, y + 0.012
        box = [x, y, right, y, right, bottom, x, bottom]
        tokens = [f"token{i}{k}" for k in range(4)]
        words = []
        for k, token in enumerate(tokens):
            start = x + k * 0.034
            words.append([n / 0.85 for n in (start, y, start + 0.03, bottom)])
            width = 0.03 / len(token)
            for j, letter in enumerate(token):
                left = start + j * width
                ink = [left, y, left + width, bottom]
                glyphs.append((letter, ink, ink))
        ref = dict(page=1, category="Text", content=" ".join(tokens), bbox=box)
        support = dict(source="word_boxes", boxes=words, tokens=tokens)
        refs.append(ref)
        preds.append(dict(ref, bbox=[n / 0.85 for n in box], support=support))
    return refs, preds, glyphs


def test_project_boxes_without_replacing_text_or_native_locations():
    refs, preds, glyphs = page()
    preds[0]["support"]["tokens"][0] = "incorrect"
    preds[0]["content"] = " ".join(preds[0]["support"]["tokens"])
    original = deepcopy(preds)
    for options in (dict(geometry_eligible=False), dict(geometry_eligible=True, policy="isolated_pairs_v20")):
        old = blocks.label_page(refs, preds, page_glyphs=glyphs, **options)
        assert all(row["reference_index"] is None for row in old)
    result = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert preds == original
    assert [r["reference_index"] for r in result] == list(range(8))
    assert result[0]["correctness"] < 0.95
    for ref, row in zip(refs, result, strict=True):
        assert row["overlap_rule"] == "pdf_scale"
        proof = row["scale_evidence"]
        assert proof["anchors"] == 31
        assert proof["scale"] == pytest.approx(0.85)
        assert proof["box"] == pytest.approx(blocks.rectangle(ref))
        assert proof["native_iou"] == 0
        assert proof["iou"] == pytest.approx(1)


@pytest.mark.parametrize(
    "issue",
    [
        "stale",
        "empty",
        "missing",
        "duplicate",
        "rival",
        "axes",
        "mixed",
        "unsupported",
        "existing",
        "truncated",
        "no_print",
        "tiny_ink",
        "empty_middle",
        "other_page",
    ],
)
def test_reject_partial_or_conflicting_page_repairs(issue):
    refs, preds, glyphs = page()
    if issue == "stale":
        preds[0]["content"] = "different"
    elif issue == "empty":
        preds[0]["content"] = ""
    elif issue == "missing":
        del preds[1]["support"]
    elif issue == "duplicate":
        preds.append(deepcopy(preds[1]))
    elif issue == "rival":
        refs.append(deepcopy(refs[1]))
    elif issue in {"axes", "mixed"}:
        for pred in preds if issue == "axes" else preds[:1]:
            for box in [pred["bbox"], *pred["support"]["boxes"]]:
                box[::2] = [n * 0.9 for n in box[::2]]
    elif issue == "unsupported":
        preds[1]["support"]["source"] = "derived"
    elif issue == "existing":
        preds[1]["bbox"] = refs[1]["bbox"]
    elif issue == "truncated":
        glyphs = glyphs[:-28]
    elif issue == "no_print":
        glyphs = None
    elif issue == "tiny_ink":
        for _, _, ink in glyphs:
            ink[1] += 0.005
            ink[3] -= 0.005
    elif issue == "empty_middle":
        first = refs[0]

        def segment(left, right):
            return dict(first, bbox=[left, 0.13, right, 0.13, right, 0.142, left, 0.142])

        refs[:1] = [segment(0.19, 0.252), segment(0.253, 0.262), segment(0.263, 0.322)]
    elif issue == "other_page":
        preds[0]["page"] = 2
    result = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert all("scale_evidence" not in row for row in result)
