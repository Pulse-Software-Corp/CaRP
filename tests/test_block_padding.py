from copy import deepcopy

import pytest

from carp.study.blocks import ENCLOSED_FORM_POLICY, FORM_POLICY, OVERLAP_POLICY, PADDING_POLICY, label_page


def box(content, x, y, right, bottom, **extra):
    return dict(
        content=content,
        category="Text",
        page=1,
        bbox=[x, y, right, y, right, bottom, x, bottom],
        **extra,
    )


def pair():
    refs = [box("Top line", 0.4, 0.12, 1, 0.22), box("Body text", 0, 0.22, 1, 0.52)]
    words = [
        [[0.40, 0.12, 0.58, 0.22], [0.61, 0.12, 1.0, 0.22]],
        [[0.0, 0.21, 0.45, 0.51], [0.52, 0.21, 1.0, 0.51]],
    ]
    preds = [box("Top line", 0.40, 0.08, 1, 0.23), box("Body text", 0, 0.17, 1, 0.52)]
    for row, positions in zip(preds, words, strict=True):
        row["support"] = dict(source="word_boxes", boxes=positions)
    return refs, preds


def run(refs, preds, **kwargs):
    original = deepcopy((refs, preds))
    result = label_page(refs, preds, geometry_eligible=True, **kwargs)
    assert (refs, preds) == original
    return result


def test_padding_evidence_is_symmetric_and_preserves_native_geometry():
    refs, preds = pair()
    assert ENCLOSED_FORM_POLICY == "form_labels_v8" and FORM_POLICY == "form_labels_v7"
    assert PADDING_POLICY == "word_padding_v6" and OVERLAP_POLICY == "overlap_aware_v5"
    before = run(refs, preds, policy=OVERLAP_POLICY)
    assert all(r["reason"] == "split_merge_overlap_ambiguity" for r in before)
    rows = run(refs, preds)
    assert rows == run(refs, preds, policy=ENCLOSED_FORM_POLICY)
    assert rows == run(refs, preds, policy=FORM_POLICY)
    assert rows == run(refs, preds, policy=PADDING_POLICY)
    assert [r["reference_index"] for r in rows] == [0, 1]
    assert [r["best_iou"] for r in rows] == [r["best_iou"] for r in before]
    for r in rows:
        assert r["overlap_rule"] == "word_padding" and r["correctness"] == 1
        assert r["padding_evidence"] == [
            dict(
                prediction_index=1,
                reference_index=0,
                original_overlap=pytest.approx(0.5),
                trimmed_overlap=pytest.approx(0.1),
            )
        ]
    high, low = run(refs, [dict(preds[1], content="ZZZZ", confidence=1), dict(preds[0], confidence=0)])
    assert high["reference_index"] == 1 and high["correctness"] == 0
    assert low["reference_index"] == 0 and low["correctness"] == 1
    assert high["padding_evidence"][0]["prediction_index"] == 0


def test_padding_respects_eligibility_and_existing_versions():
    refs, preds = pair()
    assert all(r["correctness"] is None for r in label_page(refs, preds, geometry_eligible=False))
    for invalid in [dict(refs[0], uncertain=True), dict(refs[0], page=2), dict(refs[0], category="Table")]:
        assert all(r["correctness"] is None for r in run([invalid, refs[1]], preds))
    refs[1]["content"] = "[Body text](https://example.org)"
    assert run(refs, refs) == run(refs, refs, policy=OVERLAP_POLICY)
    assert (
        run(refs, [refs[0], dict(refs[1], content="Body text")], policy=OVERLAP_POLICY)[1]["correctness"] == 1
    )


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "fault", ["missing", "page", "source", "empty", "single", "outlier", "illformed", "foreign", "tiny"]
)
def test_padding_requires_both_full_sets_of_valid_word_boxes(side, fault):
    refs, preds = pair()
    support = preds[side]["support"]
    boxes = support["boxes"]
    if fault == "missing":
        del preds[side]["support"]
    elif fault == "page":
        support["page"] = 2
    elif fault == "source":
        support["source"] = "raw_words"
    elif fault == "empty":
        boxes.clear()
    elif fault == "single":
        boxes.pop()
    elif fault == "outlier":
        boxes.append([0.5, 0.8, 0.7, 0.85])
    elif fault == "illformed":
        boxes.append([0.4, 0.18, float("nan"), 0.33])
    elif fault == "foreign":
        boxes.append([0.43, 0.19, 0.52, 0.23] if side == 0 else [0.43, 0.21, 0.52, 0.25])
    elif fault == "tiny":
        boxes[1][2] = 0.65
    assert all(r["correctness"] is None for r in run(refs, preds))


def test_unresolved_third_competitor_vetoes_both_new_matches():
    refs, preds = pair()
    third = box("small duplicate", 0.1, 0.3, 0.2, 0.35)
    assert all(r["correctness"] is None for r in run(refs, [*preds, third]))
    assert all(r["correctness"] is None for r in run(refs, [*preds, preds[0]]))


def test_word_support_does_not_relax_original_threshold():
    refs, preds = pair()
    preds[0]["bbox"][1] = preds[0]["bbox"][3] = 0.02
    result = run(refs, preds)
    assert result[0]["best_iou"] < 0.5
    assert all(r["correctness"] is None for r in result)


@pytest.mark.parametrize("side", [0, 1])
def test_duplicate_word_box_is_not_independent_padding_evidence(side):
    refs, preds = pair()
    pieces = preds[side]["support"]["boxes"]
    pieces.append(list(pieces[0]))
    assert all(r["correctness"] is None for r in run(refs, preds))
