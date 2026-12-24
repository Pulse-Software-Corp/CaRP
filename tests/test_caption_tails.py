from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, box, category="Text", words=None):
    x, y, r, d = box
    row = dict(page=1, category=category, content=text, bbox=[x, y, r, y, r, d, x, d])
    if words is not None:
        row["support"] = dict(source="word_boxes", boxes=words)
    return row


def caption():
    text = "The artist designed the decorations for the opening of the new theatre."
    refs = [
        item("Stage design " + text, (0.1, 0.5, 0.9, 0.7), "Caption"),
        item("Plate 7", (0.68, 0.705, 0.76, 0.715)),
        item("By A. Doe", (0.80, 0.705, 0.89, 0.715), "Caption"),
    ]
    rows = []
    for i in range(6):
        y = 0.54 + 0.02 * i
        rows.extend([(0.1, y, 0.47, y + 0.02), (0.48, y, 0.7 if i == 5 else 0.9, y + 0.02)])
    preds = [
        item(
            "Stage design", (0.1, 0.5, 0.9, 0.54), "Title", [(0.1, 0.5, 0.46, 0.54), (0.47, 0.5, 0.9, 0.54)]
        ),
        item(text, (0.1, 0.54, 0.9, 0.66), words=rows),
        item(
            "By A. Doe",
            (0.8, 0.665, 0.89, 0.675),
            words=[(0.8, 0.665, 0.84, 0.675), (0.845, 0.665, 0.89, 0.675)],
        ),
    ]
    return refs, preds


def test_only_supported_prefix_is_scored_and_credit_is_not_relocated():
    refs, preds = caption()
    for credit in ("By A. Doe", "Different author"):
        preds[-1]["content"] = credit
        before = deepcopy((refs, preds))
        title, body, tail = blocks.label_page(refs, preds, geometry_eligible=True)
        assert before == (refs, preds)
        for row in (title, body):
            assert row["group_members"] == [0, 1] and row["reference_index"] == 0
            assert row["reason"] == "consecutive_split_match"
            assert row["correctness"] == 1
            assert row["group_iou"] == pytest.approx(0.8)
            assert row["group_coverage"] == pytest.approx(0.8)
        assert tail["reason"] == "no_unambiguous_geometry_match"
        assert tail["overlap_rule"] == "detached_caption_line"
        assert tail["reference_index"] is tail["correctness"] is None
        assert "group_members" not in tail


@pytest.mark.parametrize(
    "change",
    [
        lambda refs, preds: refs.pop(),
        lambda refs, preds: refs.append(dict(refs[-1])),
        lambda refs, preds: refs[-1].update(uncertain=True),
        lambda refs, preds: refs[-1].update(bbox=item("", (0.8, 0.73, 0.89, 0.74))["bbox"]),
        lambda refs, preds: preds.append(dict(refs[-1])),
        lambda refs, preds: preds[-1].pop("support"),
        lambda refs, preds: preds[-1].update(source_multipart=True),
        lambda refs, preds: preds[0]["support"].update(page=2),
        lambda refs, preds: preds[1]["support"]["boxes"].__setitem__(-1, (0.48, 0.64, 0.89, 0.66)),
        lambda refs, preds: preds[-1]["support"].update(boxes=[(0.8, 0.67, 0.81, 0.675)]),
    ],
)
def test_without_independent_evidence_keep_the_original_group(change):
    refs, preds = caption()
    change(refs, preds)
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(r["group_members"] == [0, 1, 2] for r in result[:3])


def test_printed_pages_and_previous_policies_keep_the_original_group():
    refs, preds = caption()
    box = (0.81, 0.665, 0.82, 0.675)
    for options in (dict(page_glyphs=[("B", box, box)]), dict(policy=blocks.WORD_GROUP_POLICY)):
        result = blocks.label_page(refs, preds, geometry_eligible=True, **options)
        assert all(r["group_members"] == [0, 1, 2] for r in result)
    assert all(r["reference_index"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))
