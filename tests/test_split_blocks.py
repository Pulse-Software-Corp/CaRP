import numpy as np
import pytest

from carp.study.blocks import LEGACY_POLICY, label_page
from carp.study.statistics import common_regions


def item(content, x=0.0, y=0.0, right=1.0, bottom=1.0, **extra):
    return dict(content=content, bbox=[x, y, right, y, right, bottom, x, bottom], **extra)


def halves():
    return [item("Left", right=0.5), item("right", x=0.5)]


def test_menu_and_legacy_replay():
    reference = [item("TRANSLATION\nOF THE\nMENU.", category="Title")]
    parts = [
        item("# TRANSLATION", bottom=0.23, category="Title", confidence=0.97),
        item("OF THE", 0.35, 0.48, 0.68, 0.62, confidence=0.96),
        item("# MENU.", 0.18, 0.78, 0.85, 1, category="Title", confidence=0.95),
    ]
    rows = label_page(reference, parts, geometry_eligible=True)
    for row in rows:
        assert row["best_iou"] < 0.5
        assert row["group_members"] == [0, 1, 2]
        assert row["reference_index"] == 0 and row["correctness"] == 1
        assert row["group_text"] == "TRANSLATION OF THE MENU."
        assert row["group_iou"] == 1
        assert row["group_coverage"] == pytest.approx(0.23 + 0.33 * 0.14 + 0.67 * 0.22)
    assert all(r["correctness"] is None for r in label_page(reference, parts, geometry_eligible=False))
    legacy = label_page(reference, parts, geometry_eligible=True, policy=LEGACY_POLICY)
    assert all(r["correctness"] is None for r in legacy)
    with pytest.raises(ValueError, match="policy"):
        label_page(reference, parts, geometry_eligible=True, policy="unknown")


def test_text_does_not_choose_geometry_or_order():
    ref = [item("Left right")]
    pairs = halves()
    for order in (pairs, pairs[::-1]):
        labels = label_page(ref, order, geometry_eligible=True)
        assert [r["reference_index"] for r in labels] == [0, 0]
        assert labels[0]["correctness"] == labels[1]["correctness"]
        assert (labels[0]["correctness"] == 1) == (order == pairs)
    pairs[0].update(content="X", confidence=0)
    labels = label_page(ref, pairs, geometry_eligible=True)
    assert all(r["group_text"] == "X right" and r["correctness"] == pytest.approx(0.6) for r in labels)
    for part in pairs:
        part["confidence"] = 1
    assert label_page(ref, pairs, geometry_eligible=True) == labels


def test_alternate_reading_and_marker():
    ref = [item("* Left Right", category="Footnote", alternatives=["* Left right"])]
    parts = halves()
    parts[0]["content"] = "• Left"
    labels = label_page(ref, parts, geometry_eligible=True)
    assert all(r["reading"] == 1 and r["correctness"] == 1 for r in labels)
    parts[0]["content"] = "• LEFT"
    assert label_page(ref, parts, geometry_eligible=True)[0]["correctness"] < 1


@pytest.mark.parametrize(
    "parts",
    [
        [item("L", right=0.55), item("R", x=0.3)],
        [item("L", right=0.25), item("R", x=0.25, right=0.45)],
        [item("L", right=0.1), item("R", x=0.9)],
        [item("L", right=0.19), item("R", x=0.81)],
        [item("L", right=0.6), item("R", x=0.6, right=1.2)],
        [item("L", right=0.5), item("R", x=0.5, category="Figure")],
        [item("L", right=0.4), item("X", x=2, right=3), item("R", x=0.6)],
        [item("L", right=0.4), dict(content="X"), item("R", x=0.6)],
        [*halves(), item("duplicate", right=0.5)],
        [item("L", right=0.15), item("R", x=0.15, right=0.29), item("s", x=0.5, right=0.51, bottom=0.1)],
    ],
)
def test_reject_ambiguous_sparse_and_nonconsecutive(parts):
    assert all(r["correctness"] is None for r in label_page([item("L R")], parts, geometry_eligible=True))


def test_reject_cross_reference_or_uncertain():
    for refs in [
        [item("Left right", uncertain=True)],
        [item("")],
        [item("Left right"), item("X", 0.49, 0, 0.51, 1)],
    ]:
        assert all(r["correctness"] is None for r in label_page(refs, halves(), geometry_eligible=True))
    single = item("independent", x=2, right=3)
    rows = label_page([item("Left right"), single], [*halves(), single], geometry_eligible=True)
    assert (
        rows[-1]
        == label_page(
            [item("Left right"), single], [*halves(), single], geometry_eligible=True, policy=LEGACY_POLICY
        )[-1]
    )
    assert [r["reference_index"] for r in rows] == [0, 0, 1]


def test_shared_region_requires_one_native_prediction_even_if_confidence_missing():
    split = dict(
        d=np.array([0, 0, 0]), c=np.array([0.1, np.nan, 0.9]), pulse=np.ones(3), region=np.array([1, 1, 2])
    )
    other = dict(d=np.array([0, 0]), c=np.ones(2), pulse=np.ones(2), region=np.array([1, 2]))
    assert common_regions({"a": split, "b": other}) == [2]
    split["c"][1] = 0.6
    assert common_regions({"a": split, "b": other}) == [2]
    split["d"][1] = 1
    with pytest.raises(ValueError, match="document boundaries"):
        common_regions({"a": split, "b": other})
