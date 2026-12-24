from copy import deepcopy

import pytest

from carp.study.blocks import WORD_SPLIT_POLICY, label_page


def row(top, bottom, text, category="Text", left=0.1, right=0.9):
    return dict(
        page=1, category=category, content=text, bbox=[left, top, right, top, right, bottom, left, bottom]
    )


def sample(kind):
    before = row(0.1, 0.15, "Before")
    after = row(0.6, 0.65, "After")
    if kind == "split":
        refs = [before, row(0.31, 0.47, "East West"), after]
        preds = [before, row(0.28, 0.412, "East"), row(0.385, 0.485, "West", left=0.16, right=0.84), after]
    elif kind == "figure":
        art = row(0.1, 0.40, "", "Figure")
        refs = [art, row(0.38, 0.45, "Heading", "Title"), after]
        preds = [art, row(0.37, 0.46, "Heading", "Section-header"), after]
    else:
        refs = [before, row(0.30, 0.40, "Missing"), row(0.37, 0.45, "Next"), after]
        preds = [before, dict(page=1, category="Text", content="Missing"), row(0.37, 0.45, "Next"), after]
    return refs, deepcopy(preds)


@pytest.mark.parametrize("kind", ["split", "figure", "missing"])
def test_scan_anchor_retains_errors_and_unavailable_positions(kind):
    refs, preds = sample(kind)
    old = label_page(refs, preds, geometry_eligible=True, policy=WORD_SPLIT_POLICY)
    new = label_page(refs, preds, geometry_eligible=True)
    assert old[-2]["correctness"] is None
    assert new[-2]["overlap_rule"] == "scan_anchor"
    assert new[-2]["correctness"] == 1
    assert new[-1] == old[-1] and new[0] == old[0]
    if kind == "missing":
        assert new[1]["reason"] == "missing_or_invalid_block_box"
    preds[-2].update(content="Error", confidence=0)
    wrong = label_page(refs, preds, geometry_eligible=True)
    assert wrong[-2]["reference_index"] == new[-2]["reference_index"] and wrong[-2]["correctness"] < 1
    if kind == "split":
        assert wrong[1]["group_members"] == [1, 2]
    assert label_page(refs, preds, geometry_eligible=False)[-2]["correctness"] is None


@pytest.mark.parametrize("kind", ["split", "figure", "missing"])
@pytest.mark.parametrize("change", ["uncertain", "competitor", "missing_anchor", "page"])
def test_inconclusive_scan_layout(kind, change):
    refs, preds = sample(kind)
    if change == "uncertain":
        refs[-2]["uncertain"] = True
    elif change == "competitor":
        preds.append(deepcopy(preds[-2]))
    elif change == "missing_anchor":
        preds.pop()
    elif change == "page":
        preds[-2]["page"] = 2
    rows = label_page(refs, preds, geometry_eligible=True)
    assert not any(r.get("overlap_rule") == "scan_anchor" for r in rows)
