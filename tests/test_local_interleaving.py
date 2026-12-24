from copy import deepcopy

import pytest

from carp.study.blocks import label_page


def block(content, left, top, right, bottom):
    box = [left, top, right, top, right, bottom, left, bottom]
    return dict(content=content, category="Text", page=1, bbox=box)


def layout(split, *, missing=True, extra=False):
    first = block("North", 0.1, 0.2, 0.4, 0.3)
    last = block("South", 0.1, 0.31, 0.4, 0.41)
    interruptions = [block("East", 0.6, 0.2, 0.9, 0.3)]
    if extra:
        interruptions.append(block("West", 0.6, 0.31, 0.9, 0.41))
    pieces = [first, *interruptions, last]
    whole = [block("North South", 0.1, 0.2, 0.4, 0.41), *deepcopy(interruptions)]
    refs, preds = (whole, pieces) if split else (pieces, whole)
    if missing:
        preds.append(dict(content="Elsewhere", category="Text", page=1))
    return refs, preds


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("missing,extra", [(True, False), (False, True), (True, True)])
def test_separate_reciprocal_pairs_allow_a_complete_interleaved_run(split, missing, extra):
    refs, preds = layout(split, missing=missing, extra=extra)
    before = deepcopy((refs, preds))
    old = label_page(refs, preds, geometry_eligible=True, policy="table_rows_v15")
    rows = label_page(refs, preds, geometry_eligible=True, policy="local_blocks_v17")
    assert old[0]["correctness"] is None
    assert rows[0]["correctness"] == 1
    assert rows[0]["overlap_rule"] == "interleaved_regions"
    key = "group_members" if split else "reference_indices"
    assert rows[0][key] == [0, 3 if extra else 2]
    assert rows[1 : 2 + extra] == old[1 : 2 + extra]
    if missing:
        assert rows[-1] == old[-1] and rows[-1]["correctness"] is None
    assert (refs, preds) == before
    assert all(row["correctness"] is None for row in label_page(refs, preds, geometry_eligible=False))


def test_displaced_word_keeps_its_own_match_and_the_omission_still_costs_an_edit():
    refs, preds = layout(True)
    refs[0]["content"] = "North East South"
    preds[1]["confidence"] = 0
    rows = label_page(refs, preds, geometry_eligible=True)
    assert rows[1]["reference_index"] == 1 and rows[1]["correctness"] == 1
    for k in (0, 2):
        assert rows[k]["group_members"] == [0, 2]
        assert rows[k]["group_text"] == "North South"
        assert rows[k]["correctness"] == pytest.approx(1 - len("East ") / len("North East South"))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("issue", ["unclaimed", "invalid", "rival", "page", "uncertain", "multipart"])
def test_unresolved_or_invalid_evidence_does_not_relax_the_gap_rule(split, issue):
    refs, preds = layout(split, extra=True)
    if issue == "unclaimed":
        del (refs if split else preds)[2]
    elif issue == "invalid":
        preds[-1]["bbox"] = [0.4, 0.1]
    elif issue == "rival":
        preds.append(block("Rival", 0.1, 0.29, 0.4, 0.32))
    elif issue == "page":
        preds[-1]["page"] = 2
    elif issue == "uncertain":
        refs[1]["uncertain"] = True
    else:
        preds[1]["source_multipart"] = True
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] is None


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("kind", ["Text", "Figure"])
def test_unboxed_items_only_block_the_run_they_interrupt(split, kind):
    refs, preds = layout(split, missing=False)
    pieces = preds if split else refs
    pieces.append(dict(content="Elsewhere", category=kind, page=1))
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] == 1
    pieces.insert(2, pieces.pop())
    rows = label_page(refs, preds, geometry_eligible=True)
    assert rows[0]["correctness"] is None
    if split:
        assert rows[2]["correctness"] is None and rows[3]["correctness"] is None
