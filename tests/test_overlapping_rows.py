from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, box, *words, role="Text", **fields):
    x, y, r, b = box
    result = dict(page=1, content=text, category=role, bbox=[x, y, r, y, r, b, x, b], **fields)
    if words:
        result["support"] = {"source": "word_boxes", "boxes": list(words)}
    return result


def lines():
    refs = [
        item("City Market", (0.1, 0.07, 0.85, 0.18)),
        item("Market Square :", (0.1, 0.15, 0.9, 0.26), alternatives=["Market Square:"]),
        item("Stalls open today", (0.1, 0.22, 0.9, 0.33)),
    ]
    preds = [
        item("City Market", (0.1, 0.07, 0.85, 0.18), (0.11, 0.08, 0.4, 0.15), (0.43, 0.08, 0.84, 0.16)),
        item("Market Square:", (0.1, 0.14, 0.9, 0.27), (0.1, 0.155, 0.42, 0.235), (0.45, 0.165, 0.9, 0.245)),
        item("Stalls open", (0.1, 0.20, 0.71, 0.33), (0.1, 0.24, 0.42, 0.32), (0.46, 0.25, 0.7, 0.33)),
        item("today", (0.77, 0.25, 0.9, 0.33), (0.78, 0.253, 0.898, 0.334)),
    ]
    return refs, preds


def score(refs, preds, **kwargs):
    return blocks.label_page(refs, preds, geometry_eligible=True, **kwargs)


def test_keep_first_match_and_resolve_address_with_a_detached_end_on_the_next_row():
    refs, preds = lines()
    orig = deepcopy((refs, preds))
    old = score(refs, preds, policy=blocks.WORD_SPLIT_POLICY)
    assert old[0]["correctness"] == 1 and all(row["correctness"] is None for row in old[1:])
    first, address, body, end = score(refs, preds)
    assert (refs, preds) == orig
    assert first == old[0]
    assert address["reference_index"] == 1 and address["reading"] == 1
    assert body["group_members"] == end["group_members"] == [2, 3]
    assert body["reference_index"] == end["reference_index"] == 2
    assert all(
        row["overlap_rule"] == "overlapping_rows" and row["correctness"] == 1 for row in (address, body, end)
    )
    assert all(row["correctness"] is None for row in blocks.label_page(refs, preds, geometry_eligible=False))


def test_alignment_does_not_depend_on_text_similarity_or_confidence():
    refs, preds = lines()
    preds[1].update(content="Wrong line", confidence=1)
    preds[3].update(content="tomorrow", confidence=0)
    _, address, body, end = score(refs, preds)
    assert address["reference_index"] == 1 and address["correctness"] < 0.95
    assert body["reference_index"] == end["reference_index"] == 2
    assert body["correctness"] == end["correctness"] < 0.95


@pytest.mark.parametrize(
    "issue",
    [
        "no_words",
        "other_page",
        "repeated",
        "shared",
        "other_owner",
        "missing_box",
        "multipart",
        "uncertain",
        "wrong_order",
        "extra",
        "wrong_role",
        "tied",
    ],
)
def test_reject_the_whole_chain_on_conflicting_evidence(issue):
    refs, preds = lines()
    if issue == "no_words":
        preds[0].pop("support")
    elif issue == "other_page":
        preds[3]["support"]["page"] = 2
    elif issue == "repeated":
        preds[1]["support"]["boxes"] *= 2
    elif issue == "shared":
        preds[1]["support"]["boxes"].append((0.45, 0.225, 0.55, 0.245))
    elif issue == "other_owner":
        preds[1]["support"]["boxes"].append((0.44, 0.282, 0.55, 0.322))
    elif issue == "missing_box":
        preds[2]["support"]["boxes"].append(None)
    elif issue == "multipart":
        preds[2]["source_multipart"] = True
    elif issue == "uncertain":
        refs[1]["uncertain"] = True
    elif issue == "wrong_order":
        preds[2], preds[3] = preds[3], preds[2]
    elif issue == "extra":
        preds.append(deepcopy(preds[3]))
    elif issue == "wrong_role":
        preds[1]["category"] = "Table"
    elif issue == "tied":
        refs.append(deepcopy(refs[1]))
    assert all(row.get("overlap_rule") != "overlapping_rows" for row in score(refs, preds))


def test_prose_and_table_both_require_word_positions_and_keep_all_cell_errors():
    refs, preds = lines()
    table = "<table><tr><td>Red</td><td>Blue</td></tr></table>"
    refs[2].update(category="Table", content=table)
    preds[2] = item(
        table.replace("Red", "Gold"),
        (0.1, 0.20, 0.9, 0.33),
        (0.10, 0.24, 0.4, 0.32),
        (0.5, 0.25, 0.89, 0.33),
        role="Table",
    )
    preds.pop()
    first, address, grid = score(refs, preds)
    assert first["correctness"] == address["correctness"] == 1
    assert grid["overlap_rule"] == "overlapping_rows"
    assert grid["reference_index"] == 2 and grid["correctness"] < 0.95
    preds[2]["support"]["boxes"] = [(0.1, 0.24, 0.9, 0.33)]
    assert all(row.get("overlap_rule") != "overlapping_rows" for row in score(refs, preds))


def stacked():
    refs = [
        item("Prepared and sold\nRiver Bank Street", (0.11, 0.28, 0.84, 0.39)),
        item("One case each", (0.04, 0.384, 0.92, 0.444)),
        item("For retail only", (0.04, 0.442, 0.93, 0.578)),
    ]
    preds = [
        item(
            "Prepared and sold",
            (0.105, 0.274, 0.842, 0.348),
            (0.11, 0.28, 0.32, 0.322),
            (0.33, 0.29, 0.6, 0.332),
            (0.61, 0.30, 0.84, 0.342),
        ),
        item(
            "River Bank Street",
            (0.145, 0.324, 0.807, 0.40),
            (0.15, 0.328, 0.35, 0.376),
            (0.36, 0.338, 0.57, 0.386),
            (0.58, 0.348, 0.805, 0.396),
        ),
        item(
            "One case each",
            (0.034, 0.373, 0.918, 0.45),
            (0.04, 0.38, 0.36, 0.42),
            (0.37, 0.392, 0.63, 0.432),
            (0.64, 0.404, 0.915, 0.444),
        ),
        item(
            "For retail only",
            (0.031, 0.431, 0.928, 0.578),
            (0.04, 0.44, 0.31, 0.55),
            (0.32, 0.45, 0.60, 0.56),
            (0.61, 0.46, 0.92, 0.57),
        ),
    ]
    return refs, preds


def test_two_slanted_lines_share_one_reference_and_keep_the_neighbor_separate():
    refs, preds = stacked()
    original = deepcopy((refs, preds))
    first, second, neighbor, last = score(refs, preds)
    assert (refs, preds) == original
    assert first["group_members"] == second["group_members"] == [0, 1]
    assert first["reference_index"] == second["reference_index"] == 0
    assert first["group_coverage"] == pytest.approx(0.73312578)
    assert neighbor["reference_index"] == 1 and "group_members" not in neighbor
    assert all(
        r["overlap_rule"] == "overlapping_rows" and r["correctness"] == 1 for r in (first, second, neighbor)
    )
    assert last["reference_index"] == 2
    preds[1]["content"] = "River Bank Road"
    first, second, neighbor, _ = score(refs, preds)
    assert first["correctness"] == second["correctness"] < 0.95
    assert neighbor["correctness"] == 1


@pytest.mark.parametrize(
    "issue",
    [
        "shared",
        "reversed",
        "reversed_words",
        "wrong_page",
        "missing_words",
        "uncertain",
        "alternative",
        "rival",
        "sparse",
        "wrong_role",
    ],
)
def test_abstain_when_two_slanted_lines_lack_distinct_owners(issue):
    refs, preds = stacked()
    ink = preds[1]["support"]["boxes"]
    if issue == "shared":
        ink[0] = (0.15, 0.305, 0.35, 0.37)
    elif issue == "reversed":
        preds[0], preds[1] = preds[1], preds[0]
    elif issue == "reversed_words":
        ink.reverse()
    elif issue == "wrong_page":
        preds[0]["support"]["page"] = 2
    elif issue == "missing_words":
        preds[2].pop("support")
    elif issue == "uncertain":
        refs[0]["uncertain"] = True
    elif issue == "alternative":
        refs[0]["alternatives"] = ["Other street"]
    elif issue == "rival":
        preds.insert(2, deepcopy(preds[1]))
    elif issue == "sparse":
        ink.pop(1)
        preds[0]["support"]["boxes"].pop(1)
    elif issue == "wrong_role":
        preds[0]["category"] = "Section-header"
    assert all(row.get("overlap_rule") != "overlapping_rows" for row in score(refs, preds))
