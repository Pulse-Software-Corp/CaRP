from copy import deepcopy

import pytest

from carp.study import blocks


def item(text, box, role="Text"):
    x, y, r, b = box
    return dict(page=1, category=role, content=text, bbox=[x, y, r, y, r, b, x, b])


def layout(*, footer=False):
    reference = [
        item("Etching", (0.05, 0.05, 0.95, 0.296), "Figure"),
        item("Printed in June", (0.64, 0.27, 0.90, 0.30), "Caption"),
        item("Ordered by the council", (0.10, 0.30, 0.91, 0.40)),
        item("Price five cents", (0.82, 0.385, 0.90, 0.41)),
    ]
    predicted = [
        reference[0].copy(),
        item("Printed in June", (0.64 if footer else 0.785, 0.271, 0.894, 0.303)),
        item("Ordered by the council", (0.10, 0.293, 0.91, 0.40)),
        item("Price five cents", (0.849, 0.385, 0.929, 0.41), "Page-footer")
        if footer
        else reference[3].copy(),
    ]
    return reference, predicted


def score(reference, predicted, **kw):
    return blocks.label_page(reference, predicted, geometry_eligible=True, **kw)


@pytest.mark.parametrize("footer", [False, True])
def test_edge_matches_are_reciprocal_and_preserve_the_anchor(footer):
    refs, preds = layout(footer=footer)
    previous = deepcopy((refs, preds))
    old = score(refs, preds, policy=blocks.WORD_SPLIT_POLICY)
    current = score(refs, preds)
    edge, anchor = (3, 1) if footer else (1, 3)
    assert previous == (refs, preds)
    assert old[2]["reason"] == "split_merge_overlap_ambiguity"
    assert old[edge]["reference_index"] is None
    assert current[0] == old[0] and current[anchor] == old[anchor]
    assert current[anchor]["reference_index"] == anchor
    for k in (2, edge):
        assert current[k]["reference_index"] == k and current[k]["overlap_rule"] == "edge_pair"
        assert current[k]["correctness"] == 1
    assert all(r["correctness"] is None for r in blocks.label_page(refs, preds, geometry_eligible=False))


def test_edge_geometry_ignores_spelling_and_keeps_real_errors():
    refs, preds = layout(footer=True)
    preds[2].update(content="An unrelated reading", confidence=1)
    preds[3].update(content="Price nine cents", confidence=0)
    rows = score(refs, preds)
    for k in (2, 3):
        assert rows[k]["reference_index"] == k
        assert rows[k]["overlap_rule"] == "edge_pair"
        assert rows[k]["correctness"] < 0.95


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "uncertain",
        "unsupported",
        "table",
        "missing",
        "empty",
        "multipart",
        "missing_anchor",
        "unrelated",
        "distant",
        "weak_paragraph",
        "mixed_pages",
        "rival",
        "other_side",
        "reordered",
        "text_instead_of_figure",
    ],
)
def test_a_small_overlap_alone_is_not_enough(issue):
    refs, preds = layout()
    if issue == "duplicate":
        preds.append(preds[1].copy())
    elif issue == "uncertain":
        refs[1]["uncertain"] = True
    elif issue == "unsupported":
        preds[1]["category"] = "Figure"
    elif issue == "table":
        refs[2]["category"] = "Table"
    elif issue == "missing":
        preds[1].pop("bbox")
    elif issue == "empty":
        refs[1]["content"] = ""
    elif issue == "multipart":
        preds[1]["source_multipart"] = True
    elif issue == "missing_anchor":
        preds.pop()
    elif issue == "unrelated":
        preds[1] = item("Printed in June", (0.83, 0.27, 0.90, 0.30))
    elif issue == "distant":
        preds[1] = item("Printed in June", (0.785, 0.251, 0.894, 0.275))
    elif issue == "weak_paragraph":
        preds[2] = item("Ordered by the council", (0.26, 0.293, 0.91, 0.40))
    elif issue == "mixed_pages":
        preds[2]["page"] = 2
    elif issue == "rival":
        refs.append(item("Side note", (0.67, 0.275, 0.71, 0.28)))
    elif issue == "other_side":
        preds[1] = item("Printed in June", (0.64, 0.271, 0.75, 0.303))
    elif issue == "reordered":
        preds[1], preds[3] = preds[3], preds[1]
    elif issue == "text_instead_of_figure":
        refs[0]["category"] = "Text"
    assert all(row.get("overlap_rule") != "edge_pair" for row in score(refs, preds))
