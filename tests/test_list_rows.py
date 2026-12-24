import pytest

from carp.study import blocks, list_rows


def item(text, top, bottom, right, role="Text", left=0.1):
    return dict(
        page=1, category=role, content=text, bbox=[left, top, right, top, right, bottom, left, bottom]
    )


def sample():
    refs = [item("Wrapping prose", 0.1, 0.3, 0.9)]
    preds = []
    for top, right, text in [(0.15, 0.5, "First"), (0.166, 0.35, "Second"), (0.182, 0.6, "Third")]:
        refs.append(item(text, top, top + 0.02, right))
        preds.append(item(text, top, top + 0.022, right, "List-item"))
    return refs, preds


def pairs(refs, preds, *, claimed=False, printed=False, anchors=False):
    rb, pb = list(map(blocks.rectangle, refs)), list(map(blocks.rectangle, preds))
    output = [
        dict(reference_index=None, prediction_characters=1, reason="split_merge_overlap_ambiguity")
        for _ in preds
    ]
    if claimed:
        output[0].update(reference_index=0, reference_indices=[0, 1])
    if anchors:
        for i in range(2):
            output[i].update(
                reference_index=i + 1, reason="resolved_overlap_match", overlap_rule="distinct_pairs"
            )
    scores = [[blocks.overlap(a, c) for c in rb] for a in pb]
    return list(list_rows.pairs(refs, preds, rb, pb, scores, ["x"] * len(refs), output, lambda: printed))


def test_padding_and_enclosing_paragraph_do_not_hide_an_independent_run():
    refs, preds = sample()
    preds[1].update(confidence=1.0, content="Third")
    preds[2].update(confidence=0.0, content="Second")
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [row["reference_index"] for row in result] == [1, 2, 3]
    assert all(row.get("overlap_rule") == "list_row" for row in result)
    assert result[0]["correctness"] == 1
    assert all(row["correctness"] < 1 for row in result[1:])


def test_only_the_margin_of_a_wider_next_entry_can_touch_the_run():
    refs, preds = sample()
    refs.append(item("Last", 0.196, 0.218, 0.6))
    preds.append(item("Last part", 0.192, 0.219, 0.85, "List-item"))
    assert pairs(refs, preds) == [(0, 1), (1, 2), (2, 3)]
    preds[-1] = item("Last part", 0.19, 0.211, 0.85, "List-item")
    assert pairs(refs, preds) == []


def test_deferred_print_and_earlier_policies_do_not_use_the_scan_rule():
    refs, preds = sample()
    box = (0.01, 0.01, 0.03, 0.03)
    for options in (dict(page_glyphs=lambda: [("x", box, box)]), dict(policy=blocks.WORD_GROUP_POLICY)):
        result = blocks.label_page(refs, preds, geometry_eligible=True, **options)
        assert all(row.get("overlap_rule") != "list_row" for row in result)


def test_word_boxes_must_have_a_unique_owner_among_the_rows():
    refs, preds = sample()
    for p in preds:
        p["support"] = dict(source="word_boxes", boxes=[blocks.rectangle(p)])
    assert pairs(refs, preds) == [(0, 1), (1, 2), (2, 3)]


def test_existing_one_to_one_pairs_can_anchor_the_end_of_a_run():
    refs, preds = sample()
    assert pairs(refs, preds, anchors=True) == [(2, 3)]
    assert pairs(refs, preds, claimed=True) == []
    assert pairs(refs, preds, printed=True) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda refs, preds: preds.reverse(),
        lambda refs, preds: preds.pop(),
        lambda refs, preds: preds.append(preds[1]),
        lambda refs, preds: refs.append(refs[2]),
        lambda refs, preds: refs.append(item("Inset", 0.17, 0.18, 0.28, left=0.2)),
        lambda refs, preds: refs[2].update(uncertain=True),
        lambda refs, preds: refs[2].update(alternatives=["Eastern"]),
        lambda refs, preds: refs[0].update(uncertain=True),
        lambda refs, preds: refs[0].update(bbox=item("", 0.1, 0.3, 0.9, left=0.03)["bbox"]),
        lambda refs, preds: preds[1].update(page=2),
        lambda refs, preds: preds[1].update(source_multipart=True),
        lambda refs, preds: preds[1].update(bbox=item("", 0.166, 0.188, 0.38)["bbox"]),
        lambda refs, preds: preds[1].update(support=dict(source="word_boxes", boxes=[])),
        lambda refs, preds: preds[1].update(
            support=dict(source="word_boxes", boxes=[(0.1, 0.166, 0.15, 0.169), (0.16, 0.17, 0.35, 0.188)])
        ),
    ],
)
def test_disputed_rows_do_not_prove_a_column(change):
    refs, preds = sample()
    change(refs, preds)
    assert pairs(refs, preds) == []
