import pytest

from carp.study import blocks, scan_rows


def item(top, bottom, text, role="Text"):
    return dict(page=1, category=role, content=text, bbox=[0.15, top, 0.55, top, 0.55, bottom, 0.15, bottom])


def sample():
    refs = [item(0.2, 0.22, "Printed"), item(0.222, 0.254, "Notices", "Section-header")]
    preds = [item(0.197, 0.223, "Printed"), item(0.2125, 0.265, "Other")]
    return refs, preds


def pairs(refs, preds, *, printed=False, claimed=False, caption=False):
    rb = list(map(blocks.rectangle, refs))
    pb = list(map(blocks.rectangle, preds))
    rows = [
        dict(
            reason="split_merge_overlap_ambiguity",
            reference_index=None,
            prediction_characters=len(p["content"]),
        )
        for p in preds
    ]
    if claimed:
        rows[1].update(reference_index=1)
    if caption:
        rows[-1].update(reference_index=2, reference_indices=[2, 3], overlap_rule="table_parts")
    scores = [[blocks.overlap(a, b) for b in rb] for a in pb]
    return list(
        scan_rows.pairs(refs, preds, rb, pb, scores, [e["content"] for e in refs], rows, lambda: printed)
    )


def test_two_pairs_preserve_the_transcription_error():
    refs, preds = sample()
    preds[1]["confidence"] = 1
    assert pairs(refs, preds) == [(0, 0), (1, 1)]
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert all(row.get("overlap_rule") == "scan_rows" for row in result)
    assert result[0]["correctness"] == 1 and result[1]["correctness"] < 1


@pytest.mark.parametrize(
    "issue",
    [
        "printed",
        "claimed",
        "unboxed",
        "duplicate",
        "overlap",
        "reversed",
        "uncertain",
        "words",
        "shift",
        "other_page",
        "variant",
    ],
)
def test_disputed_rows_are_left_together(issue):
    refs, preds = sample()
    if issue == "unboxed":
        preds.append(dict(page=1, category="Text", content="Notice"))
    if issue == "duplicate":
        preds.append(preds[0])
    if issue == "overlap":
        refs[0] = item(0.2, 0.223, "Printed")
    if issue == "reversed":
        preds.reverse()
    if issue == "uncertain":
        refs[0]["uncertain"] = True
    if issue == "words":
        preds[1]["support"] = dict(source="word_boxes", boxes=[])
    if issue == "shift":
        preds[1] = item(0.213, 0.272, "Other")
    if issue == "other_page":
        preds[1]["page"] = 2
    if issue == "variant":
        refs[0]["alternatives"] = ["Print"]
    assert pairs(refs, preds, printed=issue == "printed", claimed=issue == "claimed") == []


def test_claimed_caption_may_only_touch_padding():
    refs, preds = sample()
    refs.extend([item(0.255, 0.262, "Rates", "Section-header"), item(0.27, 0.4, "Fees", "Table")])
    refs[2]["bbox"] = [0.25, 0.255, 0.31, 0.255, 0.31, 0.262, 0.25, 0.262]
    table = item(0.255, 0.4, "Rates and fees", "Table")
    table["item_boxes"] = [blocks.rectangle(refs[2]), blocks.rectangle(refs[3])]
    preds.append(table)
    assert pairs(refs, preds) == []
    assert pairs(refs, preds, caption=True) == [(0, 0), (1, 1)]
