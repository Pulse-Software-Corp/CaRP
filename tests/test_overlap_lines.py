import pytest

from carp.study import blocks, overlap_lines


def rows():
    refs, preds = [], []
    for i, text in enumerate(("North west district office", "South central district office")):
        y = 0.1 + i * 0.02
        box = [0.1, y, 0.495, y, 0.495, y + 0.038, 0.1, y + 0.038]
        words = []
        for k in range(4):
            x = 0.1 + k * 0.1
            top = y + 0.018 - 0.006 * k
            words.append([x, top, x + 0.095, top + 0.02])
        refs.append(dict(content=text, category="Text", bbox=box, page=1, source_category="paragraph"))
        support = dict(source="word_boxes", tokens=text.split(), boxes=words)
        preds.append(dict(content=text, category="Text", bbox=box.copy(), page=1, support=support))
    return refs, preds


def test_sloped_rows_keep_provider_text_and_native_order():
    refs, preds = rows()
    preds[0]["content"] = "Three completely different words"
    preds[0]["support"]["tokens"] = preds[0]["content"].split()
    preds[0]["confidence"] = 0.999
    preds.reverse()
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy="isolated_pairs_v20")
    assert all(row["reason"] == "split_merge_overlap_ambiguity" for row in old)
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [row["reference_index"] for row in result] == [1, 0]
    assert all(row["overlap_rule"] == "overlap_lines" for row in result)
    assert result[0]["correctness"] == 1
    alone = blocks.label_page(refs[:1], preds[1:], geometry_eligible=True)[0]
    assert result[1]["correctness"] == alone["correctness"] < 0.5
    skipped = blocks.label_page(refs, preds, geometry_eligible=False)
    assert all(row["reference_index"] is None for row in skipped)


def proposals(refs, preds, output):
    rb, pb = (list(map(blocks.rectangle, items)) for items in (refs, preds))
    intersections = [[blocks.overlap(p, r) for r in rb] for p in pb]
    rt = list(map(blocks.normalized, refs))
    return list(overlap_lines.pairs(refs, preds, rb, pb, intersections, rt, output))


def test_existing_match_can_locate_a_neighbor_but_cannot_be_reassigned():
    refs, preds = rows()
    output = blocks.label_page(refs, preds, geometry_eligible=True, policy="isolated_pairs_v20")
    output[0].update(reference_index=0, reason="resolved_overlap_match")
    assert proposals(refs, preds, output) == [(1, 1)]
    output[0].update(group_members=[0, 1])
    assert not proposals(refs, preds, output)
    output[0].update(reference_indices=[0, 1])
    assert not proposals(refs, preds, output)


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "truncated",
        "wrong_tokens",
        "duplicate",
        "crossing",
        "broken_line",
        "out_of_order",
        "other_page",
        "unsupported",
        "uncertain",
        "table",
        "multipart",
        "subdivision",
        "extra_pred",
        "extra_ref",
        "missing_box",
    ],
)
def test_require_alignment_of_every_competitor(issue):
    refs, preds = rows()
    support = preds[1]["support"]
    words = support["boxes"]
    if issue == "missing":
        del preds[1]["support"]
    elif issue == "truncated":
        words.pop()
        support["tokens"].pop()
    elif issue == "wrong_tokens":
        support["tokens"][0] = "North"
    elif issue == "duplicate":
        words[2] = words[1]
    elif issue == "crossing":
        for word in words:
            word[1] = 0.258 - word[1]
            word[3] = word[1] + 0.02
    elif issue == "broken_line":
        words[1][1] -= 0.01
        words[1][3] -= 0.01
    elif issue == "out_of_order":
        words.reverse()
    elif issue == "other_page":
        preds[1]["page"] = 2
    elif issue == "unsupported":
        support["page"] = 2
    elif issue == "uncertain":
        refs[1]["uncertain"] = True
    elif issue == "table":
        refs[1]["category"] = "Table"
    elif issue == "multipart":
        preds[1]["source_multipart"] = True
    elif issue == "subdivision":
        preds[1]["line_boxes"] = [words[0]]
    elif issue == "extra_pred":
        preds.append(dict(preds[0]))
    elif issue == "extra_ref":
        refs.append(dict(refs[1]))
    elif issue == "missing_box":
        del refs[1]["bbox"]
    output = [dict(reference_index=None, reason="split_merge_overlap_ambiguity", best_iou=1)] * len(preds)
    assert not proposals(refs, preds, output)


@pytest.mark.parametrize(
    "key", ["support", "grounded_words", "grounded_lines", "line_boxes", "caption_fragment", "item_boxes"]
)
def test_a_large_rival_can_hide_a_word_on_the_row_below(key):
    refs, preds = rows()
    parent = [0.4, 0.02, 0.495, 0.02, 0.495, 0.119, 0.4, 0.119]
    words = [[0.4, 0.02, 0.495, 0.05], [0.4, 0.1, 0.495, 0.119]]
    support = dict(source="word_boxes", tokens=["Hello", "office"], boxes=words)
    rival = dict(content="Hello office", category="Text", page=1, bbox=parent)
    sources = dict(
        support=support, line_boxes=[(0, 5, words[0]), (6, 12, words[1])], caption_fragment=words[1]
    )
    rival[key] = sources.get(key, words)
    preds.append(rival)
    assert blocks.overlap(blocks.rectangle(preds[2]), blocks.rectangle(refs[0]))[1] < 0.2
    assert blocks.overlap(words[1], preds[0]["support"]["boxes"][-1])[1] > 0.9
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert result[0]["reference_index"] is None
    words[1][:] = [0.4, 0.07, 0.495, 0.09]
    assert blocks.label_page(refs, preds, geometry_eligible=True)[0]["reference_index"] == 0


def test_displaced_parent_cannot_hide_words_on_a_competing_line():
    refs, preds = rows()
    preds.append(dict(preds[0], bbox=[0.1, 0.3, 0.49, 0.3, 0.49, 0.35, 0.1, 0.35]))
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert result[0]["reference_index"] is None
