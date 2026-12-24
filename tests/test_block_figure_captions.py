from copy import deepcopy

import pytest

from carp.study import blocks


def item(role, box, text=""):
    x, y, r, b = box
    return dict(page=1, category=role, content=text, bbox=[x, y, r, y, r, b, x, b])


def layout(*, padded=False):
    refs = [
        item("Figure", (0.1, 0.1, 0.4, 0.4)),
        item("Caption", (0.12, 0.402, 0.38, 0.432), "A small bird"),
    ]
    preds = [
        item("Picture", (0.1, 0.1, 0.4, 0.4 if padded else 0.41)),
        item("Caption", (0.12, 0.39 if padded else 0.402, 0.38, 0.432), "A small bird"),
    ]
    return refs, preds


@pytest.mark.parametrize("padded", [True, False])
def test_caption_and_figure_keep_their_own_matches_across_shifted_edges(padded):
    refs, preds = layout(padded=padded)
    preds.reverse()
    original = deepcopy((refs, preds))
    previous = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)
    assert previous[0]["reason"] == "split_merge_overlap_ambiguity"
    caption, figure = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == original
    assert figure == previous[1] and figure["reason"] == "nontext_target"
    assert caption["reason"] == "resolved_overlap_match"
    assert caption["overlap_rule"] == "figure_caption_edge"
    assert caption["reference_index"] == 1 and caption["correctness"] == 1
    assert caption["best_iou"] == previous[0]["best_iou"]
    preds[0].update(content="Wrong", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)[0]
    assert changed["reference_index"] == 1 and changed["correctness"] < 0.95
    assert blocks.label_page(refs, preds, geometry_eligible=False)[0]["reference_index"] is None


@pytest.mark.parametrize("side", ["prediction", "reference"])
@pytest.mark.parametrize(
    "change",
    [
        "duplicate_figure",
        "duplicate_caption",
        "mixed_page",
        "extra_label",
        "uncertain_caption",
        "uncertain_figure",
        "non_caption",
        "non_figure",
        "multipart_caption",
        "multipart_figure",
    ],
)
def test_competing_or_unsupported_regions_still_block_a_caption_match(side, change):
    refs, preds = layout()
    target = refs if side == "reference" else preds
    if change == "duplicate_figure":
        target.append(target[0].copy())
    elif change == "duplicate_caption":
        target.append(target[1].copy())
    elif change == "extra_label":
        target.append(item("Text", (0.15, 0.406, 0.2, 0.42), "label"))
    elif change == "mixed_page":
        target[0]["page"] = 2
    elif change.startswith("uncertain"):
        target[int(change.endswith("caption"))]["uncertain"] = True
    elif change.startswith("multipart"):
        target[int(change.endswith("caption"))]["source_multipart"] = True
    else:
        target[int(change.endswith("caption"))]["category"] = "Text"
    assert blocks.label_page(refs, preds, geometry_eligible=True)[1]["reference_index"] is None


def test_caption_cannot_explain_an_unpaired_figure_or_a_large_shift():
    refs, preds = layout()
    for invalid in (
        refs[1:],
        [item("Figure", (0.1, 0.1, 0.31, 0.4)), refs[1]],
        [item("Figure", (0.1, 0.23, 0.4, 0.4)), refs[1]],
    ):
        assert blocks.label_page(invalid, preds, geometry_eligible=True)[1]["reference_index"] is None
    preds[0] = item("Figure", (0.1, 0.1, 0.4, 0.416))
    assert blocks.label_page(refs, preds, geometry_eligible=True)[1]["reference_index"] is None


def shifted_caption():
    refs, preds = layout(padded=True)
    preds[1] = item("Caption", (0.12, 0.39, 0.38, 0.421), "A small bird")
    preds[1]["support"] = dict(
        source="word_boxes",
        boxes=[
            [0.12, 0.401, 0.18, 0.412],
            [0.19, 0.401, 0.38, 0.412],
            [0.12, 0.413, 0.25, 0.428],
        ],
    )
    return refs, preds


def test_shifted_caption_uses_its_word_positions_and_preserves_original_iou():
    refs, preds = shifted_caption()
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)[1]
    assert old["reason"] == "no_unambiguous_geometry_match"
    row = blocks.label_page(refs, preds, geometry_eligible=True)[1]
    assert row["reference_index"] == 1 and row["correctness"] == 1
    assert row["overlap_rule"] == "figure_caption_words"
    assert row["best_iou"] == old["best_iou"] < 0.5
    preds[1].update(content="A small b1rd", confidence=0)
    row = blocks.label_page(refs, preds, geometry_eligible=True)[1]
    assert row["reference_index"] == 1 and row["correctness"] < 1


@pytest.mark.parametrize(
    "change",
    [
        "no_support",
        "wrong_page",
        "wrong_source",
        "duplicate",
        "missing",
        "outlier",
        "weak_envelope",
        "sparse",
        "outside_native",
        "ambiguous",
        "no_figure",
        "misaligned_figure",
    ],
)
def test_a_shifted_caption_needs_complete_unambiguous_word_evidence(change):
    refs, preds = shifted_caption()
    support = preds[1]["support"]
    words = support["boxes"]
    if change == "no_support":
        del preds[1]["support"]
    elif change == "wrong_page":
        support["page"] = 2
    elif change == "wrong_source":
        support["source"] = "item_parts"
    elif change == "duplicate":
        words.append(words[0])
    elif change == "missing":
        words.pop()
    elif change == "outlier":
        words.append([0.19, 0.395, 0.23, 0.406])
    elif change == "weak_envelope":
        words[1][2] = 0.30
    elif change == "sparse":
        words[0][2] = 0.14
        words[1][0] = 0.36
        words[2][2] = 0.14
    elif change == "outside_native":
        words[2][1] = 0.418
    elif change == "ambiguous":
        refs.append(item("Text", (0.12, 0.402, 0.18, 0.412), "A"))
    elif change == "no_figure":
        preds.pop(0)
    elif change == "misaligned_figure":
        refs[0] = item("Figure", (0.1, 0.2, 0.4, 0.4))
    assert blocks.label_page(refs, preds, geometry_eligible=True)[-1]["reference_index"] is None


def shared_box():
    refs = [
        item("Figure", (0.05, 0.02, 0.95, 0.77)),
        item("Caption", (0.05, 0.78, 0.95, 0.92), "The harbor at sunrise"),
        item("Text", (0.77, 0.93, 0.88, 0.95), "Page 3"),
        item("Caption", (0.89, 0.93, 0.99, 0.95), "Artist"),
    ]
    preds = [
        item("Figure", (0.05, 0.78, 0.95, 0.92), "Image description"),
        item("Text", (0.05, 0.781, 0.95, 0.921), "The harbor at sunrise"),
        item("Page-footer", (0.77, 0.93, 0.99, 0.95), "Page 3 Artist"),
    ]
    return refs, preds


@pytest.mark.parametrize("role", ["Text", "Paragraph", "Caption"])
@pytest.mark.parametrize("winner", ["figure", "caption", "tie"])
def test_shared_caption_box_scores_only_text_without_disturbing_footer(role, winner):
    refs, preds = shared_box()
    preds[1]["category"] = role
    if winner == "caption":
        preds[0]["bbox"], preds[1]["bbox"] = preds[1]["bbox"], preds[0]["bbox"]
    elif winner == "tie":
        preds[1]["bbox"] = preds[0]["bbox"]
    original = deepcopy((refs, preds))
    figure, caption, footer = blocks.label_page(refs, preds, geometry_eligible=True)
    assert original == (refs, preds)
    assert figure["reason"] == "nontext_target" and figure["reference_index"] is None
    assert caption["reference_index"] == 1 and caption["correctness"] == 1
    assert caption["overlap_rule"] == "figure_caption_shared_box"
    assert footer["reference_indices"] == [2, 3] and footer["correctness"] == 1
    preds[1].update(content="Different words", confidence=1)
    changed = blocks.label_page(refs, preds, geometry_eligible=True)[1]
    assert changed["reference_index"] == 1 and changed["correctness"] < 0.95
    assert blocks.label_page(refs, preds, geometry_eligible=False)[1]["reference_index"] is None
    assert (
        blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)[1][
            "reference_index"
        ]
        is None
    )


@pytest.mark.parametrize(
    "problem",
    [
        "rival_text",
        "rival_reference",
        "rival_picture",
        "missing_illustration",
        "unrelated_figure",
        "weak_overlap",
        "multipart",
        "formula",
        "uncertain",
        "non_caption",
        "invalid_page",
    ],
)
def test_shared_caption_needs_one_isolated_figure_and_one_text_prediction(problem):
    refs, preds = shared_box()
    if problem == "rival_text":
        preds.append(preds[1].copy())
    elif problem == "rival_reference":
        refs.append(item("Text", (0.2, 0.8, 0.3, 0.82), "inset"))
    elif problem == "rival_picture":
        preds.append(preds[0].copy())
    elif problem == "missing_illustration":
        refs.pop(0)
    elif problem == "unrelated_figure":
        refs[0] = item("Figure", (0.1, 0.1, 0.4, 0.4))
    elif problem == "weak_overlap":
        preds[0] = item("Figure", (0.05, 0.78, 0.83, 0.92))
    elif problem == "multipart":
        preds[0]["source_multipart"] = True
    elif problem == "formula":
        preds[0]["category"] = "Formula"
    elif problem == "uncertain":
        refs[1]["uncertain"] = True
    elif problem == "non_caption":
        refs[1]["category"] = "Text"
    elif problem == "invalid_page":
        preds[0]["page"] = 2
    assert blocks.label_page(refs, preds, geometry_eligible=True)[1]["reference_index"] is None


def illustrated():
    refs = [
        item("Title", (0.1, 0.1, 0.9, 0.3), "The flower"),
        item("Figure", (0.25, 0.1, 0.75, 0.3)),
        item("Figure", (0.13, 0.11, 0.87, 0.9)),
        item("Section_header", (0.18, 0.8, 0.82, 0.9), "In bloom"),
    ]
    return refs, [item("Text", (0.1, 0.1, 0.9, 0.3), "The flower"), deepcopy(refs[2]), deepcopy(refs[3])]


def test_heading_over_the_same_illustration_still_scores_text():
    refs, preds = illustrated()
    preds[-1]["content"] = "Wrong"
    title, art, subtitle = blocks.label_page(refs, preds, geometry_eligible=True)
    assert (title["reference_index"], subtitle["reference_index"]) == (0, 3)
    assert title["overlap_rule"] == subtitle["overlap_rule"] == "illustrated_heading"
    assert title["correctness"] == 1 and subtitle["correctness"] < 0.95
    assert art["reason"] == "nontext_target"


@pytest.mark.parametrize(
    "issue", ["competing_text", "extra_outer", "not_a_figure", "uncertain", "other_page", "moved"]
)
def test_heading_requires_matching_illustrations_and_no_competing_text(issue):
    refs, preds = illustrated()
    if issue == "competing_text":
        preds.append(deepcopy(preds[0]))
    elif issue == "extra_outer":
        refs.append(deepcopy(refs[2]))
    elif issue == "not_a_figure":
        refs[1].update(category="Text", content="Detail")
    elif issue == "uncertain":
        refs[2]["uncertain"] = True
    elif issue == "other_page":
        preds[1]["page"] = 2
    elif issue == "moved":
        preds[1] = item("Figure", (0.1, 0.1, 0.8, 0.72))
    title = blocks.label_page(refs, preds, geometry_eligible=True)[0]
    assert title.get("overlap_rule") != "illustrated_heading"


@pytest.mark.parametrize("reverse", [True, False])
def test_lettering_beside_a_logo_remains_part_of_the_unscored_figure(reverse):
    refs = [item("Figure", (0.1, 0.1, 0.9, 0.2), "Publisher bulletin")]
    graphic = item("Figure", (0.1, 0.14, 0.42, 0.2))
    text = item("Section-header", (0.46, 0.14, 0.905, 0.205), "bulletin")
    preds = [text, graphic] if reverse else [graphic, text]
    old = blocks.label_page(refs, preds, geometry_eligible=True, policy=blocks.WORD_SPLIT_POLICY)
    new = blocks.label_page(refs, preds, geometry_eligible=True)
    i = preds.index(text)
    assert old[i]["reason"] == "no_unambiguous_geometry_match"
    assert new[i] == dict(old[i], reason="split_figure_text")
    assert new[i]["correctness"] is new[i]["reference_index"] is None
    assert new[1 - i] == old[1 - i]
    assert (
        blocks.label_page(refs, preds, geometry_eligible=False)[i]["reason"] == "geometry_frame_not_verified"
    )


@pytest.mark.parametrize(
    "issue", ["rival", "separate", "third", "uncertain", "other_page", "paragraph", "chart"]
)
def test_unresolved_text_needs_an_isolated_figure_and_graphic(issue):
    refs = [item("Figure", (0.1, 0.1, 0.9, 0.2))]
    preds = [item("Figure", (0.1, 0.14, 0.42, 0.2)), item("Text", (0.46, 0.14, 0.9, 0.2), "Name")]
    if issue == "rival":
        refs.append(item("Text", (0.46, 0.14, 0.6, 0.2), "Another label"))
    elif issue == "separate":
        preds[0] = item("Figure", (0.1, 0.1, 0.42, 0.13))
    elif issue == "third":
        preds.append(item("Text", (0.3, 0.13, 0.4, 0.18), "Other"))
    elif issue == "uncertain":
        refs[0]["uncertain"] = True
    elif issue == "other_page":
        preds[0]["page"] = 2
    elif issue == "paragraph":
        refs[0].update(category="Text", content="Article")
    elif issue == "chart":
        preds[0]["category"] = "Chart"
    result = blocks.label_page(refs, preds, geometry_eligible=True)
    assert result[1]["reason"] != "split_figure_text"


def test_emblem_above_lettering_belongs_to_the_same_unscored_figure():
    refs = [item("Figure", (0.06, 0.017, 0.23, 0.088), "Office name")]
    emblem = item("Figure", (0.069, 0.014, 0.115, 0.047))
    text = item("Page-header", (0.065, 0.048, 0.229, 0.092), "Office name")
    result = blocks.label_page(refs, [text, emblem], geometry_eligible=True)
    assert result[0]["reason"] == "split_figure_text"
    assert all(r["correctness"] is None and r["reference_index"] is None for r in result)
