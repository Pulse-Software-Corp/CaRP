from copy import deepcopy

import pytest

from carp.study.annotations import annotation_elements
from carp.study.blocks import BLOCK_POLICY, CAPTION_POLICY, ENCLOSED_FORM_POLICY, label_page, normalized

HEADING = "Survey results"
FIRST = "(continúa)"
SECOND = "(Units in thousands)"
MARKER_BOX = [797, 119, 860, 129]
SECOND_BOX = [540, 132, 860, 141]


def prediction(content, bounds, **kwargs):
    x, y, right, bottom = (v / 1000 for v in bounds)
    return dict(
        content=content,
        bbox=[x, y, right, y, right, bottom, x, bottom],
        **({"page": 1, "category": "Text"} | kwargs),
    )


def line(text, bounds):
    x, y, right, bottom = (v / 1000 for v in bounds)
    step = (right - x) / len(text)
    chars = []
    for i, char in enumerate(text):
        if not char.isspace():
            box = (x + i * step, y, x + (i + 1) * step, bottom)
            chars.append((char, box, box))
    return chars


def example():
    regions = [
        dict(category="section_header", text=HEADING, bbox=[51, 115, 615, 129]),
        dict(category="caption", text=FIRST + "\n" + SECOND, bbox=[540, 118, 862, 141]),
    ]
    refs = annotation_elements({"regions": regions}, 1)
    preds = [
        prediction(HEADING + " " + FIRST, [52, 115, 860, 129], confidence=0.99),
        prediction(SECOND, SECOND_BOX, confidence=0.1),
    ]
    glyphs = line(HEADING, regions[0]["bbox"]) + line(FIRST, MARKER_BOX) + line(SECOND, SECOND_BOX)
    return refs, preds, glyphs


def score(refs, preds, glyphs, policy=BLOCK_POLICY, verified=True):
    original = deepcopy((refs, preds, glyphs))
    result = label_page(refs, preds, geometry_eligible=verified, policy=policy, page_glyphs=glyphs)
    assert (refs, preds, glyphs) == original
    return result


def test_two_blocks_keep_original_indices_and_receive_only_their_own_printed_text():
    refs, preds, glyphs = example()
    assert CAPTION_POLICY == "caption_lines_v9"
    old = score(refs, preds, glyphs, policy=ENCLOSED_FORM_POLICY)
    assert all(r["correctness"] is None for r in old)
    rows = score(refs, preds, glyphs[::-1])
    assert rows == score(refs, preds, glyphs[::-1], policy=CAPTION_POLICY)
    assert [r["reference_indices"] for r in rows] == [[0, 1], [1]]
    assert [r["caption_lines"] for r in rows] == [[0, 1], [2]]
    assert [r["reference_pieces"] for r in rows] == [[HEADING, FIRST], [SECOND]]
    for i, row in enumerate(rows):
        assert row["reason"] == "caption_line_match" and row["correctness"] == 1
        assert row["reference_index"] == i
        assert row["reference_readings"] == [0] * len(row["reference_indices"])
        assert row["reference_text"] == row["prediction_text"] == preds[i]["content"]
        assert row["best_iou"] == old[i]["best_iou"]
        assert row["group_iou"] >= 0.5 and row["group_coverage"] >= 0.3

    preds[0].update(content="ZZZ", confidence=0.01)
    preds[1].update(confidence=1)
    wrong = score(refs, preds, glyphs)
    assert [r["correctness"] for r in wrong] == [0, 1]
    for i, row in enumerate(wrong):
        for key in ("reference_indices", "reference_pieces", "caption_lines", "group_iou", "group_coverage"):
            assert row[key] == rows[i][key]


@pytest.mark.parametrize("printed", ["X-Y", "X--Y"])
def test_caption_uses_literal_heading_glyphs_then_scores_both_lines_as_prose(printed):
    refs, preds, _ = example()
    refs[0]["content"] = refs[0]["source_region"]["text"] = "X--Y"
    refs[1]["content"] = refs[1]["source_region"]["text"] = FIRST + "\nA--B"
    preds[0]["content"] = "X-Y " + FIRST
    preds[1]["content"] = "A-B"
    glyphs = line(printed, [51, 115, 615, 129]) + line(FIRST, MARKER_BOX) + line("A--B", SECOND_BOX)

    prior = score(refs, preds, glyphs, policy="word_splits_v13")
    rows = score(refs, preds, glyphs)
    if printed == "X-Y":
        assert all(row["correctness"] is None for row in prior + rows)
        return

    assert [row["correctness"] for row in prior] == pytest.approx([14 / 15, 3 / 4])
    assert [row["reference_pieces"] for row in rows] == [["X-Y", FIRST], ["A-B"]]
    for row, pred in zip(rows, preds, strict=True):
        assert row["reason"] == "caption_line_match" and row["correctness"] == 1
        assert row["reference_text"] == row["prediction_text"] == pred["content"]
        assert row["reference_characters"] == row["prediction_characters"] == len(pred["content"])


def test_title_and_heading_can_share_a_block_before_two_separate_caption_blocks():
    refs, preds, glyphs = example()
    title = dict(category="title", text="Report", bbox=[51, 94, 778, 110])
    refs[:0] = annotation_elements({"regions": [title]}, 1)
    glyphs += line(title["text"], title["bbox"])
    preds[:1] = [
        prediction("Report\n" + HEADING, [51, 95, 777, 129]),
        prediction(FIRST, MARKER_BOX),
    ]
    rows = score(refs, preds, glyphs)
    assert [r["reference_indices"] for r in rows] == [[0, 1], [2], [2]]
    assert [r["caption_lines"] for r in rows] == [[0, 0], [1], [2]]
    assert all(r["correctness"] == 1 for r in rows)


def test_second_line_and_full_table_are_scored_once_without_stealing_the_following_reference():
    refs, preds, glyphs = example()
    table = "<table><tr><td>Sales</td><td>123</td></tr></table>"
    refs += annotation_elements(
        {
            "regions": [
                dict(category="table", text=table, bbox=[48, 141, 864, 941]),
                dict(category="page_footer", text="Page", bbox=[51, 969, 444, 979]),
            ]
        },
        1,
    )
    with_caption = table.replace("<table>", f"<table><caption>{SECOND}</caption>")
    preds[1] = prediction(with_caption, [48, 132, 864, 941], category="Table")
    preds.append(prediction("Page", [51, 969, 444, 979]))
    old = score(refs, preds, glyphs, policy=ENCLOSED_FORM_POLICY)
    upper, lower, footer = score(refs, preds, glyphs)
    assert upper["caption_lines"] == [0, 1]
    assert lower["reference_indices"] == [1, 2] and lower["caption_lines"] == [2, 0]
    assert lower["reference_pieces"] == [SECOND, normalized(refs[2])]
    assert lower["reference_text"] == SECOND + " Sales 123"
    assert lower["prediction_text"] == lower["reference_text"] and lower["correctness"] == 1
    assert footer == old[2] and footer["reference_index"] == 3
    preds[1]["content"] = table
    missing = score(refs, preds, glyphs)[1]
    assert missing["reference_pieces"] == lower["reference_pieces"]
    assert missing["prediction_text"] == "Sales 123" and missing["correctness"] < 1


def test_existing_table_survives_even_if_tight_caption_would_veto_it():
    refs, preds, glyphs = example()
    table = dict(category="table", text="<table><tr><td>Sales</td></tr></table>", bbox=[48, 141, 864, 941])
    refs += annotation_elements({"regions": [table]}, 1)
    preds.append(prediction(table["text"], [48, 138, 864, 941], category="Table"))
    old = score(refs, preds, glyphs, policy=ENCLOSED_FORM_POLICY)
    assert old[-1]["correctness"] == 1
    assert score(refs, preds, glyphs) == old


@pytest.mark.parametrize(
    "issue",
    [
        "no_print",
        "missing_print",
        "extra_print",
        "wrong_punctuation",
        "wrong_order",
        "missing_line",
        "competing_block",
        "wrong_page",
        "invalid_box",
        "uncertain_heading",
        "uncertain_caption",
        "other_role",
        "no_line_break",
        "alternative",
        "misplaced_marker",
    ],
)
def test_caption_projection_is_all_or_nothing(issue):
    refs, preds, glyphs = example()
    if issue == "no_print":
        glyphs = None
    if issue == "missing_print":
        glyphs.pop(0)
    if issue == "extra_print":
        glyphs += line("!", [780, 119, 790, 129])
    if issue == "wrong_punctuation":
        glyphs[-1] = ("]", *glyphs[-1][1:])
    if issue == "wrong_order":
        a, b = glyphs[:2]
        glyphs[:2] = [(a[0], *b[1:]), (b[0], *a[1:])]
    if issue == "missing_line":
        preds.pop()
    if issue == "competing_block":
        preds.append(dict(preds[-1]))
    if issue == "wrong_page":
        preds[1]["page"] = 2
    if issue == "invalid_box":
        preds.append(dict(preds[0], bbox=None))
    if issue == "uncertain_heading":
        refs[0]["uncertain"] = True
    if issue == "uncertain_caption":
        refs[1]["uncertain"] = True
    if issue == "other_role":
        refs[0]["source_category"] = "paragraph"
    if issue == "no_line_break":
        refs[1]["content"] = FIRST + " " + SECOND
    if issue == "alternative":
        refs[1]["source_region"]["alternatives"] = ["another reading"]
    if issue == "misplaced_marker":
        glyphs = (
            line(HEADING, [51, 115, 615, 129]) + line(FIRST, [797, 130, 860, 134]) + line(SECOND, SECOND_BOX)
        )
    assert score(refs, preds, glyphs) == score(refs, preds, glyphs, policy=ENCLOSED_FORM_POLICY)


def test_unverified_geometry_and_ordinary_already_matched_caption():
    refs, preds, glyphs = example()
    assert all(
        r["reason"] == "geometry_frame_not_verified" for r in score(refs, preds, glyphs, verified=False)
    )
    preds[:1] = [prediction(HEADING, [51, 115, 615, 129]), prediction(FIRST, MARKER_BOX)]
    old = score(refs, preds, glyphs, policy=ENCLOSED_FORM_POLICY)
    assert old[0]["correctness"] == 1 and old[1]["reason"] == "consecutive_split_match"
    assert score(refs, preds, glyphs) == old


def test_caption_group_scores_explicit_provider_wraps_without_losing_piece_boundaries():
    refs, preds, _ = example()
    refs[0]["content"] = refs[0]["source_region"]["text"] = "NorthWest"
    refs[1]["content"] = refs[1]["source_region"]["text"] = FIRST + "\nYear-round"
    preds[0]["content"] = "North-\nWest " + FIRST
    preds[1]["content"] = "Year-\nround"
    glyphs = line("NorthWest", [51, 115, 615, 129]) + line(FIRST, MARKER_BOX) + line("Year-round", SECOND_BOX)
    prior = score(refs, preds, glyphs, policy="word_splits_v13")
    assert all(row["correctness"] < 1 for row in prior)
    rows = score(refs, preds, glyphs)
    assert all(row["correctness"] == 1 for row in rows)
    assert [row["reference_pieces"] for row in rows] == [["NorthWest", FIRST], ["Year-round"]]
    preds[0]["content"] = "North-\nEast " + FIRST
    assert score(refs, preds, glyphs)[0]["correctness"] < 1
