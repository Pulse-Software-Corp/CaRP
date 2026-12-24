import pytest

from carp.study.blocks import WORD_SPLIT_POLICY, label_page


def element(box, text, category="Text", words=None):
    x, y, r, d = box
    item = dict(page=1, category=category, content=text, bbox=[x, y, r, y, r, d, x, d])
    if words:
        item["support"] = dict(source="word_boxes", boxes=words)
    return item


def rows(split=False):
    header = "Section-header" if split else "Text"
    refs = [
        element((0.1, 0.2, 0.5, 0.25), "A B", header),
        element((0.1, 0.27, 0.5, 0.39 if split else 0.32), "C D E F" if split else "C D"),
    ]
    upper = [(0.1, 0.2, 0.29, 0.25), (0.31, 0.2, 0.5, 0.25)]
    lower = [(0.1, 0.27, 0.29, 0.32), (0.31, 0.27, 0.5, 0.32)]
    preds = [
        element((0.09, 0.165, 0.5, 0.235), "A B", header, upper),
        element((0.09, 0.23, 0.51, 0.322), "C D", words=lower),
    ]
    if split:
        tail = [(0.1, 0.34, 0.29, 0.39), (0.31, 0.34, 0.5, 0.39)]
        preds.append(element((0.09, 0.305, 0.5, 0.39), "E F", words=tail))
    boxes = [word for p in preds for word in p["support"]["boxes"]]
    return refs, preds, [(char, box, box) for char, box in zip("ABCDEF"[: len(boxes)], boxes, strict=True)]


@pytest.mark.parametrize("split", [False, True])
def test_adjacent_sections_recover_the_whole_group_before_comparing_provider_text(split):
    refs, preds, glyphs = rows(split)
    before = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, policy=WORD_SPLIT_POLICY)
    assert all(row["reference_index"] is None for row in before)
    preds[0].update(content="A X", confidence=1.0)
    preds[1]["confidence"] = 0.0
    result = label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert all(row.get("overlap_rule") == "printed_words" for row in result)
    assert result[0]["reference_index"] == 0 and result[0]["correctness"] < 1
    assert all(row["reference_index"] == 1 and row["correctness"] == 1 for row in result[1:])
    if split:
        for row in result[1:]:
            assert row["group_members"] == [1, 2]
            assert row["split_evidence"]["word_counts"] == [2, 2]


@pytest.mark.parametrize(
    "issue",
    [
        "unverified",
        "page",
        "absent",
        "glyph",
        "ambiguous_glyph",
        "letter",
        "margin",
        "word",
        "rival",
        "order",
        "uncertain",
        "unsupported",
        "variant",
    ],
)
def test_reject_incomplete_or_disputed_group(issue):
    refs, preds, glyphs = rows()
    if issue == "page":
        preds[0]["support"]["page"] = 2
    if issue == "absent":
        glyphs = []
    if issue == "glyph":
        glyphs.pop()
    if issue == "ambiguous_glyph":
        preds[0]["support"]["boxes"][0] = (0.1, 0.2, 0.45, 0.25)
    if issue == "letter":
        glyphs[0] = ("X", *glyphs[0][1:])
    if issue == "margin":
        preds[0]["support"]["boxes"][0] = (0.1, 0.207, 0.29, 0.255)
    if issue == "word":
        preds[1]["support"]["boxes"].pop()
    if issue == "rival":
        preds.append(preds[1])
    if issue == "order":
        preds.reverse()
    if issue == "uncertain":
        refs[1]["uncertain"] = True
    if issue == "unsupported":
        preds[0].pop("support")
    if issue == "variant":
        refs[0]["alternatives"] = ["A C"]
    result = label_page(refs, preds, geometry_eligible=issue != "unverified", page_glyphs=glyphs)
    assert all(row.get("overlap_rule") != "printed_words" for row in result)


@pytest.mark.parametrize("issue", [None, "ink", "chart", "multipart", "rival", "no_words"])
def test_padded_footer_icon_must_be_separate_from_all_printed_text(issue):
    ref = element((0.1, 0.2, 0.6, 0.25), "@A", "Page-footer")
    icon = element((0.09, 0.19, 0.19, 0.25), "", "Figure")
    word = (0.21, 0.21, 0.6, 0.25)
    preds = [icon, element((0.18, 0.19, 0.6, 0.245), "@A", words=[word])]
    glyphs = [("@", word, word), ("A", word, word)]
    if issue == "ink":
        ink = (0.11, 0.21, 0.15, 0.23)
        glyphs.append(("•", ink, ink))
    if issue == "chart":
        icon["source_category"] = "Chart"
    if issue == "multipart":
        icon["source_multipart"] = True
    if issue == "rival":
        preds.append(icon)
    if issue == "no_words":
        preds[1].pop("support")
    result = label_page([ref], preds, geometry_eligible=True, page_glyphs=glyphs)
    assert result[0]["correctness"] is None
    if issue:
        assert result[1]["reference_index"] is None
    else:
        assert result[1]["overlap_rule"] == "printed_words"
        assert result[1]["reference_index"] == 0 and result[1]["correctness"] == 1


@pytest.mark.parametrize("mark", ["–", "`"])
def test_printed_punctuation_uses_the_same_cleanup_as_the_reference(mark):
    refs, preds, glyphs = rows()
    refs[0]["content"] = f"A{mark}B"
    preds[0]["content"] = "A'B"
    ink = (0.27, 0.21, 0.28, 0.24)
    glyphs.insert(1, (mark, ink, ink))
    result = label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert all(row["overlap_rule"] == "printed_words" for row in result)
    assert result[0]["correctness"] < 1


def test_short_footer_needs_word_bounds_tight_to_the_print():
    ref = element((0.1, 0.2, 0.6, 0.25), "Link", "Page-footer")
    icon = element((0.09, 0.19, 0.19, 0.25), "", "Figure")
    word = (0.21, 0.21, 0.60, 0.235)
    text = element((0.18, 0.19, 0.6, 0.245), "Link", words=[word])
    for width, expected in [(0.09, 0), (0.01, None)]:
        glyphs = []
        for i, char in enumerate("Link"):
            x = 0.22 + i * width
            ink = (x, 0.21, x + width, 0.235)
            glyphs.append((char, ink, ink))
        result = label_page([ref], [icon, text], geometry_eligible=True, page_glyphs=glyphs)
        assert result[1]["reference_index"] == expected
