import pytest

from carp.study import blocks


def item(top, bottom, text):
    return dict(page=1, category="Text", content=text, bbox=[0.1, top, 0.5, top, 0.5, bottom, 0.1, bottom])


def sample():
    refs = [item(0.2, 0.26, "East"), item(0.27, 0.33, "West")]
    preds = [item(0.16, 0.28, "East"), item(0.24, 0.35, "West")]
    glyphs = []
    for y, text in [(0.205, "East"), (0.285, "West")]:
        for i, letter in enumerate(text):
            x = 0.1 + 0.1 * i
            box = x, y, x + 0.1, y + 0.04
            glyphs.append((letter, box, box))
    return refs, preds, glyphs


def test_only_whitespace_overlaps_and_wrong_text_stays_wrong():
    refs, preds, glyphs = sample()
    preds[0].update(content="South", confidence=1)
    labels = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=lambda: glyphs)
    assert [row["reference_index"] for row in labels] == [0, 1]
    assert all(row.get("overlap_rule") == "printed_margins" for row in labels)
    assert labels[0]["correctness"] < 1
    assert labels[1]["correctness"] == 1


@pytest.mark.parametrize(
    "issue", ["absent", "duplicate", "missing", "extra", "wrong_page", "variant", "word"]
)
def test_reject_incomplete_or_disputed_evidence(issue):
    refs, preds, glyphs = sample()
    if issue == "absent":
        glyphs.clear()
    if issue == "duplicate":
        preds.append(preds[0])
    if issue == "missing":
        glyphs.pop(0)
    if issue == "extra":
        box = (0.21, 0.26, 0.22, 0.27)
        glyphs.append(("!", box, box))
    if issue == "wrong_page":
        preds[1]["page"] = 2
    if issue == "variant":
        refs[0]["alternatives"] = ["North"]
    if issue == "word":
        preds[0]["support"] = dict(source="word_boxes", boxes=[(0.1, 0.29, 0.4, 0.32)])
    labels = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert labels[0]["reference_index"] is None


def test_the_rival_must_not_contain_a_printed_letter():
    refs, preds, glyphs = sample()
    preds[1] = item(0.22, 0.36, "West")
    labels = blocks.label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs)
    assert labels[0]["reference_index"] is None


@pytest.mark.parametrize("issue", [None, "duplicate", "missing_words", "incomplete", "chart"])
def test_visual_beside_label_requires_separate_word_bounds(issue):
    ref = item(0.2, 0.26, "West")
    ref["source_category"] = "paragraph"
    word = (0.2, 0.21, 0.5, 0.25)
    text = item(0.19, 0.26, "West")
    text["bbox"] = [0.18, 0.19, 0.5, 0.19, 0.5, 0.26, 0.18, 0.26]
    text["support"] = dict(source="word_boxes", boxes=[word])
    icon = dict(page=1, category="Figure", content="", bbox=[0.09, 0.2, 0.19, 0.2, 0.19, 0.26, 0.09, 0.26])
    preds = [icon, text]
    if issue == "duplicate":
        preds.append(icon)
    if issue == "missing_words":
        text.pop("support")
    if issue == "incomplete":
        text["support"]["boxes"] = [(0.2, 0.21, 0.25, 0.25)]
    if issue == "chart":
        icon["source_category"] = "chart"
    glyphs = [(char, word, word) for char in "West"]
    labels = blocks.label_page([ref], preds, geometry_eligible=True, page_glyphs=glyphs)
    assert labels[0]["correctness"] is None
    if issue:
        assert labels[1]["reference_index"] is None
    else:
        assert labels[1]["overlap_rule"] == "printed_margins"
        assert labels[1]["correctness"] == 1
