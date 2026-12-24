import pytest

from carp.study import blocks


def _item(category, text, box, words=()):
    x, y, right, bottom = box
    item = dict(page=1, category=category, content=text, bbox=[x, y, right, y, right, bottom, x, bottom])
    if words:
        item["support"] = dict(source="word_boxes", boxes=words)
    return item


def _sample():
    refs = [
        _item("Text", "Rain fell all night", (0.11, 0.71, 0.49, 0.796)),
        _item("Page-footer", "B 8", (0.302, 0.794, 0.338, 0.82)),
    ]
    preds = [
        _item(
            "Text",
            "Rain fell all night",
            (0.10, 0.70, 0.50, 0.80),
            [
                (0.113, 0.715, 0.27, 0.75),
                (0.30, 0.715, 0.486, 0.75),
                (0.115, 0.754, 0.26, 0.791),
                (0.284, 0.754, 0.49, 0.791),
            ],
        ),
        _item(
            "Page-footer",
            "B 8",
            (0.29, 0.786, 0.338, 0.82),
            [(0.303, 0.795, 0.319, 0.820), (0.327, 0.796, 0.344, 0.822)],
        ),
    ]
    return refs, preds


def test_footer_with_padded_marker_keeps_ordinary_text_scoring():
    refs, preds = _sample()
    preds[1]["content"] = "B 3"
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert [r["reference_index"] for r in rows] == [0, 1]
    assert all(r.get("overlap_rule") == "footer_marker" for r in rows)
    assert rows[0]["correctness"] == 1 and rows[1]["correctness"] < 1


@pytest.mark.parametrize(
    "issue", ["collision", "missing", "extra", "outside", "untrusted", "uncertain", "multipart", "other_page"]
)
def test_disputed_words_cannot_justify_linking_the_pair(issue):
    refs, preds = _sample()
    if issue == "collision":
        preds[0]["support"]["boxes"][-1] = (0.284, 0.754, 0.49, 0.798)
    if issue == "missing":
        preds[1]["support"]["boxes"].pop()
    if issue == "extra":
        preds.append(preds[-1])
    if issue == "outside":
        preds[1]["support"]["boxes"][-1] = (0.333, 0.796, 0.346, 0.822)
    if issue == "uncertain":
        refs[0]["uncertain"] = True
    if issue == "multipart":
        preds[0]["source_multipart"] = True
    if issue == "other_page":
        preds[1]["support"]["page"] = 2
    rows = blocks.label_page(refs, preds, geometry_eligible=issue != "untrusted")
    assert all(r.get("overlap_rule") != "footer_marker" for r in rows)
