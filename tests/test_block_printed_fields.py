import pytest

from carp.study.blocks import WORD_GROUP_POLICY, WORD_SPLIT_POLICY, label_page


def box(text, bounds, **extra):
    x, y, r, d = bounds
    return dict(page=1, category="Text", content=text, bbox=[x, y, r, y, r, d, x, d], **extra)


def field(blank=False):
    ref = box("AB" if blank else "AB £ C", (0.1, 0.3, 0.5, 0.4), source_category="form_field")
    preds = [
        box("AB", (0.095, 0.28, 0.505, 0.318)),
        box("" if blank else "£ C", (0.1, 0.334, 0.49, 0.398)),
    ]
    bounds = [(0.1, 0.3, 0.29, 0.318), (0.3, 0.3, 0.5, 0.318)]
    if not blank:
        bounds.extend([(0.11, 0.35, 0.12, 0.38), (0.47, 0.35, 0.48, 0.38)])
    glyphs = [(c, g, g) for c, g in zip(ref["content"].replace(" ", ""), bounds, strict=True)]
    return [ref], preds, glyphs


def score(refs, preds, glyphs, **kwargs):
    return label_page(refs, preds, geometry_eligible=True, page_glyphs=glyphs, **kwargs)


@pytest.mark.parametrize("blank", [False, True])
def test_padded_label_and_response(blank):
    refs, preds, glyphs = field(blank)
    assert all(r["correctness"] is None for r in score(refs, preds, glyphs, policy=WORD_SPLIT_POLICY))
    label, response = score(refs, preds, glyphs)
    assert label["reason"] == "form_label_match" and label["correctness"] == 1
    if blank:
        assert response["correctness"] is None and response["reason"] == "form_response_area"
        assert label["form_evidence"]["response_indices"] == [1]
    else:
        assert label["group_members"] == response["group_members"] == [0, 1]
        assert response["correctness"] == 1 and label["group_text"] == "AB £ C"
    preds[0].update(content="ZZ", confidence=0.001)
    wrong, _ = score(refs, preds, glyphs)
    assert wrong["form_evidence"] == label["form_evidence"]
    assert wrong["correctness"] < 1


@pytest.mark.parametrize("problem", ["extra", "missing", "duplicate", "peer", "blank", "multipart", "gap"])
def test_abstain_without_complete_unique_print_ownership(problem):
    refs, preds, glyphs = field()
    if problem == "extra":
        outside = (0.11, 0.281, 0.12, 0.295)
        glyphs.append(("X", outside, outside))
    if problem == "missing":
        glyphs.pop()
    if problem == "duplicate":
        preds.insert(1, preds[0].copy())
    if problem == "peer":
        refs.append(box("Other", (0.1, 0.28, 0.32, 0.31)))
    if problem == "blank":
        preds[1]["content"] = ""
    if problem == "multipart":
        preds[0]["source_multipart"] = True
    if problem == "gap":
        preds.insert(1, box("Other", (0.6, 0.7, 0.8, 0.9)))
    assert score(refs, preds, glyphs) == score(refs, preds, glyphs, policy=WORD_SPLIT_POLICY)


def test_spacing_alternatives_preserve_geometry_and_score_the_selected_reading():
    refs, preds, glyphs = field()
    refs[0].update(content="AB £C", alternatives=["AB £ C"])
    rows = score(refs, preds, glyphs)
    assert all(r["correctness"] == 1 and r["reading"] == 1 for r in rows)
    refs[0]["alternatives"] = ["AB £ D"]
    assert all(r["correctness"] is None for r in score(refs, preds, glyphs))


def test_wide_field_with_tightly_printed_date_accepts_only_spacing_changes():
    refs = [box("From\n06", (0.1, 0.3, 0.6, 0.5), source_category="form_field", alternatives=["From\n0 6"])]
    preds = [box("From", (0.1, 0.285, 0.286, 0.332)), box("0 6", (0.1, 0.336, 0.59, 0.503))]
    glyphs = []
    for word, y in (("From", 0.304), ("06", 0.44)):
        for k, c in enumerate(word):
            bounds = (0.11 + k * 0.03, y, 0.13 + k * 0.03, y + 0.02)
            glyphs.append((c, bounds, bounds))
    assert all(r["correctness"] is None for r in score(refs, preds, glyphs, policy=WORD_SPLIT_POLICY))
    rows = score(refs, preds, glyphs)
    assert all(r["overlap_rule"] == "printed_split" and r["correctness"] == 1 for r in rows)
    assert score(refs, preds, glyphs, policy=WORD_GROUP_POLICY) == rows


@pytest.mark.parametrize(
    ("label", "response", "expected"),
    [
        ("AB:", "£ [___] C", "AB: £ C"),
        ("AB: [___]", "£ C", "AB: £ C"),
        ("XY:", "£ [___] C", "XY: £ [ ] C"),
        ("AB: [___]", "£ [___] C", "AB: [ ] £ [ ] C"),
        ("AB:", "£ 100 C", "AB: £100 C"),
    ],
)
def test_placeholder_requires_a_unique_label_across_the_field(label, response, expected):
    refs, preds, glyphs = field()
    preds[0]["content"], preds[1]["content"] = label, response
    rows = score(refs, preds, glyphs)
    assert [row["group_text"] for row in rows] == [expected, expected]
    assert [p["content"] for p in preds] == [label, response]
