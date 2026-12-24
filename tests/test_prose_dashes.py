from copy import deepcopy

import pytest

from carp.study.blocks import label_page, normalized


def block(text, left=0, right=1, *, category="Text", **extra):
    return dict(page=1, content=text, category=category, bbox=[left, 0, right, 0, right, 1, left, 1], **extra)


def compare(refs, preds):
    original = deepcopy((refs, preds))
    prior = label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    current = label_page(refs, preds, geometry_eligible=True)
    assert (refs, preds) == original
    assert [(r["reference_index"], r["reason"], r["best_iou"]) for r in current] == [
        (r["reference_index"], r["reason"], r["best_iou"]) for r in prior
    ]
    return prior, current


@pytest.mark.parametrize(
    ("double", "single"),
    [
        ("North--East", "North—East"),
        ("North——East", "North-East"),
        ("Note.--Next", "Note.—Next"),
        ("Part——2", "Part-2"),
        ("3--Windows", "3—Windows"),
        ("Colors--", "Colors—"),
        ("--Spring--Summer", "-Spring—Summer"),
        ("Cloud--River——Hills", "Cloud—River-Hills"),
    ],
)
def test_prose_dash_variants_are_symmetric_without_changing_geometry(double, single):
    marked = block(double, category="Section-header")
    plain = block(single)
    for ref, pred in ((marked, plain), (plain, marked)):
        (old,), (new,) = compare([ref], [pred])
        assert old["correctness"] < 1 and new["correctness"] == 1
        assert new["reference_characters"] == new["prediction_characters"] == len(single)


@pytest.mark.parametrize("native", ["CloudRiver,", "Cloud-River", "Cloud-Rover,", "Cloud-river,"])
def test_missing_marks_spelling_and_case_still_cost_one_edit(native):
    _, (row,) = compare([block("Cloud--River,")], [block(native)])
    assert row["correctness"] == pytest.approx(1 - 1 / len("Cloud-River,"))


@pytest.mark.parametrize(
    ("text", "metadata"),
    [
        ("Total 24--17", {}),
        ("Total 4 -- 2", {}),
        ("North---East", {}),
        ("--verbose", {}),
        ("--,", {}),
        ("https://example.test/a--b", {}),
        ("help--desk@example.test", {}),
        ("test--example.org", {}),
        ("test--example.org,", {}),
        ("test--example.org:8080", {}),
        ("xn--caf", {}),
        ("key--value", {"category": "Code"}),
        ("key--value", {"source_category": "code"}),
        ("key--value", {"category": "Math"}),
        ("key--value", {"source_category": "math"}),
        ("key--value", {"source_category": "formula"}),
        ("<code>key--value</code>", {}),
        ("`key--value`", {}),
        ("$x--y$", {}),
        ("<math>x--y</math>", {}),
        ("<table><tr><td>key--value</td></tr></table>", {"category": "Table"}),
    ],
)
def test_literal_differences_are_never_forgiven(text, metadata):
    native = text.replace("---", "-") if "---" in text else text.replace("--", "-")
    (old,), (new,) = compare([block(text, **metadata)], [block(native, **metadata)])
    assert new == old
    assert new["correctness"] < 1


def test_literal_reference_is_not_reinterpreted_when_the_provider_labels_it_text():
    ref = block("key--value", source_category="code")
    pred = block("key--value")
    (old,), (new,) = compare([ref], [pred])
    assert normalized(pred, reference=ref) == normalized(ref, reference=ref) == "key--value"
    assert new == old and new["correctness"] == 1
    (old,), (new,) = compare([block("key-value", source_category="code")], [block("key--value")])
    assert new == old and new["correctness"] < 1


def test_selected_reading_and_split_and_merged_blocks_keep_their_replay_policy():
    whole = block("Unrelated", alternatives=["Spring--Summer Almanac"])
    split = [block("Spring—Summer", 0, 0.5), block("Almanac", 0.5, 1)]
    old, new = compare([whole], split)
    assert all(r["reading"] == 1 and r["correctness"] < 1 for r in old)
    for row in new:
        assert row["group_members"] == [0, 1] and row["reading"] == 1
        assert row["group_text"] == "Spring-Summer Almanac" and row["correctness"] == 1

    fragments = [block("Spring--Summer", 0, 0.5), block("Almanac", 0.5, 1)]
    (old,), (new,) = compare(fragments, [block("Spring—Summer Almanac")])
    assert old["correctness"] < 1 and new["correctness"] == 1
    assert new["reference_indices"] == [0, 1]
    assert new["reference_text"] == new["prediction_text"] == "Spring-Summer Almanac"


@pytest.mark.parametrize("reference", ["key--value", "key-value"])
def test_a_merged_prediction_keeps_literal_dashes_from_a_code_reference(reference):
    refs = [block(reference, 0, 0.5, source_category="code"), block("records", 0.5, 1)]
    (prior,), (current,) = compare(refs, [block("key--value records")])
    assert current == prior and current["reference_indices"] == [0, 1]
    assert current["reference_text"] == f"{reference} records"
    assert current["prediction_text"] == "key--value records"


@pytest.mark.parametrize(
    ("primary", "alternate", "expected"),
    [
        ("Unrelated", "`key--value`", 1),
        ("Unrelated", "`key-value`", 0.9),
        ("`Unrelated`", "key-value", 1),
    ],
)
def test_each_approved_reading_uses_its_own_dash_policy(primary, alternate, expected):
    ref = block(primary, alternatives=[alternate])
    pred = block("key--value")
    (old,), (new,) = compare([ref], [pred])
    assert old["reading"] == new["reading"] == 1
    assert new["correctness"] == pytest.approx(expected)
    assert new["prediction_characters"] == len(normalized(pred, reference=block(alternate)))


def test_literal_prediction_keeps_doubled_separator_in_reference():
    for value in ("key--value", "key-value"):
        (old,), (new,) = compare([block("key--value")], [block(value, category="Code")])
        assert new == old


@pytest.mark.parametrize(
    ("source", "display"),
    [
        (r"7$\frac{1}{2}$", "7½"),
        ("7frac12", "7½"),
        ("7 frac12", "7 1/2"),
        (r"$7\frac{1}{2}$", "7 1/2"),
        (r"7$\tfrac12$", "7 1/2"),
        (r"$\dfrac{3}{4}$", "3/4"),
        (r"$\frac{11}{16}$", "11/16"),
    ],
)
def test_inline_fractions_leave_prose_dashes_comparable(source, display):
    raw = block(f"Glass—Sheet {source} inches")
    plain = block(f"Glass——Sheet {display} inches")
    for ref, pred in ((raw, plain), (plain, raw)):
        _, (row,) = compare([ref], [pred])
        assert row["correctness"] == 1
        assert "frac" not in normalized(pred, reference=ref)


@pytest.mark.parametrize(
    "raw, other",
    [
        (r"$3\frac{1}{4}$", "3/4"),
        (r"$\frac{1}{3}$", "½"),
        (r"7$\frac{1}{2}$", "71/2"),
        (r"$\frac{1}{2x}$", "1/2"),
        (r"$\frac{1}{0}$", "1/0"),
        (r"$\frac{1}{2}$3", "1/23"),
        ("7frac123", "7 1/23"),
        ("x7frac12", "x7 1/2"),
        ("7frac12x", "7 1/2x"),
        ("7frac10", "7 1/0"),
    ],
)
def test_numeric_fractions_preserve_the_whole_number_and_both_operands(raw, other):
    _, (row,) = compare([block(other)], [block(raw)])
    assert row["correctness"] < 1


def test_small_cap_tags_show_the_printed_letters_only_in_prose():
    _, (row,) = compare([block("POST-OFFICE")], [block("<sc>Post-office</sc>")])
    assert row["correctness"] == 1
    assert normalized(block("Post-office")) == "Post-office"
    for value in (r"$\frac{1}{2}$", "<sc>Post-office</sc>"):
        assert normalized(block(value, category="Code")) not in {"1/2", "POST-OFFICE"}
