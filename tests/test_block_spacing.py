from copy import deepcopy

import pytest

from carp.study.blocks import TABLE_ROWS_POLICY, label_page


def block(text, top=0.1, bottom=0.2, category="Text", left=0.1):
    return dict(
        page=1, category=category, content=text, bbox=[left, top, 0.9, top, 0.9, bottom, left, bottom]
    )


def score(reference, prediction, **options):
    return label_page([reference], [prediction], geometry_eligible=True, **options)[0]


def assert_spacing(reference, prediction, rule):
    prediction["confidence"] = 0.02
    before = deepcopy((reference, prediction))
    old = score(reference, prediction, policy=TABLE_ROWS_POLICY)
    assert old["correctness"] < 1
    new = score(reference, prediction)
    assert new == dict(
        old, correctness=1.0, prediction_characters=old["reference_characters"], spacing_rule=rule
    )
    assert score(reference, dict(prediction, confidence=1)) == new
    assert (reference, prediction) == before
    assert label_page([reference], [prediction], geometry_eligible=False)[0]["correctness"] is None


@pytest.mark.parametrize(
    ("target", "text"),
    [
        ("dΩ = cos[b] dl db", r"$d\Omega=\cos[b]\,dl\,db$"),
        ("dΩ = cos[b] dl db", r"$d\Omega = \cos[b] dl db$"),
        ("l, b : coordinates", "<span>$l, b$: coordinates</span>"),
        ("(IS_1, IS_2, ..., IS_N)", r"($IS_1, IS_2, \dots, IS_N$)"),
        ("2 Loops (1, 2, ... t)", r"### ② Loops ($1, 2, \cdots t$)"),
        ("runtime O(time to search)", r"runtime $O(\text{time to search})$"),
    ],
)
def test_math_spacing_requires_exact_rendering_and_source_blanks(target, text):
    assert_spacing(block(target), block(text), "math_spacing")


@pytest.mark.parametrize(
    ("target", "text"),
    [
        ("dΩ = cos[b] dl db", r"$d\Omega=\cos[b]dldb$"),
        ("dΩ = cos[b] dl db", r"$d\Omega-\cos[b]\,dl\,db$"),
        ("dΩ = cos[b] dl db", r"$d\Omega=\cos[b]\,dl\,dc$"),
        ("x_1, x_2", "$x_1, x_3$"),
        ("a, b", '<span title="$a, b$">a,b</span>'),
        (".5, 3", "$. 5, 3$"),
        ("1,000, 3", "$1, 000, 3$"),
        ("a, b", "a,b"),
        ("a, b", "$a,b$"),
        ("1 2", "$1 2$"),
        ("12, 3", "$1 2, 3$"),
        ("1.2, 5", "$1. 2, 5$"),
        ("1e-2, 3", "$1e- 2, 3$"),
        ("a, b c d", "$a, b$ cd"),
        ("a, b a,b", "$a, b$ a,b"),
        ("a, b", "<code>$a, b$</code>"),
    ],
)
def test_unsupported_spacing_and_content_changes_keep_the_original_score(target, text):
    ref, pred = block(target), block(text)
    original = score(ref, pred, policy=TABLE_ROWS_POLICY)
    assert score(ref, pred) == original
    assert "spacing_rule" not in original


REFERENCE = (
    "<table><tr><th>ID</th><th>Estimate</th><th>Count</th></tr>"
    "<tr><th>First</th><td>1.23 [-0.03, 2.34]</td><td>36</td></tr>"
    "<tr><th></th><td>3.21 [2.34, 4.53]</td><td>48</td></tr></table>"
)
PREDICTION = (
    '<table><tr><th>ID</th><th colspan="2">Estimate</th><th>Count</th></tr>'
    '<tr><th rowspan="2">First</th><td>1.23</td><td>[ -0.03 , 2.34 ]</td><td>36</td></tr>'
    "<tr><td>3.21</td><td>[ 2.34 , 4.53 ]</td><td>48</td></tr></table>"
)


@pytest.mark.parametrize("split", [True, False])
def test_interval_spacing_in_a_single_column_or_under_its_spanning_header(split):
    pred = PREDICTION if split else PREDICTION.replace(' colspan="2"', "").replace("</td><td>[", " [")
    assert_spacing(block(REFERENCE, category="Table"), block(pred, category="Table"), "interval_spacing")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("-0.03", "0.03"),
        ("-0.03", "-0.04"),
        ("2.34 ]", "2.34"),
        ("-0.03 ,", "-0.03"),
        ("2.34 ]</td><td>36", "2.34</td><td>] 36"),
        ("1.23</td><td>[", "1.23 [</td><td>"),
        (' colspan="2"', ""),
        ('rowspan="2"', 'rowspan="7"'),
        ("</th><td>1.23", " 1.23</th><td>"),
        ("</table>", "</table> extra"),
    ],
)
def test_intervals_do_not_hide_wrong_values_malformed_grids_or_moved_cells(before, after):
    ref = block(REFERENCE, category="Table")
    pred = block(PREDICTION.replace(before, after), category="Table")
    old = score(ref, pred, policy=TABLE_ROWS_POLICY)
    assert old["correctness"] < 1
    assert score(ref, pred) == old


def example():
    refs = [
        block("Options for the command:", 0.1, 0.29),
        block("input file", 0.3, 0.39, "List-item"),
        block("format", 0.4, 0.49, "List-item"),
        block("settings for the command", 0.5, 0.69, "List-item"),
    ]
    preds = [
        block("Options for the command:", 0.1, 0.39),
        block("input file", 0.4, 0.49),
        block("format settings for the command", 0.5, 0.69),
    ]
    return refs, preds


def test_shifted_boundaries_retain_all_original_scores_and_geometric_assignments():
    refs, preds = example()
    original = label_page(refs, preds, geometry_eligible=True, policy=TABLE_ROWS_POLICY)
    assert original[0]["reference_indices"] == [0, 1]
    assert all(row["correctness"] < 0.95 for row in original)
    rows = label_page(refs, preds, geometry_eligible=True)
    assert rows == [dict(row, boundary_run=[0, 1, 2]) for row in original]
    assert all("boundary_run" not in r for r in label_page(refs, preds, geometry_eligible=False))


@pytest.mark.parametrize("defect", ["extra", "missing", "reordered", "other_column", "other_page"])
def test_no_shift_diagnostic_across_unrelated_boxes_or_nonidentical_text(defect):
    refs, preds = example()
    if defect == "extra":
        preds[1]["content"] += " file"
    elif defect == "missing":
        preds[2]["content"] = "format settings"
    elif defect == "reordered":
        preds[1]["content"] = "file input"
    elif defect == "other_column":
        preds[1]["bbox"] = refs[2]["bbox"] = block("", 0.4, 0.49, left=0.55)["bbox"]
    else:
        preds[1]["page"] = 2
    assert label_page(refs, preds, geometry_eligible=True) == label_page(
        refs, preds, geometry_eligible=True, policy=TABLE_ROWS_POLICY
    )
