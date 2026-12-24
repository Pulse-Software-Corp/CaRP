import json
from importlib.metadata import distribution

from parse_bench.evaluation.metrics.parse.table_next import score_table_next
from parse_bench.evaluation.metrics.parse.text_next import score_text_next
from parse_bench.evaluation.next_score import NEXT_DIMENSIONS

from carp.config import UPSTREAM_REVISION


def test_scorer_revision_matches_installed_package():
    source = distribution("parse-bench").read_text("direct_url.json")
    assert source is not None, "Install the pinned scorer with uv sync --locked"
    assert json.loads(source)["vcs_info"]["commit_id"] == UPSTREAM_REVISION


def test_real_text_metric_distinguishes_incorrect_number():
    reference = "The sample report lists 123 items for review. The team will meet on Tuesday."
    assert score_text_next(reference, reference).score == 1.0
    assert score_text_next(reference, reference.replace("123", "999")).score < 1.0


def test_real_table_metric_distinguishes_incorrect_cell():
    reference = "<table><tr><th>Item</th><th>Count</th></tr><tr><td>Example</td><td>123</td></tr></table>"
    assert score_table_next(reference, reference).score == 1.0
    assert score_table_next(reference, reference.replace("123", "999")).score < 1.0
    assert set(NEXT_DIMENSIONS) == {"text", "formatting", "tables", "charts", "layout", "forms"}
