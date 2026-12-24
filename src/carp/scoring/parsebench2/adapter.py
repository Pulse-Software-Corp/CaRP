import json
from argparse import ArgumentParser
from pathlib import Path

from carp.scoring.report import ScoreSummary


def add_options(parser: ArgumentParser) -> None:
    parser.add_argument("--subset", help="Evaluate all examples as one ParseBench 2 subset")


def score(truth: Path, predictions: Path, report_dir: Path, *, subset: str | None = None) -> ScoreSummary:
    from parse_bench.evaluation.cli import EvaluationCLI
    from parse_bench.evaluation.next_score import NEXT_SUBSETS
    from parse_bench.schemas.evaluation import EvaluationSummary
    from parse_bench.test_cases.loader import load_test_cases
    from parse_bench.test_cases.schema import ParseTestCase

    from carp.config import UPSTREAM_REVISION

    if not truth.is_dir() or not predictions.is_dir():
        raise ValueError("ParseBench 2 requires a test-case directory and a collected results directory.")
    if subset is not None and subset not in NEXT_SUBSETS:
        raise ValueError(f"Unknown ParseBench 2 subset {subset!r}. Choose from: {', '.join(NEXT_SUBSETS)}")
    cases = load_test_cases(truth)
    if not cases:
        raise ValueError("ParseBench 2 truth directory contains no test cases.")
    if any(isinstance(case, ParseTestCase) and (case.qa_config or case.qa_configs) for case in cases):
        raise ValueError("The offline ParseBench 2 adapter requires annotations without QA configurations.")
    status = EvaluationCLI().run(
        predictions,
        test_cases_dir=truth,
        product_type="parse",
        report_dir=report_dir,
        next=True if subset is None else subset,
        next_only=True,
        export_csv=False,
        export_rule_csv=False,
        export_markdown=False,
        export_html=False,
    )
    if status == 130:
        raise KeyboardInterrupt
    if status:
        raise ValueError(f"ParseBench 2 evaluation exited with status {status}.")
    evaluation = EvaluationSummary.model_validate_json(
        (report_dir / "_evaluation_report.json").read_text(encoding="utf-8")
    )
    headline = json.loads((report_dir / "_next_score.json").read_text(encoding="utf-8"))
    return ScoreSummary(
        source_revision=UPSTREAM_REVISION,
        metrics={name: value for name, value in evaluation.aggregate_metrics.items() if name != "next_score"},
        overall=headline["next_score"],
        scored=evaluation.successful,
        failed=evaluation.failed,
        skipped=evaluation.skipped,
    )
