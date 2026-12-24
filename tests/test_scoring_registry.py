import json
import sys

from parse_bench.evaluation.cli import EvaluationCLI

from carp.cli import main


def test_pulse_keeps_missing_failed_and_empty_predictions_distinct(monkeypatch, tmp_path, capsys):
    truth = tmp_path / "truth"
    predictions = tmp_path / "predictions"
    reports = tmp_path / "reports"
    truth.mkdir()
    predictions.mkdir()
    reference = json.dumps({"elements": [{"category": "Text", "content": "Example text"}]})
    for name in ("exact", "empty", "bad", "missing"):
        (truth / f"{name}.json").write_text(reference)
    (predictions / "exact.json").write_text(reference)
    (predictions / "empty.json").write_text('{"elements": []}')
    (predictions / "bad.json").write_text('{"elements": [')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "score",
            "pulse",
            "--truth",
            str(truth),
            "--predictions",
            str(predictions),
            "--report-dir",
            str(reports),
        ],
    )
    assert main() == 1
    output = json.loads(capsys.readouterr().out)
    assert output["scored"] == 2 and output["failed"] == output["skipped"] == 1
    assert output["metrics"]["words"] == 0.5
    details = json.loads((reports / "pulse" / "documents.json").read_text())
    assert details["metric_documents"]["words"] == 2
    assert {doc["example_id"]: doc["status"] for doc in details["documents"]} == {
        "bad": "failed",
        "empty": "scored",
        "exact": "scored",
        "missing": "skipped",
    }


def test_offline_parsebench_rejects_model_judged_annotations(monkeypatch, tmp_path, capsys):
    truth = tmp_path / "truth"
    truth.mkdir()
    (truth / "qa.test.json").write_text(
        json.dumps({"qa_config": {"question": "How many?", "answer": "3", "question_type": "numerical"}})
    )
    predictions = tmp_path / "predictions"
    predictions.mkdir()

    def unexpected_evaluation(*args, **kwargs):
        raise AssertionError("Upstream evaluation should not run on model-judged inputs.")

    monkeypatch.setattr(EvaluationCLI, "run", unexpected_evaluation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "score",
            "parsebench-2",
            "--truth",
            str(truth),
            "--predictions",
            str(predictions),
            "--report-dir",
            str(tmp_path / "reports"),
        ],
    )
    assert main() == 1
    assert "QA configurations" in capsys.readouterr().err
    assert list((tmp_path / "reports").iterdir()) == []
