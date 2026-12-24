import json
from argparse import ArgumentParser

import pytest

from carp.scoring.pulse import adapter, api
from carp.scoring.registry import SCORERS, run_score


def test_parallel_reports_equal_serial_reports(tmp_path, monkeypatch):
    truth, predictions = tmp_path / "truth", tmp_path / "predictions"
    truth.mkdir()
    predictions.mkdir()
    reference = json.dumps({"elements": [{"category": "Text", "content": "Synthetic example text"}]})
    for name in ("exact", "empty", "bad", "missing"):
        (truth / f"{name}.json").write_text(reference)
    (predictions / "exact.json").write_text(reference)
    (predictions / "empty.json").write_text('{"elements": []}')
    (predictions / "bad.json").write_text('{"elements": [')
    nested = truth / "nested"
    nested.mkdir()
    (predictions / "nested").mkdir()
    table = json.dumps(
        {"elements": [{"category": "Table", "content": "<table><tr><td>123</td></tr></table>"}]}
    )
    (nested / "table.json").write_text(table)
    (predictions / "nested" / "table.json").write_text(table.replace("123", "456"))

    serial = run_score("pulse", truth, predictions, tmp_path / "serial")
    pool_sizes = []
    real_executor = adapter.ProcessPoolExecutor

    def record_executor(**kwargs):
        pool_sizes.append(kwargs["max_workers"])
        return real_executor(**kwargs)

    monkeypatch.setattr(adapter.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(adapter, "ProcessPoolExecutor", record_executor)
    parallel = run_score("pulse", truth, predictions, tmp_path / "parallel", workers=99)
    assert pool_sizes == [2]
    assert parallel == serial
    assert parallel["scored"] == 3 and parallel["failed"] == parallel["skipped"] == 1
    serial_details = (tmp_path / "serial" / "pulse" / "documents.json").read_bytes()
    parallel_details = (tmp_path / "parallel" / "pulse" / "documents.json").read_bytes()
    assert parallel_details == serial_details
    details = json.loads(parallel_details)
    assert [row["example_id"] for row in details["documents"]] == [
        "bad",
        "empty",
        "exact",
        "missing",
        "nested/table",
    ]
    assert details["metric_documents"]["tables"] == 1


@pytest.mark.parametrize("workers", [0, -1, True, False, 1.5, "2", None])
def test_invalid_worker_count_rejected_before_scoring(tmp_path, workers):
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        adapter.score(tmp_path / "missing", tmp_path / "also-missing", tmp_path, workers=workers)


def test_unexpected_scoring_error_propagates(tmp_path, monkeypatch):
    reference, prediction = tmp_path / "reference.json", tmp_path / "prediction.json"
    reference.write_text('{"elements": []}')
    prediction.write_text('{"elements": []}')

    def unexpected_failure(*args):
        raise RuntimeError("Synthetic unexpected scoring error")

    monkeypatch.setattr(api, "grade_parse", unexpected_failure)
    with pytest.raises(RuntimeError, match="Synthetic unexpected"):
        adapter.score(reference, prediction, tmp_path)
    assert not (tmp_path / "documents.json").exists()


def test_pulse_registry_exposes_worker_option():
    parser = ArgumentParser()
    SCORERS["pulse"].add_options(parser)
    assert parser.parse_args([]).workers == 1
    assert parser.parse_args(["--workers", "4"]).workers == 4
