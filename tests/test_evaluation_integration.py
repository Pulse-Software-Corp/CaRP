import json
import sys
from unittest.mock import Mock

from parse_bench.schemas.evaluation import EvaluationSummary
from pypdf import PdfWriter

from carp import runner
from carp.cli import main
from carp.config import UPSTREAM_REVISION


def test_collected_grouped_results_score_against_their_actual_test_cases(monkeypatch, tmp_path, capsys):
    references = {
        "text/page": "Quarterly revenue rose 12% to $4.2 million.",
        "notes/page": "Inventory contains 17 units in the west warehouse.",
    }
    hypotheses = {**references, "notes/page": "Inventory contains 19 units in the west warehouse."}
    dataset = tmp_path / "test-cases"
    rows = []
    for example_id, expected in references.items():
        source = dataset / f"{example_id}.pdf"
        source.parent.mkdir(parents=True, exist_ok=True)
        pdf = PdfWriter()
        pdf.add_blank_page(width=100, height=100)
        pdf.write(source)
        source.with_suffix(".test.json").write_text(
            json.dumps({"expected_markdown": expected, "test_rules": [{"type": "present", "text": expected}]})
        )
        rows.append({"example_id": example_id, "file": str(source.relative_to(tmp_path))})
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows))

    def response_for(text):
        block = {
            "category": "Text",
            "content": text,
            "bbox": [1, 1, 190, 30],
            "confidence": 0.9,
            "words": [{"text": word, "bbox": None, "confidence": 0.95} for word in text.split()],
        }
        response = Mock(status_code=200, headers={})
        response.json.return_value = {
            "type": "message",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps({"blocks": [block]})}],
        }
        return response

    post = Mock(side_effect=[response_for(hypotheses[row["example_id"]]) for row in rows])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    output = tmp_path / "run"
    collection = runner.run_manifest("claude_opus_5_5", manifest, output, workers=1)
    assert collection["completed"] == 2 and collection["failed"] == 0
    assert post.call_count == 2
    for example_id in references:
        saved = json.loads((output / f"{example_id}.result.json").read_text())
        assert saved["request"]["example_id"] == example_id
        assert saved["output"]["markdown"] == hypotheses[example_id]
        confidence = json.loads((output / f"{example_id}.confidence.json").read_text())
        block, *words = confidence["records"]
        assert (block["signal"], block["value"]) == ("self_reported_block_content_quality", 0.9)
        assert [word["text"] for word in words] == hypotheses[example_id].split()

    report_root = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "score",
            "parsebench-2",
            "--predictions",
            str(output),
            "--truth",
            str(dataset),
            "--report-dir",
            str(report_root),
            "--subset",
            "text",
        ],
    )
    assert main() == 0
    report_dir = report_root / "parsebench-2"
    summary = json.loads(capsys.readouterr().out)
    assert json.loads((report_dir / "report.json").read_text()) == summary
    assert summary["scorer"] == "parsebench-2"
    assert summary["source_revision"] == UPSTREAM_REVISION
    assert summary["scored"] == 2 and summary["failed"] == summary["skipped"] == 0
    assert summary["overall"] is None
    assert 0.0 < summary["metrics"]["avg_text_next"] < 1.0
    assert not (output / "_evaluation_report.json").exists()

    report = EvaluationSummary.model_validate_json((report_dir / "_evaluation_report.json").read_text())
    assert report.successful == 2 and report.failed == 0 and report.skipped == 0
    results = {result.test_id: result for result in report.per_example_results}
    assert set(results) == set(references)
    assert all(result.example_id == test_id for test_id, result in results.items())
    scores = {
        test_id: next(metric.value for metric in result.metrics if metric.metric_name == "text_next")
        for test_id, result in results.items()
    }
    assert scores["text/page"] == 1.0
    assert 0.0 < scores["notes/page"] < 1.0
    assert (report_dir / "_next_score.json").is_file()

    for example_id, expected in references.items():
        saved = json.loads((output / f"{example_id}.result.json").read_text())
        for folder, content in (("pulse-truth", expected), ("pulse-output", saved["output"]["markdown"])):
            artifact = tmp_path / folder / f"{example_id}.json"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(json.dumps({"elements": [{"category": "Text", "content": content}]}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "score",
            "pulse",
            "--predictions",
            str(tmp_path / "pulse-output"),
            "--truth",
            str(tmp_path / "pulse-truth"),
            "--report-dir",
            str(report_root),
        ],
    )
    assert main() == 0
    pulse = json.loads(capsys.readouterr().out)
    assert json.loads((report_root / "pulse" / "report.json").read_text()) == pulse
    assert pulse["scorer"] == "pulse"
    assert pulse["source_revision"] == "carp-pulse-v1"
    assert pulse["scored"] == 2 and pulse["failed"] == pulse["skipped"] == 0
    assert pulse["metrics"]["words"] == 1.0
    assert pulse["metrics"]["numbers"] == 0.5
    assert json.loads((report_dir / "report.json").read_text()) == summary
    assert post.call_count == 2
