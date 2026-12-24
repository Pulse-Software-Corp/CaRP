import json
from html.parser import HTMLParser

import pytest

from carp import cli


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.attributes = []
        self.content = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)

    def handle_data(self, data):
        self.content.append(data)


def synthetic_rows(**updates):
    common = {
        "provider": "synthetic-parser",
        "signal": "word-recognition",
        "granularity": "word",
        "target": "exact-match",
        "target_kind": "binary",
        "score_semantics": "probability_correct",
        "cohort": "challenge",
        "strata": {"origin": "scan"},
    }
    common.update(updates)
    return [
        {**common, "document_id": "document-a", "unit_id": "word-a", "confidence": 0.9, "correctness": 1},
        {**common, "document_id": "document-b", "unit_id": "word-b", "confidence": 0.2, "correctness": 0},
    ]


def input_file(tmp_path, rows=None):
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in (rows or synthetic_rows())), encoding="utf-8")
    return path


def invoke(monkeypatch, source, output, *options):
    def unexpected_provider_call(*args, **kwargs):
        raise AssertionError("Offline evaluation must not invoke a provider or collection runner")

    for name in ("run_manifest", "export_confidence", "pipeline_for"):
        monkeypatch.setattr(cli, name, unexpected_provider_call)
    monkeypatch.setattr(
        "sys.argv",
        [
            "carp",
            "evaluate-confidence",
            "--input",
            str(source),
            "--output",
            str(output),
            *options,
        ],
    )
    return cli.main()


def test_evaluate_cli_writes_metrics_bins_and_local_html_without_provider_calls(
    tmp_path, monkeypatch, capsys
):
    source = input_file(tmp_path)
    output = tmp_path / "new-results" / "report.json"
    html = tmp_path / "new-results" / "report.html"

    assert (
        invoke(
            monkeypatch,
            source,
            output,
            "--html",
            str(html),
            "--bin-edges",
            "0,0.5,1",
            "--bootstrap-samples",
            "100",
            "--seed",
            "7",
            "--stratify",
            "origin",
        )
        == 0
    )

    receipt = json.loads(capsys.readouterr().out)
    assert receipt["input_records"] == 2
    assert receipt["groups"] == 2
    report = json.loads(output.read_text())
    overall = next(group for group in report["groups"] if not group["stratum"])
    assert overall["metrics"]["discrimination"]["auroc"] == 1
    assert overall["metrics"]["calibration"]["brier"] == pytest.approx(0.025)
    assert [b["count"] for b in overall["metrics"]["calibration"]["bins"]] == [1, 1]
    assert overall["uncertainty"]["status"] == "computed"
    parsed = ReportParser()
    parsed.feed(html.read_text())
    text = " ".join(parsed.content)
    assert "svg" in parsed.tags
    assert "Confidence bins" in text
    assert "[0, 0.5)" in text
    assert "[0.5, 1]" in text
    assert "Correctness 95% interval" in text
    assert "High-confidence errors / all errors" in text
    assert "Errors / high-confidence units" in text
    assert not {"script", "iframe", "link"}.intersection(parsed.tags)
    assert not any(name in {"src", "href"} for name, _ in parsed.attributes)


def test_cli_can_write_json_without_html(tmp_path, monkeypatch, capsys):
    source = input_file(tmp_path)
    output = tmp_path / "report.json"

    assert invoke(monkeypatch, source, output) == 0

    receipt = json.loads(capsys.readouterr().out)
    assert receipt["html"] is None
    assert json.loads(output.read_text())["groups"][0]["uncertainty"]["status"] == "disabled"
    assert not list(tmp_path.glob("*.html"))


def test_html_escapes_provider_cohort_and_stratum_labels(tmp_path, monkeypatch):
    label = '<script>alert("synthetic")</script>'
    cohort = '<b onclick="alert(1)">challenge</b>'
    origin = '<img src="https://example.invalid/asset" onerror="alert(1)">'
    source = input_file(tmp_path, synthetic_rows(provider=label, cohort=cohort, strata={"origin": origin}))
    output = tmp_path / "report.json"
    html = tmp_path / "report.html"

    assert invoke(monkeypatch, source, output, "--html", str(html), "--stratify", "origin") == 0

    content = html.read_text()
    parsed = ReportParser()
    parsed.feed(content)
    assert label not in content
    assert cohort not in content
    assert origin not in content
    assert "&lt;script&gt;" in content
    assert not {"script", "img", "b"}.intersection(parsed.tags)
    assert not any(name.startswith("on") for name, _ in parsed.attributes)
    assert label in " ".join(parsed.content)


@pytest.mark.parametrize(
    ("contract", "expected_description"),
    [
        ({}, "Error: correctness = 0."),
        (
            {
                "target_kind": "graded",
                "score_semantics": "expected_correctness",
                "correctness_threshold": 0.95,
            },
            "Error: correctness < 0.95.",
        ),
        (
            {"target_kind": "graded", "score_semantics": "expected_correctness"},
            "No binary error threshold supplied; error-detection metrics are unavailable.",
        ),
    ],
)
def test_html_discloses_the_error_definition(tmp_path, monkeypatch, contract, expected_description):
    source = input_file(tmp_path, synthetic_rows(**contract))
    output = tmp_path / "report.json"
    html = tmp_path / "report.html"

    assert invoke(monkeypatch, source, output, "--html", str(html)) == 0

    parsed = ReportParser()
    parsed.feed(html.read_text())
    assert expected_description in " ".join(parsed.content)


@pytest.mark.parametrize(
    "collision", ["existing-json", "existing-html", "same-output", "input-json", "input-html"]
)
def test_cli_refuses_path_collisions_without_modifying_inputs(tmp_path, monkeypatch, collision):
    source = input_file(tmp_path)
    original_source = source.read_bytes()
    output = tmp_path / "report.json"
    html = tmp_path / "report.html"
    if collision == "existing-json":
        output.write_text("existing report", encoding="utf-8")
    elif collision == "existing-html":
        html.write_text("existing report", encoding="utf-8")
    elif collision == "same-output":
        html = output
    elif collision == "input-json":
        output = source
    else:
        html = source
    original_outputs = {path: path.read_bytes() for path in {output, html} if path.exists()}

    with pytest.raises(SystemExit) as raised:
        invoke(monkeypatch, source, output, "--html", str(html))

    assert raised.value.code == 2
    assert source.read_bytes() == original_source
    for path in {output, html}:
        if path in original_outputs:
            assert path.read_bytes() == original_outputs[path]
        else:
            assert not path.exists()


@pytest.mark.parametrize(
    "options", [["--bin-edges", "0,0.9,0.8,1"], ["--bin-edges", "invalid"], ["--bootstrap-samples", "1"]]
)
def test_invalid_cli_metric_options_leave_no_output(tmp_path, monkeypatch, options):
    source = input_file(tmp_path)
    output = tmp_path / "report.json"
    html = tmp_path / "report.html"

    with pytest.raises(SystemExit) as raised:
        invoke(monkeypatch, source, output, "--html", str(html), *options)

    assert raised.value.code == 2
    assert not output.exists()
    assert not html.exists()


def test_invalid_input_leaves_no_report_or_partial_html(tmp_path, monkeypatch):
    rows = synthetic_rows()
    rows[0]["confidence"] = True
    source = input_file(tmp_path, rows)
    output = tmp_path / "report.json"
    html = tmp_path / "report.html"

    with pytest.raises(SystemExit) as raised:
        invoke(monkeypatch, source, output, "--html", str(html))

    assert raised.value.code == 2
    assert not output.exists()
    assert not html.exists()
