import base64
import hashlib
import io
import json
import sys
from unittest.mock import Mock

import pytest
from parse_bench.inference.providers.base import ProviderConfigError
from parse_bench.schemas.pipeline_io import InferenceResult, RawInferenceResult
from PIL import Image

from carp import cli, runner
from carp.config import pipeline_for


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    source = tmp_path / "synthetic.tiff"
    Image.new("RGB", (100, 100), "white").save(
        source,
        save_all=True,
        append_images=[Image.new("RGB", (100, 100), "black")],
    )
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text(json.dumps({"example_id": "synthetic", "file": source.name}) + "\n")
    calls = []
    parsed = {
        "blocks": [
            {
                "category": "Text",
                "content": "Synthetic",
                "bbox": [1, 1, 90, 20],
                "confidence": 0.9,
                "words": [{"text": "Synthetic", "bbox": [1, 1, 90, 20], "confidence": 0.9}],
            }
        ]
    }

    def post(url, **kwargs):
        body = kwargs["json"]
        encoded = body["messages"][0]["content"][0]["source"]["data"]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            second_page = image.getpixel((0, 0)) == (0, 0, 0)
        calls.append({"max_tokens": body["max_tokens"], "second_page": second_page})
        truncated = second_page and body["max_tokens"] == 32768
        response = Mock(status_code=200, headers={"request-id": "synthetic-request"})
        response.json.return_value = {
            "id": "synthetic-response",
            "type": "message",
            "model": "claude-opus-5-5",
            "stop_reason": "max_tokens" if truncated else "end_turn",
            "content": [{"type": "text", "text": "{" if truncated else json.dumps(parsed)}],
        }
        return response

    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    old = tmp_path / "original"
    summary = runner.run_manifest("claude_opus_5_5", manifest, old, max_output_tokens=32768)
    assert summary["failed"] == 1 and len(calls) == 2
    return manifest, old, calls


def test_resume_reuses_success_and_increases_only_retried_page_budget(saved_run, tmp_path):
    manifest, old, calls = saved_run
    old_debug = (old / "synthetic.debug.json").read_bytes()
    output = tmp_path / "resumed"
    summary = runner.run_manifest(
        "claude_opus_5_5",
        manifest,
        output,
        resume_from=old,
        max_output_tokens=65536,
    )
    assert summary["completed"] == 1 and summary["failed"] == 0
    assert calls[2:] == [{"max_tokens": 65536, "second_page": True}]
    assert (old / "synthetic.debug.json").read_bytes() == old_debug
    raw = json.loads((output / "synthetic.raw.json").read_text())["raw_output"]
    assert [page["reused"] for page in raw["pages"]] == [True, False]
    assert [page["request_config"]["max_tokens"] for page in raw["pages"]] == [32768, 65536]
    metadata = json.loads((output / "_run.json").read_text())
    assert metadata["pipeline"]["config"]["max_tokens"] == 65536
    assert metadata["resume"]["documents"][0]["source_sha256"] == hashlib.sha256(old_debug).hexdigest()
    assert (
        metadata["resume"]["run_metadata_sha256"]
        == hashlib.sha256((old / "_run.json").read_bytes()).hexdigest()
    )
    assert pipeline_for("claude_opus_5_5").config["max_tokens"] == 128000


def test_completed_raw_can_be_reused_without_any_new_calls(saved_run, tmp_path):
    manifest, old, calls = saved_run
    completed = tmp_path / "completed"
    runner.run_manifest("claude_opus_5_5", manifest, completed, resume_from=old, max_output_tokens=65536)
    (completed / "_collection_summary.json").unlink()
    count = len(calls)
    output = tmp_path / "reexported"
    summary = runner.run_manifest(
        "claude_opus_5_5",
        manifest,
        output,
        resume_from=completed,
        max_output_tokens=65536,
    )
    assert summary["completed"] == 1 and len(calls) == count
    raw = json.loads((output / "synthetic.raw.json").read_text())["raw_output"]
    assert all(page["reused"] for page in raw["pages"])
    assert [page["request_config"]["max_tokens"] for page in raw["pages"]] == [32768, 65536]


def test_element_export_failure_retains_valid_outputs_and_recovers_without_api_calls(
    saved_run, tmp_path, monkeypatch
):
    manifest, old, calls = saved_run
    failed = tmp_path / "export-failed"
    write_json = runner.write_json

    def fail_element_write(path, payload):
        if path.name.endswith(".elements.json"):
            raise OSError("Synthetic element export write failure")
        write_json(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "write_json", fail_element_write)
        summary = runner.run_manifest(
            "claude_opus_5_5", manifest, failed, resume_from=old, max_output_tokens=65536
        )
    assert summary["completed"] == 0 and summary["failed"] == 1
    failure = json.loads((failed / "synthetic.failure.json").read_text())
    assert failure == summary["documents"][0]
    assert failure["stage"] == "element_export" and failure["error_type"] == "OSError"
    assert calls[2:] == [{"max_tokens": 65536, "second_page": True}]
    raw = RawInferenceResult.model_validate_json((failed / "synthetic.raw.json").read_text())
    result = InferenceResult.model_validate_json((failed / "synthetic.result.json").read_text())
    confidence = json.loads((failed / "synthetic.confidence.json").read_text())
    assert raw.raw_output["status"] == "completed"
    assert len(result.output.pages) == 2
    assert all(page.markdown == "Synthetic" for page in result.output.pages)
    assert len(confidence["records"]) == 4
    assert all(record["value"] == 0.9 for record in confidence["records"])
    assert not (failed / "synthetic.elements.json").exists()
    retained = {path: path.read_bytes() for path in failed.glob("*.json")}

    post = Mock(side_effect=AssertionError("Completed pages must not be submitted again"))
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    output = tmp_path / "reexported"
    summary = runner.run_manifest(
        "claude_opus_5_5", manifest, output, resume_from=failed, max_output_tokens=65536
    )
    assert summary["completed"] == 1 and summary["failed"] == 0
    post.assert_not_called()
    assert not (output / "synthetic.failure.json").exists()
    elements = json.loads((output / "synthetic.elements.json").read_text())["elements"]
    assert [element["content"] for element in elements] == ["Synthetic", "Synthetic"]
    recovered = json.loads((output / "synthetic.raw.json").read_text())["raw_output"]
    assert all(page["reused"] for page in recovered["pages"])
    assert [page["response"] for page in recovered["pages"]] == [
        page["response"] for page in raw.raw_output["pages"]
    ]
    assert all(path.read_bytes() == content for path, content in retained.items())


@pytest.mark.parametrize("problem", ["hash", "pipeline", "protocol", "config", "nonterminal", "raw_missing"])
def test_resume_preflight_failure_makes_no_calls_or_output(saved_run, tmp_path, problem):
    manifest, old, calls = saved_run
    metadata_path, raw_path = old / "_run.json", old / "synthetic.debug.json"
    metadata, raw = json.loads(metadata_path.read_text()), json.loads(raw_path.read_text())
    if problem == "hash":
        metadata["documents"][0]["sha256"] = "0" * 64
    elif problem == "pipeline":
        metadata["pipeline"]["pipeline_name"] = "gpt_6_2_sol"
    elif problem == "protocol":
        raw["protocol"]["version"] = "different-protocol"
    elif problem == "config":
        raw["config"]["dpi"] = 300
    elif problem == "nonterminal":
        (old / "_collection_summary.json").unlink()
        (old / "synthetic.failure.json").unlink()
    metadata_path.write_text(json.dumps(metadata))
    raw_path.write_text(json.dumps(raw))
    if problem == "raw_missing":
        raw_path.unlink()
    count = len(calls)
    output = tmp_path / "rejected"
    with pytest.raises((ValueError, ProviderConfigError), match="Resume"):
        runner.run_manifest("claude_opus_5_5", manifest, output, resume_from=old, max_output_tokens=65536)
    assert len(calls) == count and not output.exists()


def test_resume_cannot_lower_output_budget(saved_run, tmp_path):
    manifest, old, calls = saved_run
    count = len(calls)
    output = tmp_path / "rejected"
    with pytest.raises(ProviderConfigError, match="token budget"):
        runner.run_manifest("claude_opus_5_5", manifest, output, resume_from=old, max_output_tokens=16384)
    assert len(calls) == count and not output.exists()


def test_all_manifest_documents_are_validated_before_first_retry(saved_run, tmp_path):
    manifest, old, calls = saved_run
    row = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(row) + "\n" + json.dumps({**row, "example_id": "absent"}) + "\n")
    count = len(calls)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="absent"):
        runner.run_manifest("claude_opus_5_5", manifest, output, resume_from=old, max_output_tokens=65536)
    assert len(calls) == count and not output.exists()


@pytest.mark.parametrize("option", [{"resume_from": "old"}, {"max_output_tokens": 65536}])
def test_unknown_profile_rejects_recovery_options_before_provider_creation(tmp_path, monkeypatch, option):
    def unexpected(*args, **kwargs):
        raise AssertionError("Provider must not be created")

    monkeypatch.setattr(runner, "provider_for", unexpected)
    with pytest.raises(ValueError, match="Unknown pipeline"):
        runner.run_manifest("unsupported", tmp_path / "missing", tmp_path / "output", **option)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("budget", [0, -1, 128001, True, 1.5])
def test_output_budget_bounds_before_provider_creation(tmp_path, monkeypatch, budget):
    def unexpected(*args, **kwargs):
        raise AssertionError("Provider must not be created")

    monkeypatch.setattr(runner, "provider_for", unexpected)
    with pytest.raises(ValueError, match="max_output_tokens"):
        runner.run_manifest(
            "claude_opus_5_5", tmp_path / "missing", tmp_path / "output", max_output_tokens=budget
        )


def test_cli_passes_explicit_recovery_options(tmp_path, monkeypatch, capsys):
    received = {}

    def collect(*args, **kwargs):
        received.update(kwargs)
        return {"completed": 1, "failed": 0}

    monkeypatch.setattr(cli, "run_manifest", collect)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "run",
            "--pipeline",
            "claude_opus_5_5",
            "--manifest",
            str(tmp_path / "inputs.jsonl"),
            "--output",
            str(tmp_path / "new"),
            "--resume-from",
            str(tmp_path / "old"),
            "--max-output-tokens",
            "65536",
        ],
    )
    assert cli.main() == 0
    capsys.readouterr()
    assert received == {
        "resume_from": tmp_path / "old",
        "max_output_tokens": 65536,
        "request_timeout": None,
    }
