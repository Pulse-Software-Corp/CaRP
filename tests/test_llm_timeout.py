import json
import sys
from unittest.mock import Mock

import pytest
from PIL import Image

from carp import cli, runner
from carp.config import pipeline_for


@pytest.mark.parametrize(
    "profile,key",
    [
        ("claude_opus_5_5", "ANTHROPIC_API_KEY"),
        ("gpt_6_2_sol", "OPENAI_API_KEY"),
    ],
)
def test_fresh_timeout_override_is_used_and_recorded_without_changing_token_budget(
    tmp_path,
    monkeypatch,
    profile,
    key,
):
    monkeypatch.setenv(key, "synthetic-key-for-unit-tests")
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (100, 100), "white").save(source)
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text(json.dumps({"example_id": "synthetic", "file": source.name}) + "\n")
    original_config = dict(pipeline_for(profile).config)
    response = Mock(status_code=200, headers={})
    if profile == "claude_opus_5_5":
        body = {
            "type": "message",
            "stop_reason": "end_turn",
            "content": [
                {"type": "text", "text": '{"blocks": []}'},
            ],
        }
    else:
        body = {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": '{"blocks": []}'},
                    ],
                }
            ],
        }
    response.json.return_value = body
    post = Mock(return_value=response)
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    output = tmp_path / "output"
    summary = runner.run_manifest(profile, manifest, output, request_timeout=1800)
    assert summary["completed"] == 1 and summary["failed"] == 0
    assert post.call_count == 1 and post.call_args.kwargs["timeout"] == (15, 1800)
    metadata = json.loads((output / "_run.json").read_text())
    raw = json.loads((output / "synthetic.raw.json").read_text())["raw_output"]
    assert metadata["pipeline"]["config"]["timeout"] == raw["config"]["timeout"] == 1800
    assert raw["pages"][0]["request_config"]["timeout"] == 1800
    assert raw["config"]["max_tokens"] == original_config["max_tokens"]
    assert pipeline_for(profile).config == original_config

    post.reset_mock()
    post.side_effect = AssertionError("Completed page must be reused without a request")
    resumed = tmp_path / "resumed"
    summary = runner.run_manifest(profile, manifest, resumed, resume_from=output, request_timeout=3600)
    assert summary["completed"] == 1
    post.assert_not_called()
    recovered = json.loads((resumed / "synthetic.raw.json").read_text())["raw_output"]
    assert recovered["config"]["timeout"] == 3600
    assert recovered["pages"][0]["request_config"]["timeout"] == 1800


@pytest.mark.parametrize("timeout", [0, -1, 3601, True, 1.5, "1800"])
def test_invalid_timeout_fails_before_provider_or_output(tmp_path, monkeypatch, timeout):
    factory = Mock(side_effect=AssertionError("Provider must not be constructed"))
    monkeypatch.setattr(runner, "provider_for", factory)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="request_timeout"):
        runner.run_manifest("claude_opus_5_5", tmp_path / "missing", output, request_timeout=timeout)
    factory.assert_not_called()
    assert not output.exists()


def test_timeout_rejected_for_unknown_profile_before_provider_or_output(tmp_path, monkeypatch):
    factory = Mock(side_effect=AssertionError("Provider must not be constructed"))
    monkeypatch.setattr(runner, "provider_for", factory)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Unknown pipeline"):
        runner.run_manifest("unsupported", tmp_path / "missing", output, request_timeout=1800)
    factory.assert_not_called()
    assert not output.exists()


def test_cli_forwards_request_timeout_without_requiring_resume_or_token_override(
    tmp_path, monkeypatch, capsys
):
    collect = Mock(return_value={"completed": 1, "failed": 0})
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
            str(tmp_path / "output"),
            "--request-timeout",
            "1800",
        ],
    )
    assert cli.main() == 0
    capsys.readouterr()
    assert collect.call_args.kwargs == {
        "resume_from": None,
        "max_output_tokens": None,
        "request_timeout": 1800,
    }
