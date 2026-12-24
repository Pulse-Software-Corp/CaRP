import json
from datetime import UTC, datetime

import pytest
from parse_bench.inference.providers.base import ProviderPermanentError
from parse_bench.schemas.parse_output import PageIR, ParseOutput
from parse_bench.schemas.pipeline_io import InferenceResult, RawInferenceResult

from carp import runner
from carp.config import LLM_PROFILES, PROFILES, pipeline_for
from carp.scoring.pulse.conversion import SOURCE_FORMATS


def manifest_at(tmp_path, rows=None):
    (tmp_path / "example.pdf").write_bytes(b"%PDF-1.4\n% Synthetic test input only\n")
    path = tmp_path / "inputs.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (rows if rows is not None else [{"example_id": "example", "file": "example.pdf"}])
        )
    )
    return path


class FakeProvider:
    calls = 0

    def run_inference(self, pipeline, request):
        self.calls += 1
        now = datetime.now(UTC)
        block = {
            "category": "Text",
            "content": "Example text",
            "confidence": 0.9,
            "bbox": None,
            "words": [
                {"text": "Example", "confidence": 0.0, "bbox": None},
                {"text": "text", "confidence": None, "bbox": None},
            ],
        }
        page = {
            "page_number": 1,
            "status": "completed",
            "image": {"width": 100, "height": 100},
            "parsed": {"blocks": [block]},
        }
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type="parse",
            raw_output={"status": "completed", "pages": [page]},
            started_at=now,
            completed_at=now,
            latency_in_ms=0,
        )

    def normalize(self, raw):
        return InferenceResult(
            request=raw.request,
            pipeline_name=raw.pipeline_name,
            product_type="parse",
            raw_output=raw.raw_output,
            output=ParseOutput(
                example_id=raw.request.example_id,
                pipeline_name=raw.pipeline_name,
                markdown="Example text",
                pages=[PageIR(page_index=0, markdown="Example text")],
            ),
            started_at=raw.started_at,
            completed_at=raw.completed_at,
            latency_in_ms=0,
        )


def test_collection_outputs_round_trip_and_refuses_existing_run(monkeypatch, tmp_path):
    provider = FakeProvider()
    monkeypatch.setattr(runner, "provider_for", lambda name, *, config: provider)
    manifest = manifest_at(tmp_path)
    output = tmp_path / "run"
    summary = runner.run_manifest("claude_opus_5_5", manifest, output, workers=2)
    assert summary["completed"] == 1 and summary["failed"] == 0
    result = InferenceResult.model_validate_json((output / "example.result.json").read_text())
    assert result.output.pages[0].markdown == "Example text"
    native = json.loads((output / "example.confidence.json").read_text())
    assert [r["value"] for r in native["records"]] == [0.9, 0.0, None]
    assert native["signals"]["self_reported_word_exact"] == {
        "observations": 2,
        "numeric": 1,
        "missing_numeric": 1,
    }
    metadata = json.loads((output / "_run.json").read_text())
    assert len(metadata["documents"][0]["sha256"]) == 64
    with pytest.raises(FileExistsError):
        runner.run_manifest("claude_opus_5_5", manifest, output)
    assert provider.calls == 1


def test_normalization_failure_preserves_raw(monkeypatch, tmp_path):
    provider = FakeProvider()

    def fail(raw):
        raise ValueError("Synthetic normalization failure")

    provider.normalize = fail
    monkeypatch.setattr(runner, "provider_for", lambda name, *, config: provider)
    output = tmp_path / "run"
    summary = runner.run_manifest("claude_opus_5_5", manifest_at(tmp_path), output)
    assert summary["failed"] == 1
    assert summary["documents"][0]["stage"] == "normalization"
    assert (output / "example.raw.json").exists()
    assert not (output / "example.result.json").exists()


def test_parsebench_group_ids_are_preserved(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "provider_for", lambda name, *, config: FakeProvider())
    manifest = manifest_at(tmp_path, [{"example_id": "text/example", "file": "example.pdf"}])
    output = tmp_path / "run"
    assert runner.run_manifest("claude_opus_5_5", manifest, output)["completed"] == 1
    result = InferenceResult.model_validate_json((output / "text/example.result.json").read_text())
    assert result.request.example_id == "text/example"


def test_inference_failure_preserves_debug_payload(monkeypatch, tmp_path):
    provider = FakeProvider()

    def fail(pipeline, request):
        raise ProviderPermanentError("Synthetic inference failure", debug_payload={"status": "failed"})

    provider.run_inference = fail
    monkeypatch.setattr(runner, "provider_for", lambda name, *, config: provider)
    output = tmp_path / "run"
    summary = runner.run_manifest("claude_opus_5_5", manifest_at(tmp_path), output)
    assert summary["failed"] == 1
    assert json.loads((output / "example.debug.json").read_text()) == {"status": "failed"}


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"example_id": "../escape", "file": "example.pdf"}],
        [{"example_id": "example", "file": "example.pdf"}, {"example_id": "example", "file": "example.pdf"}],
        [{"example_id": "example", "file": "missing.pdf"}],
    ],
)
def test_invalid_manifest_never_creates_provider(monkeypatch, tmp_path, rows):
    def unexpected(name, *, config):
        raise AssertionError("Provider must not be created for invalid input")

    monkeypatch.setattr(runner, "provider_for", unexpected)
    with pytest.raises(ValueError):
        runner.run_manifest("claude_opus_5_5", manifest_at(tmp_path, rows), tmp_path / "run")


def test_collection_and_conversion_are_limited_to_supported_profiles():
    assert set(PROFILES) == {
        "claude_opus_5_5",
        "gpt_6_2_sol",
        "deepseek_v4_1_flash",
        "kimi_k3_2_flash",
        "kimi_k3_1_pro",
        "nemotron_3_5_super_vl",
        "or_deepseek_v4_1_flash_1214",
        "or_kimi_k3_1_pro",
        "or_nemotron_3_5_super_vl",
    }
    assert PROFILES.keys() == LLM_PROFILES.keys()
    assert set(SOURCE_FORMATS) == {"annotations", "pulse"}


def test_pipeline_does_not_share_nested_profile_options():
    pipeline = pipeline_for("deepseek_v4_1_flash")
    pipeline.config["thinking"]["type"] = "disabled"
    assert pipeline_for("deepseek_v4_1_flash").config["thinking"] == {"type": "enabled"}


@pytest.mark.parametrize(
    ("profile", "provider", "model"),
    [
        ("claude_opus_5_5", "anthropic", "claude-opus-5-5"),
        ("gpt_6_2_sol", "openai", "gpt-6.2-sol"),
    ],
)
def test_llm_profiles_pin_models_and_share_image_settings(profile, provider, model):
    pipeline = pipeline_for(profile)
    assert pipeline.provider_name == provider
    assert pipeline.config["model"] == model
    assert pipeline.config["dpi"] == 150
    assert pipeline.config["max_image_edge"] == 1600
    assert pipeline.config["page_workers"] == 4
    pipeline.config["dpi"] = 300
    assert pipeline_for(profile).config["dpi"] == 150
