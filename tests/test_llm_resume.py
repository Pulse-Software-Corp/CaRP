import copy
import json
from unittest.mock import Mock

import pytest
from parse_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from PIL import Image

from carp.providers.llm import AnthropicConfidenceProvider, OpenAIConfidenceProvider

_PAGE = {
    "blocks": [
        {
            "words": [{"text": "Example.", "bbox": [1, 1, 20, 20], "confidence": 0.8}],
            "category": "Text",
            "content": "Example.",
            "bbox": [1, 1, 20, 20],
            "confidence": 0.9,
        }
    ]
}


@pytest.fixture(params=[OpenAIConfidenceProvider, AnthropicConfidenceProvider])
def setup(request, monkeypatch, tmp_path):
    cls = request.param
    monkeypatch.setenv(cls.api_key_env, "synthetic-key-for-unit-tests")
    provider = cls("synthetic", {"model": cls.model, "max_tokens": 32768})
    inference = InferenceRequest(
        example_id="synthetic", source_file_path=str(tmp_path / "synthetic.pdf"), product_type="parse"
    )
    monkeypatch.setattr(
        "carp.providers.llm.render_pages",
        lambda path, dpi: iter([Image.new("RGB", (100, 100), "white") for _ in range(3)]),
    )
    return provider, inference


def _pipeline(provider):
    return PipelineSpec(
        pipeline_name="synthetic",
        provider_name="synthetic",
        product_type="parse",
        config=provider.base_config,
    )


def _response(provider, name, truncated=False):
    if isinstance(provider, OpenAIConfidenceProvider):
        payload = {
            "id": name,
            "status": "incomplete" if truncated else "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(_PAGE)}],
                }
            ],
        }
    else:
        payload = {
            "id": name,
            "type": "message",
            "stop_reason": "max_tokens" if truncated else "end_turn",
            "content": [{"type": "text", "text": json.dumps(_PAGE)}],
        }
    response = Mock(status_code=200, headers={"request-id": name})
    response.json.return_value = payload
    return response


def _source_run(provider, inference, monkeypatch):
    post = Mock(side_effect=[_response(provider, "original-1"), _response(provider, "original-2", True)])
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    with pytest.raises(ProviderPermanentError) as raised:
        provider.run_inference(_pipeline(provider), inference)
    assert post.call_count == 2
    return copy.deepcopy(raised.value.debug_payload)


@pytest.mark.parametrize("source_version", ["llm-self-report", "llm-self-report-2"])
def test_resume_reparses_original_response_and_keeps_actual_page_budget(setup, monkeypatch, source_version):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    assert saved["protocol"]["version"] == "llm-self-report"
    saved["protocol"]["version"] = source_version
    del saved["pages"][0]["request_config"]
    saved["pages"][0]["parsed"]["blocks"][0]["content"] = "Untrusted cached parsed value"
    original = copy.deepcopy(saved)
    resumed = type(provider)("synthetic", {"model": provider.model, "max_tokens": 65536, "page_workers": 2})
    resumed.resume_raw = resumed.validate_resume(saved)
    checkpoints = []
    resumed.on_page = lambda page: checkpoints.append(copy.deepcopy(page))
    post = Mock(side_effect=[_response(resumed, "new-2"), _response(resumed, "new-3")])
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    raw = resumed.run_inference(_pipeline(resumed), inference).raw_output
    assert post.call_count == 2
    assert [page["reused"] for page in raw["pages"]] == [True, False, False]
    assert raw["pages"][0]["parsed"]["blocks"][0]["content"] == "Example."
    assert raw["pages"][0]["reused_response_id"] == "original-1"
    assert raw["pages"][0]["resume_source"]["protocol_version"] == source_version
    assert raw["protocol"]["version"] == "llm-self-report"
    assert [page["request_config"]["max_tokens"] for page in raw["pages"]] == [32768, 65536, 65536]
    assert raw["config"]["max_tokens"] == 65536
    assert len([page for page in checkpoints if page.get("reused")]) == 1
    assert saved == original


@pytest.mark.parametrize("mismatch", ["model", "prompt", "schema_order", "transport", "dpi", "lower_budget"])
@pytest.mark.parametrize("source_version", ["llm-self-report", "llm-self-report-2"])
def test_incompatible_resume_fails_before_network_calls(setup, monkeypatch, mismatch, source_version):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    saved["protocol"]["version"] = source_version
    if mismatch == "model":
        saved["model"] = "different-model"
    elif mismatch == "prompt":
        saved["protocol"]["system_prompt"] += "Different prompt."
    elif mismatch == "schema_order":
        block = saved["protocol"]["json_schema"]["properties"]["blocks"]["items"]
        block["properties"] = dict(reversed(list(block["properties"].items())))
    elif mismatch == "transport":
        saved["transport"]["endpoint"] = "https://example.invalid"
    elif mismatch == "dpi":
        saved["config"]["dpi"] = 300
    elif mismatch == "lower_budget":
        saved["config"]["max_tokens"] = 65536
    provider.resume_raw = saved
    post = Mock()
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    with pytest.raises(ProviderConfigError):
        provider.run_inference(_pipeline(provider), inference)
    post.assert_not_called()


def test_changed_page_image_is_not_reused_or_silently_resubmitted(setup, monkeypatch):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    saved["pages"][0]["image"]["sha256"] = "different-image"
    provider.resume_raw = provider.validate_resume(saved)
    post = Mock()
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    with pytest.raises(ProviderPermanentError) as raised:
        provider.run_inference(_pipeline(provider), inference)
    assert raised.value.debug_payload["error_type"] == "ProviderConfigError"
    post.assert_not_called()


def test_truncated_response_cannot_be_reused_even_with_completed_saved_status(setup, monkeypatch):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    saved["pages"][1]["status"] = "completed"
    saved["pages"][1]["parsed"] = copy.deepcopy(_PAGE)
    provider.resume_raw = provider.validate_resume(saved)
    post = Mock(side_effect=[_response(provider, "new-2"), _response(provider, "new-3")])
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    raw = provider.run_inference(_pipeline(provider), inference).raw_output
    assert post.call_count == 2
    assert [page["reused"] for page in raw["pages"]] == [True, False, False]


@pytest.mark.parametrize("status", ["running", "submitted", None])
def test_nonterminal_resume_source_is_rejected(setup, monkeypatch, status):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    saved["status"] = status
    with pytest.raises(ProviderConfigError):
        provider.validate_resume(saved)


def test_prior_page_request_configuration_survives_another_resume(setup, monkeypatch):
    provider, inference = setup
    saved = _source_run(provider, inference, monkeypatch)
    saved["config"]["max_tokens"] = 65536
    resumed = type(provider)("synthetic", {"model": provider.model, "max_tokens": 65536})
    resumed.resume_raw = resumed.validate_resume(saved)
    post = Mock(side_effect=[_response(resumed, "new-2"), _response(resumed, "new-3")])
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    raw = resumed.run_inference(_pipeline(resumed), inference).raw_output
    assert raw["pages"][0]["request_config"]["max_tokens"] == 32768
    assert raw["config"]["max_tokens"] == 65536
