import copy
import json
from unittest.mock import Mock

import pytest
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from PIL import Image

from carp.providers.llm import AnthropicConfidenceProvider, OpenAIConfidenceProvider
from carp.providers.llm_contract import (
    INTERPRETATION_VERSION,
    extract_confidence,
    validate_page,
    word_coverage_issues,
)


def _page(text):
    return {
        "blocks": [
            {
                "words": [{"text": text, "bbox": [10, 10, 90, 30], "confidence": 0.8}],
                "category": "Text",
                "content": "Synthetic content",
                "bbox": [10, 10, 90, 30],
                "confidence": 0.9,
            }
        ]
    }


@pytest.mark.parametrize(
    "text,granularity,signal,reason",
    [
        ("Example.", "word", "self_reported_word_exact", None),
        ("two words", "span", "self_reported_span_exact", "multi_word_span"),
        (" padded ", "span", "self_reported_span_exact", "multi_word_span"),
        ("line\nbreak", "span", "self_reported_span_exact", "multi_word_span"),
        ("", "invalid_word", "self_reported_invalid_word_entry", "invalid_word_entry"),
        (" \t\n", "invalid_word", "self_reported_invalid_word_entry", "invalid_word_entry"),
    ],
)
def test_word_granularity_failures_are_retained_without_splitting(text, granularity, signal, reason):
    page = _page(text)
    before = copy.deepcopy(page)
    assert validate_page(page, 100, 100) is page
    assert page == before
    expected = [{"path": "blocks/0/words/0", "reason": reason}] if reason else []
    assert word_coverage_issues(page) == expected
    records = extract_confidence(
        {
            "pages": [
                {
                    "page_number": 1,
                    "status": "completed",
                    "image": {"width": 100, "height": 100},
                    "parsed": page,
                }
            ]
        }
    )
    assert len(records) == 2
    assert records[0].granularity == "block" and records[0].value == 0.9
    assert records[1].granularity == granularity
    assert records[1].signal == signal
    assert records[1].text == text and records[1].value == 0.8
    assert records[1].bbox == [0.1, 0.1, 0.9, 0.3]


@pytest.mark.parametrize("text", [None, 123, True, ["example"]])
def test_non_string_word_text_is_still_rejected(text):
    with pytest.raises(ValueError, match="must be a string"):
        validate_page(_page(text), 100, 100)


@pytest.fixture(params=[OpenAIConfidenceProvider, AnthropicConfidenceProvider])
def saved_received(request, monkeypatch, tmp_path):
    cls = request.param
    monkeypatch.setenv(cls.api_key_env, "synthetic-key-for-unit-tests")
    provider = cls("synthetic", {"model": cls.model, "max_tokens": 65536})
    monkeypatch.setattr(
        "carp.providers.llm.render_pages",
        lambda path, dpi: iter([Image.new("RGB", (100, 100), "white")]),
    )
    if cls is OpenAIConfidenceProvider:
        body = {
            "id": "synthetic-response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(_page("two words"))}],
                }
            ],
        }
    else:
        body = {
            "id": "synthetic-response",
            "type": "message",
            "stop_reason": "end_turn",
            "content": [
                {"type": "text", "text": json.dumps(_page("two words"))},
            ],
        }
    response = Mock(status_code=200, headers={"request-id": "synthetic-response"})
    response.json.return_value = body
    monkeypatch.setattr("carp.providers.llm.requests.post", Mock(return_value=response))
    pipeline = PipelineSpec(
        pipeline_name="synthetic",
        provider_name="synthetic",
        product_type="parse",
        config=provider.base_config,
    )
    inference = InferenceRequest(
        example_id="synthetic", source_file_path=str(tmp_path / "synthetic.pdf"), product_type="parse"
    )
    saved = provider.run_inference(pipeline, inference).raw_output
    saved["status"] = "failed"
    saved["error_type"] = "ValueError"
    saved["pages"][0]["status"] = "received"
    saved["pages"][0]["error_type"] = "ValueError"
    del saved["pages"][0]["parsed"]
    return provider, pipeline, inference, saved


def test_recover_received_complete_response_without_network(saved_received, monkeypatch):
    provider, pipeline, inference, saved = saved_received
    original = copy.deepcopy(saved)
    provider.resume_raw = provider.validate_resume(saved)
    post = Mock(side_effect=AssertionError("Recovery must not submit a billable request"))
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    checkpoints = []
    provider.on_page = lambda page: checkpoints.append(copy.deepcopy(page))
    result = provider.run_inference(pipeline, inference)
    raw = result.raw_output
    post.assert_not_called()
    page = raw["pages"][0]
    assert raw["status"] == page["status"] == "completed"
    assert raw["interpretation_version"] == page["interpretation_version"] == INTERPRETATION_VERSION
    assert page["reused"] and page["recovered_from_response"]
    assert page["reused_response_id"] == "synthetic-response"
    assert page["resume_source_error_type"] == "ValueError" and "error_type" not in page
    assert page["response"] == saved["pages"][0]["response"]
    assert page["resume_source"]["page_status"] == "received"
    assert len(checkpoints) == 1 and checkpoints[0]["status"] == "completed"
    assert extract_confidence(raw)[1].granularity == "span"
    assert provider.normalize(result).output.markdown == "Synthetic content"
    assert saved == original


def test_http_error_body_cannot_be_recovered_as_success(saved_received):
    provider, _, _, saved = saved_received
    page = copy.deepcopy(saved["pages"][0])
    page["http_status"] = 500
    assert provider._reusable_page(page, page["image"], saved) is None


@pytest.mark.parametrize("reason", ["truncated", "refused"])
def test_incomplete_or_refused_received_response_is_never_recovered(saved_received, reason):
    provider, _, _, saved = saved_received
    page = copy.deepcopy(saved["pages"][0])
    if isinstance(provider, OpenAIConfidenceProvider):
        if reason == "truncated":
            page["response"]["status"] = "incomplete"
        else:
            page["response"]["output"][0]["content"] = [{"type": "refusal", "refusal": "Synthetic refusal"}]
    else:
        page["response"]["stop_reason"] = "max_tokens" if reason == "truncated" else "refusal"
    assert provider._reusable_page(page, page["image"], saved) is None
