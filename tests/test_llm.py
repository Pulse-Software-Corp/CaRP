import copy
import json
from unittest.mock import Mock

import pytest
import requests
from parse_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from PIL import Image

from carp.providers.llm import (
    AnthropicConfidenceProvider,
    OpenAIConfidenceProvider,
    extract_confidence,
    prepare_image,
    pulse_elements,
    render_pages,
)
from carp.providers.llm_contract import geometry_issues, validate_page


@pytest.fixture
def page():
    return {
        "blocks": [
            {
                "category": "Text",
                "content": "Synthetic **example.**",
                "bbox": [10, 10, 90, 30],
                "confidence": 0.93,
                "words": [
                    {"text": "Synthetic", "bbox": [10, 10, 50, 30], "confidence": 0.8},
                    {"text": "example.", "bbox": [50, 10, 90, 30], "confidence": None},
                ],
            }
        ]
    }


@pytest.fixture(params=[OpenAIConfidenceProvider, AnthropicConfidenceProvider])
def provider(request, monkeypatch):
    cls = request.param
    monkeypatch.setenv(cls.api_key_env, "synthetic-key-for-unit-tests")
    return cls("synthetic", {"model": cls.model, "max_tokens": 4096})


def response_for(provider, page, **overrides):
    if isinstance(provider, OpenAIConfidenceProvider):
        result = {
            "status": "completed",
            "model": provider.model,
            "usage": {"output_tokens": 12},
            "output": [
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": json.dumps(page)},
                    ],
                },
            ],
        }
    else:
        result = {
            "type": "message",
            "stop_reason": "end_turn",
            "model": provider.model,
            "usage": {"output_tokens": 12},
            "content": [
                {"type": "thinking", "thinking": "Synthetic thinking"},
                {"type": "text", "text": json.dumps(page)},
            ],
        }
    return result | overrides


def run(provider, tmp_path, monkeypatch, responses):
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (100, 100), "white").save(source)
    pipeline = PipelineSpec(
        pipeline_name="synthetic",
        provider_name="synthetic",
        product_type="parse",
        config=provider.base_config,
    )
    request = InferenceRequest(example_id="synthetic", source_file_path=str(source), product_type="parse")
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        response = Mock(status_code=200, headers={"x-request-id": "synthetic-request"})
        response.json.return_value = next(responses)
        return response

    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    return provider.run_inference(pipeline, request), calls


def test_roundtrip_preserves_confidence_and_raw(provider, page, tmp_path, monkeypatch):
    body = response_for(provider, page)
    saved = []
    provider.on_page = lambda item: saved.append(copy.deepcopy(item))
    raw, calls = run(provider, tmp_path, monkeypatch, iter([body]))
    assert raw.raw_output["pages"][0]["response"] == body
    assert [item["status"] for item in saved] == ["received", "completed"]
    assert raw.raw_output["protocol"]["confidence_origin"] == "model_self_reported"
    records = extract_confidence(raw.raw_output)
    assert [r.value for r in records] == [0.93, 0.8, None]
    assert [r.signal for r in records] == [
        "self_reported_block_content_quality",
        "self_reported_word_exact",
        "self_reported_word_exact",
    ]
    assert records[1].bbox == [0.1, 0.1, 0.5, 0.3]
    normalized = provider.normalize(raw)
    assert normalized.output.markdown == "Synthetic **example.**"
    assert normalized.output.layout_pages[0].items[0].type == "text"
    assert normalized.output.layout_pages[0].items[0].bbox.confidence is None
    assert normalized.output.grounded_pages[0]["blocks"] == page["blocks"]
    assert pulse_elements(raw.raw_output)["elements"][0]["bbox"] == [0.1, 0.1, 0.9, 0.1, 0.9, 0.3, 0.1, 0.3]
    assert len(calls) == 1
    serialized = json.dumps(calls[0][1]["json"])
    assert "logprobs" not in serialized
    assert "temperature" not in serialized
    assert "synthetic-key" not in json.dumps(raw.model_dump(mode="json"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("confidence", 1.01),
        ("confidence", float("nan")),
        ("confidence", True),
        ("bbox", [False, 0, 10, 10]),
    ],
)
def test_invalid_numeric_values_rejected(page, field, value):
    page["blocks"][0][field] = value
    with pytest.raises(ValueError):
        validate_page(page, 100, 100)


def test_blank_and_missing_geometry_are_retained(page):
    assert validate_page({"blocks": []}, 100, 100) == {"blocks": []}
    page["blocks"][0]["bbox"] = None
    page["blocks"][0]["confidence"] = None
    assert validate_page(page, 100, 100) is page


@pytest.mark.parametrize("box", [[0, 0, 101, 10], [0, 0, 10], [10, 0, 0, 10]])
def test_geometry_errors_preserve_text_and_confidence(provider, page, box, tmp_path, monkeypatch):
    page["blocks"][0]["bbox"] = box
    raw, _ = run(provider, tmp_path, monkeypatch, iter([response_for(provider, page)]))
    saved = raw.raw_output["pages"][0]
    assert saved["parsed"]["blocks"][0]["bbox"] == box
    assert saved["geometry_issues"] == geometry_issues(page, 100, 100)
    assert saved["geometry_issues"][0]["path"] == "blocks/0"
    assert extract_confidence(raw.raw_output)[0].value == 0.93
    assert extract_confidence(raw.raw_output)[0].bbox is None
    assert provider.normalize(raw).output.layout_pages[0].items[0].bbox is None
    assert pulse_elements(raw.raw_output)["elements"][0]["bbox"] is None


def test_incomplete_response_rejected_and_retained(provider, page, tmp_path, monkeypatch):
    override = (
        {"status": "incomplete"}
        if isinstance(provider, OpenAIConfidenceProvider)
        else {
            "stop_reason": "max_tokens",
        }
    )
    body = response_for(provider, page, **override)
    with pytest.raises(ProviderPermanentError) as raised:
        run(provider, tmp_path, monkeypatch, iter([body]))
    assert raised.value.debug_payload["status"] == "failed"
    assert raised.value.debug_payload["pages"][0]["response"] == body


def test_schema_failure_keeps_completed_prior_page(provider, page, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "carp.providers.llm.render_pages",
        lambda path, dpi: iter(
            [
                Image.new("RGB", (100, 100)),
                Image.new("RGB", (100, 100)),
            ]
        ),
    )
    invalid = copy.deepcopy(page)
    invalid["blocks"][0]["confidence"] = 1.2
    with pytest.raises(ProviderPermanentError) as raised:
        run(
            provider,
            tmp_path,
            monkeypatch,
            iter(
                [
                    response_for(provider, page),
                    response_for(provider, invalid),
                ]
            ),
        )
    retained = raised.value.debug_payload["pages"]
    assert len(retained) == 2 and retained[0]["status"] == "completed"
    assert retained[1]["status"] == "received"
    assert retained[1]["response"] == response_for(provider, invalid)


def test_refusal_is_not_a_parse(provider, page):
    if isinstance(provider, OpenAIConfidenceProvider):
        response = response_for(
            provider,
            page,
            output=[
                {
                    "type": "message",
                    "content": [
                        {"type": "refusal", "refusal": "Synthetic refusal"},
                    ],
                }
            ],
        )
    else:
        response = response_for(provider, page, stop_reason="refusal")
    with pytest.raises(ValueError):
        provider._text(response)


def test_model_cannot_be_silently_substituted(provider):
    with pytest.raises(ProviderConfigError):
        type(provider)("synthetic", {"model": "different-model"})


def test_image_frame_shared_and_alpha_composited():
    encoded, meta = prepare_image(Image.new("RGBA", (3200, 1600), (0, 0, 0, 0)), 1600)
    assert encoded and (meta["width"], meta["height"]) == (1600, 800)
    assert (meta["source_width"], meta["source_height"]) == (3200, 1600)
    assert prepare_image(Image.new("RGB", (3200, 1600), "white"), 1600)[0] == encoded


def test_multipage_images_keep_all_frames(tmp_path):
    path = tmp_path / "synthetic.tiff"
    Image.new("RGB", (10, 20), "white").save(
        path,
        save_all=True,
        append_images=[Image.new("RGB", (20, 10), "white")],
    )
    assert [image.size for image in render_pages(path, 150)] == [(10, 20), (20, 10)]


def test_pdf_renders_every_page_at_declared_dpi(tmp_path):
    path = tmp_path / "synthetic.pdf"
    Image.new("RGB", (72, 144), "white").save(
        path,
        save_all=True,
        append_images=[Image.new("RGB", (144, 72), "white")],
        resolution=72,
    )
    assert [image.size for image in render_pages(path, 150)] == [(150, 300), (300, 150)]


def test_network_failure_is_not_retried(provider, tmp_path, monkeypatch):
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (100, 100), "white").save(source)
    post = Mock(side_effect=requests.Timeout("Synthetic ambiguous timeout"))
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    pipeline = PipelineSpec(pipeline_name="synthetic", provider_name="synthetic", product_type="parse")
    request = InferenceRequest(example_id="synthetic", source_file_path=str(source), product_type="parse")
    with pytest.raises(ProviderPermanentError) as raised:
        provider.run_inference(pipeline, request)
    assert post.call_count == 1
    assert raised.value.debug_payload["pages"][0]["status"] == "submitted"
    assert raised.value.debug_payload["transport"]["automatic_retries"] == 0
