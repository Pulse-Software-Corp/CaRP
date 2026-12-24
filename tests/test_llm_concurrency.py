import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from unittest.mock import Mock

import pytest
import requests
from parse_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from PIL import Image

from carp.providers.llm import AnthropicConfidenceProvider, OpenAIConfidenceProvider


@pytest.fixture(params=[OpenAIConfidenceProvider, AnthropicConfidenceProvider])
def setup(request, monkeypatch, tmp_path):
    cls = request.param
    monkeypatch.setenv(cls.api_key_env, "synthetic-key-for-unit-tests")
    provider = cls("synthetic", {"model": cls.model, "page_workers": 2})
    rendered, closed = [], threading.Event()

    def images(path, dpi):
        try:
            for number in range(1, 6):
                rendered.append(number)
                yield Image.new("RGB", (100 + number, 100), "white")
        finally:
            closed.set()

    monkeypatch.setattr("carp.providers.llm.render_pages", images)
    monkeypatch.setattr(provider, "_request", lambda encoded, width, height: {"page": width - 100})
    monkeypatch.setattr(provider, "_text", lambda body: '{"blocks": []}')
    pipeline = PipelineSpec(
        pipeline_name="synthetic",
        provider_name="synthetic",
        product_type="parse",
        config=provider.base_config,
    )
    inference = InferenceRequest(
        example_id="synthetic", source_file_path=str(tmp_path / "synthetic.pdf"), product_type="parse"
    )
    return provider, pipeline, inference, rendered, closed


def _response(number):
    response = Mock(status_code=200, headers={"request-id": f"synthetic-{number}"})
    response.json.return_value = {"synthetic_page": number}
    return response


def test_out_of_order_responses_remain_ordered_and_bounded(setup, monkeypatch):
    provider, pipeline, inference, rendered, closed = setup

    def check_initial_rendering():
        assert rendered == [1, 2]

    barrier = threading.Barrier(2, action=check_initial_rendering)
    second_completed = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    completed = []

    def callback(page):
        if page["status"] == "completed":
            with lock:
                completed.append(page["page_number"])
            if page["page_number"] == 2:
                second_completed.set()

    def post(url, **kwargs):
        number = kwargs["json"]["page"]
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            if number <= 2:
                barrier.wait(timeout=5)
            if number == 1:
                assert second_completed.wait(timeout=5)
            return _response(number)
        finally:
            with lock:
                state["active"] -= 1

    provider.on_page = callback
    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    raw = provider.run_inference(pipeline, inference).raw_output
    assert completed.index(2) < completed.index(1)
    assert state["peak"] == 2
    assert [page["page_number"] for page in raw["pages"]] == [1, 2, 3, 4, 5]
    assert [page["response"]["synthetic_page"] for page in raw["pages"]] == [1, 2, 3, 4, 5]
    assert all(page["status"] == "completed" for page in raw["pages"])
    assert raw["config"]["page_workers"] == 2
    assert closed.is_set()


def test_failure_waits_for_started_work_and_stops_new_submissions(setup, monkeypatch):
    provider, pipeline, inference, rendered, closed = setup
    barrier = threading.Barrier(2)
    failed, release_second = threading.Event(), threading.Event()

    def post(url, **kwargs):
        number = kwargs["json"]["page"]
        barrier.wait(timeout=5)
        if number == 1:
            failed.set()
            raise requests.Timeout("Synthetic ambiguous timeout")
        assert release_second.wait(timeout=5)
        return _response(number)

    monkeypatch.setattr("carp.providers.llm.requests.post", post)
    with ThreadPoolExecutor(max_workers=1) as executor:
        document = executor.submit(provider.run_inference, pipeline, inference)
        try:
            assert failed.wait(timeout=5)
            with pytest.raises(TimeoutError):
                document.result(timeout=0.05)
            assert rendered == [1, 2]
        finally:
            release_second.set()
        with pytest.raises(ProviderPermanentError) as raised:
            document.result(timeout=5)
    raw = raised.value.debug_payload
    assert raw["status"] == "failed"
    assert len(raw["pages"]) == 2
    assert raw["pages"][0]["error_type"] == "Timeout"
    assert raw["pages"][1]["response"] == {"synthetic_page": 2}
    assert raw["pages"][1]["status"] == "completed"
    assert closed.is_set()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, 33])
def test_invalid_page_concurrency_is_rejected(setup, workers):
    provider = setup[0]
    with pytest.raises(ProviderConfigError):
        type(provider)("synthetic", {"model": provider.model, "page_workers": workers})
