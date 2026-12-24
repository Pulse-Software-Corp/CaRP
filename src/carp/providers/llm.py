import base64
import hashlib
import io
import json
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import requests
from parse_bench.inference.providers.base import Provider, ProviderConfigError, ProviderPermanentError
from parse_bench.schemas.parse_output import (
    LayoutItemIR,
    LayoutSegmentIR,
    PageIR,
    ParseLayoutPageIR,
    ParseOutput,
)
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from PIL import Image, ImageOps, ImageSequence

from carp.config import MAX_OUTPUT_TOKENS, REQUEST_TIMEOUT
from carp.providers.llm_contract import (
    INTERPRETATION_VERSION,
    PAGE_SCHEMA,
    SYSTEM_PROMPT,
    geometry_issues,
    normalized_bbox,
    protocol_metadata,
    validate_page,
    word_coverage_issues,
)
from carp.providers.llm_contract import (
    extract_confidence as extract_confidence,
)

_PDFIUM_LOCK = threading.Lock()
_PNG_LIMIT = 3_750_000


def pulse_elements(raw: dict[str, Any]) -> dict[str, list[dict]]:
    if raw.get("status") != "completed":
        raise ValueError("Cannot score an incomplete document as a complete parse.")
    elements = []
    for page in raw["pages"]:
        width, height = page["image"]["width"], page["image"]["height"]
        for index, block in enumerate(validate_page(page["parsed"], width, height)["blocks"]):
            box = normalized_bbox(block["bbox"], width, height)
            corners = (
                None if box is None else [box[0], box[1], box[2], box[1], box[2], box[3], box[0], box[3]]
            )
            elements.append(
                {
                    "id": f"page:{page['page_number']}:block:{index}",
                    "category": "Figure" if block["category"] == "Picture" else block["category"],
                    "content": block["content"],
                    "page": page["page_number"],
                    "bbox": corners,
                }
            )
    return {"elements": elements}


def render_pages(path: Path, dpi: int) -> Iterator[Image.Image]:
    if path.suffix.lower() == ".pdf":
        with _PDFIUM_LOCK:
            document = pdfium.PdfDocument(path)
            count = len(document)
        try:
            for number in range(count):
                with _PDFIUM_LOCK:
                    page = document[number]
                    try:
                        bitmap = page.render(scale=dpi / 72)
                        try:
                            image = bitmap.to_pil().copy()
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
                yield image
        finally:
            with _PDFIUM_LOCK:
                document.close()
    else:
        with Image.open(path) as source:
            for frame in ImageSequence.Iterator(source):
                yield ImageOps.exif_transpose(frame.copy())


def prepare_image(image: Image.Image, max_edge: int, *, optimize_oversized=False) -> tuple[str, dict]:
    original_size = image.size
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(background, image).convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    if optimize_oversized and len(data) > _PNG_LIMIT:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        data = buffer.getvalue()
    if len(data) > _PNG_LIMIT:
        raise ValueError("Rendered PNG exceeds the common provider image-size limit.")
    return base64.b64encode(data).decode("ascii"), {
        "width": image.width,
        "height": image.height,
        "source_width": original_size[0],
        "source_height": original_size[1],
        "mime_type": "image/png",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


class _LLMConfidenceProvider(Provider):
    model: str
    api_key_env: str
    endpoint: str
    transport_options: dict[str, Any]
    optimize_oversized = False
    collect_all_pages = False

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        if self.base_config.get("model") != self.model:
            raise ProviderConfigError(f"This provider requires model={self.model!r}.")
        self._api_key = os.environ.get(self.api_key_env)
        if not self._api_key:
            raise ProviderConfigError(f"{self.api_key_env} environment variable not set")
        self._dpi = self.base_config.get("dpi", 150)
        self._max_edge = self.base_config.get("max_image_edge", 1600)
        self._max_tokens = self.base_config.get("max_tokens", MAX_OUTPUT_TOKENS)
        self._timeout = self.base_config.get("timeout", REQUEST_TIMEOUT)
        self._page_workers = self.base_config.get("page_workers", 1)
        for name, value, lower, upper in (
            ("dpi", self._dpi, 72, 600),
            ("max_image_edge", self._max_edge, 28, 1900),
            ("max_tokens", self._max_tokens, 1, MAX_OUTPUT_TOKENS),
            ("timeout", self._timeout, 1, 3600),
            ("page_workers", self._page_workers, 1, 32),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
                raise ProviderConfigError(f"Invalid {name}.")
        self.on_page: Callable[[dict], None] | None = None
        self.resume_raw: dict | None = None

    def _resolved_config(self) -> dict:
        return {
            **self.base_config,
            "dpi": self._dpi,
            "max_image_edge": self._max_edge,
            "max_tokens": self._max_tokens,
            "timeout": self._timeout,
            "page_workers": self._page_workers,
        }

    def validate_resume(self, raw: dict) -> dict:
        if not isinstance(raw, dict) or raw.get("model") != self.model:
            raise ProviderConfigError("Resume source model does not match this provider.")
        if raw.get("status") not in {"completed", "failed"}:
            raise ProviderConfigError("Resume source must be a terminal completed or failed run.")
        expected_protocol = protocol_metadata()
        legacy_protocol = {**expected_protocol, "version": "llm-self-report-2"}
        if raw.get("protocol") not in (expected_protocol, legacy_protocol):
            raise ProviderConfigError("Resume source prompt or schema protocol does not match.")
        schema_json = json.dumps(raw["protocol"]["json_schema"], separators=(",", ":"))
        if hashlib.sha256(schema_json.encode()).hexdigest() != expected_protocol["schema_sha256"]:
            raise ProviderConfigError("Resume source schema property order does not match.")
        transport = {"endpoint": self.endpoint, **self.transport_options, "automatic_retries": 0}
        if raw.get("transport") != transport:
            raise ProviderConfigError("Resume source API or image transport configuration does not match.")
        previous = raw.get("config")
        if not isinstance(previous, dict):
            raise ProviderConfigError("Resume source is missing its request configuration.")
        old_budget = previous.get("max_tokens")
        if (
            isinstance(old_budget, bool)
            or not isinstance(old_budget, int)
            or not 1 <= old_budget <= self._max_tokens
        ):
            raise ProviderConfigError("Resume max_tokens must be at least the source run's token budget.")
        allowed_changes = {"max_tokens", "page_workers", "timeout"}
        if {key: value for key, value in previous.items() if key not in allowed_changes} != {
            key: value for key, value in self._resolved_config().items() if key not in allowed_changes
        }:
            raise ProviderConfigError("Resume inference configuration differs from the source run.")
        pages = raw.get("pages")
        if not isinstance(pages, list):
            raise ProviderConfigError("Resume source is missing its page records.")
        numbers = []
        for page in pages:
            number = page.get("page_number") if isinstance(page, dict) else None
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ProviderConfigError("Resume source has an invalid page number.")
            numbers.append(number)
        if len(numbers) != len(set(numbers)):
            raise ProviderConfigError("Resume source has duplicate page numbers.")
        return deepcopy(raw)

    def _reusable_page(self, saved: dict | None, image: dict, source: dict) -> dict | None:
        if (
            saved is None
            or saved.get("status") not in {"completed", "received"}
            or saved.get("http_status") != 200
        ):
            return None
        previous_image = saved.get("image")
        if not isinstance(previous_image, dict) or any(
            previous_image.get(key) != image[key] for key in ("sha256", "width", "height")
        ):
            raise ProviderConfigError("Resume source page does not match the rendered image.")
        try:
            parsed = validate_page(json.loads(self._text(saved["response"])), image["width"], image["height"])
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        page = deepcopy(saved)
        page["parsed"] = parsed
        page["status"] = "completed"
        page["interpretation_version"] = INTERPRETATION_VERSION
        if "error_type" in page:
            page["resume_source_error_type"] = page.pop("error_type")
        page["recovered_from_response"] = saved.get("status") != "completed"
        page["geometry_issues"] = geometry_issues(parsed, image["width"], image["height"])
        page["word_coverage_issues"] = word_coverage_issues(parsed)
        previous_config = saved.get("request_config")
        page["request_config"] = deepcopy(
            previous_config if isinstance(previous_config, dict) else source["config"]
        )
        page["reused"] = True
        page["reused_response_id"] = saved["response"].get("id") or saved.get("request_id")
        page["resume_source"] = {
            "model": source["model"],
            "status": source["status"],
            "protocol_version": source["protocol"]["version"],
            "page_status": saved.get("status"),
        }
        return page

    def _request(self, image: str, width: int, height: int) -> dict:
        raise NotImplementedError

    def _text(self, response: dict) -> str:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    def _post(self, body: dict) -> requests.Response:
        return requests.post(self.endpoint, headers=self._headers(), json=body, timeout=(15, self._timeout))

    def _parse_page(self, encoded: str, page: dict) -> None:
        image = page["image"]
        try:
            body = self._request(encoded, image["width"], image["height"])
            response = self._post(body)
            page["http_status"] = response.status_code
            page["rate_limits"] = {
                key.lower(): value
                for key, value in response.headers.items()
                if key.lower().startswith(("x-ratelimit-", "anthropic-ratelimit-"))
            }
            page["request_id"] = response.headers.get("request-id") or response.headers.get("x-request-id")
            try:
                page["response"] = response.json()
            except ValueError:
                page["response_text"] = response.text
            page["status"] = "received"
            if self.on_page:
                self.on_page(page)
            response.raise_for_status()
            text = self._text(page["response"])
            page["parsed"] = validate_page(json.loads(text), image["width"], image["height"])
            page["interpretation_version"] = INTERPRETATION_VERSION
            page["geometry_issues"] = geometry_issues(page["parsed"], image["width"], image["height"])
            page["word_coverage_issues"] = word_coverage_issues(page["parsed"])
            page["status"] = "completed"
            if self.on_page:
                self.on_page(page)
        except Exception as error:
            page["error_type"] = type(error).__name__
            raise

    def _collect_pages(self, path: Path, raw: dict, resume: dict | None = None) -> None:
        images = render_pages(path, self._dpi)
        pending: set[Future] = set()
        failures: list[Exception] = []
        saved_pages = {page["page_number"]: page for page in resume["pages"]} if resume else {}

        def consume(future: Future) -> None:
            try:
                future.result()
            except Exception as error:
                failures.append(error)

        with ThreadPoolExecutor(max_workers=self._page_workers) as executor:
            try:
                while not failures or self.collect_all_pages:
                    if len(pending) == self._page_workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            consume(future)
                        if failures and not self.collect_all_pages:
                            break
                    try:
                        source = next(images)
                    except StopIteration:
                        break
                    try:
                        encoded, image = prepare_image(
                            source, self._max_edge, optimize_oversized=self.optimize_oversized
                        )
                    finally:
                        source.close()
                    page_number = len(raw["pages"]) + 1
                    reused = (
                        self._reusable_page(saved_pages.get(page_number), image, resume) if resume else None
                    )
                    if reused is not None:
                        raw["pages"].append(reused)
                        if self.on_page:
                            self.on_page(reused)
                        continue
                    page = {
                        "page_number": page_number,
                        "image": image,
                        "status": "submitted",
                        "reused": False,
                        "request_config": self._resolved_config(),
                    }
                    raw["pages"].append(page)
                    pending.add(executor.submit(self._parse_page, encoded, page))
            except Exception as error:
                failures.append(error)
            finally:
                for future in as_completed(pending):
                    consume(future)
                close = getattr(images, "close", None)
                if close is not None:
                    close()
        if failures:
            raise failures[0]

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != "parse" or request.config_override or request.schema_override:
            raise ProviderConfigError("This parser supports parse requests without per-document overrides.")
        resume = self.validate_resume(self.resume_raw) if self.resume_raw is not None else None
        started = datetime.now(UTC)
        raw = {
            "model": self.model,
            "protocol": protocol_metadata(),
            "interpretation_version": INTERPRETATION_VERSION,
            "config": self._resolved_config(),
            "transport": {"endpoint": self.endpoint, **self.transport_options, "automatic_retries": 0},
            "pages": [],
            "status": "running",
        }
        if resume:
            raw["resume_source"] = {
                "model": resume["model"],
                "status": resume["status"],
                "config": deepcopy(resume["config"]),
            }
        try:
            self._collect_pages(Path(request.source_file_path), raw, resume)
            if not raw["pages"]:
                raise ValueError("Input has no pages.")
        except Exception as error:
            raw["status"] = "failed"
            raw["error_type"] = type(error).__name__
            raise ProviderPermanentError(
                "LLM parse failed; inspect retained page responses before resubmitting.",
                debug_payload=raw,
            ) from error
        raw["status"] = "completed"
        raw["num_pages"] = len(raw["pages"])
        completed = datetime.now(UTC)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type="parse",
            raw_output=raw,
            started_at=started,
            completed_at=completed,
            latency_in_ms=int((completed - started).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        raw = raw_result.raw_output
        if raw.get("status") != "completed":
            raise ValueError("Cannot normalize an incomplete document as a complete parse.")
        pages, layouts, grounded = [], [], []
        for page in raw["pages"]:
            width, height = page["image"]["width"], page["image"]["height"]
            parsed = validate_page(page["parsed"], width, height)
            markdown = "\n\n".join(block["content"] for block in parsed["blocks"])
            pages.append(PageIR(page_index=page["page_number"] - 1, markdown=markdown))
            items = []
            for block in parsed["blocks"]:
                bbox = normalized_bbox(block["bbox"], width, height)
                segment = (
                    None
                    if bbox is None
                    else LayoutSegmentIR(
                        x=bbox[0],
                        y=bbox[1],
                        w=bbox[2] - bbox[0],
                        h=bbox[3] - bbox[1],
                        label=block["category"],
                        confidence=None,
                    )
                )
                items.append(
                    LayoutItemIR(
                        type={"Table": "table", "Picture": "image"}.get(block["category"], "text"),
                        value=block["content"],
                        bbox=segment,
                        layout_segments=[segment] if segment else [],
                    )
                )
            layouts.append(
                ParseLayoutPageIR(
                    page_number=page["page_number"], width=width, height=height, md=markdown, items=items
                )
            )
            grounded.append(
                {
                    "page_number": page["page_number"],
                    "width": width,
                    "height": height,
                    "coordinate_system": "absolute_pixel_xyxy",
                    "blocks": parsed["blocks"],
                }
            )
        output = ParseOutput(
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=pages,
            layout_pages=layouts,
            grounded_pages=grounded,
            markdown="\n\n".join(page.markdown for page in pages),
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type="parse",
            raw_output=raw,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )


class OpenAIConfidenceProvider(_LLMConfidenceProvider):
    model = "gpt-6.2-sol"
    api_key_env = "OPENAI_API_KEY"
    endpoint = "https://api.openai.com/v1/responses"
    transport_options = {"image_detail": "original", "store": False, "format": "json_schema"}

    def _request(self, image: str, width: int, height: int) -> dict:
        return {
            "model": self.model,
            "store": False,
            "max_output_tokens": self._max_tokens,
            "reasoning": {"effort": self.base_config.get("reasoning_effort", "medium")},
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:image/png;base64,{image}",
                            "detail": "original",
                        },
                        {
                            "type": "input_text",
                            "text": f"Image dimensions: {width} x {height} pixels. Parse this page.",
                        },
                    ],
                },
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "document_page",
                    "strict": True,
                    "schema": PAGE_SCHEMA,
                }
            },
        }

    def _text(self, response: dict) -> str:
        if (
            response.get("status") != "completed"
            or response.get("error")
            or response.get("incomplete_details")
        ):
            raise ValueError("OpenAI response is incomplete or unsuccessful.")
        content = [
            part
            for item in response.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
        ]
        if any(part.get("type") == "refusal" for part in content):
            raise ValueError("OpenAI refused this page.")
        texts = [part["text"] for part in content if part.get("type") == "output_text"]
        if not texts:
            raise ValueError("OpenAI returned no output text.")
        return "".join(texts)


class AnthropicConfidenceProvider(_LLMConfidenceProvider):
    model = "claude-opus-5-5"
    api_key_env = "ANTHROPIC_API_KEY"
    endpoint = "https://api.anthropic.com/v1/messages"
    transport_options = {
        "anthropic_version": "2026-10-21",
        "oversized_image": "error",
        "format": "json_schema",
    }

    def _headers(self) -> dict[str, str]:
        return {**super()._headers(), "anthropic-version": "2026-10-21"}

    def _request(self, image: str, width: int, height: int) -> dict:
        return {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "system": SYSTEM_PROMPT,
            "output_config": {
                "effort": self.base_config.get("effort", "medium"),
                "format": {"type": "json_schema", "schema": PAGE_SCHEMA},
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": image},
                            "transformations": {"oversized_image": "error"},
                        },
                        {
                            "type": "text",
                            "text": f"Image dimensions: {width} x {height} pixels. Parse this page.",
                        },
                    ],
                }
            ],
        }

    def _text(self, response: dict) -> str:
        if response.get("stop_reason") != "end_turn" or response.get("type") == "error":
            raise ValueError("Claude response is incomplete or unsuccessful.")
        content = response.get("content", [])
        if any(part.get("type") == "refusal" for part in content):
            raise ValueError("Claude refused this page.")
        texts = [part["text"] for part in content if part.get("type") == "text"]
        if not texts:
            raise ValueError("Claude returned no output text.")
        return "".join(texts)


class _ChatConfidenceProvider(_LLMConfidenceProvider):
    format_type = "json_schema"
    transport_options = {"api": "chat_completions", "format": "json_schema"}

    def _request(self, image: str, width: int, height: int) -> dict:
        prompt = SYSTEM_PROMPT
        if self.format_type == "json_object":
            prompt += "\nRequired JSON schema: " + json.dumps(PAGE_SCHEMA, separators=(",", ":"))
        body = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "stream": False,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                        {
                            "type": "text",
                            "text": f"Image dimensions: {width} x {height} pixels. Parse this page.",
                        },
                    ],
                },
            ],
            "response_format": {"type": self.format_type},
        }
        if self.format_type == "json_schema":
            body["response_format"]["json_schema"] = {
                "name": "document_page",
                "strict": True,
                "schema": PAGE_SCHEMA,
            }
        for key in ("reasoning_effort", "thinking"):
            if key in self.base_config:
                body[key] = deepcopy(self.base_config[key])
        return body

    def _text(self, response: dict) -> str:
        if response.get("error"):
            raise ValueError("Chat provider returned an error.")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Expected exactly one completed chat choice.")
        choice = choices[0]
        message = choice.get("message", {})
        if choice.get("finish_reason") != "stop" or message.get("refusal") or message.get("tool_calls"):
            raise ValueError("Chat response is incomplete, refused, or contains tool calls.")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chat provider returned no final text.")
        return text


class DeepSeekConfidenceProvider(_ChatConfidenceProvider):
    model = "deepseek-flash"
    api_key_env = "DEEPSEEK_API_KEY"
    endpoint = "https://api.deepseek.com/chat/completions"
    format_type = "json_object"
    transport_options = {
        "api": "chat_completions",
        "format": "json_object",
        "schema_in_system_prompt": True,
    }


class KimiConfidenceProvider(_ChatConfidenceProvider):
    model = "kimi-k3.2-flash"
    api_key_env = "MOONSHOT_API_KEY"
    endpoint = "https://api.moonshot.ai/v1/chat/completions"


class KimiProConfidenceProvider(KimiConfidenceProvider):
    model = "kimi-k3.1-pro"


class NemotronConfidenceProvider(_ChatConfidenceProvider):
    model = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    api_key_env = "NVIDIA_API_KEY"
    endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"
