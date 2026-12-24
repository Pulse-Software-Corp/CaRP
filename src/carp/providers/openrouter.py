from copy import deepcopy

import requests
from parse_bench.inference.providers.base import ProviderConfigError

from carp.config import OPENROUTER
from carp.providers.llm import _ChatConfidenceProvider
from carp.providers.llm import pulse_elements as pulse_elements
from carp.providers.llm_contract import extract_confidence as extract_confidence


class OpenRouterProvider(_ChatConfidenceProvider):
    api_key_env = "OPENROUTER_API_KEY"
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    budget = None
    optimize_oversized = True
    collect_all_pages = True

    def __init__(self, provider_name, base_config=None):
        self.route = deepcopy((base_config or {}).get("route"))
        if self.route not in OPENROUTER.values():
            raise ProviderConfigError("Unknown or modified OpenRouter route.")
        self.model = self.route["model"]
        super().__init__(provider_name, base_config)
        tag = self.route["tag"]
        self.routing = {
            "order": [tag],
            "only": [tag],
            "allow_fallbacks": False,
            "require_parameters": True,
            "quantizations": [self.route["quantization"]],
            "data_collection": "deny",
            "max_price": {
                "prompt": self.route["prompt"],
                "completion": self.route["completion"],
                "request": 0,
                "image": 0,
            },
        }
        self.transport_options = {
            **super().transport_options,
            "provider": self.routing,
            "service_tier": "default",
            "reasoning": self.route["reasoning"],
            "allow_redirects": False,
        }

    def _request(self, image: str, width: int, height: int) -> dict:
        body = super()._request(image, width, height)
        return {
            **body,
            "provider": deepcopy(self.routing),
            "service_tier": "default",
            "reasoning": deepcopy(self.route["reasoning"]),
        }

    def run_inference(self, pipeline, request):
        self.example_id = request.example_id
        return super().run_inference(pipeline, request)

    def _post(self, body):
        return requests.post(
            self.endpoint,
            headers=self._headers(),
            json=body,
            timeout=(15, self._timeout),
            allow_redirects=False,
        )

    def _parse_page(self, encoded: str, page: dict) -> None:
        if self.budget is None:
            raise ProviderConfigError("Missing OpenRouter budget.")
        try:
            ticket = self.budget.reserve(self.route, self.example_id, page["page_number"], self._max_tokens)
        except Exception as error:
            page.update(status="blocked", error_type=type(error).__name__)
            if self.on_page:
                self.on_page(page)
            raise
        page["reservation"] = ticket
        try:
            super()._parse_page(encoded, page)
        except requests.RequestException as error:
            causes = []
            cause = error
            while cause and len(causes) < 6:
                causes.append(type(cause).__name__)
                cause = cause.__cause__ or cause.__context__
            page["transport_exceptions"] = causes
            if self.on_page:
                self.on_page(page)
            raise
        finally:
            self.budget.finish(ticket, page)

    def _text(self, response: dict) -> str:
        if response.get("provider") != self.route["provider"] or response.get("model") not in (
            self.model,
            self.route["canonical"],
        ):
            raise ValueError("Unexpected OpenRouter model or provider.")
        text = super()._text(response)
        if response["choices"][0].get("error"):
            raise ValueError("OpenRouter choice error.")
        return text
