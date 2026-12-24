from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from carp.study.annotations import warn_visual_text


def _warn(element: dict, code: str, message: str) -> None:
    warnings = element.setdefault("conversion_warnings", [])
    if not any(warning["code"] == code for warning in warnings):
        warnings.append({"code": code, "message": message})


def _objects(value: Any, field: str) -> list[dict]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{field} must be a list of objects.")
    return value


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _page(value: Any) -> int | None:
    return int(value) if _finite(value) and value > 0 and value == int(value) else None


def provider_elements(provider: str, raw: dict) -> list[dict]:
    if provider != "pulse":
        raise ValueError(f"Unknown provider: {provider!r}.")
    if not isinstance(raw, dict):
        raise ValueError("A saved provider response must be an object.")
    body = raw.get("raw_output", raw)
    if not isinstance(body, dict):
        raise ValueError("raw_output must be a materialized object.")
    body = body.get("native_response", body)
    if not isinstance(body, dict):
        raise ValueError("Pulse response must contain an object.")
    result = []
    for index, source in enumerate(_objects(body.get("elements"), "elements")):
        element = deepcopy(source)
        element.update(source_path=f"/elements/{index}", source_item=deepcopy(source))
        kind, content = source.get("category"), source.get("content")
        if kind in {"Stamp", "Signature", "stamp", "signature"}:
            element["category"] = "Text" if isinstance(content, str) and content.strip() else "Figure"
        if element.get("category") == "Figure" and isinstance(content, str) and content.strip():
            warn_visual_text(element.setdefault("conversion_warnings", []))
        if _page(source.get("page")) is None:
            _warn(element, "page_unavailable", "The source does not identify a positive one-based page.")
        element["source_index"] = index
        result.append(element)
    return result
