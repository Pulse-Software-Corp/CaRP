import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from carp.scoring.pulse.conversion.providers import provider_elements
from carp.study.annotations import annotation_elements

CONVERSION_VERSION = 1
SOURCE_FORMATS = ("annotations", "pulse")


def convert_file(
    source_format: str, source: Path, output: Path, *, page: int | None = None
) -> dict[str, Any]:
    if source_format not in SOURCE_FORMATS:
        raise ValueError(f"Unknown source format: {source_format}")
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("Converted output must be a new path")
    if page is not None and source_format != "annotations":
        raise ValueError("--page applies only to a single-page annotation")
    raw = source.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Conversion input must be a JSON object")
    elements = (
        annotation_elements(payload, page=1 if page is None else page)
        if source_format == "annotations"
        else provider_elements(source_format, payload)
    )
    warnings = [
        {"element_index": index, **warning}
        for index, element in enumerate(elements)
        for warning in element.get("conversion_warnings", [])
    ]
    conversion = {
        "version": CONVERSION_VERSION,
        "source_format": source_format,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "warnings": warnings,
    }
    serialized = (
        json.dumps(
            {"elements": elements, "conversion": conversion}, ensure_ascii=False, allow_nan=False, indent=2
        )
        + "\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {
        "source_format": source_format,
        "elements": len(elements),
        "warnings": dict(Counter(warning["code"] for warning in warnings)),
        "output": str(output),
    }
