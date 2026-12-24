import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from parse_bench.schemas.pipeline_io import InferenceRequest

from carp.config import (
    MAX_OUTPUT_TOKENS,
    UPSTREAM_REVISION,
    adapter_for,
    pipeline_for,
    provider_for,
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_manifest(path: Path) -> list[dict]:
    rows, seen = [], set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        example_id = row.get("example_id", "")
        if (
            not isinstance(example_id, str)
            or any(part in {"", ".", ".."} for part in example_id.split("/"))
            or "\\" in example_id
            or any(ord(character) < 32 or ord(character) == 127 for character in example_id)
        ):
            raise ValueError(
                f"Manifest line {line_number}: example_id must contain safe relative path components."
            )
        if example_id in seen:
            raise ValueError(f"Duplicate example_id: {example_id}")
        source = (path.parent / row["file"]).resolve()
        if not source.is_file():
            raise ValueError(f"Manifest line {line_number}: input file is missing.")
        if source.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            raise ValueError(f"Manifest line {line_number}: unsupported input extension.")
        with source.open("rb") as document:
            digest = hashlib.file_digest(document, "sha256").hexdigest()
        rows.append({"example_id": example_id, "file": str(source), "sha256": digest})
        seen.add(example_id)
    if not rows:
        raise ValueError("Manifest contains no documents.")
    return rows


def export_confidence(pipeline_name: str, raw: dict, output: Path) -> dict:
    records = adapter_for(pipeline_name).extract_confidence(raw)
    summary = {}
    for record in records:
        group = summary.setdefault(record.signal, {"observations": 0, "numeric": 0, "missing_numeric": 0})
        group["observations"] += 1
        group["numeric" if record.value is not None else "missing_numeric"] += 1
    write_json(output, {"schema_version": 1, "records": [asdict(r) for r in records], "signals": summary})
    return summary


def _load_resume(pipeline_name: str, rows: list[dict], directory: Path, provider) -> tuple[dict, dict]:
    metadata_path = directory / "_run.json"
    metadata_bytes = metadata_path.read_bytes()
    metadata = json.loads(metadata_bytes)
    if not isinstance(metadata, dict):
        raise ValueError("Resume source run metadata must be an object.")
    old_pipeline = metadata.get("pipeline", {})
    if not isinstance(old_pipeline, dict) or old_pipeline.get("pipeline_name") != pipeline_name:
        raise ValueError("Resume source pipeline does not match the requested pipeline.")
    old_rows = metadata.get("documents")
    if not isinstance(old_rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("example_id"), str) for row in old_rows
    ):
        raise ValueError("Resume source has no valid document manifest.")
    old_by_id = {row.get("example_id"): row for row in old_rows}
    if len(old_by_id) != len(old_rows):
        raise ValueError("Resume source contains duplicate document identifiers.")

    summary_path = directory / "_collection_summary.json"
    terminal = set()
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if not isinstance(summary, dict) or not isinstance(summary.get("documents"), list):
            raise ValueError("Resume source collection summary is invalid.")
        terminal = {
            row.get("example_id")
            for row in summary.get("documents", [])
            if isinstance(row, dict)
            and isinstance(row.get("example_id"), str)
            and row.get("status") in {"completed", "failed"}
        }
    payloads, sources = {}, []
    for row in rows:
        example_id = row["example_id"]
        if old_by_id.get(example_id, {}).get("sha256") != row["sha256"]:
            raise ValueError("Resume document is absent from the source manifest or its SHA-256 differs.")
        if example_id not in terminal:
            failure_path = directory / f"{example_id}.failure.json"
            result_path = directory / f"{example_id}.result.json"
            if failure_path.is_file():
                failure = json.loads(failure_path.read_text())
                finished = failure.get("example_id") == example_id and failure.get("status") == "failed"
            elif result_path.is_file():
                result = json.loads(result_path.read_text())
                finished = (
                    result.get("request", {}).get("example_id") == example_id
                    and result.get("pipeline_name") == pipeline_name
                )
            else:
                finished = False
            if not finished:
                raise ValueError("Resume document has no terminal result, failure, or collection summary.")
        source = directory / f"{example_id}.raw.json"
        if not source.is_file():
            source = directory / f"{example_id}.debug.json"
        if not source.is_file():
            raise ValueError(
                "Resume document has no full raw/debug source; page checkpoints are insufficient."
            )
        source_bytes = source.read_bytes()
        saved = json.loads(source_bytes)
        if not isinstance(saved, dict):
            raise ValueError("Resume source raw payload must be an object.")
        raw = saved.get("raw_output", saved)
        if not isinstance(raw, dict):
            raise ValueError("Resume source raw output must be an object.")
        if "raw_output" in saved and (
            saved.get("request", {}).get("example_id") != example_id
            or saved.get("pipeline_name") != pipeline_name
        ):
            raise ValueError("Resume raw result does not match its document or pipeline.")
        if source.name.endswith(".raw.json") and raw.get("status") != "completed":
            raise ValueError("Resume .raw.json must contain a completed document response.")
        if raw.get("config") != old_pipeline.get("config"):
            raise ValueError("Resume raw configuration differs from its run metadata.")
        payloads[example_id] = provider.validate_resume(raw)
        sources.append(
            {
                "example_id": example_id,
                "input_sha256": row["sha256"],
                "source_file": source.relative_to(directory).as_posix(),
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            }
        )
    return payloads, {
        "directory": str(directory.resolve()),
        "run_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "documents": sources,
    }


def run_manifest(
    pipeline_name: str,
    manifest: Path,
    output: Path,
    workers: int = 1,
    *,
    resume_from: Path | None = None,
    max_output_tokens: int | None = None,
    request_timeout: int | None = None,
    budget=None,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    pipeline = pipeline_for(pipeline_name)
    if max_output_tokens is not None and (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or not 1 <= max_output_tokens <= MAX_OUTPUT_TOKENS
    ):
        raise ValueError(f"max_output_tokens must be an integer between 1 and {MAX_OUTPUT_TOKENS}.")
    if request_timeout is not None and (
        isinstance(request_timeout, bool)
        or not isinstance(request_timeout, int)
        or not 1 <= request_timeout <= 3600
    ):
        raise ValueError("request_timeout must be an integer between 1 and 3600 seconds.")
    rows = load_manifest(manifest)
    if max_output_tokens is not None:
        pipeline.config["max_tokens"] = max_output_tokens
    if request_timeout is not None:
        pipeline.config["timeout"] = request_timeout

    def make_provider():
        provider = provider_for(pipeline_name, config=pipeline.config)
        if pipeline.provider_name == "openrouter":
            if budget is None:
                raise ValueError("Run OpenRouter profiles with carp.openrouter300 and a shared budget.")
            provider.budget = budget
        return provider

    provider = make_provider()
    resume_payloads, resume_metadata = {}, None
    if resume_from is not None:
        resume_payloads, resume_metadata = _load_resume(pipeline_name, rows, resume_from, provider)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    metadata = {
        "schema_version": 1,
        "pipeline": pipeline.model_dump(mode="json"),
        "parsebench_revision": UPSTREAM_REVISION,
        "started_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "carp",
                "parse-bench",
                "pypdfium2",
                "Pillow",
                "requests",
            )
        },
        "workers": workers,
        "documents": rows,
    }
    if resume_metadata is not None:
        metadata["resume"] = resume_metadata
    write_json(output / "_run.json", metadata)

    def collect(row: dict) -> dict:
        example_id = row["example_id"]
        stage = "inference"
        try:
            provider = make_provider()
            if example_id in resume_payloads:
                provider.resume_raw = resume_payloads[example_id]
            if hasattr(provider, "on_page"):
                provider.on_page = lambda page: write_json(
                    output / f"{example_id}.pages" / f"{page['page_number']:04d}.json", page
                )
            request = InferenceRequest(
                example_id=example_id, source_file_path=row["file"], product_type="parse"
            )
            raw = provider.run_inference(pipeline, request)
            write_json(output / f"{example_id}.raw.json", raw.model_dump(mode="json"))
            stage = "confidence"
            export_confidence(pipeline_name, raw.raw_output, output / f"{example_id}.confidence.json")
            stage = "normalization"
            result = provider.normalize(raw)
            write_json(output / f"{example_id}.result.json", result.model_dump(mode="json"))
            stage = "element_export"
            elements = getattr(adapter_for(pipeline_name), "pulse_elements", None)
            if elements is not None:
                write_json(output / f"{example_id}.elements.json", elements(raw.raw_output))
            return {"example_id": example_id, "status": "completed"}
        except Exception as error:
            debug_payload = getattr(error, "debug_payload", None)
            if isinstance(debug_payload, dict):
                write_json(output / f"{example_id}.debug.json", debug_payload)
            status = {
                "example_id": example_id,
                "status": "failed",
                "stage": stage,
                "error_type": type(error).__name__,
            }
            write_json(output / f"{example_id}.failure.json", status)
            return status

    statuses = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(collect, row) for row in rows]
        for future in as_completed(futures):
            statuses.append(future.result())
    summary = {
        "completed": sum(row["status"] == "completed" for row in statuses),
        "failed": sum(row["status"] == "failed" for row in statuses),
        "finished_at": datetime.now(UTC).isoformat(),
        "documents": sorted(statuses, key=lambda row: row["example_id"]),
    }
    write_json(output / "_collection_summary.json", summary)
    return summary
