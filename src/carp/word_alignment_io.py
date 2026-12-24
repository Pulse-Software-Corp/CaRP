import hashlib
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from carp.confidence_evaluation import LabeledConfidence, _InputValidator, _unique_object
from carp.local_word_alignment import (
    LOCAL_PROTOCOL,
    LOCATION_TARGET,
    TRANSCRIPT_TARGET,
    match_local_transcripts,
)
from carp.word_alignment import (
    ATTRIBUTION_PROTOCOL,
    ATTRIBUTION_TARGET,
    PARENT_POLICY,
    PROTOCOL,
    SOURCE_REVISION,
    TARGET,
    NativeWord,
    ReferenceRegion,
    SourceRegion,
    align_words,
)
from carp.word_location import ReferenceWord, match_word_locations

_REQUIRED = {"provider", "document_id", "signal", "cohort", "references", "words", "annotated_pages"}
_OPTIONAL = {"cluster_id", "strata", "score_semantics", "geometry_pages", "source_regions"}


def _policy(local: bool, check_attribution: bool) -> tuple[str, str]:
    if local and check_attribution:
        raise ValueError("Local alignment and attribution diagnostics require separate runs")
    if local:
        return LOCAL_PROTOCOL, TRANSCRIPT_TARGET
    if check_attribution:
        return ATTRIBUTION_PROTOCOL, ATTRIBUTION_TARGET
    return PROTOCOL, TARGET


def _context(document: dict, *, local: bool = False, check_attribution: bool = False) -> dict:
    _, target = _policy(local, check_attribution)
    if not isinstance(document, dict):
        raise ValueError("Each input line must be a document object")
    missing, extra = _REQUIRED - document.keys(), document.keys() - _REQUIRED - _OPTIONAL
    if local:
        extra -= {"reference_words"}
        if "reference_words" in document and not isinstance(document["reference_words"], list):
            raise ValueError("reference_words must be an explicit list of checked word anchors")
    if missing or extra:
        raise ValueError(f"Invalid document fields: missing={sorted(missing)}, unknown={sorted(extra)}")
    if not isinstance(document["references"], list) or not isinstance(document["words"], list):
        raise ValueError("references and words must be lists")
    if "source_regions" in document and not isinstance(document["source_regions"], list):
        raise ValueError("source_regions must be an explicit list of provider-owned regions")
    for name in ("annotated_pages", "geometry_pages"):
        if name in document and (
            not isinstance(document[name], list)
            or any(type(page) is not int or page < 1 for page in document[name])
        ):
            raise ValueError(f"{name} must be an explicit list of positive integer pages")
    common = {key: document[key] for key in ("provider", "document_id", "signal", "cohort")}
    common.update(
        target=target,
        target_kind="binary",
        granularity="word",
        score_semantics=document.get("score_semantics", "probability_correct"),
        cluster_id=document.get("cluster_id"),
        strata=document.get("strata", {}),
    )
    LabeledConfidence(**common, unit_id="metadata-validation", confidence=None, correctness=None)
    return common


def label_document(document: dict, *, local: bool = False, check_attribution: bool = False) -> dict:
    common = _context(document, local=local, check_attribution=check_attribution)
    references = [ReferenceRegion(**record) for record in document["references"]]
    words, confidence = [], {}
    for record in document["words"]:
        if not isinstance(record, dict) or "confidence" not in record:
            raise ValueError("Every word must explicitly provide confidence, including null when missing")
        native = {key: value for key, value in record.items() if key != "confidence"}
        word = NativeWord(**native)
        if word.unit_id in confidence:
            raise ValueError("Native word unit IDs must be unique within a document")
        validated = LabeledConfidence(
            **common, unit_id=word.unit_id, confidence=record["confidence"], correctness=None
        )
        confidence[word.unit_id] = validated.confidence
        words.append(word)
    options = dict(
        annotated_pages=document["annotated_pages"],
        geometry_pages=document.get("geometry_pages", []),
        source_regions=(
            [SourceRegion(**record) for record in document["source_regions"]]
            if "source_regions" in document
            else None
        ),
    )

    def metric_row(unit_id, correctness, target=common["target"], status="predicted"):
        return asdict(
            LabeledConfidence(
                **{**common, "target": target},
                unit_id=unit_id,
                confidence=confidence[unit_id],
                correctness=correctness,
                status=status,
            )
        )

    if local:
        transcript = match_local_transcripts(references, words, **options)
        location = match_word_locations(
            references,
            words,
            [ReferenceWord(**r) for r in document.get("reference_words", [])],
            **options,
        )
        return {
            "labels": [metric_row(m.unit_id, m.correctness, status=m.status) for m in transcript],
            "location_labels": [
                metric_row(w.unit_id, location[w.unit_id].correctness, LOCATION_TARGET) for w in words
            ],
            "alignment": {
                **(
                    {"parent_policy": PARENT_POLICY}
                    if any(r.text is not None for r in options["source_regions"] or ())
                    else {}
                ),
                "transcript": [
                    dict(page=w.page, **asdict(m)) for w, m in zip(words, transcript, strict=True)
                ],
                "at_box": {w.unit_id: dict(page=w.page, **asdict(location[w.unit_id])) for w in words},
            },
            "document": common,
        }
    result = align_words(references, words, check_attribution=check_attribution, **options)
    labels = [metric_row(m.unit_id, m.correctness, status=m.status) for m in result.labels]
    return {"labels": labels, "alignment": asdict(result), "document": common}


def _document_tasks(path: Path, *, local: bool, check_attribution: bool):
    seen = set()
    validator = _InputValidator()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                document = json.loads(line, object_pairs_hook=_unique_object)
                if not isinstance(document, dict):
                    raise ValueError("Each input line must be a document object")
                identity = tuple(document.get(key) for key in ("provider", "document_id", "signal"))
                if not all(isinstance(value, str) and value for value in identity):
                    raise ValueError("provider, document_id and signal must be nonempty strings")
                if identity in seen:
                    raise ValueError("Duplicate provider/document/signal input")
                seen.add(identity)
                validator.add(
                    LabeledConfidence(
                        **_context(document, local=local, check_attribution=check_attribution),
                        unit_id="metadata-validation",
                        confidence=None,
                        correctness=None,
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Line {line_number}: {error}") from error
            yield line_number, document, local, check_attribution


def _run_document(task):
    number, document, local, check_attribution = task
    try:
        return label_document(document, local=local, check_attribution=check_attribution)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Line {number}: {error}") from error


def _parallel_results(executor, tasks, workers):
    tasks = iter(tasks)
    pending = deque(executor.submit(_run_document, task) for task in islice(tasks, 2 * workers))
    while pending:
        yield pending.popleft().result()
        task = next(tasks, None)
        if task is not None:
            pending.append(executor.submit(_run_document, task))


def label_file(
    source: Path, output_dir: Path, *, workers: int = 1, local: bool = False, check_attribution: bool = False
) -> dict:
    protocol, target = _policy(local, check_attribution)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not source.is_file():
        raise ValueError("input must be a local JSONL file")
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    output_dir.mkdir(parents=True, exist_ok=False)
    counts = {"documents": 0, "predicted_units": 0, "labeled_units": 0, "scored_units": 0}
    if check_attribution:
        counts["ambiguous_attribution_tokens"] = 0
    used_source_text = False
    at_box_counts = {"predicted_units": 0, "labeled_units": 0, "scored_units": 0}
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        tasks = _document_tasks(source, local=local, check_attribution=check_attribution)
        results = _parallel_results(executor, tasks, workers) if executor else map(_run_document, tasks)
        with (
            (output_dir / "labels.partial").open("x", encoding="utf-8") as labels,
            (output_dir / "evidence.partial").open("x", encoding="utf-8") as evidence,
            (output_dir / "at-box.partial").open("x", encoding="utf-8") if local else nullcontext() as at_box,
        ):
            for result in results:
                alignment = result["alignment"]
                if check_attribution:
                    counts["ambiguous_attribution_tokens"] += alignment["accounting"][
                        "ambiguous_attribution_tokens"
                    ]
                used_source_text |= "parent_policy" in alignment or "source_text_units" in alignment.get(
                    "accounting", {}
                )
                streams = [(labels, result["labels"], counts)]
                if at_box is not None:
                    streams.append((at_box, result["location_labels"], at_box_counts))
                for stream, rows, tally in streams:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        tally["predicted_units"] += 1
                        tally["labeled_units"] += row["correctness"] is not None
                        tally["scored_units"] += (
                            row["correctness"] is not None and row["confidence"] is not None
                        )
                evidence.write(
                    json.dumps(
                        {"document": result["document"], **result["alignment"]},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
                counts["documents"] += 1
        if not counts["documents"]:
            raise ValueError("Input contains no documents")
        (output_dir / "labels.partial").rename(output_dir / "labels.jsonl")
        (output_dir / "evidence.partial").rename(output_dir / "evidence.jsonl")
        report = {
            "status": "complete",
            "protocol": protocol,
            "currency_policy": "florin_prefix_v1",
            **({"parent_policy": PARENT_POLICY} if used_source_text else {}),
            "target": target,
            "scorer_revision": SOURCE_REVISION,
            "input_sha256": source_hash,
            "workers": workers,
            "counts": counts,
            "provider_api_calls": 0,
        }
        if local:
            (output_dir / "at-box.partial").rename(output_dir / "at-box.jsonl")
            report["at_box"] = {"target": LOCATION_TARGET, "counts": at_box_counts}
        (output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return {**report, "output_dir": str(output_dir)}
    except BaseException:
        (output_dir / "incomplete.json").write_text(
            json.dumps({"status": "incomplete", "counts": counts}, indent=2) + "\n", encoding="utf-8"
        )
        raise
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
