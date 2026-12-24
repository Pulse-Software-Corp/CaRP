import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pypdfium2 as pdfium
from parse_bench.schemas.pipeline_io import RawInferenceResult

from carp.config import OPENROUTER, pipeline_for, provider_for
from carp.openrouter_budget import units
from carp.providers.llm import pulse_elements
from carp.providers.llm_contract import extract_confidence, protocol_metadata, validate_page


def planned_pipeline(name, max_output_tokens):
    pipeline = pipeline_for(name)
    pipeline.config["max_tokens"] = max_output_tokens
    return pipeline


def _load(path):
    return json.loads(path.read_bytes())


def _document(run, row, state, provider, pipeline):
    key = row["example_id"]
    if state == "completed":
        result = RawInferenceResult.model_validate(_load(run / f"{key}.raw.json"))
        raw = result.raw_output
        if (
            result.request.example_id != key
            or result.pipeline_name != pipeline.pipeline_name
            or result.pipeline != pipeline
            or provider.normalize(result).output.model_dump(mode="json")
            != _load(run / f"{key}.result.json")["output"]
            or [asdict(record) for record in extract_confidence(raw)]
            != _load(run / f"{key}.confidence.json")["records"]
            or pulse_elements(raw) != _load(run / f"{key}.elements.json")
        ):
            raise ValueError(f"Pilot export mismatch for {key}.")
    elif state == "failed":
        raw = _load(run / f"{key}.debug.json")
    else:
        raise ValueError(f"Unfinished pilot document: {key}.")
    with pdfium.PdfDocument(row["file"]) as document:
        count = len(document)
    pages = raw["pages"]
    if (
        raw["status"] != state
        or raw["config"] != pipeline.config
        or raw["protocol"] != protocol_metadata()
        or [p["page_number"] for p in pages] != list(range(1, count + 1))
        or (state == "completed") != all(p["status"] == "completed" for p in pages)
    ):
        raise ValueError(f"Inconsistent pilot document: {key}.")
    provider.validate_resume(raw)
    return pages


def _receipt(provider, page, config, key, totals):
    response = page["response"]
    choice = response["choices"][0]
    finish = choice["finish_reason"]
    cost = response["usage"].get("cost")
    if (
        page["http_status"] != 200
        or page["request_config"] != config
        or page.get("reused")
        or response.get("error")
        or choice.get("error")
        or response.get("provider") != config["route"]["provider"]
        or response.get("model") not in (config["model"], config["route"]["canonical"])
        or type(cost) not in (int, float)
        or (page["status"], finish) not in {("completed", "stop"), ("received", "length")}
    ):
        raise ValueError(f"Missing or incompatible pilot receipt for {key}.")
    if finish == "stop":
        image = page["image"]
        parsed = validate_page(json.loads(provider._text(response)), image["width"], image["height"])
        if parsed != page["parsed"]:
            raise ValueError(f"Pilot parse differs from the response for {key}.")
    usage = response["usage"]
    totals["pages"] += 1
    totals["completed_pages" if finish == "stop" else "truncated_pages"] += 1
    totals["providers"][response["provider"]] += 1
    totals["cost_usd"] += Decimal(str(cost))
    totals["prompt_tokens"] += usage.get("prompt_tokens") or 0
    totals["completion_tokens"] += usage.get("completion_tokens") or 0
    totals["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return (
        page["reservation"],
        config["model"],
        key,
        page["page_number"],
        config["max_tokens"],
        units(cost),
        response.get("id"),
        finish,
        page["http_status"],
    )


def verify_pilot(root: Path, phases, max_output_tokens):
    receipts = []
    totals = {}
    for name, route in OPENROUTER.items():
        pipeline = planned_pipeline(name, max_output_tokens)
        provider = provider_for(name, config=pipeline.config)
        counts = dict(
            documents=0,
            pages=0,
            completed_pages=0,
            truncated_pages=0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            cost_usd=Decimal(0),
            providers=Counter(),
            missing_pages=0,
            unknown_cost_pages=0,
            unfinished_documents=0,
            documents_with_export_issues=0,
        )
        for phase, rows in phases.items():
            run = root / phase / name
            if not (run / "_collection_summary.json").is_file():
                raise ValueError(f"Complete the {phase} phase before continuing.")
            meta = _load(run / "_run.json")
            if meta["pipeline"] != pipeline.model_dump(mode="json") or "resume" in meta:
                raise ValueError("Pilot and planned pipelines differ.")
            expected = {r["example_id"]: r["sha256"] for r in rows}
            docs = meta["documents"]
            summary = _load(run / "_collection_summary.json")["documents"]
            states = {r["example_id"]: r["status"] for r in summary}
            if (
                len(docs) != len(expected)
                or len(summary) != len(expected)
                or states.keys() != expected.keys()
                or {r["example_id"]: r["sha256"] for r in docs} != expected
            ):
                raise ValueError("Unexpected pilot documents.")
            for row in rows:
                key = row["example_id"]
                counts["documents"] += 1
                for page in _document(run, row, states[key], provider, pipeline):
                    receipts.append(_receipt(provider, page, pipeline.config, key, counts))
        counts["cost_usd"] = float(counts["cost_usd"])
        totals[route["model"]] = counts
    uri = (root / "budget.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        calls = db.execute(
            "SELECT id, model, document, page, tokens, cost, generation, finish, status "
            "FROM calls ORDER BY id"
        ).fetchall()
        cap = db.execute("SELECT cap FROM limits WHERE id=1").fetchone()[0]
    expected_count = (15 if "pilot" in phases else 1) * len(OPENROUTER)
    if len(calls) != expected_count or sorted(receipts, key=lambda row: row[0]) != calls:
        raise ValueError("Outstanding reservations or inconsistent pilot charges.")
    return totals, cap, sum(row[5] for row in calls)
