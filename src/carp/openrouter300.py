import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import requests

from carp.collect300 import REPOSITORY, snapshot_layout
from carp.config import MAX_OUTPUT_TOKENS, OPENROUTER, provider_for
from carp.openrouter_budget import CONTEXT, MAX_CEILING, SCALE, Budget, units
from carp.openrouter_pilot import planned_pipeline, verify_pilot
from carp.runner import load_manifest, run_manifest, write_json

PAIRED_MANIFEST = "7401d5c163df460203afc97482066c5f46f0a9e85570d35bd4a31254292c410a"
PAIRED_PILOT_ROWS = (237, 18, 246, 124, 121, 77, 162)
BASE = "https://openrouter.ai/api/v1/"


def credential():
    env = Path(".env")
    if not os.getenv("OPENROUTER_API_KEY") and env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
                break
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Missing OpenRouter credential.")
    if not all("!" <= char <= "~" for char in key):
        raise ValueError("Invalid OpenRouter credential.")
    return {"Authorization": "Bearer " + key}


def credits() -> dict:
    r = requests.get(BASE + "credits", headers=credential(), timeout=30, allow_redirects=False)
    r.raise_for_status()
    data = r.json(parse_float=Decimal)["data"]
    total, used = (Decimal(str(data[k])) for k in ("total_credits", "total_usage"))
    return {"at": datetime.now(UTC).isoformat(), "balance": str(total - used), "used": str(used)}


def check_limit(max_output_tokens: int):
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= MAX_OUTPUT_TOKENS:
        raise ValueError(f"Set --max-output-tokens between 1 and {MAX_OUTPUT_TOKENS}.")


def check_endpoint(route: dict, metadata: dict, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> None:
    check_limit(max_output_tokens)
    (endpoint,) = [e for e in metadata["endpoints"] if e["tag"] == route["tag"]]
    required = {"reasoning", "max_tokens", "response_format", "structured_outputs"}
    if "effort" in route["reasoning"]:
        required.add("reasoning_effort")
    if (
        metadata["id"] != route["model"]
        or "image" not in metadata["architecture"]["input_modalities"]
        or endpoint["provider_name"] != route["provider"]
        or endpoint["quantization"] != route["quantization"]
        or type(endpoint.get("max_completion_tokens")) is not int
        or endpoint["max_completion_tokens"] < max_output_tokens
        or endpoint["context_length"] != CONTEXT
        or not required.issubset(endpoint["supported_parameters"])
        or any(
            Decimal(endpoint["pricing"][k]) * 1_000_000 > Decimal(str(route[k]))
            for k in ("prompt", "completion")
        )
        or any(Decimal(str(endpoint["pricing"].get(k, 0))) for k in ("request", "image"))
    ):
        raise ValueError(f"Endpoint changed for {route['model']}. Inspect before submission.")


def pilot_ids(manifest: Path) -> list[str]:
    source = (manifest.parent / "snapshot" / "inputs.jsonl").read_bytes()
    revision = json.loads((manifest.parent / "_preparation.json").read_text())["commit"]
    if snapshot_layout(revision) != "paired":
        raise ValueError("Unrecognized benchmark revision.")
    if hashlib.sha256(source).hexdigest() != PAIRED_MANIFEST:
        raise ValueError("Unexpected published input manifest.")
    lines = source.splitlines()
    return [json.loads(lines[n - 1])["example_id"] for n in PAIRED_PILOT_ROWS]


def select(manifest: Path, phase: str) -> list[dict]:
    pilot = pilot_ids(manifest)
    prep = json.loads((manifest.parent / "_preparation.json").read_text())
    rows = load_manifest(manifest)
    source = (manifest.parent / "snapshot" / "inputs.jsonl").read_bytes()
    expected = {r["example_id"]: r["sha256"] for r in map(json.loads, source.splitlines())}
    if (
        prep["repository"] != REPOSITORY
        or prep["status"] != "completed"
        or len(rows) != 300
        or len(expected) != 300
        or {r["example_id"]: r["sha256"] for r in prep["documents"]} != expected
        or prep["pages"] != 644
        or hashlib.sha256(manifest.read_bytes()).hexdigest() != prep["manifest_sha256"]
        or {r["example_id"]: r["sha256"] for r in rows} != expected
        or not set(pilot).issubset(expected)
    ):
        raise ValueError("Frozen dataset verification failed.")
    ids = {"smoke": set(pilot[:1]), "pilot": set(pilot[1:]), "remainder": set(expected) - set(pilot)}
    return [r for r in rows if r["example_id"] in ids[phase]]


def projection(totals, balance, ceiling=100):
    models = {}
    paid = Decimal(0)
    projected = Decimal(0)
    for route in OPENROUTER.values():
        name = route["model"]
        row = totals[name]
        if (
            row["pages"] != 15
            or row["documents"] != len(PAIRED_PILOT_ROWS)
            or row["missing_pages"]
            or row["unknown_cost_pages"]
            or row["unfinished_documents"]
            or row["documents_with_export_issues"]
            or row["providers"] != {route["provider"]: 15}
            or row["completed_pages"] + row["truncated_pages"] != 15
        ):
            raise ValueError("Incomplete pilot or unknown billing. Check the phase summaries.")
        cost = Decimal(str(row["cost_usd"]))
        estimate = cost * 644 / 15
        models[name] = {
            "paid": float(cost),
            "per_page": float(cost / 15),
            "projected_644": float(estimate),
            "projected_remaining_629": float(estimate - cost),
            "truncated": row["truncated_pages"],
            "mean_prompt_tokens": row["prompt_tokens"] / 15,
            "mean_completion_tokens": row["completion_tokens"] / 15,
            "mean_reasoning_tokens": row["reasoning_tokens"] / 15,
        }
        paid += cost
        projected += estimate
    available = min(Decimal(str(balance)), Decimal(min(ceiling, MAX_CEILING)) - paid)
    return {
        "method": "Per-model mean cost over 15 pages times 644. Includes failures. Excludes any recovery.",
        "ceiling": min(ceiling, MAX_CEILING),
        "models": models,
        "paid": float(paid),
        "available": float(available),
        "projected_644": float(projected),
        "projected_remaining_629": float(projected - paid),
        "fits_first_pass": projected - paid <= available,
    }


def forecast(root: Path, manifest: Path, ceiling=100, max_output_tokens=MAX_OUTPUT_TOKENS):
    check_limit(max_output_tokens)
    phases = {phase: select(manifest, phase) for phase in ("smoke", "pilot")}
    credential()
    totals, cap, total = verify_pilot(root, phases, max_output_tokens)
    current = credits()
    report = projection(totals, current["balance"], ceiling)
    report["max_output_tokens"] = max_output_tokens
    if ceiling > 100:
        if units(ceiling) > units(MAX_CEILING) or units(current["balance"]) + total < units(ceiling):
            raise ValueError("Increased cap is not fully funded.")
        cap = units(ceiling)
    report["available"] = min(report["available"], (cap - total) / SCALE)
    report["fits_first_pass"] = report["projected_remaining_629"] <= report["available"]
    report["credits"] = current
    write_json(root / "pilot-forecast.json", report)
    return report


def collect(
    root: Path, manifest: Path, phase: str, workers: int, *, ceiling=100, max_output_tokens=MAX_OUTPUT_TOKENS
) -> int:
    check_limit(max_output_tokens)
    if phase not in {"smoke", "pilot", "remainder"}:
        raise ValueError("Unknown OpenRouter phase.")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    output = root / phase
    if output.exists():
        raise FileExistsError(output)
    if ceiling > 100 and phase != "remainder":
        raise ValueError("A revised ceiling applies only after pilot reconciliation.")
    if phase == "pilot":
        prior = {"smoke": select(manifest, "smoke")}
        credential()
        verify_pilot(root, prior, max_output_tokens)
    if phase == "remainder" and not forecast(root, manifest, ceiling, max_output_tokens)["fits_first_pass"]:
        raise ValueError("Full run exceeds remaining budget. See pilot-forecast.json.")
    rows = select(manifest, phase)
    before = credits()

    def verify(name):
        provider_for(name, config=planned_pipeline(name, max_output_tokens).config)
        route = OPENROUTER[name]
        r = requests.get(BASE + "models/" + route["model"] + "/endpoints", timeout=45)
        r.raise_for_status()
        metadata = r.json()["data"]
        check_endpoint(route, metadata, max_output_tokens)
        return metadata

    with ThreadPoolExecutor(max_workers=len(OPENROUTER)) as pool:
        endpoints = dict(zip(OPENROUTER, pool.map(verify, OPENROUTER), strict=True))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    budget = Budget(root / "budget.sqlite3", before["balance"], ceiling, reauthorize=ceiling > 100)
    output.mkdir(exist_ok=False, mode=0o700)
    write_json(output / "before.json", before)
    for name, metadata in endpoints.items():
        write_json(output / (name + ".endpoint.json"), metadata)
    write_json(output / "budget.json", {"ceiling_usd": ceiling, "balance": before["balance"]})
    selected = output / "inputs.jsonl"
    selected.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def submit(name):
        result = run_manifest(
            name, selected, output / name, workers=workers, budget=budget, max_output_tokens=max_output_tokens
        )
        print(name, result["completed"], "completed,", result["failed"], "failed", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=len(OPENROUTER)) as pool:
        results = dict(zip(OPENROUTER, pool.map(submit, OPENROUTER), strict=True))
    failed = any(result["failed"] for result in results.values())
    write_json(
        output / "_suite.json",
        {
            "dataset_commit": json.loads((manifest.parent / "_preparation.json").read_text())["commit"],
            "phase": phase,
            "max_output_tokens": max_output_tokens,
            "status": "partial" if failed else "completed",
            "runs": results,
        },
    )
    write_json(output / "after.json", credits())
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect CaRP-300 through OpenRouter with a shared budget.")
    parser.add_argument("phase", choices=["smoke", "pilot", "forecast", "remainder"])
    parser.add_argument("--manifest", type=Path, default=Path("data/carp300/inputs.jsonl"))
    parser.add_argument("--root", type=Path, default=Path("runs/openrouter-300"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=MAX_OUTPUT_TOKENS,
        help="Per-page limit including reasoning, from 1 to %(default)s (default: %(default)s).",
    )
    parser.add_argument(
        "--total-cap-usd",
        type=int,
        choices=(100, MAX_CEILING),
        default=100,
        help="Explicitly authorized benchmark total including pilot charges. Requires settled funding.",
    )
    args = parser.parse_args()
    if not 1 <= args.max_output_tokens <= MAX_OUTPUT_TOKENS:
        parser.error(f"--max-output-tokens must be between 1 and {MAX_OUTPUT_TOKENS}.")
    if args.phase == "forecast":
        report = forecast(args.root, args.manifest, args.total_cap_usd, args.max_output_tokens)
        fields = (
            "method",
            "max_output_tokens",
            "ceiling",
            "models",
            "paid",
            "projected_644",
            "projected_remaining_629",
            "fits_first_pass",
        )
        print(json.dumps({key: report[key] for key in fields}, indent=2))
        return 0
    return collect(
        args.root,
        args.manifest,
        args.phase,
        args.workers,
        ceiling=args.total_cap_usd,
        max_output_tokens=args.max_output_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
