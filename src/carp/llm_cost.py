import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

PRICE_DATE = "2026-11-20"
PRICING = {
    "gpt-6.2-sol": {
        "provider": "openai",
        "usd_per_million_tokens": {
            "uncached_input": 2,
            "cache_read": 0.1,
            "cache_write_30m": 2.5,
            "cache_write_12h": 5,
            "output": 10,
        },
        "long_context": {
            "input_threshold_exclusive": 272000,
            "input_multiplier": 2,
            "output_multiplier": 1.5,
        },
        "sources": [
            "https://developers.openai.com/api/docs/models/gpt-6.2-sol",
            "https://developers.openai.com/api/docs/pricing",
            "https://developers.openai.com/api/docs/guides/prompt-caching",
        ],
    },
    "claude-opus-5-5": {
        "provider": "anthropic",
        "usd_per_million_tokens": {
            "uncached_input": 4,
            "cache_read": 0.2,
            "cache_write_5m": 5,
            "cache_write_1h": 8,
            "output": 20,
        },
        "us_only_multiplier": 1.1,
        "batch_multiplier": 0.5,
        "sources": [
            "https://platform.claude.com/docs/en/about-claude/pricing",
            "https://platform.claude.com/docs/en/build-with-claude/batch-processing",
            "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
            "https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost",
        ],
    },
}


class _Unpriced(ValueError):
    pass


def _count(mapping: dict, key: str) -> int:
    if key not in mapping:
        raise _Unpriced(f"missing_usage_field:{key}")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _Unpriced(f"invalid_usage_field:{key}")
    return value


def _mapping(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise _Unpriced(f"missing_usage_field:{field}")
    return value


def _usage(model: str, usage: object) -> dict[str, int]:
    usage = _mapping(usage, "usage")
    supplied_input, output = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    if model == "gpt-6.2-sol":
        details = _mapping(usage.get("input_tokens_details"), "input_tokens_details")
        read, write = _count(details, "cached_tokens"), _count(details, "cache_write_tokens")
        lifetimes = details.get("cache_write_tokens_details")
        if lifetimes is None and write == 0:
            short = long = 0
        else:
            lifetimes = _mapping(lifetimes, "cache_write_tokens_details")
            short, long = _count(lifetimes, "ttl_30m_tokens"), _count(lifetimes, "ttl_12h_tokens")
        ordinary, total = supplied_input - read - write, supplied_input
        writes = {"cache_write_30m": short, "cache_write_12h": long}
        if "total_tokens" in usage and _count(usage, "total_tokens") != total + output:
            raise _Unpriced("inconsistent_total_tokens")
    else:
        read, write = _count(usage, "cache_read_input_tokens"), _count(usage, "cache_creation_input_tokens")
        lifetimes = usage.get("cache_creation")
        if lifetimes is None and write == 0:
            short = long = 0
        else:
            lifetimes = _mapping(lifetimes, "cache_creation")
            short = _count(lifetimes, "ephemeral_5m_input_tokens")
            long = _count(lifetimes, "ephemeral_1h_input_tokens")
        ordinary, total = supplied_input, supplied_input + read + write
        writes = {"cache_write_5m": short, "cache_write_1h": long}
    if ordinary < 0 or write != short + long:
        raise _Unpriced("inconsistent_cache_tokens")
    return {
        "input": total,
        "uncached_input": ordinary,
        "cache_read": read,
        "cache_write": write,
        **writes,
        "output": output,
    }


def _transport_kind(record: dict) -> str | None:
    transport = record["request_transport"]
    kind = transport.get("kind") if isinstance(transport, dict) else None
    return kind if isinstance(kind, str) else None


def _price(model: str, tokens: dict, record: dict) -> tuple[Decimal, list[str]]:
    assumptions = []
    tier = record["service_tier"]
    transport = _transport_kind(record)
    claude_batch = model == "claude-opus-5-5" and transport == "anthropic_message_batch"
    if tier is None:
        assumptions.append("Absent service_tier treated as the runner's standard tier.")
    if tier not in (None, "default", "standard") and not (tier == "batch" and claude_batch):
        raise _Unpriced(f"unsupported_service_tier:{tier}")
    if transport not in ("synchronous", "anthropic_message_batch"):
        raise _Unpriced("unsupported_request_transport")
    if transport == "anthropic_message_batch" and model != "claude-opus-5-5":
        raise _Unpriced("unsupported_request_transport_for_model")
    input_multiplier, output_multiplier = Decimal(1), Decimal(1)
    if model == "gpt-6.2-sol" and tokens["input"] > 272000:
        input_multiplier, output_multiplier = Decimal(2), Decimal("1.5")
    if model == "claude-opus-5-5":
        if record["speed"] not in (None, "standard"):
            raise _Unpriced(f"unsupported_speed:{record['speed']}")
        geo = record["inference_geo"]
        if geo is None:
            assumptions.append("Absent inference_geo treated as the runner's global default.")
        if geo not in (None, "global", "us"):
            raise _Unpriced(f"unsupported_inference_geo:{geo}")
        if geo == "us":
            input_multiplier = output_multiplier = Decimal("1.1")
        if transport == "anthropic_message_batch":
            discount = Decimal(str(PRICING[model]["batch_multiplier"]))
            input_multiplier *= discount
            output_multiplier *= discount
    amount = Decimal(0)
    for field, rate in PRICING[model]["usd_per_million_tokens"].items():
        multiplier = output_multiplier if field == "output" else input_multiplier
        amount += Decimal(tokens[field]) * Decimal(str(rate)) * multiplier
    return amount / Decimal(1_000_000), assumptions


def _canonical_files(run_paths: Iterable[Path]) -> list[Path]:
    candidates: set[Path] = set()
    for directory in run_paths:
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise ValueError(f"Run directory does not exist: {directory}")
        for pattern in ("*.raw.json", "*.debug.json"):
            for path in directory.rglob(pattern):
                candidates.add(path.resolve())
    return sorted(
        path
        for path in candidates
        if not path.name.endswith(".debug.json")
        or path.with_name(path.name.removesuffix(".debug.json") + ".raw.json") not in candidates
    )


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _observations(files: list[Path]) -> tuple[list[dict], list[dict]]:
    records, problems = [], []
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw = raw.get("raw_output", raw)
            if not isinstance(raw, dict) or not isinstance(raw.get("pages"), list):
                raise ValueError
        except (OSError, ValueError):
            problems.append({"source": str(path), "problem": "unreadable_or_invalid_raw_record"})
            continue
        for index, page in enumerate(raw["pages"]):
            source = {"file": str(path), "page_index": index}
            if not isinstance(page, dict):
                problems.append({"source": source, "problem": "invalid_page_record"})
                continue
            response = page.get("response")
            response = response if isinstance(response, dict) else {}
            usage = response.get("usage")
            usage = usage if isinstance(usage, dict) else None
            model = raw.get("model")
            records.append(
                {
                    "model": model if isinstance(model, str) else "unknown",
                    "response_model": response.get("model"),
                    "response_id": _identifier(response.get("id")),
                    "request_id": _identifier(page.get("request_id")),
                    "usage": usage,
                    "service_tier": response.get("service_tier", (usage or {}).get("service_tier")),
                    "speed": (usage or {}).get("speed"),
                    "inference_geo": (usage or {}).get("inference_geo"),
                    "request_transport": page.get("request_transport", {"kind": "synchronous"}),
                    "response_status": response.get("status") or response.get("stop_reason"),
                    "has_response": bool(response),
                    "source": {
                        **source,
                        "page_number": page.get("page_number"),
                        "reused": page.get("reused", False),
                    },
                }
            )
    return records, problems


def _groups(records: list[dict]) -> list[list[dict]]:
    parents = list(range(len(records)))
    aliases: dict[tuple, int] = {}

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, record in enumerate(records):
        for field in ("response_id", "request_id"):
            if record[field]:
                key = (record["model"], field, record[field])
                if key in aliases:
                    parents[find(index)] = find(aliases[key])
                else:
                    aliases[key] = index
    grouped: dict[int, list[dict]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[find(index)].append(record)
    return list(grouped.values())


def _summarize_group(group: list[dict]) -> dict:
    model = group[0]["model"]
    response_ids = sorted({r["response_id"] for r in group if r["response_id"]})
    request_ids = sorted({r["request_id"] for r in group if r["request_id"]})
    result = {
        "model": model,
        "provider": PRICING.get(model, {}).get("provider", "unknown"),
        "response_id": response_ids[0] if response_ids else None,
        "request_ids": request_ids,
        "sources": [record["source"] for record in group],
        "response_statuses": sorted(
            {r["response_status"] for r in group if isinstance(r["response_status"], str)}
        ),
        "billing_metadata": [
            {
                field: record[field]
                for field in ("service_tier", "speed", "inference_geo", "request_transport")
            }
            for record in group
        ],
        "tokens": None,
        "estimated_usd": None,
        "problems": [],
        "assumptions": [],
    }
    problems = result["problems"]
    if not response_ids and not request_ids:
        problems.append("missing_response_and_request_id")
    if len(response_ids) > 1:
        problems.append("conflicting_response_ids")
    if model not in PRICING:
        problems.append("unsupported_model")
    if any(r["response_model"] not in (None, model) for r in group):
        problems.append("response_model_mismatch")
    if len({_transport_kind(r) for r in group}) > 1:
        problems.append("conflicting_request_transport")
    available = [r for r in group if r["usage"] is not None]
    if not available:
        problems.append("missing_usage")
    if not any(r["has_response"] for r in group):
        problems.append("no_response_billing_unknown")
    if model not in PRICING or not available:
        return result
    accounting = []
    for record in available:
        try:
            tokens = _usage(model, record["usage"])
        except _Unpriced as error:
            problems.append(str(error))
            continue
        accounting.append((tokens, record))
    if accounting:
        result["tokens"] = accounting[0][0]
        signatures = {
            json.dumps([tokens, r["service_tier"], r["speed"], r["inference_geo"]], sort_keys=True)
            for tokens, r in accounting
        }
        if len(signatures) > 1:
            problems.append("conflicting_usage_or_billing_metadata")
            result["tokens"] = None
    if "conflicting_response_ids" in problems or "response_model_mismatch" in problems:
        result["tokens"] = None
    if problems or not accounting:
        result["problems"] = sorted(set(problems))
        return result
    try:
        amount, assumptions = _price(model, *accounting[0])
        result["estimated_usd"] = float(amount)
        result["assumptions"] = assumptions
    except _Unpriced as error:
        problems.append(str(error))
    return result


def estimate_cost(run_paths: Iterable[Path]) -> dict:
    paths = [Path(path).resolve() for path in run_paths]
    files = _canonical_files(paths)
    records, source_problems = _observations(files)
    if not files:
        source_problems.append({"problem": "no_canonical_raw_or_debug_files"})
    responses = [_summarize_group(group) for group in _groups(records)]
    models = {}
    for model in sorted({record["model"] for record in responses}):
        selected = [record for record in responses if record["model"] == model]
        token_totals: dict[str, int] = defaultdict(int)
        for record in selected:
            if record["tokens"] and (record["response_id"] or record["request_ids"]):
                for name, count in record["tokens"].items():
                    token_totals[name] += count
        models[model] = {
            "tokens": dict(token_totals),
            "estimated_usd": float(
                sum(
                    (Decimal(str(r["estimated_usd"])) for r in selected if r["estimated_usd"] is not None),
                    Decimal(0),
                )
            ),
            "unique_charged_responses": sum(r["estimated_usd"] is not None for r in selected),
            "unpriced_records": sum(r["estimated_usd"] is None for r in selected),
            "usage_missing": sum(
                any(p == "missing_usage" or p.startswith("missing_usage_field:") for p in r["problems"])
                for r in selected
            ),
            "ambiguous_records": sum(
                any(
                    p in {"missing_response_and_request_id", "no_response_billing_unknown"}
                    or p.startswith("conflicting_")
                    for p in r["problems"]
                )
                for r in selected
            ),
        }
    return {
        "schema_version": 1,
        "price_date": PRICE_DATE,
        "currency": "USD",
        "description": (
            "List-price estimate from recorded usage, including documented batch rates; "
            "excludes negotiated discounts, credits, and taxes."
        ),
        "complete": not source_problems and all(r["estimated_usd"] is not None for r in responses),
        "estimated_usd": float(sum((Decimal(str(m["estimated_usd"])) for m in models.values()), Decimal(0))),
        "models": models,
        "run_paths": [str(path) for path in paths],
        "canonical_files": len(files),
        "page_records": len(records),
        "duplicate_records_removed": len(records) - len(responses),
        "source_problems": source_problems,
        "pricing": deepcopy(PRICING),
        "accounting": [
            "Only supplied directories are included; include original runs, pilots, and retries for totals.",
            "Prefer .raw.json over same-document .debug.json; exclude results and page checkpoints.",
            "Deduplicate response IDs, falling back to request IDs, within each provider/model.",
            "Failed or truncated responses with usage are priced; reused responses are charged once.",
            "Unpriced records are excluded from the subtotal, never assumed free; complete=false marks gaps.",
            "Output usage already includes reasoning/thinking; images are included in input usage.",
            "OpenAI input includes cache reads/writes; Claude input excludes both. Cache write totals and "
            "lifetime breakdowns are not additive. Long-context rates apply to the whole request.",
            "Missing tier/geo uses this runner's standard/global defaults; other paid tiers remain unpriced.",
            "Claude batch rates require per-page anthropic_message_batch transport. Missing page transport "
            "means synchronous; run-wide transport is never inherited by reused pages.",
            "Token totals include identifiable valid usage even if a billing tier cannot be priced.",
            "unique_charged_responses counts responses priced from usage, not invoice-confirmed charges.",
        ],
        "responses": responses,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Offline list-price estimates from retained LLM responses, including failed attempts."
    )
    parser.add_argument(
        "--run", action="append", type=Path, required=True, help="Run directory; repeat as needed"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    arguments = parser.parse_args(argv)
    if arguments.output.exists():
        parser.error("Output already exists; choose a new report path.")
    try:
        report = estimate_cost(arguments.run)
        with arguments.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    qualifier = "complete" if report["complete"] else "incomplete subtotal"
    print(f"${report['estimated_usd']:.6f} USD ({qualifier}); saved {arguments.output}")


if __name__ == "__main__":
    main()
