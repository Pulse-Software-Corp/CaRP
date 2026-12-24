import json
from copy import deepcopy

import pytest

from carp.llm_cost import estimate_cost, main


def openai_usage(*, input_tokens=1000, output_tokens=100):
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": 200,
            "cache_write_tokens": 300,
            "cache_write_tokens_details": {"ttl_30m_tokens": 100, "ttl_12h_tokens": 200},
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 40},
        "total_tokens": input_tokens + output_tokens,
    }


def claude_usage():
    return {
        "input_tokens": 500,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 300,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
        "output_tokens": 100,
        "output_tokens_details": {"thinking_tokens": 40},
        "service_tier": "standard",
        "inference_geo": "global",
        "speed": "standard",
    }


def page(model="gpt-6.2-sol", identity="response-a", *, usage=None):
    if usage is None:
        usage = openai_usage() if model == "gpt-6.2-sol" else claude_usage()
    return {
        "page_number": 1,
        "status": "completed",
        "request_id": "request-" + identity,
        "response": {"id": identity, "model": model, "service_tier": "default", "usage": usage},
    }


def save(
    directory,
    name="example.raw.json",
    *,
    pages=None,
    model="gpt-6.2-sol",
    wrapped=True,
    request_transport=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    raw = {"model": model, "pages": [page(model)] if pages is None else pages, "status": "completed"}
    if request_transport is not None:
        raw["request_transport"] = request_transport
    path = directory / name
    path.write_text(json.dumps({"raw_output": raw} if wrapped else raw))
    return path


def test_openai_cache_lifetimes_and_reasoning_counted_once(tmp_path):
    save(tmp_path)
    report = estimate_cost([tmp_path])
    assert report["estimated_usd"] == pytest.approx(0.00327)
    assert report["complete"] is True
    assert report["models"]["gpt-6.2-sol"]["tokens"] == {
        "input": 1000,
        "uncached_input": 500,
        "cache_read": 200,
        "cache_write": 300,
        "cache_write_30m": 100,
        "cache_write_12h": 200,
        "output": 100,
    }


@pytest.mark.parametrize("parent_name", ["checkpoints", "example.pages"])
def test_valid_run_under_checkpoint_named_parent_is_included(tmp_path, parent_name):
    run = tmp_path / parent_name / "run"
    save(run)
    report = estimate_cost([run])
    assert report["complete"] is True
    assert report["canonical_files"] == 1
    assert report["estimated_usd"] == pytest.approx(0.00327)


@pytest.mark.parametrize("input_tokens,multiplier,output_rate", [(272000, 1, 10), (272001, 2, 15)])
def test_openai_long_context_applies_to_entire_request(tmp_path, input_tokens, multiplier, output_rate):
    save(tmp_path, pages=[page(usage=openai_usage(input_tokens=input_tokens))])
    expected = ((2 * (input_tokens - 500) + 20 + 250 + 1000) * multiplier + 100 * output_rate) / 1e6
    assert estimate_cost([tmp_path])["estimated_usd"] == pytest.approx(expected)


@pytest.mark.parametrize("geo,multiplier", [("global", 1), ("us", 1.1)])
def test_claude_exclusive_cache_counts_and_geo(tmp_path, geo, multiplier):
    usage = claude_usage()
    usage["inference_geo"] = geo
    item = page("claude-opus-5-5", usage=usage)
    del item["response"]["service_tier"]
    save(tmp_path, model="claude-opus-5-5", pages=[item])
    report = estimate_cost([tmp_path])
    assert report["estimated_usd"] == pytest.approx(0.00614 * multiplier)
    assert report["models"]["claude-opus-5-5"]["tokens"]["input"] == 1000
    assert report["complete"] is True


def batch_transport():
    return {
        "kind": "anthropic_message_batch",
        "batch_id": "batch-example",
        "endpoint": "https://api.anthropic.com/v1/messages/batches",
        "beta": "output-300k-2026-03-24",
    }


@pytest.mark.parametrize("explicit_reused_transport", [False, True])
def test_mixed_batch_and_reused_sync_responses_are_priced_once(tmp_path, explicit_reused_transport):
    original, recovery = tmp_path / "original", tmp_path / "recovery"
    reused = page("claude-opus-5-5", identity="reused-response")
    reused["page_number"] = 2
    save(original, model="claude-opus-5-5", pages=[reused])
    reused = deepcopy(reused)
    reused["reused"] = True
    if explicit_reused_transport:
        reused["request_transport"] = {
            "kind": "synchronous",
            "endpoint": "https://api.anthropic.com/v1/messages",
        }
    batch = page("claude-opus-5-5", identity="batch-response")
    batch["response"].pop("service_tier")
    batch["response"]["usage"]["service_tier"] = "batch"
    batch["request_transport"] = batch_transport()
    save(
        recovery,
        model="claude-opus-5-5",
        pages=[batch, reused],
        request_transport=batch_transport(),
    )
    report = estimate_cost([original, recovery])
    assert report["complete"] is True
    assert report["duplicate_records_removed"] == 1
    assert report["models"]["claude-opus-5-5"]["unique_charged_responses"] == 2
    assert report["models"]["claude-opus-5-5"]["tokens"]["input"] == 2000
    by_id = {item["response_id"]: item for item in report["responses"]}
    assert by_id["reused-response"]["estimated_usd"] == pytest.approx(0.00614)
    assert by_id["batch-response"]["estimated_usd"] == pytest.approx(0.00307)
    assert report["estimated_usd"] == pytest.approx(0.00921)


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
@pytest.mark.parametrize("geo,multiplier", [("global", 1), ("us", 1.1)])
def test_batch_rate_includes_cache_usage_and_failed_truncated_responses(
    tmp_path, stop_reason, geo, multiplier
):
    usage = claude_usage()
    usage["inference_geo"] = geo
    usage["service_tier"] = "batch"
    item = page("claude-opus-5-5", usage=usage)
    item["response"].pop("service_tier")
    item["request_transport"] = batch_transport()
    item["status"] = "failed" if stop_reason == "max_tokens" else "completed"
    item["response"]["stop_reason"] = stop_reason
    save(tmp_path, "example.debug.json", model="claude-opus-5-5", pages=[item], wrapped=False)
    report = estimate_cost([tmp_path])
    assert report["complete"] is True
    assert report["estimated_usd"] == pytest.approx(0.00614 * 0.5 * multiplier)
    assert report["responses"][0]["response_statuses"] == [stop_reason]


@pytest.mark.parametrize("transport", [None, {"kind": "synchronous"}])
def test_claude_batch_tier_requires_explicit_batch_transport(tmp_path, transport):
    usage = claude_usage()
    usage["service_tier"] = "batch"
    item = page("claude-opus-5-5", usage=usage)
    item["response"].pop("service_tier")
    if transport is not None:
        item["request_transport"] = transport
    save(tmp_path, model="claude-opus-5-5", pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["responses"][0]["estimated_usd"] is None
    assert report["responses"][0]["problems"] == ["unsupported_service_tier:batch"]


@pytest.mark.parametrize("omit_copy_usage", [False, True])
def test_conflicting_duplicate_transport_is_unpriced(tmp_path, omit_copy_usage):
    synchronous = page("claude-opus-5-5")
    save(tmp_path / "original", model="claude-opus-5-5", pages=[synchronous])
    batch_copy = deepcopy(synchronous)
    batch_copy["request_transport"] = batch_transport()
    if omit_copy_usage:
        batch_copy["response"].pop("usage")
    save(tmp_path / "copy", model="claude-opus-5-5", pages=[batch_copy])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["duplicate_records_removed"] == 1
    assert report["responses"][0]["estimated_usd"] is None
    assert "conflicting_request_transport" in report["responses"][0]["problems"]
    assert report["models"]["claude-opus-5-5"]["ambiguous_records"] == 1
    assert report["models"]["claude-opus-5-5"]["tokens"]["input"] == 1000


@pytest.mark.parametrize("transport", [None, {}, {"kind": "unknown"}])
def test_explicit_invalid_transport_is_not_assumed_synchronous(tmp_path, transport):
    item = page("claude-opus-5-5")
    item["request_transport"] = transport
    save(tmp_path, model="claude-opus-5-5", pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["responses"][0]["problems"] == ["unsupported_request_transport"]


def test_anthropic_batch_transport_cannot_discount_openai(tmp_path):
    item = page()
    item["request_transport"] = batch_transport()
    save(tmp_path, pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["responses"][0]["problems"] == ["unsupported_request_transport_for_model"]


def test_canonical_selection_reused_responses_and_request_fallback(tmp_path):
    original, retry = tmp_path / "original", tmp_path / "retry"
    initial = page()
    save(original, pages=[initial])
    save(original, "example.debug.json", pages=[page(identity="ignored-debug")], wrapped=False)
    save(original / "example.pages", "0001.json", pages=[page(identity="ignored-checkpoint")])
    save(original / "checkpoints", "0001.json", pages=[page(identity="ignored-checkpoint-directory")])
    save(original, "example.result.json", pages=[page(identity="ignored-result")])
    reused = deepcopy(initial)
    reused["reused"] = True
    reused["response"].pop("id")
    save(retry, pages=[reused, page(identity="new-response")])
    report = estimate_cost([original, retry, tmp_path])
    assert report["canonical_files"] == 2
    assert report["duplicate_records_removed"] == 1
    assert report["models"]["gpt-6.2-sol"]["unique_charged_responses"] == 2
    assert report["estimated_usd"] == pytest.approx(2 * 0.00327)


def test_failed_truncated_responses_are_billed_and_unknown_network_failures_flagged(tmp_path):
    truncated = page()
    truncated["status"] = "received"
    truncated["response"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    save(
        tmp_path,
        "failure.debug.json",
        pages=[truncated, {"page_number": 2, "status": "submitted"}],
        wrapped=False,
    )
    report = estimate_cost([tmp_path])
    assert report["estimated_usd"] == pytest.approx(0.00327)
    assert report["complete"] is False
    assert report["models"]["gpt-6.2-sol"]["usage_missing"] == 1
    assert report["models"]["gpt-6.2-sol"]["ambiguous_records"] == 1
    assert report["responses"][1]["estimated_usd"] is None


@pytest.mark.parametrize(
    "field,value", [("service_tier", "priority"), ("service_tier", "flex"), ("service_tier", "batch")]
)
def test_unsupported_openai_tier_is_unpriced_with_tokens_retained(tmp_path, field, value):
    item = page()
    item["response"][field] = value
    save(tmp_path, pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["responses"][0]["estimated_usd"] is None
    assert report["models"]["gpt-6.2-sol"]["tokens"]["input"] == 1000
    assert report["models"]["gpt-6.2-sol"]["unpriced_records"] == 1


@pytest.mark.parametrize(
    "field,value", [("speed", "fast"), ("inference_geo", "unknown"), ("service_tier", "batch")]
)
def test_unsupported_claude_modes_are_unpriced(tmp_path, field, value):
    usage = claude_usage()
    usage[field] = value
    item = page("claude-opus-5-5", usage=usage)
    item["response"].pop("service_tier")
    save(tmp_path, model="claude-opus-5-5", pages=[item])
    assert estimate_cost([tmp_path])["complete"] is False


def test_missing_cache_breakdown_is_not_silently_treated_as_free(tmp_path):
    item = page()
    item["response"]["usage"]["input_tokens_details"].pop("cache_write_tokens_details")
    save(tmp_path, pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["models"]["gpt-6.2-sol"]["usage_missing"] == 1


def test_absent_breakdown_is_safe_only_when_total_writes_are_zero(tmp_path):
    usage = openai_usage()
    usage["input_tokens_details"] = {"cache_write_tokens": 0, "cached_tokens": 0}
    save(tmp_path, pages=[page(usage=usage)])
    assert estimate_cost([tmp_path])["estimated_usd"] == pytest.approx(0.003)


@pytest.mark.parametrize("mutation", ["negative", "boolean", "inconsistent_cache", "inconsistent_total"])
def test_invalid_usage_is_flagged(tmp_path, mutation):
    usage = openai_usage()
    if mutation == "negative":
        usage["input_tokens"] = -1
    elif mutation == "boolean":
        usage["output_tokens"] = True
    elif mutation == "inconsistent_cache":
        usage["input_tokens_details"]["cache_write_tokens"] += 1
    else:
        usage["total_tokens"] += 1
    save(tmp_path, pages=[page(usage=usage)])
    assert estimate_cost([tmp_path])["complete"] is False


def test_conflicting_duplicate_usage_is_not_selected_arbitrarily(tmp_path):
    save(tmp_path / "first")
    save(tmp_path / "second", pages=[page(usage=openai_usage(output_tokens=101))])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["models"]["gpt-6.2-sol"]["ambiguous_records"] == 1
    assert report["responses"][0]["tokens"] is None


def test_missing_ids_are_ambiguous_even_with_usage(tmp_path):
    item = page()
    item.pop("request_id")
    item["response"].pop("id")
    save(tmp_path, pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["models"]["gpt-6.2-sol"]["ambiguous_records"] == 1
    assert report["responses"][0]["estimated_usd"] is None


def test_missing_usage_copy_can_be_reconciled_by_complete_response(tmp_path):
    save(tmp_path / "first")
    item = page()
    item["response"].pop("usage")
    save(tmp_path / "second", pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is True
    assert report["estimated_usd"] == pytest.approx(0.00327)


def test_same_response_id_on_different_models_is_not_deduplicated(tmp_path):
    save(tmp_path / "openai")
    save(tmp_path / "claude", model="claude-opus-5-5")
    report = estimate_cost([tmp_path])
    assert report["estimated_usd"] == pytest.approx(0.00327 + 0.00614)
    assert report["duplicate_records_removed"] == 0


def test_conflicting_response_ids_sharing_request_id_are_ambiguous(tmp_path):
    first, second = page(), page(identity="different-response")
    second["request_id"] = first["request_id"]
    save(tmp_path, pages=[first, second])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["responses"][0]["problems"] == ["conflicting_response_ids"]
    assert report["responses"][0]["tokens"] is None


def test_missing_service_tier_records_default_assumption(tmp_path):
    item = page()
    del item["response"]["service_tier"]
    save(tmp_path, pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is True
    assert "Absent service_tier" in report["responses"][0]["assumptions"][0]


def test_unknown_and_mismatched_models_are_unpriced(tmp_path):
    save(tmp_path / "unknown", model="unknown-model", pages=[page("unknown-model")])
    item = page()
    item["response"]["model"] = "different-model"
    save(tmp_path / "mismatch", pages=[item])
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert all(r["estimated_usd"] is None for r in report["responses"])


def test_empty_or_invalid_sources_flagged(tmp_path):
    assert estimate_cost([tmp_path])["complete"] is False
    (tmp_path / "invalid.raw.json").write_text("not json")
    report = estimate_cost([tmp_path])
    assert report["complete"] is False
    assert report["source_problems"][0]["problem"] == "unreadable_or_invalid_raw_record"
    with pytest.raises(ValueError, match="does not exist"):
        estimate_cost([tmp_path / "missing"])


def test_cli_refuses_existing_output_and_records_price_sources(tmp_path, capsys):
    run = tmp_path / "run"
    save(run)
    output = tmp_path / "cost.json"
    main(["--run", str(run), "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["price_date"] == "2026-11-20"
    assert report["pricing"]["gpt-6.2-sol"]["sources"]
    assert "complete" in capsys.readouterr().out
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        main(["--run", str(run), "--output", str(output)])
    assert output.read_bytes() == before
