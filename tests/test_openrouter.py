import hashlib
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from itertools import count
from unittest.mock import Mock

import pytest
import requests
from PIL import Image
from pypdf import PdfWriter

from carp import collect300, openrouter300
from carp.config import OPENROUTER, pipeline_for, provider_for
from carp.openrouter_budget import Budget
from carp.providers.llm_contract import PAGE_SCHEMA, SYSTEM_PROMPT
from carp.runner import run_manifest


@pytest.mark.parametrize("profile", OPENROUTER)
def test_route_and_protocol(monkeypatch, profile):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    route = OPENROUTER[profile]
    p = provider_for(profile)
    body = p._request("abc", 900, 700)
    assert body["provider"]["order"] == body["provider"]["only"] == [route["tag"]]
    assert body["provider"]["allow_fallbacks"] is False
    assert body["provider"]["require_parameters"] is True
    assert body["provider"]["quantizations"] == [route["quantization"]]
    assert body["provider"]["max_price"]["completion"] == route["completion"]
    assert body["model"] == route["model"] and "models" not in body
    assert body["reasoning"] == route["reasoning"] and "reasoning_effort" not in body
    assert body["messages"][0]["content"] == SYSTEM_PROMPT
    assert body["messages"][1]["content"][0]["image_url"]["url"] == "data:image/png;base64,abc"
    assert body["response_format"]["json_schema"]["schema"] == PAGE_SCHEMA
    assert body["response_format"]["json_schema"]["strict"] is True
    assert (p._dpi, p._max_edge, body["max_tokens"]) == (150, 1600, 128000)
    response = {
        "model": p.model,
        "provider": route["provider"],
        "choices": [{"finish_reason": "stop", "message": {"content": "{}", "reasoning": "ignore"}}],
    }
    assert p._text(response) == "{}"
    for key in ("provider", "model"):
        with pytest.raises(ValueError):
            p._text({**response, key: "unrequested"})
    pipeline_for(profile).config["route"]["reasoning"].clear()
    assert provider_for(profile)._request("abc", 10, 20)["reasoning"]


def test_durable_budget_holds_and_duplicates(tmp_path):
    path = tmp_path / "budget.sqlite3"
    a = Budget(path, 100, ceiling=3)
    b = Budget(path, 300)
    route = OPENROUTER["or_kimi_k3_1_pro"]
    t = a.reserve(route, "doc", 1, 32000)
    with pytest.raises(ValueError, match="Insufficient"):
        b.reserve(route, "doc", 2, 32000)
    a.finish(t, {"response": {"usage": {"cost": 0.1}, "choices": [{"finish_reason": "length"}]}})
    with pytest.raises(ValueError, match="Duplicate"):
        b.reserve(route, "doc", 1, 32000)
    ticket = b.reserve(route, "doc", 1, 64000)
    b.finish(ticket, {"error_type": "ReadTimeout"})
    with pytest.raises(ValueError, match="Duplicate"):
        a.reserve(route, "doc", 1, 128000)
    with pytest.raises(ValueError, match="Insufficient"):
        a.reserve(route, "doc", 2, 32000)


@pytest.mark.parametrize("timeout", [True, False])
def test_runner_and_recovery(tmp_path, monkeypatch, timeout):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    Image.new("RGB", (12, 12)).save(tmp_path / "d.png")
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({"example_id": "d", "file": "d.png"}))
    name = next(iter(OPENROUTER))
    route = deepcopy(OPENROUTER[name])
    response = Mock(status_code=200, headers={})
    response.json.return_value = {
        "id": "gen-1",
        "provider": route["provider"],
        "model": route["canonical"],
        "usage": {"cost": 0.002},
        "choices": [{"finish_reason": "stop", "message": {"content": '{"blocks": []}'}}],
    }
    post = Mock(return_value=response, side_effect=requests.ReadTimeout if timeout else None)
    monkeypatch.setattr("carp.providers.openrouter.requests.post", post)
    out = tmp_path / "one"
    with pytest.raises(ValueError, match="shared budget"):
        run_manifest(name, manifest, out)
    budget = Budget(tmp_path / "db", 5)
    summary = run_manifest(name, manifest, out, budget=budget)
    assert summary["completed"] == int(not timeout)
    second = tmp_path / "two"
    again = run_manifest(name, manifest, second, resume_from=out, budget=budget)
    assert again["completed"] == summary["completed"]
    assert post.call_count == 1 and not post.call_args.kwargs["allow_redirects"]
    if timeout:
        assert json.loads((second / "d.pages/0001.json").read_text())["status"] == "blocked"
    else:
        assert json.loads((second / "d.pages/0001.json").read_text())["reused"]
        assert (second / "d.elements.json").exists()
    assert "offline" not in (out / "_run.json").read_text()


def test_forecast_includes_failures_and_prevents_overspend():
    totals = {
        route["model"]: dict(
            pages=15,
            documents=7,
            missing_pages=0,
            unknown_cost_pages=0,
            unfinished_documents=0,
            documents_with_export_issues=0,
            providers={route["provider"]: 15},
            completed_pages=14,
            truncated_pages=1,
            prompt_tokens=30000,
            completion_tokens=150000,
            reasoning_tokens=12000,
            cost_usd=0.50,
        )
        for route in OPENROUTER.values()
    }
    result = openrouter300.projection(totals, "98.50")
    assert result["fits_first_pass"] and result["projected_644"] == pytest.approx(64.4)
    assert result["projected_remaining_629"] == pytest.approx(62.9)
    assert not openrouter300.projection(totals, "62.80")["fits_first_pass"]
    totals["moonshotai/kimi-k3.1-pro"]["cost_usd"] = 2.40
    assert not openrouter300.projection(totals, "999")["fits_first_pass"]
    totals["moonshotai/kimi-k3.1-pro"]["unknown_cost_pages"] = 1
    with pytest.raises(ValueError, match="Incomplete pilot"):
        openrouter300.projection(totals, "98.50")


def test_disjoint_phases_and_hash_verification(tmp_path, monkeypatch):
    ids = [f"doc{i}" for i in range(300)]
    rows = [{"example_id": key, "sha256": f"sha-{key}"} for key in ids]
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("synthetic")
    (tmp_path / "snapshot").mkdir()
    original = tmp_path / "snapshot/inputs.jsonl"
    original.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(openrouter300, "PAIRED_MANIFEST", hashlib.sha256(original.read_bytes()).hexdigest())
    prep = {
        "repository": openrouter300.REPOSITORY,
        "commit": collect300.DATASET_REVISION,
        "documents": deepcopy(rows),
        "pages": 644,
        "status": "completed",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    (tmp_path / "_preparation.json").write_text(json.dumps(prep))
    monkeypatch.setattr(openrouter300, "load_manifest", lambda _: rows)
    phases = [openrouter300.select(manifest, phase) for phase in ("smoke", "pilot", "remainder")]
    assert [len(phase) for phase in phases] == [1, 6, 293]
    assert sorted(r["example_id"] for phase in phases for r in phase) == sorted(ids)
    assert openrouter300.pilot_ids(manifest) == [ids[i - 1] for i in openrouter300.PAIRED_PILOT_ROWS]
    prep["commit"] = "c" * 40
    (tmp_path / "_preparation.json").write_text(json.dumps(prep))
    with pytest.raises(ValueError, match="Unrecognized"):
        openrouter300.select(manifest, "smoke")
    prep["commit"] = collect300.DATASET_REVISION
    (tmp_path / "_preparation.json").write_text(json.dumps(prep))
    original.write_text("changed")
    with pytest.raises(ValueError, match="published"):
        openrouter300.select(manifest, "smoke")
    original.write_text("\n".join(json.dumps(r) for r in rows))
    rows[1]["sha256"] = "changed"
    with pytest.raises(ValueError, match="verification"):
        openrouter300.select(manifest, "remainder")


def test_gate_denies_collection_before_network_or_output(tmp_path, monkeypatch):
    monkeypatch.setattr(openrouter300, "forecast", lambda *_: {"fits_first_pass": False})
    submit = Mock()
    monkeypatch.setattr(openrouter300, "run_manifest", submit)
    with pytest.raises(ValueError, match="exceeds"):
        openrouter300.collect(tmp_path, tmp_path / "inputs.jsonl", "remainder", 1)
    submit.assert_not_called()
    assert not (tmp_path / "remainder").exists()


def test_detects_changed_endpoint():
    route = OPENROUTER["or_nemotron_3_5_super_vl"]
    endpoint = {
        "tag": route["tag"],
        "provider_name": route["provider"],
        "quantization": route["quantization"],
        "context_length": 1048576,
        "max_completion_tokens": 262144,
        "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
        "supported_parameters": ["response_format", "reasoning", "structured_outputs", "max_tokens"],
    }
    metadata = {
        "id": route["model"],
        "architecture": {"input_modalities": ["text", "image"]},
        "endpoints": [endpoint],
    }
    openrouter300.check_endpoint(route, metadata)
    smaller = {**metadata, "endpoints": [{**endpoint, "max_completion_tokens": 64000}]}
    openrouter300.check_endpoint(route, smaller, 64000)
    for change in [
        {"max_completion_tokens": 127999},
        {"max_completion_tokens": None},
        {"pricing": {"prompt": "0.0000001", "completion": "0.00000041"}},
        {"max_completion_tokens": 8192},
        {"quantization": "fp4"},
        {"supported_parameters": ["max_tokens"]},
    ]:
        with pytest.raises(ValueError, match="Endpoint changed"):
            openrouter300.check_endpoint(route, {**metadata, "endpoints": [{**endpoint, **change}]})


def test_explicit_ceiling_requires_funding_and_closed_reservations(tmp_path):
    path = tmp_path / "db"
    budget = Budget(path, 100)
    route = OPENROUTER["or_kimi_k3_1_pro"]
    ticket = budget.reserve(route, "doc", 1, 128000)
    with pytest.raises(ValueError, match="unresolved"):
        Budget(path, 140, 140, reauthorize=True)
    budget.finish(ticket, {"response": {"usage": {"cost": 0.20}}})
    with pytest.raises(ValueError, match="funding"):
        Budget(path, 99.8, 140, reauthorize=True)
    with pytest.raises(ValueError, match="funding"):
        Budget(path, 999, 141, reauthorize=True)
    budget = Budget(path, 139.8, 140)
    with budget.connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (100_000_000_000,)
    budget = Budget(path, 139.8, 140, reauthorize=True)
    with budget.connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (140_000_000_000,)
        assert db.execute("SELECT SUM(cost) FROM calls").fetchone() == (200_000_000,)
    with pytest.raises(ValueError, match="Duplicate"):
        budget.reserve(route, "doc", 1, 128000)


def test_oversized_png_remains_lossless_and_baseline_unchanged(monkeypatch):
    import base64
    import io

    from carp.providers import llm

    source = Image.new("RGB", (400, 400), "white")
    original, meta = llm.prepare_image(source, 1600)
    assert llm.prepare_image(source, 1600, optimize_oversized=True) == (original, meta)
    monkeypatch.setattr(llm, "_PNG_LIMIT", len(base64.b64decode(original)) - 1)
    with pytest.raises(ValueError, match="PNG"):
        llm.prepare_image(source, 1600)
    encoded, meta = llm.prepare_image(source, 1600, optimize_oversized=True)
    data = base64.b64decode(encoded)
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.tobytes() == source.tobytes()
    monkeypatch.setattr(llm, "_PNG_LIMIT", 1)
    with pytest.raises(ValueError, match="PNG"):
        llm.prepare_image(source, 1600, optimize_oversized=True)


def test_limit_allows_only_one_reservation_until_settled(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    route = OPENROUTER["or_kimi_k3_1_pro"]
    budget = Budget(tmp_path / "db", 100, max_in_flight=1)
    a = budget.reserve(route, "test", 1, 128000)
    with ThreadPoolExecutor(1) as worker:
        b = worker.submit(budget.reserve, route, "test", 2, 128000)
        try:
            with pytest.raises(TimeoutError):
                b.result(timeout=0.6)
        finally:
            budget.finish(a, {"response": {"usage": {"cost": 0.1}}})
        budget.finish(b.result(timeout=2), {"response": {"usage": {"cost": 0.2}}})
    assert not budget.pending


@pytest.mark.parametrize("status", [None, 429, 502])
def test_unconfirmed_cost_is_never_resubmitted_even_if_listed(tmp_path, status):
    path = tmp_path / "budget"
    route = OPENROUTER["or_kimi_k3_1_pro"]
    ordinary = Budget(path, 100)
    ticket = ordinary.reserve(route, "test", 1, 128000)
    ordinary.finish(ticket, {"http_status": status})
    reviewed = Budget(path, 100, reviewed_unbilled=frozenset({ticket}))
    with pytest.raises(ValueError, match="ambiguous"):
        reviewed.reserve(route, "test", 1, 128000)
    with ordinary.connect() as db:
        db.execute("UPDATE calls SET finish='reviewed_unbilled',cost=0 WHERE id=?", (ticket,))
    with pytest.raises(ValueError, match="ambiguous"):
        ordinary.reserve(route, "test", 1, 128000)
    if status == 502:
        with pytest.raises(ValueError, match="ambiguous"):
            reviewed.reserve(route, "test", 1, 128000)
        return
    second = reviewed.reserve(route, "test", 1, 128000)
    assert second != ticket
    reviewed.finish(second, {"response": {"usage": {"cost": 0.2}, "id": "gen-test"}})
    with pytest.raises(ValueError, match="ambiguous"):
        reviewed.reserve(route, "test", 1, 128000)


def test_length_stops_do_not_skip_later_openrouter_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    monkeypatch.setattr(
        "carp.providers.llm.render_pages", lambda *_: (Image.new("RGB", (12, 12)) for _ in range(5))
    )
    Image.new("RGB", (12, 12)).save(tmp_path / "d.png")
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({"example_id": "d", "file": "d.png"}))
    name = next(iter(OPENROUTER))
    route = OPENROUTER[name]
    response = Mock(status_code=200, headers={})
    response.json.return_value = {
        "provider": route["provider"],
        "model": route["canonical"],
        "usage": {"cost": 0.002},
        "choices": [{"finish_reason": "length", "message": {"content": "{"}}],
    }
    post = Mock(return_value=response)
    monkeypatch.setattr("carp.providers.openrouter.requests.post", post)
    budget = Budget(tmp_path / "db", 5)
    out = tmp_path / "one"
    result = run_manifest(name, manifest, out, budget=budget)
    assert result["failed"] == 1 and post.call_count == 5
    pages = json.loads((out / "d.debug.json").read_text())["pages"]
    assert [page["page_number"] for page in pages] == [1, 2, 3, 4, 5]
    assert len({page["reservation"] for page in pages}) == 5
    run_manifest(name, manifest, tmp_path / "two", resume_from=out, budget=budget)
    assert post.call_count == 5


def test_reopen_inherits_authorization_but_respects_available_balance(tmp_path):
    path = tmp_path / "db"
    with Budget(path, 200, 140).connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (100_000_000_000,)
    Budget(path, 140, 140, reauthorize=True)
    with Budget(path, 200).connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (140_000_000_000,)
    with Budget(path, 131).connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (140_000_000_000,)
        assert db.execute("SELECT cap FROM funding").fetchone() == (131_000_000_000,)
    route = OPENROUTER["or_kimi_k3_1_pro"]
    with pytest.raises(ValueError, match="Insufficient"):
        Budget(path, 1).reserve(route, "test", 1, 128000)
    restored = Budget(path, 180)
    with restored.connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (140_000_000_000,)
    ticket = restored.reserve(route, "test", 1, 128000)
    restored.finish(ticket, {"response": {"usage": {"cost": 0.1}}})
    with Budget(path, 200, 50).connect() as db:
        assert db.execute("SELECT cap FROM limits").fetchone() == (50_000_000_000,)


def test_preflight_failure_does_not_consume_phase(tmp_path, monkeypatch, capsys):
    phase = tmp_path / "smoke"
    (tmp_path / "_preparation.json").write_text(json.dumps({"commit": collect300.DATASET_REVISION}))
    manifest = tmp_path / "input.jsonl"
    monkeypatch.setattr(openrouter300, "select", lambda *_: [{}])
    monkeypatch.setattr(openrouter300, "credits", lambda: {"balance": "100"})
    monkeypatch.setattr(openrouter300, "provider_for", Mock())
    monkeypatch.setattr(openrouter300, "check_endpoint", Mock())
    request = Mock(side_effect=requests.ConnectTimeout)
    monkeypatch.setattr(openrouter300.requests, "get", request)
    submit = Mock(return_value={"completed": 1, "failed": 0})
    monkeypatch.setattr(openrouter300, "run_manifest", submit)
    with pytest.raises(ValueError, match="workers"):
        openrouter300.collect(tmp_path, manifest, "smoke", 0)
    request.assert_not_called()
    with pytest.raises(requests.ConnectTimeout):
        openrouter300.collect(tmp_path, manifest, "smoke", 1)
    assert not phase.exists()
    submit.assert_not_called()
    request.side_effect = None
    request.return_value.json.return_value = {"data": {}}
    assert openrouter300.collect(tmp_path, manifest, "smoke", 1) == 0
    assert submit.call_count == len(OPENROUTER)
    assert "balance" not in capsys.readouterr().out
    assert json.loads((phase / "after.json").read_text()) == {"balance": "100"}
    assert phase.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        openrouter300.collect(tmp_path, manifest, "smoke", 1)


@pytest.mark.parametrize("finish,cost", [("error", 0), ("stop", 0), ("error", 0.1), ("error", None)])
def test_zero_cost_generation_error_needs_exact_manual_review(tmp_path, finish, cost):
    path = tmp_path / "ledger"
    route = next(iter(OPENROUTER.values()))
    budget = Budget(path, 10)
    ticket = budget.reserve(route, "doc", 1, 128000)
    budget.finish(
        ticket,
        {
            "http_status": 200,
            "response": {"id": "gen-1", "usage": {"cost": cost}, "choices": [{"finish_reason": finish}]},
        },
    )
    for review in (frozenset(), frozenset({(ticket, "wrong")})):
        with pytest.raises(ValueError, match="ambiguous"):
            Budget(path, 10, reviewed_errors=review).reserve(route, "doc", 1, 128000)
    retry = Budget(path, 10, reviewed_errors=frozenset({(ticket, "gen-1")}))
    if finish == "error" and cost == 0:
        assert retry.reserve(route, "doc", 1, 128000) != ticket
    else:
        with pytest.raises(ValueError, match="ambiguous"):
            retry.reserve(route, "doc", 1, 128000)


def test_forecast_cli_keeps_account_details_private(monkeypatch, capsys):
    estimates = {
        "method": "sample",
        "max_output_tokens": 128000,
        "ceiling": 100,
        "models": {},
        "paid": 3,
        "projected_644": 45,
        "projected_remaining_629": 42,
        "fits_first_pass": True,
    }
    report = {**estimates, "credits": {"balance": 123, "used": 654}, "available": 97}
    monkeypatch.setattr(openrouter300, "forecast", lambda *_: report)
    monkeypatch.setattr("sys.argv", ["openrouter300", "forecast"])
    assert openrouter300.main() == 0
    assert json.loads(capsys.readouterr().out) == estimates
    assert report["credits"]["balance"] == 123


def test_credential_errors_never_include_the_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    request = Mock()
    monkeypatch.setattr(openrouter300.requests, "get", request)
    with pytest.raises(ValueError, match="Missing OpenRouter credential"):
        openrouter300.credits()
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-secret\n")
    with pytest.raises(ValueError, match="^Invalid OpenRouter credential[.]$"):
        openrouter300.credits()
    request.assert_not_called()


@pytest.mark.parametrize("invalid", ["0", "-1", "128001", "1.2"])
def test_invalid_limit_rejected_offline(monkeypatch, invalid):
    monkeypatch.setattr("sys.argv", ["openrouter300", "smoke", "--max-output-tokens", invalid])
    network = Mock()
    monkeypatch.setattr(openrouter300.requests, "get", network)
    with pytest.raises(SystemExit) as exc:
        openrouter300.main()
    assert exc.value.code == 2
    network.assert_not_called()


@pytest.mark.parametrize("override,expected,changed", [(None, 128000, 64000), (64000, 64000, 128000)])
def test_budgeted_phase_limits_and_pilot_receipts(tmp_path, monkeypatch, capsys, override, expected, changed):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    root = tmp_path / "run"
    manifest = tmp_path / "inputs.jsonl"
    (tmp_path / "_preparation.json").write_text(json.dumps({"commit": collect300.DATASET_REVISION}))
    rows = []
    for i, pages in enumerate([1, 2, 2, 2, 2, 2, 4, 1]):
        pdf = tmp_path / f"d{i}.pdf"
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=32, height=48)
        writer.write(pdf)
        rows.append(
            dict(example_id=pdf.stem, file=str(pdf), sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
        )
    phases = {"smoke": rows[:1], "pilot": rows[1:7], "remainder": rows[7:]}
    monkeypatch.setattr(openrouter300, "select", lambda _, phase: phases[phase])
    monkeypatch.setattr(openrouter300, "credits", lambda: {"balance": "99"})
    monkeypatch.setattr("carp.openrouter_budget.time", Mock(monotonic=count().__next__))
    routes = {route["model"]: route for route in OPENROUTER.values()}

    def endpoint(url, **kwargs):
        model = url.split("/models/")[1].removesuffix("/endpoints")
        route = routes[model]
        meta = {
            "id": model,
            "architecture": {"input_modalities": ["text", "image"]},
            "endpoints": [
                dict(
                    tag=route["tag"],
                    provider_name=route["provider"],
                    quantization=route["quantization"],
                    context_length=1048576,
                    max_completion_tokens=128000,
                    pricing={"prompt": "0", "completion": "0"},
                    supported_parameters=[
                        "response_format",
                        "reasoning",
                        "reasoning_effort",
                        "structured_outputs",
                        "max_tokens",
                    ],
                )
            ],
        }
        response = Mock()
        response.json.return_value = {"data": meta}
        return response

    sequence = count()

    def post(url, **kwargs):
        index = next(sequence)
        body = kwargs["json"]
        assert body["max_tokens"] == expected
        route = routes[body["model"]]
        response = Mock(status_code=200, headers={})
        response.json.return_value = {
            "provider": route["provider"],
            "model": route["canonical"],
            "id": f"gen-{index}",
            "usage": {"cost": 0.001, "prompt_tokens": 400, "completion_tokens": 20},
            "choices": [
                {"finish_reason": "length" if index == 3 else "stop", "message": {"content": '{"blocks":[]}'}}
            ],
        }
        return response

    get, submit = Mock(side_effect=endpoint), Mock(side_effect=post)
    monkeypatch.setattr(openrouter300.requests, "get", get)
    monkeypatch.setattr(openrouter300.requests, "post", submit)

    def run(phase, limit=override):
        args = ["openrouter300", phase, "--manifest", str(manifest), "--root", str(root)]
        if limit is not None:
            args.extend(["--max-output-tokens", str(limit)])
        monkeypatch.setattr("sys.argv", args)
        return openrouter300.main()

    assert run("smoke") == 0
    assert submit.call_count == 3
    with pytest.raises(ValueError, match="pipelines differ"):
        run("pilot", changed)
    assert submit.call_count == get.call_count == 3
    assert run("pilot") == 1
    assert submit.call_count == 45
    with pytest.raises(ValueError, match="pipelines differ"):
        run("forecast", changed)
    with pytest.raises(ValueError, match="pipelines differ"):
        run("remainder", changed)
    assert submit.call_count == 45 and get.call_count == 6
    capsys.readouterr()
    assert run("forecast") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["max_output_tokens"] == expected
    assert report["paid"] == pytest.approx(0.045)
    assert sum(model["truncated"] for model in report["models"].values()) == 1
    with closing(sqlite3.connect(root / "budget.sqlite3")) as db:
        assert db.execute("SELECT DISTINCT tokens FROM calls").fetchall() == [(expected,)]
        db.execute("UPDATE calls SET tokens=? WHERE id=1", (changed,))
        db.commit()
        with pytest.raises(ValueError, match="inconsistent pilot charges"):
            run("remainder")
        db.execute("UPDATE calls SET tokens=? WHERE id=1", (expected,))
        db.commit()
    raw_path = next((root / "smoke").glob("*/d0.raw.json"))
    raw = json.loads(raw_path.read_bytes())
    page = raw["raw_output"]["pages"][0]
    page["request_config"]["max_tokens"] = changed
    raw_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="incompatible pilot receipt"):
        run("remainder")
    page["request_config"]["max_tokens"] = expected
    raw_path.write_text(json.dumps(raw))
    path = next((root / "smoke").glob("*/d0.confidence.json"))
    saved = path.read_bytes()
    path.write_text('{"records":[{}]}')
    with pytest.raises(ValueError, match="Pilot export mismatch"):
        run("remainder")
    path.write_bytes(saved)
    assert submit.call_count == 45
    assert run("remainder") == 0
    assert submit.call_count == 48
    assert json.loads((root / "remainder/_suite.json").read_bytes())["max_output_tokens"] == expected


def test_length_stop_requires_larger_recovery_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    Image.new("RGB", (12, 12)).save(tmp_path / "d.png")
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"example_id": "d", "file": "d.png"}))
    name = next(iter(OPENROUTER))
    route = OPENROUTER[name]

    def reply(reason):
        response = Mock(status_code=200, headers={})
        response.json.return_value = {
            "provider": route["provider"],
            "model": route["canonical"],
            "usage": {"cost": 0.001},
            "choices": [{"finish_reason": reason, "message": {"content": '{"blocks":[]}'}}],
        }
        return response

    post = Mock(side_effect=[reply("length"), reply("stop")])
    monkeypatch.setattr("carp.providers.openrouter.requests.post", post)
    budget = Budget(tmp_path / "db", 5)
    first = tmp_path / "first"
    assert run_manifest(name, manifest, first, budget=budget, max_output_tokens=64000)["failed"] == 1
    denied = run_manifest(
        name, manifest, tmp_path / "denied", budget=budget, max_output_tokens=64000, resume_from=first
    )
    assert denied["failed"] == 1 and post.call_count == 1
    recovered = tmp_path / "recovered"
    assert run_manifest(name, manifest, recovered, budget=budget, resume_from=first)["completed"] == 1
    assert [c.kwargs["json"]["max_tokens"] for c in post.call_args_list] == [64000, 128000]
    assert json.loads((recovered / "_run.json").read_bytes())["pipeline"]["config"]["max_tokens"] == 128000
