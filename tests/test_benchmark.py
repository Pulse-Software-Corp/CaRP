import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from carp import benchmark
from carp.benchmark_confidence import label_document, pooled
from carp.config import LLM_PROFILES, PROFILES, pipeline_for, provider_for


@pytest.mark.parametrize("profile", sorted(LLM_PROFILES))
def test_128k_output_limit_is_sent_to_every_llm(profile, monkeypatch):
    monkeypatch.setenv(PROFILES[profile][2], "offline-test-key")
    settings = pipeline_for(profile).config
    assert settings["max_tokens"] == 128_000
    assert settings["timeout"] == 1800
    body = provider_for(profile)._request("image", 100, 200)
    assert body.get("max_output_tokens", body.get("max_tokens")) == 128_000


def test_layout_eligibility_is_fixed_across_providers():
    pages = benchmark.key_pages()
    assert len(pages) == 111 and len({k for k, _ in pages}) == 59
    elements = [{"page": i, "bbox": [1], "cells": [{"bbox": [1], "selected": True}]} for i in (1, 2)]
    first, second = benchmark.restrict_layout(elements, {2})
    assert first == {"page": 1, "cells": [{"selected": True}]}
    assert second["bbox"] == second["cells"][0]["bbox"] == [1]


def test_incomplete_model_output_cannot_be_graded(tmp_path):
    folder = tmp_path / benchmark.PROVIDERS["gpt"][1]
    folder.mkdir()
    raw = {"example_id": "page", "page_count": 1, "pages": [{"page_number": 1, "status": "truncated"}]}
    (folder / "page.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="incomplete"):
        benchmark.prediction(tmp_path, "gpt", "page", 1, {1})


def test_aggregate_keeps_unknown_confidence_out_of_the_denominator():
    sample = {
        "gpt_block": [[None, 0, 1], [0.95, 0.95, 1], [0.1, 0.94, 1]],
        "gpt_word": [[0.8, 1, 1], [0.2, None, 1]],
    }
    result = pooled([sample, sample], draws=20)
    block = result["gpt_block"]
    assert (block["emitted"], block["scored"], block["errors"]) == (6, 4, 2)
    assert block["metrics"]["auroc"]["estimate"] == 1.0
    assert block["metrics"]["mean_correctness"]["estimate"] == pytest.approx(0.945)
    assert result["gpt_word"]["scored"] == 2
    assert result["gpt_word"]["metrics"]["auroc"]["estimate"] is None


def test_pooling_preserves_zero_scores_and_tracks_missing_fields_separately():
    sample = {
        "gpt_word": [[None, 1, 1], [0, None, 1], [None, None, 1], [0, 0, 1]],
        "gpt_block": [[None, None, 1]],
    }
    result = pooled([sample, sample], draws=20)
    word = result["gpt_word"]
    assert (word["emitted"], word["scored"], word["errors"]) == (8, 2, 2)
    assert word["metrics"]["mean_confidence"]["estimate"] == 0
    assert word["metrics"]["mean_correctness"]["estimate"] == 0
    assert word["metrics"]["confidence_coverage"]["estimate"] == 0.5
    assert word["metrics"]["known_coverage"]["estimate"] == 0.5
    assert word["metrics"]["scored_coverage"]["estimate"] == 0.25
    block = result["gpt_block"]
    assert (block["emitted"], block["scored"], block["errors"]) == (2, 0, 0)
    assert block["metrics"]["mean_correctness"]["estimate"] is None
    assert block["metrics"]["scored_coverage"]["estimate"] == 0


def test_missing_and_mismatched_inputs_fail_before_writing(tmp_path):
    output = tmp_path / "reports"
    with pytest.raises(ValueError, match="300 JSON"):
        benchmark.run(tmp_path, tmp_path, output, 1)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(ValueError, match="new output"):
        benchmark.run(tmp_path, tmp_path, output, 1)
    with pytest.raises(ValueError, match="document ID"):
        label_document(tmp_path, tmp_path, "../doc")


def test_confidence_bootstrap_uses_sorted_ids_regardless_of_completion_order(tmp_path, monkeypatch):
    files = [tmp_path / name for name in ("b.json", "a.json")]
    for f in files:
        f.write_text("{}")
    for folder in benchmark.FOLDERS.values():
        (tmp_path / folder).mkdir()
        for f in files:
            (tmp_path / folder / f.name).write_text("{}")
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(benchmark, "label_document", lambda dataset, results, key, systems: key)
    monkeypatch.setattr(benchmark, "as_completed", lambda futures: list(futures))

    def check_order(documents, draws):
        assert documents == ["a", "b"] and draws == 1000
        return {}

    monkeypatch.setattr(benchmark, "pooled", check_order)
    assert list(benchmark.confidence_rows(tmp_path, tmp_path, files, 1)) == []


def test_incomplete_predictions_exclude_whole_pdfs_from_confidence(tmp_path, monkeypatch):
    files = [tmp_path / (key + ".json") for key in ("shared", *benchmark.INCOMPLETE.values())]
    for f in files:
        f.write_text("{}")
    for model, folder in benchmark.FOLDERS.items():
        path = tmp_path / folder
        path.mkdir()
        for f in files:
            if f.stem != benchmark.INCOMPLETE.get(model):
                (path / f.name).write_text("{}")
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(benchmark, "label_document", lambda dataset, results, key, systems: key)
    observed = []
    monkeypatch.setattr(benchmark, "pooled", lambda docs, draws: observed.extend(docs) or {})
    assert list(benchmark.confidence_rows(tmp_path, tmp_path, files, 1)) == []
    assert observed == ["shared"]
    observed.clear()
    assert list(benchmark.confidence_rows(tmp_path, tmp_path, files, 1, study="main")) == []
    assert observed == sorted(f.stem for f in files)
    (tmp_path / benchmark.FOLDERS["kimi"] / "shared.json").unlink()
    with pytest.raises(ValueError, match="roster"):
        list(benchmark.confidence_rows(tmp_path, tmp_path, files, 1))


def test_parse_bootstrap_uses_common_documents_and_same_draws(monkeypatch):
    monkeypatch.setattr(benchmark, "DRAWS", 10)
    rows = [
        dict(
            example_id=str(i),
            provider=model,
            cohort="challenge" if i < 248 else "control",
            pages=1,
            geometry_pages=0,
            carp_parse_score=i % 10,
        )
        for model in benchmark.PROVIDERS
        for i in range(298)
    ]
    for model, key in benchmark.INCOMPLETE.items():
        rows.extend(
            dict(rows[0], provider=p, example_id=key, carp_parse_score=100)
            for p in benchmark.PROVIDERS
            if p != model
        )
    summaries = list(benchmark.summarize(rows))
    assert len(summaries) == 18
    assert {row["documents"] for row in summaries} == {298, 248, 50}
    assert len({(r["lower"], r["upper"]) for r in summaries if r["cohort"] == "all"}) == 1
    primary = list(benchmark.summarize(rows, study="main"))
    assert len(primary) == 9
    assert {row["documents"] for row in primary} == {300, 250, 50}
    assert {row["provider"] for row in primary} == set(benchmark.MAIN)
