import json
from pathlib import Path

import pytest

from carp.collect300 import DATASET_REVISION, REPOSITORY

RESULTS = json.loads((Path(__file__).parents[1] / "site/src/data/results.json").read_text())


def test_site_uses_the_paper_systems():
    models = {"gpt", "claude", "deepseek", "kimi", "nemotron"}
    assert RESULTS["comparison"] == {"documents": 298, "pages": 638, "challenge": 248, "control": 50}
    assert {p["id"] for p in RESULTS["wordProviders"]} == {"ocr"} | models
    assert {p["id"] for p in RESULTS["blockProviders"]} == {"pulse"} | models
    assert {p["id"] for p in RESULTS["parsers"]} == {"pulse3"} | models
    calibration = json.loads((Path(__file__).parents[1] / "site/src/data/calibration.json").read_text())
    assert set(calibration["providers"]) == {p["id"] for p in RESULTS["wordProviders"]}
    assert calibration["revision"] == RESULTS["revision"]
    corpus = RESULTS["corpus"]
    assert (corpus["documents"], corpus["pages"], corpus["regions"]) == (300, 644, 12650)
    assert corpus["challenge"] + corpus["control"] == corpus["documents"]


def test_site_word_bins_recover_pooled_metrics():
    for provider in RESULTS["wordProviders"]:
        words = provider["words"]
        bins = words["bins"]
        assert sum(b["count"] for b in bins) == words["count"]
        agreement = sum(b["count"] * b["agreement"] for b in bins) / words["count"]
        gap = sum(b["count"] * abs(b["agreement"] - b["meanConfidence"]) for b in bins)
        assert agreement == pytest.approx(words["agreement"])
        assert gap / words["count"] == pytest.approx(words["ece"])


@pytest.mark.parametrize(("group", "key"), [("wordProviders", "words"), ("blockProviders", "block")])
def test_site_coverage_intervals_and_thresholds(group, key):
    for provider in RESULTS[group]:
        metrics = provider[key]
        assert 0 < metrics["count"] <= metrics["withConfidence"] <= metrics["returned"]
        assert metrics["coverage"] == pytest.approx(100 * metrics["count"] / metrics["returned"])
        assert 0 <= metrics["lo"] <= metrics["auroc"] <= metrics["hi"] <= 1
        thresholds = metrics["thresholds"]
        assert set(thresholds) == {"0.90", "0.95", "0.99"}
        for field in ("retained", "errorShare"):
            values = [thresholds[t][field] for t in sorted(thresholds)]
            assert 100 >= values[0] >= values[1] >= values[2] >= 0


def test_release_links_use_the_scored_revisions():
    root = Path(__file__).parents[1]
    base = f"https://huggingface.co/datasets/{REPOSITORY}"
    inputs = f"{base}/tree/{DATASET_REVISION}"
    outputs = f"{base}-Results/tree/{RESULTS['revision']}"
    for path in ("CITATION.cff", "README.md", "site/src/data/benchmark.ts"):
        text = (root / path).read_text()
        assert inputs in text, path
        assert outputs in text, path


def test_pulse_products_are_distinct_in_the_paper_results():
    for group, key, expected in (
        ("wordProviders", "ocr", "Pulse Ultra OCR"),
        ("blockProviders", "pulse", "Pulse Ultra 3"),
        ("parsers", "pulse3", "Pulse Ultra 3"),
    ):
        assert [p["name"] for p in RESULTS[group] if p["id"] == key] == [expected]
