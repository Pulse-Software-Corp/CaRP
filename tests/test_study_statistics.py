import numpy as np
import pytest

from carp.study.statistics import coverage, macro_means, reduce_scores, summarize, weights


def test_edges_unknown_threshold_and_continuous_blocks():
    d = np.arange(6)
    c = np.array([np.nextafter(0.3, 0), 0.3, 0.95, 1, np.nan, 0.1])
    y = np.array([1, 0, 0.95, 0.94, 1, np.nan])
    w = weights(6, 0)
    counts = coverage(d, c, y, w)
    assert counts["confidence_coverage"][0] == counts["known_coverage"][0] == 5 / 6
    assert counts["scored_coverage"][0] == 4 / 6
    metrics, _ = reduce_scores(d[:4], c[:4], y[:4], w, tau=0.95, calibration=True)
    assert metrics["ece"][0] == pytest.approx((0.7 + 0.3 + 0.06) / 4)
    assert metrics["mse"][0] == pytest.approx((0.7**2 + 0.3**2 + 0.06**2) / 4)
    assert metrics["bin_2_size"][0] == metrics["bin_3_size"][0] == 1
    assert metrics["bin_9_size"][0] == 2
    assert metrics["retained_0.95"][0] == metrics["retained_error_0.95"][0] == 0.5
    assert metrics["missed_0.95"][0] == 0.5


def test_document_resampling_matches_explicit_pairs_and_ties():
    d = np.array([0, 0, 0, 1, 1])
    c = np.array([0.1, 0.5, 0.9, 0.5, 0.9])
    y = np.array([0, 0, 1, 1, 1])
    w = weights(3, 100)
    assert np.all(w.sum(axis=1) == 3)
    assert np.array_equal(w, weights(3, 100))
    values, _ = reduce_scores(d, c, y, w, tau=1, calibration=True, adaptive_bins=True, budget=0.4)
    assert values["errors_flagged_at_budget"][0] == 0.75
    assert values["error_ap"][0] == pytest.approx((1 + 2 / 3) / 2)
    assert values["adaptive_bins"][0] == 3
    for i, row in enumerate(w):
        positive = np.repeat(c[y == 1], row[d[y == 1]].astype(int))
        negative = np.repeat(c[y == 0], row[d[y == 0]].astype(int))
        wins = [float(a > b) + 0.5 * (a == b) for a in positive for b in negative]
        if wins:
            assert values["auroc"][i] == pytest.approx(np.mean(wins))
        else:
            assert np.isnan(values["auroc"][i])
    assert summarize(values["auroc"], 1)["lower"] is None
    assert summarize(values["auroc"][:12], 2)["upper"] is None
    by_doc = {key: (series[0], n) for key, series, n in macro_means(d, c, y, w, tau=1, calibration=True)}
    assert by_doc["auroc"] == (1, 1)
    assert by_doc["error_ap"] == (1, 1)
    assert by_doc["mean_correctness"] == ((1 + 1 / 3) / 2, 2)


def test_no_eligible_records():
    empty = np.array([], float)
    out, _ = reduce_scores(
        empty.astype(int), empty, empty, weights(3, 0), tau=0.95, calibration=True, adaptive_bins=True
    )
    assert np.isnan(out["auroc"][0])
    assert np.isnan(out["ece"][0])
    assert np.isnan(out["retained_error_0.95"][0])
