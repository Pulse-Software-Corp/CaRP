import random
from collections import Counter

import numpy as np

from carp.confidence_evaluation import DEFAULT_BIN_EDGES, DEFAULT_FALSE_ALARM_RATES, DEFAULT_THRESHOLDS


def weights(k: int, draws: int, *, paired_rules=False) -> np.ndarray:
    if k < 1 or draws < 0:
        raise ValueError("Need at least one document and nonnegative draws")
    if paired_rules:
        counts = np.random.default_rng(20261210).multinomial(k, [1 / k] * k, size=draws)
    else:
        rng = random.Random(20261119)
        counts = np.empty((draws, k), dtype=int)
        for row in counts:
            row[:] = np.bincount([rng.randrange(k) for _ in range(k)], minlength=k)
    return np.vstack((np.ones(k), counts))


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def summarize(values, contributors: int, *, paired_contributors: tuple[int, int] | None = None) -> dict:
    first = second = None
    if paired_contributors is not None:
        first, second = map(int, paired_contributors)
    supported = contributors >= 2 if paired_contributors is None else min(paired_contributors) >= 2
    point, draws = values[0], values[1:]
    defined = draws[np.isfinite(draws)]
    lo = hi = None
    if np.isfinite(point) and supported and len(defined) >= 20:
        lo, hi = np.percentile(defined, (2.5, 97.5))
    return dict(
        estimate=float(point) if np.isfinite(point) else None,
        lower=lo,
        upper=hi,
        documents=int(contributors),
        defined_draws=len(defined),
        first_documents=first,
        second_documents=second,
    )


def adaptive(counts, gaps):
    counts, gaps = counts[counts > 0], gaps[counts > 0]
    if not len(counts):
        return np.nan, 0
    n = counts.sum()
    if len(counts) == 1:
        return abs(gaps[0]) / n, 1
    choices = counts.cumsum()[:-1]
    target = np.arange(1, 20) * n / 20
    right = np.minimum(len(choices) - 1, np.searchsorted(choices, target))
    left = np.maximum(0, right - 1)
    cuts = np.unique(np.where(target - choices[left] <= choices[right] - target, left, right))
    starts = np.r_[0, cuts + 1]
    return np.abs(np.add.reduceat(gaps, starts)).sum() / n, len(starts)


def _rank_metrics(d, c, y, error, w, adaptive_bins, budget):
    scores, group = np.unique(c, return_inverse=True)
    groups, docs = len(scores), w.shape[1]
    if not groups:
        keys = ["auroc", "error_ap", *(f"error_recall_at_fpr_{f:.2f}" for f in DEFAULT_FALSE_ALARM_RATES)]
        if adaptive_bins:
            keys.extend(["adaptive_ece", "adaptive_bins"])
        if budget is not None:
            keys.append("errors_flagged_at_budget")
        return {key: np.full(len(w), np.nan) for key in keys}

    def hist(values):
        return (
            np.bincount(d * groups + group, values, minlength=docs * groups)
            .reshape(docs, groups)
            .astype(float)
        )

    size = hist(None)
    mistakes = hist(error)
    gaps = hist(c - y) if adaptive_bins else None
    result = []
    for i in range(0, len(w), 64):
        batch = w[i : i + 64]
        counts = batch @ size
        errors = batch @ mistakes
        seen = counts.cumsum(axis=1)
        caught = errors.cumsum(axis=1)
        n, m = seen[:, -1], caught[:, -1]
        wins = ((counts - errors) * (caught - 0.5 * errors)).sum(axis=1)
        precision = np.divide(caught, seen, out=np.zeros_like(caught), where=seen > 0)
        row = {"auroc": ratio(wins, m * (n - m)), "error_ap": ratio((errors * precision).sum(axis=1), m)}
        for fpr in DEFAULT_FALSE_ALARM_RATES:
            allowed = (seen - caught) <= fpr * (n - m)[:, None]
            row[f"error_recall_at_fpr_{fpr:.2f}"] = ratio(
                np.where(allowed, caught, 0).max(axis=1), np.where(n > m, m, 0)
            )
        if adaptive_bins:
            bins = [adaptive(a, b) for a, b in zip(counts, batch @ gaps, strict=True)]
            row["adaptive_ece"], row["adaptive_bins"] = np.array(bins).T
        if budget is not None:
            take = np.clip(np.floor(budget * n)[:, None] - (seen - counts), 0, counts)
            share = np.divide(take, counts, out=np.zeros_like(take), where=counts > 0)
            row["errors_flagged_at_budget"] = ratio((errors * share).sum(axis=1), m)
        result.append(row)
    return {name: np.concatenate([r[name] for r in result]) for name in result[0]}


def reduce_scores(d, c, y, w, *, tau, calibration, adaptive_bins=False, budget=None):
    k = w.shape[1]
    error = y < tau

    def document_counts(values):
        return np.bincount(d, values, minlength=k)

    n_d, e_d = document_counts(None), document_counts(error)
    n, e = w @ n_d, w @ e_d

    def total(values):
        return w @ document_counts(values)

    data = {
        "mean_correctness": ratio(total(y), n),
        "mean_confidence": ratio(total(c), n),
        "error_prevalence": ratio(e, n),
    }
    data.update(_rank_metrics(d, c, y, error, w, adaptive_bins and calibration, budget))
    support = {"error_ap": np.count_nonzero(e_d), "errors_flagged_at_budget": np.count_nonzero(e_d)}
    if calibration:
        data["mse"] = ratio(total((c - y) ** 2), n)
        width = len(DEFAULT_BIN_EDGES) - 1
        bins = np.searchsorted(DEFAULT_BIN_EDGES[1:-1], c, side="right")

        def binned(values):
            return np.bincount(d * width + bins, values, minlength=k * width).reshape(k, width)

        counts = binned(None)
        denom = w @ counts
        data["ece"] = ratio(np.abs(w @ binned(c - y)).sum(axis=1), n)
        if adaptive_bins:
            data["adaptive_minus_fixed"] = data["adaptive_ece"] - data["ece"]
        for name, values in (("size", None), ("confidence", c), ("correctness", y)):
            by_bin = denom if values is None else ratio(w @ binned(values), denom)
            for j in np.flatnonzero(counts.sum(axis=0)):
                metric = f"bin_{j}_{name}"
                data[metric] = by_bin[:, j]
                support[metric] = np.count_nonzero(counts[:, j])
    for t in DEFAULT_THRESHOLDS:
        keep = c >= t
        retained = total(keep)
        escaped = total(keep & error)
        data[f"retained_{t:.2f}"] = ratio(retained, n)
        data[f"retained_error_{t:.2f}"] = ratio(escaped, retained)
        data[f"missed_{t:.2f}"] = ratio(escaped, e)
        support[f"retained_error_{t:.2f}"] = np.count_nonzero(document_counts(keep))
        support[f"missed_{t:.2f}"] = np.count_nonzero(e_d)
    return data, {key: support.get(key, np.count_nonzero(n_d)) for key in data}


def coverage(d, c, y, w):
    k = w.shape[1]
    n = np.bincount(d, minlength=k)
    values = {}
    for key, mask in (
        ("confidence_coverage", np.isfinite(c)),
        ("known_coverage", np.isfinite(y)),
        ("scored_coverage", np.isfinite(c) & np.isfinite(y)),
    ):
        values[key] = ratio(w @ np.bincount(d[mask], minlength=k), w @ n)
    return values


def macro_means(d, c, y, w, *, tau, calibration):
    k = w.shape[1]
    identity = np.eye(k)
    eligible = np.isfinite(c) & np.isfinite(y)
    per_doc, _ = reduce_scores(
        d[eligible], c[eligible], y[eligible], identity, tau=tau, calibration=calibration, adaptive_bins=True
    )
    per_doc.update(coverage(d, c, y, identity))
    if calibration:
        per_doc["adaptive_bins"] = np.nan_to_num(per_doc["adaptive_bins"])
    for key, values in per_doc.items():
        if key.startswith("bin_"):
            continue
        defined = np.isfinite(values)
        if key == "error_prevalence":
            errors = defined & (values > 0)
            yield "ap_prevalence", ratio(w[:, errors] @ values[errors], w @ errors), errors.sum()
        yield key, ratio(w[:, defined] @ values[defined], w @ defined), defined.sum()


MERGED_REGION = -2


def common_regions(blocks):
    shared = None
    owners = {}
    for arrays in blocks.values():
        region = arrays["region"]
        if region.dtype.kind != "i" or np.any(region < MERGED_REGION):
            raise ValueError("Region IDs must be nonnegative integers, -1 (unknown) or -2 (merged)")
        mask = np.isfinite(arrays["c"]) & np.isfinite(arrays["pulse"])
        mask &= region != MERGED_REGION
        if np.any(region[mask] < 0):
            raise ValueError("Expected a region for each scored block")
        assigned = region >= 0
        counts = Counter(region[assigned])
        ids = {rid for rid in region[mask] if counts[rid] == 1}
        for rid, doc in zip(region[assigned], arrays["d"][assigned], strict=True):
            if owners.setdefault(rid, doc) != doc:
                raise ValueError("A shared region cannot cross document boundaries")
        shared = set(ids) if shared is None else shared.intersection(ids)
    return sorted(shared)
