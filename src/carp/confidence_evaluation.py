import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from carp.metrics import compute_metrics

DEFAULT_BIN_EDGES = tuple(i / 10 for i in range(11))
DEFAULT_THRESHOLDS = (0.90, 0.95, 0.99)
DEFAULT_FALSE_ALARM_RATES = (0.01, 0.05)


def _number(value: object, name: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]" + (" or null" if nullable else ""))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class LabeledConfidence:
    provider: str
    document_id: str
    unit_id: str
    signal: str
    granularity: str
    target: str
    target_kind: str
    score_semantics: str
    cohort: str
    confidence: float | None
    correctness: float | None
    status: str = "predicted"
    cluster_id: str | None = None
    correctness_threshold: float | None = None
    strata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider", "document_id", "unit_id", "signal", "granularity", "target", "cohort"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.target_kind not in ("binary", "graded"):
            raise ValueError("target_kind must be binary or graded")
        allowed = (
            ("probability_correct", "ranking")
            if self.target_kind == "binary"
            else ("expected_correctness", "ranking")
        )
        if self.score_semantics not in allowed:
            raise ValueError(f"score_semantics for {self.target_kind} must be one of {allowed}")
        _number(self.confidence, "confidence", nullable=True)
        _number(self.correctness, "correctness", nullable=True)
        if self.target_kind == "binary" and self.correctness not in (None, 0, 1):
            raise ValueError("binary correctness must be 0, 1 or null")
        if self.correctness_threshold is not None:
            _number(self.correctness_threshold, "correctness_threshold")
            if self.target_kind != "graded":
                raise ValueError("correctness_threshold is only valid for graded targets")
        if self.status not in ("predicted", "spurious", "omitted"):
            raise ValueError("status must be predicted, spurious or omitted")
        if self.status in ("omitted", "spurious") and self.correctness != 0:
            raise ValueError("omitted and spurious units must have correctness 0")
        if self.status == "omitted" and self.confidence is not None:
            raise ValueError("omitted reference units have no emitted confidence; use null")
        if self.cluster_id is not None and (
            not isinstance(self.cluster_id, str) or not self.cluster_id.strip()
        ):
            raise ValueError("cluster_id must be a nonempty string or null")
        if not isinstance(self.strata, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in self.strata.items()
        ):
            raise ValueError("strata must map nonempty string names to nonempty string values")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON field: {name}")
        result[name] = value
    return result


class _InputValidator:
    def __init__(self) -> None:
        self.seen = set()
        self.document_clusters = {}
        self.document_cohorts = {}
        self.target_contracts = {}
        self.signal_contracts = {}

    def add(self, row: LabeledConfidence) -> None:
        if not isinstance(row, LabeledConfidence):
            raise ValueError("Every input row must be a LabeledConfidence instance")
        row.__post_init__()
        identity = (
            row.provider,
            row.document_id,
            row.unit_id,
            row.signal,
            row.granularity,
            row.target,
            row.cohort,
        )
        if identity in self.seen:
            raise ValueError("Duplicate unit/signal/target within a cohort")
        self.seen.add(identity)
        cluster = row.cluster_id or row.document_id
        if self.document_clusters.setdefault(row.document_id, cluster) != cluster:
            raise ValueError("Each document must belong to exactly one resampling cluster")
        if self.document_cohorts.setdefault(row.document_id, row.cohort) != row.cohort:
            raise ValueError("Each document must belong to exactly one cohort")
        contract = (row.target_kind, row.correctness_threshold)
        if self.target_contracts.setdefault((row.granularity, row.target), contract) != contract:
            raise ValueError("A named target must have consistent kind and correctness threshold")
        signal_key = (row.provider, row.signal, row.granularity, row.target)
        if self.signal_contracts.setdefault(signal_key, row.score_semantics) != row.score_semantics:
            raise ValueError("A signal/target must have consistent score semantics")


def _load_text(text: str) -> list[LabeledConfidence]:
    rows = []
    validator = _InputValidator()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line, object_pairs_hook=_unique_object)
            if not isinstance(value, dict):
                raise ValueError("Each line must be a JSON object")
            row = LabeledConfidence(**value)
            validator.add(row)
            rows.append(row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Line {line_number}: {exc}") from exc
    if not rows:
        raise ValueError("The labeled input contains no units")
    return rows


def load_labeled_confidence(path: Path) -> list[LabeledConfidence]:
    return _load_text(path.read_bytes().decode("utf-8"))


def _options(bin_edges, high_thresholds, false_alarm_rates, bootstrap_samples, seed) -> dict:
    edges = tuple(_number(x, "bin edge") for x in bin_edges)
    thresholds = tuple(_number(x, "high-confidence threshold") for x in high_thresholds)
    rates = tuple(_number(x, "false-alarm rate") for x in false_alarm_rates)
    if (
        len(edges) < 2
        or edges[0] != 0
        or edges[-1] != 1
        or any(a >= b for a, b in zip(edges, edges[1:], strict=False))
    ):
        raise ValueError("Bin edges must strictly increase from 0 to 1")
    for name, values in (("high-confidence thresholds", thresholds), ("false-alarm rates", rates)):
        if not values or len(set(values)) != len(values) or tuple(sorted(values)) != values:
            raise ValueError(f"{name} must be nonempty, unique and increasing")
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or (bootstrap_samples != 0 and bootstrap_samples < 20)
    ):
        raise ValueError("bootstrap_samples must be 0 (disabled) or at least 20")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return {
        "bin_edges": edges,
        "high_thresholds": thresholds,
        "false_alarm_rates": rates,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
    }


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _coverage(rows: list[LabeledConfidence]) -> dict:
    predictions = [r for r in rows if r.status != "omitted"]
    labeled = [r for r in predictions if r.correctness is not None]
    scored = [r for r in labeled if r.confidence is not None]
    with_confidence = sum(r.confidence is not None for r in predictions)
    binary = rows[0].target_kind == "binary"
    return {
        "documents": len({r.document_id for r in rows}),
        "prediction_documents": len({r.document_id for r in predictions}),
        "scored_documents": len({r.document_id for r in scored}),
        "predicted_units": len(predictions),
        "labeled_predictions": len(labeled),
        "unlabeled_predictions": len(predictions) - len(labeled),
        "predictions_with_confidence": with_confidence,
        "predictions_missing_confidence": len(predictions) - with_confidence,
        "scored_predictions": len(scored),
        "labeled_predictions_missing_confidence": len(labeled) - len(scored),
        "confidence_coverage": _safe_ratio(with_confidence, len(predictions)),
        "label_coverage": _safe_ratio(len(labeled), len(predictions)),
        "scored_coverage": _safe_ratio(len(scored), len(predictions)),
        "mean_correctness_all_labeled_predictions": (
            sum(r.correctness for r in labeled) / len(labeled) if labeled else None
        ),
        "correct_labeled_predictions": sum(r.correctness == 1 for r in labeled) if binary else None,
        "incorrect_labeled_predictions": sum(r.correctness == 0 for r in labeled) if binary else None,
        "reported_omitted_reference_units": sum(r.status == "omitted" for r in rows),
        "reported_spurious_predictions": sum(r.status == "spurious" for r in predictions),
        "omission_note": "Counts cover supplied records only; no reference recall denominator is inferred.",
    }


def _metric_values(metrics: dict) -> dict[str, float | None]:
    values = {"mean_correctness": metrics["mean_correctness"]}
    for key in ("auroc", "error_average_precision", "error_prevalence"):
        values[f"discrimination.{key}"] = metrics["discrimination"][key]
    values["discrimination.within_document.macro_auroc"] = metrics["discrimination"]["within_document"][
        "macro_auroc"
    ]
    for key in ("ece", "squared_calibration_error", "mse", "brier", "constant_baseline_mse", "skill"):
        values[f"calibration.{key}"] = metrics["calibration"][key]
    for index, row in enumerate(metrics["calibration"]["bins"]):
        for key in ("mean_confidence", "mean_correctness", "signed_gap"):
            values[f"calibration.bins.{index}.{key}"] = row[key]
    for index, row in enumerate(metrics["discrimination"]["error_recall_at_fpr"]):
        values[f"discrimination.error_recall_at_fpr.{index}.error_recall"] = row["error_recall"]
    for index, row in enumerate(metrics["high_confidence"]):
        for key in ("fraction_of_scored", "error_rate", "share_of_all_errors"):
            values[f"high_confidence.{index}.{key}"] = row[key]
    return values


def _quantile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _bootstrap(rows: list[LabeledConfidence], metrics: dict, kwargs: dict, samples: int, seed: int) -> dict:
    clusters = defaultdict(list)
    for row in rows:
        clusters[row.cluster_id or row.document_id].append(row)
    result = {
        "method": "cluster percentile bootstrap",
        "confidence_level": 0.95,
        "requested_replicates": samples,
        "seed": seed,
        "clusters": len(clusters),
        "cluster_unit": "cluster_id when supplied, otherwise document_id",
        "intervals": {},
    }
    if samples == 0 or len(clusters) < 2:
        result["status"] = "disabled" if samples == 0 else "insufficient_clusters"
        return result
    rng = random.Random(seed)
    populations = [clusters[key] for key in sorted(clusters)]
    draws = defaultdict(list)
    point_values = _metric_values(metrics)
    for _ in range(samples):
        observations = []
        for occurrence in range(len(populations)):
            for row in populations[rng.randrange(len(populations))]:
                if row.status != "omitted" and row.confidence is not None and row.correctness is not None:
                    observations.append((row.confidence, row.correctness, f"{occurrence}:{row.document_id}"))
        replicate = _metric_values(compute_metrics(observations, **kwargs))
        for key, value in replicate.items():
            if value is not None:
                draws[key].append(value)
    for key, point in point_values.items():
        values = sorted(draws[key])
        enough = len(values) >= 20 and point is not None
        result["intervals"][key] = {
            "estimate": point,
            "lower": _quantile(values, 0.025) if enough else None,
            "upper": _quantile(values, 0.975) if enough else None,
            "valid_replicates": len(values),
            "undefined_replicates": samples - len(values),
            "status": "ok" if enough else "insufficient_defined_replicates",
        }
    result["status"] = "computed"
    result["note"] = (
        "Intervals use defined replicates only. Inspect undefined counts for rare errors or empty bins. "
        "They are within-group intervals, not paired provider-difference intervals."
    )
    return result


def evaluate_confidence(
    rows: list[LabeledConfidence],
    *,
    bin_edges=DEFAULT_BIN_EDGES,
    high_thresholds=DEFAULT_THRESHOLDS,
    false_alarm_rates=DEFAULT_FALSE_ALARM_RATES,
    stratify: tuple[str, ...] = (),
    bootstrap_samples: int = 0,
    seed: int = 0,
) -> dict:
    options = _options(bin_edges, high_thresholds, false_alarm_rates, bootstrap_samples, seed)
    if not rows:
        raise ValueError("At least one labeled input record is required")
    validator = _InputValidator()
    for row in rows:
        validator.add(row)
    if len(set(stratify)) != len(stratify) or any(not isinstance(k, str) or not k.strip() for k in stratify):
        raise ValueError("stratify names must be unique, nonempty strings")
    for key in stratify:
        if any(key not in row.strata for row in rows):
            raise ValueError(f"Every record must supply requested stratum {key}")
    groups = defaultdict(list)
    for row in rows:
        base = (
            row.provider,
            row.signal,
            row.granularity,
            row.target,
            row.target_kind,
            row.score_semantics,
            row.cohort,
            row.correctness_threshold,
        )
        groups[(*base, ())].append(row)
        for key in stratify:
            groups[(*base, ((key, row.strata[key]),))].append(row)
    reports = []
    for group_key, members in sorted(groups.items(), key=lambda pair: repr(pair[0])):
        provider, signal, granularity, target, kind, semantics, cohort, threshold, stratum = group_key
        kwargs = {k: options[k] for k in ("bin_edges", "high_thresholds", "false_alarm_rates")}
        kwargs.update(target_kind=kind, correctness_threshold=threshold, calibration=semantics != "ranking")
        observations = [
            (r.confidence, r.correctness, r.document_id)
            for r in members
            if r.status != "omitted" and r.confidence is not None and r.correctness is not None
        ]
        metrics = compute_metrics(observations, **kwargs)
        reports.append(
            {
                "provider": provider,
                "signal": signal,
                "granularity": granularity,
                "target": target,
                "target_kind": kind,
                "score_semantics": semantics,
                "cohort": cohort,
                "correctness_threshold": threshold,
                "stratum": dict(stratum),
                "coverage": _coverage(members),
                "metrics": metrics,
                "uncertainty": _bootstrap(members, metrics, kwargs, bootstrap_samples, seed),
            }
        )
    return {
        "schema_version": 1,
        "evaluation": "labeled_native_confidence",
        "configuration": {**options, "stratify": list(stratify)},
        "input_records": len(rows),
        "groups": reports,
        "notes": [
            "Confidence metrics use emitted units with both numeric confidence and a correctness label.",
            "Omissions and missing labels/scores are counted separately, never assigned artificial scores.",
            "Cohorts and signal/target combinations are not pooled. Strata are separate one-axis breakdowns.",
            "Error rates, AP and Brier depend on parser outcomes; no single composite ranking is computed.",
            "Input must already be aligned to verified references; this evaluator does not perform matching.",
        ],
    }


def evaluate_file(path: Path, **kwargs) -> dict:
    snapshot = path.read_bytes()
    result = evaluate_confidence(_load_text(snapshot.decode("utf-8")), **kwargs)
    result["input_sha256"] = hashlib.sha256(snapshot).hexdigest()
    return result
