from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from itertools import groupby
from math import fsum, isfinite, sqrt

Observation = tuple[float, float, str]
ScoreGroup = tuple[float, int, int]


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _score_groups(values: Sequence[tuple[float, bool]]) -> list[ScoreGroup]:
    groups = []
    for confidence, members in groupby(sorted(values), key=lambda value: value[0]):
        correct = incorrect = 0
        for _, is_correct in members:
            if is_correct:
                correct += 1
            else:
                incorrect += 1
        groups.append((confidence, correct, incorrect))
    return groups


def _auroc(groups: Sequence[ScoreGroup], correct: int, incorrect: int) -> float | None:
    if not correct or not incorrect:
        return None
    below = 0
    contributions = []
    for _, group_correct, group_incorrect in groups:
        contributions.append(group_correct * (below + 0.5 * group_incorrect))
        below += group_incorrect
    return fsum(contributions) / (correct * incorrect)


def _average_precision(groups: Sequence[ScoreGroup], incorrect: int) -> float | None:
    if not incorrect:
        return None
    seen = errors = 0
    contributions = []
    for _, group_correct, group_incorrect in groups:
        seen += group_correct + group_incorrect
        errors += group_incorrect
        contributions.append(group_incorrect * errors / seen)
    return fsum(contributions) / incorrect


def _recall_points(
    groups: Sequence[ScoreGroup], correct: int, incorrect: int, rates: Sequence[float]
) -> list[dict]:
    points = []
    for rate in rates:
        threshold = None
        flagged_correct = flagged_errors = 0
        if correct and incorrect:
            seen_correct = seen_errors = 0
            for confidence, group_correct, group_incorrect in groups:
                seen_correct += group_correct
                seen_errors += group_incorrect
                if seen_correct / correct > rate:
                    break
                if seen_errors > flagged_errors:
                    threshold = confidence
                    flagged_correct = seen_correct
                    flagged_errors = seen_errors
        points.append(
            {
                "max_false_alarm_rate": rate,
                "threshold": threshold,
                "flagged_correct": flagged_correct,
                "flagged_errors": flagged_errors,
                "actual_false_alarm_rate": _ratio(flagged_correct, correct),
                "error_recall": flagged_errors / incorrect if correct and incorrect else None,
            }
        )
    return points


def _distribution(values: Sequence[float]) -> dict:
    ordered = sorted(values)
    count = len(ordered)
    mean = _ratio(fsum(ordered), count)

    def quantile(fraction: float) -> float | None:
        if not count:
            return None
        position = (count - 1) * fraction
        lower = int(position)
        remainder = position - lower
        return ordered[lower] + remainder * (ordered[min(lower + 1, count - 1)] - ordered[lower])

    return {
        "count": count,
        "min": ordered[0] if count else None,
        "max": ordered[-1] if count else None,
        "mean": mean,
        "stddev": sqrt(fsum((value - mean) ** 2 for value in ordered) / count) if count else None,
        "quantiles": {f"p{percent:02}": quantile(percent / 100) for percent in (5, 25, 50, 75, 95)},
        "exact_zero": ordered.count(0.0),
        "exact_one": ordered.count(1.0),
        "distinct_values": len(set(ordered)),
    }


def _validate_options(
    bin_edges: Sequence[float],
    high_thresholds: Sequence[float],
    false_alarm_rates: Sequence[float],
    target_kind: str,
    correctness_threshold: float | None,
) -> None:
    if target_kind not in {"binary", "graded"}:
        raise ValueError("target_kind must be binary or graded")
    if len(bin_edges) < 2 or bin_edges[0] != 0 or bin_edges[-1] != 1:
        raise ValueError("bin_edges must span [0, 1]")
    for values in (bin_edges, high_thresholds, false_alarm_rates):
        if any(isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError("Metric boundaries and thresholds must be finite values in [0, 1]")
    if any(left >= right for left, right in zip(bin_edges, bin_edges[1:], strict=False)):
        raise ValueError("bin_edges must be strictly increasing")
    if correctness_threshold is not None and (
        target_kind != "graded"
        or isinstance(correctness_threshold, bool)
        or not isfinite(correctness_threshold)
        or not 0 <= correctness_threshold <= 1
    ):
        raise ValueError("correctness_threshold must be in [0, 1] and requires a graded target")


def compute_metrics(
    observations: Sequence[Observation],
    *,
    bin_edges: Sequence[float],
    high_thresholds: Sequence[float],
    false_alarm_rates: Sequence[float],
    target_kind: str = "binary",
    correctness_threshold: float | None = None,
    calibration: bool = True,
) -> dict:
    _validate_options(bin_edges, high_thresholds, false_alarm_rates, target_kind, correctness_threshold)
    n = len(observations)
    documents = {document for _, _, document in observations}
    binary_target = target_kind == "binary" or correctness_threshold is not None

    def is_correct(value: float) -> bool:
        return value == 1 if target_kind == "binary" else value >= correctness_threshold

    labelled = (
        [(confidence, is_correct(value)) for confidence, value, _ in observations] if binary_target else []
    )
    correct = sum(label for _, label in labelled) if binary_target else None
    incorrect = n - correct if binary_target else None
    groups = _score_groups(labelled)
    per_document = defaultdict(list)
    if binary_target:
        for confidence, value, document in observations:
            per_document[document].append((confidence, is_correct(value)))
    document_aurocs = []
    for values in per_document.values():
        document_correct = sum(label for _, label in values)
        auc = _auroc(_score_groups(values), document_correct, len(values) - document_correct)
        if auc is not None:
            document_aurocs.append(auc)
    discrimination = {
        "auroc": _auroc(groups, correct, incorrect) if binary_target else None,
        "error_average_precision": _average_precision(groups, incorrect) if binary_target else None,
        "error_prevalence": _ratio(incorrect, n) if binary_target else None,
        "error_recall_at_fpr": _recall_points(groups, correct or 0, incorrect or 0, false_alarm_rates),
        "within_document": {
            "macro_auroc": _ratio(fsum(document_aurocs), len(document_aurocs)),
            "eligible_documents": len(document_aurocs),
            "total_documents": len(documents),
        },
        "reason": (
            "graded_target_requires_correctness_threshold"
            if not binary_target
            else "no_scored_units"
            if not n
            else "auroc_and_fpr_recall_require_both_outcomes"
            if not correct or not incorrect
            else None
        ),
    }

    bin_values = [[] for _ in range(len(bin_edges) - 1)]
    for confidence, value, _ in observations:
        index = min(bisect_right(bin_edges, confidence) - 1, len(bin_values) - 1)
        bin_values[index].append((confidence, value))
    bins = []
    for index, values in enumerate(bin_values):
        count = len(values)
        mean_confidence = _ratio(fsum(confidence for confidence, _ in values), count)
        mean_correctness = _ratio(fsum(value for _, value in values), count)
        gap = mean_confidence - mean_correctness if count and calibration else None
        bin_correct = sum(is_correct(value) for _, value in values) if binary_target else None
        bins.append(
            {
                "lower": bin_edges[index],
                "upper": bin_edges[index + 1],
                "upper_inclusive": index == len(bin_values) - 1,
                "count": count,
                "mean_confidence": mean_confidence,
                "mean_correctness": mean_correctness,
                "correct_count": bin_correct,
                "error_count": count - bin_correct if binary_target else None,
                "signed_gap": gap,
                "absolute_gap": abs(gap) if gap is not None else None,
                "squared_gap": gap**2 if gap is not None else None,
            }
        )
    mean_correctness = _ratio(fsum(value for _, value, _ in observations), n)
    mse = (
        _ratio(fsum((confidence - value) ** 2 for confidence, value, _ in observations), n)
        if calibration
        else None
    )
    baseline = (
        fsum((value - mean_correctness) ** 2 for _, value, _ in observations) / n
        if n and calibration
        else None
    )
    calibration_result = {
        "ece": fsum(b["count"] * b["absolute_gap"] for b in bins if b["count"]) / n
        if n and calibration
        else None,
        "squared_calibration_error": fsum(b["count"] * b["squared_gap"] for b in bins if b["count"]) / n
        if n and calibration
        else None,
        "bins": bins,
        "mse": mse,
        "brier": mse if target_kind == "binary" else None,
        "constant_baseline_mse": baseline,
        "skill": 1 - mse / baseline if baseline else None,
        "reason": "ranking_score_has_no_probability_claim"
        if not calibration
        else "no_scored_units"
        if not n
        else None,
        "skill_reason": "no_correctness_variation" if n and calibration and baseline == 0 else None,
    }
    high_confidence = []
    for threshold in high_thresholds:
        retained = [(confidence, value) for confidence, value, _ in observations if confidence >= threshold]
        count = len(retained)
        errors = sum(not is_correct(value) for _, value in retained) if binary_target else None
        high_confidence.append(
            {
                "threshold": threshold,
                "count": count,
                "fraction_of_scored": _ratio(count, n),
                "incorrect_count": errors,
                "error_rate": _ratio(errors, count) if binary_target else None,
                "share_of_all_errors": _ratio(errors, incorrect) if binary_target else None,
            }
        )
    distribution = _distribution([confidence for confidence, _, _ in observations])
    distribution["correct"] = (
        _distribution([score for score, label in labelled if label]) if binary_target else None
    )
    distribution["incorrect"] = (
        _distribution([score for score, label in labelled if not label]) if binary_target else None
    )
    return {
        "n": n,
        "documents": len(documents),
        "mean_correctness": mean_correctness,
        "correct_count": correct,
        "error_count": incorrect,
        "discrimination": discrimination,
        "calibration": calibration_result,
        "high_confidence": high_confidence,
        "distribution": distribution,
    }
