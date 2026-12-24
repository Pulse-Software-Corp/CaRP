import json

import pytest

from carp.metrics import compute_metrics


def evaluate(observations, **kwargs):
    options = {
        "bin_edges": [0.0, 0.5, 1.0],
        "high_thresholds": [0.9, 0.95, 0.99, 1.0],
        "false_alarm_rates": [0.01, 0.05, 0.1],
    }
    options.update(kwargs)
    return compute_metrics(observations, **options)


@pytest.mark.parametrize(
    ("correct", "confidence", "expected_brier", "expected_ece", "baseline"),
    [(99, 0.95, 0.0115, 0.04, 0.0099), (80, 0.8, 0.16, 0.0, 0.16)],
)
def test_brier_and_calibration_measure_different_properties(
    correct, confidence, expected_brier, expected_ece, baseline
):
    observations = [(confidence, 1.0, "synthetic")] * correct + [(confidence, 0.0, "synthetic")] * (
        100 - correct
    )

    result = evaluate(observations)

    assert result["calibration"]["brier"] == pytest.approx(expected_brier)
    assert result["calibration"]["mse"] == pytest.approx(expected_brier)
    assert result["calibration"]["ece"] == pytest.approx(expected_ece)
    assert result["calibration"]["constant_baseline_mse"] == pytest.approx(baseline)
    assert result["discrimination"]["auroc"] == pytest.approx(0.5)
    assert result["discrimination"]["error_average_precision"] == pytest.approx((100 - correct) / 100)


def test_auroc_uses_all_correct_incorrect_pairs():
    result = evaluate([(0.95, 1, "a"), (0.8, 1, "a"), (0.9, 0, "a"), (0.3, 0, "a")])

    assert result["discrimination"]["auroc"] == pytest.approx(0.75)
    assert result["discrimination"]["error_average_precision"] == pytest.approx(5 / 6)
    assert result["discrimination"]["error_prevalence"] == pytest.approx(0.5)


def test_tied_scores_have_half_auc_credit_and_one_precision_recall_step():
    observations = [(0.1, 0, "a"), (0.3, 1, "a"), (0.3, 0, "a"), (0.8, 1, "a")]

    forward = evaluate(observations)["discrimination"]
    reverse = evaluate(list(reversed(observations)))["discrimination"]

    assert forward["auroc"] == pytest.approx(3.5 / 4)
    assert forward["error_average_precision"] == pytest.approx(5 / 6)
    assert forward == reverse


def test_auc_does_not_improve_just_by_repeating_correct_words():
    correct = [(score, 1, "a") for score in [0.9, 0.7, 0.4]]
    errors = [(0.8, 0, "a"), (0.1, 0, "a")]

    balanced = evaluate(correct + errors)["discrimination"]
    imbalanced = evaluate(correct * 20 + errors)["discrimination"]

    assert balanced["auroc"] == imbalanced["auroc"] == pytest.approx(4 / 6)
    assert balanced["error_average_precision"] == pytest.approx(0.75)
    assert imbalanced["error_average_precision"] == pytest.approx(0.5 + 1 / 42)
    assert imbalanced["error_prevalence"] == pytest.approx(2 / 62)


def test_false_alarm_limit_never_splits_a_tied_group():
    observations = [(0.2, 0, "a"), (0.3, 0, "a")] + [(0.3, 1, "a")] * 2
    observations += [(0.9, 1, "a")] * 18

    operating_points = evaluate(observations)["discrimination"]["error_recall_at_fpr"]
    five_percent = next(p for p in operating_points if p["max_false_alarm_rate"] == 0.05)
    ten_percent = next(p for p in operating_points if p["max_false_alarm_rate"] == 0.1)

    assert five_percent["threshold"] == 0.2
    assert five_percent["flagged_correct"] == 0
    assert five_percent["flagged_errors"] == 1
    assert five_percent["actual_false_alarm_rate"] == 0
    assert five_percent["error_recall"] == pytest.approx(0.5)
    assert ten_percent["threshold"] == 0.3
    assert ten_percent["flagged_correct"] == 2
    assert ten_percent["flagged_errors"] == 2
    assert ten_percent["actual_false_alarm_rate"] == pytest.approx(0.1)
    assert ten_percent["error_recall"] == 1


def test_constant_confidence_can_only_flag_none_under_small_false_alarm_limit():
    result = evaluate([(0.9, 1, "a")] * 90 + [(0.9, 0, "a")] * 10)

    for point in result["discrimination"]["error_recall_at_fpr"]:
        assert point["threshold"] is None
        assert point["flagged_correct"] == 0
        assert point["flagged_errors"] == 0
        assert point["error_recall"] == 0
        assert point["actual_false_alarm_rate"] == 0


def test_equal_recall_operating_points_choose_fewer_false_alarms():
    result = evaluate([(0.1, 0, "a"), (0.2, 1, "a"), (0.3, 1, "a")], false_alarm_rates=[1.0])

    point = result["discrimination"]["error_recall_at_fpr"][0]
    assert point["error_recall"] == 1
    assert point["threshold"] == 0.1
    assert point["flagged_correct"] == 0
    assert point["actual_false_alarm_rate"] == 0


def test_bins_include_zero_and_one_without_double_counting_boundaries():
    result = evaluate([(0.0, 0, "a"), (0.25, 1, "a"), (0.5, 0, "a"), (1.0, 1, "a")])

    first, last = result["calibration"]["bins"]
    assert (first["lower"], first["upper"], first["upper_inclusive"]) == (0, 0.5, False)
    assert (last["lower"], last["upper"], last["upper_inclusive"]) == (0.5, 1, True)
    assert [first["count"], last["count"]] == [2, 2]
    assert first["mean_confidence"] == pytest.approx(0.125)
    assert last["mean_confidence"] == pytest.approx(0.75)
    assert first["mean_correctness"] == last["mean_correctness"] == 0.5
    assert first["signed_gap"] == pytest.approx(-0.375)
    assert last["signed_gap"] == pytest.approx(0.25)
    assert first["error_count"] == last["error_count"] == 1
    assert first["correct_count"] == last["correct_count"] == 1
    assert result["calibration"]["ece"] == pytest.approx(0.3125)
    assert result["calibration"]["squared_calibration_error"] == pytest.approx(0.1015625)
    assert result["calibration"]["mse"] == pytest.approx(0.203125)
    assert result["calibration"]["skill"] == pytest.approx(0.1875)


def test_empty_bins_remain_visible_with_undefined_means():
    result = evaluate([(0, 0, "a"), (1, 1, "a")], bin_edges=[0, 0.2, 0.4, 0.6, 0.8, 1])

    assert [b["count"] for b in result["calibration"]["bins"]] == [1, 0, 0, 0, 1]
    for bin_result in result["calibration"]["bins"][1:-1]:
        assert bin_result["mean_confidence"] is None
        assert bin_result["mean_correctness"] is None
        assert bin_result["absolute_gap"] is None
    assert result["calibration"]["ece"] == 0
    assert result["calibration"]["brier"] == 0
    json.dumps(result, allow_nan=False)


def test_high_confidence_error_rates_keep_the_two_denominators_distinct():
    observations = [(score, 0, "a") for score in [0.95, 0.99, 0.8, 0.2]]
    observations += [(score, 1, "a") for score in [0.95, 0.99, 0.91, 0.92, 0.8, 0.7]]
    result = evaluate(observations)
    at_ninety, at_ninety_five, _, at_one = result["high_confidence"]

    assert at_ninety["count"] == 6
    assert at_ninety["fraction_of_scored"] == pytest.approx(0.6)
    assert at_ninety["incorrect_count"] == 2
    assert at_ninety["error_rate"] == pytest.approx(2 / 6)
    assert at_ninety["share_of_all_errors"] == pytest.approx(2 / 4)
    assert at_ninety_five["count"] == 4
    assert at_ninety_five["incorrect_count"] == 2
    assert at_one["count"] == 0
    assert at_one["error_rate"] is None
    assert at_one["share_of_all_errors"] == 0


def test_within_document_auc_is_macro_average_of_eligible_documents():
    observations = [(0.9, 1, "mixed-a"), (0.1, 0, "mixed-a")]
    observations += [(0.1, 1, "mixed-b")] + [(score, 0, "mixed-b") for score in [0.7, 0.8, 0.9]]
    observations += [(0.9, 1, "all-correct")] * 2 + [(0.1, 0, "all-wrong")] * 2

    within = evaluate(observations)["discrimination"]["within_document"]

    assert within["total_documents"] == 4
    assert within["eligible_documents"] == 2
    assert within["macro_auroc"] == pytest.approx(0.5)


@pytest.mark.parametrize(("label", "expected_ap"), [(1, None), (0, 1.0)])
def test_single_class_does_not_claim_auc_or_false_alarm_operating_point(label, expected_ap):
    result = evaluate([(0.2, label, "a"), (0.8, label, "a")])

    assert result["discrimination"]["auroc"] is None
    assert result["discrimination"]["error_average_precision"] == expected_ap
    assert result["discrimination"]["within_document"]["macro_auroc"] is None
    assert result["calibration"]["constant_baseline_mse"] == 0
    assert result["calibration"]["skill"] is None
    for point in result["discrimination"]["error_recall_at_fpr"]:
        assert point["error_recall"] is None
    if label == 1:
        assert result["high_confidence"][0]["share_of_all_errors"] is None
    json.dumps(result, allow_nan=False)


def test_empty_cohort_has_no_fabricated_accuracy_or_metrics():
    result = evaluate([])

    assert result["n"] == 0
    assert result["documents"] == 0
    assert result["mean_correctness"] is None
    assert result["discrimination"]["auroc"] is None
    assert result["discrimination"]["error_average_precision"] is None
    assert result["calibration"]["ece"] is None
    assert result["calibration"]["brier"] is None
    assert all(b["count"] == 0 for b in result["calibration"]["bins"])
    json.dumps(result, allow_nan=False)


def test_graded_threshold_changes_error_labels_but_not_calibration_target():
    observations = [(0.2, 0.4, "a"), (0.9, 0.8, "a")]
    result = evaluate(observations, target_kind="graded", correctness_threshold=0.75)

    assert result["mean_correctness"] == pytest.approx(0.6)
    assert result["correct_count"] == result["error_count"] == 1
    assert result["discrimination"]["auroc"] == 1
    assert result["calibration"]["brier"] is None
    assert result["calibration"]["mse"] == pytest.approx(0.025)
    assert result["calibration"]["ece"] == pytest.approx(0.15)
    assert result["calibration"]["constant_baseline_mse"] == pytest.approx(0.04)
    assert result["calibration"]["skill"] == pytest.approx(0.375)


def test_graded_without_threshold_does_not_invent_binary_error_metrics():
    result = evaluate([(0.2, 0.4, "a"), (0.9, 0.8, "a")], target_kind="graded")

    assert result["correct_count"] is None
    assert result["error_count"] is None
    assert result["discrimination"]["auroc"] is None
    assert result["discrimination"]["error_average_precision"] is None
    assert result["calibration"]["mse"] == pytest.approx(0.025)
    assert all(h["error_rate"] is None for h in result["high_confidence"])
    json.dumps(result, allow_nan=False)


def test_ranking_scores_retain_association_bins_without_probability_claims():
    result = evaluate([(0.2, 0, "a"), (0.9, 1, "a")], calibration=False)

    assert result["discrimination"]["auroc"] == 1
    assert result["calibration"]["ece"] is None
    assert result["calibration"]["squared_calibration_error"] is None
    assert result["calibration"]["mse"] is None
    assert result["calibration"]["brier"] is None
    assert result["calibration"]["skill"] is None
    assert [b["mean_correctness"] for b in result["calibration"]["bins"]] == [0, 1]
    assert all(b["signed_gap"] is None for b in result["calibration"]["bins"])
