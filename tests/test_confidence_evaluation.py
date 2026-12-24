import hashlib
import json
from dataclasses import asdict

import pytest

from carp import confidence_evaluation as evaluation
from carp.confidence_evaluation import (
    LabeledConfidence,
    evaluate_confidence,
    evaluate_file,
    load_labeled_confidence,
)


def record(**changes):
    fields = {
        "provider": "synthetic-parser",
        "document_id": "document-a",
        "unit_id": "word-a",
        "signal": "ocr-confidence",
        "granularity": "word",
        "target": "exact-match",
        "target_kind": "binary",
        "score_semantics": "probability_correct",
        "cohort": "challenge",
        "confidence": 0.9,
        "correctness": 1,
    }
    fields.update(changes)
    return LabeledConfidence(**fields)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": True},
        {"confidence": "0.9"},
        {"confidence": float("nan")},
        {"confidence": float("inf")},
        {"confidence": -0.01},
        {"confidence": 1.01},
        {"correctness": False},
        {"correctness": "1"},
        {"correctness": float("nan")},
        {"correctness": 0.5},
        {"target_kind": "unknown"},
        {"score_semantics": "expected_correctness"},
        {"target_kind": "graded", "score_semantics": "probability_correct"},
        {"correctness_threshold": 0.5},
        {"document_id": " "},
        {"strata": {"origin": 1}},
        {"cluster_id": ""},
    ],
)
def test_input_rejects_invalid_scores_or_contracts(changes):
    with pytest.raises(ValueError):
        record(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "omitted", "correctness": 0, "confidence": 0.0},
        {"status": "omitted", "correctness": None, "confidence": None},
        {"status": "spurious", "correctness": 1},
        {"status": "unknown"},
    ],
)
def test_missing_prediction_and_spurious_contracts_are_explicit(changes):
    with pytest.raises(ValueError):
        record(**changes)


def test_jsonl_rejects_unknown_fields_without_echoing_private_values(tmp_path):
    fields = asdict(record())
    fields["text"] = "PRIVATE_SYNTHETIC_TEXT"
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps(fields), encoding="utf-8")

    with pytest.raises(ValueError, match="Line 1") as raised:
        load_labeled_confidence(path)

    assert "PRIVATE_SYNTHETIC_TEXT" not in str(raised.value)


@pytest.mark.parametrize("nested", [False, True])
def test_jsonl_rejects_duplicate_keys_including_strata(tmp_path, nested):
    payload = json.dumps(asdict(record(strata={"origin": "digital"})))
    payload = (
        payload.replace('"origin": "digital"', '"origin": "digital", "origin": "scan"')
        if nested
        else payload.replace('"confidence": 0.9', '"confidence": 0.9, "confidence": 0.1')
    )
    path = tmp_path / "labels.jsonl"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate JSON field"):
        load_labeled_confidence(path)


@pytest.mark.parametrize("payload", ["", " \n\n", "[]\n", "null\n"])
def test_jsonl_requires_nonempty_object_records(tmp_path, payload):
    path = tmp_path / "labels.jsonl"
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError):
        load_labeled_confidence(path)


@pytest.mark.parametrize(
    "rows",
    [
        [record(), record()],
        [record(), record(unit_id="word-b", cohort="control")],
        [record(cluster_id="family-a"), record(unit_id="word-b", cluster_id="family-b")],
        [
            record(),
            record(document_id="document-b", target_kind="graded", score_semantics="expected_correctness"),
        ],
        [
            record(target_kind="graded", score_semantics="expected_correctness", correctness_threshold=0.8),
            record(
                document_id="document-b",
                target_kind="graded",
                score_semantics="expected_correctness",
                correctness_threshold=0.9,
            ),
        ],
        [record(), record(document_id="document-b", score_semantics="ranking")],
    ],
)
def test_file_and_in_memory_entry_points_reject_inconsistent_records(tmp_path, rows):
    path = tmp_path / "labels.jsonl"
    write_rows(path, rows)

    with pytest.raises(ValueError):
        load_labeled_confidence(path)
    with pytest.raises(ValueError):
        evaluate_confidence(rows)


def test_missing_scores_labels_and_reference_omissions_have_distinct_denominators():
    rows = [
        record(),
        record(unit_id="word-b", confidence=None, correctness=0),
        record(unit_id="word-c", confidence=0.5, correctness=None),
        record(unit_id="word-d", confidence=None, correctness=None),
        record(unit_id="reference-e", confidence=None, correctness=0, status="omitted"),
        record(unit_id="word-f", confidence=0.95, correctness=0, status="spurious"),
    ]

    group = evaluate_confidence(rows)["groups"][0]
    coverage = group["coverage"]
    assert coverage["predicted_units"] == 5
    assert coverage["labeled_predictions"] == 3
    assert coverage["unlabeled_predictions"] == 2
    assert coverage["predictions_with_confidence"] == 3
    assert coverage["predictions_missing_confidence"] == 2
    assert coverage["scored_predictions"] == 2
    assert coverage["labeled_predictions_missing_confidence"] == 1
    assert coverage["confidence_coverage"] == pytest.approx(0.6)
    assert coverage["label_coverage"] == pytest.approx(0.6)
    assert coverage["scored_coverage"] == pytest.approx(0.4)
    assert coverage["mean_correctness_all_labeled_predictions"] == pytest.approx(1 / 3)
    assert coverage["correct_labeled_predictions"] == 1
    assert coverage["incorrect_labeled_predictions"] == 2
    assert coverage["reported_omitted_reference_units"] == 1
    assert coverage["reported_spurious_predictions"] == 1
    assert group["metrics"]["n"] == 2
    assert group["metrics"]["mean_correctness"] == 0.5
    assert group["metrics"]["calibration"]["brier"] == pytest.approx(0.45625)


def test_provider_signal_and_cohort_combinations_are_never_pooled():
    rows = [
        record(),
        record(provider="another-parser"),
        record(signal="another-confidence"),
        record(document_id="control-document", cohort="control"),
    ]

    report = evaluate_confidence(rows)

    assert len(report["groups"]) == 4
    assert all(group["metrics"]["n"] == 1 for group in report["groups"])
    assert {g["cohort"] for g in report["groups"]} == {"challenge", "control"}


def test_requested_strata_are_one_axis_breakdowns_with_an_overall_group():
    rows = [
        record(strata={"origin": "digital", "quality": "clean"}),
        record(document_id="document-b", strata={"origin": "scan", "quality": "hard"}),
        record(document_id="document-c", cohort="control", strata={"origin": "digital", "quality": "clean"}),
    ]

    groups = evaluate_confidence(rows, stratify=("origin", "quality"))["groups"]

    assert len(groups) == 8
    assert all(len(group["stratum"]) <= 1 for group in groups)
    overall = {group["cohort"]: group for group in groups if not group["stratum"]}
    assert overall["challenge"]["metrics"]["n"] == 2
    assert overall["control"]["metrics"]["n"] == 1


def test_unknown_or_duplicate_stratification_is_rejected():
    rows = [record(strata={"origin": "digital"})]

    with pytest.raises(ValueError):
        evaluate_confidence(rows, stratify=("missing",))
    with pytest.raises(ValueError):
        evaluate_confidence(rows, stratify=("origin", "origin"))


def test_bootstrap_keeps_template_families_together_and_is_reproducible():
    rows = []
    for document, family, scores in [
        ("a", "family-a", (0.8, 0.2)),
        ("b", "family-a", (0.6, 0.4)),
        ("c", "family-b", (0.3, 0.7)),
        ("d", "family-b", (0.1, 0.9)),
    ]:
        rows.extend(
            [
                record(document_id=document, cluster_id=family, unit_id="correct", confidence=scores[0]),
                record(
                    document_id=document,
                    cluster_id=family,
                    unit_id="error",
                    confidence=scores[1],
                    correctness=0,
                ),
            ]
        )
    options = {"bootstrap_samples": 100, "seed": 7, "bin_edges": (0, 0.5, 1)}

    first = evaluate_confidence(rows, **options)
    second = evaluate_confidence(rows, **options)

    assert first == second
    uncertainty = first["groups"][0]["uncertainty"]
    assert uncertainty["clusters"] == 2
    assert uncertainty["status"] == "computed"
    interval = uncertainty["intervals"]["discrimination.within_document.macro_auroc"]
    assert interval["estimate"] == 0.5
    assert interval["lower"] == 0
    assert interval["upper"] == 1
    assert interval["valid_replicates"] == 100
    assert interval["undefined_replicates"] == 0
    bin_interval = uncertainty["intervals"]["calibration.bins.0.mean_correctness"]
    assert bin_interval["lower"] == 0
    assert bin_interval["upper"] == 1


def test_bootstrap_reports_undefined_replicates_instead_of_imputing_auc():
    rows = [record(confidence=0.9), record(document_id="document-b", confidence=0.8, correctness=0)]

    group = evaluate_confidence(rows, bootstrap_samples=100, seed=7, bin_edges=(0, 0.85, 1))["groups"][0]
    interval = group["uncertainty"]["intervals"]["discrimination.auroc"]

    assert interval["estimate"] == 1
    assert interval["lower"] == interval["upper"] == 1
    assert 20 <= interval["valid_replicates"] < 100
    assert interval["valid_replicates"] + interval["undefined_replicates"] == 100
    assert interval["status"] == "ok"
    bin_interval = group["uncertainty"]["intervals"]["calibration.bins.0.mean_correctness"]
    assert 0 < bin_interval["undefined_replicates"] < 100
    json.dumps(group, allow_nan=False)


def test_bootstrap_does_not_publish_interval_with_too_few_defined_replicates():
    rows = [record(), record(document_id="document-b", confidence=0.8, correctness=0)]

    interval = evaluate_confidence(rows, bootstrap_samples=20, seed=7)["groups"][0]["uncertainty"][
        "intervals"
    ]["discrimination.auroc"]

    assert interval["valid_replicates"] < 20
    assert interval["lower"] is None
    assert interval["upper"] is None
    assert interval["status"] == "insufficient_defined_replicates"


def test_bootstrap_includes_clusters_without_scorable_predictions():
    rows = [
        record(),
        record(document_id="document-b", confidence=None),
        record(document_id="document-c", confidence=None, correctness=0, status="omitted"),
    ]

    group = evaluate_confidence(rows, bootstrap_samples=100, seed=7)["groups"][0]

    assert group["coverage"]["scored_documents"] == 1
    assert group["uncertainty"]["clusters"] == 3
    interval = group["uncertainty"]["intervals"]["calibration.mse"]
    assert 0 < interval["valid_replicates"] < 100
    assert interval["undefined_replicates"] > 0


def test_single_cluster_reports_insufficient_uncertainty_support():
    rows = [record(), record(unit_id="word-b", confidence=0.2, correctness=0)]

    uncertainty = evaluate_confidence(rows, bootstrap_samples=100)["groups"][0]["uncertainty"]

    assert uncertainty["status"] == "insufficient_clusters"
    assert uncertainty["intervals"] == {}


@pytest.mark.parametrize(
    "options",
    [
        {"bin_edges": (0.1, 0.5, 1)},
        {"bin_edges": (0, 0.5, 0.5, 1)},
        {"bin_edges": (0, float("nan"), 1)},
        {"high_thresholds": (0.9, 0.9)},
        {"false_alarm_rates": (0.1, 0.01)},
        {"bootstrap_samples": 1},
        {"bootstrap_samples": -1},
        {"bootstrap_samples": True},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_report_options_fail_explicitly(options):
    with pytest.raises(ValueError):
        evaluate_confidence([record()], **options)


def test_provenance_hashes_evaluated_bytes_and_report_does_not_echo_unit_payloads(tmp_path):
    path = tmp_path / "private-input-name.jsonl"
    write_rows(path, [record(document_id="PRIVATE_DOCUMENT_ID", unit_id="PRIVATE_UNIT_ID")])
    input_bytes = path.read_bytes()

    report = evaluate_file(path)
    serialized = json.dumps(report, allow_nan=False)

    assert report["input_sha256"] == hashlib.sha256(input_bytes).hexdigest()
    assert "PRIVATE_DOCUMENT_ID" not in serialized
    assert "PRIVATE_UNIT_ID" not in serialized
    assert str(path) not in serialized


def test_provenance_does_not_hash_a_later_version_of_the_input(tmp_path, monkeypatch):
    path = tmp_path / "labels.jsonl"
    write_rows(path, [record()])
    original_bytes = path.read_bytes()
    original_loader = evaluation.load_labeled_confidence

    def mutate_after_loading(input_path):
        rows = original_loader(input_path)
        write_rows(input_path, [record(confidence=0.1)])
        return rows

    monkeypatch.setattr(evaluation, "load_labeled_confidence", mutate_after_loading)

    report = evaluate_file(path)

    assert report["input_sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert report["groups"][0]["metrics"]["calibration"]["brier"] == pytest.approx(0.01)
