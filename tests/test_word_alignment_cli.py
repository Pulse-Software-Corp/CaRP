import json

import pytest

from carp import cli
from carp.confidence_evaluation import evaluate_file
from carp.word_alignment_io import label_document, label_file


def document(**changes):
    result = {
        "provider": "synthetic-parser",
        "document_id": "document-a",
        "signal": "native-ocr",
        "cohort": "challenge",
        "annotated_pages": [1],
        "references": [{"region_id": "paragraph-a", "page": 1, "text": "cat on mat"}],
        "words": [
            {"unit_id": "word-a", "page": 1, "text": "cat", "confidence": 0.95},
            {"unit_id": "word-b", "page": 1, "text": "on", "confidence": None},
            {"unit_id": "word-c", "page": 1, "text": "hat", "confidence": 0.90},
        ],
    }
    return result | changes


def write_input(tmp_path, documents):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in documents), encoding="utf-8")
    return source


def test_confidence_is_attached_after_matching_and_missing_scores_do_not_remove_words():
    first = document()
    second = document(words=[{**word, "confidence": 0.1} for word in first["words"]])
    result = label_document(first)
    changed = label_document(second)
    assert result["alignment"] == changed["alignment"]
    assert [row["correctness"] for row in result["labels"]] == [1, 1, 0]
    assert [row["confidence"] for row in result["labels"]] == [0.95, None, 0.9]
    assert [row["unit_id"] for row in result["labels"]] == ["word-a", "word-b", "word-c"]


def test_cli_alignment_outputs_feed_existing_metrics_without_provider_calls(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        raise AssertionError("Alignment must not call a provider")

    for name in ("run_manifest", "export_confidence", "pipeline_for"):
        monkeypatch.setattr(cli, name, unexpected)
    source = write_input(tmp_path, [document()])
    output = tmp_path / "aligned"
    monkeypatch.setattr(
        "sys.argv",
        ["carp", "align-words", "--input", str(source), "--output-dir", str(output)],
    )
    assert cli.main() == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["provider_api_calls"] == 0
    assert receipt["counts"] == {"documents": 1, "predicted_units": 3, "labeled_units": 3, "scored_units": 2}
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    evidence = json.loads((output / "evidence.jsonl").read_text())
    assert len(evidence["labels"]) == 3
    report = evaluate_file(output / "labels.jsonl")
    group = next(group for group in report["groups"] if not group["stratum"])
    assert group["metrics"]["discrimination"]["auroc"] == 1
    assert group["metrics"]["mean_correctness"] == 0.5
    assert not list(output.glob("*.partial"))


def test_concurrent_documents_preserve_input_order_and_results(tmp_path):
    source = write_input(tmp_path, [document(), document(document_id="document-b")])
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    label_file(source, serial)
    label_file(source, parallel, workers=2)
    assert (serial / "labels.jsonl").read_bytes() == (parallel / "labels.jsonl").read_bytes()
    assert (serial / "evidence.jsonl").read_bytes() == (parallel / "evidence.jsonl").read_bytes()


def test_existing_output_is_not_overwritten(tmp_path):
    source = write_input(tmp_path, [document()])
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "labels.jsonl"
    sentinel.write_text("keep this")
    with pytest.raises(FileExistsError):
        label_file(source, destination)
    assert sentinel.read_text() == "keep this"


def test_invalid_input_has_no_completed_output(tmp_path):
    source = write_input(tmp_path, [document(), document()])
    destination = tmp_path / "failed"
    with pytest.raises(ValueError, match="Duplicate"):
        label_file(source, destination)
    assert not (destination / "labels.jsonl").exists()
    assert not (destination / "manifest.json").exists()
    assert json.loads((destination / "incomplete.json").read_text())["status"] == "incomplete"


@pytest.mark.parametrize("confidence", [True, -0.1, 1.1, float("nan"), "0.9"])
def test_invalid_confidence_is_not_silently_converted(confidence):
    data = document()
    data["words"][0]["confidence"] = confidence
    with pytest.raises(ValueError, match="confidence"):
        label_document(data)


def test_empty_prediction_document_remains_in_evidence(tmp_path):
    source = write_input(tmp_path, [document(words=[])])
    destination = tmp_path / "empty-predictions"
    result = label_file(source, destination)
    assert result["counts"]["documents"] == 1
    assert result["counts"]["predicted_units"] == 0
    assert (destination / "labels.jsonl").read_text() == ""
    assert json.loads((destination / "evidence.jsonl").read_text())["reference_tokens"]


def test_duplicate_json_confidence_field_is_not_silently_overwritten(tmp_path):
    source = tmp_path / "input.jsonl"
    text = json.dumps(document()).replace('"confidence": 0.95', '"confidence": 0.1, "confidence": 0.95', 1)
    source.write_text(text + "\n")
    destination = tmp_path / "alignment"
    with pytest.raises(ValueError, match="Duplicate|duplicate"):
        label_file(source, destination)
    assert not (destination / "manifest.json").exists()
    assert not (destination / "labels.jsonl").exists()
    assert json.loads((destination / "incomplete.json").read_text())["status"] == "incomplete"


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "other-parser", "cohort": "control"},
        {"provider": "other-parser", "cluster_id": "different-family"},
        {"document_id": "document-b", "score_semantics": "ranking"},
    ],
)
def test_cross_document_metadata_conflicts_do_not_publish_unusable_labels(tmp_path, changes):
    source = write_input(tmp_path, [document(), document(**changes)])
    destination = tmp_path / "alignment"
    with pytest.raises(ValueError):
        label_file(source, destination)
    assert not (destination / "manifest.json").exists()
    assert not (destination / "labels.jsonl").exists()
    assert json.loads((destination / "incomplete.json").read_text())["status"] == "incomplete"


@pytest.mark.parametrize("field", ["annotated_pages", "geometry_pages"])
def test_page_scope_cannot_silently_be_inferred_from_null(tmp_path, field):
    source = write_input(tmp_path, [document(**{field: None})])
    destination = tmp_path / "alignment"
    with pytest.raises(ValueError, match=field):
        label_file(source, destination)
    assert not (destination / "manifest.json").exists()
    assert not (destination / "labels.jsonl").exists()
    assert json.loads((destination / "incomplete.json").read_text())["status"] == "incomplete"


def test_source_regions_cannot_silently_be_inferred_from_null(tmp_path):
    source = write_input(tmp_path, [document(source_regions=None)])
    destination = tmp_path / "alignment"
    with pytest.raises(ValueError, match="source_regions"):
        label_file(source, destination)
    assert not (destination / "manifest.json").exists()


def test_provider_source_regions_never_supply_word_text_or_confidence():
    data = document(source_regions=[{"region_id": "native-block", "page": 1, "bbox": [0, 0, 1, 1]}])
    for word in data["words"]:
        word["bbox"] = [0.1, 0.1, 0.2, 0.2]
    result = label_document(data)
    changed = label_document({**data, "words": [{**word, "confidence": 0.2} for word in data["words"]]})
    assert result["alignment"] == changed["alignment"]
    assert [row["unit_id"] for row in result["labels"]] == [word["unit_id"] for word in data["words"]]
    assert [row["correctness"] for row in result["labels"]] == [1, 1, 0]


def test_word_parent_evidence_is_offline_and_keeps_emitted_text_and_confidence(tmp_path):
    data = document(
        source_regions=[
            {"region_id": "image", "page": 1, "bbox": [0, 0, 1, 1], "text": ""},
            {"region_id": "label", "page": 1, "bbox": [0, 0, 0.55, 1], "text": "cat on hat"},
        ]
    )
    for word, left in zip(data["words"], [0.11, 0.26, 0.47], strict=True):
        word["bbox"] = [left, 0.3, left + 0.1, 0.5]
    output = tmp_path / "run"
    report = label_file(write_input(tmp_path, [data]), output)
    assert report["currency_policy"] == "florin_prefix_v1"
    assert report["parent_policy"] == "provider_text_v1"
    evidence = json.loads((output / "evidence.jsonl").read_text())
    last = evidence["source_assignments"][-1]
    assert last["source_region_id"] == "label"
    assert last["reason"] == "provider_text"
    labels = [json.loads(line) for line in (output / "labels.jsonl").read_text().splitlines()]
    assert [(r["unit_id"], r["confidence"]) for r in labels] == [
        (word["unit_id"], word["confidence"]) for word in data["words"]
    ]
    assert [row["correctness"] for row in labels] == [1, 1, 0]
    for region in data["source_regions"]:
        del region["text"]
    prior = label_document(data)["alignment"]["source_assignments"][-1]
    assert prior["source_region_id"] == "image"
    assert prior["reason"] == "provider_geometry"
