import json

import pytest

from carp import cli
from carp.block_alignment import label_block_document, label_block_file
from carp.confidence_evaluation import load_labeled_confidence
from carp.study.blocks import LEGACY_POLICY, label_page

BOX = [0, 0, 0.5, 0.5]
GROUPED = "strict-plus-prose-merges"


def reference(name, text, bbox=BOX, category="Text", **values):
    return dict(region_id=name, page=1, text=text, category=category, bbox=bbox, **values)


def block(name, text, bbox=BOX, category="Text", confidence=0.9):
    return dict(unit_id=name, page=1, text=text, category=category, bbox=bbox, confidence=confidence)


def document(refs, blocks, **values):
    return {
        "provider": "example",
        "document_id": "doc",
        "signal": "reported",
        "cohort": "test",
        "annotated_pages": [1],
        "geometry_pages": [1],
        "coordinate_system": "normalized_xyxy",
        "references": refs,
        "blocks": blocks,
        **values,
    }


def test_strict_graded_text_content_and_empty_prediction():
    refs = [reference("r", "cat"), reference("s", "amount", [0.6, 0.7, 1, 1])]
    blocks = [block("a", "cut"), block("b", "", [0.6, 0.7, 1, 1]), block("c", "cat", None)]
    result = label_block_document(document(refs, blocks))
    assert result["labels"][0]["correctness"] == pytest.approx(2 / 3)
    assert [r["correctness"] for r in result["labels"][1:]] == [0, None]
    assert [e["reference_ids"] for e in result["evidence"]] == [["r"], ["s"], []]
    assert result["evidence"][1]["reason"] == "accepted_empty_text_prediction"


@pytest.mark.parametrize("side", ["references", "blocks"])
def test_strict_list_item_cleanup_accepts_category_case_variants_on_either_side(side):
    data = document([reference("r", "One")], [block("b", "One")])
    item = data[side][0]
    item.update(text="- One", category="List-item")
    canonical = label_block_document(data)["evidence"]
    assert canonical[0]["correctness"] == 1
    for category in ("list-item", "LiST-Item"):
        item["category"] = category
        assert label_block_document(data)["evidence"] == canonical
        assert label_block_document(data, policy=GROUPED)["evidence"] == canonical

    item["category"] = "Code"
    assert label_block_document(data)["labels"][0]["correctness"] == pytest.approx(3 / 5)
    item["category"] = "fIGuRe"
    assert label_block_document(data)["labels"][0]["correctness"] is None


def test_table_contents_are_counted_once_without_formatting_or_structure_penalties():
    refs = [reference("r", "<table><tr><th><b>Price</b></th><td>$2</td></tr></table>", category="Table")]
    result = label_block_document(document(refs, [block("b", "Price $2")]))
    assert result["labels"][0]["correctness"] == 1


def test_prose_group_preserves_one_confidence_and_orders_by_geometry():
    refs = [reference("r2", "two", [0, 0.25, 0.5, 0.5]), reference("r1", "one", [0, 0, 0.5, 0.25])]
    data = document(refs, [block("b", "one two", confidence=0.4)])
    strict = label_block_document(data)
    sensitivity = label_block_document(data, policy=GROUPED)
    assert strict["labels"][0]["correctness"] is None
    assert strict["labels"][0]["target"] != sensitivity["labels"][0]["target"]
    (row,) = sensitivity["labels"]
    (match,) = sensitivity["evidence"]
    assert (row["confidence"], row["correctness"], match["reference_ids"]) == (0.4, 1, ["r1", "r2"])
    data["blocks"][0].update(confidence=None, text="different content")
    modified = label_block_document(data, policy=GROUPED)
    assert modified["evidence"][0]["reference_ids"] == match["reference_ids"]
    assert modified["labels"][0]["confidence"] is None
    assert modified["labels"][0]["correctness"] < 1


@pytest.mark.parametrize("text", ["", "  ", "<b></b>"])
def test_empty_prose_prediction_scores_zero_but_empty_reference_remains_unknown(text):
    refs = [reference("r1", "one", [0, 0, 0.5, 0.25]), reference("r2", "two", [0, 0.25, 0.5, 0.5])]
    data = document(refs, [block("b", text)])
    result = label_block_document(data, policy=GROUPED)
    assert result["evidence"][0]["reference_ids"] == ["r1", "r2"]
    assert result["labels"][0]["correctness"] == 0
    refs[0]["text"] = text
    assert label_block_document(data, policy=GROUPED)["labels"][0]["correctness"] is None


def test_prose_category_case_preserves_list_cleanup_and_text_case():
    refs = [
        reference("r1", "- One", [0, 0, 0.5, 0.25], category="LIST-ITEM"),
        reference("r2", "two", [0, 0.25, 0.5, 0.5], category="footnote"),
    ]
    pred = block("b", "One two", category="text")
    data = document(refs, [pred])
    assert label_block_document(data, policy=GROUPED)["labels"][0]["correctness"] == 1
    pred.update(category="liST-ITem", text="- one two")
    assert label_block_document(data, policy=GROUPED)["labels"][0]["correctness"] == pytest.approx(6 / 7)


@pytest.mark.parametrize("side", ["references", "blocks"])
def test_unboxed_competitor_blocks_only_merges_on_its_page(side):
    other = [0.6, 0, 1, 0.5]
    refs = [
        reference("r1", "one", [0, 0, 0.5, 0.25]),
        reference("r2", "two", [0, 0.25, 0.5, 0.5]),
        reference("r3", "other", other),
    ]
    data = document(refs, [block("b", "one two"), block("c", "other", other)], annotated_pages=[1, 2])
    unknown = reference("x", "unknown", None) if side == "references" else block("x", "unknown", None)
    data[side].append(unknown)
    result = label_block_document(data, policy=GROUPED)
    assert result["evidence"] == label_block_document(data)["evidence"]
    assert [e["reference_ids"] for e in result["evidence"][:2]] == [[], ["r3"]]
    unknown["page"] = 2
    result = label_block_document(data, policy=GROUPED)
    assert [e["reference_ids"] for e in result["evidence"][:2]] == [["r1", "r2"], ["r3"]]


@pytest.mark.parametrize("markup_in", ["reference", "prediction"])
def test_prose_merge_rejects_table_markup_labeled_as_text(markup_in):
    refs = [reference("r1", "one", [0, 0, 0.5, 0.25]), reference("r2", "two", [0, 0.25, 0.5, 0.5])]
    pred = block("b", "one two")
    item = refs[1] if markup_in == "reference" else pred
    item["text"] = f"<table><tr><td>{item['text']}</td></tr></table>"
    result = label_block_document(document(refs, [pred]), policy=GROUPED)
    assert result["evidence"][0]["reference_ids"] == []
    assert result["labels"][0]["correctness"] is None


@pytest.mark.parametrize("right", [0.07, 0.09])
def test_merge_cannot_skip_reference_in_envelope_even_outside_prediction(right):
    refs = [
        reference("first", "one", [0, 0, 0.5, 0.18]),
        reference("last", "three", [0, 0.32, 0.5, 0.5]),
        reference("middle", "two", [0.01, 0.2, right, 0.3]),
    ]
    row = block("b", "one three", [0.08, 0, 0.5, 0.5])
    data = document(refs, [row])
    result = label_block_document(data, policy=GROUPED)
    assert result["evidence"] == label_block_document(data)["evidence"]
    assert result["labels"][0]["correctness"] is None


def test_uncontested_merge_ignores_other_columns_but_rejects_a_block_in_the_gap():
    refs = [
        reference("first", "one", [0, 0, 0.5, 0.18]),
        reference("column", "other", [0.5, 0.2, 1, 0.3]),
        reference("last", "two", [0, 0.32, 0.5, 0.5]),
    ]
    outputs = [block("b", "one two"), block("c", "other", refs[1]["bbox"])]
    result = label_block_document(document(refs, outputs), policy=GROUPED)
    assert [e["reference_ids"] for e in result["evidence"]] == [["first", "last"], ["column"]]

    outputs.append(block("extra", "missing", [0.01, 0.2, 0.07, 0.3]))
    result = label_block_document(document(refs, outputs), policy=GROUPED)
    assert [e["reference_ids"] for e in result["evidence"]] == [[], ["column"], []]


@pytest.mark.parametrize(
    "case",
    [
        "second_prediction",
        "uncertain",
        "columns",
        "table",
        "partial",
        "overlap",
        "unverified_page",
        "only_padding",
        "six_regions",
    ],
)
def test_prose_policy_abstains_on_ineligible_layouts(case):
    r1, r2 = reference("r1", "a", [0, 0, 0.5, 0.25]), reference("r2", "b", [0, 0.25, 0.5, 0.5])
    data = document([r1, r2], [block("b", "a b")])
    if case == "second_prediction":
        data["blocks"].append(block("other", "", r2["bbox"], category="Figure", confidence=None))
    elif case == "uncertain":
        r2["uncertain"] = True
    elif case == "columns":
        r1["bbox"], r2["bbox"] = [0, 0, 0.25, 0.5], [0.25, 0, 0.5, 0.5]
    elif case == "table":
        r1["category"] = "Table"
    elif case == "partial":
        r2["bbox"] = [0, 0.25, 0.5, 0.8]
    elif case == "overlap":
        r1["bbox"] = [0, 0, 0.5, 0.4]
    elif case == "unverified_page":
        data["geometry_pages"] = []
    elif case == "only_padding":
        data["references"] = [reference("tight", "a b", [0, 0, 0.5, 0.2])]
    elif case == "six_regions":
        data["references"] = [reference(str(i), str(i), [0, i / 12, 0.5, (i + 1) / 12]) for i in range(6)]
    result = label_block_document(data, policy=GROUPED)
    assert all(row["correctness"] is None for row in result["labels"])


def test_original_strict_boundaries_do_not_expand_due_to_secondary_overlap():
    pred = block("b", "a", [0, 0, 0.5, 1])
    ref = reference("r", "a", [0, 0, 1, 1])
    assert label_block_document(document([ref], [pred]))["labels"][0]["correctness"] == 1
    ref2 = reference("other", "", [0.25, 0, 0.75, 1], category="Figure")
    assert label_block_document(document([ref, ref2], [pred]))["labels"][0]["correctness"] is None


@pytest.mark.parametrize("override", [{"geometry_pages": [2]}, {"coordinate_system": "pixels"}])
def test_input_rejects_invalid_geometry_declarations(override):
    with pytest.raises(ValueError):
        label_block_document(document([], [], **override))


def test_file_is_metric_ready_and_counts_missing_scores(tmp_path):
    data = document([reference("ref", "a")], [block("b", "a", confidence=None)])
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(data) + "\n")
    output = tmp_path / "output"
    report = label_block_file(path, output)
    assert report["counts"] == {
        "documents": 1,
        "blocks": 1,
        "scored": 0,
        "known_outcomes": 1,
        "merged_prose": 0,
    }
    assert load_labeled_confidence(output / "labels.jsonl")[0].correctness == 1
    assert json.loads((output / "evidence.jsonl").read_text())["reference_ids"] == ["ref"]


def test_file_can_be_retried_after_bad_input_without_clobbering_completed_output(tmp_path):
    data = document([reference("r", "a")], [block("b", "a")])
    source, output = tmp_path / "documents.jsonl", tmp_path / "result"
    source.write_text(json.dumps(data) + "\n" + json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="Duplicate provider/document/signal"):
        label_block_file(source, output)
    assert not output.exists()
    source.write_text(json.dumps(data) + "\n")
    assert label_block_file(source, output)["status"] == "complete"
    with pytest.raises(FileExistsError):
        label_block_file(source, output)


def test_empty_input_is_not_published_as_a_complete_block_run(tmp_path):
    source, output = tmp_path / "empty.jsonl", tmp_path / "results"
    source.write_text("\n")
    with pytest.raises(ValueError, match="no documents"):
        label_block_file(source, output)
    assert not output.exists()


def test_diagnostic_cli_keeps_the_study_grouping_policy_separate(tmp_path, monkeypatch):
    refs = [reference("r1", "one", [0, 0, 0.5, 0.25]), reference("r2", "two", [0, 0.25, 0.5, 0.5])]
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(document(refs, [block("b", "one two")])))

    for name, extra, expected in (("strict", [], None), ("prose", ["--policy", GROUPED], 1)):
        output = tmp_path / name
        monkeypatch.setattr(
            "sys.argv", ["carp", "align-blocks", "--input", str(source), "--output-dir", str(output), *extra]
        )
        assert cli.main() == 0
        assert json.loads((output / "manifest.json").read_text())["base_policy"] == LEGACY_POLICY
        assert load_labeled_confidence(output / "labels.jsonl")[0].correctness == expected

    def line(text, top, bottom):
        return dict(content=text, bbox=[0, top, 0.5, top, 0.5, bottom, 0, bottom])

    (row,) = label_page(
        [line("one", 0, 0.25), line("two", 0.25, 0.5)], [line("one two", 0, 0.5)], geometry_eligible=True
    )
    assert row["reason"] == "consecutive_reference_match"
    assert row["correctness"] == 1


@pytest.mark.parametrize("side", ["references", "blocks"])
@pytest.mark.parametrize(("category", "expected"), [("Table", 1), ("Code", 5 / 9)])
def test_strict_nonprose_categories_keep_their_own_entity_rules(side, category, expected):
    data = document([reference("r", "A & B")], [block("b", "A & B")])
    item = data[side][0]
    item["text"] = "A &amp; B"
    for spelling in (category, category.lower(), category.swapcase()):
        item["category"] = spelling
        assert label_block_document(data)["labels"][0]["correctness"] == pytest.approx(expected)
