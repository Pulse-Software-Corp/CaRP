import json
from functools import lru_cache
from itertools import product

import pytest

from carp import cli
from carp.local_word_alignment import _optimal_offsets
from carp.word_alignment_io import label_document, label_file


def doc(reference, words, **changes):
    return {
        "provider": "parser",
        "signal": "word",
        "document_id": "sample",
        "cohort": "test",
        "annotated_pages": [1],
        "geometry_pages": [1],
        "references": [{"page": 1, "region_id": "r", "text": reference, "bbox": [0, 0, 1, 1]}],
        "words": [
            {"page": 1, "unit_id": str(i), "text": value, "bbox": box, "confidence": 0.9}
            for i, (value, box) in enumerate(words)
        ],
    } | changes


def outcomes(rows):
    return [row["correctness"] for row in rows]


A, B = [0.1, 0.1, 0.2, 0.2], [0.4, 0.1, 0.5, 0.2]


def test_shifted_words_keep_transcript_credit_and_lose_word_at_location_credit():
    sample = doc(
        "cat sat",
        [("cat", B), ("sat", A)],
        reference_words=[
            {"word_id": "a", "region_id": "r", "page": 1, "text": "cat", "bbox": A},
            {"word_id": "b", "region_id": "r", "page": 1, "text": "sat", "bbox": B},
        ],
    )
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 1]
    assert outcomes(result["location_labels"]) == [0, 0]
    assert result["labels"][0]["target"] != result["location_labels"][0]["target"]
    sample["words"][1]["confidence"] = None
    assert label_document(sample, local=True)["alignment"] == result["alignment"]
    with pytest.raises(ValueError, match="reference_words"):
        label_document(sample)


def test_repeated_or_reordered_spelling_never_resolves_by_an_arbitrary_edit_path():
    sample = doc("cat", [("cat", A), ("cat", B)])
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [None, None]
    assert outcomes(result["location_labels"]) == [None, None]


def test_independent_cells_override_shared_outer_table_and_do_not_reuse_its_text():
    sample = doc(
        "unused",
        [("20", A), ("10", B), ("unboxed", [0.8, 0.1, 0.9, 0.2])],
        references=[
            {
                "region_id": "table",
                "category": "Table",
                "text": "<table><tr><td>10</td><td>20</td></tr></table>",
                "page": 1,
                "bbox": [0, 0, 1, 1],
            },
            {"region_id": "first", "category": "Cell", "text": "10", "page": 1, "bbox": A},
            {"region_id": "second", "category": "Cell", "text": "20", "page": 1, "bbox": B},
        ],
    )
    assert outcomes(label_document(sample, local=True)["labels"]) == [0, 0, None]


def test_missing_or_conflicting_positions_stay_unknown_on_verified_page():
    sample = doc("cat", [("cat", A), ("cat", None)])
    sample["references"].append({**sample["references"][0], "region_id": "overlapping"})
    assert outcomes(label_document(sample, local=True)["labels"]) == [None, None]


def test_diacritics_are_scored_and_printed_fragments_do_not_manufacture_errors():
    accent = doc("déjà", [("deja", A)])
    assert outcomes(label_document(accent, local=True)["labels"]) == [0]
    fragments = doc("afternoon", [("after-", B), ("noon", [0.1, 0.4, 0.2, 0.5])])
    assert outcomes(label_document(fragments, local=True)["labels"]) == [None, None]


def test_unchecked_pages_use_text_within_their_own_page_only():
    sample = doc("yes", [("yes", None)], annotated_pages=[1, 2], geometry_pages=[])
    sample["words"][0]["page"] = 2
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [0]
    assert outcomes(result["location_labels"]) == [None]


def test_cli_two_targets_work_with_parallel_documents(tmp_path, monkeypatch):
    sample = doc(
        "cat",
        [("cat", A)],
        reference_words=[{"word_id": "a", "region_id": "r", "page": 1, "text": "cat", "bbox": A}],
    )
    source = tmp_path / "input"
    source.write_text("\n".join(json.dumps(sample | {"document_id": n}) for n in ("one", "two")))
    first, second = tmp_path / "serial", tmp_path / "parallel"
    monkeypatch.setattr(
        "sys.argv",
        [
            "carp",
            "align-words",
            "--local",
            "--input",
            str(source),
            "--output-dir",
            str(first),
        ],
    )
    assert cli.main() == 0
    receipt = label_file(source, second, workers=2, local=True)
    assert receipt["at_box"]["counts"]["scored_units"] == receipt["counts"]["scored_units"] == 2
    for name in ("evidence", "labels", "at-box"):
        assert (first / (name + ".jsonl")).read_bytes() == (second / (name + ".jsonl")).read_bytes()


def oracle(pred, ref):
    @lru_cache(None)
    def paths(i, j):
        if i == j == 0:
            return [(0, ())]
        options = []
        if i:
            options.extend((c + 1, p + (None,)) for c, p in paths(i - 1, j))
        if j:
            options.extend((c + 1, p) for c, p in paths(i, j - 1))
        if i and j:
            options.extend((c + (pred[i - 1] != ref[j - 1]), p + (j - 1,)) for c, p in paths(i - 1, j - 1))
        best = min(c for c, _ in options)
        return [(c, p) for c, p in options if c == best]

    return [{p[i] for _, p in paths(len(pred), len(ref))} for i in range(len(pred))]


def test_banded_alignment_matches_exhaustive_paths_including_repeated_tokens():
    strings = [list(items) for n in range(4) for items in product("ab", repeat=n)]
    for p in strings:
        for r in strings:
            assert _optimal_offsets(p, r) == oracle(p, r)


def test_distant_excluded_picture_does_not_suppress_prose():
    sample = doc("yes", [("yes", A), ("hidden", B)])
    sample["references"].append(
        {"region_id": "picture", "category": "Figure", "text": "", "page": 1, "bbox": B}
    )
    assert outcomes(label_document(sample, local=True)["labels"]) == [1, None]


@pytest.mark.parametrize("category", ["Figure", "IMAGE", "picture"])
def test_local_caption_inside_artwork_scores_only_caption_words(category):
    sample = doc("27.<sup>th</sup> April", [("27.th", A), ("Apirl", B), ("extra", [0.8, 0.1, 0.9, 0.2])])
    sample["references"][0].update(category="caption", bbox=[0, 0, 0.6, 0.25])
    sample["references"].append(
        {"region_id": "art", "category": category, "text": "", "page": 1, "bbox": [0, 0, 1, 1]}
    )
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 0, None]
    assert [r["region_id"] for r in result["alignment"]["transcript"]] == ["r", "r", None]


@pytest.mark.parametrize(("text", "marker"), [("<sup>*</sup>Note", "•"), ("☐ Note", "()")])
def test_enclosing_figure_preserves_caption_marker_ownership(text, marker):
    sample = doc(text, [(marker, A), ("Note", B)])
    sample["references"][0].update(category="Caption", bbox=[0, 0, 0.6, 0.25])
    sample["references"].append(
        {"region_id": "art", "category": "Figure", "text": "", "page": 1, "bbox": [0, 0, 1, 1]}
    )
    assert outcomes(label_document(sample, local=True)["labels"]) == [1, 1]


@pytest.mark.parametrize("change", ["prose", "uncertain", "chart", "small", "edge", "second_mask"])
def test_caption_exception_requires_all_masks_to_be_larger_enclosing_artwork(change):
    sample = doc("cat", [("cat", A)])
    caption = sample["references"][0]
    caption.update(category="Caption", bbox=[0, 0, 0.6, 0.25])
    art = {"region_id": "art", "category": "Figure", "text": "", "page": 1, "bbox": [0, 0, 1, 1]}
    sample["references"].append(art)
    if change == "prose":
        caption["category"] = "Text"
    elif change == "uncertain":
        art["uncertain"] = True
    elif change == "chart":
        art["category"] = "Chart"
    elif change == "small":
        art["bbox"] = caption["bbox"]
    elif change == "edge":
        art["bbox"] = [0, 0, 0.25, 1]
    else:
        sample["references"].append({**art, "region_id": "other", "category": "Text", "uncertain": True})
    assert outcomes(label_document(sample, local=True)["labels"]) == [None]


def test_unchecked_geometry_does_not_arbitrarily_label_duplicate_spellings():
    sample = doc("cat", [("cat", None), ("cat", None)], geometry_pages=[])
    assert outcomes(label_document(sample, local=True)["labels"]) == [None, None]


def test_word_diagnostics_require_separate_runs(tmp_path, monkeypatch):
    sample = doc("cat", [("cat", A)])
    with pytest.raises(ValueError, match="separate runs"):
        label_document(sample, local=True, check_attribution=True)
    source, output = tmp_path / "input.jsonl", tmp_path / "output"
    source.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="separate runs"):
        label_file(source, output, local=True, check_attribution=True)
    monkeypatch.setattr(
        "sys.argv",
        [
            "carp",
            "align-words",
            "--input",
            str(source),
            "--output-dir",
            str(output),
            "--local",
            "--check-attribution",
        ],
    )
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2
    assert not output.exists()


def test_local_run_keeps_parent_provenance_and_distinct_targets(tmp_path):
    sample = doc(
        "cat", [("cat", A)], source_regions=[{"page": 1, "region_id": "parent", "text": "cat", "bbox": A}]
    )
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(sample))
    default = label_file(source, tmp_path / "default")
    checked = label_file(source, tmp_path / "checked", check_attribution=True)
    local = label_file(source, tmp_path / "local", local=True)
    assert len({default["target"], checked["target"], local["target"], local["at_box"]["target"]}) == 4
    assert len({default["protocol"], checked["protocol"], local["protocol"]}) == 3
    assert default["parent_policy"] == checked["parent_policy"] == local["parent_policy"]
    assert default["protocol"] == "pulse_word_alignment_v13"
    assert "at_box" not in checked and "at_box" not in default
    assert "ambiguous_attribution_tokens" in checked["counts"]
    assert "ambiguous_attribution_tokens" not in default["counts"]


@pytest.mark.parametrize(
    ("category", "text", "native"),
    [
        ("footnote", "<sup>*</sup>Note", ["•", "Note"]),
        ("form_field", "☐ Yes", ["()", "Yes"]),
        ("form_field", "☐ Yes", ["(", ")", "Yes"]),
        ("Text", "f 12.00", ["ƒ", "12.00"]),
    ],
)
def test_local_transcript_uses_contextual_word_normalization(category, text, native):
    sample = doc(text, [(t, [0.1 * i, 0, 0.1 * i + 0.09, 0.1]) for i, t in enumerate(native)])
    sample["references"][0]["category"] = category
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1] * len(native)
    assert [r["unit_id"] for r in result["labels"]] == [str(i) for i in range(len(native))]


@pytest.mark.parametrize("uncertain", [True, False])
def test_local_abstains_with_an_unboxed_competitor_on_a_geometry_page(uncertain):
    sample = doc("cat", [("cat", A), ("sat", B)])
    sample["references"].append({"region_id": "s", "text": "sat", "page": 1, "uncertain": uncertain})
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [None, None]
    assert all(r["reason"] == "incomplete_reference_geometry" for r in result["alignment"]["transcript"])


def test_detached_terminal_punctuation_has_one_offset_and_two_confidences():
    sample = doc("Hello, world", [("Hello", A), (",", [0.205, 0.15, 0.22, 0.2]), ("world", B)])
    sample["words"][1]["confidence"] = 0.7
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 1, 1]
    assert [r["confidence"] for r in result["labels"]] == [0.9, 0.7, 0.9]
    assert [r["token_offsets"] for r in result["alignment"]["transcript"]] == [(0,), (0,), (1,)]
    sample["words"][1]["text"] = "."
    assert outcomes(label_document(sample, local=True)["labels"])[1] != 1
    sample["words"][1].update(text=",", bbox=[0.34, 0.15, 0.36, 0.2])
    assert outcomes(label_document(sample, local=True)["labels"])[1] != 1


@pytest.mark.parametrize("geometry", [[], [1]])
def test_local_insertions_keep_spurious_status_in_evidence_and_metrics(geometry):
    sample = doc("cat", [("cat", A), ("extra", B)], geometry_pages=geometry)
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 0]
    for records in (result["labels"], result["alignment"]["transcript"]):
        assert [r["status"] for r in records] == ["predicted", "spurious"]
    assert all(row["status"] == "predicted" for row in result["location_labels"])


def test_local_substitution_is_an_error_but_not_an_insertion():
    result = label_document(doc("cat", [("dog", A)]), local=True)
    assert outcomes(result["labels"]) == [0]
    assert result["labels"][0]["status"] == "predicted"


@pytest.mark.parametrize(("same_parent", "currency_score"), [(False, 0), (True, 1)])
def test_currency_context_uses_inferred_parents_for_both_targets(same_parent, currency_score):
    boxes = [[0, 0, 1, 1]] if same_parent else [A, B]
    sample = doc(
        "f 12.00",
        [("ƒ", A), ("12.00", B)],
        source_regions=[{"region_id": str(i), "page": 1, "bbox": box} for i, box in enumerate(boxes)],
        reference_words=[
            {"word_id": "a", "region_id": "r", "page": 1, "text": "f", "bbox": A},
            {"word_id": "b", "region_id": "r", "page": 1, "text": "12.00", "bbox": B},
        ],
    )
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == outcomes(result["location_labels"]) == [currency_score, 1]


@pytest.mark.parametrize("category", ["Code", "math", "equation"])
@pytest.mark.parametrize("attached", [True, False])
@pytest.mark.parametrize(("symbol", "score"), [("ƒ", 1), ("f", 0)])
def test_local_florin_stays_literal_in_protected_regions(category, attached, symbol, score):
    native = [("ƒ12.00", A)] if attached else [("ƒ", A), ("12.00", B)]
    sample = doc(symbol + ("12.00" if attached else " 12.00"), native)
    sample["references"][0]["category"] = category
    assert outcomes(label_document(sample, local=True)["labels"]) == ([score] if attached else [score, 1])


def test_local_florin_normalization_follows_the_owning_region():
    sample = doc(
        "unused",
        [("ƒ12.00", A), ("ƒ12.00", B)],
        references=[
            {"region_id": "literal", "page": 1, "category": "Code", "text": "ƒ12.00", "bbox": A},
            {"region_id": "price", "page": 1, "category": "Text", "text": "f12.00", "bbox": B},
        ],
    )
    assert outcomes(label_document(sample, local=True)["labels"]) == [1, 1]


@pytest.mark.parametrize("missing", ["left", "right", "different_parents"])
def test_unpaired_control_pieces_do_not_receive_errors(missing):
    left, right = [0.1, 0.1, 0.15, 0.2], [0.16, 0.1, 0.21, 0.2]
    sample = doc("☐ Yes", [("(", left), (")", right), ("Yes", B)])
    region = sample["references"][0]
    region["category"] = "form_field"
    if missing == "different_parents":
        sample["source_regions"] = [
            {"page": 1, "region_id": "left", "bbox": left},
            {"page": 1, "region_id": "right", "bbox": right},
        ]
    elif missing == "left":
        region["bbox"][0] = 0.11
    else:
        region["bbox"][2] = 0.2
        sample["words"][2]["bbox"] = [0.1, 0.4, 0.16, 0.5]
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [None, None, 1]
    assert all(r["status"] == "predicted" for r in result["labels"])


@pytest.mark.parametrize(
    ("extra", "last", "expected"),
    [
        ("cat", "sat", [None, None, 1]),
        ("dog", "sat", [1, None, 1]),
        ("dog", "sit", [1, None, None]),
    ],
)
def test_unassigned_word_can_veto_but_never_claim_a_transcript_match(extra, last, expected):
    sample = doc("cat sat", [("cat", A), (extra, [0.6, 0.1, 0.8, 0.2]), (last, B)])
    sample["references"][0]["bbox"][2] = 0.75
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == expected
    assert result["alignment"]["transcript"][1]["reason"] == "unresolved_reference_region"


@pytest.mark.parametrize(
    ("text", "stem", "suffix"),
    [
        ("27.<sup>th</sup>", "27.", "th"),
        ("27<sup>th</sup>", "27", "th"),
        ("S.<sup>t</sup>", "S.", "t"),
    ],
)
def test_explicit_prose_superscripts_can_share_one_reference_token(text, stem, suffix):
    sample = doc(text + " April", [(stem, A), (suffix, [0.205, 0.1, 0.25, 0.16]), ("April", B)])
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 1, 1]
    assert [m["token_offsets"] for m in result["alignment"]["transcript"]] == [(0,), (0,), (1,)]


@pytest.mark.parametrize("change", ["case", "literal", "wrong_mark", "math", "distance", "parent"])
def test_superscript_split_needs_exact_prose_and_adjacency(change):
    suffix = [0.205, 0.1, 0.25, 0.16]
    sample = doc("27.<sup>th</sup> April", [("27.", A), ("th", suffix), ("April", B)])
    region = sample["references"][0]
    if change == "case":
        sample["words"][1]["text"] = "Th"
    elif change == "literal":
        region["text"] = "27.^th April"
    elif change == "wrong_mark":
        sample["words"][0]["text"] = "27,"
    elif change == "math":
        region["category"] = "Math"
    elif change == "distance":
        sample["words"][1]["bbox"] = [0.32, 0.1, 0.35, 0.16]
    else:
        sample["source_regions"] = [
            {"page": 1, "region_id": "left", "bbox": A},
            {"page": 1, "region_id": "right", "bbox": suffix},
        ]
    assert outcomes(label_document(sample, local=True)["labels"])[:2] != [1, 1]


@pytest.mark.parametrize(("native", "expected"), [("27.th", 1), ("27th", 0), ("27.Th", 0)])
def test_single_prose_superscript_preserves_the_visible_spelling(native, expected):
    sample = doc("27.<sup>th</sup>", [(native, A)])
    assert outcomes(label_document(sample, local=True)["labels"]) == [expected]


def test_ambiguous_neighbor_order_cannot_select_between_duplicates():
    for order in ([A, B], [B, A]):
        sample = doc("cat", [("cat", b) for b in order])
        sample["references"][0]["bbox"][2] = 0.47
        assert outcomes(label_document(sample, local=True)["labels"]) == [None, None]


@pytest.mark.parametrize(
    ("category", "text", "marker"),
    [
        ("footnote", "<sup>*</sup>Note", "•"),
        ("form_field", "☐ Note", "()"),
    ],
)
def test_nested_region_licenses_its_own_marker(category, text, marker):
    sample = doc("Outer paragraph", [(marker, A), ("Note", B)])
    sample["references"].append(
        {
            "region_id": "inner",
            "page": 1,
            "bbox": [0.05, 0.05, 0.65, 0.25],
            "text": text,
            "category": category,
        }
    )
    result = label_document(sample, local=True)
    assert outcomes(result["labels"]) == [1, 1]
    assert [r["region_id"] for r in result["alignment"]["transcript"]] == ["inner", "inner"]
    sample["references"].append({**sample["references"][1], "region_id": "competing"})
    assert outcomes(label_document(sample, local=True)["labels"]) == [None, None]
