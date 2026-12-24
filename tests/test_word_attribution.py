import json
from dataclasses import asdict, replace

import pytest

from carp import cli
from carp.word_alignment import (
    ATTRIBUTION_PROTOCOL,
    ATTRIBUTION_TARGET,
    NativeWord,
    ReferenceRegion,
    align_words,
)
from carp.word_alignment_io import label_document

BODY = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
BOX = (0, 0, 1, 1)


def table(first_cell, second_cell):
    html = f"<table><tr><td>{first_cell}</td></tr><tr><td>{second_cell}</td></tr></table>"
    return ReferenceRegion("table", 1, html, "table", BOX)


def boxed_words(texts):
    return [
        NativeWord(f"word-{i}", 1, text, (0.05 * i, 0.15, 0.05 * i + 0.04, 0.20))
        for i, text in enumerate(texts)
    ]


def test_wrong_cell_substitution_preserves_both_candidate_reference_tokens():
    region = table("alpha -12.50 bravo charlie", "delta -37.50 foxtrot golf hotel india juliet")
    words = boxed_words([*BODY[:4], "-12.50", *BODY[5:]])
    result = align_words([region], words, check_attribution=True, geometry_pages=[1])

    label = result.labels[4]
    assert label.correctness is None
    assert label.reason == "ambiguous_word_attribution"
    assert (label.matched_tokens, label.incorrect_tokens) == (0, 0)
    assert [(t.operation, t.reference_text) for t in label.tokens] == [("replace", "-37.50")]
    (conflict,) = label.attribution_conflicts
    assert (conflict.token_index, conflict.region_id, conflict.reference_token_index) == (0, "table", 1)
    alternate = result.reference_tokens[conflict.reference_token_index]
    assert (alternate.text, alternate.operation) == ("-12.50", "delete")
    assert all(w.correctness == 1 for w in result.labels if w.unit_id != label.unit_id)


def test_two_swapped_cell_values_are_unknown_in_both_directions():
    region = table("alpha meadow bravo charlie delta", "echo foxtrot maple golf hotel india juliet")
    words = boxed_words("alpha maple bravo charlie delta echo foxtrot meadow golf hotel india juliet".split())
    result = align_words([region], words, check_attribution=True, geometry_pages=[1])
    for index, alternative in [(1, 7), (7, 1)]:
        label = result.labels[index]
        (conflict,) = label.attribution_conflicts
        assert label.correctness is None
        assert label.tokens[0].operation == "replace"
        assert conflict.reference_token_index == alternative
        assert result.reference_tokens[alternative].operation == "replace"


def test_export_keeps_disputed_word_confidence_and_raw_edit_evidence():
    words = boxed_words([*BODY, "office"])
    document = {
        "document_id": "sample",
        "provider": "sample",
        "signal": "word-confidence",
        "cohort": "challenge",
        "annotated_pages": [1],
        "geometry_pages": [1],
        "references": [
            asdict(table("alpha office bravo charlie", "delta echo foxtrot golf hotel india juliet"))
        ],
        "words": [dict(asdict(word), confidence=0.98) for word in words],
    }
    baseline = label_document(document)
    assert baseline["labels"][-1]["correctness"] == 0
    assert baseline["labels"][-1]["target"] == "pulse_aligned_native_word_agreement"
    assert baseline["alignment"]["protocol"] == "pulse_word_alignment_v13"
    assert "ambiguous_attribution_tokens" not in baseline["alignment"]["accounting"]
    assert "attribution_conflicts" not in baseline["alignment"]["labels"][-1]

    data = label_document(document, check_attribution=True)
    assert data["alignment"]["protocol"] == ATTRIBUTION_PROTOCOL
    assert data["labels"][-1]["target"] == ATTRIBUTION_TARGET
    assert data["alignment"]["reference_tokens"] == baseline["alignment"]["reference_tokens"]
    last = data["labels"][-1]
    assert (last["unit_id"], last["confidence"], last["correctness"]) == (words[-1].unit_id, 0.98, None)
    audit = data["alignment"]
    assert audit["accounting"]["unknown_units"] == audit["accounting"]["ambiguous_attribution_tokens"] == 1
    assert audit["labels"][-1]["tokens"][0]["operation"] == "insert"
    assert audit["labels"][-1]["attribution_conflicts"][0]["candidate_count"] == 1


def test_one_digit_substitution_without_competing_occurrence_stays_wrong():
    region = table("alpha bravo charlie", "delta -37.50 foxtrot golf hotel india juliet")
    words = boxed_words([*BODY[:4], "-37.59", *BODY[5:]])
    label = align_words([region], words, check_attribution=True, geometry_pages=[1]).labels[4]
    assert label.correctness == 0
    assert label.incorrect_tokens == 1
    assert label.tokens[0].operation == "replace"
    assert label.tokens[0].reference_text == "-37.50"
    assert not label.attribution_conflicts


@pytest.mark.parametrize(("right_edge", "expected"), [(100, None), (101, 0)])
def test_small_box_overhang_has_a_fixed_area_tolerance(right_edge, expected):
    region = table("alpha office bravo charlie", "delta echo foxtrot golf hotel india juliet")
    region = replace(region, bbox=(0, 0, 95, 100))
    words = boxed_words([*BODY, "office"])
    words[-1] = replace(words[-1], bbox=(0, 0, right_edge, 100))
    assert (
        align_words([region], words, check_attribution=True, geometry_pages=[1]).labels[-1].correctness
        == expected
    )


@pytest.mark.parametrize(("text", "correctness", "errors"), [("office", None, 0), ("office typo", 0, 1)])
def test_reordered_word_with_an_unclaimed_exact_occurrence(text, correctness, errors):
    region = table("alpha office bravo charlie", "delta echo foxtrot golf hotel india juliet")
    result = align_words([region], boxed_words([*BODY, text]), check_attribution=True, geometry_pages=[1])
    word = result.labels[-1]
    assert word.tokens[0].operation == "insert"
    assert word.correctness == correctness
    assert word.incorrect_tokens == errors
    assert [c.token_index for c in word.attribution_conflicts] == [0]


@pytest.mark.parametrize(
    ("first_cell", "trailing"),
    [
        ("alpha office bravo charlie", ["office", "oﬃce"]),
        ("alpha office oﬃce bravo charlie", ["office"]),
        ("alpha office bravo charlie", ["officer"]),
    ],
)
def test_repeated_normalized_words_and_genuine_extras_keep_their_penalties(first_cell, trailing):
    region = table(first_cell, "delta echo foxtrot golf hotel india juliet")
    result = align_words(
        [region], boxed_words([*BODY, *trailing]), check_attribution=True, geometry_pages=[1]
    )
    for word in result.labels[-len(trailing) :]:
        assert word.correctness == 0
        assert not word.attribution_conflicts


def test_balanced_displaced_repetitions_do_not_invent_one_to_one_links():
    region = table("alpha office bravo charlie", "delta echo office foxtrot golf hotel india juliet")
    result = align_words(
        [region], boxed_words([*BODY, "office", "oﬃce"]), check_attribution=True, geometry_pages=[1]
    )

    assert [(r.token_index, r.operation) for r in result.reference_tokens if r.text == "office"] == [
        (1, "delete"),
        (6, "delete"),
    ]
    for word in result.labels[-2:]:
        assert word.correctness is None
        assert word.tokens[0].operation == "insert"
        (conflict,) = word.attribution_conflicts
        assert conflict.region_id == "table" and conflict.candidate_count == 2
        assert conflict.reference_token_index is None


@pytest.mark.parametrize(("edge", "expected"), [(0.2, None), (1.5, None), (2.1, 0)])
def test_existing_equal_claim_is_removed_before_counting_competing_occurrences(edge, expected):
    region = table("alpha pen bravo charlie", "delta echo pen foxtrot golf hotel india juliet")
    words = boxed_words([BODY[0], "pen", *BODY[1:], "pen"])
    words[1] = replace(words[1], bbox=(0, 0.15, edge, 0.20))
    result = align_words([region], words, check_attribution=True, geometry_pages=[1])

    assert result.labels[1].correctness == 1
    assert result.labels[1].tokens[0].reference_token_index == 1
    assert not result.labels[1].attribution_conflicts
    displaced = result.labels[-1]
    assert displaced.correctness == expected
    if expected == 0:
        assert not displaced.attribution_conflicts
        return
    (conflict,) = displaced.attribution_conflicts
    assert conflict.candidate_count == 1 and conflict.reference_token_index == 6


@pytest.mark.parametrize("additional_emission", [False, True])
def test_repeated_edits_require_balanced_counts_and_localized_emissions(additional_emission):
    region = table("alpha pen bravo charlie", "delta echo pen foxtrot golf hotel india juliet")
    trailing = ["pen", "pen", "pen"] if additional_emission else ["pen", "pen"]
    words = boxed_words([*BODY, *trailing])
    if not additional_emission:
        words[-1] = replace(words[-1], bbox=None)

    result = align_words([region], words, check_attribution=True, geometry_pages=[1])
    for word in result.labels[-len(trailing) :]:
        assert word.correctness == 0
        assert word.tokens[0].operation == "insert"
        assert not word.attribution_conflicts


@pytest.mark.parametrize(
    "problem", ["geometry_disabled", "missing_word_box", "partial", "overlap", "unboxed_region"]
)
def test_competing_text_requires_unambiguous_authorized_geometry(problem):
    region = table("alpha -12.50 bravo charlie", "delta -37.50 foxtrot golf hotel india juliet")
    regions = [region]
    words = boxed_words([*BODY[:4], "-12.50", *BODY[5:]])
    geometry = [] if problem == "geometry_disabled" else [1]
    if problem == "missing_word_box":
        words[4] = replace(words[4], bbox=None)
    if problem == "partial":
        words[4] = replace(words[4], bbox=(0.95, 0.15, 1.02, 0.20))
    if problem in {"overlap", "unboxed_region"}:
        bbox = words[4].bbox if problem == "overlap" else None
        regions.append(ReferenceRegion("drawing", 1, "", "figure", bbox))

    word = align_words(regions, words, check_attribution=True, geometry_pages=geometry).labels[4]
    assert word.correctness == 0
    assert word.tokens[0].reference_text == "-37.50"
    assert not word.attribution_conflicts


def test_checked_word_position_keeps_a_known_wrong_cell_incorrect():
    regions, words = [], []
    for i, title in enumerate(("Passport", "International", "Application", "Traveler")):
        box = (0.1, i * 0.05, 0.3, i * 0.05 + 0.03)
        regions.append(ReferenceRegion(title, 1, title, bbox=box))
        words.append(NativeWord(title, 1, title, box))
    region = table("alpha -12.50 bravo charlie", "delta -37.50 foxtrot golf hotel india juliet")
    regions.append(replace(region, bbox=(0, 0.3, 1, 1)))
    for i, word in enumerate(boxed_words([*BODY[:4], "-12.50", *BODY[5:]])):
        words.append(replace(word, bbox=(i * 0.05, 0.4, i * 0.05 + 0.04, 0.45)))
    disputed = 8
    unlocated = align_words(regions, words, geometry_pages=[1], check_attribution=True)
    assert unlocated.labels[disputed].correctness is None
    located = align_words(
        regions,
        words,
        geometry_pages=[1],
        check_attribution=True,
        position_resolver=lambda p, r, i, text: words[disputed].bbox if text == "-37.50" else None,
    )
    assert located.labels[disputed].correctness == 0
    assert not located.labels[disputed].attribution_conflicts


def test_attribution_cli_reports_separate_protocol_and_coverage(tmp_path, monkeypatch, capsys):
    words = boxed_words([*BODY, "office"])
    doc = {
        "document_id": "sample",
        "provider": "sample",
        "signal": "word-confidence",
        "cohort": "challenge",
        "annotated_pages": [1],
        "geometry_pages": [1],
        "references": [
            asdict(table("alpha office bravo charlie", "delta echo foxtrot golf hotel india juliet"))
        ],
        "words": [dict(asdict(word), confidence=0.98) for word in words],
    }
    path = tmp_path / "document.jsonl"
    path.write_text(json.dumps(doc) + "\n")
    output = tmp_path / "checked"
    monkeypatch.setattr(
        "sys.argv",
        [
            "carp",
            "align-words",
            "--input",
            str(path),
            "--output-dir",
            str(output),
            "--check-attribution",
            "--workers",
            "2",
        ],
    )
    assert cli.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["protocol"] == ATTRIBUTION_PROTOCOL
    assert report["target"] == ATTRIBUTION_TARGET
    assert report["counts"]["ambiguous_attribution_tokens"] == 1
    assert report["counts"]["scored_units"] == len(words) - 1
    rows = [json.loads(line) for line in (output / "labels.jsonl").read_text().splitlines()]
    assert all(row["target"] == ATTRIBUTION_TARGET for row in rows)
    assert rows[-1]["correctness"] is None
