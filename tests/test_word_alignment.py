import json
from dataclasses import asdict, replace

import pytest

from carp.scoring.pulse.api import grade_parse
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words

SENTENCE = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"


def reference(text=SENTENCE, *, region_id="reference", page=1, **kwargs):
    return ReferenceRegion(region_id=region_id, page=page, text=text, **kwargs)


def predictions(text=SENTENCE, *, page=1, prefix="word"):
    parts = text.split() if isinstance(text, str) else text
    return [NativeWord(unit_id=f"{prefix}-{i}", page=page, text=part) for i, part in enumerate(parts)]


def by_id(result):
    return {label.unit_id: label for label in result.labels}


def test_reference_spanning_many_native_records_preserves_each_word_identity():
    words = predictions()
    result = align_words([reference()], words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert [label.correctness for label in result.labels] == [1] * len(words)
    assert all(label.reference_ids == ("reference",) for label in result.labels)
    assert [token.unit_id for token in result.reference_tokens] == [word.unit_id for word in words]
    assert all(token.operation == "equal" for token in result.reference_tokens)
    assert all(label.tokens[0].reference_token_index == i for i, label in enumerate(result.labels))


def test_substitution_is_charged_to_the_original_native_record():
    words = predictions(SENTENCE.replace("foxtrot", "tango"))
    result = align_words([reference()], words)
    labels = by_id(result)
    assert labels["word-5"].correctness == 0
    assert labels["word-5"].tokens[0].operation == "replace"
    assert labels["word-5"].tokens[0].reference_text == "foxtrot"
    assert labels["word-5"].tokens[0].reference_token_index == 5
    assert all(label.correctness == 1 for key, label in labels.items() if key != "word-5")


def test_emitted_labels_and_reference_deletions_reproduce_pulse_word_error_score(tmp_path):
    text = SENTENCE.replace("charlie ", "").replace("foxtrot", "tango").replace("hotel", "invented hotel")
    words = predictions(text)
    result = align_words([reference()], words)
    truth_path = tmp_path / "truth.json"
    output_path = tmp_path / "output.json"
    truth_path.write_text(json.dumps({"elements": [{"category": "Text", "content": SENTENCE, "page": 1}]}))
    output_path.write_text(
        json.dumps(
            {"elements": [{"category": "Text", "content": word.text, "page": word.page} for word in words]}
        )
    )
    scorer = grade_parse(truth_path, output_path)
    errors = sum(label.incorrect_tokens for label in result.labels)
    errors += sum(token.operation == "delete" for token in result.reference_tokens)
    denominator = max(len(result.reference_tokens), sum(label.token_count for label in result.labels))
    assert 1 - errors / denominator == pytest.approx(scorer["words"])


def test_deleted_reference_token_has_no_invented_prediction():
    words = predictions(SENTENCE.replace("foxtrot ", ""))
    result = align_words([reference()], words)
    assert len(result.labels) == len(words)
    assert all(label.correctness == 1 for label in result.labels)
    deleted = [token for token in result.reference_tokens if token.operation == "delete"]
    assert [(token.text, token.unit_id, token.predicted_token_index) for token in deleted] == [
        ("foxtrot", None, None)
    ]


def test_inserted_native_word_is_labeled_instead_of_excluded():
    words = predictions(SENTENCE.replace("golf", "invented golf"))
    result = align_words([reference()], words)
    labels = by_id(result)
    assert labels["word-6"].correctness == 0
    assert labels["word-6"].status == "spurious"
    assert labels["word-6"].tokens[0].operation == "insert"
    assert all(label.correctness == 1 for key, label in labels.items() if key != "word-6")


def test_extra_duplicate_consumes_only_one_reference_occurrence():
    words = predictions(SENTENCE.replace("foxtrot", "foxtrot foxtrot"))
    first = align_words([reference()], words)
    second = align_words([reference()], words)
    assert first == second
    duplicates = [label for label in first.labels if label.unit_id in ("word-5", "word-6")]
    assert sorted(label.correctness for label in duplicates) == [0, 1]
    assert sum(token.operation == "equal" for token in first.reference_tokens) == 10
    assert sum(label.correctness == 0 for label in first.labels) == 1


def test_sequence_changes_inside_a_region_do_not_pass_as_a_bag_of_words():
    words = predictions(SENTENCE.replace("echo foxtrot", "foxtrot echo"))
    result = align_words([reference()], words)
    assert any(label.correctness == 0 for label in result.labels)
    assert all(label.correctness in (0, 1) for label in result.labels)


def test_whole_reference_blocks_can_move_in_the_output():
    first = "alpha bravo charlie delta echo"
    second = "foxtrot golf hotel india juliet"
    regions = [reference(first, region_id="first"), reference(second, region_id="second")]
    words = predictions(second + " " + first)
    result = align_words(regions, words)
    assert all(label.correctness == 1 for label in result.labels)
    assert [label.reference_ids for label in result.labels] == [("second",)] * 5 + [("first",)] * 5


def test_native_identity_survives_page_sorting_and_matcher_chunk_boundaries():
    regions, words = [], []
    for page in range(17, 0, -1):
        text = f"{SENTENCE} section{page}"
        regions.append(reference(text, region_id=f"reference-{page}", page=page))
        words.extend(predictions(text, page=page, prefix=f"page-{page}"))
    result = align_words(regions, words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(label.correctness == 1 for label in result.labels)
    assert all(label.reference_ids == (f"reference-{label.page}",) for label in result.labels)
    assert len({(token.region_id, token.token_index) for token in result.reference_tokens}) == len(
        result.reference_tokens
    )
    assert all(token.unit_id.startswith(f"page-{token.page}-") for token in result.reference_tokens)


def test_normalization_does_not_lose_the_native_word_id():
    words = predictions(["oﬃce", "in<u>line</u>", "alpha", "bravo", "charlie", "delta"])
    result = align_words([reference("office inline alpha bravo charlie delta")], words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(label.correctness == 1 for label in result.labels)
    assert result.labels[0].tokens[0].text == "office"
    assert result.labels[1].tokens[0].text == "inline"


def test_multitoken_native_record_is_correct_only_when_all_tokens_match():
    words = predictions(
        ["alpha bravo", "charlie WRONG", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    )
    result = align_words([reference()], words)
    assert result.labels[0].correctness == 1
    assert result.labels[0].token_count == 2
    assert result.labels[1].correctness == 0
    assert result.labels[1].token_count == 2
    assert result.labels[1].matched_tokens == 1
    assert result.labels[1].incorrect_tokens == 1


@pytest.mark.parametrize("altered", ["xalpha", "alphax"])
def test_matching_substring_cannot_certify_the_whole_native_word(altered):
    words = predictions(SENTENCE.replace("alpha", altered))
    result = align_words([reference()], words)
    assert result.labels[0].correctness == 0
    assert result.labels[0].token_count == 1
    assert all(label.correctness == 1 for label in result.labels[1:])


def test_cjk_record_expands_to_tokens_without_losing_native_identity():
    words = predictions(["東京", "alpha", "bravo", "charlie", "delta", "echo"])
    result = align_words([reference("東京 alpha bravo charlie delta echo")], words)
    assert len(result.labels) == len(words)
    assert result.labels[0].unit_id == "word-0"
    assert result.labels[0].token_count == 2
    assert result.labels[0].correctness == 1
    assert [token.text for token in result.labels[0].tokens] == ["東", "京"]


def test_partial_native_token_retains_all_reference_claims_for_audit():
    regions = [reference("alpha", region_id="left"), reference("bravo", region_id="right")]
    words = predictions(["alpha-bravo"])
    result = align_words(regions, words)
    assert result.labels[0].correctness == 0
    assert result.labels[0].reason == "partial_native_token_alignment"
    assert set(result.labels[0].reference_ids) == {"left", "right"}
    assert {token.region_id for token in result.reference_tokens if token.unit_id == "word-0"} == {
        "left",
        "right",
    }


def test_numbers_and_checkbox_tokens_receive_word_confidence_labels():
    truth = "Account 12345 status ☑ confirmed alpha bravo charlie delta"
    words = predictions(
        ["Account", "12346", "status", "☐", "confirmed", "alpha", "bravo", "charlie", "delta"]
    )
    result = align_words([reference(truth)], words)
    assert result.labels[1].correctness == 0
    assert result.labels[3].correctness == 0
    assert all(label.token_count == 1 for label in result.labels)
    assert all(label.correctness == 1 for i, label in enumerate(result.labels) if i not in (1, 3))


def test_missing_boxes_do_not_remove_text_from_evaluation():
    words = predictions()
    result = align_words([reference()], words, annotated_pages={1}, geometry_pages=set())
    assert all(label.correctness == 1 for label in result.labels)
    assert not result.trusted_pages


def test_geometry_disabled_boxes_cannot_change_text_labels():
    words = predictions()
    with_boxes = [replace(word, bbox=(0.8, 0.8, 0.9, 0.9)) for word in words]
    base = align_words([reference()], words, geometry_pages=set())
    misplaced = align_words([reference(bbox=(0.0, 0.0, 0.1, 0.1))], with_boxes, geometry_pages=set())
    assert base.labels == misplaced.labels
    assert base.reference_tokens == misplaced.reference_tokens


def test_unannotated_page_does_not_borrow_an_adjacent_reference():
    words = predictions(page=2)
    result = align_words([reference()], words, annotated_pages={1})
    assert len(result.labels) == len(words)
    assert all(label.correctness is None for label in result.labels)
    assert all(label.status == "predicted" for label in result.labels)
    assert all(token.operation != "equal" for token in result.reference_tokens)


def test_known_empty_reference_page_counts_emitted_text_as_extra():
    words = predictions("unreferenced content")
    result = align_words([], words, annotated_pages={1})
    assert [label.correctness for label in result.labels] == [0, 0]
    assert all(label.status == "spurious" for label in result.labels)
    assert not result.reference_tokens


def test_empty_normalized_record_is_retained_as_unknown():
    words = predictions(["<b></b>", *SENTENCE.split()])
    result = align_words([reference()], words)
    assert result.labels[0].unit_id == "word-0"
    assert result.labels[0].correctness is None
    assert result.labels[0].token_count == 0
    assert all(label.correctness == 1 for label in result.labels[1:])


def test_empty_prediction_reports_reference_deficits_without_native_labels():
    result = align_words([reference()], [])
    assert not result.labels
    assert len(result.reference_tokens) == 10
    assert all(token.operation == "delete" for token in result.reference_tokens)
    assert all(token.unit_id is None for token in result.reference_tokens)


def test_reference_tables_are_transcribed_with_separate_cell_matching():
    table = (
        "<table><caption>Quarterly totals</caption><tr><th>North</th><th>South</th></tr>"
        "<tr><td>12345</td><td>67890</td></tr></table>"
    )
    result = align_words(
        [reference(table, category="Table")],
        predictions("Quarterly totals North South 12345 67890"),
    )
    assert len(result.labels) == 6
    assert all(label.correctness == 1 for label in result.labels)
    assert {token.text for token in result.reference_tokens} == {
        "Quarterly",
        "totals",
        "North",
        "South",
        "12345",
        "67890",
    }


def test_result_is_serializable_without_confidence_values():
    result = align_words([reference()], predictions())
    encoded = json.dumps(asdict(result), allow_nan=False)
    assert '"unit_id": "word-0"' in encoded
    assert "confidence" not in asdict(result.labels[0])


def test_words_over_uncertain_reference_region_remain_unknown():
    regions = [
        reference("uncertain content", region_id="uncertain", uncertain=True, bbox=(0, 0, 0.4, 0.4)),
        reference(region_id="known", bbox=(0.5, 0.5, 1, 1)),
    ]
    words = [
        NativeWord(unit_id="uncertain-0", page=1, text="uncertain", bbox=(0.1, 0.1, 0.2, 0.2)),
        NativeWord(unit_id="uncertain-1", page=1, text="content", bbox=(0.2, 0.1, 0.3, 0.2)),
        *[replace(word, bbox=(0.6, 0.6, 0.7, 0.7)) for word in predictions()],
    ]
    result = align_words(regions, words, geometry_pages={1})
    assert all(label.correctness is None for label in result.labels[:2])
    assert all(label.status == "predicted" for label in result.labels[:2])
    assert all(label.correctness == 1 for label in result.labels[2:])
    assert not any(
        token.operation == "delete" and token.region_id == "uncertain" for token in result.reference_tokens
    )


def test_overlapping_figure_does_not_hide_text_supported_by_a_reference():
    regions = [
        reference("Page illustration", region_id="figure", category="Figure", bbox=(0, 0, 1, 1)),
        reference(region_id="known", bbox=(0.1, 0.1, 0.9, 0.9)),
    ]
    words = [replace(word, bbox=(0.2, 0.2, 0.3, 0.3)) for word in predictions()]
    words.append(NativeWord(unit_id="logo", page=1, text="logo", bbox=(0.05, 0.05, 0.1, 0.1)))
    result = align_words(regions, words, geometry_pages={1})
    assert all(label.correctness == 1 for label in result.labels[:-1])
    assert result.labels[-1].correctness is None
    assert result.labels[-1].status == "predicted"


def test_leftovers_on_incomplete_reference_page_are_not_assumed_spurious():
    regions = [reference("uncertain content", region_id="uncertain", uncertain=True), reference()]
    words = [*predictions(), NativeWord(unit_id="leftover", page=1, text="unresolved")]
    result = align_words(regions, words, geometry_pages=set())
    assert all(label.correctness == 1 for label in result.labels[:-1])
    assert result.labels[-1].correctness is None
    assert result.labels[-1].status == "predicted"


@pytest.mark.parametrize("page", [0, -1, True, 1.5])
def test_invalid_native_page_cannot_silently_become_page_one(page):
    with pytest.raises(ValueError):
        align_words([reference()], [NativeWord(unit_id="invalid", page=page, text="alpha")])


def test_duplicate_native_ids_are_rejected_before_alignment():
    words = [
        NativeWord(unit_id="same", page=1, text="alpha"),
        NativeWord(unit_id="same", page=1, text="bravo"),
    ]
    with pytest.raises(ValueError, match="duplicate|Duplicate|unique"):
        align_words([reference()], words)


def test_provider_owned_regions_restore_interleaved_columns_without_reference_geometry():
    left = (
        "The curious otter follows a winding river through the quiet forest "
        "before returning to its comfortable den"
    )
    right = (
        "Several distant mountains remain covered by winter snow while patient "
        "climbers prepare equipment for their challenging journey"
    )
    refs = [reference(left, region_id="first"), reference(right, region_id="second")]
    words = []
    for row, pair in enumerate(zip(left.split(), right.split(), strict=True)):
        for column, token in enumerate(pair):
            x = 0.1 + 0.5 * column
            words.append(NativeWord(f"column-{column}-word-{row}", 1, token, (x, row, x + 0.1, row + 0.5)))
    regions = [
        SourceRegion("native-left", 1, (0, 0, 0.4, 30)),
        SourceRegion("native-right", 1, (0.5, 0, 1, 30)),
    ]
    original = align_words(refs, words)
    grouped = align_words(refs, words, source_regions=regions)
    assert any(label.correctness == 0 for label in original.labels)
    assert all(label.correctness == 1 for label in grouped.labels)
    assert [label.unit_id for label in grouped.labels] == [word.unit_id for word in words]
    assert len(grouped.source_assignments) == len(words)
    assert [assignment.source_region_id for assignment in grouped.source_assignments] == [
        "native-left",
        "native-right",
    ] * (len(words) // 2)
    assert all(assignment.reason == "provider_geometry" for assignment in grouped.source_assignments)


def test_source_region_grouping_retains_native_order_inside_each_region():
    words = predictions(SENTENCE)
    words[3], words[4] = words[4], words[3]
    words = [replace(word, source_region_id="native-parent") for word in words]
    result = align_words([reference()], words, source_regions=[SourceRegion("native-parent", 1)])
    assert any(label.correctness == 0 for label in result.labels)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(assignment.reason == "native_parent" for assignment in result.source_assignments)


def test_declared_native_parent_overrides_overlapping_geometry():
    word = NativeWord("native-word", 1, "cat", (0, 0, 1, 1), source_region_id="declared")
    regions = [SourceRegion("overlap", 1, (0, 0, 1, 1)), SourceRegion("declared", 1, (3, 3, 4, 4))]
    result = align_words([reference("cat")], [word], source_regions=regions)
    assert result.labels[0].correctness == 1
    assignment = result.source_assignments[0]
    assert assignment.source_region_id == "declared"
    assert assignment.reason == "native_parent"
    assert assignment.overlap_fraction is None


def test_missing_geometry_and_unassigned_words_are_retained_at_page_end():
    words = predictions(SENTENCE)
    words = [replace(word, bbox=(0, 0, 1, 1)) for word in words[:-1]] + words[-1:]
    words.insert(0, words.pop())
    words.append(NativeWord("unassigned-extra", 1, "invented", (5, 5, 6, 6)))
    result = align_words(
        [reference()], words, source_regions=[SourceRegion("native-parent", 1, (0, 0, 2, 2))]
    )
    labels = by_id(result)
    assert labels["unassigned-extra"].correctness == 0
    assert labels["unassigned-extra"].status == "spurious"
    assert all(labels[f"word-{i}"].correctness == 1 for i in range(10))
    assignments = {assignment.unit_id: assignment for assignment in result.source_assignments}
    assert assignments["unassigned-extra"].reason == "no_source_region_candidate"
    assert assignments["word-9"].reason == "missing_native_geometry"
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]


def test_source_geometry_prefers_coverage_then_smaller_region_then_provider_order():
    word = NativeWord("word", 1, "cat", (0, 0, 2, 2))
    regions = [
        SourceRegion("broad", 1, (-1, -1, 3, 3)),
        SourceRegion("partial", 1, (0, 0, 1, 2)),
        SourceRegion("first-tight", 1, (0, 0, 2, 2)),
        SourceRegion("second-tight", 1, (0, 0, 2, 2)),
    ]
    result = align_words([reference("cat")], [word], source_regions=regions)
    assignment = result.source_assignments[0]
    assert assignment.source_region_id == "first-tight"
    assert assignment.candidate_count == 4
    assert assignment.tied_candidates == 2
    assert assignment.overlap_fraction == 1


def test_source_region_assignment_does_not_borrow_other_page_geometry():
    word = NativeWord("word", 1, "cat", (0, 0, 1, 1))
    result = align_words(
        [reference("cat")], [word], source_regions=[SourceRegion("other-page", 2, (0, 0, 1, 1))]
    )
    assert result.source_assignments[0].source_region_id is None
    assert result.source_assignments[0].reason == "no_source_region_candidate"
    assert result.labels[0].correctness == 1


@pytest.mark.parametrize("source_regions", [None, [SourceRegion("parent", 2)]])
def test_native_parent_must_exist_on_the_word_page(source_regions):
    word = NativeWord("word", 1, "cat", source_region_id="parent")
    with pytest.raises(ValueError, match="source region|source regions"):
        align_words([reference("cat")], [word], source_regions=source_regions)


def test_source_region_ids_can_repeat_across_pages_but_not_within_a_page():
    words = [NativeWord(f"word-{page}", page, "cat", source_region_id="parent") for page in (1, 2)]
    refs = [reference("cat", page=page) for page in (1, 2)]
    sources = [SourceRegion("parent", page) for page in (1, 2)]
    result = align_words(refs, words, source_regions=sources)
    assert [assignment.source_region_index for assignment in result.source_assignments] == [0, 1]
    assert all(label.correctness == 1 for label in result.labels)
    with pytest.raises(ValueError, match="unique within a page"):
        align_words(refs, words, source_regions=sources + sources[:1])


@pytest.mark.parametrize(
    ("text", "native_records"),
    [
        (
            "春天的微风吹过安静的森林，小鸟在树枝上歌唱。",
            list("春天的微风吹过安静的森林，小鸟在树枝上歌唱。"),
        ),
        (
            "日本語の文章を正確に読み取った結果を検証します。",
            list("日本語の文章を正確に読み取った結果を検証します。"),
        ),
        ("这里展示多个词语", ["这里", "展示", "多个", "词语"]),
        ("中文 English 12.50% 价格", ["中", "文", "English", "12.50%", "价", "格"]),
    ],
)
def test_native_cjk_segmentation_does_not_invent_character_span_errors(text, native_records):
    words = predictions(native_records)
    result = align_words([reference(text)], words)
    assert [label.correctness for label in result.labels] == [1] * len(words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(token.operation == "equal" for token in result.reference_tokens)
    assert not result.omissions


def test_canonical_token_stream_preserves_latin_numeric_and_punctuation_errors():
    text = "中文 alpha-beta 1,234.50 12:30 v2.0 结束"
    records = ["中", "文", "alpha-beta", "1,234.50", "12:30", "v2.0", "结", "束"]
    result = align_words([reference(text)], predictions(records))
    assert all(label.correctness == 1 for label in result.labels)
    changed = records.copy()
    changed[2] = "alphaXbeta"
    changed[3] = "1,234.51"
    result = align_words([reference(text)], predictions(changed))
    assert [label.correctness for label in result.labels] == [1, 1, 0, 0, 1, 1, 1, 1]
    assert by_id(result)["word-2"].tokens[0].reference_text == "alpha-beta"
    assert by_id(result)["word-3"].tokens[0].reference_text == "1,234.50"


def test_repeated_cjk_characters_do_not_allow_an_extra_native_occurrence():
    text = "山河山河春风秋雨"
    words = predictions(list("山河山河山春风秋雨"))
    result = align_words([reference(text)], words)
    assert sum(label.correctness == 1 for label in result.labels) == len(text)
    assert sum(label.correctness == 0 for label in result.labels) == 1
    assert sum(token.operation == "equal" for token in result.reference_tokens) == len(text)
