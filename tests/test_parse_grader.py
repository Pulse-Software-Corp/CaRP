import json
from pathlib import Path
from threading import Event

import pytest

from carp.scoring import (
    DEFAULT_WEIGHTS,
    RUBRIC,
    GradingStopped,
    OutputExpired,
    Unreadable,
    grade_parse,
    overall,
    run_overall,
    run_scores,
)
from carp.scoring.pulse.disk_document import read_document
from carp.scoring.pulse.edit_distance import Alignment
from carp.scoring.pulse.matching import search


def _box(row: int) -> list[float]:
    top, bottom = row / 10, (row + 1) / 10 - 0.02
    return [0.1, top, 0.9, top, 0.9, bottom, 0.1, bottom]


def _element(content: str, category: str = "Text", **extra: object) -> dict:
    return {"category": category, "content": content, "page": 1, **extra}


def _files(tmp_path: Path, truth: list[dict], output: list[dict]) -> tuple[Path, Path]:
    paths = tmp_path / "truth.json", tmp_path / "prediction.json"
    for path, elements in zip(paths, (truth, output), strict=True):
        path.write_text(json.dumps({"elements": elements}), encoding="utf-8")
    return paths


@pytest.fixture
def complete_document() -> list[dict]:
    return [
        _element("# Sample heading", "Title", bbox=_box(0)),
        _element("**Bold** and plain words with amount 123.45 [x] Approved", bbox=_box(1)),
        _element(
            "<table><tr><td>Item</td><td>Price</td></tr><tr><td>Widget</td><td>12</td></tr></table>",
            "Table",
            bbox=_box(2),
        ),
        _element(r"x^{2} + y = 3", "Formula", bbox=_box(3)),
    ]


def test_identity_scores_every_item_one(tmp_path: Path, complete_document: list[dict]) -> None:
    scores = grade_parse(*_files(tmp_path, complete_document, complete_document))
    assert tuple(scores) == RUBRIC
    assert set(scores.values()) == {1.0}
    assert overall(scores, DEFAULT_WEIGHTS) == 1.0


def test_empty_prediction_is_scored_as_missing_content(tmp_path: Path, complete_document: list[dict]) -> None:
    scores = grade_parse(*_files(tmp_path, complete_document, []))
    assert scores == dict.fromkeys(RUBRIC, 0.0)
    assert overall(scores, DEFAULT_WEIGHTS) == 0.0


@pytest.mark.parametrize("box", [None, [0.1, 0.1, 0.9, 0.2]])
def test_missing_or_four_number_prediction_box_loses_layout_credit(tmp_path: Path, box: object) -> None:
    truth = [_element("Example line", bbox=_box(1))]
    prediction = [_element("Example line", bbox=box)]
    scores = grade_parse(*_files(tmp_path, truth, prediction))
    assert scores["words"] == 1.0
    assert scores["layout"] == 0.0


def test_misplaced_matched_text_loses_layout_credit(tmp_path: Path) -> None:
    truth = [_element("Example line", bbox=_box(1))]
    prediction = [_element("Example line", bbox=_box(8))]
    scores = grade_parse(*_files(tmp_path, truth, prediction))
    assert scores["words"] == 1.0
    assert scores["layout"] == 0.0


def test_layout_credits_fractional_overlap(tmp_path: Path) -> None:
    box = _box(1)
    shifted = [coordinate + 0.02 if index % 2 else coordinate for index, coordinate in enumerate(box)]
    truth = [_element("Example line", bbox=box)]
    prediction = [_element("Example line", bbox=shifted)]
    assert grade_parse(*_files(tmp_path, truth, prediction))["layout"] == pytest.approx(0.6)


@pytest.mark.parametrize("rows", [("Yes", "Yes Yes"), ("☑ Yes", "☐ Yes ☑ Yes")])
def test_repeated_short_rows_score_perfectly_against_themselves(
    tmp_path: Path, rows: tuple[str, str]
) -> None:
    document = [_element(row) for row in rows]
    scores = grade_parse(*_files(tmp_path, document, document))
    assert scores["words"] == scores["structure"] == scores["paragraphs"] == 1.0
    assert set(scores.values()) == {1.0}


@pytest.mark.parametrize(
    ("mark", "selection", "expected"),
    [("[x]", {"selected": True}, 1.0), ("[ ]", {"selected": False}, 1.0), ("[ ]", {}, 0.0)],
)
def test_selection_flags_match_written_checkboxes(
    tmp_path: Path, mark: str, selection: dict[str, bool], expected: float
) -> None:
    text = "Accept the example terms"
    paths = _files(tmp_path, [_element(f"{mark} {text}")], [_element(text, **selection)])
    assert grade_parse(*paths)["checkboxes"] == expected


def test_explicit_false_marks_an_unchecked_table_cell(tmp_path: Path) -> None:
    truth = [_element("<table><tr><td>[ ] Accept</td></tr></table>", "Table")]
    prediction = [_element("<table><tr><td>Accept</td></tr></table>", "Table", cells=[{"selected": False}])]
    assert grade_parse(*_files(tmp_path, truth, prediction))["checkboxes"] == 1.0


def test_longer_number_keeps_its_short_block_match(tmp_path: Path) -> None:
    paths = _files(tmp_path, [_element("Total 12")], [_element("Total 1234")])
    scores = grade_parse(*paths)
    assert scores["words"] == scores["structure"] == scores["paragraphs"] == 1.0
    assert scores["numbers"] == 0.0


def test_unmatched_punctuation_counts_as_an_extra_word(tmp_path: Path) -> None:
    truth = [_element("Review completed")]
    prediction = [*truth, _element("!")]
    assert grade_parse(*_files(tmp_path, truth, prediction))["words"] == pytest.approx(2 / 3)


def test_digit_errors_are_separate_from_words(tmp_path: Path) -> None:
    paths = _files(tmp_path, [_element("The amount is 123")], [_element("The amount is 456")])
    scores = grade_parse(*paths)
    assert scores["words"] == 1.0
    assert scores["numbers"] == 0.0


def test_missing_table_is_penalized(tmp_path: Path) -> None:
    tables = [_element("<table><tr><td>Example</td><td>12</td></tr></table>", "Table")]
    scores = grade_parse(*_files(tmp_path, tables, []))
    assert scores["tables"] == scores["numbers"] == 0.0


def test_aggregation_preserves_native_weights_and_applicability() -> None:
    assert sum(DEFAULT_WEIGHTS.values()) == 100
    assert DEFAULT_WEIGHTS["words"] == 12
    assert set(DEFAULT_WEIGHTS.values()) == {11, 12}
    assert overall({"words": 1.0, "numbers": 0.0}, DEFAULT_WEIGHTS) == 12 / 23
    assert overall({}, DEFAULT_WEIGHTS) is None
    documents = [{"words": 0.8, "tables": 0.2}, {"words": 0.6}]
    assert run_scores(documents, RUBRIC) == {"words": 0.7, "tables": 0.2}
    assert run_overall([0.8, 0.6]) == 0.7
    assert run_overall([]) is None


def test_missing_elements_and_malformed_json_are_explicit_failures(tmp_path: Path) -> None:
    truth, prediction = _files(tmp_path, [_element("Example")], [])
    prediction.write_text('{"markdown": "Example"}')
    with pytest.raises(OutputExpired):
        grade_parse(truth, prediction)
    prediction.write_text('{"elements": [')
    with pytest.raises(Unreadable):
        grade_parse(truth, prediction)


def test_cancellation_event_is_observed(tmp_path: Path) -> None:
    paths = _files(tmp_path, [_element("Example")], [_element("Example")])
    stop = Event()
    stop.set()
    with pytest.raises(GradingStopped):
        grade_parse(*paths, stop=stop)


@pytest.mark.parametrize("float_sides", [(True, False), (False, True), (True, True)])
def test_whole_float_pages_preserve_page_assignments_and_identity_scores(
    tmp_path: Path, float_sides: tuple[bool, bool]
) -> None:
    elements = [
        _element("Unique first page line", page=1, bbox=_box(1)),
        _element("Unique fifth page line", page=5, bbox=_box(1)),
    ]
    documents = [
        [
            {**element, "page": float(element["page"]) if use_float else element["page"]}
            for element in elements
        ]
        for use_float in float_sides
    ]
    paths = _files(tmp_path, *documents)
    for path in paths:
        document = read_document(path, output=False)
        assert document.pages == (1, 5)
        assert [document.block(index).page for index in range(len(document))] == [1, 5]
        assert all(type(page) is int for page in document.pages)
    scores = grade_parse(*paths)
    assert scores == {"words": 1.0, "layout": 1.0, "structure": 1.0, "paragraphs": 1.0}


@pytest.mark.parametrize(
    "page", [True, False, None, "5", 0, -5, 0.0, -5.0, 5.5, float("nan"), float("inf"), -float("inf")]
)
def test_invalid_pages_keep_first_page_fallback(tmp_path: Path, page: object) -> None:
    truth, prediction = _files(tmp_path, [_element("Example line")], [_element("Example line", page=page)])
    document = read_document(prediction, output=True)
    assert document.pages == (1,)
    assert type(document.block(0).page) is int
    assert grade_parse(truth, prediction)["words"] == 1.0


def test_control_whitespace_keeps_styled_text_aligned(tmp_path: Path) -> None:
    truth = [_element("**Bold** **words** and plain text")]
    output = [_element("\x1c**Bold\x1d\x1e\x1fwords** and plain text\x1c")]
    paths = _files(tmp_path, truth, output)
    document = read_document(paths[1], output=True)
    block = document.block(0)
    assert block.text == "Bold words and plain text"
    assert block.styles[:10] == bytes([1] * 4 + [0] + [1] * 5)
    scores = grade_parse(*paths)
    assert scores["words"] == scores["text_styles"] == 1.0


@pytest.mark.parametrize("text_is_truth", [True, False])
@pytest.mark.parametrize(
    ("distance", "locations"),
    [(-1, []), (0, []), (0, None), (0, [(None, 0), (0, -1), (0, None)])],
    ids=["failed-distance", "empty", "missing", "invalid"],
)
def test_text_without_a_valid_table_location_is_counted_as_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text_is_truth: bool,
    distance: int,
    locations: list | None,
) -> None:
    content = "Example table content"
    text = [_element(content)]
    table = [_element(f"<table><tr><td>{content}</td></tr></table>", "Table")]
    truth, prediction = (text, table) if text_is_truth else (table, text)
    paths = _files(tmp_path, truth, prediction)
    native_align = search.aligned

    def align(query: str, target: str, **options: object) -> Alignment:
        if query == target and len(query) == len(content) and options.get("mode") == "HW":
            return Alignment(
                distance,
                tuple(
                    (first, last)
                    for first, last in (locations or [])
                    if first is not None and last is not None
                ),
            )
        return native_align(query, target, **options)

    assert "words" not in grade_parse(*paths)
    monkeypatch.setattr(search, "aligned", align)
    assert grade_parse(*paths)["words"] == 0.0
