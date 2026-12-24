from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_sequences
from carp.word_joins import align_words


def columns():
    regions, words = [], []
    for column, text in enumerate(
        (
            "wind over the field grows warm each sunny morning brings another day",
            "there are several large trees around our courtyard beside the small hedge",
        )
    ):
        x = 0.1 + 0.45 * column
        regions.append(w.ReferenceRegion(str(column), 1, text, bbox=(x, 0.1, x + 0.4, 0.6)))
        for i, word in enumerate(text.split()):
            left, y = x + (i % 3) * 0.08, 0.1 + (i // 3) * 0.05
            words.append(w.NativeWord(str(len(words)), 1, word, (left, y, left + 0.07, y + 0.04)))
    words.sort(key=lambda word: (word.bbox[1], word.bbox[0]))
    for i, name in enumerate(("Spring", "Summer", "Fall", "Winter", "January")):
        box = (0.1, 0.61 + i * 0.06, 0.3, 0.65 + i * 0.06)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
    return regions, words


def test_columns_recover_all_tokens_without_changing_input_order():
    regions, words = columns()
    before = w.align_words(regions, words, geometry_pages={1})
    assert len(before.omissions) == 24
    after = align_words(regions, words, geometry_pages={1})
    assert after.trusted_pages == (1,) and not after.omissions
    assert [label.unit_id for label in after.labels] == [word.unit_id for word in words]
    assert after.labels[24:] == before.labels[24:]
    for label in after.labels[:24]:
        col, pos = divmod(int(label.unit_id), 12)
        target = after.reference_tokens[int(label.unit_id)]
        assert label.reason == "exact_region_sequence" and label.correctness == 1
        assert target.unit_id == label.unit_id
        assert label.tokens == (w.TokenAlignment(0, target.text, "equal", str(col), 1, pos, target.text),)
    for key in ("correct_units", "prediction_equal", "reference_equal"):
        assert after.accounting[key] == len(words)
    assert after.accounting["incorrect_units"] == after.accounting["prediction_insert"] == 0
    assert word_sequences.recover(after, regions, words, {1}) == after


def interrupted_title():
    title = "BRIGHT Painted Portraits,"
    body = "Shown at noon in the parlor from Tuesday to Friday."
    regions = [
        w.ReferenceRegion("title", 1, title, "title", (0.2, 0.1, 0.8, 0.26)),
        w.ReferenceRegion("body", 1, body, "paragraph", (0.1, 0.28, 0.91, 0.36)),
    ]
    boxes = [(0.4, 0.1, 0.6, 0.14), (0.22, 0.17, 0.44, 0.24), (0.47, 0.17, 0.78, 0.24)]
    heading = [
        w.NativeWord(f"h{i}", 1, text, box)
        for i, (text, box) in enumerate(zip(title.split(), boxes, strict=True))
    ]
    line = []
    for i, text in enumerate(body.split()):
        x = 0.1 + 0.07 * i
        line.append(w.NativeWord(f"p{i}", 1, text, (x, 0.28, x + 0.06, 0.31)))
    return regions, heading[:1] + line[:3] + heading[1:] + line[3:]


def test_two_complete_regions_can_recover_without_granting_page_trust():
    regions, words = interrupted_title()
    before = w.align_words(regions, words, geometry_pages={1})
    assert before.labels[5].tokens[0].reference_text == "Shown"
    assert len(before.omissions) == 5
    after = align_words(regions, words, geometry_pages={1})
    assert before.trusted_pages == after.trusted_pages == ()
    assert not after.omissions
    assert after.labels[6:] == before.labels[6:]
    targets = [("title", 0), ("body", 0), ("body", 1), ("body", 2), ("title", 1), ("title", 2)]
    for label, word, (region, index) in zip(after.labels[:6], words[:6], targets, strict=True):
        assert label.unit_id == word.unit_id
        assert label.tokens == (w.TokenAlignment(0, word.text, "equal", region, 1, index, word.text),)
        assert label.reason == "exact_region_sequence" and label.correctness == 1
    assert [r.unit_id for r in after.reference_tokens[:6]] == ["h0", "h1", "h2", "p0", "p1", "p2"]
    for key in ("correct_units", "prediction_equal", "reference_equal"):
        assert after.accounting[key] == len(words)
    for key in (
        "incorrect_units",
        "reference_delete",
        "prediction_insert",
        "prediction_replace",
        "reference_replace",
    ):
        assert after.accounting[key] == 0


def test_unrelated_unboxed_text_does_not_disable_local_word_order():
    regions, words = interrupted_title()
    regions.append(w.ReferenceRegion("other", 1, "Unrelated", "paragraph", None))
    words.append(w.NativeWord("other", 1, "Unrelated", None))
    after = align_words(regions, words, geometry_pages={1})
    assert all(row.correctness == 1 for row in after.labels)
    assert after.labels[-1].reason != "exact_region_sequence"
    assert after.labels[5].tokens[0].reference_text == "Portraits,"


@pytest.mark.parametrize(
    "issue", ["unverified", "source", "missing", "ambiguous", "uncertain", "extra", "typo", "outside"]
)
def test_untrusted_page_requires_two_complete_unambiguous_ocr_regions(issue):
    regions, words = interrupted_title()
    sources = []
    if issue == "source":
        sources.append(w.SourceRegion("block", 1, (0, 0, 1, 1)))
    elif issue == "missing":
        words[2] = replace(words[2], bbox=None)
    elif issue == "ambiguous":
        regions.append(replace(regions[0], region_id="duplicate"))
    elif issue == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif issue == "extra":
        words.insert(1, replace(words[0], unit_id="extra"))
    elif issue == "typo":
        words[2] = replace(words[2], text="At")
    elif issue == "outside":
        words.insert(1, w.NativeWord("extra", 1, "more", (0.21, 0.7, 0.3, 0.72)))
    pages = set() if issue == "unverified" else {1}
    before = w.align_words(regions, words, geometry_pages=pages, source_regions=sources)
    after = align_words(regions, words, geometry_pages=pages, source_regions=sources)
    assert after.labels == before.labels
    assert after.reference_tokens == before.reference_tokens


@pytest.mark.parametrize(
    "issue",
    [
        "ambiguous",
        "unverified",
        "nontext",
        "uncertain",
        "table",
        "alternative",
        "missing",
        "collapsed",
        "markup",
    ],
)
def test_no_credit_for_insufficient_or_conflicting_evidence(issue):
    regions, words = columns()
    before = w.align_words(regions, words, geometry_pages={1})
    first = regions[0]
    if issue == "ambiguous":
        regions.append(replace(first, region_id="other"))
    if issue == "nontext":
        regions[0] = replace(first, category="figure")
    if issue == "uncertain":
        regions[0] = replace(first, uncertain=True)
    if issue == "table":
        regions[0] = replace(first, category="table")
    if issue == "alternative":
        regions[0] = replace(first, alternatives=("wind over the meadow",))
    if issue == "markup":
        regions[0] = replace(first, text="<code>" + first.text + "</code>")
    if issue == "missing":
        regions[0] = replace(first, bbox=None)
    if issue == "collapsed":
        words = [replace(t, bbox=words[0].bbox) if int(t.unit_id) < 12 else t for t in words[:24]] + words[
            24:
        ]
    pages = set() if issue == "unverified" else {1}
    result = word_sequences.recover(before, regions, words, pages)
    assert result.reference_tokens[:12] == before.reference_tokens[:12]


def test_repeated_words_and_genuine_differences_keep_their_errors():
    regions, words = columns()
    words.insert(1, replace(words[0], unit_id="duplicate"))
    words[2] = replace(words[2], text="Over")
    result = align_words(regions, words, geometry_pages={1})
    assert result.labels[2].correctness == 0
    assert not any(label.reason == "exact_region_sequence" for label in result.labels[:3])
    assert sum(label.correctness == 1 for label in result.labels[:2]) <= 1
    assert any(label.reason == "exact_region_sequence" for label in result.labels[3:])


def test_reassignment_cannot_orphan_an_existing_word_or_a_reference():
    regions, words = columns()
    before = w.align_words(regions, words, geometry_pages={1})
    labels, refs = list(before.labels), list(before.reference_tokens)
    for i in (0, 1):
        dest = 1 - i
        t = refs[dest]
        labels[i] = replace(
            labels[i], tokens=(w.TokenAlignment(0, words[i].text, "replace", t.region_id, 1, dest, t.text),)
        )
        refs[dest] = replace(t, operation="replace", unit_id=words[i].unit_id, predicted_token_index=0)
    assert word_sequences._closed({0: 0}, labels, refs) == {}
    assert word_sequences._closed({0: 0, 1: 1}, labels, refs) == {0: 0, 1: 1}
    refs[0] = replace(refs[0], unit_id=words[5].unit_id)
    assert word_sequences._closed({0: 0, 1: 1}, labels, refs) == {}


@pytest.mark.parametrize("start", [0.1, 0.24])
def test_two_forward_runs_do_not_establish_order_when_their_boxes_repeat(start):
    regions, words = interrupted_title()
    for k in range(6, len(words)):
        x = start + (k - 6) * 0.07
        words[k] = replace(words[k], bbox=(x, 0.28, x + 0.06, 0.31))
    before = w.align_words(regions, words, geometry_pages={1})
    assert not before.trusted_pages
    assert word_sequences.recover(before, regions, words, set(), verified_pages={1}) == before


def test_wide_forward_gap_between_runs_keeps_both_readings():
    regions, words = interrupted_title()
    for k in range(6, len(words)):
        x = 0.405 + (k - 6) * 0.07
        words[k] = replace(words[k], bbox=(x, 0.28, x + 0.06, 0.31))
    assert all(t.correctness for t in align_words(regions, words, geometry_pages={1}).labels)
