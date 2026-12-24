from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import align_words
from carp.word_page_links import recover

BOX = (0.1, 0.1, 0.8, 0.3)
OTHER = (0.1, 0.5, 0.8, 0.7)


def line(page, text, y=0.12):
    result = []
    for i, token in enumerate(text.split()):
        x = 0.11 + i * 0.08
        result.append(w.NativeWord(f"{page}-{i}", page, token, (x, y, x + 0.07, y + 0.03)))
    return result


def counts(labels, refs):
    totals = Counter(
        correct_units=sum(label.correctness == 1 for label in labels),
        incorrect_units=sum(label.correctness == 0 for label in labels),
        unknown_units=sum(label.correctness is None for label in labels),
        labeled_units=sum(label.correctness is not None for label in labels),
    )
    totals.update("prediction_" + t.operation for label in labels for t in label.tokens)
    totals.update("reference_" + t.operation for t in refs)
    return totals


def alignment(regions, words, links):
    labels, refs = [], []
    for region in regions:
        for n, text in enumerate(region.text.split()):
            refs.append(w.ReferenceTokenAlignment(region.region_id, region.page, n, text, "delete"))
    for word, j in zip(words, links, strict=True):
        ids = ()
        token = w.TokenAlignment(0, word.text, "insert")
        if j is not None:
            ref = refs[j]
            op = "equal" if ref.text == word.text else "replace"
            refs[j] = replace(ref, operation=op, unit_id=word.unit_id, predicted_token_index=0)
            ids = (ref.region_id,)
            token = w.TokenAlignment(0, word.text, op, ref.region_id, ref.page, ref.token_index, ref.text)
        correct = int(token.operation == "equal")
        labels.append(
            w.WordAlignment(
                word.unit_id,
                word.page,
                correct,
                "predicted" if ids else "spurious",
                "all_native_tokens_equal" if correct else "token_edit_error",
                1,
                correct,
                1 - correct,
                ids,
                (token,),
            )
        )
    return w.AlignmentResult(tuple(labels), tuple(refs), dict(counts(labels, refs)), (1, 2))


def test_figure_words_cannot_take_a_different_pages_title():
    text = "spring and winter"
    regions = [
        w.ReferenceRegion("logo", 1, "", "figure", BOX),
        w.ReferenceRegion("title", 2, text, "title", BOX),
    ]
    words = line(1, text)
    for p in (1, 2):
        for i in range(6):
            name = f"Anchor{p}_{i}"
            y = 0.35 + 0.08 * i
            box = (0.1, y, 0.2, y + 0.03)
            regions.append(w.ReferenceRegion(name, p, name, bbox=box))
            words.append(w.NativeWord(name, p, name, box))
    regions.sort(key=lambda r: r.page)
    before = w.align_words(regions, words, geometry_pages={1, 2})
    assert all(label.tokens[0].reference_page == 2 for label in before.labels[:3])
    after = align_words(regions, words, geometry_pages={1, 2})
    assert after.trusted_pages == before.trusted_pages == (1, 2)
    assert after.labels[3:] == before.labels[3:]
    for label in after.labels[:3]:
        assert label.correctness is None and label.reason == "excluded_reference_region"
        assert not label.reference_ids and label.tokens[0].operation == "unknown"
    assert [r.text for r in after.omissions] == text.split()
    assert after.accounting["prediction_unknown"] == after.accounting["unknown_units"] == 3
    assert after.accounting["reference_delete"] == 3
    assert after.accounting["correct_units"] == after.accounting["labeled_units"] == 12


def test_displaced_links_move_together_and_remain_reciprocal():
    regions = [
        w.ReferenceRegion("one", 1, "warm sunny days", bbox=BOX),
        w.ReferenceRegion("two", 2, "warm summer nights", bbox=BOX),
        w.ReferenceRegion("three", 2, "rain and thunder", bbox=OTHER),
    ]
    words = line(1, regions[0].text) + line(2, regions[1].text)
    words += [replace(v, unit_id="extra" + v.unit_id) for v in line(2, regions[2].text, 0.52)]
    before = alignment(regions, words, [3, 4, 5, 6, 7, 8, None, None, None])
    after = recover(before, regions, words, {1, 2})
    assert not after.omissions
    assert Counter(after.accounting) == counts(after.labels, after.reference_tokens)
    for label, ref in zip(after.labels, after.reference_tokens, strict=True):
        assert label.correctness == 1 and label.unit_id == ref.unit_id
        assert ref.page == label.page == label.tokens[0].reference_page
        assert ref.token_index == label.tokens[0].reference_token_index
    assert recover(after, regions, words, {1, 2}) == after
    assert recover(before, regions, [*words[:-1], replace(words[-1], bbox=None)], {1, 2}) == before


@pytest.mark.parametrize(
    "condition",
    ["overlap", "uncertain", "alternate", "missing", "unverified", "wrap", "repeated", "reversed", "digits"],
)
def test_no_unresolved_or_ambiguous_reassignment(condition):
    text = "one two three" if condition != "digits" else "1 2 3"
    regions = [w.ReferenceRegion("one", 1, text, bbox=BOX), w.ReferenceRegion("two", 2, text, bbox=OTHER)]
    words = line(1, text)
    pages = {1, 2}
    if condition == "overlap":
        regions.append(w.ReferenceRegion("mask", 1, "", "figure", BOX))
    if condition == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    if condition == "alternate":
        regions[0] = replace(regions[0], alternatives=("two one three",))
    if condition == "missing":
        regions[0] = replace(regions[0], bbox=None)
    if condition == "unverified":
        pages = {1}
    if condition == "repeated":
        regions[0] = replace(regions[0], text=text + " " + text)
    if condition == "reversed":
        words[1] = replace(words[1], bbox=words[0].bbox)
    n = len(regions[0].text.split())
    before = alignment(regions, words, [n, n + 1, n + 2])
    if condition == "wrap":
        refs = list(before.reference_tokens)
        refs[n] = replace(refs[n], suffix_unit_id="other")
        before = replace(before, reference_tokens=tuple(refs))
    assert recover(before, regions, words, pages) == before


def test_complete_local_row_can_displace_remote_figure_words():
    regions = [
        w.ReferenceRegion("image", 1, "", "figure", BOX),
        w.ReferenceRegion("row", 2, "one long line", bbox=BOX),
        w.ReferenceRegion("far", 2, "one old thing", bbox=OTHER),
    ]
    words = line(1, "one odd example") + line(2, regions[1].text)
    before = alignment(regions, words, range(6))
    after = recover(before, regions, words, {1, 2})
    assert [label.correctness for label in after.labels] == [None, None, None, 1, 1, 1]
    assert {r.region_id for r in after.omissions} == {"far"}
    assert Counter(after.accounting) == counts(after.labels, after.reference_tokens)
    regions.append(w.ReferenceRegion("caption", 1, "another possible target", bbox=BOX))
    assert recover(before, regions, words, {1, 2}) == before


def test_untrusted_page_requires_full_region_and_existing_anchors():
    text = "early birds fly through the trees"
    regions = [
        w.ReferenceRegion("one", 1, text, bbox=BOX),
        w.ReferenceRegion("two", 2, "wrong heading", bbox=OTHER),
    ]
    words = line(1, text)
    before = alignment(regions, words, [0, 1, 6, 7, None, None])
    assert recover(before, regions, words, {2}) == before
    after = recover(before, regions, words, {2}, verified_pages={1, 2})
    assert all(label.correctness == 1 for label in after.labels)
    assert [r.text for r in after.omissions] == ["wrong", "heading"]
    assert Counter(after.accounting) == counts(after.labels, after.reference_tokens)
    assert (
        recover(before, regions, [replace(words[0], bbox=None), *words[1:]], {2}, verified_pages={1, 2})
        == before
    )


def test_table_phrase_must_fit_one_cell():
    regions = [
        w.ReferenceRegion("local", 1, "bright blue sky", "table", BOX),
        w.ReferenceRegion("other", 2, "bright blue sky", bbox=OTHER),
    ]
    words = line(1, regions[0].text)
    before = alignment(regions, words, [3, 4, 5])
    regions[0] = replace(regions[0], text="<table><tr><td>bright blue</td><td>sky</td></tr></table>")
    assert recover(before, regions, words, {1, 2}) == before
    regions[0] = replace(regions[0], text="<table><tr><td>bright blue sky</td></tr></table>")
    after = recover(before, regions, words, {1, 2})
    assert all(label.reference_ids == ("local",) for label in after.labels)
    assert all(ref.region_id == "other" for ref in after.omissions)


def test_same_page_mask_needs_independent_replacement_in_cross_page_chain():
    regions = [
        w.ReferenceRegion("figure", 1, "", "figure", BOX),
        w.ReferenceRegion("near", 1, "sunny spring morning", bbox=OTHER),
        w.ReferenceRegion("far", 2, "clear winter evening", bbox=BOX),
    ]
    words = line(1, "noise inside graphic")
    words += [replace(v, unit_id="near" + v.unit_id) for v in line(1, regions[1].text, 0.52)]
    before = alignment(regions, words, [0, 1, 2, 3, 4, 5])
    after = recover(before, regions, words, {1, 2})
    assert [label.correctness for label in after.labels] == [None, None, None, 1, 1, 1]
    assert {ref.region_id for ref in after.omissions} == {"far"}
    assert Counter(after.accounting) == counts(after.labels, after.reference_tokens)
    local = alignment(regions, words, [0, 1, 2, None, None, None])
    assert recover(local, regions, words, {1, 2}) == local
