from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_print
from carp.word_joins import align_words


def sample(token="blue", category="paragraph"):
    refs, words, glyphs = [], [], []
    for i, title in enumerate(("Spring", "Winter", "Autumn")):
        box = (0.03, 0.01 + 0.05 * i, 0.30, 0.04 + 0.05 * i)
        refs.append(w.ReferenceRegion(title, 1, title, bbox=box))
        words.append(w.NativeWord(title, 1, title, box))
    tokens = ["first", "second", token, "fish", "river", "green", "water"]
    text = " ".join(tokens)
    if category == "table":
        text = f"<table><tr><td>{text}</td></tr></table>"
    refs.append(w.ReferenceRegion("target", 1, text, category, (0.08, 0.29, 0.9, 0.4)))
    x = 0.1
    for k, text in enumerate(tokens):
        box = (x, 0.30, x + 0.01 * len(text), 0.32)
        words.append(w.NativeWord(str(k), 1, text, box))
        for c in text:
            ink = (x, 0.30, x + 0.01, 0.32)
            glyphs.append((c, ink, ink))
            x += 0.01
        x += 0.02
    words.append(words.pop(5))
    return refs, words, glyphs


@pytest.mark.parametrize("token, category", [("blue", "paragraph"), ("river", "table"), ("£", "form_field")])
def test_displaced_native_matches_exact_printed_occurrence(token, category):
    regions, words, glyphs = sample(token, category)
    before = align_words(regions, words, geometry_pages={1})
    assert before.labels[-1].tokens == (w.TokenAlignment(0, token, "insert"),)
    assert [r.token_index for r in before.omissions] == [2]
    after = align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs})
    assert after.spatial_unit_ids == ("2",)
    assert after.labels[:-1] == before.labels[:-1]
    assert after.labels[-1].tokens == (w.TokenAlignment(0, token, "equal", "target", 1, 2, token),)
    assert after.reference_tokens[5].unit_id == "2"
    assert after.accounting["correct_units"] == after.accounting["labeled_units"] == len(words)
    assert after.accounting["prediction_insert"] == after.accounting["reference_delete"] == 0
    assert word_print.recover(after, regions, words, {1}, {1: glyphs}) == after


def test_unique_local_context_can_survive_distant_differences():
    regions, words, glyphs = sample()
    glyphs[-1] = ("X", *glyphs[-1][1:])
    after = align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs})
    assert not after.omissions
    assert after.spatial_unit_ids == ("2",)


def test_only_trusted_unambiguous_print_evidence_can_link_a_word():
    regions, words, glyphs = sample()
    before = align_words(regions, words, geometry_pages={1})
    assert before.omissions
    wrong = list(glyphs)
    wrong[11] = ("B", *wrong[11][1:])
    for page in (glyphs + glyphs, wrong, glyphs + [("x", None, None)]):
        assert word_print.recover(before, regions, words, {1}, {1: page}) == before
    assert word_print.recover(before, regions, words, set(), {1: glyphs}) == before
    other = w.ReferenceRegion("other", 1, "blue", bbox=words[-1].bbox)
    assert word_print.recover(before, [*regions, other], words, {1}, {1: glyphs}) == before
    for changes in (dict(uncertain=True), dict(alternatives=("other",))):
        edited = [*regions[:-1], replace(regions[-1], **changes)]
        assert word_print.recover(before, edited, words, {1}, {1: glyphs}) == before


def test_overlapping_duplicates_are_left_as_errors():
    regions, words, glyphs = sample()
    words.append(replace(words[-1], unit_id="again"))
    before = align_words(regions, words, geometry_pages={1})
    assert before.omissions and before.accounting["prediction_insert"] == 2
    assert align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs}) == before


def test_vertical_margin_words_require_contiguous_ink():
    regions, words, glyphs = sample()

    def rotate(box):
        x, y, r, b = box
        return y, 1 - r, b, 1 - x

    regions[-1] = replace(regions[-1], category="page_footer", bbox=rotate(regions[-1].bbox))
    words[3:] = [replace(word, bbox=rotate(word.bbox)) for word in words[3:]]
    glyphs = [(char, rotate(ink), rotate(bounds)) for char, ink, bounds in glyphs]
    before = align_words(regions, words, geometry_pages={1})
    assert before.omissions
    after = align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs})
    assert not after.omissions
    assert after.spatial_unit_ids == ("2",)
    glyphs[12], glyphs[13] = (glyphs[12][0], *glyphs[13][1:]), (glyphs[13][0], *glyphs[12][1:])
    assert align_words(regions, words, geometry_pages={1}, header_glyphs={1: glyphs}) == before


def disputed_sample(*, partial=False, swapped=False):
    regions, words, glyphs = sample(category="table")
    words.insert(5, words.pop())
    if not swapped:
        del words[4]
    result = align_words(regions, words, geometry_pages={1})
    refs = list(result.reference_tokens)
    labels = list(result.labels)
    counts = dict(result.accounting)
    for i, j in [(4, 5), (5, 4)] if swapped else [(4, 5 if partial else 4)]:
        token = w.TokenAlignment(0, words[i].text, "replace", "target", 1, refs[j].token_index, refs[j].text)
        labels[i] = replace(
            labels[i],
            correctness=0,
            reason="partial_native_token_alignment" if partial else "token_edit_error",
            matched_tokens=0,
            incorrect_tokens=1,
            tokens=(token,),
        )
        for key in ("correct_units", "prediction_equal", "reference_equal"):
            counts[key] -= 1
        for key in ("incorrect_units", "prediction_replace"):
            counts[key] += 1
    refs[4] = replace(refs[4], operation="replace", unit_id="2", predicted_token_index=0)
    refs[5] = replace(
        refs[5],
        operation="replace" if swapped or partial else "delete",
        unit_id="1" if swapped else "2" if partial else None,
        predicted_token_index=0 if swapped or partial else None,
    )
    counts["reference_replace"] += 1 + int(swapped or partial)
    counts["reference_delete"] -= int(partial)
    return (
        replace(result, labels=tuple(labels), reference_tokens=tuple(refs), accounting=counts),
        regions,
        words,
        glyphs,
    )


@pytest.mark.parametrize("partial", [False, True])
def test_printed_word_releases_the_wrong_claim_and_retains_a_real_omission(partial):
    result, regions, words, glyphs = disputed_sample(partial=partial)
    fixed = word_print.resolve_conflicts(result, regions, words, {1}, {1: glyphs})
    assert fixed.spatial_unit_ids == ("2",)
    assert fixed.labels[4].tokens == (w.TokenAlignment(0, "blue", "equal", "target", 1, 2, "blue"),)
    assert fixed.reference_tokens[5].unit_id == "2"
    assert [r.text for r in fixed.omissions] == ["second"]
    assert fixed.omissions[0].unit_id is fixed.omissions[0].predicted_token_index is None
    assert fixed.accounting["reference_delete"] == 1
    assert fixed.accounting["reference_replace"] == fixed.accounting["prediction_replace"] == 0
    assert fixed.accounting["correct_units"] == fixed.accounting["reference_equal"] == len(words)


def test_displaced_owners_must_move_together():
    result, regions, words, glyphs = disputed_sample(swapped=True)
    fixed = word_print.resolve_conflicts(result, regions, words, {1}, {1: glyphs})
    assert not fixed.omissions
    assert fixed.spatial_unit_ids == ("1", "2")
    assert all(t.operation == "equal" for t in fixed.reference_tokens)
    assert fixed.accounting["correct_units"] == len(words)
    glyphs[5] = ("X", *glyphs[5][1:])
    assert word_print.resolve_conflicts(result, regions, words, {1}, {1: glyphs}) == result


def test_conflicts_require_trusted_unique_boxes_and_complete_printed_spelling():
    result, regions, words, glyphs = disputed_sample(partial=True)
    assert word_print.resolve_conflicts(result, regions, words, set(), {1: glyphs}) == result
    for invalid in ([], glyphs + glyphs, glyphs[:-1] + [("X", None, None)]):
        assert word_print.resolve_conflicts(result, regions, words, {1}, {1: invalid}) == result
    words[3] = replace(words[3], bbox=words[4].bbox)
    assert word_print.resolve_conflicts(result, regions, words, {1}, {1: glyphs}) == result


def test_a_displaced_insertion_can_have_different_pdf_neighbors():
    regions, words, glyphs = sample(category="table")
    before = align_words(regions, words, geometry_pages={1})
    reordered = glyphs[15:] + glyphs[11:15] + glyphs[:11]
    after = word_print.recover(before, regions, words, {1}, {1: reordered})
    assert after.labels[-1].tokens == (w.TokenAlignment(0, "blue", "equal", "target", 1, 2, "blue"),)
    assert not after.omissions
    assert after.labels[:-1] == before.labels[:-1]
    for unsafe in (reordered + glyphs[11:15], reordered[:-1] + glyphs[11:15]):
        assert word_print.recover(before, regions, words, {1}, {1: unsafe}) == before


def test_a_released_claim_can_match_a_displaced_insertion():
    result, regions, words, glyphs = disputed_sample()
    _, original, _ = sample(category="table")
    words.append(original[4])
    displaced = align_words(regions, words, geometry_pages={1}).labels[-1]
    assert displaced.tokens == (w.TokenAlignment(0, "second", "insert"),)
    counts = dict(result.accounting)
    for field in (
        "incorrect_units",
        "native_units",
        "native_normalized_tokens",
        "prediction_insert",
        "labeled_units",
    ):
        counts[field] += 1
    result = replace(result, labels=(*result.labels, displaced), accounting=counts)
    fixed = word_print.resolve_conflicts(result, regions, words, {1}, {1: glyphs})
    assert not fixed.omissions
    assert [r.unit_id for r in fixed.reference_tokens[4:6]] == ["1", "2"]
    assert fixed.accounting["correct_units"] == len(words)
    assert fixed.accounting["prediction_insert"] == fixed.accounting["reference_delete"] == 0
