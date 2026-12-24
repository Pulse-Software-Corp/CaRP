from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_print, word_table_gaps
from carp.word_joins import align_words


def sample():
    terms = (
        "International research studies Journal of Advanced Computer Science Manufacturing Technologies"
    ).split()
    row = "<tr><td>" + " ".join(terms) + "</td></tr>"
    table = w.ReferenceRegion("t", 1, "<table>" + row * 2 + "</table>", "table", (0.05, 0.15, 0.94, 0.6))
    extra = (0.07, 0.17, 0.08, 0.19)
    words, glyphs = [], [("X", extra, extra)]
    for n in range(2):
        x, y = 0.1, 0.2 + 0.18 * n
        for text in terms:
            box = (x, y, x + 0.007 * len(text), y + 0.02)
            words.append(w.NativeWord(str(len(words)), 1, text, box))
            for c in text:
                g = (x, y, x + 0.007, y + 0.02)
                glyphs.append((c, g, g))
                x += 0.007
            x += 0.014
    words = words[:4] + words[6:14] + words[16:] + words[4:6] + words[14:16]
    return table, words, glyphs


def test_repeated_phrases_link_to_their_original_rows():
    table, words, glyphs = sample()
    before = align_words([table], words, geometry_pages={1})
    assert [t.token_index for t in before.omissions] == [4, 5, 14, 15]
    assert not word_print._positions(before.reference_tokens, glyphs, {"of", "Advanced"})
    result = word_print.recover(before, [table], words, {1}, {1: glyphs})
    assert not result.omissions
    assert result.spatial_unit_ids == ("4", "5", "14", "15")
    assert result.labels[:-4] == before.labels[:-4]
    assert all(t.unit_id == str(t.token_index) for t in result.reference_tokens)
    assert result.accounting["prediction_insert"] == result.accounting["reference_delete"] == 0
    assert result.selected_readings == before.selected_readings
    assert word_print.recover(result, [table], words, {1}, {1: glyphs}) == result


@pytest.mark.parametrize("problem", ["duplicate", "page", "crossed", "operation", "print", "index"])
def test_reject_missing_or_ambiguous_anchors(problem):
    table, words, glyphs = sample()
    refs = list(align_words([table], words, geometry_pages={1}).reference_tokens)
    if problem == "duplicate":
        words.append(replace(words[3], unit_id="another"))
    if problem == "page":
        words[3] = replace(words[3], page=2)
    if problem == "crossed":
        refs[3] = replace(refs[3], unit_id="13")
    if problem == "operation":
        refs[3] = replace(refs[3], operation="replace")
    if problem == "print":
        k = next(k for k, g in enumerate(glyphs) if g[0] == "A")
        glyphs[k] = ("X", *glyphs[k][1:])
    if problem == "index":
        refs[3] = replace(refs[3], predicted_token_index=1)
    positions = word_table_gaps.positions(refs, glyphs, {"of", "Advanced"}, words)
    assert set(positions) == {14, 15}


def test_newly_located_neighbors_can_resolve_a_repeated_phrase(monkeypatch):
    table, words, glyphs = sample()
    words = words[:3] + words[5:] + words[3:5]
    before = align_words([table], words, geometry_pages={1})
    assert [t.token_index for t in before.omissions] == [3, 4, 5, 6, 14, 15]
    anchors = {int(word.unit_id): word.bbox for word in words[-2:]}
    monkeypatch.setattr(word_print, "_positions", lambda *_: anchors)
    after = word_print.recover(before, [table], words, {1}, {1: glyphs})
    assert not after.omissions
    assert all(t.unit_id == str(t.token_index) for t in after.reference_tokens)
    assert after.accounting["correct_units"] == len(words)
