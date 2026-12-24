from dataclasses import replace

import pytest

from carp.study.word_positions import make_resolver
from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_headers import positions
from carp.word_joins import align_words


def sample(*, displaced=False):
    refs, words, glyphs, cells = [], [], [], []
    for i, title in enumerate(("Spring", "Winter", "Autumn")):
        box = (0.03, 0.01 + 0.05 * i, 0.30, 0.04 + 0.05 * i)
        refs.append(ReferenceRegion(title, 1, title, bbox=box))
        words.append(NativeWord(title, 1, title, box))

    def print_token(text, x, y):
        box = (x, y, x + len(text) * 0.01, y + 0.022)
        cells.append(NativeWord(str(len(cells)), 1, text, box))
        for i, char in enumerate(text):
            left = x + i * 0.01
            ink = (left, y, left + 0.01, y + 0.022)
            glyphs.append((char, ink, ink))

    header = [("Loan", "year"), ("Debt", "grade"), ("Loan", "year"), ("Cash", "index"), ("Bond", "term")]
    print_token("Summary", 0.4, 0.20)
    for i, (first, second) in enumerate(header):
        x = 0.1 + 0.16 * i
        print_token(first, x, 0.25)
        print_token(second, x, 0.28)
    for i, value in enumerate("12345"):
        print_token(value, 0.1 + 0.16 * i, 0.34)
    html = (
        '<table><tr><th colspan="5">Summary</th></tr><tr>'
        + "".join(f"<th>{a}<br>{b}</th>" for a, b in header)
        + "</tr><tr>"
        + "".join(f"<td>{n}</td>" for n in "12345")
        + "</tr></table>"
    )
    refs.append(ReferenceRegion("t", 1, html, "table", (0.05, 0.18, 0.95, 0.39)))
    order = [0, 1, 3, 5, 7, 9, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15]
    if displaced:
        order = [0, 1, 3, 4, 5, 2, 6, *range(7, 16)]
    words.extend(cells[i] for i in order)
    return refs, words, glyphs


def test_only_the_complete_leading_header_receives_positions():
    refs, words, glyphs = sample()
    header = positions(refs[-1], glyphs)
    assert set(header) == set(range(11))
    for word in words[3:14]:
        box, text = header[int(word.unit_id)]
        assert box == pytest.approx(word.bbox)
        assert text == word.text


@pytest.mark.parametrize("with_resolver", [False, True])
def test_repeated_cells_and_row_order_keep_native_identities(with_resolver):
    refs, words, glyphs = sample()
    resolver = make_resolver(refs, {1: glyphs}) if with_resolver else None
    before = align_words(refs, words, geometry_pages={1}, position_resolver=resolver)
    assert before.accounting["incorrect_units"] >= 4
    after = align_words(
        refs, words, geometry_pages={1}, position_resolver=resolver, header_glyphs={1: glyphs}
    )
    assert after.trusted_pages == (1,)
    assert not after.omissions
    assert after.accounting["correct_units"] == after.accounting["prediction_equal"] == len(words)
    assert after.accounting["reference_equal"] == len(after.reference_tokens)
    assert [w.unit_id for w in after.labels] == [w.unit_id for w in words]
    for label in after.labels[3:]:
        (token,) = label.tokens
        assert (token.reference_id, token.reference_token_index, token.operation) == (
            "t",
            int(label.unit_id),
            "equal",
        )
    for ref in after.reference_tokens:
        if ref.region_id == "t":
            assert ref.unit_id == str(ref.token_index)


def test_one_equal_displaced_to_the_other_column_is_reassigned_reciprocally():
    refs, words, glyphs = sample(displaced=True)
    before = align_words(refs, words, geometry_pages={1})
    old = {label.unit_id: label.tokens[0] for label in before.labels}
    assert (old["2"].operation, old["2"].reference_token_index) == ("equal", 6)
    assert old["6"].operation == "insert"
    assert [r.token_index for r in before.omissions] == [2]
    after = align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs})
    assert not after.omissions
    assert after.accounting["correct_units"] == len(words)
    assert after.accounting["prediction_insert"] == after.accounting["reference_delete"] == 0
    assert [(ref.token_index, ref.unit_id) for ref in after.reference_tokens if ref.text == "year"] == [
        (2, "2"),
        (6, "6"),
    ]
    for label in after.labels:
        if label.unit_id in {"2", "6"}:
            assert label.correctness == 1
            assert label.tokens[0].reference_token_index == int(label.unit_id)


def test_verified_page_and_a_matching_pdf_stream_are_required():
    refs, words, glyphs = sample()
    wrong = list(glyphs)
    wrong[0] = ("Z", *wrong[0][1:])
    assert positions(refs[-1], wrong) == {}
    assert positions(refs[-1], glyphs[:-6]) == {}
    assert positions(refs[-1], glyphs + glyphs) == {}
    before = align_words(refs, words, geometry_pages={1})
    for evidence in ({}, {2: glyphs}, {1: wrong}):
        assert align_words(refs, words, geometry_pages={1}, header_glyphs=evidence) == before
    assert align_words(refs, words, header_glyphs={1: glyphs}) == align_words(refs, words)
    words[:3] = [replace(w, bbox=(0.4, 0.6, 0.95, 0.8)) for w in words[:3]]
    before = align_words(refs, words, geometry_pages={1})
    assert not before.trusted_pages
    assert align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs}) == before


def test_ambiguous_or_non_header_regions_cannot_supply_positions():
    refs, _, glyphs = sample()
    region = refs[-1]
    for changes in (
        dict(uncertain=True),
        dict(alternatives=("Other",)),
        dict(category="paragraph"),
        dict(text=region.text.replace("<th colspan", "<td colspan").replace("</th>", "</td>", 1)),
        dict(text=region.text + region.text),
    ):
        assert positions(replace(region, **changes), glyphs) == {}


def test_equal_native_candidates_do_not_reclaim_a_missing_header():
    refs, words, glyphs = sample(displaced=True)
    other = next(w for w in words if w.unit_id == "6")
    words.append(replace(other, unit_id="duplicate"))
    before = align_words(refs, words, geometry_pages={1})
    assert before.omissions
    assert align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs}) == before


def test_pdf_evidence_never_replaces_changed_letters_or_body_values():
    refs, words, glyphs = sample()
    changes = {"3": "debt", "13": "8"}
    words = [replace(w, text=changes.get(w.unit_id, w.text)) for w in words]
    after = align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs})
    labels = {label.unit_id: label for label in after.labels}
    for uid, bad in changes.items():
        assert labels[uid].correctness == 0
        assert labels[uid].tokens[0].text == bad
    assert all(
        ref.operation != "equal"
        for ref in after.reference_tokens
        if ref.region_id == "t" and ref.token_index in {3, 13}
    )


def test_superscript_requires_both_markup_and_raised_ink_and_preserves_case():
    refs, words, glyphs = sample()
    refs[-1] = replace(refs[-1], text=refs[-1].text.replace("Summary", "2023Q1<sup>p</sup>"))
    glyphs[:7] = [(c, *g[1:]) for g, c in zip(glyphs[:7], "2023Q1p", strict=True)]
    assert not positions(refs[-1], glyphs)
    left, top, right, _ = glyphs[6][1]
    raised = (left, top, right, top + 0.014)
    glyphs[6] = ("p", raised, raised)
    literal = replace(refs[-1], text=refs[-1].text.replace("<sup>p</sup>", "^p"))
    assert not positions(literal, glyphs)
    for value in ("2023Q1p", "2023Q1P", "2023Q1", "2024Q1p"):
        words[3] = replace(words[3], text=value)
        result = align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs})
        exact = value == "2023Q1p"
        assert result.labels[3].correctness == int(exact)
        ref = result.reference_tokens[3]
        assert ref.text == "2023Q1^p"
        assert ref.superscript_text == (value if exact else None)


def test_other_regions_cannot_claim_header_ink():
    refs, words, glyphs = sample(displaced=True)
    box = next(w.bbox for w in words if w.unit_id == "2")
    refs.append(ReferenceRegion("other", 1, "Year", bbox=box))
    before = align_words(refs, words, geometry_pages={1})
    assert before.trusted_pages == (1,)
    assert any(ref.region_id == "t" and ref.token_index == 2 for ref in before.omissions)
    assert align_words(refs, words, geometry_pages={1}, header_glyphs={1: glyphs}) == before
