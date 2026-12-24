from dataclasses import asdict, replace

import pytest

from carp import word_alignment_io
from carp.study.word_positions import make_field_resolver
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words


def field(rid="name", text="First Last", y=0.1, page=1):
    return ReferenceRegion(rid, page, text, "form_field", (0.05, y - 0.01, 0.95, y + 0.07))


def printed(text, x=0.1, y=0.1, page=1):
    word = NativeWord(f"{page}-{text}", page, text, (x, y, x + 0.01 * len(text), y + 0.02))
    glyphs = []
    for i, char in enumerate(text):
        start = x + 0.01 * i
        box = (start, y, start + 0.008, y + 0.02)
        glyphs.append((char, box, box))
    return word, glyphs


def sample():
    first, a = printed("First")
    last, b = printed("Last", 0.16)
    town, c = printed("Town", y=0.2)
    code, d = printed("Code", 0.15, 0.2)
    return [field(), field("place", "Town Code", 0.2)], [first, town, last, code], a + b + c + d


def score(refs, words, glyphs, pages=(1,), **kwargs):
    return align_words(
        refs,
        words,
        geometry_pages=pages,
        field_resolver=make_field_resolver(refs, {1: glyphs}),
        **kwargs,
    )


def test_gather_interleaved_fields_retains_native_ids_and_error():
    refs, words, glyphs = sample()
    expected = ("1-First", "1-Last", "1-Town", "1-Code")
    for replacement in ["First", "Wrnog"]:
        words[0] = replace(words[0], text=replacement)
        result = score(refs, words, glyphs, source_regions=[])
        assert result.protocol == "pulse_word_alignment_v13"
        assert result.field_order_unit_ids == expected
        assert not result.form_order_unit_ids
        assert [label.unit_id for label in result.labels] == [w.unit_id for w in words]
        assert result.labels[0].correctness == int(replacement == "First")
        if replacement == "First":
            assert tuple(ref.unit_id for ref in result.reference_tokens) == expected
            assert all(label.correctness == 1 for label in result.labels)
            assert not result.omissions


def test_displaced_split_control_stays_atomic_and_ordered():
    refs = [field(text="( ) Yes Please specify")]
    left, a = printed("(")
    right, b = printed(")", 0.12)
    yes, c = printed("Yes", 0.14)
    please, d = printed("Please", 0.18)
    specify, e = printed("specify", 0.25)
    words = [please, specify, left, right, yes]
    result = score(refs, words, a + b + c + d + e)
    assert result.field_order_unit_ids == tuple(w.unit_id for w in [left, right, yes, please, specify])
    assert all(w.correctness == 1 for w in result.labels)
    assert result.reference_tokens[0].continuation_unit_ids == (right.unit_id,)
    assert not result.omissions


def test_native_confidence_join_is_independent_of_regrouping(monkeypatch):
    refs, words, glyphs = sample()
    resolver = make_field_resolver(refs, {1: glyphs})
    monkeypatch.setattr(
        word_alignment_io,
        "align_words",
        lambda *args, **kwargs: align_words(*args, **kwargs, field_resolver=resolver),
    )
    document = dict(
        provider="model",
        document_id="d",
        signal="native",
        cohort="test",
        references=[asdict(r) for r in refs],
        annotated_pages=[1],
        geometry_pages=[1],
    )
    alignments = []
    for confidences in [(0.01, 0.03, 0.9, None), (None, 0, 0.55, 1)]:
        rows = [dict(**asdict(w), confidence=c) for w, c in zip(words, confidences, strict=True)]
        result = word_alignment_io.label_document(dict(**document, words=rows))
        assert [(r["unit_id"], r["confidence"]) for r in result["labels"]] == [
            (r["unit_id"], r["confidence"]) for r in rows
        ]
        alignments.append(result["alignment"])
    assert alignments[0]["field_order_unit_ids"]
    assert alignments[0] == alignments[1]


def test_permissions_and_complete_independent_printed_evidence_are_required():
    refs, words, glyphs = sample()
    assert not align_words(refs, words, geometry_pages=[1]).field_order_unit_ids
    assert not score(refs, words, glyphs, pages=()).field_order_unit_ids
    assert not score(refs, words, []).field_order_unit_ids
    for source in [glyphs[:-1], glyphs[1:], glyphs + glyphs[:1]]:
        assert not score(refs, words, source).field_order_unit_ids
    bad = ("F", (0, 0, 0, 0), glyphs[0][2])
    assert not score(refs, words, [bad, *glyphs[1:]]).field_order_unit_ids
    resolver = make_field_resolver(refs, {1: glyphs})
    assert resolver(replace(refs[0], text="FIRST Last")) is None
    assert resolver(replace(refs[0], bbox=(0, 0, 1, 1))) is None


@pytest.mark.parametrize(
    "change", [dict(uncertain=True), dict(alternatives=("LAST First",)), dict(category="table")]
)
def test_other_categories_and_ambiguous_readings_never_qualify(change):
    refs, words, glyphs = sample()
    ref = replace(refs[0], **change)
    assert not score([ref], [words[2], words[0]], glyphs).field_order_unit_ids


def test_conflicting_reference_or_unlocated_intervening_word_blocks_gather():
    refs, words, glyphs = sample()
    mask = ReferenceRegion("mask", 1, "hidden", "figure", words[2].bbox, uncertain=True)
    assert not score([*refs, mask], words, glyphs).field_order_unit_ids
    assert not score(refs, [words[0], replace(words[1], bbox=None), words[2]], glyphs).field_order_unit_ids
    result = score(refs, [words[0], words[1], words[3], words[2]], glyphs)
    assert result.field_order_unit_ids == ("1-First", "1-Last")


def test_one_provider_parent_per_field_no_ties_or_unassigned_records():
    refs, words, glyphs = sample()
    parents = [SourceRegion(name, 1, (0, 0, 1, 1)) for name in ("a", "b")]
    assert not score(refs, words, glyphs, source_regions=parents).field_order_unit_ids
    assert not score(refs, words, glyphs, source_regions=[SourceRegion("a", 1)]).field_order_unit_ids
    split = [replace(w, source_region_id="a" if i < 2 else "b") for i, w in enumerate(words)]
    assert not score(refs, split, glyphs, source_regions=parents).field_order_unit_ids
    same = [replace(w, source_region_id="a") for w in words]
    result = score(refs, same, glyphs, source_regions=parents)
    assert result.field_order_unit_ids
    assert all(a.source_region_id == "a" for a in result.source_assignments)


def test_repeated_field_ids_are_page_local():
    refs, words, glyphs = sample()
    other = replace(refs[0], page=2)
    later = [replace(w, page=2, unit_id="second" + w.unit_id) for w in [words[2], words[0]]]
    result = score([*refs, other], [*later, *words], glyphs, pages=(1, 2))
    assert set(result.field_order_unit_ids) == {w.unit_id for w in words}
    assert tuple(w.unit_id for w in result.labels) == tuple(w.unit_id for w in [*later, *words])


def test_geometry_must_corroborate_the_pdf_order_and_cover_each_glyph_once():
    first, a = printed("First")
    last, b = printed("Last", 0.16)
    for x, y in [(0.8, 0.1), (0.16, 0.13), (0.12, 0.1)]:
        distant, other = printed("Last", x, y)
        assert not score([field()], [distant, first], a + other).field_order_unit_ids
    assert not score([field(text="Last First")], [last, first], b + a).field_order_unit_ids
    missing = replace(last, bbox=(0.17, 0.1, 0.2, 0.12))
    assert not score([field()], [missing, first], a + b).field_order_unit_ids
    extra, _ = printed("Gap", 0.21)
    assert not score([field()], [last, extra, first], a + b).field_order_unit_ids
    ambiguous = replace(first, bbox=(0.1, 0.1, 0.165, 0.12))
    assert not score([field()], [last, ambiguous], a + b).field_order_unit_ids
    fragmented = [a[0], b[0], *a[1:], *b[1:]]
    assert not score([field(text="FLirstast")], [last, first], fragmented).field_order_unit_ids


def test_each_native_control_half_needs_its_own_printed_glyph():
    refs = [field(text="( ) Yes")]
    left, a = printed("(")
    right, b = printed(")", 0.12)
    yes, c = printed("Yes", 0.15)
    words = [yes, left, right]
    assert score(refs, words, a + b + c).field_order_unit_ids
    too_wide = replace(left, bbox=(0.1, 0.1, 0.129, 0.12))
    shifted = replace(right, bbox=(0.13, 0.1, 0.14, 0.12))
    assert not score(refs, [yes, too_wide, shifted], a + b + c).field_order_unit_ids


def test_ineligible_field_blocks_even_transitively_interleaved_fields():
    refs, words, glyphs = sample()
    refs.append(replace(field("third", "Test case", 0.3), uncertain=True))
    test, e = printed("Test", y=0.3)
    case, f = printed("case", 0.15, 0.3)
    active = [*words[:3], test, words[3], case]
    assert not score(refs, active, glyphs + e + f).field_order_unit_ids
    refs[-1] = replace(refs[-1], uncertain=False)
    assert len(score(refs, active, glyphs + e + f).field_order_unit_ids) == len(active)


def test_close_wrapped_lines_must_still_be_physically_distinct():
    first, a = printed("First")
    last, b = printed("Last", 0.1, 0.115)
    assert score([field()], [last, first], a + b).field_order_unit_ids == ("1-First", "1-Last")
    overlap, c = printed("Last", 0.1, 0.108)
    assert not score([field()], [overlap, first], a + c).field_order_unit_ids
