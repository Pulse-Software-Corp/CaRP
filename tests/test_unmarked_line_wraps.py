from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import align_words
from carp.word_wraps import recover


def example():
    text = "The work needs careful precision; and more"
    region = w.ReferenceRegion("r", 1, text, "paragraph", (0.1, 0.1, 0.9, 0.3))
    sources = [w.SourceRegion("s", 1, region.bbox, text)]
    words = []
    for i, token in enumerate("The work needs careful preci sion; and more".split()):
        row, column = divmod(i, 5)
        x = 0.105 + column * 0.16
        y = 0.11 + column * 0.009 + row * 0.046
        words.append(w.NativeWord(str(i), 1, token, (x, y, x + 0.15, y + 0.06)))
    regions = [region]
    for i, token in enumerate(("Spring", "Summer", "Autumn", "Winter")):
        box = (0.15, 0.4 + 0.1 * i, 0.4, 0.46 + 0.1 * i)
        regions.append(w.ReferenceRegion(token, 1, token, bbox=box))
        words.append(w.NativeWord(token, 1, token, box))
    return regions, words, sources


def test_tilted_wrap_without_hyphen_preserves_both_native_units_and_the_stop():
    regions, words, sources = example()
    assert not w._line_break(words[4], words[5], {1})
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(label.correctness == 1 for label in result.labels)
    for label in result.labels[4:6]:
        assert label.reason == "exact_line_wrap"
        assert label.tokens == (
            w.TokenAlignment(0, words[int(label.unit_id)].text, "equal", "r", 1, 4, "precision;"),
        )
    ref = result.reference_tokens[4]
    assert ref.unit_id == "4" and ref.continuation_unit_ids == ("5",)
    assert ref.wrapped_text == ref.text == "precision;"
    assert result.accounting["correct_units"] == result.accounting["prediction_equal"] == len(words)
    assert result.accounting["reference_equal"] == len(result.reference_tokens)
    assert not result.omissions
    assert recover(result, regions, words, {1}, source_regions=sources) == result


@pytest.mark.parametrize(
    "case",
    [
        "untrusted",
        "no_source",
        "source_space",
        "ambiguous_source",
        "substring",
        "wrong_anchor",
        "letter",
        "missing_stop",
        "same_line",
        "bent_line",
        "other_region",
        "alternative",
        "rival",
        "literal",
        "pdf_disagrees",
    ],
)
def test_no_credit_without_independent_agreement_and_two_clear_lines(case):
    regions, words, sources = example()
    text = sources[0].text
    if case == "no_source":
        sources = []
    elif case == "source_space":
        sources[0] = replace(sources[0], text=text.replace("precision;", "preci sion;"))
    elif case == "ambiguous_source":
        sources[0] = replace(sources[0], text=text + " " + text)
    elif case == "substring":
        sources[0] = replace(sources[0], text=text.replace("careful", "uncareful"))
    elif case == "wrong_anchor":
        words[3] = replace(words[3], text="carefully")
    elif case == "letter":
        words[4] = replace(words[4], text="precl")
    elif case == "missing_stop":
        words[5] = replace(words[5], text="sion")
    elif case == "same_line":
        words[5] = replace(words[5], bbox=(0.105, 0.11, 0.255, 0.17))
    elif case == "bent_line":
        words[1] = replace(words[1], bbox=(0.265, 0.16, 0.415, 0.22))
    elif case == "other_region":
        regions[0] = replace(regions[0], category="table")
    elif case == "alternative":
        regions[0] = replace(regions[0], alternatives=("Another reading",))
    elif case == "rival":
        regions.append(w.ReferenceRegion("s2", 1, "Other", bbox=words[5].bbox))
    elif case == "literal":
        sources[0] = replace(sources[0], text="<code> " + text + " </code>")
    glyphs = {1: [("Z", words[4].bbox, words[4].bbox)]} if case == "pdf_disagrees" else {}
    result = align_words(
        regions,
        words,
        geometry_pages=set() if case == "untrusted" else {1},
        source_regions=sources,
        header_glyphs=glyphs,
    )
    assert not any(label.reason == "exact_line_wrap" for label in result.labels)


def test_pdf_glyphs_must_break_at_the_exact_unmarked_seam():
    regions, words, sources = example()
    regions.append(w.ReferenceRegion("overlay", 1, "Background", "other", (0, 0, 1, 1)))
    for j in (5, 6, 7):
        x, y, r, b = words[j].bbox
        words[j] = replace(words[j], bbox=(x, y + 0.04, r, b + 0.04))
    glyphs = []
    for word in words[3:6]:
        x, y, right, bottom = word.bbox
        step = (right - x) / len(word.text)
        for k, char in enumerate(word.text):
            box = (x + k * step, y, x + (k + 1) * step, bottom)
            glyphs.append((char, box, box))
    result = align_words(
        regions, words, geometry_pages={1}, source_regions=sources, header_glyphs={1: glyphs}
    )
    assert all(label.reason == "exact_line_wrap" for label in result.labels[4:6])


def untrusted_scan():
    box = (0.05, 0.5, 0.95, 0.9)
    text = "A single sentence wraps across lines"
    region = w.ReferenceRegion("r", 1, text, "caption", box)
    source = w.SourceRegion("s", 1, box, text)
    native = [
        ("A", 0.06, 0.60, 0.12),
        ("single", 0.15, 0.60, 0.34),
        ("sentence", 0.63, 0.60, 0.85),
        ("wra", 0.86, 0.61, 0.94),
        ("ps", 0.06, 0.63, 0.12),
        ("across", 0.13, 0.63, 0.31),
        ("lines", 0.34, 0.63, 0.47),
    ]
    words = [w.NativeWord(str(i), 1, t, (x, y, end, y + 0.05)) for i, (t, x, y, end) in enumerate(native)]
    return [region], words, [source]


def test_unique_native_line_break_does_not_grant_trust_to_the_page():
    refs, words, sources = untrusted_scan()
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert not result.trusted_pages
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(label.correctness == 1 for label in result.labels)
    assert all(label.reason == "exact_line_wrap" for label in result.labels[3:5])
    assert result.reference_tokens[3].continuation_unit_ids == ("4",)
    assert not result.omissions and result.accounting["correct_units"] == len(words)


@pytest.mark.parametrize(
    "failure", ["no_frame", "bad_edge", "backwards", "other_owner", "source", "neighbor", "print"]
)
def test_too_few_anchors_on_a_scan_require_independent_local_evidence(failure):
    refs, words, sources = untrusted_scan()
    if failure == "bad_edge":
        words[4] = replace(words[4], bbox=(0.18, 0.63, 0.24, 0.68))
        words[5] = replace(words[5], bbox=(0.25, 0.63, 0.32, 0.68))
    if failure == "backwards":
        words[0] = replace(words[0], bbox=(0.125, 0.60, 0.14, 0.65))
        words[3] = replace(words[3], bbox=(0.86, 0.62, 0.94, 0.67))
        words[4] = replace(words[4], bbox=(0.06, 0.61, 0.12, 0.66))
    if failure == "other_owner":
        refs.append(w.ReferenceRegion("second", 1, "Other", "caption", words[2].bbox))
    if failure == "source":
        sources[0] = replace(sources[0], text=sources[0].text.replace("wraps", "wra ps"))
    if failure == "neighbor":
        words[5] = replace(words[5], text="around")
    result = align_words(
        refs,
        words,
        geometry_pages=set() if failure == "no_frame" else {1},
        header_glyphs={1: [("x", words[3].bbox, words[3].bbox)]} if failure == "print" else None,
        source_regions=sources,
    )
    assert all(label.reason != "exact_line_wrap" for label in result.labels)
