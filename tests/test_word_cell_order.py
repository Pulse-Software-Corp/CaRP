from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_cell_order, word_print
from carp.word_joins import align_words


def _append(words, text, x, y):
    for k, token in enumerate(text.split()):
        a = x + 0.04 * k
        words.append(w.NativeWord(str(len(words)), 1, token, (a, y, a + 0.035, y + 0.026), "base"))


def layout(field=False, repeated=False):
    words = []
    if field:
        text = "Forecast for the next day\n**next group of boxes**\nKey value"
        _append(words, "next group of boxes", 0.55, 0.12)
        _append(words, "Forecast for the next day", 0.10, 0.16)
        _append(words, "Key value", 0.55, 0.16)
    else:
        weather = "Rain before snow" if repeated else "Rain is heavy"
        text = (
            '<table><tr><td colspan="2">First new heading</td><td rowspan="2">'
            "The clouds will clear before noon. "
            "Young birds wait among the branches of a large evergreen tree.</td></tr>"
            f"<tr><td>Blue sky today</td><td>{weather}</td></tr></table>"
        )
        _append(words, "First new heading", 0.1, 0.12)
        _append(words, "The clouds will", 0.6, 0.12)
        _append(words, "clear before noon.", 0.6, 0.154)
        _append(words, "Blue sky today", 0.1, 0.18)
        _append(words, weather, 0.3, 0.18)
        _append(words, "Young birds wait", 0.6, 0.188)
        _append(words, "among the branches", 0.6, 0.222)
        _append(words, "of a large", 0.6, 0.256)
        _append(words, "evergreen tree.", 0.6, 0.29)
    box = (0.05, 0.1, 0.95, 0.4)
    regions = [w.ReferenceRegion("target", 1, text, "form_field" if field else "table", box)]
    sources = [w.SourceRegion("base", 1, box, " ".join(wd.text for wd in words))]
    for i, t in enumerate(("Hill", "Lake", "Mountain")):
        y = 0.67 + i * 0.07
        box = (0.1, y, 0.18, y + 0.04)
        regions.append(w.ReferenceRegion(t, 1, t, bbox=box))
        sources.append(w.SourceRegion(t, 1, box, t))
        words.append(w.NativeWord(t, 1, t, box, t))
    return regions, words, sources


@pytest.mark.parametrize(("field", "repeated"), [(False, False), (False, True), (True, False)])
def test_interrupted_cells_and_reordered_field_lines(field, repeated):
    regions, words, sources = layout(field, repeated)
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert before.omissions and before.accounting["incorrect_units"] > 0
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources)
    expected = [*range(5, 9), *range(5), 9, 10] if field else [*range(9), *range(20, 26), *range(9, 20)]
    assert result.trusted_pages == before.trusted_pages == (1,)
    assert result.source_assignments == before.source_assignments
    assert not result.omissions
    assert result.labels[-3:] == before.labels[-3:]
    for i, j in enumerate(expected):
        label, ref = result.labels[i], result.reference_tokens[j]
        assert label.unit_id == ref.unit_id == words[i].unit_id
        assert label.correctness == 1
        assert ref.operation == "equal"
        assert label.tokens == (w.TokenAlignment(0, words[i].text, "equal", "target", 1, j, ref.text),)
        assert ref.text == words[i].text
    if repeated:
        assert before.labels[7].tokens[0].reference_token_index == 24
        assert before.labels[13].tokens[0].reference_token_index == 7
    assert result.accounting == dict(
        before.accounting,
        prediction_equal=len(words),
        reference_equal=len(words),
        correct_units=len(words),
        prediction_replace=0,
        prediction_insert=0,
        reference_replace=0,
        reference_delete=0,
        incorrect_units=0,
    )
    assert word_cell_order.recover(result, regions, words, {1}) == result


@pytest.mark.parametrize("field", [True, False])
@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "typo",
        "space",
        "uncertain",
        "alternative",
        "duplicate",
        "other_parent",
        "untrusted",
        "rival",
        "reversed",
        "partial",
        "outside_claim",
    ],
)
def test_no_repair_with_incomplete_or_ambiguous_evidence(field, issue):
    regions, words, sources = layout(field)
    i = 1 if field else 10
    region = regions[0]
    if issue == "missing":
        words[i] = replace(words[i], bbox=None)
    elif issue == "typo":
        words[i] = replace(words[i], text=words[i].text + "x")
    elif issue == "space":
        words[i] = replace(words[i], text=words[i].text[:1] + " " + words[i].text[1:])
    elif issue == "uncertain":
        regions[0] = replace(region, uncertain=True)
    elif issue == "alternative":
        regions[0] = replace(
            region, alternatives=(region.text.replace("next", "last").replace("sky", "water"),)
        )
    elif issue == "duplicate":
        words.insert(i, replace(words[i], unit_id="extra"))
    elif issue == "other_parent":
        words[i] = replace(words[i], source_region_id="Hill")
    elif issue == "rival":
        regions.append(w.ReferenceRegion("rival", 1, "", "figure", words[i].bbox))
    elif issue == "reversed":
        words[i] = replace(words[i], bbox=words[i - 1].bbox)
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    if issue == "partial":
        labels = list(before.labels)
        labels[i] = replace(labels[i], reason="partial_native_token_alignment")
        before = replace(before, labels=tuple(labels))
    elif issue == "outside_claim":
        refs = list(before.reference_tokens)
        refs[-1] = replace(refs[-1], continuation_unit_ids=(words[i].unit_id,))
        before = replace(before, reference_tokens=tuple(refs))
    pages = set() if issue == "untrusted" else {1}
    assert word_cell_order.recover(before, regions, words, pages, verified_pages={1}) == before


@pytest.mark.parametrize("issue", ["no_span", "column_overlap", "row_misaligned", "broken_resume"])
def test_require_explicit_row_span_and_a_coherent_return_to_the_cell(issue):
    regions, words, sources = layout()
    if issue == "no_span":
        regions[0] = replace(regions[0], text=regions[0].text.replace(' rowspan="2"', ""))
    elif issue == "column_overlap":
        for i in range(12, 15):
            words[i] = replace(words[i], bbox=words[i - 3].bbox)
    elif issue == "row_misaligned":
        for i in range(12, 15):
            a, _, b, _ = words[i].bbox
            words[i] = replace(words[i], bbox=(a, 0.22, b, 0.246))
    elif issue == "broken_resume":
        words[15] = replace(words[15], text="Older")
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert before.omissions
    assert word_cell_order.recover(before, regions, words, {1}) == before


@pytest.mark.parametrize("issue", ["below_code", "separate_column", "off_baseline", "swapped_label"])
def test_require_a_note_above_the_code_beside_the_label(issue):
    regions, words, sources = layout(field=True)
    for i in range(11):
        a, y, b, z = words[i].bbox
        dx = dy = 0
        if issue == "below_code" and i < 4:
            dy = 0.08
        elif issue == "separate_column" and i < 4:
            dx = 0.15
        elif issue == "off_baseline" and 4 <= i < 9:
            dy = 0.1
        elif issue == "swapped_label":
            dx = 0.45 if 4 <= i < 9 else -0.45
        words[i] = replace(words[i], bbox=(a + dx, y + dy, b + dx, z + dy))
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert before.omissions
    assert word_cell_order.recover(before, regions, words, {1}) == before


@pytest.mark.parametrize("tail", ["", " €", " £", " ¥", " X", " end"])
def test_inline_bold_note_and_code_require_complete_layout(tail):
    regions, words, sources = layout(field=True)
    text = "Forecast for the next day **next group of boxes** **Key**" + tail
    regions[0] = replace(regions[0], text=text, bbox=(0.108, 0.1, 0.95, 0.4))
    if tail:
        words[10] = replace(words[10], text=tail.strip())
    else:
        del words[10]
    sources[0] = replace(sources[0], text=" ".join(wd.text for wd in words[:-3]))
    for name, y in (("Forest", 0.87), ("River", 0.93)):
        box = (0.1, y, 0.18, y + 0.04)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        sources.append(w.SourceRegion(name, 1, box, name))
        words.append(w.NativeWord(name, 1, name, box, name))
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert before.omissions
    after = word_cell_order.recover(before, regions, words, {1})
    if tail in {" X", " end"}:
        assert before == after
    else:
        assert not after.omissions and all(label.correctness for label in after.labels)
    regions[0] = replace(regions[0], text=text.replace("**Key**", "Key"))
    assert word_cell_order.recover(before, regions, words, {1}) == before


@pytest.mark.parametrize("wrap", ["label", "reversed_label", "note", "code", "clipped_note"])
def test_only_the_label_can_wrap_in_reading_order(wrap):
    regions, words, sources = layout(field=True)
    if wrap == "clipped_note":
        regions[0] = replace(regions[0], bbox=(0.05, 0.126, 0.95, 0.4))
    else:
        start, end = {"note": (2, 4), "code": (10, 11)}.get(wrap, (7, 9))
        for i in range(start, end):
            x = words[start - (1 if wrap == "code" else 2)].bbox[0] + 0.04 * (i - start)
            y = words[i].bbox[1] + (-0.03 if wrap == "reversed_label" else 0.03)
            words[i] = replace(words[i], bbox=(x, y, x + 0.035, y + 0.026))
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert before.omissions
    after = word_cell_order.recover(before, regions, words, {1})
    if wrap == "label":
        assert not after.omissions and all(label.correctness for label in after.labels)
    else:
        assert before == after


@pytest.mark.parametrize("missing", [1, 2])
def test_printed_note_anchors_do_not_block_recovery_of_the_remaining_words(missing):
    regions, words, sources = layout(field=True)
    if missing == 1:
        regions[0] = replace(regions[0], text=regions[0].text.replace("**next", "**last"))
        words[0] = replace(words[0], text="last")
        sources[0] = replace(sources[0], text=sources[0].text.replace("next", "last", 1))
    printed = {1: [(word.text, word.bbox, word.bbox) for word in words[:4]]}
    base = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    partial = word_print.recover(base, regions, words, {1}, printed)
    assert len(partial.omissions) == missing
    result = align_words(regions, words, geometry_pages={1}, source_regions=sources, header_glyphs=printed)
    assert not result.omissions
    assert [item.unit_id for item in result.reference_tokens[5:9]] == ["0", "1", "2", "3"]
    assert result.accounting["correct_units"] == len(words)
    assert result.accounting["prediction_insert"] == result.accounting["reference_delete"] == 0
