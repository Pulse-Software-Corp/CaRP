from dataclasses import replace

import pytest

from carp import table_wraps
from carp import word_alignment as w
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion

BOX = (0.1, 0.1, 0.9, 0.42)


def table(*cells):
    return "<table><tr>" + "".join(f"<th>{cell}</th>" for cell in cells) + "</tr></table>"


def example(source=None, last="tion"):
    refs = [ReferenceRegion("r", 1, table("Item", "Description", "Charge"), "Table", BOX)]
    parent = "s" if source else None
    rows = [
        ("Item", (0.16, 0.2, 0.26, 0.25)),
        ("Descrip-", (0.41, 0.2, 0.57, 0.25)),
        (last, (0.43, 0.26, 0.51, 0.31)),
        ("Charge", (0.68, 0.2, 0.8, 0.25)),
    ]
    words = [NativeWord(str(i), 1, value, box, parent) for i, (value, box) in enumerate(rows)]
    for i, name in enumerate(("Autumn", "Spring", "Summer", "Winter", "Season")):
        box = (0.05, 0.45 + i * 0.1, 0.35, 0.5 + i * 0.1)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    sources = [SourceRegion("s", 1, BOX, source)] if source else []
    return refs, words, sources


def letters(text, x, y):
    result = []
    for i, letter in enumerate(text):
        box = (x + i * 0.02, y, x + (i + 1) * 0.02, y + 0.05)
        result.append((letter, box, box))
    return result


def replay(data, printed=None, pages=(1,)):
    refs, words, sources = data
    baseline = w.align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert baseline.trusted_pages == (1,)
    assert [item.correctness for item in baseline.labels[:4]] == [1, 0, 0, 1]
    return baseline, table_wraps.recover(baseline, refs, words, sources, pages, {1: printed or []})


def printed_cell(dash="-"):
    return letters("Descrip" + dash, 0.41, 0.2) + letters("tion", 0.43, 0.26)


@pytest.mark.parametrize(
    "source,printed",
    [
        (None, printed_cell()),
        (None, printed_cell("")),
        (table("Item", "Description", "Charge"), printed_cell()),
        (table("Item", "Descrip-<br/>tion", "Charge"), None),
    ],
)
def test_one_cell_two_boxes_one_reference(source, printed):
    data = example(source)
    before, after = replay(data, printed)
    assert after.reference_tokens[1] == replace(
        before.reference_tokens[1],
        operation="equal",
        unit_id="1",
        continuation_unit_ids=("2",),
        wrapped_text="Description",
    )
    assert all(item.correctness == 1 for item in after.labels)
    for item in after.labels[1:3]:
        assert item.reason == "exact_line_wrap"
        assert item.tokens[0].reference_token_index == 1
    assert after.labels[3:] == before.labels[3:]
    assert after.reference_tokens[2:] == before.reference_tokens[2:]
    counts = after.accounting
    assert counts["prediction_equal"] == counts["correct_units"] == len(after.labels)
    assert counts["reference_equal"] == len(after.reference_tokens)
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 0
    assert table_wraps.recover(after, *data, (1,), {1: printed}) == after


@pytest.mark.parametrize(
    "source",
    [
        table("Item", "Descrip-", "tion", "Charge"),
        table("Item", "Descrip-", "tion Charge"),
        table("Item", "Descrip- tune", "Charge"),
        "Item Descrip- tion Charge",
    ],
)
def test_provider_must_confirm_same_cell_even_with_print(source):
    before, after = replay(example(source), printed_cell())
    assert before == after


@pytest.mark.parametrize(
    "printed",
    [
        None,
        printed_cell() * 2,
        letters("Descrip-", 0.41, 0.2) + letters("tion", 0.72, 0.26),
        letters("Description", 0.41, 0.2),
    ],
)
def test_no_source_needs_unique_printed_wrap_in_position(printed):
    before, after = replay(example(), printed)
    assert before == after


def test_correct_spelling_and_trusted_geometry_required():
    before, after = replay(example(last="tian"), printed_cell())
    assert before == after
    before, after = replay(example(), printed_cell(), pages=())
    assert before == after


def test_ambiguous_reference_cells_do_not_prove_a_join():
    refs, words, sources = example()
    before, _ = replay((refs, words, sources), printed_cell())
    refs[0] = replace(refs[0], alternatives=(table("Item Description", "Charge"),))
    assert table_wraps.recover(before, refs, words, sources, (1,), {1: printed_cell()}) == before


@pytest.mark.parametrize("box", [(0.72, 0.26, 0.8, 0.31), (0.43, 0.2, 0.51, 0.25)])
def test_source_prefix_alone_cannot_join_another_column_or_same_line(box):
    refs, words, sources = example(table("Item", "Descrip- tion", "Charge"))
    words[2] = replace(words[2], bbox=box)
    before, after = replay((refs, words, sources))
    assert before == after


def test_repeated_headings_require_same_printed_column_and_reference_ordinal():
    _, words, _ = example()
    a, b = words[1:3]
    merged = [("Description",)] * 2
    glyphs = (
        letters("Descrip-", 0.12, 0.20)
        + letters("Descrip-", 0.41, 0.20)
        + letters("tion", 0.12, 0.26)
        + letters("tion", 0.41, 0.26)
    )
    printed = table_wraps._printed_text(ReferenceRegion("r", 1, "", bbox=BOX), glyphs)
    assert table_wraps._repeated_heading(merged, 1, a, b, printed)
    assert not table_wraps._repeated_heading(merged, 0, a, b, printed)
    wrong = replace(b, bbox=(0.12, 0.26, 0.20, 0.31))
    assert not table_wraps._repeated_heading(merged, 1, a, wrong, printed)
    assert not table_wraps._repeated_heading(merged, 0, a, wrong, printed)


def test_numeric_punctuation_repeats_resolved_by_row_and_anchors():
    refs, words, _ = example()
    a, b = words[1:3]
    cell = "12; Description total"
    row = replace(refs[0], text=table(cell, cell))
    cells = table_wraps._cells(row)
    assert cells[0][0] == "12"
    raw = table_wraps._printed_words(row, cells)
    assert raw[0][0] == "12;"
    printed = table_wraps._printed_text(
        row,
        [
            glyph
            for y in (0.20, 0.32)
            for glyph in (
                letters("12;", 0.33, y)
                + letters("Descrip", 0.41, y)
                + letters("tion", 0.43, y + 0.06)
                + letters("total", 0.54, y + 0.06)
            )
        ],
    )
    assert table_wraps._printed_cell(raw, 0, 1, a, b, printed, True)
    assert not table_wraps._printed_cell(raw, 1, 1, a, b, printed, True)
    assert not table_wraps._printed_cell(raw, 0, 1, a, b, printed, False)


def test_consistent_small_offset_needs_neighbors_in_one_cell():
    refs, words, _ = example()
    refs[0] = replace(refs[0], text=table("Item Description Charge"))
    glyphs = letters("Item", 0.30, 0.23) + letters("Descrip-", 0.41, 0.23)
    ending = letters("tion", 0.43, 0.29) + letters("Charge", 0.54, 0.29)
    before, after = replay((refs, words, []), glyphs + ending)
    assert before != after
    before, after = replay(
        (refs, words, []), glyphs + letters("tion", 0.43, 0.33) + letters("Charge", 0.54, 0.33)
    )
    assert before == after


def test_overlapping_paragraph_needs_source_and_print_and_no_competing_word():
    refs, words, sources = example(table("Item Descrip- tion Charge"))
    refs[0] = replace(refs[0], text=table("Item Description Charge"))
    before, _ = replay((refs, words, sources))
    paragraph = ReferenceRegion("p", 1, "Other text", "paragraph", (0.01, 0.01, 0.99, 0.44))
    glyphs = letters("Item", 0.30, 0.20) + printed_cell() + letters("Charge", 0.54, 0.26)

    def run(other, printed):
        return table_wraps.recover(before, [*refs, other], words, sources, (1,), {1: printed})

    assert run(paragraph, glyphs) != before
    assert run(paragraph, []) == before
    assert run(replace(paragraph, text="Description"), glyphs) == before


@pytest.mark.parametrize(("repeated", "body"), [(False, True), (True, True), (False, False)])
def test_interleaved_header_uses_each_column_once(repeated, body):
    refs, words, _ = example()
    second = "Shade" if repeated else "Total"
    headings = ("ShadeArea", "ShadeArea") if repeated else ("Shade-Area", "Total-Area")
    html = table(*headings)
    if body:
        html = html.replace("</table>", "<tr><td>Left</td><td>Right</td></tr></table>")
    refs[0] = replace(refs[0], text=html)
    cells = [("Shade-", 0.16, 0.20), ("Area", 0.16, 0.26), (second + "-", 0.52, 0.20), ("Area", 0.52, 0.26)]
    for i, (s, x, y) in enumerate(cells):
        words[i] = replace(words[i], text=s, bbox=(x, y, x + len(s) * 0.02, y + 0.05))
    for j, v in enumerate(("Left", "Right") if body else ()):
        words.insert(4 + j, NativeWord(v, 1, v, (0.2 + j * 0.3, 0.34, 0.28 + j * 0.3, 0.39)))
    order = (0, 2, 1, 3)
    initial = w.align_words(refs, words, geometry_pages={1})
    words[:4] = [words[i] for i in order]
    before = (
        replace(initial, labels=tuple(initial.labels[i] for i in order) + initial.labels[4:])
        if repeated
        else w.align_words(refs, words, geometry_pages={1})
    )
    glyphs = [
        g for i in (order if repeated else range(4)) for g in letters(cells[i][0].rstrip("-"), *cells[i][1:])
    ]
    after = table_wraps.recover(before, refs, words, [], (1,), {1: glyphs})
    assert [label.correctness for label in after.labels[:4]] == [1] * 4
    assert [(r.unit_id, r.continuation_unit_ids) for r in after.reference_tokens[:2]] == [
        ("0", ("1",)),
        ("2", ("3",)),
    ]
    assert after.accounting["incorrect_units"] == 0
    assert table_wraps.recover(after, refs, words, [], (1,), {1: glyphs}) == after
    assert table_wraps.recover(before, refs, words, [], (1,), {1: glyphs[:-1]}) == before
