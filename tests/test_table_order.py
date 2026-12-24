from dataclasses import replace

import pytest

from carp import table_markers, table_order
from carp.scoring.pulse.text.cells import styled_cells
from carp.scoring.pulse.text.styles import BOLD, ITALIC
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words

TABLE = "<table><tr><td>2.5**<br>lower</td><td>4.5*<br>upper</td></tr></table>"
BOX = (0.05, 0.05, 0.8, 0.4)


def example():
    region = ReferenceRegion("t", 1, TABLE, "Table", BOX)
    words, glyphs = [], []
    for i, raw in enumerate(["2.5**", "4.5*", "lower", "upper"]):
        x, y = 0.1 + (i % 2) * 0.4, 0.1 + (i // 2) * 0.09
        words.append(NativeWord(str(i), 1, raw, (x, y, x + 0.02 * len(raw), y + 0.05)))
        for j, c in enumerate(raw):
            left = x + j * 0.02
            box = left, y, left + 0.018, y + 0.05
            glyphs.append((c, box, box))
    return region, words, {1: glyphs}


def test_physical_rows_restore_native_ids_and_score_typo_in_place():
    region, words, printed = example()
    sources = [SourceRegion("table", 1, BOX, TABLE)]
    for typo in (False, True):
        if typo:
            words[1] = replace(words[1], text="4.6*")
        assert table_order.permutation([region], words, [1], printed, sources) == [0, 2, 1, 3]
        result = align_words(
            [region], words, geometry_pages=[1], header_glyphs=printed, source_regions=sources
        )
        assert [label.unit_id for label in result.labels] == [w.unit_id for w in words]
        assert [a.unit_id for a in result.source_assignments] == [w.unit_id for w in words]
        assert [label.correctness for label in result.labels] == [1, int(not typo), 1, 1]
        assert [t.unit_id for t in result.reference_tokens] == ["0", "2", "1", "3"]
        assert result.accounting["incorrect_units"] == int(typo)
        assert not result.omissions


def test_only_reorder_when_the_whole_grid_is_certified():
    region, words, printed = example()
    assert table_order.permutation([region], words, [], printed, None) is None
    assert table_order.permutation([region], words, [1], {1: printed[1][1:]}, None) is None
    for unsafe in (
        replace(region, uncertain=True),
        replace(region, alternatives=(TABLE.replace("lower", "alternate"),)),
        replace(region, text=TABLE.replace("upper", "other")),
        replace(region, text=TABLE.replace("<td>", '<td colspan="2">')),
    ):
        assert table_order.permutation([unsafe], words, [1], printed, None) is None
    overlapping = replace(region, region_id="other")
    assert table_order.permutation([region, overlapping], words, [1], printed, None) is None
    parents = [SourceRegion("a", 1), SourceRegion("b", 1)]
    divided = [replace(w, source_region_id=parents[i % 2].region_id) for i, w in enumerate(words)]
    assert table_order.permutation([region], divided, [1], printed, parents) is None
    ambiguous = [replace(words[0], bbox=BOX), *words[1:]]
    assert table_order.permutation([region], ambiguous, [1], printed, None) is None


@pytest.mark.parametrize(
    ("source", "expected", "style"),
    [
        (".75**<br>[.7, .8]", ".75** [.7, .8]", 0),
        (".75<sup>**</sup><br>[.7, .8]", ".75** [.7, .8]", 0),
        ("<em>ENF**</em>", "ENF**", ITALIC),
        ("<strong>Total*</strong>", "Total*", BOLD),
        ("**Total**<br>amount", "Total amount", BOLD),
        ("<em>**value**</em>", "value", BOLD | ITALIC),
        (r".75\*\*<br>range", ".75** range", 0),
    ],
)
def test_cell_markers_and_emphasis(source, expected, style):
    table = f"<table><tr><td>{source}</td></tr></table>"
    ((value, styles),) = styled_cells(table_markers._table(table))
    assert value == expected
    assert len(styles) == len(value)
    assert styles[0] == style
    if " " in value:
        assert not styles[-1]


def test_existing_markup_and_authored_alternatives_are_preserved():
    base = "<table><tr><td>**bold**<br>label</td><td>2*<br>note</td></tr></table>"
    region = ReferenceRegion("t", 1, base, "Table", BOX, alternatives=(base.replace("2", "3"),))
    (copy,) = table_markers.comparison_regions([region])
    assert region.text == base
    assert copy.text == base.replace("2*", r"2\*")
    assert copy.alternatives == (copy.text.replace("2", "3"),)
    for same in (copy.text, " " + copy.text + "\n"):
        collision = replace(region, alternatives=(same,))
        assert table_markers.comparison_regions([collision]) == [collision]


@pytest.mark.parametrize("box", [(0.09, 0.335, 0.18, 0.38), (0.30, 0.19, 0.32, 0.24), (0.7, 0.1, 0.75, 0.15)])
def test_array_neighbors_do_not_establish_a_gutter_without_physical_support(box):
    region, raw, printed = example()
    words = [raw[0], replace(raw[1], bbox=box), raw[3], raw[2]]
    assert table_order.permutation([region], words, [1], printed, None) is None
    result = align_words([region], words, geometry_pages=[1], header_glyphs=printed)
    assert result.accounting["incorrect_units"] > 0


def test_gutter_insert_does_not_block_the_grid_or_earn_a_score():
    region, raw, printed = example()
    extra = NativeWord("gutter", 1, "extra", (0.30, 0.1, 0.32, 0.15))
    words = [raw[0], extra, *raw[1:]]
    assert table_order.permutation([region], words, [1], printed, None) == [0, 3, 1, 2, 4]
    result = align_words([region], words, geometry_pages=[1], header_glyphs=printed)
    assert [label.correctness for label in result.labels] == [1, 0, 1, 1, 1]


def test_wrapped_cell_right_gutter_requires_flanking_words_on_both_lines():
    region, _, _ = example()
    cells = [(x, 0.1, x + 0.10, 0.24) for x in (0.1, 0.3, 0.5)]
    words = [
        NativeWord(str(i), 1, "word", (x, y, x + 0.04, y + 0.05))
        for i, (x, y) in enumerate([(0.1, 0.1), (0.1, 0.19), (0.42, 0.1), (0.3, 0.19), (0.5, 0.1)])
    ]
    assert table_order._indices(region, cells, words) == {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}
    assert not table_order._indices(region, cells, words[:-1])
    assert not table_order._indices(region, cells, words[1:])
    words[2] = replace(words[2], bbox=(0.42, 0.32, 0.46, 0.37))
    assert not table_order._indices(region, cells, words)
