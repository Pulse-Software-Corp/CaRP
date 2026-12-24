from carp.study.word_positions import make_resolver
from carp.word_alignment import ReferenceRegion

FULL = (0.0, 0.0, 1.0, 1.0)


def letters(text, x, y):
    glyphs = []
    for char in text:
        if char != " ":
            box = [x, y, x + 0.008, y + 0.02]
            glyphs.append([char, box, box])
        x += 0.01
    return glyphs


def test_interleaved_table_and_repeated_headers():
    region = ReferenceRegion(
        "r",
        2,
        "<table><tr><th>Funding<br>Type</th><th>Funding<br>Code(s)</th><th>Title</th></tr>"
        "<tr><td>Yes</td></tr><tr><td>Yes</td></tr></table>",
        "table",
        FULL,
    )
    glyphs = (
        letters("Funding", 0.1, 0.1)
        + letters("Type", 0.12, 0.13)
        + letters("Yes", 0.1, 0.3)
        + letters("Yes", 0.1, 0.5)
        + letters("Funding", 0.4, 0.1)
        + letters("Code(s)", 0.4, 0.13)
        + letters("Title", 0.7, 0.13)
    )
    resolve = make_resolver([region], {2: glyphs})
    assert resolve(2, "r", 0, "Funding")[0] == 0.1
    assert resolve(2, "r", 1, "Type")[1] == 0.13
    assert resolve(2, "r", 2, "Funding")[0] == 0.4
    assert resolve(2, "r", 3, "Code(s)")[1] == 0.13
    assert resolve(2, "r", 4, "Title")[0] == 0.7
    assert resolve(2, "r", 5, "Yes") is None
    assert resolve(2, "r", 6, "Yes") is None


def test_short_table_label_requires_a_clear_gap_and_aligned_cell_text():
    html = "<table><tr><th>(B)<br>Cell Name</th></tr></table>"
    cell = ReferenceRegion("t", 1, html, "table", FULL)
    header = letters("(B)", 0.13, 0.10)
    label = letters("Cell Name", 0.10, 0.157)
    assert make_resolver([cell], {1: header + label})(1, "t", 0, "(B)")
    for glyphs in (
        header + label + letters("X", 0.12, 0.13),
        header + letters("Cell Name", 0.10, 0.17),
        header + letters("Cell Name", 0.14, 0.157),
    ):
        assert make_resolver([cell], {1: glyphs})(1, "t", 0, "(B)") is None
    plain = ReferenceRegion("t", 1, "(B) Cell Name", bbox=FULL)
    assert make_resolver([plain], {1: header + label})(1, "t", 0, "(B)") is None
    prior = ReferenceRegion("prior", 1, "(B)", bbox=(0.12, 0.09, 0.17, 0.125))
    resolve = make_resolver([cell, prior], {1: header + label})
    assert resolve(1, "prior", 0, "(B)")
    assert resolve(1, "t", 1, "Cell") is None


def test_rounded_region_edge_must_recover_the_complete_uncontested_reading():
    page = {1: letters("One Two", 0.10, 0.1)}

    def region(text="One Two", right=0.1635, category="paragraph"):
        return ReferenceRegion("r", 1, text, category, (0.1, 0.09, right, 0.13))

    assert make_resolver([region()], page)(1, "r", 0, "One")
    for invalid in (
        region(right=0.162),
        region("One Two!"),
        region("<table><tr><td>One Two</td></tr></table>", category="table"),
    ):
        assert make_resolver([invalid], page)(1, "r", 0, "One") is None
    competitor = ReferenceRegion("other", 1, "Two", bbox=(0.14, 0.09, 0.18, 0.13))
    resolve = make_resolver([region(), competitor], page)
    assert resolve(1, "r", 0, "One") is None
    assert resolve(1, "other", 0, "Two")
    competing = ReferenceRegion("other", 1, "Two Three", bbox=(0.1445, 0.09, 0.25, 0.13))
    resolve = make_resolver([region(), competing], {1: letters("One Two Three", 0.10, 0.1)})
    assert resolve(1, "r", 0, "One") is None
    assert resolve(1, "other", 1, "Three") is None


def test_exact_formatted_wrapped_label_and_stale_lookup():
    region = ReferenceRegion("field", 1, "**Patient’s**<br>full name", "form_field", FULL)
    glyphs = letters("Patient’s", 0.1, 0.1) + letters("full name", 0.1, 0.13)
    resolve = make_resolver([region], {1: glyphs})
    assert resolve(1, "field", 0, "Patient's")[0] == 0.1
    assert resolve(1, "field", 2, "name")[1] == 0.13
    assert resolve(1, "field", 2, "Name") is None
    assert resolve(1, "field", 1, "name") is None
    assert resolve(2, "field", 2, "name") is None
    assert resolve(1, "other", 2, "name") is None


def test_ambiguous_or_partial_cell_has_no_location():
    region = ReferenceRegion("t", 1, "<table><tr><td>Name</td></tr></table>", "table", FULL)
    for text in ["FullName", "Names", "Name Name", "name"]:
        resolve = make_resolver([region], {1: letters(text, 0.1, 0.1)})
        assert resolve(1, "t", 0, "Name") is None


def test_reject_competing_claims_and_conflicting_coordinates():
    a = ReferenceRegion("a", 1, "Your address", bbox=FULL)
    b = ReferenceRegion("b", 1, "Your address", bbox=FULL)
    resolve = make_resolver([a, b], {1: letters("Your address", 0.1, 0.1)})
    for rid in ["a", "b"]:
        assert resolve(1, rid, 1, "address") is None
    for x in (0.1, 0.8):
        split = letters("Your", 0.1, 0.1) + letters("address", x, 0.1)
        assert make_resolver([a], {1: split})(1, "a", 1, "address") is None


def test_reject_incomplete_or_ambiguous_reference():
    for extra in [dict(uncertain=True), dict(alternatives=("NAME",)), dict(category="figure")]:
        ref = ReferenceRegion("r", 1, "Name", bbox=FULL, **extra)
        assert make_resolver([ref], {1: letters("Name", 0.1, 0.1)})(1, "r", 0, "Name") is None
    ref = ReferenceRegion("r", 1, "Name", bbox=FULL)
    assert make_resolver([ref], {})(1, "r", 0, "Name") is None
    assert make_resolver([ref], {1: letters("Full Name", 0.1, 0.1)})(1, "r", 0, "Name") is None


def test_double_quote_keeps_both_printed_marks_and_the_following_token():
    for printed, reference in (("‘‘Hello’’", '"Hello"'), ('"Hello"', "‘‘Hello’’")):
        word = letters(printed, 0.1, 0.1)
        next_word = letters("world", 0.2, 0.1)
        region = ReferenceRegion("r", 1, reference + " world", bbox=FULL)
        resolve = make_resolver([region], {1: word + next_word})
        assert resolve(1, "r", 0, '"Hello"') == (*word[0][2][:2], *word[-1][2][2:])
        assert resolve(1, "r", 1, "world") == (*next_word[0][2][:2], *next_word[-1][2][2:])


def test_a_printed_quote_cannot_anchor_literal_apostrophes():
    for literal in ("5''", "sin''(x)"):
        region = ReferenceRegion("r", 1, literal, bbox=FULL)
        printed = letters(literal.replace("''", '"'), 0.1, 0.1)
        assert make_resolver([region], {1: printed})(1, "r", 0, literal) is None
        matching = letters(literal, 0.1, 0.1)
        assert make_resolver([region], {1: matching})(1, "r", 0, literal)
