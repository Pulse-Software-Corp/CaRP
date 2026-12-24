from copy import deepcopy

from carp.study.blocks import label_page, normalized


def make(content, category="Text"):
    return {"category": category, "content": content, "bbox": [0, 0, 1, 0, 1, 1, 0, 1]}


def compare(ref, pred):
    old = deepcopy([ref, pred])
    rec = label_page([ref], [pred], geometry_eligible=True)[0]
    assert old == [ref, pred]
    assert rec["reference_index"] == 0
    return rec["correctness"]


def test_annotated_stars_versus_bullets():
    raw = "<sup>*</sup>ROAST OSTRICH—A L’ALLEMANDE."
    ref = make(raw, "List-item")
    expected = "* ROAST OSTRICH-A L'ALLEMANDE."
    assert normalized(ref, reference=ref) == expected
    for pred in [
        make(x + "ROAST OSTRICH-A L'ALLEMANDE.", typ)
        for x in ("• ", "* ", "•", "*", r"\* ", "<sup>•</sup>")
        for typ in ("List-item", "Text", "Footnote")
    ]:
        assert normalized(pred, reference=ref) == expected, pred
        assert compare(ref, pred) == 1
    assert compare(ref, make("**\\*ROAST OSTRICH-A L'ALLEMANDE.**")) == 1
    for x in ("", "** ", "•• ", "· ", "- "):
        assert compare(ref, make(x + "ROAST OSTRICH-A L'ALLEMANDE.")) < 1
    assert compare(ref, make("• Roast Ostrich-A L'ALLEMANDE.")) < 1
    assert compare(ref, make("• ROAST OSTRICH-A L'ALLEMANDE")) < 1
    assert label_page([ref], [ref], geometry_eligible=False)[0]["correctness"] is None


def test_plain_footnote_counts_and_marker_omission():
    for n in (1, 2, 3):
        ref = make("*" * n + " Footnote text.", "Footnote")
        assert compare(ref, make("•" * n + " Footnote text.")) == 1
        assert compare(ref, make("•" * (n - 1) + " Footnote text.")) < 1
    assert compare(make("<strong><sup>*</sup>THE NOTE.</strong>", "Footnote"), make("*THE NOTE.")) == 1


def test_non_marker_uses_unchanged():
    for category, text in [
        ("Text", "2 * 3"),
        ("List-item", "• Apples"),
        ("List-item", "* Apples"),
        ("Footnote", "**Footnote:** text"),
        ("Footnote", "*NB.* More"),
        ("Text", "H<sup>*</sup>"),
        ("Text", "*q*<sup>*</sup>"),
        ("Text", "**x**<sup>*</sup>"),
        ("Table", "<table><tr><td>.26<sup>**</sup></td></tr></table>"),
    ]:
        ref = make(text, category)
        assert normalized(ref, reference=ref) == normalized(ref), text
        pred = make(text.replace("*", "•"), category)
        assert normalized(pred, reference=ref) == normalized(pred), text


def test_footnote_italics_and_other_asterisks():
    ref = make("<em>*Delete as necessary</em>", "Footnote")
    assert compare(ref, make(r"*\*Delete as necessary*")) == 1
    assert compare(ref, make("**Delete as necessary*")) == 1
    assert compare(ref, make("*Delete as necessary*")) < 1
    lead = make("*Intensidad=100*gasto", "Footnote")
    assert compare(lead, make("•Intensidad=100*gasto")) == 1
    assert compare(lead, make("•Intensidad=100•gasto")) < 1
    caption = make("**Title.** August 2018<sup>*</sup>, seasonally adjusted", "Caption")
    assert compare(caption, make("**Title.** August 2018*, seasonally adjusted")) == 1
    assert compare(caption, make("**Title.** August 2018•, seasonally adjusted")) == 1
    assert compare(caption, make("**Title.** August 2018• seasonally adjusted")) < 1
    assert compare(make("Northern Liberties<sup>*</sup>"), make("Northern Liberties•")) == 1


def test_position_changes_are_not_ignored():
    ref = make("<sup>*</sup>Footnote text")
    assert compare(ref, make("Footnote text•")) < 1
    assert compare(ref, make("Footnote • text")) < 1
    assert compare(make("Footnote text<sup>*</sup>"), make("• Footnote text")) < 1
