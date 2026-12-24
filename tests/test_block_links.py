import pytest

from carp.scoring.pulse.text.clean import text
from carp.study.blocks import label_page, normalized
from carp.study.visible_links import visible_links


@pytest.mark.parametrize(
    ("source", "visible"),
    [
        ("[Repository](https://github.com/Org/project).", "Repository."),
        ("A [MiX](HTTP://Host/path?q=2#id), [7](https://x.org)", "A MiX, 7"),
        ("[**Résumé**](<https://site.test/a> 'details')", "**Résumé**"),
        ('[Résumé](https://a.b/1_(2) "A second title")!', "Résumé!"),
        ("<u>[<i>Read</i> this](https://site.test/a?q=1&amp;b=2)</u>", "<u><i>Read</i> this</u>"),
        ("[Contact](mailto:Q+tag@sample.test?subject=Hello)", "Contact"),
        ("Contact <A.B+Desk@sub-site.test>.", "Contact A.B+Desk@sub-site.test."),
        ("<mailto:A@example.org>", "mailto:A@example.org"),
        ("<https://site.test/a(b)>.", "https://site.test/a(b)."),
        (r"[Box \[4\]\.](https://x.org/a\(b\))", "Box [4]."),
        (r"[\*word\*](https://example.org)", r"\*word\*"),
        ("<u><mail@example.org></u>", "<u>mail@example.org</u>"),
    ],
)
def test_visible_links(source, visible):
    assert visible_links(source) == visible


@pytest.mark.parametrize(
    "literal",
    [
        "https://x.org/a(b) plus a@example.org",
        "1 < 2 > 0, A < B and 5 > 1",
        "[£4.80](10%) [A](B) [___] [ ] [x] (abc)",
        "[blank]() [](https://x.org/) [ ](https://x.org/)",
        "[A](https://@@) [B](https://.org) [C](mailto:foo)",
        "[A](https://) [notes](page 2) [abc](ftp://x.org) [1](3.5)",
        "[A](javascript:alert(1)) [x](a.svg) [next](#footnote)",
        "[missing](https://example.org/ [next table]",
        "[missing](https://example.org/a(b)",
        "![diagram](https://example.org/pic.png)",
        "![diagram](<https://example.org/pic.png>)",
        "[![logo](https://x.org/1)](https://x.org/2)",
        r"\[label](https://example.org) \<user@host.test>",
        "`[code](https://a.org)`, ``<a@b.test>``",
        "```md\n[label](https://a.org)\n```",
        '<a title="[note](https://a.org)" href="https://x.org">Name</a>',
        "<pre>[code](https://a.org)</pre><code><a@b.test></code>",
        "<not-an-address> <a@> <a@b> <foo@.org> <a @b.test> x < y > z",
        "MATH[0,10](x) and \u2212(y)",
    ],
)
def test_preserve_plain_text_and_code(literal):
    assert visible_links(literal) == literal


def test_broken_openers_do_not_swallow_later_labels():
    prefix = "A " + "[" * 20_000 + "broken " + "<" * 20_000 + " "
    assert visible_links(prefix + "[OK](https://example.org)") == prefix + "OK"
    assert visible_links("[bad](https://x.org/a [OK](https://x.org)") == "[bad](https://x.org/a OK"


def test_block_surface_only():
    source = "[Repository](https://github.com/Org/project)"
    block = {"category": "List-item", "content": "* " + source}
    assert normalized(block) == "Repository"
    assert block["content"] == "* " + source
    assert text(source) == source
    assert normalized({"content": source, "category": "Code"}) == source
    assert normalized({"content": source, "source_category": "code"}) == source
    assert normalized({"content": r"[\*Word\*](https://x.org)"}) == "*Word*"
    assert normalized({"content": "[A](https://x.org)"}) != normalized({"content": "a"})
    assert normalized({"content": "Cost [___] [ ]"}) == text("Cost [___] [ ]")
    assert normalized({"content": "<code>" + source + "</code>"}) == source


def test_block_table_link_text():
    source = "<table><tr><td>[A](https://example.net)</td><td><a@example.net></td></tr></table>"
    assert normalized({"content": source, "category": "Table"}) == "A a@example.net"


def test_placeholder_links_are_prose_only_and_preserve_other_literals():
    source = "See [method](#), [2005](#), [**notes**](#)."
    assert normalized({"category": "Text", "content": source}) == "See method, 2005, notes."
    for literal in (r"\[method](#)", "[note](#chapter)", "![image](#)", "`[label](#)`", "[ ](#)", "[%](#)"):
        assert visible_links(literal) == literal
    for category in ("Code", "Table"):
        assert "](#)" in normalized({"category": category, "content": "[method](#)"})
    for literal in ("`x <- fn()`", "`<Iter>`", "`<u>run</u>`", "`<code>x</code>`"):
        assert visible_links(literal) == literal
    assert normalized({"category": "Text", "content": "Use ``r <code>``."}) == normalized(
        {"category": "Text", "content": "Use `r &lt;code>`."}
    )
    assert normalized({"category": "Text", "content": "Use ``r <code>``."}) != normalized(
        {"category": "Text", "content": "Use r."}
    )


def test_legacy_comparison_does_not_suppress_placeholder_links():

    row = dict(category="Text", bbox=[0.1, 0.1, 0.9, 0.1, 0.9, 0.2, 0.1, 0.2], page=1)
    refs, preds = [dict(row, content="method")], [dict(row, content="[method](#)")]
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] == 1
    assert label_page(refs, preds, geometry_eligible=True, policy="spatial_blocks_v19")[0]["correctness"] < 1
