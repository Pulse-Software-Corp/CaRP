from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import PROTOCOL, align_words


def sample(*, right=False, alternative=False):
    text = "**Daily Bulletin** / Vol. 2 No. 135 / Monday, April 12 / News"
    readings = (text.replace(" / ", "/"),) if alternative else ()
    region = w.ReferenceRegion("h", 1, text, "page_header", (0.1, 0.1, 0.9, 0.15), alternatives=readings)
    regions = [region]
    native = text.replace("**", "").replace("135 / Monday", "135 /Monday" if right else "135/ Monday")
    words = []
    for i, token in enumerate(native.split()):
        x = 0.11 + i * 0.06
        words.append(w.NativeWord(str(i), 1, token, (x, 0.11, x + 0.05, 0.158)))
    for i, name in enumerate(("Spring", "Winter", "Autumn")):
        box = (0.1, 0.4 + i * 0.1, 0.3, 0.45 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
    return regions, words


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("alternative", [False, True])
def test_header_slash_stays_on_the_correct_side_and_has_its_own_reference(right, alternative):
    regions, words = sample(right=right, alternative=alternative)
    i = 7 if right else 6
    before = w.align_words(regions, words, geometry_pages={1})
    assert before.trusted_pages == (1,) and before.labels[i].correctness == 0
    result = align_words(regions, words, geometry_pages={1})
    assert result.selected_readings == before.selected_readings
    assert result.labels[:i] + result.labels[i + 1 :] == before.labels[:i] + before.labels[i + 1 :]
    label = result.labels[i]
    parts = ("/", "Monday,") if right else ("135", "/")
    assert label.reason == "exact_joined_tokens" and label.correctness == 1
    assert label.tokens == tuple(
        w.TokenAlignment(k, s, "equal", "h", 1, i + k, s) for k, s in enumerate(parts)
    )
    for k, ref in enumerate(result.reference_tokens[i : i + 2]):
        assert (ref.operation, ref.unit_id, ref.predicted_token_index) == ("equal", words[i].unit_id, k)
    assert not result.omissions
    counts = result.accounting
    assert counts["correct_units"] == len(words)
    assert counts["reference_equal"] == counts["prediction_equal"] == len(result.reference_tokens)
    assert counts["prediction_replace"] == counts["reference_replace"] == counts["reference_delete"] == 0


@pytest.mark.parametrize(
    "issue",
    [
        "missing_slash",
        "missing_digit",
        "wrong_digit",
        "extra_slash",
        "wrong_side",
        "other_mark",
        "other_reading",
        "uncertain",
        "paragraph",
        "line_break",
        "other_box",
        "rival",
        "untrusted",
        "lost_anchor",
        "different_parent",
        "different_region",
        "word_join",
    ],
)
def test_header_recovery_rejects_other_edits_and_ambiguous_ownership(issue):
    regions, words = sample()
    header = regions[0]
    sources = []
    edits = {
        "missing_slash": "135",
        "missing_digit": "13/",
        "wrong_digit": "136/",
        "extra_slash": "135//",
        "wrong_side": "/135",
        "other_mark": "135.",
    }
    if issue in edits:
        words[6] = replace(words[6], text=edits[issue])
    elif issue == "other_reading":
        regions[0] = replace(header, alternatives=(header.text.replace("135 /", "136/"),))
    elif issue == "uncertain":
        regions[0] = replace(header, uncertain=True)
    elif issue == "paragraph":
        regions[0] = replace(header, category="paragraph")
    elif issue == "line_break":
        regions[0] = replace(header, text=header.text.replace("135 /", "135\n/"))
    elif issue == "other_box":
        words[6] = replace(words[6], bbox=(0.45, 0.25, 0.5, 0.3))
    elif issue == "rival":
        regions.append(w.ReferenceRegion("other", 1, "other", bbox=words[6].bbox))
    elif issue == "lost_anchor":
        words[7] = replace(words[7], text="Tuesday,")
    elif issue == "different_parent":
        sources = [w.SourceRegion("a", 1, header.bbox), w.SourceRegion("b", 1, words[6].bbox)]
        words[6] = replace(words[6], source_region_id="b")
    elif issue == "different_region":
        left, right = header.text.split("135 ")
        regions[:1] = [
            replace(header, text=left + "135", bbox=(0.1, 0.1, 0.525, 0.15)),
            replace(header, region_id="h2", text=right, bbox=(0.525, 0.1, 0.9, 0.15)),
        ]
    elif issue == "word_join":
        regions[0] = replace(header, text=header.text.replace("135 /", "day light"))
        words[6] = replace(words[6], text="daylight")
    options = dict(geometry_pages=set() if issue == "untrusted" else {1}, source_regions=sources)
    base = w.align_words(regions, words, **options)
    assert align_words(regions, words, **options) == replace(base, protocol=PROTOCOL)


def test_styled_header_and_tightly_cropped_neighbors():
    regions, words = sample()
    text = regions[0].text.replace("No. 135", "**Issue Number**")
    regions[0] = replace(regions[0], text=text, bbox=(0.1, 0.12, 0.9, 0.155))
    words[5] = replace(words[5], text="Issue")
    words[6] = replace(words[6], text="Number/")
    result = align_words(regions, words, geometry_pages={1})
    assert result.labels[6].reason == "exact_joined_tokens"
    assert [t.text for t in result.labels[6].tokens] == ["Number", "/"]
    regions[0] = replace(regions[0], bbox=(0.1, 0.12, 0.9, 0.15))
    assert align_words(regions, words, geometry_pages={1}).labels[6].correctness == 0


def footer(counter="1 / 2", *, prefix=""):
    regions, words = sample()
    box = (0.9, 0.93, 0.96, 0.96)
    regions.append(w.ReferenceRegion("f", 1, prefix + counter, "page_footer", box))
    if prefix:
        regions[-1] = replace(regions[-1], bbox=(0.1, 0.93, 0.96, 0.96))
        words.append(w.NativeWord("title", 1, prefix.strip(), (0.12, 0.93, 0.3, 0.96)))
    words.append(w.NativeWord("count", 1, counter.replace(" ", ""), (0.9, 0.925, 0.965, 0.963)))
    regions.append(w.ReferenceRegion("next", 2, "Continue"))
    words.append(w.NativeWord("next", 2, "Continue"))
    return regions, words


@pytest.mark.parametrize("prefix", ["", "Journal "])
def test_footer_counter_can_stand_alone_or_follow_an_imprint(prefix):
    regions, words = footer(prefix=prefix)
    regions.insert(0, w.ReferenceRegion("wm", 1, "DRAFT", "other", (0, 0, 1, 1)))
    result = align_words(regions, words, geometry_pages={1})
    label = result.labels[-2]
    assert label.reason == "exact_joined_tokens" and label.correctness == 1
    assert [t.text for t in label.tokens] == ["1", "/", "2"]
    linked = [ref for ref in result.reference_tokens if ref.unit_id == "count"]
    assert [t.predicted_token_index for t in linked] == [0, 1, 2]
    assert all(t.operation == "equal" and t.region_id == "f" for t in linked)


@pytest.mark.parametrize(
    "issue",
    ["page", "total", "digit", "dash", "missing", "trailing", "body", "rival", "overlay", "uncertain"],
)
def test_footer_preserves_page_number_total_order_and_geometry(issue):
    regions, words = footer({"page": "2 / 2", "total": "1 / 3"}.get(issue, "1 / 2"))
    counter = regions[-2]
    if issue in ("digit", "dash", "missing"):
        words[-2] = replace(words[-2], text={"digit": "1/3", "dash": "1-2", "missing": "12"}[issue])
    elif issue == "trailing":
        regions[-2] = replace(counter, text="1 / 2 copies")
    elif issue == "body":
        regions[-2] = replace(counter, bbox=(0.9, 0.2, 0.96, 0.25))
        words[-2] = replace(words[-2], bbox=regions[-2].bbox)
    elif issue == "rival":
        regions.insert(0, w.ReferenceRegion("rival", 1, "Sample", "other", counter.bbox))
    elif issue in ("overlay", "uncertain"):
        text = "DRAFT" if issue == "uncertain" else "1/2"
        regions.insert(
            0, w.ReferenceRegion("peer", 1, text, "other", (0, 0, 1, 1), uncertain=issue == "uncertain")
        )
    result = align_words(regions, words, geometry_pages={1})
    assert result.labels[-2].reason != "exact_joined_tokens"


@pytest.mark.parametrize("issue", [None, "boundary", "suffix_cell", "repeat", "wrong", "next_line", "prefix"])
def test_table_slash_requires_unique_complete_cell_and_adjacent_identifier(issue):
    regions, words = sample()
    other = "AB / 125" if issue == "repeat" else "AB / 123"
    row = {
        "boundary": "AB</th><th>/ 125",
        "suffix_cell": "AB /</th><th>125",
        "prefix": "Other AB / 125",
    }.get(issue, "AB / 125")
    html = f"<table><tr><th>{other}</th></tr><tr><th>{row}</th></tr></table>"
    regions[0] = replace(regions[0], category="table", text=html, bbox=(0.1, 0.1, 0.9, 0.32))
    above = [w.NativeWord(str(i), 1, t, words[i].bbox) for i, t in enumerate(("AB", "/", "123"))]
    label = w.NativeWord("label", 1, "AB/", (0.11, 0.2, 0.2, 0.24))
    code = w.NativeWord("id", 1, "126" if issue == "wrong" else "125", (0.21, 0.2, 0.3, 0.24))
    if issue == "next_line":
        code = replace(code, bbox=(0.21, 0.27, 0.3, 0.31))
    words = [*above, label, code, *words[-3:]]
    result = align_words(regions, words, geometry_pages={1})
    assert (result.labels[3].reason == "exact_joined_tokens") == (issue is None)
    if not issue:
        assert [t.text for t in result.labels[3].tokens] == ["AB", "/"]
        assert result.labels[4].reason == "all_native_tokens_equal"
