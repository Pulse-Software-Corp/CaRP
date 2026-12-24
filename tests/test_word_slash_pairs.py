from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_joins, word_wraps


def sample(left, right, ref, *, price=False, parent=True):
    box = (0.1, 0.1, 0.8, 0.3)
    reg = w.ReferenceRegion("r", 1, f"before {ref} after", "list_item" if price else "paragraph", box)
    regions = [reg]
    sources = [w.SourceRegion("s", 1, box, reg.text)] if parent else None
    if price:
        boxes = [
            (0.12, 0.11, 0.24, 0.17),
            (0.26, 0.11, 0.4, 0.17),
            (0.41, 0.11, 0.5, 0.17),
            (0.52, 0.11, 0.68, 0.17),
        ]
    else:
        boxes = [
            (0.47, 0.11, 0.6, 0.17),
            (0.62, 0.11, 0.79, 0.17),
            (0.11, 0.21, 0.27, 0.27),
            (0.29, 0.21, 0.49, 0.27),
        ]
    words = [
        w.NativeWord(uid, 1, text, b, "s" if parent else None)
        for uid, text, b in zip("abcd", ("before", left, right, "after"), boxes, strict=True)
    ]
    for i, t in enumerate(("one", "two", "three", "four", "five")):
        b = (0.1, 0.4 + i * 0.1, 0.4, 0.45 + i * 0.1)
        regions.append(w.ReferenceRegion(t, 1, t, bbox=b))
        words.append(w.NativeWord(t, 1, t, b))
    return regions, words, sources


@pytest.mark.parametrize("parent", [True, False])
@pytest.mark.parametrize(
    ("left", "right", "text", "price"),
    [
        ("work/", "rest", "work/rest", False),
        ("(ABC/", "DEF)", "(ABC/DEF)", False),
        ("press/impr-", "int,", "press/imprint,", False),
        ("press/impr", "int,", "press/imprint,", False),
        ("Prints,", "2/3", "Prints,2/3", True),
        ("Books,", "2/-", "Books,2/-", True),
    ],
)
def test_exact_pair_has_two_reciprocal_links_and_one_reference(left, right, text, price, parent):
    regions, words, sources = sample(left, right, text, price=price, parent=parent)
    options = dict(source_regions=sources, geometry_pages={1})
    before = w.align_words(regions, words, **options)
    result = word_joins.align_words(regions, words, **options)
    assert before.trusted_pages == (1,) and [lab.correctness for lab in before.labels[1:3]] == [0, 0]
    assert result.source_assignments == before.source_assignments
    assert result.labels[:1] + result.labels[3:] == before.labels[:1] + before.labels[3:]
    assert not result.omissions
    for lab, raw in zip(result.labels[1:3], (left, right), strict=True):
        assert lab.reason == ("exact_split_punctuation" if price else "exact_line_wrap")
        assert lab.tokens == (w.TokenAlignment(0, raw, "equal", "r", 1, 1, text),)
    target = result.reference_tokens[1]
    assert target.unit_id == "b" and target.operation == "equal"
    assert target.suffix_unit_id == ("c" if price else None)
    assert target.continuation_unit_ids == (() if price else ("c",))
    assert target.wrapped_text == (None if price else text)
    counts = result.accounting
    assert counts["prediction_equal"] == counts["correct_units"] == len(words)
    assert counts["reference_equal"] == len(result.reference_tokens)
    for key in ("incorrect_units", "prediction_replace", "prediction_insert", "reference_replace"):
        assert counts[key] == 0
    assert word_wraps.recover(result, regions, words, {1}, source_regions=sources) == result


@pytest.mark.parametrize("price", [False, True])
@pytest.mark.parametrize(
    "issue",
    [
        "unverified",
        "uncertain",
        "alternative",
        "competing_region",
        "table",
        "markup",
        "other_parent",
        "wrong_row",
        "extra_word",
        "changed_digit_or_letter",
        "wrong_case",
        "missing_anchor",
        "missing_box",
    ],
)
def test_weak_or_conflicting_evidence_preserves_the_original_labels(price, issue):
    args = ("Prints,", "2/3", "Prints,2/3") if price else ("work/", "rest", "work/rest")
    regions, words, sources = sample(*args, price=price)
    if issue == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif issue == "alternative":
        regions[0] = replace(regions[0], alternatives=("other version",))
    elif issue == "competing_region":
        regions.append(w.ReferenceRegion("also", 1, "other", bbox=words[2].bbox))
    elif issue == "table":
        regions[0] = replace(regions[0], category="table")
    elif issue == "markup":
        sources[0] = replace(sources[0], text="<code>" + regions[0].text + "</code>")
    elif issue == "other_parent":
        sources.append(w.SourceRegion("two", 1, words[1].bbox, words[1].text))
        words[1] = replace(words[1], source_region_id="two")
    elif issue == "wrong_row":
        words[2] = replace(words[2], bbox=(0.41, 0.2, 0.5, 0.26) if price else (0.11, 0.11, 0.27, 0.17))
    elif issue == "extra_word":
        words.append(replace(words[1], unit_id="extra"))
    elif issue == "changed_digit_or_letter":
        words[2] = replace(words[2], text="2/4" if price else "test")
    elif issue == "wrong_case":
        words[1] = replace(words[1], text=words[1].text.swapcase())
    elif issue == "missing_anchor":
        words[0] = replace(words[0], text="different")
    elif issue == "missing_box":
        words[2] = replace(words[2], bbox=None)
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    pages = set() if issue == "unverified" else {1}
    assert word_wraps.recover(before, regions, words, pages, source_regions=sources) == before


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://", "example.com"),
        ("folder/", "sub/file"),
        ("1/", "2"),
        ("x/", "year"),
        ("work/", "rest."),
        ("a/bc-", "de"),
    ],
)
def test_slash_wrap_is_limited_to_an_alphabetic_pair(left, right):
    assert not word_wraps._slash_wrap(left, right, left.removesuffix("-") + right)


@pytest.mark.parametrize("issue", ["gap", "other_category", "another_comma", "math", "date"])
def test_price_must_be_printed_next_to_the_name_on_a_list_item(issue):
    left = "Prints,," if issue == "another_comma" else "Prints,"
    right = {"math": "2/+3", "date": "2026/01"}.get(issue, "2/3")
    regions, words, sources = sample(left, right, left + right, price=True)
    if issue == "gap":
        words[1] = replace(words[1], bbox=(0.26, 0.11, 0.33, 0.17))
    elif issue == "other_category":
        regions[0] = replace(regions[0], category="paragraph")
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert word_wraps.recover(before, regions, words, {1}, source_regions=sources) == before


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "title",
        "no_glyphs",
        "wrong_digit",
        "different_dash",
        "repeated",
        "same_line",
        "wrong_line",
        "room_left",
        "extra_box",
        "changed_word",
        "lost_anchor",
    ],
)
def test_numbered_compound_requires_unique_printed_wrap_and_a_long_suffix(issue):
    regions, words, sources = sample("4-", "dimensional", "4-dimensional")
    if issue == "title":
        regions[0] = replace(regions[0], category="title")
    boxes = [
        (0.28, 0.11, 0.43, 0.17),
        (0.45, 0.11, 0.52, 0.17),
        (0.11, 0.21, 0.47, 0.27),
        (0.49, 0.21, 0.65, 0.27),
    ]
    if issue == "room_left":
        boxes[2:] = [(0.11, 0.21, 0.32, 0.27), (0.34, 0.21, 0.5, 0.27)]
    glyphs = []
    for i, (a, b, c, d) in enumerate(boxes):
        words[i] = replace(words[i], bbox=(a, b, c, d))
        text = words[i].text
        if i == 1:
            text = {"wrong_digit": "5-", "different_dash": "4–"}.get(issue, text)
            if issue == "same_line":
                b, d = boxes[2][1::2]
            if issue == "wrong_line":
                a, c = 0.14, 0.21
        step = (c - a) / len(text)
        for k, ch in enumerate(text):
            box = (a + k * step, b, a + (k + 1) * step, d)
            glyphs.append((ch, box, box))
    if issue == "extra_box":
        words.append(replace(words[1], unit_id="extra"))
    if issue == "lost_anchor":
        words[0] = replace(words[0], text="changed")
    if issue == "changed_word":
        words[2] = replace(words[2], text="dimensionality")
    page = [] if issue == "no_glyphs" else glyphs * (2 if issue == "repeated" else 1)
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert [lab.correctness for lab in before.labels[1:3]] == [0, 0]
    result = word_wraps.recover(before, regions, words, {1}, {1: page}, source_regions=sources)
    if issue in (None, "title"):
        assert all(lab.reason == "exact_line_wrap" for lab in result.labels[1:3])
        assert result.reference_tokens[1].wrapped_text == "4-dimensional"
        assert result.reference_tokens[1].continuation_unit_ids == ("c",)
    else:
        assert result == before
