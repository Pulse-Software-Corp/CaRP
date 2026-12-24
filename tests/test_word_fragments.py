from dataclasses import replace

import pytest

from carp import table_order
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words


def sample(ref, native, *, table=False):
    box = (0.1, 0.1, 0.9, 0.3)
    refs = [ReferenceRegion("target", 1, ref, "table" if table else "list_item", box)]
    words = [
        NativeWord(f"n{i}", 1, value, (0.11 + i * 0.1, 0.11, 0.2 + i * 0.1, 0.16), "b")
        for i, value in enumerate(native.split())
    ]
    sources = [SourceRegion("b", 1, box, native)]
    for i, text in enumerate(("Hamburg", "Madrid", "Vienna")):
        box = (0.1, 0.4 + i * 0.1, 0.35, 0.45 + i * 0.1)
        refs.append(ReferenceRegion(text, 1, text, bbox=box))
        words.append(NativeWord(text, 1, text, box, text))
        sources.append(SourceRegion(text, 1, box, text))
    return refs, words, sources


def assert_group(result, words, start, end):
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    group = result.labels[start:end]
    assert all(label.correctness == 1 and label.reason == "exact_fragments" for label in group)
    indices = {label.tokens[0].reference_token_index for label in group}
    assert len(indices) == 1
    token = result.reference_tokens[indices.pop()]
    assert (token.unit_id, *token.continuation_unit_ids) == tuple(word.unit_id for word in words[start:end])
    assert "".join(label.tokens[0].text for label in group) == token.text
    assert token.operation == "equal"
    counts = result.accounting
    assert counts["prediction_equal"] == counts["correct_units"] == len(words)
    assert counts["reference_equal"] == len(words) - len(group) + 1
    assert not counts["incorrect_units"] and not counts["prediction_insert"]


@pytest.mark.parametrize(
    "ref,native",
    [
        ("Narrow Foolscap,2/-", "Narrow Foolscap, 2/-"),
        ("some Arms,Crest from", "some Arms, Crest from"),
        ("see F.cap next", "see F. cap next"),
        ("see (Eastman next", "see ( Eastman next"),
        ("see (Eastman) next", "see ( Eastman ) next"),
    ],
)
def test_ordered_punctuation_splits(ref, native):
    refs, words, sources = sample(ref, native)
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert_group(result, words, 1, 2 + len(native.split()) - len(ref.split()))


@pytest.mark.parametrize("change", ["gap", "competing", "typo", "parent", "conflict", "untrusted", "order"])
def test_unproven_splits_stay_unlinked(change):
    refs, words, sources = sample("Narrow Foolscap,2/-", "Narrow Foolscap, 2/-")
    if change == "gap":
        words[2] = replace(words[2], bbox=(0.41, 0.11, 0.5, 0.16))
    elif change == "competing":
        refs.append(ReferenceRegion("other", 1, "other", bbox=words[2].bbox))
    elif change == "typo":
        words[2] = replace(words[2], text="3/-")
    elif change == "parent":
        words[2] = replace(words[2], source_region_id="Madrid")
    elif change == "conflict":
        sources[0] = replace(sources[0], text="Narrow Foolscap, 3/-")
    elif change == "order":
        words[2] = replace(words[2], bbox=words[1].bbox)
    pages = set() if change == "untrusted" else {1}
    result = align_words(refs, words, source_regions=sources, geometry_pages=pages)
    assert all(label.reason != "exact_fragments" for label in result.labels)


@pytest.mark.parametrize("change", [None, "digit", "column", "anchor", "cell"])
def test_minus_sign_at_end_of_interval_line(change):
    html = "<table><tr><td>{}</td></tr></table>"
    refs, words, sources = sample(html.format("[-.10, -.01]"), "[-.10, - .01]", table=True)
    value = "[-.10, -<br>.01]" if change != "cell" else "[-.10, -</td><td>.01]"
    sources[0] = replace(sources[0], text=html.format(value))
    words[2] = replace(words[2], bbox=(0.14, 0.17, 0.23, 0.22))
    if change == "digit":
        words[2] = replace(words[2], text=".04]")
    elif change == "column":
        words[2] = replace(words[2], bbox=(0.45, 0.17, 0.55, 0.22))
    elif change == "anchor":
        words[0] = replace(words[0], text="[-.20,")
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    if change:
        assert all(label.reason != "exact_fragments" for label in result.labels)
    else:
        assert_group(result, words, 1, 3)


def test_numeric_suffix_can_precede_an_extra_genuine_error():
    html = "<table><tr><td>[4.32, 7.39]</td><td>other</td></tr></table>"
    refs, words, sources = sample(html, "[4.32, 7.39 ] other extra", table=True)
    sources[0] = replace(sources[0], text=html.replace("7.39]", "7.39 ]"))
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert [label.reason for label in result.labels[1:3]] == ["exact_fragments"] * 2
    assert result.labels[4].tokens[0].operation == "insert"
    assert result.labels[4].correctness == 0
    assert result.accounting["incorrect_units"] == result.accounting["prediction_insert"] == 1


@pytest.mark.parametrize("change", [None, "missing", "horizontal", "different", "outside", "cells"])
def test_printed_wrap_needs_two_matching_physical_lines(change):
    refs, words, sources = sample("see geom_bar(aes next", "see geom_bar( aes next")
    words[2] = replace(words[2], bbox=(0.12, 0.18, 0.21, 0.23))
    words[3] = replace(words[3], bbox=(0.22, 0.18, 0.31, 0.23))
    first = words[1].bbox
    last = words[2].bbox
    if change == "cells":
        sources[0] = replace(sources[0], text="<table><tr><td>geom_bar(</td><td>aes</td></tr></table>")
    if change == "horizontal":
        last = (0.31, 0.11, 0.4, 0.16)
    elif change == "outside":
        last = (0.65, 0.18, 0.75, 0.23)
    text = "Aes" if change == "different" else "aes"
    glyphs = {1: [("geom_bar(", first, first), (text, last, last)]}
    result = align_words(
        refs,
        words,
        source_regions=sources,
        geometry_pages={1},
        header_glyphs=None if change == "missing" else glyphs,
    )
    if change:
        assert all(label.reason != "exact_fragments" for label in result.labels)
    else:
        assert_group(result, words, 1, 3)


@pytest.mark.parametrize(
    "change", [None, "outside", "no_source", "wrong_source", "no_print", "wrong_print", "one_line", "dash"]
)
def test_slash_wrap_just_beyond_the_field_requires_native_and_printed_evidence(change):
    first = "AB123-" if change == "dash" else "AB123/"
    last = "456C/EF.4]"
    refs, words, sources = sample(f"Record; {first}{last}", f"Record; {first} {last}")
    refs[0] = replace(refs[0], bbox=(0.1, 0.1, 0.9, 0.216 if change == "outside" else 0.219))
    words[2] = replace(words[2], bbox=(0.11, 0.18, 0.28, 0.23))
    prefix = (0.211, 0.11, 0.215, 0.16)
    upper = (0.22, 0.11, 0.30, 0.16)
    lower = (0.11, 0.18, 0.28, 0.218) if change != "one_line" else (0.31, 0.11, 0.48, 0.16)
    page = [
        (";", prefix, prefix),
        (first, upper, upper),
        ("456X" if change == "wrong_print" else last, lower, lower),
    ]
    if change == "no_source":
        sources = None
        words = [replace(word, source_region_id=None) for word in words]
    elif change == "wrong_source":
        sources[0] = replace(sources[0], text="Record; AB123/ 567C")
    result = align_words(
        refs,
        words,
        source_regions=sources,
        geometry_pages={1},
        header_glyphs=None if change == "no_print" else {1: page},
    )
    if change:
        assert all(label.correctness == 0 for label in result.labels[1:3])
    else:
        assert_group(result, words, 1, 3)


def test_styled_source_label_before_colon():
    html = "<table><tr><th>log(x):</th><td>description</td></tr></table>"
    refs, words, sources = sample(html, "log(x) : description", table=True)
    sources[0] = replace(sources[0], text="**log(x)** : description")
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert_group(result, words, 0, 2)


@pytest.mark.parametrize(
    "token, split",
    [
        ("<code>foo.bar</code>", "foo. bar"),
        ("\x60foo.bar\x60", "foo. bar"),
        ("example@site.test", "example@site. test"),
        ("https://host.test", "https:// host.test"),
        ("1.5", "1 .5"),
        ("1,5", "1, 5"),
    ],
)
def test_internal_literal_spaces_do_not_earn_credit(token, split):
    refs, words, sources = sample(f"see {token} next", f"see {split} next")
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert all(t.correctness == 0 for t in result.labels[1:3])


def address(parts, *, wrapped=False):
    spelling = "".join(parts)
    refs, words, sources = sample("See " + spelling, "See " + " ".join(parts))
    sources[0] = replace(sources[0], text=refs[0].text)
    page = []
    x, y = 0.24, 0.11
    for i, text in enumerate(parts, 1):
        if wrapped and i > 1:
            x, y = 0.12, y + 0.05
        start = x
        for ch in text:
            box = (x, y, x + 0.009, y + 0.035)
            page.append((ch, box, box))
            x += 0.009
        words[i] = replace(words[i], bbox=(start, y, x, y + 0.035))
    return refs, words, sources, page


@pytest.mark.parametrize(
    "parts,wrapped",
    [
        (("(", "https://", "docs.example.org/", ")."), False),
        (("https://", "docs.example.org/", "user-guide/", "index.html"), True),
        (("https://", "docs.", "example.", "org/", "help/", "user/", "index", ".html"), False),
        (("https:", "//example.org/id/20."), True),
        (("user@", "example.org", ";"), False),
        (("(", "user@example.org", ")"), False),
    ],
)
def test_printed_addresses_match_as_one_visible_token(parts, wrapped):
    refs, words, sources, page = address(parts, wrapped=wrapped)
    result = align_words(refs, words, source_regions=sources, geometry_pages={1}, header_glyphs={1: page})
    assert_group(result, words, 1, len(parts) + 1)
    assert result.reference_tokens[1].text == "".join(parts)


@pytest.mark.parametrize("ocr", [True, False])
def test_bare_url_keeps_hyphens_at_verified_line_breaks(ocr):
    parts = ("gov.uk/find-a-", "local-", "company.")
    refs, words, sources, page = address(parts, wrapped=True)
    page = [g for i, g in enumerate(page) if i not in {len(parts[0]) - 1, len(parts[0] + parts[1]) - 1}]
    if ocr:
        sources = None
        words = [replace(word, source_region_id=None) for word in words]
    result = align_words(refs, words, source_regions=sources, geometry_pages={1}, header_glyphs={1: page})
    assert_group(result, words, 1, 4)
    assert result.reference_tokens[1].text == "".join(parts)


@pytest.mark.parametrize("issue", ["same_line", "digit", "slash", "different", "extra", "moved"])
def test_ocr_url_requires_exact_spelling_and_a_verified_wrap(issue):
    left = {"digit": "gov.uk/find-2-", "slash": "gov.uk/find/"}.get(issue, "gov.uk/find-a-")
    refs, words, _, page = address((left, "company."), wrapped=issue != "same_line")
    page.pop(len(left) - 1)
    words = [replace(word, source_region_id=None) for word in words]
    if issue == "different":
        words[1] = replace(words[1], text=left[:-1])
    elif issue == "extra":
        words[2] = replace(words[2], text="company..")
    elif issue == "moved":
        words[2] = replace(words[2], bbox=(0.2, 0.11, 0.31, 0.145))
    result = align_words(refs, words, geometry_pages={1}, header_glyphs={1: page})
    assert all(label.reason != "exact_fragments" for label in result.labels)


def test_address_punctuation_requires_the_same_reference_tokenization():
    refs, words, sources, page = address(("https:", "//example.org/id/20."))
    refs[0] = replace(refs[0], text=refs[0].text + " $+3")
    result = align_words(refs, words, source_regions=sources, geometry_pages={1}, header_glyphs={1: page})
    assert all(label.reason != "exact_fragments" for label in result.labels)


def test_ocr_address_can_lie_over_a_large_alphabetic_watermark():
    refs, words, _, page = address(("https://", "docs.example.org"))
    words = [replace(word, source_region_id=None) for word in words]
    refs[0] = replace(refs[0], bbox=(0.1, 0.1, 0.65, 0.17))
    refs.append(ReferenceRegion("mark", 1, "DRAFT", "other", (0, 0, 1, 1)))
    result = align_words(refs, words, geometry_pages={1}, header_glyphs={1: page})
    assert [lab.reason for lab in result.labels[1:3]] == ["exact_fragments", "exact_fragments"]


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "repeated",
        "duplicate",
        "extra",
        "different",
        "source",
        "other_parent",
        "competitor",
        "space",
        "moved",
    ],
)
def test_unverified_or_changed_addresses_stay_unlinked(issue):
    refs, words, sources, page = address(("(", "user@example.org", ")."))
    if issue == "missing":
        page = []
    elif issue == "repeated":
        page *= 2
    elif issue == "duplicate":
        words.append(replace(words[2], unit_id="copy"))
    elif issue == "extra":
        words[3] = replace(words[3], text=")..")
    elif issue == "different":
        words[2] = replace(words[2], text="user@example.com")
    elif issue == "source":
        sources[0] = replace(sources[0], text="See (userr@example.org).")
    elif issue == "other_parent":
        words[3] = replace(words[3], source_region_id="Madrid")
    elif issue == "competitor":
        refs.append(ReferenceRegion("other", 1, "other", bbox=words[2].bbox))
    elif issue == "space":
        _, ink, font = page[1]
        page[1] = ("u", ink, (font[0] + 0.006, *font[1:]))
    elif issue == "moved":
        words[1] = replace(words[1], bbox=(0.12, 0.2, 0.16, 0.24))
    result = align_words(refs, words, source_regions=sources, geometry_pages={1}, header_glyphs={1: page})
    assert all(label.reason != "exact_fragments" for label in result.labels)


@pytest.mark.parametrize("protect", [False, True])
def test_formula_in_another_cell_does_not_block_a_closing_bracket(protect):
    body = "[4.32, 7.39]"
    value = f"<code>{body}</code>" if protect else body
    table = f"<table><tr><th>$x$</th><th></th><td>{value}</td><td>end</td></tr></table>"
    refs, words, sources = sample(table, "x [4.32, 7.39 ] end", table=True)
    sources[0] = replace(sources[0], text=table.replace("7.39]", "7.39 ]"))
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert all((label.reason == "exact_fragments") == (not protect) for label in result.labels[2:4])


@pytest.mark.parametrize("change", [None, "duplicate", "wrong", "intervening", "other_column", "same_line"])
def test_a_printed_range_can_wrap_at_the_hyphen(change):
    refs, words, sources = sample("Days 1-14", "Days 1- 14")
    first = words[1].bbox
    last = (0.11, 0.18, 0.20, 0.23)
    if change == "other_column":
        last = (0.68, 0.18, 0.77, 0.23)
    elif change == "same_line":
        last = (0.68, 0.11, 0.77, 0.16)
    words[2] = replace(words[2], bbox=last)
    page = [("1-" if change != "wrong" else "2-", first, first), ("14", last, last)]
    if change == "intervening":
        box = (0.50, 0.11, 0.58, 0.16)
        page.insert(1, ("gap", box, box))
    if change == "duplicate":
        words.append(replace(words[1], unit_id="repeat"))
    options = dict(source_regions=sources, geometry_pages={1})
    before = align_words(refs, words, **options)
    assert all(label.correctness == 0 for label in before.labels[1:3])
    result = align_words(refs, words, header_glyphs={1: page}, **options)
    if change:
        assert result == before
    else:
        assert_group(result, words, 1, 3)


@pytest.mark.parametrize("split_cell", [True, False])
def test_a_wrapped_sign_requires_a_single_provider_cell(split_cell):
    table = "<table><tr><td>Cost</td><td>-214.50</td></tr></table>"
    refs, words, sources = sample(table, "Cost - 214.50", table=True)
    sources[0] = replace(sources[0], text=table.replace("-", "-</td><td>" if split_cell else "-<br>"))
    words[2] = replace(words[2], bbox=(0.21, 0.18, 0.30, 0.23))
    page = [(wd.text, wd.bbox, wd.bbox) for wd in words[1:3]]
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources, header_glyphs={1: page})
    if split_cell:
        assert all(label.correctness == 0 for label in result.labels[1:3])
    else:
        assert_group(result, words, 1, 3)


def test_repeated_printed_wraps_keep_their_own_reference_indices():
    refs, words, sources = sample("each name/axis each name/axis", "each name/ axis each name/ axis")
    for i, (x, y) in enumerate(
        ((0.11, 0.11), (0.2, 0.11), (0.2, 0.18), (0.4, 0.11), (0.5, 0.11), (0.5, 0.18))
    ):
        words[i] = replace(words[i], bbox=(x, y, x + 0.075, y + 0.05))
    page = [(wd.text, wd.bbox, wd.bbox) for wd in words[:6]]
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources, header_glyphs={1: page})
    assert all(lab.correctness == 1 for lab in result.labels)
    assert [lab.tokens[0].reference_token_index for lab in result.labels[:6]] == [0, 1, 1, 2, 3, 3]
    assert [result.reference_tokens[k].continuation_unit_ids for k in (1, 3)] == [("n2",), ("n5",)]


@pytest.mark.parametrize("native", ["see ( Eastman next", "see ( Eastman ) next"])
def test_restoring_native_order_limits_nonadjacent_fragments_to_one_wrap(native):
    refs, words, sources = sample("see (Eastman next" if ")" not in native else "see (Eastman) next", native)
    result = align_words(refs, words, source_regions=sources, geometry_pages={1})
    assert_group(result, words, 1, len(native.split()) - 1)
    words[2], words[3] = words[3], words[2]
    restored = table_order.restore(result, words)
    if ")" in native:
        assert restored is None
    else:
        assert restored.reference_tokens[1].wrapped_text == "(Eastman"
        assert [label.unit_id for label in restored.labels] == [word.unit_id for word in words]
        assert restored.accounting == result.accounting


@pytest.mark.parametrize("change", ["substring", "conflicting_text", "no_parent", "wide_duplicate"])
def test_printed_break_rejects_unproven_source_or_competing_ink(change):
    refs, words, sources = sample("Days 1-14", "Days 1- 14")
    words[2] = replace(words[2], bbox=(0.11, 0.18, 0.20, 0.23))
    page = [(word.text, word.bbox, word.bbox) for word in words[1:3]]
    if change == "substring":
        sources[0] = replace(sources[0], text="Days 1-140")
    elif change == "conflicting_text":
        sources[0] = replace(sources[0], text="Days 1- wrong 14 then 31-14")
    elif change == "no_parent":
        words[:3] = [replace(word, source_region_id=None) for word in words[:3]]
        sources.pop(0)
    else:
        words.append(replace(words[1], unit_id="repeat", text="Days 1-", bbox=(0.11, 0.11, 0.56, 0.16)))
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources, header_glyphs={1: page})
    assert all(label.correctness == 0 for label in result.labels[1:3])


@pytest.mark.parametrize("has_parent", [True, False])
def test_a_printed_url_can_be_a_whole_link_label_or_have_two_unassigned_anchors(has_parent):
    refs, words, sources = sample("see https://example.org/page now", "see https://example.org/ page now")
    words[2] = replace(words[2], bbox=(0.11, 0.18, 0.20, 0.23))
    words[3] = replace(words[3], bbox=(0.21, 0.18, 0.30, 0.23))
    if has_parent:
        sources[0] = replace(sources[0], text="see [https://example.org/page]() now")
    else:
        words[:4] = [replace(word, source_region_id=None) for word in words[:4]]
        sources.pop(0)
    page = [(word.text, word.bbox, word.bbox) for word in words[1:3]]
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources, header_glyphs={1: page})
    assert_group(result, words, 1, 3)
