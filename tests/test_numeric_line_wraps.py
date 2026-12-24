from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_joins, word_wraps


def sample(left="234–", right="5678.", *, final=True):
    tokens = ["(123)" if final else "pages", left, right]
    if not final:
        tokens.append("below")
    text = " ".join([tokens[0], left + right, *tokens[3:]])
    bounds = (0.1, 0.1, 0.8, 0.3)
    regions = [w.ReferenceRegion("r", 1, text, "paragraph", bounds)]
    sources = [w.SourceRegion("s", 1, bounds, text)]
    boxes = [
        (0.47, 0.11, 0.59, 0.17),
        (0.61, 0.11, 0.77, 0.17),
        (0.11, 0.19, 0.24, 0.25),
        (0.26, 0.19, 0.39, 0.25),
    ]
    words, page = [], []
    for i, token in enumerate(tokens):
        words.append(w.NativeWord(str(i), 1, token, boxes[i]))
        x, y, limit, bottom = boxes[i]
        step = (limit - x) / len(token)
        for k, char in enumerate(token):
            box = (x + k * step, y, x + (k + 1) * step, bottom)
            page.append((char, box, box))
    for i, text in enumerate(("Spring", "Summer", "Autumn", "Winter")):
        box = (0.2, 0.4 + i * 0.1, 0.4, 0.45 + i * 0.1)
        regions.append(w.ReferenceRegion(text, 1, text, bbox=box))
        words.append(w.NativeWord(text, 1, text, box))
    return regions, words, sources, page


@pytest.mark.parametrize(
    "left,right,final,target",
    [("234–", "5678.", True, "234-5678"), ("12345–", "46", False, "12345-46"), ("20-", "30", False, "20-30")],
)
def test_exact_numeric_wrap_credits_both_records_with_one_reference(left, right, final, target):
    regions, words, sources, page = sample(left, right, final=final)
    options = dict(source_regions=sources, geometry_pages={1})
    before = w.align_words(regions, words, **options)
    assert [a.correctness for a in before.labels[1:3]] == [0, 0]
    result = word_joins.align_words(regions, words, header_glyphs={1: page}, **options)
    assert result.source_assignments == before.source_assignments
    assert result.labels[:1] + result.labels[3:] == before.labels[:1] + before.labels[3:]
    ref = result.reference_tokens[1]
    assert ref.operation == "equal" and ref.wrapped_text == ref.text == target
    assert (ref.unit_id, ref.continuation_unit_ids) == ("1", ("2",))
    for lab in result.labels[1:3]:
        assert lab.reason == "exact_line_wrap" and lab.correctness == 1
        assert lab.tokens == (w.TokenAlignment(0, lab.tokens[0].text, "equal", "r", 1, 1, target),)
    assert "".join(a.tokens[0].text for a in result.labels[1:3]) == target
    counts = result.accounting
    assert counts["correct_units"] == counts["prediction_equal"] == len(words)
    assert counts["reference_equal"] == len(result.reference_tokens)
    assert counts["prediction_insert"] == counts["prediction_replace"] == counts["reference_replace"] == 0
    assert word_wraps.recover(result, regions, words, {1}, {1: page}, source_regions=sources) == result


@pytest.mark.parametrize(
    "issue",
    [
        "no_pdf",
        "same_line",
        "printed_same_line",
        "wrong_digit",
        "no_period",
        "missing_dash",
        "competing",
        "no_parent",
        "parent_space",
        "untrusted",
        "equation",
        "literal",
        "alternate",
    ],
)
def test_number_requires_both_transcripts_and_an_unambiguous_line_break(issue):
    regions, words, sources, page = sample()
    if issue == "no_pdf":
        page.clear()
    elif issue == "same_line":
        words[2] = replace(words[2], bbox=(0.11, 0.11, 0.24, 0.17))
    elif issue == "printed_same_line":
        page = [(char, box, (box[0], 0.11, box[2], 0.17)) for char, box, _ in page]
    elif issue == "wrong_digit":
        words[2] = replace(words[2], text="5679.")
    elif issue == "no_period":
        words[2] = replace(words[2], text="5678")
    elif issue == "missing_dash":
        words[1] = replace(words[1], text="234")
    elif issue == "competing":
        regions.append(replace(regions[0], region_id="other"))
    elif issue == "no_parent":
        sources = []
    elif issue == "parent_space":
        sources[0] = replace(sources[0], text="(123) 234– 5678.")
    elif issue == "equation":
        sources[0] = replace(sources[0], text="(123) 234–5678. = 0")
    elif issue == "literal":
        regions[0] = replace(regions[0], category="formula")
    elif issue == "alternate":
        regions[0] = replace(regions[0], alternatives=("(123) 234–5679.",))
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    pages = set() if issue == "untrusted" else {1}
    assert word_wraps.recover(before, regions, words, pages, {1: page}, source_regions=sources) == before


@pytest.mark.parametrize(
    "left,right", [("23", "45"), ("23−", "45"), ("23—", "45"), ("2-", "3"), ("23-", ".4")]
)
def test_no_digit_concatenation_or_general_math_recovery(left, right):
    regions, words, sources, page = sample(left, right, final=False)
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert word_wraps.recover(before, regions, words, {1}, {1: page}, source_regions=sources) == before


@pytest.mark.parametrize(
    "left,right,final,anchor",
    [("234–", "5678.", True, "(123)"), ("234–", "567.", True, "28,"), ("12345—", "46", False, "pages")],
)
def test_word_only_number_has_two_anchors_and_two_printed_pieces(left, right, final, anchor):
    regions, words, _, page = sample(left[:-1] + "–", right, final=final)
    words[1] = replace(words[1], text=left)
    if final:
        words[0] = replace(words[0], text=anchor)
        regions[0] = replace(regions[0], text=f"See {anchor} {left[:-1]}–{right}")
        words.insert(0, w.NativeWord("start", 1, "See", (0.32, 0.11, 0.45, 0.17)))
        prefix = []
        for word in words[:2]:
            x, y, limit, bottom = word.bbox
            step = (limit - x) / len(word.text)
            for k, char in enumerate(word.text):
                box = (x + k * step, y, x + (k + 1) * step, bottom)
                prefix.append((char, box, box))
        page[: len("(123)")] = prefix
    options = dict(geometry_pages={1}, source_regions=[])
    before = w.align_words(regions, words, **options)
    result = word_joins.align_words(regions, words, header_glyphs={1: page}, **options)
    i = 2 if final else 1
    assert [lab.correctness for lab in before.labels[i : i + 2]] == [0, 0]
    assert result.source_assignments == before.source_assignments
    assert result.labels[:i] + result.labels[i + 2 :] == before.labels[:i] + before.labels[i + 2 :]
    ref = result.reference_tokens[i]
    assert ref.text == ref.wrapped_text == left[:-1] + "-" + right.rstrip(".")
    assert (ref.unit_id, ref.continuation_unit_ids) == ("1", ("2",))
    for lab in result.labels[i : i + 2]:
        assert lab.correctness == 1 and lab.reason == "exact_line_wrap"
        assert lab.tokens[0].reference_text == ref.text
    assert result.accounting["correct_units"] == len(words)
    assert word_wraps.recover(result, regions, words, {1}, {1: page}, source_regions=[]) == result


@pytest.mark.parametrize(
    "issue",
    [
        "no_pdf",
        "wrong_pdf_mark",
        "minus",
        "slash",
        "wrong_digit",
        "wrong_punctuation",
        "weak_box",
        "same_line",
        "missing_anchor",
        "parent_conflict",
        "equation",
        "alternate",
        "competing",
    ],
)
def test_word_only_numbers_require_exact_evidence(issue):
    regions, words, sources, page = sample("120–", "132,", final=False)
    if issue == "no_pdf":
        page.clear()
    elif issue == "wrong_pdf_mark":
        page = [("−" if c == "–" else c, ink, font) for c, ink, font in page]
    elif issue == "minus":
        words[1] = replace(words[1], text="120−")
    elif issue == "slash":
        words[1] = replace(words[1], text="120/")
    elif issue == "wrong_digit":
        words[2] = replace(words[2], text="133,")
    elif issue == "wrong_punctuation":
        words[2] = replace(words[2], text="132.")
    elif issue == "weak_box":
        words[1] = replace(words[1], bbox=(0.61, 0.11, 0.64, 0.17))
    elif issue == "same_line":
        words[2] = replace(words[2], bbox=(0.11, 0.11, 0.24, 0.17))
    elif issue == "missing_anchor":
        words[3] = replace(words[3], text="above")
    elif issue == "parent_conflict":
        sources[0] = replace(sources[0], text="pages 120– 132, below")
    elif issue == "equation":
        regions[0] = replace(regions[0], text="pages 120–132, below = 12")
    elif issue == "alternate":
        regions[0] = replace(regions[0], alternatives=("pages 120–133, below",))
    elif issue == "competing":
        regions.append(replace(regions[0], region_id="other"))
    if issue != "parent_conflict":
        sources = []
    before = w.align_words(regions, words, geometry_pages={1}, source_regions=sources)
    assert word_wraps.recover(before, regions, words, {1}, {1: page}, source_regions=sources) == before
