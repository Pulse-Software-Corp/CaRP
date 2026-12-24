from dataclasses import replace

import pytest

from carp import word_alignment, word_joins
from carp.word_alignment import NativeWord, ReferenceRegion, TokenAlignment
from carp.word_boundaries import link_partial_compounds


def sample(text="North"):
    refs = [ReferenceRegion("r", 1, "North—South.", "paragraph", (0.23, 0.714, 0.315, 0.735))]
    words = [NativeWord("w", 1, text, (0.231, 0.713, 0.308, 0.740))]
    for i, name in enumerate(("Spring", "Summer", "Winter", "Autumn", "Seasons")):
        box = (0.3, 0.1 + 0.1 * i, 0.5, 0.15 + 0.1 * i)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words


@pytest.mark.parametrize("text", ["North", "South"])
def test_compound_is_one_reciprocal_substitution(text):
    refs, words = sample(text)
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    assert before.trusted_pages == (1,)
    assert before.labels[0].tokens == (TokenAlignment(0, text, "insert"),)
    assert before.omissions == (before.reference_tokens[0],)
    after = word_joins.align_words(refs, words, geometry_pages={1})
    assert after.labels[0] == replace(
        before.labels[0],
        status="predicted",
        reference_ids=("r",),
        tokens=(TokenAlignment(0, text, "replace", "r", 1, 0, "North-South."),),
    )
    assert after.reference_tokens[0] == replace(
        before.omissions[0], operation="replace", unit_id="w", predicted_token_index=0
    )
    assert after.labels[1:] == before.labels[1:]
    assert after.reference_tokens[1:] == before.reference_tokens[1:]
    assert after.accounting == dict(
        before.accounting, prediction_insert=0, prediction_replace=1, reference_delete=0, reference_replace=1
    )
    assert after.labels[0].correctness == 0
    assert link_partial_compounds(after, refs, words, {1}) == after


@pytest.mark.parametrize(
    "issue",
    [
        "untrusted",
        "uncertain",
        "alternative",
        "competing",
        "second_word",
        "partial_box",
        "missing_box",
        "wrong_case",
        "short",
        "substring",
        "table",
        "literal",
        "extra_token",
        "another_page",
    ],
)
def test_partial_compound_needs_one_unambiguous_word_and_reference(issue):
    refs, words = sample({"wrong_case": "north", "substring": "Nort", "short": "No"}.get(issue, "North"))
    if issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    if issue == "alternative":
        refs[0] = replace(refs[0], alternatives=("East-West.",))
    if issue == "competing":
        refs.append(replace(refs[0], region_id="r2", text="North-West."))
    if issue == "second_word":
        words.append(replace(words[0], unit_id="w2", text="West", bbox=(0.27, 0.715, 0.31, 0.734)))
    if issue == "partial_box":
        words[0] = replace(words[0], bbox=(0.23, 0.714, 0.27, 0.735))
    if issue == "missing_box":
        words[0] = replace(words[0], bbox=None)
    if issue == "short":
        refs[0] = replace(refs[0], text="No-South.")
    if issue == "table":
        refs[0] = replace(refs[0], category="Table")
    if issue == "literal":
        refs[0] = replace(refs[0], text="<code>North-South.</code>")
    if issue == "extra_token":
        refs[0] = replace(refs[0], text="North-South. Heading")
    if issue == "another_page":
        words[0] = replace(words[0], page=2)
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    pages = set() if issue == "untrusted" else {1}
    assert link_partial_compounds(before, refs, words, pages) == before
