from dataclasses import replace

import pytest

from carp import word_alignment, word_boundaries
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, TokenAlignment
from carp.word_joins import align_words


def sample(leading=True, gap=False):
    if leading:
        text = "A. Turner print LONDON."
        intervals = [(0.01, 0.018), (0.02, 0.045), (0.047, 0.069), (0.071, 0.108)]
        box = (0.019 if gap else 0.017, 0.9, 0.127, 0.916)
    else:
        text = "Printed by Turner A."
        intervals = [(0.01, 0.05), (0.052, 0.064), (0.066, 0.097), (0.099, 0.108)]
        box = (0.01, 0.9, 0.098 if gap else 0.1, 0.916)
    refs = [ReferenceRegion("r", 1, f"*{text}*", "caption", box)]
    sources = [SourceRegion("s", 1, (0.01, 0.899, 0.109, 0.917), text)]
    words = [
        NativeWord(f"w{i}", 1, token, (left, 0.902, right, 0.914), "s")
        for i, (token, (left, right)) in enumerate(zip(text.split(), intervals, strict=True))
    ]
    if leading:
        refs.append(ReferenceRegion("art", 1, "", "Figure", (0.03, 0.7, 0.965, 0.93)))
    for i, name in enumerate(("Spring", "Summer", "Winter", "Autumn", "Seasons")):
        box = (0.3, 0.1 + 0.1 * i, 0.5, 0.15 + 0.1 * i)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words, sources


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("gap", [True, False])
def test_one_native_edge_and_one_omission_have_reciprocal_ownership(leading, gap):
    refs, words, sources = sample(leading, gap)
    options = dict(geometry_pages={1}, source_regions=sources)
    before = word_alignment.align_words(refs, words, **options)
    after = align_words(refs, words, **options)
    i = 0 if leading else 3
    assert before.trusted_pages == (1,)
    assert before.labels[i].tokens[0].operation == "insert"
    assert before.omissions == (before.reference_tokens[i],)
    assert after.labels[i].tokens == (TokenAlignment(0, "A.", "equal", "r", 1, i, "A."),)
    assert after.reference_tokens[i] == replace(
        before.omissions[0], unit_id=words[i].unit_id, operation="equal", predicted_token_index=0
    )
    assert after.labels[:i] + after.labels[i + 1 :] == before.labels[:i] + before.labels[i + 1 :]
    assert after.source_assignments == before.source_assignments
    assert not after.omissions
    counts = after.accounting
    assert counts["correct_units"] == counts["prediction_equal"] == counts["reference_equal"] == len(words)
    assert counts["incorrect_units"] == counts["prediction_insert"] == counts["reference_delete"] == 0
    assert word_boundaries.recover(after, refs, words, sources, {1}) == after


@pytest.mark.parametrize(
    "issue",
    [
        "untrusted",
        "uncertain",
        "alternative",
        "competing",
        "distant",
        "different_line",
        "wrong_case",
        "source_mismatch",
        "source_clipped",
        "different_parent",
        "missing_box",
        "other_error",
        "duplicate",
        "missing_source",
        "markup",
    ],
)
def test_edge_needs_an_exact_parent_and_an_uncontested_position(issue):
    refs, words, sources = sample()
    if issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    if issue == "alternative":
        refs[0] = replace(refs[0], alternatives=("B. Turner print LONDON.",))
    if issue == "competing":
        refs.append(ReferenceRegion("r2", 1, "B.", "text", words[0].bbox))
    if issue == "distant":
        words[0] = replace(words[0], bbox=(0.001, 0.902, 0.006, 0.914))
        sources[0] = replace(sources[0], bbox=(0.0, 0.899, 0.109, 0.917))
    if issue == "different_line":
        words[0] = replace(words[0], bbox=(0.01, 0.89, 0.018, 0.902))
        sources[0] = replace(sources[0], bbox=(0.01, 0.89, 0.109, 0.917))
    if issue == "wrong_case":
        words[0] = replace(words[0], text="a.")
    if issue == "source_mismatch":
        sources[0] = replace(sources[0], text="Turner print LONDON.")
    if issue == "source_clipped":
        sources[0] = replace(sources[0], bbox=refs[0].bbox)
    if issue == "different_parent":
        sources.append(SourceRegion("other", 1, words[0].bbox, "A."))
        words[0] = replace(words[0], source_region_id="other")
    if issue == "missing_box":
        words[0] = replace(words[0], bbox=None)
    if issue == "other_error":
        words[3] = replace(words[3], text="LONDIN.")
    if issue == "duplicate":
        words.insert(0, replace(words[0], unit_id="extra"))
    if issue == "missing_source":
        sources[0] = replace(sources[0], text=None)
    if issue == "markup":
        sources[0] = replace(sources[0], text="<code>A. Turner print LONDON.</code>")
    options = dict(geometry_pages={1}, source_regions=sources)
    before = word_alignment.align_words(refs, words, **options)
    pages = set() if issue == "untrusted" else {1}
    assert word_boundaries.recover(before, refs, words, sources, pages) == before
