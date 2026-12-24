from dataclasses import replace

import pytest

from carp import word_alignment, word_boundaries
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, TokenAlignment
from carp.word_joins import align_words


def sample():
    text = "Little birds sing sweetly in the trees."
    refs = [ReferenceRegion("r", 1, text, "caption", (0.1, 0.2, 0.38, 0.239))]
    sources = [SourceRegion("s", 1, (0.1, 0.2, 0.38, 0.232), text.replace("trees", "reeds"))]
    words = []
    for i, t in enumerate(sources[0].text.split()):
        x = 0.105 + (i if i < 3 else i - 3) * 0.06
        y = 0.202 if i < 3 else 0.225 if i == 4 else 0.222
        words.append(NativeWord(f"w{i}", 1, t, (x, y, x + 0.055, y + 0.016)))
    for i, name in enumerate(("Spring", "Summer", "Winter", "Autumn", "Seasons")):
        box = (0.4, 0.3 + 0.1 * i, 0.6, 0.35 + 0.1 * i)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
        sources.append(SourceRegion(name, 1, box, name))
    return refs, words, sources


def test_anchored_middle_recovers_only_the_exact_missing_word():
    refs, words, sources = sample()
    options = dict(geometry_pages={1}, source_regions=sources)
    before = word_alignment.align_words(refs, words, **options)
    after = align_words(refs, words, **options)
    assert before.trusted_pages == (1,)
    assert before.labels[4].tokens[0].operation == "insert"
    assert before.omissions == (before.reference_tokens[4],)
    assert after.omissions == ()
    assert after.reference_tokens[4] == replace(
        before.omissions[0], unit_id=words[4].unit_id, operation="equal", predicted_token_index=0
    )
    assert after.labels[4].tokens == (TokenAlignment(0, "in", "equal", "r", 1, 4, "in"),)
    assert after.labels[4].correctness == 1
    assert after.source_assignments == before.source_assignments
    assert after.source_assignments[4].source_region_index is None
    assert after.labels[6].correctness == 0
    assert before.labels[:4] + before.labels[5:] == after.labels[:4] + after.labels[5:]
    for key, delta in {
        "reference_delete": -1,
        "prediction_insert": -1,
        "reference_equal": 1,
        "prediction_equal": 1,
        "correct_units": 1,
        "incorrect_units": -1,
    }.items():
        assert after.accounting[key] == before.accounting[key] + delta


@pytest.mark.parametrize(
    "issue",
    [
        "untrusted",
        "uncertain",
        "alternatives",
        "competing_reference",
        "competing_source",
        "wrong_word",
        "wrong_source",
        "repeated_source",
        "fragment",
        "ambiguous_parent",
        "different_parent",
        "row",
        "no_parent_overlap",
        "no_geometry",
        "table",
    ],
)
def test_clipped_middle_requires_exact_text_and_unambiguous_geometry(issue):
    refs, words, sources = sample()
    before = word_alignment.align_words(refs, words, geometry_pages={1}, source_regions=sources)
    if issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "alternatives":
        refs[0] = replace(refs[0], alternatives=("Different reading",))
    elif issue == "competing_reference":
        refs.append(ReferenceRegion("r2", 1, "outside", bbox=words[4].bbox))
    elif issue == "competing_source":
        sources.append(SourceRegion("s2", 1, (0.16, 0.233, 0.22, 0.263), "outside"))
    elif issue == "wrong_word":
        words[4] = replace(words[4], text="on")
    elif issue == "wrong_source":
        sources[0] = replace(sources[0], text=sources[0].text.replace(" in ", " on "))
    elif issue == "repeated_source":
        sources[0] = replace(sources[0], text=sources[0].text + " sweetly in the")
    elif issue == "fragment":
        words[4] = replace(words[4], text="in.")
    elif issue in ("ambiguous_parent", "different_parent"):
        parents = list(before.source_assignments)
        parents[5] = (
            replace(parents[5], tied_candidates=2)
            if issue == "ambiguous_parent"
            else replace(parents[5], source_region_index=1)
        )
        before = replace(before, source_assignments=tuple(parents))
    elif issue == "row":
        words[4] = replace(words[4], bbox=(0.165, 0.19, 0.22, 0.206))
    elif issue == "no_parent_overlap":
        sources[0] = replace(sources[0], bbox=(0.1, 0.2, 0.38, 0.225))
    elif issue == "no_geometry":
        words[4] = replace(words[4], bbox=None)
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    pages = set() if issue == "untrusted" else {1}
    assert word_boundaries.recover(before, refs, words, sources, pages) == before
