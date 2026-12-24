from dataclasses import replace

import pytest

from carp import word_joins, word_region_edges
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words


@pytest.fixture
def example():
    regions = [
        ReferenceRegion("body", 1, "The old rules of play A", "paragraph", (0.055, 0.105, 0.93, 0.126)),
        ReferenceRegion("sign", 1, "LANDER SIGNED.", "signature", (0.887, 0.117, 0.946, 0.125)),
    ]
    sources = [
        SourceRegion("b", 1, (0.055, 0.08, 0.886, 0.126), "The old rules of play."),
        SourceRegion("s", 1, (0.9, 0.113, 0.947, 0.125), "LANDER SIGNED."),
    ]
    words = [
        NativeWord(f"w{i}", 1, t, (0.05 + i * 0.167, 0.104, 0.214 + i * 0.167, 0.124), "b")
        for i, t in enumerate(sources[0].text.split())
    ]
    words += [
        NativeWord("name", 1, "LANDER", (0.9, 0.114, 0.928, 0.124), "s"),
        NativeWord("last", 1, "SIGNED.", (0.929, 0.114, 0.946, 0.124), "s"),
    ]
    for i, text in enumerate(("First separate paragraph", "Another unique line")):
        box = (0.05, 0.3 + i * 0.1, 0.85, 0.36 + i * 0.1)
        regions.append(ReferenceRegion(f"r{i}", 1, text, bbox=box))
        sources.append(SourceRegion(f"p{i}", 1, box, text))
        words.extend(
            NativeWord(
                f"n{i}-{k}", 1, s, (0.05 + k * 0.1, 0.3 + i * 0.1, 0.14 + k * 0.1, 0.35 + i * 0.1), f"p{i}"
            )
            for k, s in enumerate(text.split())
        )
    base = align_words(regions, words, source_regions=sources, geometry_pages={1})
    assert base.labels[5].reason == "partial_native_token_alignment"
    assert base.labels[5].reference_ids == ("body", "sign")
    return base, regions, words, sources


def test_exact_signature_releases_omitted_paragraph_letter(example):
    base, regions, words, sources = example
    result = word_joins.align_words(regions, words, source_regions=sources, geometry_pages={1})
    assert result.source_assignments == base.source_assignments
    assert result.labels[:5] + result.labels[6:] == base.labels[:5] + base.labels[6:]
    label = result.labels[5]
    assert (label.unit_id, label.correctness, label.reference_ids) == ("name", 1, ("sign",))
    assert label.tokens[0].operation == "equal"
    assert result.omissions == (
        replace(base.reference_tokens[5], operation="delete", unit_id=None, predicted_token_index=None),
    )
    assert result.reference_tokens[6] == replace(base.reference_tokens[6], operation="equal")
    assert result.accounting == dict(
        base.accounting,
        correct_units=12,
        incorrect_units=1,
        reference_equal=12,
        reference_replace=1,
        reference_delete=1,
        prediction_equal=12,
        prediction_replace=1,
    )
    assert word_region_edges.recover(result, regions, words, sources, {1}) == result


@pytest.mark.parametrize(
    "case",
    [
        "untrusted",
        "no_parent",
        "text",
        "misspelling",
        "uncertain",
        "disjoint",
        "rival",
        "partial",
        "different_type",
    ],
)
def test_requires_complete_independent_signature(example, case):
    base, regions, words, sources = example
    pages = {1}
    match case:
        case "untrusted":
            pages.clear()
        case "no_parent":
            sources = None
        case "text":
            sources[1] = replace(sources[1], text="A LANDER SIGNED.")
        case "misspelling":
            words[5] = replace(words[5], text="IANDER")
        case "uncertain":
            regions[1] = replace(regions[1], uncertain=True)
        case "disjoint":
            words[5] = replace(words[5], bbox=(0.4, 0.11, 0.45, 0.125))
        case "rival":
            sources.append(replace(sources[1], region_id="rival"))
        case "partial":
            words[6] = replace(words[6], text="SIGN")
        case "different_type":
            regions[1] = replace(regions[1], category="paragraph")
    assert word_region_edges.recover(base, regions, words, sources, pages) == base
