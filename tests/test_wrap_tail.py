from dataclasses import replace

import pytest

from carp import reference_wraps, word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, TokenAlignment


def clipped(extra_line=False):
    lines = [["Read", "the", "docu-"], ["mentation", "before", "starting."]]
    if extra_line:
        lines[0][:2] = ["current", "public"]
        lines.insert(0, ["Be", "sure", "to", "read", "the"])
    text = " ".join(t for row in lines for t in row).replace("docu- mentation", "documentation")
    regions = [ReferenceRegion("r", 1, text, "paragraph", (0.1, 0.1, 0.73, 0.18))]
    sources = [SourceRegion("s", 1, (0.1, 0.1, 0.9, 0.4), text)]
    words = []
    for line, row in enumerate(lines):
        for col, word in enumerate(row):
            w = 0.8 / len(row)
            x = 0.1 + col * w
            y = 0.1 + line * 0.1
            words.append(NativeWord(str(len(words)), 1, word, (x, y, x + w - 0.01, y + 0.08), "s"))
    base = word_alignment.align_words(regions, words, source_regions=sources, geometry_pages=[])
    start = 5 if extra_line else 2
    labels = list(base.labels)
    targets = list(base.reference_tokens)
    for i in range(start, len(labels)):
        labels[i] = replace(
            labels[i],
            reason="token_edit_error",
            correctness=0,
            matched_tokens=0,
            incorrect_tokens=1,
            reference_ids=(),
            tokens=(TokenAlignment(0, words[i].text, "insert"),),
        )
    for i in range(start, len(targets)):
        targets[i] = replace(targets[i], operation="delete", unit_id=None, predicted_token_index=None)
    counts = dict(base.accounting)
    counts.update(
        correct_units=start,
        incorrect_units=len(words) - start,
        prediction_equal=start,
        reference_equal=start,
        prediction_insert=len(words) - start,
        reference_delete=len(targets) - start,
        prediction_replace=0,
        reference_replace=0,
    )
    result = replace(base, labels=tuple(labels), reference_tokens=tuple(targets), accounting=counts)
    return result, regions, words, sources


@pytest.mark.parametrize("extra_line", [True, False])
def test_two_anchors_can_restore_a_complete_omitted_suffix(extra_line):
    before, regions, words, sources = clipped(extra_line)
    after = reference_wraps.recover(before, regions, words, sources)
    assert after.labels[:2] == before.labels[:2]
    assert after.source_assignments == before.source_assignments
    assert after.accounting["correct_units"] == after.accounting["prediction_equal"] == len(words)
    assert after.accounting["reference_equal"] == len(words) - 1
    assert after.accounting["reference_delete"] == after.accounting["prediction_insert"] == 0
    link = after.reference_tokens[-3]
    assert link.unit_id == words[-4].unit_id and link.continuation_unit_ids == (words[-3].unit_id,)
    assert link.wrapped_text == "documentation"
    assert all(label.reason == "exact_line_wrap" for label in after.labels[-4:-2])
    assert all(label.tokens[0].reference_text == "documentation" for label in after.labels[-4:-2])
    assert after.reference_tokens[-1].unit_id == words[-1].unit_id


@pytest.mark.parametrize(
    "issue",
    ["source", "native", "same_line", "outside", "competing", "earlier_link", "alternate", "without_wrap"],
)
def test_independent_text_and_layout_evidence_are_both_required(issue):
    before, regions, words, sources = clipped()
    if issue == "source":
        sources[0] = replace(sources[0], text=sources[0].text.replace("starting", "starring"))
    elif issue == "native":
        tokens = (TokenAlignment(0, "starring.", "insert"),)
        words[-1] = replace(words[-1], text="starring.")
        before = replace(before, labels=(*before.labels[:-1], replace(before.labels[-1], tokens=tokens)))
    elif issue == "same_line":
        words[-3] = replace(words[-3], bbox=(0.1, 0.1, 0.34, 0.18))
    elif issue == "outside":
        words[-1] = replace(words[-1], bbox=(0.65, 0.5, 0.89, 0.58))
    elif issue == "competing":
        assignments = list(before.source_assignments)
        assignments[-1] = replace(assignments[-1], tied_candidates=2)
        before = replace(before, source_assignments=tuple(assignments))
    elif issue == "earlier_link":
        last = replace(
            before.reference_tokens[-1], unit_id=words[-1].unit_id, operation="equal", predicted_token_index=0
        )
        before = replace(before, reference_tokens=(*before.reference_tokens[:-1], last))
    elif issue == "alternate":
        regions[0] = replace(regions[0], alternatives=("Read the new documentation",))
    elif issue == "without_wrap":
        words[2] = replace(words[2], text="documentation")
        words.pop(3)
        updated = replace(before.labels[2], tokens=(TokenAlignment(0, "documentation", "insert"),))
        before = replace(
            before,
            labels=(*before.labels[:2], updated, *before.labels[4:]),
            source_assignments=(*before.source_assignments[:3], *before.source_assignments[4:]),
        )
    assert reference_wraps.recover(before, regions, words, sources) == before
