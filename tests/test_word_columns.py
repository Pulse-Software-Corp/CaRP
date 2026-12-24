from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_columns
from carp.word_joins import align_words


def sample():
    regions, words, sources = [], [], []

    def part(text, x, y, key, parent):
        parts = text.split()
        for i, token in enumerate(parts):
            left = x + 0.032 * i
            words.append(w.NativeWord(str(len(words)), 1, token, (left, y, left + 0.030, y + 0.025), parent))
        regions.append(w.ReferenceRegion(key, 1, text, bbox=(x - 0.001, y - 0.002, left + 0.031, y + 0.027)))

    part("Enjoy these simple rules", 0.1, 0.1, "title", "left")
    part("Each player must choose a color before the race starts", 0.1, 0.13, "body", "left")
    part("then we roll", 0.46, 0.1, "header", "right")
    part("the wooden dice for speed then", 0.556, 0.1, "ending", "right")
    part("others may then roll again to win medals for speed.", 0.46, 0.13, "tail", "right")
    regions.pop()
    regions[1] = replace(
        regions[1],
        text=regions[1].text + " others can then roll again to win medals for speed now",
        bbox=(0.09, 0.128, 0.85, 0.157),
    )
    regions.append(regions.pop(1))
    for name, x, x2 in (("left", 0.09, 0.43), ("right", 0.45, 0.86)):
        sources.append(w.SourceRegion(name, 1, bbox=(x, 0.09, x2, 0.16)))
    for j, name in enumerate(("Monday", "Wednesday", "Friday", "Sunday")):
        part(name, 0.1, 0.4 + j * 0.08, name, name)
        sources.append(w.SourceRegion(name, 1, bbox=regions[-1].bbox))
    return regions, words, sources


def test_exact_upper_regions_and_unfinished_lower_line():
    regions, words, sources = sample()
    before = w.align_words(regions, words, source_regions=sources, geometry_pages={1})
    after = align_words(regions, words, source_regions=sources, geometry_pages={1})
    assert before.labels[16].reference_ids == ("body",) and before.labels[16].correctness == 1
    owners = ["header"] * 3 + ["ending"] * 6 + ["body"] * 10
    assert [a.reference_ids[0] for a in after.labels[14:33]] == owners
    assert [t.text for t in after.omissions] == ["now"]
    assert [i for i, label in enumerate(after.labels) if label.correctness == 0] == [24, 32]
    assert after.labels[32].tokens[0].reference_text == "speed"
    assert before.selected_readings == after.selected_readings
    assert before.source_assignments == after.source_assignments
    assert all(
        a.unit_id == b.unit_id and b.correctness >= a.correctness
        for a, b in zip(before.labels, after.labels, strict=True)
    )
    assert len({t.unit_id for t in after.reference_tokens if t.unit_id}) == len(words)
    counts = after.accounting
    assert (
        counts["correct_units"] == counts["reference_equal"] == counts["prediction_equal"] == len(words) - 2
    )
    assert counts["prediction_replace"] == counts["reference_replace"] == counts["incorrect_units"] == 2
    assert counts["prediction_insert"] == 0 and counts["reference_delete"] == 1


@pytest.mark.parametrize(
    "issue",
    [
        "rival",
        "uncertain",
        "incomplete",
        "wrong_header",
        "lost_credit",
        "merged_rows",
        "external_claim",
        "untrusted",
    ],
)
def test_unresolved_columns_preserve_every_assignment(issue):
    regions, words, sources = sample()
    before = w.align_words(regions, words, source_regions=sources, geometry_pages={1})
    labels, refs, counts = list(before.labels), list(before.reference_tokens), Counter(before.accounting)
    if issue == "rival":
        regions.append(replace(regions[1], region_id="extra"))
    elif issue == "uncertain":
        regions[1] = replace(regions[1], uncertain=True)
    elif issue == "incomplete":
        words[15] = replace(words[15], bbox=None)
    elif issue == "wrong_header":
        labels[16] = replace(labels[16], tokens=(replace(labels[16].tokens[0], text="wrong"),))
    elif issue == "lost_credit":
        labels[32] = replace(labels[32], correctness=1)
    elif issue == "merged_rows":
        words[23] = replace(words[23], bbox=words[14].bbox)
    elif issue == "external_claim":
        refs[4] = replace(refs[4], unit_id=words[0].unit_id)
    snapshot = (labels.copy(), refs.copy(), counts.copy())
    word_columns.recover(before, regions, words, set() if issue == "untrusted" else {1}, labels, refs, counts)
    assert (labels, refs, counts) == snapshot


def test_ambiguous_suffix_is_only_resolved_by_a_unique_stem():
    assert word_columns._suffix(["A."], ["·", "A", "·"]) == [1]
    assert word_columns._suffix(["A."], ["A", "·", "A"]) is None
    assert word_columns._suffix(["A."], ["B", "·", "C"]) is None
    assert word_columns._suffix(["A"], ["A", "A"]) is None
