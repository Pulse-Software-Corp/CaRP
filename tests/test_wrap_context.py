from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words

BOX = (0.10, 0.10, 0.90, 0.36)


def anchors(refs, words):
    for i, name in enumerate(("Winter", "Autumn", "Monday", "Tuesday", "Wednesday")):
        box = (0.05, 0.45 + 0.1 * i, 0.33, 0.5 + 0.1 * i)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))


def score(refs, words, sources):
    before = word_alignment.align_words(refs, words, geometry_pages={1}, source_regions=sources)
    after = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert before.trusted_pages == after.trusted_pages == (1,)
    assert before.selected_readings == after.selected_readings
    assert before.source_assignments == after.source_assignments
    assert [t.unit_id for t in after.labels] == [w.unit_id for w in words]
    assert after.accounting["native_normalized_tokens"] == sum(len(lab.tokens) for lab in after.labels)
    for kind, records in (
        ("reference", after.reference_tokens),
        ("prediction", [t for lab in after.labels for t in lab.tokens]),
    ):
        ops = Counter(r.operation for r in records)
        for op in ["equal", "replace", "delete" if kind == "reference" else "insert"]:
            assert after.accounting[f"{kind}_{op}"] == ops[op]
    return before, after


def shifted(prefix="notes;", reading="notes ;", *, last=False):
    end = "" if last else " follow"
    refs = [ReferenceRegion("r", 1, f"Check the {reading} examples{end}", "paragraph", BOX)]
    sources = [SourceRegion("s", 1, BOX, f"Check the {prefix} exam-ples{end}")]
    rows = [
        ("Check", (0.28, 0.12, 0.40, 0.20)),
        ("the", (0.41, 0.12, 0.50, 0.20)),
        (prefix, (0.51, 0.12, 0.71, 0.20)),
        ("exam-", (0.72, 0.12, 0.89, 0.20)),
        ("ples", (0.11, 0.23, 0.27, 0.31)),
        ("follow", (0.28, 0.23, 0.46, 0.31)),
    ]
    words = [NativeWord(str(i), 1, text, box, "s") for i, (text, box) in enumerate(rows[: 5 if last else 6])]
    anchors(refs, words)
    return refs, words, sources


@pytest.mark.parametrize("last", [True, False])
def test_line_break_after_a_detached_reference_mark(last):
    refs, words, sources = shifted(last=last)
    before, after = score(refs, words, sources)
    assert before.labels[3].tokens[0].reference_text == ";"
    assert after.labels[2].reason == "exact_joined_tokens"
    assert [t.reference_text for t in after.labels[2].tokens] == ["notes", ";"]
    assert [t.predicted_token_index for t in after.reference_tokens[2:4]] == [0, 1]
    assert all(t.unit_id == "2" for t in after.reference_tokens[2:4])
    assert all(t.reason == "exact_line_wrap" for t in after.labels[3:5])
    assert after.reference_tokens[4].unit_id == "3"
    assert after.reference_tokens[4].continuation_unit_ids == ("4",)
    assert after.reference_tokens[4].wrapped_text == "examples"
    assert after.accounting["correct_units"] == len(words)
    assert not after.omissions


@pytest.mark.parametrize("last", [True, False])
def test_previous_spelling_error_keeps_its_own_reference(last):
    refs, words, sources = shifted("compelte", "complete", last=last)
    before, after = score(refs, words, sources)
    assert before.labels[2].tokens[0].operation == "insert"
    assert after.labels[2].tokens[0].reference_text == "complete"
    assert after.labels[2].tokens[0].operation == "replace"
    assert after.reference_tokens[2].unit_id == "2"
    assert after.accounting["incorrect_units"] == 1
    assert all(t.reason == "exact_line_wrap" for t in after.labels[3:5])


@pytest.mark.parametrize(
    "issue",
    ["other_mark", "wrong_word", "same_row", "duplicate", "alternate", "source", "table", "unrelated"],
)
def test_shifted_error_requires_unique_context_and_unambiguous_ownership(issue):
    refs, words, sources = shifted()
    if issue == "other_mark":
        words[2] = replace(words[2], text="notes:")
    elif issue == "wrong_word":
        words[4] = replace(words[4], text="plex")
    elif issue == "same_row":
        words[4] = replace(words[4], bbox=(0.11, 0.12, 0.27, 0.2))
    elif issue == "duplicate":
        sources[0] = replace(sources[0], text=sources[0].text + " " + sources[0].text)
    elif issue == "alternate":
        refs[0] = replace(refs[0], alternatives=("These notes are absent",))
    elif issue == "source":
        sources.append(replace(sources[0], region_id="t"))
        words[4] = replace(words[4], source_region_id="t")
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    elif issue == "unrelated":
        refs, words, sources = shifted("unrelated", "complete")
    before, after = score(refs, words, sources)
    assert before.labels == after.labels
    assert before.reference_tokens == after.reference_tokens


def skewed(with_parent):
    first = "Some small birds can fly above".split() + ["for-"]
    second = ["ests", "and", "across", "wide", "open", "fields", "again"]
    ref_text = " ".join(first[:-1] + ["forests"] + second[1:])
    refs = [ReferenceRegion("r", 1, ref_text, "paragraph", BOX)]
    sources = [SourceRegion("s", 1, BOX, ref_text)] if with_parent else []
    words = []
    for line, tokens in enumerate((first, second)):
        for col, text in enumerate(tokens):
            x = 0.105 + 0.113 * col
            y = 0.113 + 0.042 * line + 0.007 * col
            words.append(
                NativeWord(
                    str(len(words)), 1, text, (x, y, x + 0.103, y + 0.04), "s" if with_parent else None
                )
            )
    anchors(refs, words)
    return refs, words, sources


@pytest.mark.parametrize("with_parent", [True, False])
def test_tilted_rows_with_level_line_end_and_line_start(with_parent):
    refs, words, sources = skewed(with_parent)
    before, after = score(refs, words, sources)
    assert all(label.correctness == 0 for label in before.labels[6:8])
    assert all(label.reason == "exact_line_wrap" for label in after.labels[6:8])
    assert after.reference_tokens[6].wrapped_text == "forests"
    assert after.reference_tokens[6].unit_id == "6"
    assert after.reference_tokens[6].continuation_unit_ids == ("7",)
    assert after.accounting["correct_units"] == len(words)


@pytest.mark.parametrize(
    "issue", ["same_line", "overlap_right", "outlier", "missing", "wrong_suffix", "ambiguous", "source"]
)
def test_tilt_requires_two_distinct_well_supported_rows(issue):
    refs, words, sources = skewed(True)
    if issue in {"same_line", "overlap_right"}:
        for i in range(0 if issue == "same_line" else 7, 14):
            a, _, b, _ = words[i].bbox
            words[i] = replace(words[i], bbox=(a, 0.155, b, 0.195))
    elif issue == "outlier":
        words[3] = replace(words[3], bbox=(0.444, 0.209, 0.547, 0.249))
    elif issue == "missing":
        words[3] = replace(words[3], bbox=None)
    elif issue == "wrong_suffix":
        words[7] = replace(words[7], text="est")
    elif issue == "ambiguous":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "source":
        sources.append(replace(sources[0], region_id="t"))
        words[7] = replace(words[7], source_region_id="t")
    before, after = score(refs, words, sources)
    assert before.labels == after.labels
    assert before.reference_tokens == after.reference_tokens
