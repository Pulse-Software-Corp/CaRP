from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words

BOX = (0.1, 0.1, 0.9, 0.36)


def sample(*, shifted=False, number="97"):
    prefix = "Count missing of" if shifted else "Count of"
    text = f"{prefix} Life-Boats 97 for shipment"
    rows = [
        ("Count", (0.35, 0.12, 0.49, 0.20)),
        ("of", (0.53, 0.12, 0.61, 0.20)),
        ("Life-", (0.63, 0.12, 0.89, 0.20)),
        ("-Boats", (0.11, 0.23, 0.29, 0.31)),
        (number, (0.31, 0.23, 0.40, 0.31)),
        ("for", (0.41, 0.23, 0.49, 0.31)),
        ("shipment", (0.50, 0.23, 0.72, 0.31)),
    ]
    refs = [ReferenceRegion("r", 1, text, "paragraph", BOX, alternatives=(text + ".",))]
    source = f"Count of Life--Boats {number} for shipment"
    parents = None if shifted else [SourceRegion("s", 1, BOX, source)]
    words = [NativeWord(str(i), 1, t, b, None if shifted else "s") for i, (t, b) in enumerate(rows)]
    for i, name in enumerate(("Winter", "Autumn", "Monday", "Tuesday", "Wednesday")):
        box = (0.05, 0.45 + 0.1 * i, 0.33, 0.5 + 0.1 * i)
        refs.append(ReferenceRegion(name, 1, name, bbox=box))
        words.append(NativeWord(name, 1, name, box))
    return refs, words, parents


def score(refs, words, parents, *, trusted=True):
    options = dict(geometry_pages={1} if trusted else set(), source_regions=parents)
    before = word_alignment.align_words(refs, words, **options)
    after = align_words(refs, words, **options)
    assert before.selected_readings == after.selected_readings
    assert before.source_assignments == after.source_assignments
    assert [lab.unit_id for lab in after.labels] == [word.unit_id for word in words]
    for kind, records in (
        ("reference", after.reference_tokens),
        ("prediction", [token for lab in after.labels for token in lab.tokens]),
    ):
        ops = Counter(r.operation for r in records)
        for op in ("equal", "replace", "delete" if kind == "reference" else "insert"):
            assert after.accounting[f"{kind}_{op}"] == ops[op]
    return before, after


def test_repeated_hyphen_restores_displaced_word_and_reports_the_actual_omission():
    before, after = score(*sample(shifted=True))
    assert before.labels[1].tokens[0].reference_text == "missing"
    assert after.labels[1].tokens[0].reference_text == "of"
    assert [r.text for r in after.omissions] == ["missing"]
    assert after.reference_tokens[2].unit_id == "1"
    assert after.reference_tokens[3].unit_id == "2"
    assert after.reference_tokens[3].continuation_unit_ids == ("3",)
    assert after.reference_tokens[3].wrapped_text == "Life-Boats"
    assert after.accounting["incorrect_units"] == 0


@pytest.mark.parametrize("number", ["97", "87"])
def test_both_fragments_agree_and_a_different_number_is_still_wrong(number):
    before, after = score(*sample(number=number))
    assert all(t.reason == "exact_line_wrap" and t.correctness == 1 for t in after.labels[2:4])
    assert after.labels[4] == before.labels[4]
    assert after.labels[4].correctness == int(number == "97")
    assert not after.omissions


@pytest.mark.parametrize(
    "issue",
    [
        "same_row",
        "spelling",
        "dash",
        "missing_box",
        "table",
        "literal",
        "alternate",
        "untrusted",
        "source",
        "prefix",
    ],
)
def test_repeated_mark_needs_unambiguous_local_evidence(issue):
    refs, words, parents = sample(shifted=issue == "prefix")
    if issue == "same_row":
        words[3] = replace(words[3], bbox=(0.11, 0.12, 0.29, 0.20))
    elif issue == "spelling":
        words[3] = replace(words[3], text="-Boots")
    elif issue == "dash":
        words[3] = replace(words[3], text="—Boats")
    elif issue == "missing_box":
        words[3] = replace(words[3], bbox=None)
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    elif issue == "literal":
        refs[0] = replace(refs[0], text="`" + refs[0].text + "`")
    elif issue == "alternate":
        refs[0] = replace(refs[0], alternatives=(refs[0].text.replace("Life-Boats", "Life-Crafts"),))
    elif issue == "source":
        parents[0] = replace(parents[0], text=parents[0].text.replace("Life--Boats", "Life--Boots"))
    elif issue == "prefix":
        words[1] = replace(words[1], text="off")
    before, after = score(refs, words, parents, trusted=issue != "untrusted")
    assert after.labels[1:4] == before.labels[1:4]
    assert all(t.reason != "exact_line_wrap" for t in after.labels[2:4])
