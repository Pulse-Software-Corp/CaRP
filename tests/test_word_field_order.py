from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_fields


def fixture(fields, native, ownership):
    regions = [
        w.ReferenceRegion(str(i), 1, text, category, box) for i, (text, category, box) in enumerate(fields)
    ]
    words = [
        w.NativeWord(str(i), 1, text, (x, y, x + 0.045, y + 0.02)) for i, (text, x, y) in enumerate(native)
    ]
    refs = []
    for region, owners in zip(regions, ownership, strict=True):
        for j, (text, i) in enumerate(zip(region.text.split(), owners, strict=True)):
            if i is None:
                refs.append(w.ReferenceTokenAlignment(region.region_id, 1, j, text, "delete"))
            else:
                op = (
                    "equal"
                    if words[i].text == text and sum(row.count(i) for row in ownership) == 1
                    else "replace"
                )
                refs.append(w.ReferenceTokenAlignment(region.region_id, 1, j, text, op, words[i].unit_id, 0))
    labels = []
    for word in words:
        own = [r for r in refs if r.unit_id == word.unit_id]
        token = w.TokenAlignment(0, word.text, "insert")
        if own:
            r = own[-1]
            token = w.TokenAlignment(0, word.text, r.operation, r.region_id, 1, r.token_index, r.text)
        correct = int(token.operation == "equal")
        reason = (
            "partial_native_token_alignment"
            if len(own) > 1
            else "all_native_tokens_equal"
            if correct
            else "token_edit_error"
        )
        labels.append(
            w.WordAlignment(
                word.unit_id,
                1,
                correct,
                "predicted" if own else "spurious",
                reason,
                1,
                correct,
                1 - correct,
                tuple(r.region_id for r in own),
                (token,),
            )
        )
    result = w.AlignmentResult(tuple(labels), tuple(refs), {}, (1,))
    return replace(result, accounting=counts(result)), regions, words


def counts(result):
    counts = Counter("reference_" + t.operation for t in result.reference_tokens)
    counts.update("prediction_" + t.operation for label in result.labels for t in label.tokens)
    counts.update("correct_units" if label.correctness else "incorrect_units" for label in result.labels)
    return counts


def repaired(args):
    result, regions, words = args
    after = word_fields.recover(result, regions, words, {1})
    assert Counter(after.accounting) == counts(after)
    assert [v.unit_id for v in after.labels] == [v.unit_id for v in result.labels]
    assert word_fields.recover(after, regions, words, {1}) == after
    assert word_fields.recover(result, regions, words, set()) == result
    for ref in after.reference_tokens:
        if ref.unit_id is not None:
            t = after.labels[int(ref.unit_id)].tokens[0]
            assert (t.reference_id, t.reference_token_index, t.operation) == (
                ref.region_id,
                ref.token_index,
                ref.operation,
            )
    return after


def columns():
    return fixture(
        [
            ("Name City", "form_field", (0.1, 0.1, 0.4, 0.4)),
            ("Name City", "form_field", (0.5, 0.1, 0.8, 0.4)),
        ],
        [("Name", 0.12, 0.12), ("Name", 0.52, 0.12), ("City", 0.12, 0.35), ("City", 0.52, 0.35)],
        [[1, 2], [None, 3]],
    )


def test_identical_labels_on_separate_columns_keep_separate_owners():
    after = repaired(columns())
    assert [r.unit_id for r in after.reference_tokens] == ["0", "2", "1", "3"]
    assert not after.omissions and all(label.correctness for label in after.labels)


@pytest.mark.parametrize("problem", ["competing", "missing", "uncertain", "wrong", "external", "reversed"])
def test_columns_require_complete_closed_readings(problem):
    result, regions, words = columns()
    if problem == "competing":
        regions.append(replace(regions[0], region_id="other"))
    elif problem == "missing":
        words[1] = replace(words[1], bbox=None)
    elif problem == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif problem == "wrong":
        t = replace(result.labels[0].tokens[0], text="Nane")
        result = replace(result, labels=(replace(result.labels[0], tokens=(t,)), *result.labels[1:]))
    elif problem == "external":
        result = replace(
            result,
            reference_tokens=(
                *result.reference_tokens,
                replace(result.reference_tokens[0], region_id="other"),
            ),
        )
    else:
        words[2] = replace(words[2], bbox=words[0].bbox)
    assert word_fields.recover(result, regions, words, {1}) == result


def test_two_fields_restore_partial_claims_together():
    args = fixture(
        [
            ("Date Day Month Year", "form_field", (0.1, 0.1, 0.45, 0.3)),
            ("Order Code Number", "form_field", (0.5, 0.1, 0.95, 0.2)),
        ],
        [
            ("Date", 0.12, 0.12),
            ("Order", 0.53, 0.12),
            ("Code", 0.59, 0.12),
            ("Number", 0.65, 0.12),
            ("Day", 0.20, 0.22),
            ("Month", 0.27, 0.22),
            ("Year", 0.34, 0.22),
        ],
        [[0, 1, 2, 6], [2, None, 3]],
    )
    after = repaired(args)
    assert not after.omissions and all(label.correctness for label in after.labels)


@pytest.mark.parametrize("emitted", [True, False])
def test_one_word_at_a_list_boundary_cannot_claim_two_regions(emitted):
    args = fixture(
        [
            ("Visit London", "list_item", (0.1, 0.1, 0.45, 0.15)),
            ("Meet tomorrow", "list_item", (0.1, 0.2, 0.45, 0.25)),
        ],
        [("Visit", 0.1, 0.11), ("Meet", 0.1, 0.21), ("tomorrow", 0.17, 0.21)]
        + ([("London", 0.17, 0.11)] if emitted else []),
        [[0, 1], [1, 2]],
    )
    result = repaired(args)
    assert all(label.correctness for label in result.labels)
    assert [r.text for r in result.omissions] == ([] if emitted else ["London"])


def test_nested_line_keeps_mismatched_punctuation_and_real_omissions():
    args = fixture(
        [
            ("First part words left out of print", "paragraph", (0.1, 0.1, 0.9, 0.5)),
            ("Other line, on the right", "paragraph", (0.1, 0.2, 0.6, 0.23)),
        ],
        [
            ("First", 0.1, 0.11),
            ("part", 0.2, 0.11),
            ("Other", 0.11, 0.2),
            ("line;", 0.2, 0.2),
            ("on", 0.3, 0.2),
            ("the", 0.4, 0.2),
            ("right", 0.5, 0.2),
        ],
        [[0, 1, 2, 3, 4, 5, 6], [None] * 5],
    )
    result = repaired(args)
    assert [label.correctness for label in result.labels] == [1, 1, 1, 0, 1, 1, 1]
    assert [r.text for r in result.omissions] == "words left out of print".split()
    before, regions, words = args
    regions.append(replace(regions[1], region_id="third"))
    assert word_fields.recover(before, regions, words, {1}) == before


def test_fields_cannot_borrow_omissions_from_repeated_region_ids_on_another_page():
    result, regions, words = fixture(
        [
            ("Blue Red Pink", "form_field", (0.1, 0.1, 0.4, 0.4)),
            ("Gold Sky Lake", "form_field", (0.5, 0.1, 0.8, 0.4)),
        ],
        [
            ("Blue", 0.12, 0.12),
            ("Red", 0.12, 0.22),
            ("Gold", 0.52, 0.12),
            ("Sky", 0.52, 0.22),
            ("Pink", 0.12, 0.32),
            ("Lake", 0.52, 0.32),
        ],
        [[0, None, None], [2, None, None]],
    )
    fields = [replace(r, text=r.text.split()[0]) for r in regions]
    fields.extend(replace(r, page=2, text=r.text.split(" ", 1)[1]) for r in regions)
    anchors = [r for r in result.reference_tokens if r.unit_id is not None]
    missing = [
        replace(r, page=2, token_index=r.token_index - 1)
        for r in result.reference_tokens
        if r.unit_id is None
    ]
    result = replace(result, reference_tokens=tuple(anchors + missing))
    assert word_fields.recover(result, fields, words, {1, 2}) == result


@pytest.mark.parametrize("shift", [0.009, 0.006])
def test_slanted_nested_line_must_still_have_one_clear_owner(shift):
    target = "Today the judge, agreed to sign the order"
    native = "Today the judge; agread to sign the order"
    result, regions, words = fixture(
        [
            ("This is a larger paragraph that encloses a short line", "paragraph", (0.05, 0.1, 0.9, 0.5)),
            (target, "paragraph", (0.1, 0.2, 0.8, 0.24)),
        ],
        [("This", 0.1, 0.11), ("is", 0.2, 0.11)]
        + [(t, 0.11 + i * 0.08, 0.2) for i, t in enumerate(native.split())],
        [list(range(10)), [None] * 8],
    )
    regions.append(w.ReferenceRegion("neighbor", 1, "Next", "paragraph", (0.1, 0.2 + shift, 0.18, 0.3)))
    after = repaired((result, regions, words))
    if shift < 0.008:
        assert after == result
    else:
        assert [label.correctness for label in after.labels[2:]] == [1, 1, 0, 0, 1, 1, 1, 1]
        assert [r.operation for r in after.reference_tokens[10:]] == ["equal"] * 2 + ["replace"] * 2 + [
            "equal"
        ] * 4
