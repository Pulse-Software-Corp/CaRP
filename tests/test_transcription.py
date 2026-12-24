from copy import deepcopy

import pytest

from carp.study.blocks import label_page, rectangle
from carp.study.transcription import comparisons


def part(text, y=None, x=0.1):
    item = dict(page=1, content=text, category="Text")
    if y is not None:
        r = x + 0.3
        item["bbox"] = [x, y, r, y, r, y + 0.1, x, y + 0.1]
    return item


def sample():
    ref = part("The early train leaves at nine this morning", 0.1)
    ref["bbox"][5] = ref["bbox"][7] = 0.4
    return [ref], [part("The early", 0.1), part("train leaves at eight"), part("this morning", 0.3)]


def compare(refs, preds):
    labels = label_page(refs, preds, geometry_eligible=True)
    before = deepcopy((refs, preds, labels))
    groups = list(comparisons(refs, preds, labels, list(map(rectangle, refs)), list(map(rectangle, preds))))
    assert (refs, preds, labels) == before
    return groups


def test_preserve_errors_and_original_ownership():
    refs, preds = sample()
    [item] = compare(refs, preds)
    assert item["members"] == [0, 1, 2] and item["missing"] == [1]
    assert item["reference"] == 0 and item["misplaced"] == []
    assert item["text"] == "The early train leaves at eight this morning"
    assert item["referenceText"] == refs[0]["content"]
    assert 0 < item["similarity"] < 0.95
    preds[1] = part("train leaves at nine", 0.2, 0.6)
    preds.append(part("Unrelated"))
    [other] = compare(refs, preds)
    assert other["misplaced"] == [1] and other["similarity"] == 1


@pytest.mark.parametrize(
    "case", ["repeated", "conflicting", "uncertain", "different_page", "claimed", "ambiguous"]
)
def test_never_select_a_convenient_subset(case):
    refs, preds = sample()
    if case == "repeated":
        refs.append(deepcopy(refs[0]))
    if case == "conflicting":
        preds[1] = part("This belongs elsewhere", 0.5)
        refs.append(deepcopy(preds[1]))
    if case == "uncertain":
        refs[0]["uncertain"] = True
    if case == "different_page":
        preds[1]["page"] = 2
    if case == "claimed":
        preds[1] = part("train leaves at nine", 0.2)
    if case == "ambiguous":
        preds.extend(deepcopy(preds))
    assert compare(refs, preds) == []


def test_unique_unboxed_line_has_text_only_credit():
    refs, _ = sample()
    assert compare(refs, [part(refs[0]["content"])])[0]["similarity"] == 1
    assert not compare([part("Subtotal", 0.1)], [part("Subtotal")])
