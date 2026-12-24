from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_omissions
from carp.word_joins import align_words


def sample():
    text = "Workers may believe that others will attend this meeting every summer"
    region = w.ReferenceRegion("main", 1, text, "paragraph", (0.08, 0.2, 0.89, 0.26))
    words = [
        w.NativeWord(f"i{k}", 1, t, (0.1 + 0.07 * k, 0.21, 0.16 + 0.07 * k, 0.24))
        for k, t in enumerate(text.split())
    ]
    words = words[:2] + words[4:] + words[2:4]
    regions = [region]
    for i, name in enumerate(("Spring", "Autumn", "Winter", "Equinox")):
        box = (0.02, 0.3 + i * 0.1, 0.08, 0.35 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))

    return regions, words


def test_entire_phrase_moved_in_ocr_keeps_every_native_record():
    regions, words = sample()
    before = w.align_words(regions, words, geometry_pages={1})
    assert [r.text for r in before.omissions] == ["believe", "that"]
    after = align_words(regions, words, geometry_pages={1})
    assert not after.omissions
    assert [label.unit_id for label in after.labels] == [word.unit_id for word in words]
    assert after.source_assignments == before.source_assignments
    assert after.labels[:9] + after.labels[11:] == before.labels[:9] + before.labels[11:]
    assert [r.unit_id for r in after.reference_tokens[2:4]] == ["i2", "i3"]
    assert all(label.correctness == 1 for label in after.labels)
    for key in ("prediction_insert", "reference_delete", "incorrect_units"):
        assert after.accounting[key] == before.accounting[key] - 2
    for key in ("prediction_equal", "reference_equal", "correct_units"):
        assert after.accounting[key] == before.accounting[key] + 2


@pytest.mark.parametrize(
    "conflict",
    [
        "case",
        "other_line",
        "interrupted",
        "wrong_order",
        "extra",
        "duplicate",
        "rival",
        "unverified",
        "uncertain",
        "alternative",
        "table",
        "literal",
        "no_box",
        "parent",
        "partial",
        "occupied",
    ],
)
def test_skip_entire_phrase_when_any_evidence_conflicts(conflict):
    regions, words = sample()
    before = w.align_words(regions, words, geometry_pages={1})
    labels, refs, counts = list(before.labels), list(before.reference_tokens), Counter(before.accounting)
    if conflict == "case":
        words[9] = replace(words[9], text="Believe")
        labels[9] = replace(labels[9], tokens=(w.TokenAlignment(0, "Believe", "insert"),))
    elif conflict == "other_line":
        words[9] = replace(words[9], bbox=(0.24, 0.235, 0.3, 0.25))
    elif conflict == "interrupted":
        words[10], words[11] = words[11], words[10]
        labels[10], labels[11] = labels[11], labels[10]
    elif conflict == "wrong_order":
        words[9], words[10] = words[10], words[9]
        labels[9], labels[10] = labels[10], labels[9]
    elif conflict == "extra":
        words[11] = replace(words[11], bbox=(0.25, 0.21, 0.33, 0.24))
    elif conflict == "duplicate":
        words[11] = replace(words[11], text="believe")
        words[12] = replace(words[12], text="that")
    elif conflict == "rival":
        regions.append(replace(regions[0], region_id="rival", bbox=words[9].bbox))
    elif conflict == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif conflict == "alternative":
        regions[0] = replace(regions[0], alternatives=("Other reading",))
    elif conflict == "table":
        regions[0] = replace(regions[0], category="table")
    elif conflict == "literal":
        regions[0] = replace(regions[0], text="`" + regions[0].text + "`")
    elif conflict == "no_box":
        words[11] = replace(words[11], bbox=None)
    elif conflict == "parent":
        words[9] = replace(words[9], source_region_id="other")
    elif conflict == "partial":
        labels[9] = replace(labels[9], reason="duplicate_caption_line")
    elif conflict == "occupied":
        refs[2] = replace(refs[2], operation="replace", unit_id=words[3].unit_id)
    prior = labels[:], refs[:], counts.copy()
    word_omissions.recover(
        regions, words, None, set() if conflict == "unverified" else {1}, labels, refs, counts
    )
    assert (labels, refs, counts) == prior


def _symbols():
    regions, words = sample()
    text = "The agreement between ***n***<sub>e</sub> and other values for the *n*<sub>e</sub> profiles"
    regions[0] = replace(regions[0], text=text, category="Caption", alternatives=(text.replace("*", ""),))
    native = sorted(words[:11], key=lambda word: word.bbox[0])
    values = "The agreement between ne and other values for the ne profiles".split()
    native = [replace(word, text=t) for word, t in zip(native, values, strict=True)]
    return regions, [native[i] for i in (0, 1, 2, 4, 5, 6, 7, 8, 10, 9, 3)] + words[11:]


def test_displaced_subscripts_link_by_position_and_keep_their_errors():
    regions, words = _symbols()
    before = w.align_words(regions, words, geometry_pages={1})
    assert [r.text for r in before.omissions] == ["n_e", "n_e"]
    after = align_words(regions, words, geometry_pages={1})
    assert not after.omissions
    for i, j in ((9, 9), (10, 3)):
        label = after.labels[i]
        assert label.reason == "flattened_subscript" and label.correctness == 0
        assert label.tokens == (w.TokenAlignment(0, "ne", "replace", "main", 1, j, "n_e"),)
        assert label.unit_id == words[i].unit_id == after.reference_tokens[j].unit_id
    assert after.accounting["incorrect_units"] == before.accounting["incorrect_units"] == 2
    assert after.accounting["reference_replace"] == after.accounting["prediction_replace"] == 2
    assert after.accounting["prediction_insert"] == 0
    assert after.selected_readings == before.selected_readings


@pytest.mark.parametrize(
    "issue", ["case", "rival", "literal", "different", "duplicate", "untrusted", "parent"]
)
def test_no_subscript_recovery_with_conflicting_evidence(issue):
    regions, words = _symbols()
    before = w.align_words(regions, words, geometry_pages={1})
    labels, refs, counts = list(before.labels), list(before.reference_tokens), Counter(before.accounting)
    if issue == "case":
        words[9] = replace(words[9], text="nE")
        labels[9] = replace(labels[9], tokens=(w.TokenAlignment(0, "nE", "insert"),))
    elif issue == "rival":
        regions.append(replace(regions[0], region_id="other", bbox=words[9].bbox))
    elif issue == "literal":
        regions[0] = replace(regions[0], text=regions[0].text.replace("<sub>e</sub>", "_e"), alternatives=())
    elif issue == "different":
        regions[0] = replace(regions[0], alternatives=(regions[0].text.replace(">e<", ">a<"),))
    elif issue == "duplicate":
        words[10] = replace(words[10], bbox=words[9].bbox)
    elif issue == "parent":
        words[9] = replace(words[9], source_region_id="parent")
    word_omissions.recover(regions, words, None, set() if issue == "untrusted" else {1}, labels, refs, counts)
    assert refs[9].operation == "delete" and labels[9].tokens[0].operation == "insert"
