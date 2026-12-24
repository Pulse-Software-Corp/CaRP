from collections import Counter
from dataclasses import replace

import pytest

from carp.study.blocks import label_page, normalized
from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


def block(text, category="Text"):
    return dict(page=1, category=category, content=text, bbox=[0, 0, 1, 0, 1, 1, 0, 1])


def score(target, native, category="Text"):
    ref = ReferenceRegion("r", 1, f"Read this sample {target} and compare each word", category)
    words = [
        NativeWord(str(i), 1, token)
        for i, token in enumerate(f"Read this sample {native} and compare each word".split())
    ]
    return align_words([ref], words)


@pytest.mark.parametrize("marked", ["CAPTION·", "NO·S·", "NO·R·NEWTOWN,", "September · October"])
def test_stops_compare_symmetrically_without_losing_reference_or_prediction_marks(marked):
    plain = marked.replace("·", ".")
    for target, native in ((plain, marked), (marked, plain)):
        ref, pred = block(target), block(native)
        assert label_page([ref], [pred], geometry_eligible=True)[0]["correctness"] == 1
        assert ref["content"] == target and pred["content"] == native
        result = score(target, native)
        assert len(result.labels) == len(native.split()) + 7
        assert len([w for w in result.labels if w.reason == "equivalent_dot"]) == 1
        assert not result.omissions
        assert result.accounting["correct_units"] == len(result.labels)
        assert result.accounting["prediction_equal"] == result.accounting["native_normalized_tokens"]
        assert result.accounting["reference_equal"] == len(result.reference_tokens)
        assert not result.accounting["prediction_insert"]
        tokens = [t for label in result.labels[3:-4] for t in label.tokens]
        assert "".join(t.text for t in tokens) == native.replace(" ", "")
        assert "".join(t.reference_text for t in tokens) == target.replace(" ", "")


@pytest.mark.parametrize(
    "a,b",
    [
        ("CAPTION·", "CAPTION"),
        ("CAPTION·", "CAPTIONS."),
        ("CAPTION·", "CAPTION,"),
        ("CAPTION ·", "CAPTION."),
        ("NO·S·", "NOS."),
        ("NO·S·", "NO.R."),
        ("3·10", "3.10"),
        ("x·y", "x.y"),
        ("x · y", "x . y"),
        ("f(·)", "f(.)"),
        ("https://site/test·", "https://site/test."),
        ("$WORD·$", "$WORD.$"),
        ("<code>WORD·</code>", "<code>WORD.</code>"),
    ],
)
def test_spelling_spaces_missing_marks_and_literals_still_differ(a, b):
    assert normalized(block(a)) != normalized(block(b))
    for target, native in ((a, b), (b, a)):
        assert all(label.reason != "equivalent_dot" for label in score(target, native).labels)


@pytest.mark.parametrize("category", ["Code", "Math", "Equation", "Table"])
def test_literal_categories_protect_both_sides(category):
    ref = dict(block("END·"), source_category=category.lower())
    pred = dict(block("END."), source_category=category.lower())
    assert normalized(ref) != normalized(pred)
    assert all(label.reason != "equivalent_dot" for label in score("END·", "END.", category).labels)


def initials(
    raw="REPORT NO·S· AND THEN NO·R·NEWTOWN, READ THE MESSAGE",
    native="REPORT NO S. AND THEN NO R. NEW TOWN, READ THE MESSAGE",
    alternatives=(),
):
    refs = [ReferenceRegion("r", 1, raw, "paragraph", (0, 0.1, 1, 0.2), alternatives=alternatives)]
    words = []
    for i, text in enumerate(native.split()):
        x = 0.05 + i * 0.065
        words.append(NativeWord(f"w{i}", 1, text, (x, 0.12, x + 0.06, 0.18)))
    for i, label in enumerate(("June", "August", "September")):
        box = (0.2, 0.4 + i * 0.1, 0.6, 0.45 + i * 0.1)
        refs.append(ReferenceRegion(label, 1, label, bbox=box))
        words.append(NativeWord(label, 1, label, box))
    return refs, words


def test_initial_uses_the_trailing_stop_and_keeps_the_preceding_omission_and_spacing_error():
    refs, words = initials()
    refs[0] = replace(refs[0], text="Unrelated alternative text", alternatives=(refs[0].text,))
    result = align_words(refs, words, geometry_pages={1})
    assert result.selected_readings == ((1, "r", 1),)
    assert [(r.token_index, r.text) for r in result.omissions] == [(2, "·"), (8, "·")]
    for i, index in ((2, 3), (6, 9)):
        label = result.labels[i]
        assert label.reason == "equivalent_dot" and label.correctness == 1
        assert [t.reference_token_index for t in label.tokens] == [index, index + 1]
        assert all(r.unit_id == label.unit_id for r in result.reference_tokens[index : index + 2])
    for label in result.labels[7:9]:
        assert label.reason == "split_word_spacing" and label.correctness == 0
        assert label.tokens[0].reference_text == "NEWTOWN,"
    assert result.reference_tokens[11].continuation_unit_ids == ("w8",)
    counts = result.accounting
    assert counts["incorrect_units"] == counts["prediction_replace"] == counts["reference_delete"] == 2
    assert counts["reference_replace"] == 1
    operations = Counter(r.operation for r in result.reference_tokens)
    predictions = Counter(t.operation for label in result.labels for t in label.tokens)
    for name in ("equal", "replace", "delete"):
        assert counts[f"reference_{name}"] == operations[name]
    for name in ("equal", "replace", "insert"):
        assert counts[f"prediction_{name}"] == predictions[name]
    assert counts["native_normalized_tokens"] == sum(w.token_count for w in result.labels)


@pytest.mark.parametrize("variant", ["unverified", "displaced", "letter", "context", "rival", "suffix"])
def test_initial_repair_requires_a_closed_exact_reading_in_one_verified_region(variant):
    refs, words = initials()
    if variant == "displaced":
        words[6] = replace(words[6], bbox=(0.3, 0.22, 0.32, 0.27))
    elif variant == "letter":
        words[6] = replace(words[6], text="V.")
    elif variant == "context":
        words[9] = replace(words[9], text="LEAD")
    elif variant == "rival":
        refs.append(ReferenceRegion("rival", 1, "Other", bbox=words[6].bbox))
    elif variant == "suffix":
        words[8] = replace(words[8], text="TOON,")
    result = align_words(refs, words, geometry_pages=set() if variant == "unverified" else {1})
    assert result.labels[6].reason != "equivalent_dot"
    assert all(w.reason != "split_word_spacing" for w in result.labels)
