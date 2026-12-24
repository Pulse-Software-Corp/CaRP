import pytest

from carp.footnotes import has_marker
from carp.study.blocks import label_page
from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion, align_words


def agree(text, emitted, category="paragraph", geometry=True):
    note = ReferenceRegion("note", 1, text, category, (0, 1, 100, 3))
    words = [NativeWord(str(i), 1, token, (i, 1, i + 1, 3)) for i, token in enumerate(emitted)]
    return align_words([note], words, geometry_pages={1} if geometry else set())


def compare(ref, pred):
    shape = dict(category="Text", bbox=[0, 0, 1, 0, 1, 1, 0, 1])
    labels = label_page([dict(shape, content=ref)], [dict(shape, content=pred)], geometry_eligible=True)
    return labels[0]["correctness"]


@pytest.mark.parametrize("reference", ["⁂", "**", r"\*\*"])
@pytest.mark.parametrize("emitted", ["⁂", "**", r"\*\*", "* *"])
def test_asterism_in_prose(reference, emitted):
    row = agree(f"{reference} Women may walk", [emitted, "Women", "may", "walk"])
    assert [w.correctness for w in row.labels] == [1] * 4
    assert not row.omissions
    assert compare(f"{reference} Women may walk", f"{emitted} Women may walk") == 1


@pytest.mark.parametrize("reference,emitted", [("⁂", "**"), ("**", "⁂")])
def test_standalone_marker(reference, emitted):
    assert agree(reference, [emitted]).labels[0].correctness == 1
    assert compare(reference, emitted) == 1


@pytest.mark.parametrize("emitted", ["*", "•", "***", ""])
def test_wrong_or_missing_marker(emitted):
    result = agree("⁂ Women may walk", ([emitted] if emitted else []) + ["Women", "may", "walk"])
    assert not emitted or result.labels[0].correctness == 0
    assert all(t.correctness == 1 for t in result.labels[-3:])
    assert compare("⁂ Women may walk", f"{emitted} Women may walk") < 1
    if not emitted:
        assert result.omissions


@pytest.mark.parametrize("geometry", [False, True])
def test_consecutive_source_stars_keep_two_distinct_labels(geometry):
    ref = [
        ReferenceRegion("other", 1, "Previous.", bbox=(0, 0, 10, 1)),
        ReferenceRegion("note", 1, "⁂ Women may walk", bbox=(0, 1, 100, 3)),
    ]
    words = [
        NativeWord(str(i), 1, word, (i, 1, i + 1, 3), "group")
        for i, word in enumerate("* * Women may walk".split())
    ]
    result = align_words(
        ref, words, source_regions=[SourceRegion("group", 1)], geometry_pages={1} if geometry else set()
    )
    assert [w.correctness for w in result.labels] == [1] * 5
    assert [w.tokens[0].reference_token_index for w in result.labels[:2]] == [0, 1]
    assert [w.tokens[0].reference_id for w in result.labels[:2]] == ["note", "note"]


def test_independent_stars_cannot_join_across_parents():
    ref = ReferenceRegion("note", 1, "⁂ Women may walk")
    words = [
        NativeWord(str(i), 1, word, source_region_id=str(i))
        for i, word in enumerate("* * Women may walk".split())
    ]
    result = align_words([ref], words, source_regions=[SourceRegion(str(i), 1) for i in range(len(words))])
    assert not any(w.correctness for w in result.labels[:2])


def test_unanchored_neighbor_cannot_get_partial_credit():
    refs = [
        ReferenceRegion("other", 1, "Previous."),
        ReferenceRegion("note", 1, "⁂ Women may walk"),
    ]
    words = [NativeWord(str(i), 1, word) for i, word in enumerate("* * Women may walk".split())]
    result = align_words(refs, words)
    assert not any(w.correctness for w in result.labels[:2])
    assert all(w.correctness for w in result.labels[2:])


def test_bold_and_math_do_not_become_markers():
    assert compare("⁂ Women may walk", r"**\*\* Women may walk**") == 1
    assert compare("⁂ Women may walk", "**Women may walk**") < 1
    assert compare("⁂ Women may walk", "** women may walk") < 1
    assert compare("Women may walk", "**Women may walk**") == 1
    for category, text in [
        ("text", "**Words**"),
        ("text", "2 ** 3"),
        ("code", "** x"),
        ("formula", "x ** 2"),
        ("table", "** Significant"),
    ]:
        assert not has_marker(text, category)
