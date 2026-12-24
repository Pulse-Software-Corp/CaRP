from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import align_words


def sample():
    text = "The Red Finch sings at dawn."
    refs = [w.ReferenceRegion("song", 1, text, "caption", (0.1, 0.1, 0.4, 0.18))]
    words = []
    for top, step, row in [(0.10, 0.1, text.split()[:3]), (0.14, 0.05, text.split())]:
        for i, token in enumerate(row):
            left = 0.1 + step * i
            box = (left, top, left + step - 0.004, top + 0.04)
            words.append(w.NativeWord(str(len(words)), 1, token, box))
    for i, name in enumerate(("Autumn", "Winter", "Spring", "Summer", "Today")):
        box = (0.1, 0.3 + i * 0.1, 0.4, 0.36 + i * 0.1)
        words.append(w.NativeWord(name, 1, name, box))
        refs.append(w.ReferenceRegion(name, 1, name, bbox=box))
    return refs, words


@pytest.mark.parametrize("lower", ["Red", "red"])
def test_only_the_full_width_opening_receives_credit(lower):
    refs, words = sample()
    words[4] = replace(words[4], text=lower)
    before = w.align_words(refs, words, geometry_pages={1})
    after = align_words(refs, words, geometry_pages={1})
    assert before.trusted_pages == after.trusted_pages == (1,)
    assert [t.unit_id for t in before.reference_tokens[:3]] == ["3", "4", "5"]
    assert [t.unit_id for t in after.reference_tokens[:3]] == ["0", "1", "2"]
    assert [t.unit_id for t in after.labels] == [word.unit_id for word in words]
    assert after.labels[6:] == before.labels[6:]
    assert after.reference_tokens[3:] == before.reference_tokens[3:]
    for k in range(3):
        token = words[k].text
        label, copy = after.labels[k], after.labels[k + 3]
        assert label.tokens == (w.TokenAlignment(0, token, "equal", "song", 1, k, token),)
        assert label.correctness == 1
        assert copy.status == "spurious" and copy.reason == "duplicate_caption_line"
        assert copy.correctness == 0 and not copy.reference_ids
        assert copy.tokens == (w.TokenAlignment(0, words[k + 3].text, "insert"),)
    assert after.accounting["prediction_insert"] == after.accounting["incorrect_units"] == 3
    assert after.accounting["prediction_equal"] == after.accounting["reference_equal"] == 11
    assert after.accounting["reference_replace"] == after.accounting["prediction_replace"] == 0
    assert not after.omissions


@pytest.mark.parametrize(
    "issue",
    [
        "same_row",
        "reversed",
        "missing_box",
        "different_word",
        "different_suffix",
        "untrusted",
        "uncertain",
        "alternatives",
        "paragraph",
        "another_region",
        "true_repeat",
    ],
)
def test_ambiguous_duplicate_keeps_original_owners(issue):
    refs, words = sample()
    if issue == "same_row":
        for i in range(3):
            a, _, b, _ = words[i].bbox
            words[i] = replace(words[i], bbox=(a, 0.14, b, 0.18))
    elif issue == "reversed":
        words[1] = replace(words[1], bbox=words[0].bbox)
    elif issue == "missing_box":
        words[2] = replace(words[2], bbox=None)
    elif issue == "different_word":
        words[1] = replace(words[1], text="Blue")
    elif issue == "different_suffix":
        words[8] = replace(words[8], text="night.")
    elif issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "alternatives":
        refs[0] = replace(refs[0], alternatives=("Alternate caption",))
    elif issue == "paragraph":
        refs[0] = replace(refs[0], category="paragraph")
    elif issue == "another_region":
        refs.append(w.ReferenceRegion("other", 1, "Other", bbox=refs[0].bbox))
    elif issue == "true_repeat":
        refs[0] = replace(refs[0], text="The Red Finch " + refs[0].text)
    opts = {"geometry_pages": set() if issue == "untrusted" else {1}}
    before = w.align_words(refs, words, **opts)
    after = align_words(refs, words, **opts)
    assert before.labels == after.labels
    assert before.reference_tokens == after.reference_tokens
    assert before.accounting == after.accounting


def gutter():
    refs, words = sample()
    refs[0] = replace(
        refs[0],
        text="A small red bird sings once again in the garden over the",
        bbox=(0.15, 0.10, 0.45, 0.22),
    )
    text = refs[0].text.split()
    printed = [
        w.NativeWord(
            f"printed-{i}",
            1,
            t,
            (0.15 + (i % 4) * 0.075, 0.10 + i // 4 * 0.04, 0.22 + (i % 4) * 0.075, 0.14 + i // 4 * 0.04),
        )
        for i, t in enumerate(text)
    ]
    echo = [
        w.NativeWord(f"echo-{i}", 1, t, (0.06 + 0.005 * i, 0.12, 0.064 + 0.005 * i, 0.15))
        for i, t in enumerate(text[:5] + [text[6]])
    ]
    return refs, printed[:4] + echo + printed[4:] + words[9:]


def test_squeezed_margin_copy_keeps_the_printed_caption_links():
    refs, words = gutter()
    before = w.align_words(refs, words, geometry_pages={1})
    after = align_words(refs, words, geometry_pages={1})
    assert before.reference_tokens[0].unit_id == "echo-0"
    assert before.accounting == after.accounting
    assert [t.unit_id for t in after.reference_tokens[:12]] == [f"printed-{i}" for i in range(12)]
    assert [lab.unit_id for lab in after.labels] == [word.unit_id for word in words]
    for lab in after.labels[4:10]:
        assert lab.correctness == 0 and lab.reason == "duplicate_caption_margin"
        assert lab.status == "spurious" and not lab.reference_ids


@pytest.mark.parametrize(
    "issue", ["another_region", "unrelated", "missing", "not_compressed", "different_caption"]
)
def test_margin_recovery_requires_an_isolated_echo_and_a_verbatim_caption(issue):
    refs, words = gutter()
    if issue == "another_region":
        refs.append(w.ReferenceRegion("note", 1, "margin", bbox=(0.05, 0.1, 0.1, 0.16)))
    elif issue == "unrelated":
        words[7] = replace(words[7], text="unrelated")
    elif issue == "missing":
        words[4] = replace(words[4], bbox=None)
    elif issue == "not_compressed":
        words[4] = replace(words[4], bbox=(0.01, 0.12, 0.055, 0.15))
    elif issue == "different_caption":
        words[10] = replace(words[10], text="dusk.")
    result = align_words(refs, words, geometry_pages={1})
    assert not any(lab.reason == "duplicate_caption_margin" for lab in result.labels)
