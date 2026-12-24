from dataclasses import replace

import pytest

from carp import word_alignment, word_interleaving
from carp.word_alignment import NativeWord, ReferenceRegion, TokenAlignment
from carp.word_joins import align_words


def sample():
    upper = "Early each morning little birds sing softly outside my window before dawn"
    lower = "Robins and finches gather there while everyone is still asleep"
    refs = [ReferenceRegion("r", 1, upper + " " + lower, "paragraph", (0.1, 0.2, 0.7, 0.28))]
    words = []
    for row, line in enumerate((upper, lower.replace("everyone ", ""))):
        for i, text in enumerate(line.split()):
            x = 0.1 + i * 0.05
            y = 0.2 + row * 0.022 + i * 0.0035
            words.append(NativeWord(f"w{len(words)}", 1, text, (x, y, x + 0.047, y + 0.02)))
    words = words[:8] + words[12:15] + words[8:12] + words[15:]
    for i, text in enumerate(("Spring", "Summer", "Winter", "Autumn", "Seasons")):
        box = (0.4, 0.3 + 0.1 * i, 0.6, 0.35 + 0.1 * i)
        refs.append(ReferenceRegion(text, 1, text, bbox=box))
        words.append(NativeWord(text, 1, text, box))
    return refs, words


def test_interleaving_recovers_only_the_exact_run():
    refs, words = sample()
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    assert before.trusted_pages == (1,)
    assert [t.text for t in before.omissions] == ["Robins", "and", "finches", "everyone"]
    assert all(label.tokens[0].operation == "insert" for label in before.labels[8:11])
    after = align_words(refs, words, geometry_pages={1})
    assert after.omissions == (before.omissions[-1],)
    assert after.source_assignments == before.source_assignments
    assert after.labels[:8] + after.labels[11:] == before.labels[:8] + before.labels[11:]
    for k, text in enumerate(("Robins", "and", "finches")):
        assert after.labels[8 + k].tokens == (TokenAlignment(0, text, "equal", "r", 1, 12 + k, text),)
        assert after.reference_tokens[12 + k].unit_id == words[8 + k].unit_id
        assert after.labels[8 + k].correctness == 1
    for key, delta in {
        "reference_delete": -3,
        "prediction_insert": -3,
        "reference_equal": 3,
        "prediction_equal": 3,
        "correct_units": 3,
        "incorrect_units": -3,
    }.items():
        assert after.accounting[key] == before.accounting[key] + delta


@pytest.mark.parametrize(
    "issue",
    [
        "untrusted",
        "uncertain",
        "alternatives",
        "competing",
        "table",
        "wrong_text",
        "flat",
        "row",
        "gap",
        "missing_box",
        "repeated",
        "source",
        "cross_page",
    ],
)
def test_interleaving_requires_unambiguous_text_and_parallel_rows(issue):
    refs, words = sample()
    before = word_alignment.align_words(refs, words, geometry_pages={1})
    if issue == "uncertain":
        refs[0] = replace(refs[0], uncertain=True)
    elif issue == "alternatives":
        refs[0] = replace(refs[0], alternatives=("Different reading",))
    elif issue == "competing":
        refs.append(ReferenceRegion("r2", 1, "outside", bbox=words[9].bbox))
    elif issue == "table":
        refs[0] = replace(refs[0], category="table")
    elif issue == "wrong_text":
        words[9] = replace(words[9], text="or")
    elif issue == "flat":
        for i in (*range(8), *range(11, 15)):
            x, _, u, _ = words[i].bbox
            words[i] = replace(words[i], bbox=(x, 0.2, u, 0.22))
    elif issue == "row":
        words[8] = replace(words[8], bbox=words[0].bbox)
    elif issue == "gap":
        words[10] = replace(words[10], bbox=words[9].bbox)
    elif issue == "repeated":
        tokens = list(before.reference_tokens)
        for k in range(3):
            tokens[18 + k] = replace(tokens[18 + k], text=tokens[12 + k].text)
        before = replace(before, reference_tokens=tuple(tokens))
    elif issue == "source":
        words[9] = replace(words[9], source_region_id="other")
    elif issue == "cross_page":
        words[9] = replace(words[9], page=2)
    elif issue == "missing_box":
        words[13] = replace(words[13], bbox=None)
    pages = set() if issue == "untrusted" else {1}
    assert word_interleaving.recover(before, refs, words, pages) == before
