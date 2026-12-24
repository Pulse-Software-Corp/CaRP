from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp.word_joins import PROTOCOL, align_words


def sample():
    text = "Moon and sky\nsea and sand\nsun and rain"
    regions = [
        w.ReferenceRegion("r", 1, text.upper().replace("\n", " "), "caption", (0.135, 0.1, 0.38, 0.22))
    ]
    sources = [w.SourceRegion("s", 1, (0.1, 0.1, 0.35, 0.22), text)]
    words = []
    for i, token in enumerate(text.split()):
        x, y = 0.1 + 0.08 * (i % 3), 0.1 + 0.04 * (i // 3)
        words.append(w.NativeWord(str(i), 1, token, (x, y, x + 0.06, y + 0.035), "s"))
    for i, name in enumerate(("Spring", "Summer", "Autumn", "Winter")):
        box = (0.1, 0.3 + i * 0.1, 0.4, 0.35 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        sources.append(w.SourceRegion(name, 1, box, name))
        words.append(w.NativeWord(name, 1, name, box, name))
    return regions, sources, words


def test_clipped_caption_pairs_each_word_while_retaining_case_errors():
    refs, sources, words = sample()
    before = w.align_words(refs, words, geometry_pages={1}, source_regions=sources)
    after = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert [r.text for r in before.omissions] == ["MOON", "SEA", "SUN"]
    assert before.source_assignments == after.source_assignments
    assert not after.omissions
    for i in range(9):
        label = after.labels[i]
        assert label.correctness == 0
        assert label.tokens == (
            w.TokenAlignment(0, words[i].text, "replace", "r", 1, i, words[i].text.upper()),
        )
        assert after.reference_tokens[i].unit_id == words[i].unit_id
    assert after.accounting["incorrect_units"] == before.accounting["incorrect_units"] == 9
    assert after.accounting["reference_replace"] == after.accounting["prediction_replace"] == 9
    assert after.accounting["reference_delete"] == after.accounting["prediction_insert"] == 0


@pytest.mark.parametrize(
    "issue", ["spelling", "source_text", "misplaced", "rival", "alternatives", "untrusted", "missing"]
)
def test_ambiguous_case_caption_keeps_native_links(issue):
    refs, sources, words = sample()
    if issue == "spelling":
        refs[0] = replace(refs[0], text=refs[0].text.replace("MOON", "NOON"))
    elif issue == "source_text":
        sources[0] = replace(sources[0], text="other words")
    elif issue == "misplaced":
        words[3] = replace(words[3], bbox=words[0].bbox)
    elif issue == "rival":
        refs.append(w.ReferenceRegion("other", 1, "other", bbox=words[3].bbox))
    elif issue == "alternatives":
        refs[0] = replace(refs[0], alternatives=("An alternative",))
    elif issue == "missing":
        words[3] = replace(words[3], bbox=None)
    pages = {1} if issue != "untrusted" else set()
    before = w.align_words(refs, words, geometry_pages=pages, source_regions=sources)
    after = align_words(refs, words, geometry_pages=pages, source_regions=sources)
    assert after == replace(before, protocol=PROTOCOL)
