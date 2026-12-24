from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, SourceRegion
from carp.word_joins import align_words


def sample(target="SEE SECTION N BELOW", native="SEE SECTIO N N BELOW"):
    refs = [ReferenceRegion("r", 1, target, "Caption", (0, 0.1, 1, 0.2))]
    words = []
    for i, text in enumerate(native.split()):
        x = 0.05 + i * 0.08
        words.append(NativeWord(f"w{i}", 1, text, (x, 0.12, x + 0.075, 0.18)))
    for i, anchor in enumerate(("London", "Madrid", "Vienna")):
        box = (0.1, 0.35 + i * 0.1, 0.35, 0.4 + i * 0.1)
        refs.append(ReferenceRegion(anchor, 1, anchor, bbox=box))
        words.append(NativeWord(anchor, 1, anchor, box))
    return refs, words


@pytest.mark.parametrize(
    "target,native,i",
    [
        ("SEE SECTION N BELOW", "SEE SECTIO N N BELOW", 1),
        ("PLACES IN THIS BOOK", "PLACE S IN THIS BOOK", 0),
        ("VOICI L’AVENIR DU LIVRE", "VOICI L’ AVENIR DU LIVRE", 1),
        ("SEE SECTION, N BELOW", "SEE SECTIO N, N BELOW", 1),
    ],
)
def test_prefix_and_suffix_share_one_link_without_changing_either_score(target, native, i):
    refs, words = sample(target, native)
    result = align_words(refs, words, geometry_pages={1})
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    expected = target.split()[i].replace("’", "'")
    for label in result.labels[i : i + 2]:
        assert label.reason == "split_word_spacing" and label.correctness == 0
        assert label.tokens[0].reference_text == expected
        assert label.tokens[0].reference_token_index == i
    assert result.labels[i + 2].correctness == 1
    assert result.labels[i + 2].tokens[0].reference_token_index == i + 1
    assert result.reference_tokens[i].unit_id == words[i].unit_id
    assert result.reference_tokens[i].continuation_unit_ids == (words[i + 1].unit_id,)
    counts = result.accounting
    assert counts["native_units"] == counts["native_normalized_tokens"] == len(words)
    assert counts["incorrect_units"] == counts["prediction_replace"] == 2
    assert counts["reference_replace"] == 1
    assert not counts["prediction_insert"] and not result.omissions


def local_split(target="Schießplaz,", parts="Schieß plaz,"):
    refs, words = sample(f"Auf dem {target} den Tag", f"Auf dem {parts} den Tag")
    group = [replace(w, source_region_id="b") for w in words[:6]]
    source = SourceRegion("b", 1, refs[0].bbox, " ".join(w.text for w in group))
    return refs[:1], group, [source]


@pytest.mark.parametrize(
    "target,parts", [("Schießplaz,", "Schieß plaz,"), ("Kegel-Kammer,", "Kegel Kammer,")]
)
def test_one_native_phrase_confirms_a_split_without_establishing_page_trust(target, parts):
    refs, words, sources = local_split(target, parts)
    words[2] = replace(words[2], bbox=(0.21, 0.12, 0.292, 0.18))
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert not result.trusted_pages
    assert [label.unit_id for label in result.labels] == [w.unit_id for w in words]
    assert [label.correctness for label in result.labels] == [1, 1, 0, 0, 1, 1]
    for label in result.labels[2:4]:
        assert label.reason == "split_word_spacing"
        assert label.tokens[0].reference_text == target
        assert label.tokens[0].reference_token_index == 2
    assert result.reference_tokens[2].unit_id == words[2].unit_id
    assert result.reference_tokens[2].continuation_unit_ids == (words[3].unit_id,)
    assert result.accounting["prediction_replace"] == 2
    assert result.accounting["reference_replace"] == 1
    assert not result.accounting["prediction_insert"] and not result.omissions


@pytest.mark.parametrize(
    "issue",
    ["unverified", "missing", "conflict", "duplicate", "parent", "outside", "overlap", "new_line", "rival"],
)
def test_local_split_requires_unique_source_text_and_clear_ownership(issue):
    refs, words, sources = local_split()
    source = sources[0]
    if issue == "missing":
        sources[0] = replace(source, text=None)
    elif issue == "conflict":
        sources[0] = replace(source, text="Auf dem Schießplaz, den Tag")
    elif issue == "duplicate":
        sources[0] = replace(source, text=source.text + " " + source.text)
    elif issue == "parent":
        sources.append(replace(source, region_id="other"))
        words[3] = replace(words[3], source_region_id="other")
    elif issue == "outside":
        sources[0] = replace(source, bbox=(0, 0.1, 0.32, 0.2))
    elif issue == "overlap":
        words[2] = replace(words[2], bbox=(0.21, 0.12, 0.315, 0.18))
    elif issue == "new_line":
        words[3] = replace(words[3], bbox=(0.29, 0.17, 0.365, 0.2))
    elif issue == "rival":
        refs.append(ReferenceRegion("other", 1, "Rival", bbox=words[2].bbox))
    pages = set() if issue == "unverified" else {1}
    result = align_words(refs, words, geometry_pages=pages, source_regions=sources)
    assert all(label.reason != "split_word_spacing" for label in result.labels)


@pytest.mark.parametrize("parts", ["Kegel Kammer", "Kegel Kammer.", "Kegel kammer,", "Keg elKammer,"])
def test_only_a_missing_hyphen_at_the_boundary_can_differ(parts):
    refs, words, sources = local_split("Kegel-Kammer,", parts)
    result = align_words(refs, words, geometry_pages={1}, source_regions=sources)
    assert all(label.reason != "split_word_spacing" for label in result.labels)


def test_accepted_alternative_with_a_real_space_still_matches_separately():
    refs, words = sample()
    refs[0] = replace(refs[0], alternatives=("SEE SECTIO N N BELOW",))
    result = align_words(refs, words, geometry_pages={1})
    assert all(label.correctness == 1 for label in result.labels)
    assert not any(ref.continuation_unit_ids for ref in result.reference_tokens)


@pytest.mark.parametrize("case", ["untrusted", "gap", "rival", "typo", "anchor", "repeated", "code"])
def test_only_unambiguous_splits_in_contiguous_prose_get_a_shared_link(case):
    refs, words = sample()
    if case == "gap":
        words[1] = replace(words[1], bbox=(0.13, 0.12, 0.17, 0.18))
    elif case == "rival":
        refs.append(ReferenceRegion("other", 1, "RIVAL", bbox=words[1].bbox))
    elif case == "typo":
        words[1] = replace(words[1], text="SECTIA")
    elif case == "anchor":
        words[0] = replace(words[0], text="SEA")
    elif case == "repeated":
        refs[0] = replace(refs[0], text=refs[0].text + " SECTION")
    elif case == "code":
        refs[0] = replace(refs[0], category="code")
    result = align_words(refs, words, geometry_pages=set() if case == "untrusted" else {1})
    assert all(label.reason != "split_word_spacing" for label in result.labels)


@pytest.mark.parametrize("identifier", ["@EU_Eurostat", "prc_hicp_manr", "gov_10q_ggdebt"])
def test_missing_underscores_keep_one_error_per_native_word(identifier):
    parts = identifier.split("_")
    refs, words = sample(f"<u>{identifier}</u>", " ".join(parts))
    refs[0] = replace(refs[0], category="page_footer")
    result = align_words(refs, words, geometry_pages={1})
    target = result.reference_tokens[0]
    assert (target.unit_id, *target.continuation_unit_ids) == tuple(w.unit_id for w in words[: len(parts)])
    for label in result.labels[: len(parts)]:
        assert label.correctness == 0 and label.status == "predicted"
        assert label.reason == "missing_underscore"
        assert label.reference_ids == ("r",)
        assert label.tokens[0].reference_text == identifier
    assert result.accounting["incorrect_units"] == result.accounting["prediction_replace"] == len(parts)
    assert result.accounting["reference_replace"] == 1
    assert not result.accounting["prediction_insert"] and not result.omissions


def test_adjacent_identical_handles_are_paired_by_position_in_reverse_reading_order():
    refs, words = sample("@EU_Eurostat", "@EU Eurostat @EU Eurostat")
    refs[0] = replace(refs[0], bbox=(0, 0.1, 0.208, 0.2))
    refs.insert(1, replace(refs[0], region_id="s", bbox=(0.209, 0.1, 0.5, 0.2)))
    words[:4] = words[2:4] + words[:2]
    result = align_words(refs, words, geometry_pages={1})
    assert [label.reference_ids for label in result.labels[:4]] == [("s",), ("s",), ("r",), ("r",)]
    assert [t.unit_id for t in result.reference_tokens[:2]] == ["w0", "w2"]
    assert all(label.correctness == 0 for label in result.labels[:4])


@pytest.mark.parametrize("issue", ["code", "rival", "gap", "typo", "unverified", "subscript", "alternative"])
def test_only_link_missing_literal_underscores_when_all_parts_are_unambiguous(issue):
    refs, words = sample("abc_def", "abc def")
    if issue == "code":
        refs[0] = replace(refs[0], category="code")
    elif issue == "rival":
        refs.append(ReferenceRegion("other", 1, "RIVAL", bbox=words[0].bbox))
    elif issue == "gap":
        words[1] = replace(words[1], bbox=(0.7, 0.12, 0.8, 0.18))
    elif issue == "typo":
        words[0] = replace(words[0], text="ABC")
    elif issue == "subscript":
        refs[0] = replace(refs[0], text="abc<sub>def</sub>")
    elif issue == "alternative":
        refs[0] = replace(refs[0], alternatives=("abc def",))
    result = align_words(refs, words, geometry_pages=set() if issue == "unverified" else {1})
    assert all(label.reason != "missing_underscore" for label in result.labels)
    if issue == "alternative":
        assert all(label.correctness == 1 for label in result.labels)
