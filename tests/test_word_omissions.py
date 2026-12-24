from collections import Counter
from dataclasses import replace

import pytest

from carp import word_alignment as w
from carp import word_omissions
from carp.word_joins import align_words


def sample(heading):
    regions, words, sources = [], [], []
    if heading:
        text = "TRADES IN PAPER, &c."
        figure = (0.12, 0.1, 0.83, 0.77)
        box = (0.21, 0.67, 0.81, 0.77)
        regions.extend(
            [
                w.ReferenceRegion("fig", 1, "", "figure", figure),
                w.ReferenceRegion("r", 1, text, "section_header", box),
            ]
        )
        sources.extend(
            [w.SourceRegion("fig", 1, figure, ""), w.SourceRegion("head", 1, (0.205, 0.66, 0.81, 0.77), text)]
        )
        for i, (word, bbox) in enumerate(
            zip(
                text.split(),
                [
                    (0.2, 0.71, 0.47, 0.75),
                    (0.48, 0.73, 0.55, 0.77),
                    (0.57, 0.71, 0.73, 0.746),
                    (0.74, 0.67, 0.82, 0.71),
                ],
                strict=True,
            )
        ):
            words.append(w.NativeWord(str(i), 1, word, bbox))
    else:
        regions.append(w.ReferenceRegion("r", 1, "4321\nA XX", "paragraph", (0.95, 0.91, 0.99, 0.96)))
        words.append(w.NativeWord("num", 1, "4321", (0.95, 0.91, 0.983, 0.93)))
    for i, name in enumerate(("Spring", "Summer", "Autumn", "Winter")):
        box = (0.02, 0.3 + i * 0.1, 0.08, 0.35 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box))
        if heading:
            sources.append(w.SourceRegion(name, 1, box, name))
    if not heading:
        regions.append(regions.pop(0))
        words.append(words.pop(0))
        words.insert(-1, w.NativeWord("extra", 1, "OtherWords", (0.3, 0.2, 0.45, 0.23)))
    return regions, words, sources


@pytest.mark.parametrize("heading", [True, False])
def test_link_without_overwriting_other_predictions_or_omissions(heading):
    regions, words, sources = sample(heading)
    args = dict(source_regions=sources or None, geometry_pages={1})
    before = w.align_words(regions, words, **args)
    after = align_words(regions, words, **args)
    i = 3 if heading else len(words) - 1
    assert before.labels[i].status == "spurious"
    assert after.labels[i].correctness == 1 and after.labels[i].reference_ids == ("r",)
    assert after.labels[:i] + after.labels[i + 1 :] == before.labels[:i] + before.labels[i + 1 :]
    assert after.source_assignments == before.source_assignments
    assert after.accounting["correct_units"] == before.accounting["correct_units"] + 1
    assert after.accounting["prediction_insert"] == before.accounting["prediction_insert"] - 1
    assert after.accounting["reference_delete"] == before.accounting["reference_delete"] - 1
    assert [r.text for r in after.omissions] == ([] if heading else ["A", "XX"])


@pytest.mark.parametrize(
    "issue",
    [
        "bad_source",
        "duplicate_source",
        "overlap",
        "wrong_order",
        "wrong_line",
        "duplicate_number",
        "unverified",
        "uncertain",
        "conflict",
    ],
)
def test_rejected_word_keeps_both_original_ledgers(issue):
    heading = issue in ("bad_source", "duplicate_source", "overlap", "wrong_order")
    regions, words, sources = sample(heading)
    result = w.align_words(regions, words, source_regions=sources or None, geometry_pages={1})
    labels, refs, counts = list(result.labels), list(result.reference_tokens), Counter(result.accounting)
    if issue == "bad_source":
        sources[1] = replace(sources[1], text="TRADES IN PAPER, &C.")
    elif issue == "duplicate_source":
        sources.append(replace(sources[1], region_id="another"))
    elif issue == "overlap":
        regions[0] = replace(regions[0], category="text", text="nearby text")
    elif issue == "wrong_order":
        words[1], words[2] = words[2], words[1]
    elif issue == "wrong_line":
        words[-1] = replace(words[-1], bbox=(0.95, 0.935, 0.983, 0.955))
    elif issue == "duplicate_number":
        words[-2] = replace(words[-2], text="4321")
    elif issue == "uncertain":
        regions[-1] = replace(regions[-1], uncertain=True)
    elif issue == "conflict":
        regions.append(replace(regions[-1], region_id="other"))
    word_omissions.recover(
        regions, words, sources, set() if issue == "unverified" else {1}, labels, refs, counts
    )
    assert tuple(labels) == result.labels
    assert tuple(refs) == result.reference_tokens
    assert counts == result.accounting


@pytest.mark.parametrize(
    "issue", [None, "other_parent", "different_source", "rival", "wrong_line", "uncertain", "duplicate"]
)
def test_clipped_last_word_after_split_prefix(issue):
    text = "LONDON.—1890.—Press of Little River Road 17."
    regions, words, sources = [], [], []
    for i, name in enumerate(("Spring", "Summer", "Autumn", "Winter")):
        box = (0.02, 0.3 + i * 0.1, 0.08, 0.35 + i * 0.1)
        regions.append(w.ReferenceRegion(name, 1, name, bbox=box))
        words.append(w.NativeWord(name, 1, name, box, name))
        sources.append(w.SourceRegion(name, 1, box, name))
    regions.append(w.ReferenceRegion("r", 1, text, "page_footer", (0.1, 0.9, 0.806, 0.92)))
    sources.append(w.SourceRegion("s", 1, (0.1, 0.9, 0.84, 0.92), text))
    for i, (t, x, xx) in enumerate(
        zip(
            "LONDON. 1890. Press of Little River Road 17.".split(),
            (0.1, 0.23, 0.32, 0.43, 0.49, 0.60, 0.7, 0.8),
            (0.22, 0.31, 0.42, 0.48, 0.59, 0.69, 0.79, 0.84),
            strict=True,
        )
    ):
        words.append(w.NativeWord(f"w{i}", 1, t, (x, 0.9, xx, 0.92), "s"))

    args = dict(source_regions=sources, geometry_pages={1})
    before = w.align_words(regions, words, **args)
    assert before.labels[-1].status == "spurious"
    if issue is None:
        after = align_words(regions, words, **args)
        assert after.labels[-1].correctness == 1
        assert after.reference_tokens[-1].unit_id == words[-1].unit_id
        assert after.labels[:-1] == before.labels[:-1]
        assert after.reference_tokens[:-1] == before.reference_tokens[:-1]
        assert after.source_assignments == before.source_assignments
        assert not after.omissions
        return
    labels, refs, counts = list(before.labels), list(before.reference_tokens), Counter(before.accounting)
    if issue == "other_parent":
        words[-1] = replace(words[-1], source_region_id="other")
    elif issue == "different_source":
        sources[-1] = replace(sources[-1], text=text.replace("Road", "ROAD"))
    elif issue == "rival":
        regions.append(replace(regions[-1], region_id="other", bbox=words[-1].bbox))
    elif issue == "wrong_line":
        words[-1] = replace(words[-1], bbox=(0.8, 0.92, 0.84, 0.94))
    elif issue == "uncertain":
        regions[-1] = replace(regions[-1], uncertain=True)
    elif issue == "duplicate":
        labels[0] = replace(labels[0], tokens=labels[-1].tokens)
    prior = labels.copy()
    word_omissions.recover(regions, words, sources, {1}, labels, refs, counts)
    assert prior == labels
    assert tuple(refs) == before.reference_tokens
    assert counts == before.accounting


def test_lone_word_inside_illustrated_heading_keeps_its_own_credit():
    regions, words, _ = sample(True)
    words = [words[2], *words[4:]]
    before = w.align_words(regions, words, geometry_pages={1})
    assert before.labels[0].reason == "excluded_reference_region"
    after = align_words(regions, words, geometry_pages={1})
    assert after.labels[0].correctness == 1
    assert after.labels[0].reference_ids == ("r",)
    assert after.labels[0].tokens[0].reference_token_index == 2
    assert after.labels[1:] == before.labels[1:]
    assert [r.text for r in after.omissions] == ["TRADES", "IN", "&c."]
    assert after.accounting["labeled_units"] == after.accounting["correct_units"] == len(words)
    assert all(after.accounting[k] == 0 for k in ("unknown_units", "prediction_unknown", "prediction_insert"))


@pytest.mark.parametrize("issue", ["uncertain", "label", "duplicate", "clipped", "rival", "unverified"])
def test_ambiguous_illustrated_heading_stays_excluded(issue):
    regions, words, _ = sample(True)
    words = [words[2], *words[4:]]
    if issue == "uncertain":
        regions[0] = replace(regions[0], uncertain=True)
    elif issue == "label":
        regions[0] = replace(regions[0], text="label")
    elif issue == "duplicate":
        regions[1] = replace(regions[1], text="PAPER, IN PAPER, &c.")
    elif issue == "clipped":
        words[0] = replace(words[0], bbox=(0.57, 0.64, 0.73, 0.74))
    elif issue == "rival":
        regions.append(replace(regions[0], region_id="other"))
    opts = dict(geometry_pages=set() if issue == "unverified" else {1})
    before = w.align_words(regions, words, **opts)
    assert align_words(regions, words, **opts).labels[0] == before.labels[0]
