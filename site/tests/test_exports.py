import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import documents
    import rankings

    return documents, rankings


def test_rankings_change_only_the_full_corpus_document_means(tmp_path, scripts):
    docs, rankings = scripts
    snapshot = {
        "parsers": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
        "corpus": {"documents": 1, "pages": 2},
        "wordProviders": [{"id": "other"}],
    }
    intervals = tmp_path / "intervals.csv"
    intervals.write_text(
        "provider,cohort,documents,pages,estimate\na,all,1,2,82.9\nb,all,1,2,82.901\na,control,1,2,84\n"
    )
    updated = rankings.refresh(snapshot, intervals)
    assert [r["parseQuality"] for r in updated["parsers"]] == [82.901, 82.9]
    assert updated["wordProviders"] == snapshot["wordProviders"]
    scores = tmp_path / "scores.csv"
    scores.write_text("example_id,provider,carp_parse_score\nd,a,82.9\nd,b,82.901\n")
    assert set(docs.grades(scores, updated)) == {"d"}
    scores.write_text(scores.read_text().replace("82.901", "82.9"))
    with pytest.raises(ValueError, match="disagree"):
        docs.grades(scores, updated)
    intervals.write_text(intervals.read_text().replace("b,all", "a,all"))
    with pytest.raises(ValueError, match="exactly one"):
        rankings.refresh(snapshot, intervals)


def test_explorer_uses_only_one_to_one_block_links_and_retains_zero_scores(monkeypatch, scripts):
    docs, _ = scripts
    sample = {"id": "x", "category": "text", "bbox": [0, 0, 1000, 1000], "text": "A", "uncertain": False}
    annotation = {"example_id": "d", "pages": [{"page_number": 1, "regions": [sample]}]}

    def label(*args, on_blocks, on_words):
        element = dict(content="B", bbox=[0, 0, 1, 0, 1, 1, 0, 1], category="Text")
        matched = dict(reference_index=0, reason="match", correctness=0)
        split = dict(matched, group_members=[0, 1])
        merged = dict(matched, reference_indices=[0, 1])
        on_blocks("pulse", 1, [element], [0], [matched])
        on_blocks("gpt", 1, [element, element], [0.9, 0.1], [split, split])
        on_blocks("claude", 1, [element], [1], [merged])

    monkeypatch.setattr(docs, "label_document", label)
    readings, _ = docs.comparisons(annotation, None, None)
    one = readings[1]["pulse3"]["regions"][0]
    assert one["confidence"] == one["similarity"] == one["referenceIndex"] == 0
    assert one["box"] == [0, 0, 1, 1]
    for model in ("gpt", "claude"):
        assert all("referenceIndex" not in r for r in readings[1][model]["regions"])


def test_explorer_preserves_word_origins_and_alternative_readings(monkeypatch, scripts):
    docs, _ = scripts
    region = {"id": "x", "category": "text", "bbox": [0, 0, 900, 900], "text": "A", "uncertain": False}
    annotation = {"example_id": "d", "pages": [{"page_number": n, "regions": [region]} for n in (1, 2)]}

    def label(*args, on_blocks, on_words):
        word = SimpleNamespace(unit_id="w", text="B", page=2, bbox=[0, 0, 0.2, 0.2])
        rid = "page:1:region:x"
        for model, reading, text in (("ocr", 0, "A"), ("claude", 1, "B")):
            token = SimpleNamespace(
                page=1, region_id=rid, token_index=0, text=text, unit_id="w", operation="match"
            )
            result = SimpleNamespace(
                labels=[SimpleNamespace(unit_id="w", correctness=reading)],
                trusted_pages=[2],
                selected_readings=[(1, rid, reading)],
                reference_tokens=[token],
            )
            on_words(model, [word], {"w": 0}, result)

    monkeypatch.setattr(docs, "label_document", label)
    _, words = docs.comparisons(annotation, None, None)
    assert [t["matches"] for t in words[1]["tokens"]] == [{"ocr": 0}, {"claude": 0}]
    assert words[1]["providers"]["ocr"][0]["box"] is None
    assert words[2]["providers"]["ocr"][0]["box"] == [0, 0, 0.2, 0.2]


def test_explorer_publishes_only_a_complete_collection(tmp_path, monkeypatch, scripts):
    docs, _ = scripts
    site = tmp_path / "site"
    target = site / "public/collection"
    target.parent.mkdir(parents=True)
    monkeypatch.setattr(docs, "SITE", site)
    monkeypatch.setattr(docs, "ProcessPoolExecutor", ThreadPoolExecutor)
    scores = tmp_path / "scores.csv"
    scores.write_text("example_id,provider,carp_parse_score\nd,a,90\n")
    (tmp_path / "LICENSE").write_text("Dataset terms")
    snapshot = {"parsers": [{"id": "a", "parseQuality": 90}], "corpus": {"documents": 1, "pages": 2}}

    def prepare(job):
        key, _, _, _, out = job
        assert not target.exists()
        (out / "pdf" / f"{key}.pdf").write_bytes(b"sample")
        return {"id": key, "pages": 1}

    monkeypatch.setattr(docs, "prepare", prepare)
    docs.write(site / "src/data/results.json", snapshot)
    with pytest.raises(ValueError, match="Incorrect number of pages"):
        docs.build(tmp_path, tmp_path, scores, 1)
    assert not target.exists()
    assert set(site.iterdir()) == {site / "src", site / "public"}

    snapshot["corpus"]["pages"] = 1
    docs.write(site / "src/data/results.json", snapshot)
    docs.build(tmp_path, tmp_path, scores, 1)
    assert set(site.iterdir()) == {site / "src", site / "public"}
    assert json.loads((target / "index.json").read_bytes()) == {"documents": [{"id": "d", "pages": 1}]}
    assert (target / "LICENSE").read_text() == "Dataset terms"
    with pytest.raises(FileExistsError):
        docs.build(tmp_path, tmp_path, scores, 1)
    assert (target / "pdf/d.pdf").read_bytes() == b"sample"


def test_explorer_keeps_partial_documents_out_of_the_ranked_cohort(tmp_path, scripts):
    docs, rankings = scripts
    snapshot = {
        "parsers": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
        "corpus": {"documents": 3, "pages": 4},
        "comparison": {"documents": 1, "pages": 2},
    }
    intervals = tmp_path / "intervals.csv"
    intervals.write_text("provider,cohort,documents,pages,estimate\na,all,1,2,79\nb,all,1,2,87\n")
    scores = tmp_path / "scores.csv"
    scores.write_text(
        "example_id,provider,pages,carp_parse_score\nshared,a,2,79\nshared,b,2,87\n"
        "only_a,a,1,0\nonly_b,b,1,91\n"
    )
    updated = rankings.refresh(snapshot, intervals)
    records = docs.grades(scores, updated)
    assert set(records) == {"shared", "only_a", "only_b"}
    assert set(records["only_b"]) == {"b"}
    assert float(records["only_a"]["a"]["carp_parse_score"]) == 0
    scores.write_text(scores.read_text() + "only_a,b,1,11\n")
    with pytest.raises(ValueError, match="shared comparison"):
        docs.grades(scores, updated)
