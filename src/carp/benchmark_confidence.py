import hashlib
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdf

from carp import word_alignment as wa
from carp import word_joins
from carp.providers.llm_contract import normalized_bbox, word_entry_issue
from carp.study import blocks, statistics, word_positions
from carp.study.annotations import annotation_elements
from carp.study.pdf_positions import page_glyphs

FOLDERS = {
    "gpt": "openai-gpt-6.2-sol",
    "claude": "anthropic-claude-opus-5.5",
    "deepseek": "deepseek-v4.1-flash-1214",
    "kimi": "moonshotai-kimi-k3.1-pro",
    "nemotron": "nvidia-nemotron-3.5-super-vl",
    "ocr": "pulse-ultra-ocr",
    "pulse": "pulse-ultra-3",
}


INCOMPLETE = {
    "kimi": "keep-821e1dc1e91c7415",
    "nemotron": "keep-572b9229cba43f9a",
}


def _read(p):
    return json.loads(p.read_bytes())


def _corners(b):
    if b:
        x, t, r, u = b
        return [x, t, r, t, r, u, x, u]


def _page_info(path):
    glyphs = {}
    valid = []
    with pdf.PdfDocument(path) as doc:
        for i, page in enumerate(doc, 1):
            try:
                if (
                    not page.get_rotation()
                    and page.get_cropbox() == page.get_mediabox()
                    and not any(page.get_cropbox()[:2])
                ):
                    valid.append(i)
                glyphs[i] = page_glyphs(page)
            finally:
                page.close()
    return valid, glyphs


def label_document(
    dataset,
    results,
    key,
    *,
    systems=None,
    on_words=None,
    on_blocks=None,
):
    if not key or Path(key).name != key or key in (".", ".."):
        raise ValueError("Expected a document ID")
    name = key + ".json"
    truth = _read(Path(dataset) / "annotations" / name)
    if truth["example_id"] != key:
        raise ValueError("Mismatched document ID")
    pdf_path = Path(dataset) / "pdfs" / (key + ".pdf")
    with pdf_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != truth["sha256"]:
            raise ValueError(f"{key}: PDF differs from the annotated document.")
    basic, printed = _page_info(pdf_path)
    pages = [p["page_number"] for p in truth["pages"]]
    if pages != list(range(1, len(printed) + 1)):
        raise ValueError("Mismatched PDF and annotation pages")
    refs = {}
    regions = []
    for p in truth["pages"]:
        i = p["page_number"]
        refs[i] = annotation_elements(p, i)
        for r in p["regions"]:
            regions.append(
                wa.ReferenceRegion(
                    f"page:{i}:region:{r['id']}",
                    i,
                    r["text"],
                    r["category"],
                    [v / 1000 for v in r["bbox"]],
                    r.get("uncertain", False),
                    r.get("alternatives", []),
                )
            )
    groups = {}
    if systems is None:
        systems = [model for model in FOLDERS if INCOMPLETE.get(model) != key]
    for model in systems:
        data = _read(Path(results) / FOLDERS[model] / name)
        if data.get("example_id", key) != key:
            raise ValueError("Mismatched prediction ID")
        if model != "pulse" and len(data["pages"]) != len(pages):
            raise ValueError("Missing prediction pages")
        words = []
        conf = {}
        parents = []
        predictions = {i: [] for i in pages}
        block_scores = {i: [] for i in pages}
        if model == "pulse":
            for el in data["elements"]:
                i = el["page"]
                x = {k: el[k] for k in ("page", "category", "content")}
                if el.get("bbox"):
                    x["bbox"] = el["bbox"]
                if el["category"] == "Figure":
                    x["source_category"] = el["source_category"]
                predictions[i].append(x)
                block_scores[i].append(el.get("confidence"))
        elif model == "ocr":
            geometry = []
            for i, p in enumerate(data["pages"], 1):
                if p["page_index"] != i - 1:
                    raise ValueError("Mismatched OCR page index")
                if i in basic and not p["rotation_90_cw"] and not p["skew_deg"]:
                    geometry.append(i)
                for j, w in enumerate(p["words"]):
                    uid = f"/pages/{i - 1}/words/{j}"
                    b = w.get("bbox")
                    if b:
                        b = [v / size for v, size in zip(b, [p["width"], p["height"]] * 2, strict=True)]
                    words.append(wa.NativeWord(uid, i, w["text"], b))
                    conf[uid] = w["confidence"]
        else:
            geometry = pages
            for i, p in enumerate(data["pages"], 1):
                if p["page_number"] != i or p["status"] != "completed":
                    raise ValueError("Incomplete or misordered prediction pages")
                size = p["width"], p["height"]
                for j, block in enumerate(p["blocks"]):
                    rid = f"page:{i}:block:{j}"
                    b = normalized_bbox(block["bbox"], *size)
                    parents.append(wa.SourceRegion(rid, i, b, block["content"]))
                    cat = "Figure" if block["category"] == "Picture" else block["category"]
                    x = dict(page=i, category=cat, content=block["content"])
                    if cat == "Figure":
                        x["source_category"] = cat
                    if b:
                        x["bbox"] = _corners(b)
                    boxes = []
                    tokens = []
                    for n, w in enumerate(block["words"]):
                        uid = f"{rid}:word:{n}"
                        wb = normalized_bbox(w["bbox"], *size)
                        words.append(wa.NativeWord(uid, i, w["text"], wb, rid))
                        if word_entry_issue(w["text"]) is None:
                            conf[uid] = w["confidence"]
                            boxes.append([round(v, 7) for v in wb] if wb else None)
                            tokens.append(w["text"])
                    if boxes and all(boxes):
                        x["support"] = dict(source="word_boxes", boxes=boxes, tokens=tokens)
                    predictions[i].append(x)
                    block_scores[i].append(block["confidence"])
        if model != "ocr":
            groups[model + "_block"] = []
            for i in pages:
                labels = blocks.label_page(
                    refs[i],
                    predictions[i],
                    geometry_eligible=(model != "pulse" or i in basic),
                    page_glyphs=lambda i=i: printed.get(i),
                )
                if on_blocks:
                    on_blocks(model, i, predictions[i], block_scores[i], labels)
                for c, label in zip(block_scores[i], labels, strict=True):
                    groups[model + "_block"].append(
                        [
                            c,
                            label["correctness"],
                            i,
                            -2 if "reference_indices" in label else label["reference_index"],
                        ]
                    )
        if model != "pulse":
            result = word_joins.align_words(
                regions,
                words,
                source_regions=parents,
                annotated_pages=pages,
                geometry_pages=geometry,
                header_glyphs=printed,
                position_resolver=word_positions.make_resolver(regions, printed),
                field_resolver=word_positions.make_field_resolver(regions, printed),
            )
            if on_words:
                on_words(model, words, conf, result)
            groups[model + "_word"] = [
                [conf[label.unit_id], label.correctness, label.page]
                for label in result.labels
                if label.unit_id in conf
            ]
    return groups


def pooled(documents, draws=1000):
    if not documents or any(d.keys() != documents[0].keys() for d in documents):
        raise ValueError("Expected matching confidence streams for every document")
    weights = statistics.weights(len(documents), draws)
    summaries = {}
    for name in documents[0]:
        threshold = 0.95 if name.endswith("_block") else 1.0
        counts = [len(doc[name]) for doc in documents]
        d = np.repeat(np.arange(len(documents)), counts)
        c, y = (
            np.fromiter(
                (np.nan if row[k] is None else row[k] for doc in documents for row in doc[name]),
                dtype=float,
                count=len(d),
            )
            for k in (0, 1)
        )
        valid = np.isfinite(c) & np.isfinite(y)
        scores, support = statistics.reduce_scores(
            d[valid], c[valid], y[valid], weights, tau=threshold, calibration=True
        )
        scores.update(statistics.coverage(d, c, y, weights))
        metrics = {
            key: statistics.summarize(v, support.get(key, int(np.count_nonzero(counts))))
            for key, v in scores.items()
            if not key.startswith("bin_")
        }
        summaries[name] = dict(
            emitted=len(d),
            scored=int(valid.sum()),
            errors=int((y[valid] < threshold).sum()),
            metrics=metrics,
        )
    return summaries
