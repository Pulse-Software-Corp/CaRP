import argparse
import csv
import hashlib
import html
import json
import math
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pypdfium2 as pdfium
from PIL import Image

from carp.benchmark_confidence import label_document

SITE = Path(__file__).resolve().parents[1]
COMPONENTS = (
    "words",
    "numbers",
    "tables",
    "layout",
    "structure",
    "text_styles",
    "formulas",
    "checkboxes",
    "paragraphs",
)


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8"
    )


def grades(scores, snapshot):
    providers = {r["id"]: r["parseQuality"] for r in snapshot["parsers"]}
    docs = defaultdict(dict)
    with scores.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key, model = row["example_id"], row["provider"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or model not in providers or model in docs[key]:
                raise ValueError("Invalid document or duplicate provider in scores")
            docs[key][model] = row
    if len(docs) != snapshot["corpus"]["documents"]:
        raise ValueError("Scores must cover every browsable document")
    comparison = snapshot.get("comparison", snapshot["corpus"])
    common = [row for row in docs.values() if row.keys() == providers.keys()]
    if len(common) != comparison["documents"]:
        raise ValueError("Unexpected number of documents in the shared comparison")
    if all("pages" in next(iter(row.values())) for row in common):
        pages = sum(int(next(iter(row.values()))["pages"]) for row in common)
        if pages != comparison["pages"]:
            raise ValueError("Unexpected number of pages in the shared comparison")
    for model, value in providers.items():
        grades = [float(row[model]["carp_parse_score"]) for row in common]
        if not math.isclose(math.fsum(grades) / len(grades), value, abs_tol=1e-10):
            raise ValueError(f"Document scores disagree with the ranking for {model}")
    return docs


def rectangle(box):
    if not box or len(box) not in (4, 8):
        return None
    if len(box) == 8:
        x, y = box[::2], box[1::2]
        box = [min(x), min(y), max(x), max(y)]
    if 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
        return box
    return None


def plain(text):
    text = re.sub(r"<(?:br\s*/?|/tr|/p|/li|/caption)>", "\n", html.unescape(text or ""), flags=re.I)
    text = re.sub(r"</t[dh]>", "\t", text, flags=re.I)
    return re.sub(r"</?[a-zA-Z][\w-]*(?:\s[^<>]*?)?/?>", "", text).strip()


def comparisons(annotation, dataset, results, *, systems=None):
    readings, words, tokens, index = {}, {}, defaultdict(dict), {}
    for page in annotation["pages"]:
        n = page["page_number"]
        regions = []
        for i, region in enumerate(page["regions"]):
            index[f"page:{n}:region:{region['id']}"] = i
            box = rectangle([v / 1000 for v in region["bbox"]])
            regions.append(
                dict(
                    text=plain(region["text"]),
                    box=box,
                    kind=region["category"],
                    uncertain=region["uncertain"],
                )
            )
        readings[n] = {"reference": {"regions": regions}}
        words[n] = {"providers": {}}

    def blocks(model, n, elements, confidence, labels):
        regions = []
        for element, c, label in zip(elements, confidence, labels, strict=True):
            box = None if label["reason"] == "geometry_frame_not_verified" else rectangle(element.get("bbox"))
            item = dict(text=plain(element["content"]), box=box, kind=element["category"], confidence=c)
            j = label["reference_index"]
            if (
                j is not None
                and label["correctness"] is not None
                and not ("group_members" in label or "reference_indices" in label)
            ):
                item.update(referenceIndex=j, similarity=label["correctness"])
            regions.append(item)
        readings[n]["pulse3" if model == "pulse" else model] = {"regions": regions}

    def align(model, native, confidence, result):
        local = {n: [] for n in words}
        positions, units = {}, {}
        for word, label in zip(native, result.labels, strict=True):
            uid, n = word.unit_id, word.page
            if uid != label.unit_id:
                raise ValueError("Native word order differs from the alignment")
            if uid not in confidence:
                continue
            box = rectangle(word.bbox) if n in result.trusted_pages else None
            positions[n, uid] = len(local[n])
            local[n].append(
                dict(page=n, text=word.text, box=box, correct=label.correctness, confidence=confidence[uid])
            )
            units[uid] = local[n][-1]
        choices = {rid: i for _, rid, i in result.selected_readings}
        for t in result.reference_tokens:
            n, r, i = t.page, index[t.region_id], t.token_index
            a = choices.get(t.region_id, 0)
            token = tokens[n].setdefault(
                (r, a, i, t.text), dict(region=r, reading=a, index=i, text=t.text, matches={}, omitted=[])
            )
            if t.operation == "delete":
                token["omitted"].append(model)
            elif t.unit_id in confidence:
                if (n, t.unit_id) not in positions:
                    positions[n, t.unit_id] = len(local[n])
                    local[n].append({**units[t.unit_id], "box": None})
                token["matches"][model] = positions[n, t.unit_id]
        for n, emitted in local.items():
            words[n]["providers"][model] = emitted

    options = {} if systems is None else {"systems": systems}
    label_document(dataset, results, annotation["example_id"], on_words=align, on_blocks=blocks, **options)
    for n in words:
        words[n]["tokens"] = [token for _, token in sorted(tokens[n].items())]
    return readings, words


def prepare(job):
    key, rows, dataset, results, out = job
    annotation = json.loads((dataset / "annotations" / f"{key}.json").read_bytes())
    pdf = dataset / "pdfs" / f"{key}.pdf"
    with pdf.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != annotation["sha256"] or annotation["example_id"] != key:
        raise ValueError(f"Invalid PDF or annotation for {key}")
    count = annotation["page_count"]
    if any(int(r["pages"]) != count or r["cohort"] != annotation["cohort"] for r in rows.values()):
        raise ValueError(f"Incorrect cohort or page count for {key}")
    credit = annotation["attribution"]
    models = {
        model: {
            "score": float(row["carp_parse_score"]),
            "components": {k: 100 * float(row[k]) for k in COMPONENTS if row[k]},
        }
        for model, row in rows.items()
    }
    summary = dict(
        id=key,
        title=credit["title"],
        source=credit["source"],
        filename=pdf.name,
        pages=count,
        cohort=annotation["cohort"],
        scores={m: r["score"] for m, r in models.items()},
    )
    write(
        out / "details" / f"{key}.json",
        dict(
            **summary,
            models=models,
            sourceUrl=credit["source_url"],
            credit=credit["credit"],
            termsUrl=credit["terms_url"],
            rights=credit["rights"],
            attribution=credit,
        ),
    )
    systems = ["pulse" if name == "pulse3" else name for name in rows]
    readings, words = comparisons(annotation, dataset, results, systems=(*systems, "ocr"))
    folder = out / "page" / key
    folder.mkdir(parents=True)
    shutil.copyfile(pdf, out / "pdf" / pdf.name)
    with pdfium.PdfDocument(pdf) as document:
        if len(document) != count:
            raise ValueError(f"Incorrect PDF length for {key}")
        for n, page in enumerate(document, 1):
            write(out / "readings" / key / f"{n}.json", readings[n])
            write(out / "words" / key / f"{n}.json", words[n])
            bitmap = page.render(scale=2048 / max(page.get_size()))
            with bitmap.to_pil() as image:
                image.save(folder / f"{n}.webp", quality=87, method=3)
                if n == 1:
                    image.thumbnail((400, 480), Image.Resampling.LANCZOS)
                    image.save(out / "thumb" / f"{key}.webp", quality=81)
            bitmap.close()
            page.close()
    return summary


def build(dataset, results, scores, workers):
    snapshot = json.loads((SITE / "src/data/results.json").read_bytes())
    docs = grades(scores, snapshot)
    target = SITE / "public/collection"
    if target.exists():
        raise FileExistsError("Move the previous public/collection directory before rebuilding")
    with TemporaryDirectory(dir=SITE) as tmp:
        out = Path(tmp) / "collection"
        out.mkdir()
        for folder in ("pdf", "thumb"):
            (out / folder).mkdir()
        shutil.copyfile(dataset / "LICENSE", out / "LICENSE")
        jobs = [(key, docs[key], dataset, results, out) for key in sorted(docs)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summaries = list(pool.map(prepare, jobs))
        if sum(s["pages"] for s in summaries) != snapshot["corpus"]["pages"]:
            raise ValueError("Incorrect number of pages")
        write(out / "index.json", {"documents": summaries})
        out.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the read-only public document explorer.")
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(args.benchmark, args.results, args.scores, args.workers)
