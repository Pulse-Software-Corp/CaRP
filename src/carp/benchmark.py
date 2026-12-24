import csv
import hashlib
import json
import math
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from carp.benchmark_confidence import FOLDERS, INCOMPLETE, label_document, pooled
from carp.collect300 import ANNOTATION_HASHES
from carp.providers.llm import pulse_elements
from carp.scoring.pulse.api import DEFAULT_WEIGHTS, grade_parse, overall
from carp.study.annotations import annotation_elements

SEED = 20261119
DRAWS = 1000
PROVIDERS = {
    "pulse3": ("Pulse Ultra 3", "pulse-ultra-3/elements"),
    "gpt": ("GPT-6.2 Sol", FOLDERS["gpt"]),
    "claude": ("Claude Opus 5.5", FOLDERS["claude"]),
    "deepseek": ("DeepSeek V4.1 Flash", FOLDERS["deepseek"]),
    "kimi": ("Kimi K3.1 Pro", FOLDERS["kimi"]),
    "nemotron": ("Nemotron 3.5 Super VL", FOLDERS["nemotron"]),
}


MAIN = ("pulse3", "gpt", "claude")
MAIN_CONFIDENCE = ("pulse", "ocr", "gpt", "claude")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def key_pages():
    with Path(__file__).with_name("layout-pages.csv").open() as f:
        rows = {(r["example_id"], int(r["page"])) for r in csv.DictReader(f)}
    require(len(rows) == 111 and len({k for k, _ in rows}) == 59, "Invalid layout page list.")
    return rows


def restrict_layout(elements, pages):
    for element in elements:
        if element["page"] not in pages:
            element.pop("bbox", None)
            for field in ("cells", "selection_marks"):
                for part in element.get(field) or []:
                    if isinstance(part, dict):
                        part.pop("bbox", None)
    return elements


def ground_truth(doc, pages):
    return restrict_layout(
        [e for page in doc["pages"] for e in annotation_elements(page, page["page_number"])],
        pages,
    )


def prediction(root, provider, key, n, pages):
    raw = load(root / PROVIDERS[provider][1] / (key + ".json"))
    if provider == "pulse3":
        elements = raw["elements"]
    else:
        require(
            raw["example_id"] == key and raw["page_count"] == n,
            f"{key}: wrong {provider} document or page count.",
        )
        require(
            [p["page_number"] for p in raw["pages"]] == list(range(1, n + 1)),
            f"{key}: missing or unordered {provider} pages.",
        )
        require(
            all(p["status"] == "completed" for p in raw["pages"]), f"{key}: incomplete {provider} output."
        )
        converted = [
            {
                "page_number": p["page_number"],
                "image": {k: p[k] for k in ["width", "height"]},
                "parsed": {"blocks": p["blocks"]},
            }
            for p in raw["pages"]
        ]
        elements = pulse_elements({"status": "completed", "pages": converted})["elements"]
    require(all(1 <= e["page"] <= n for e in elements), f"{key}: invalid {provider} page number.")
    return restrict_layout(elements, pages)


def write_elements(path, elements):
    path.write_text(
        json.dumps(
            {"elements": elements},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )


def grade(job, *, providers=PROVIDERS):
    annotation, results, layout = job
    doc = load(annotation)
    key, n = annotation.stem, doc["page_count"]
    require(doc["example_id"] == key, f"{key}: mismatched annotation ID.")
    require(
        [page["page_number"] for page in doc["pages"]] == list(range(1, n + 1)), f"{key}: invalid page order."
    )
    require(all(1 <= page <= n for page in layout), f"{key}: invalid layout page.")
    rows = []
    with tempfile.TemporaryDirectory() as work:
        ground = Path(work) / "truth.json"
        parsed = Path(work) / "prediction.json"
        write_elements(ground, ground_truth(doc, layout))
        for provider in providers:
            name, _ = PROVIDERS[provider]
            if INCOMPLETE.get(provider) == key:
                continue
            write_elements(parsed, prediction(results, provider, key, n, layout))
            components = grade_parse(ground, parsed)
            require(
                components and set(components) <= set(DEFAULT_WEIGHTS), f"{key}: unexpected score components."
            )
            require(
                all(math.isfinite(value) and 0 <= value <= 1 for value in components.values()),
                f"{key}: invalid document grade.",
            )
            value = 100 * overall(components, DEFAULT_WEIGHTS)
            rows.append(
                dict(
                    example_id=key,
                    provider=provider,
                    model=name,
                    cohort=doc["cohort"],
                    pages=n,
                    geometry_pages=len(layout),
                    carp_parse_score=value,
                    **{k: components.get(k) for k in DEFAULT_WEIGHTS},
                )
            )
    return rows


def quantile(ordered, p):
    position = (len(ordered) - 1) * p
    i = int(position)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (position - i)


def summarize(rows, *, study="paired"):
    providers = MAIN if study == "main" else PROVIDERS
    if study == "paired":
        rows = [row for row in rows if row["example_id"] not in INCOMPLETE.values()]
    total = 300 if study == "main" else 298
    for group, n in (("all", total), ("challenge", total - 50), ("control", 50)):
        rng = random.Random(SEED)
        draws = [[rng.randrange(n) for _ in range(n)] for _ in range(DRAWS)]
        for p in providers:
            model, _ = PROVIDERS[p]
            subset = sorted(
                (r for r in rows if r["provider"] == p and (group == "all" or r["cohort"] == group)),
                key=lambda r: r["example_id"],
            )
            require(len(subset) == n, f"Expected {n} documents in {group}.")
            scores = [r["carp_parse_score"] for r in subset]
            means = sorted(math.fsum(scores[i] for i in draw) / n for draw in draws)
            yield {
                "provider": p,
                "model": model,
                "cohort": group,
                "documents": n,
                "pages": sum(r["pages"] for r in subset),
                "layout_pages": sum(r["geometry_pages"] for r in subset),
                "estimate": math.fsum(scores) / n,
                "lower": quantile(means, 0.025),
                "upper": quantile(means, 0.975),
                "replicates": DRAWS,
                "seed": SEED,
            }


def export(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def roster(benchmark, results, providers=PROVIDERS):
    files = sorted((benchmark / "annotations").glob("*.json"))
    keys = {f.stem for f in files}
    require(len(keys) == 300, "Expected 300 JSON files under the benchmark annotations directory.")
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n".encode())
    require(
        digest.hexdigest() == ANNOTATION_HASHES, "The annotations do not match the pinned CaRP-300 revision."
    )
    for provider in providers:
        _, folder = PROVIDERS[provider]
        found = {f.stem for f in (results / folder).glob("*.json")}
        require(found == keys - {INCOMPLETE.get(provider)}, f"{folder}: unexpected prediction roster.")
    return files


def confidence_rows(benchmark, results, files, workers, *, study="paired"):
    systems = MAIN_CONFIDENCE if study == "main" else tuple(FOLDERS)
    keys = {f.stem for f in files}
    for provider in systems:
        folder = FOLDERS[provider]
        require(
            {f.stem for f in (results / folder).glob("*.json")} == keys - {INCOMPLETE.get(provider)},
            f"{folder}: unexpected confidence roster.",
        )
    if study == "paired":
        files = [f for f in files if f.stem not in INCOMPLETE.values()]
    keys = {f.stem for f in files}
    ordered = sorted(files, key=lambda f: -f.stat().st_size)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(label_document, benchmark, results, f.stem, systems=systems): f.stem for f in ordered
        }
        docs = {}
        for i, future in enumerate(as_completed(jobs), 1):
            docs[jobs[future]] = future.result()
            if i == 1 or i % 25 == 0:
                print(f"Aligned {i} of {len(files)} documents", file=sys.stderr)
    scores = pooled([docs[key] for key in sorted(keys)], draws=DRAWS)
    for name, stream in scores.items():
        provider, level = name.rsplit("_", 1)
        for metric, values in stream["metrics"].items():
            yield {
                "provider": provider,
                "level": level,
                "emitted": stream["emitted"],
                "scored": stream["scored"],
                "errors": stream["errors"],
                "metric": metric,
                **{k: values[k] for k in ("estimate", "lower", "upper", "documents", "defined_draws")},
            }


def run(benchmark: Path, results: Path, output: Path, workers: int, metrics="documents", study="paired"):
    require(study in ("main", "paired"), "Unknown study.")
    require(metrics in ("documents", "confidence", "both"), "Unknown metric group.")
    require(workers >= 1, "Choose at least one worker.")
    require(not output.exists(), "Choose a new output directory.")
    providers = MAIN if study == "main" else tuple(PROVIDERS)
    files = roster(benchmark, results, providers)
    tables = {}
    if metrics != "confidence":
        pages = key_pages()
        require(
            {key for key, _ in pages} <= {f.stem for f in files}, "Unexpected document in layout page list."
        )
        jobs = [(f, results, {p for k, p in pages if k == f.stem}) for f in files]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tables["scores"] = [
                row for group in pool.map(partial(grade, providers=providers), jobs) for row in group
            ]
        tables["intervals"] = list(summarize(tables["scores"], study=study))
    if metrics != "documents":
        tables["confidence"] = list(confidence_rows(benchmark, results, files, workers, study=study))
    output.mkdir(parents=True)
    for name, rows in tables.items():
        export(output / f"{name}.csv", rows)
    return {name: str(output / f"{name}.csv") for name in tables}
