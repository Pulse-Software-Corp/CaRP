import json
import os
import sys
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from carp.scoring.report import ScoreSummary


def add_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent scoring processes, capped by available CPUs and document count (default: 1)",
    )


def _score_pair(pair: tuple[str, Path, Path]) -> dict[str, object]:
    from carp.scoring.pulse.api import (
        DEFAULT_WEIGHTS,
        OutputExpired,
        Unreadable,
        grade_parse,
        overall,
    )

    example_id, reference, prediction = pair
    document: dict[str, object] = {"example_id": example_id}
    if not prediction.is_file():
        document["status"] = "skipped"
        return document
    try:
        metrics = grade_parse(reference, prediction)
    except (OutputExpired, Unreadable, OSError) as error:
        document.update(status="failed", error_type=type(error).__name__)
    else:
        document.update(status="scored", metrics=metrics, overall=overall(metrics, DEFAULT_WEIGHTS))
    return document


def score(truth: Path, predictions: Path, report_dir: Path, *, workers: int = 1) -> ScoreSummary:
    from carp.scoring.pulse.api import (
        RUBRIC,
        SOURCE_REVISION,
        run_overall,
        run_scores,
    )

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if truth.is_dir() and predictions.is_dir():
        names = sorted(path.relative_to(truth) for path in truth.rglob("*.json") if path.is_file())
        pairs = [(name.with_suffix("").as_posix(), truth / name, predictions / name) for name in names]
        if not pairs:
            raise ValueError("Pulse truth directory contains no element JSON files.")
    elif truth.is_file() and predictions.is_file():
        pairs = [(truth.stem, truth, predictions)]
    else:
        raise ValueError("Pulse requires two element JSON files or two directories of element JSON files.")

    worker_count = min(workers, os.cpu_count() or 1, len(pairs))
    if sys.platform == "win32":
        worker_count = min(worker_count, 61)
    if worker_count == 1:
        documents = [_score_pair(pair) for pair in pairs]
    else:
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=get_context("spawn")) as executor:
            documents = list(executor.map(_score_pair, pairs))

    scores = []
    overalls = []
    metric_documents: Counter[str] = Counter()
    coverage: Counter[str] = Counter()
    for document in documents:
        if document["status"] == "scored":
            metrics = document["metrics"]
            scores.append(metrics)
            metric_documents.update(metrics.keys())
            if document["overall"] is not None:
                overalls.append(document["overall"])
        coverage[document["status"]] += 1

    (report_dir / "documents.json").write_text(
        json.dumps({"metric_documents": metric_documents, "documents": documents}, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return ScoreSummary(
        source_revision=SOURCE_REVISION,
        metrics=run_scores(scores, RUBRIC),
        overall=run_overall(overalls),
        scored=coverage["scored"],
        failed=coverage["failed"],
        skipped=coverage["skipped"],
    )
