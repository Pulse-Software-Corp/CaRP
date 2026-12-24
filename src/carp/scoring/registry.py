import json
from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from carp.scoring.parsebench2 import adapter as parsebench2
from carp.scoring.pulse import adapter as pulse
from carp.scoring.report import ScoreSummary


@dataclass(frozen=True)
class Scorer:
    description: str
    score: Callable[..., ScoreSummary]
    add_options: Callable[[ArgumentParser], None] | None = None


SCORERS = {
    "pulse": Scorer("Pulse element JSON accuracy", pulse.score, pulse.add_options),
    "parsebench-2": Scorer("Pinned ParseBench 2 evaluation", parsebench2.score, parsebench2.add_options),
}


def run_score(name: str, truth: Path, predictions: Path, report_dir: Path, **options) -> dict:
    scorer = SCORERS[name]
    for path in (truth, predictions):
        if not path.exists():
            raise ValueError(f"Scoring input does not exist: {path}")
    directory = report_dir / name
    if directory.exists():
        raise FileExistsError(f"Scorer report already exists: {directory}")
    report_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=report_dir, prefix=f".{name}-") as temporary:
        staged = Path(temporary)
        summary = scorer.score(truth, predictions, staged, **options)
        report = {"schema_version": 1, "scorer": name, **asdict(summary)}
        (staged / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged.rename(directory)
    return report
