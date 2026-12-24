from pathlib import Path
from threading import Event

from carp.scoring.pulse.aggregation import overall, run_overall, run_scores
from carp.scoring.pulse.elements import Unreadable
from carp.scoring.pulse.interfaces import GradingStopped, ItemScores, OutputExpired
from carp.scoring.pulse.parse_grader import ITEMS, ParseGrader

SOURCE_REVISION = "carp-pulse-v1"
RUBRIC = tuple(ITEMS)
DEFAULT_WEIGHTS = {item: 12 if index == 0 else 11 for index, item in enumerate(RUBRIC)}

__all__ = [
    "DEFAULT_WEIGHTS",
    "RUBRIC",
    "SOURCE_REVISION",
    "GradingStopped",
    "ItemScores",
    "OutputExpired",
    "ParseGrader",
    "Unreadable",
    "grade_parse",
    "overall",
    "run_overall",
    "run_scores",
]


def grade_parse(truth: str | Path, output: str | Path, *, stop: Event | None = None) -> ItemScores:
    return ParseGrader().grade(Path(truth), Path(output), stop if stop is not None else Event())
