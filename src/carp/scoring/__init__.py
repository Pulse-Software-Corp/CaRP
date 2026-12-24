from importlib import import_module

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


def __getattr__(name: str):
    if name in __all__:
        return getattr(import_module("carp.scoring.pulse.api"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
