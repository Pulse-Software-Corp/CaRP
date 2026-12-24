from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreSummary:
    source_revision: str
    metrics: dict[str, float]
    overall: float | None
    scored: int
    failed: int
    skipped: int
