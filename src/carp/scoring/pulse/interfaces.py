from dataclasses import dataclass

Number = int | float
ItemScores = dict[str, float]


@dataclass(frozen=True)
class GradedElement:
    category: str
    content: str | None = None
    page: int = 1
    bbox: list[float] | None = None
    selected: bool | None = None


class OutputExpired(Exception):
    pass


class GradingStopped(Exception):
    pass
