from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ConfidenceRecord:
    unit_id: str
    granularity: str
    signal: str
    value: float | None
    text: str | None = None
    page: int | None = None
    bbox: dict | list | None = None
    coordinate_system: str | None = None
    category: str | None = None

    def __post_init__(self) -> None:
        if self.value is not None and (
            isinstance(self.value, bool) or not isfinite(self.value) or not 0 <= self.value <= 1
        ):
            raise ValueError("A numeric confidence must be finite and in [0, 1].")
