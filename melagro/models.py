from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any


@dataclass(slots=True)
class NdviObservation:
    field_id: str
    observed_on: date
    field_area_ha: float
    mean_ndvi: float
    low_zone_share: float
    zones: list[dict[str, Any]]
    crs: str
    bbox: tuple[float, float, float, float]
    record_count: int
    source: str = "upload"
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["observed_on"] = self.observed_on.isoformat()
        return value


@dataclass(slots=True)
class ForecastResult:
    estimate_t_ha: float
    lower_t_ha: float
    upper_t_ha: float
    baseline_t_ha: float
    expected_ndvi: float
    observed_ndvi: float
    ndvi_adjustment_pct: float
    data_quality_score: int
    data_quality_label: str
    model_version: str
    factors: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
