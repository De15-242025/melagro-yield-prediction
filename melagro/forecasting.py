from __future__ import annotations

from datetime import date
from typing import Iterable, Mapping

from .models import ForecastResult


MODEL_VERSION = "transparent_scenario_v1"


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def expected_ndvi(days_after_planting: int) -> float:
    """A transparent potato development reference curve, not a trained model."""

    points = [
        (0, 0.12),
        (20, 0.16),
        (35, 0.30),
        (50, 0.55),
        (65, 0.70),
        (80, 0.72),
        (100, 0.60),
        (125, 0.25),
    ]
    days = max(days_after_planting, 0)
    if days >= points[-1][0]:
        return points[-1][1]
    for (left_day, left_value), (right_day, right_value) in zip(points, points[1:]):
        if left_day <= days <= right_day:
            fraction = (days - left_day) / (right_day - left_day)
            return left_value + fraction * (right_value - left_value)
    return points[0][1]


def build_preliminary_forecast(
    *,
    baseline_yield_t_ha: float,
    observed_ndvi: float,
    planting_date: date,
    observed_on: date,
    observation_count: int,
    has_soil: bool,
    has_weather: bool,
) -> ForecastResult:
    if not 5 <= baseline_yield_t_ha <= 80:
        raise ValueError("Базовая урожайность должна быть от 5 до 80 т/га.")
    if not -1 <= observed_ndvi <= 1:
        raise ValueError("NDVI должен находиться в диапазоне от -1 до 1.")
    days_after_planting = (observed_on - planting_date).days
    if days_after_planting < 0:
        raise ValueError("Дата NDVI не может быть раньше даты посадки.")

    reference_ndvi = expected_ndvi(days_after_planting)
    adjustment = _clamp((observed_ndvi - reference_ndvi) * 0.35, -0.12, 0.12)
    estimate = baseline_yield_t_ha * (1 + adjustment)

    score = 20 + min(max(observation_count, 0) * 6, 30)
    if has_soil:
        score += 8
    if has_weather:
        score += 8
    score = min(score, 66)  # An unvalidated scenario cannot receive a high score.
    quality_label = "средняя полнота данных" if score >= 55 else "низкая полнота данных"

    interval_fraction = 0.32 - min(observation_count, 6) * 0.012
    if has_soil:
        interval_fraction -= 0.015
    if has_weather:
        interval_fraction -= 0.025
    interval_fraction = _clamp(interval_fraction, 0.22, 0.35)

    factors = [
        f"NDVI на {days_after_planting}-й день после посадки: {observed_ndvi:.3f}",
        f"Ориентир NDVI для этой стадии: {reference_ndvi:.3f}",
        f"Поправка к базовому сценарию: {adjustment * 100:+.1f}%",
    ]
    if not has_weather:
        factors.append("Погода конкретного поля пока не сопоставлена.")
    if not has_soil:
        factors.append("Для выбранного поля нет подтверждённого анализа почвы.")
    factors.append("Формула не обучена на исторической выборке и требует калибровки.")

    return ForecastResult(
        estimate_t_ha=round(estimate, 2),
        lower_t_ha=round(estimate * (1 - interval_fraction), 2),
        upper_t_ha=round(estimate * (1 + interval_fraction), 2),
        baseline_t_ha=round(baseline_yield_t_ha, 2),
        expected_ndvi=round(reference_ndvi, 4),
        observed_ndvi=round(observed_ndvi, 4),
        ndvi_adjustment_pct=round(adjustment * 100, 2),
        data_quality_score=score,
        data_quality_label=quality_label,
        model_version=MODEL_VERSION,
        factors=factors,
    )


def model_readiness(actual_yields: Iterable[Mapping[str, object]]) -> dict[str, object]:
    rows = list(actual_yields)
    fields = {str(row["field_id"]) for row in rows}
    seasons = {int(row["season"]) for row in rows}
    ready = len(rows) >= 30 and len(seasons) >= 3 and len(fields) >= 4
    return {
        "actual_count": len(rows),
        "field_count": len(fields),
        "season_count": len(seasons),
        "ready": ready,
        "message": (
            "Можно переходить к сравнению моделей."
            if ready
            else "Для первой проверяемой модели нужно не менее 30 подтверждённых примеров, 3 сезонов и 4 полей."
        ),
    }
