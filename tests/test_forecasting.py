from datetime import date

from melagro.forecasting import build_preliminary_forecast, expected_ndvi, model_readiness


def test_expected_ndvi_interpolates_reference_curve():
    assert expected_ndvi(0) == 0.12
    assert expected_ndvi(50) == 0.55
    assert 0.16 < expected_ndvi(25) < 0.30


def test_forecast_adjustment_is_bounded_and_interval_is_wide():
    result = build_preliminary_forecast(
        baseline_yield_t_ha=30,
        observed_ndvi=1,
        planting_date=date(2026, 5, 1),
        observed_on=date(2026, 6, 20),
        observation_count=6,
        has_soil=True,
        has_weather=False,
    )
    assert result.ndvi_adjustment_pct <= 12
    assert result.lower_t_ha < result.estimate_t_ha < result.upper_t_ha
    assert result.data_quality_score <= 66


def test_model_readiness_requires_history():
    assert model_readiness([])["ready"] is False
