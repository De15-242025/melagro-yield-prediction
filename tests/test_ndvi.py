import pytest

from melagro.ndvi import NdviError, calculate_nested_zones


def test_nested_zone_weighting_uses_disjoint_areas():
    result = calculate_nested_zones(
        [
            {"zone": 1, "cumulative_area_ha": 100, "ndvi": 0.1},
            {"zone": 2, "cumulative_area_ha": 90, "ndvi": 0.2},
            {"zone": 3, "cumulative_area_ha": 70, "ndvi": 0.3},
            {"zone": 4, "cumulative_area_ha": 40, "ndvi": 0.4},
            {"zone": 5, "cumulative_area_ha": 15, "ndvi": 0.5},
        ]
    )
    assert [item["effective_area_ha"] for item in result["zones"]] == [10, 20, 30, 25, 15]
    assert result["mean_ndvi"] == pytest.approx(0.315)
    assert result["low_zone_share"] == pytest.approx(0.30)


def test_nested_zone_weighting_rejects_increasing_area():
    with pytest.raises(NdviError):
        calculate_nested_zones(
            [
                {"zone": 1, "cumulative_area_ha": 10, "ndvi": 0.2},
                {"zone": 2, "cumulative_area_ha": 20, "ndvi": 0.3},
            ]
        )
