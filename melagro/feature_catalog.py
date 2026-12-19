from __future__ import annotations


FEATURE_LABELS: dict[str, str] = {
    "soil_ph": "Кислотность почвы, pH",
    "soil_humus_pct": "Гумус, %",
    "soil_phosphorus_mg_kg": "Фосфор, мг/кг",
    "soil_potassium_mg_kg": "Калий, мг/кг",
    "soil_calcium": "Кальций",
    "soil_magnesium": "Магний",
    "soil_sulfur": "Сера",
    "weather_temperature_mean_c": "Средняя температура, °C",
    "weather_precipitation_mm": "Осадки за период, мм",
    "weather_humidity_mean_pct": "Средняя влажность воздуха, %",
    "applications_count": "Количество применённых препаратов",
    "fertilizer_dose_kg_ha": "Сумма дозировок, кг/га",
    "liquid_products_dose_l_ha": "Сумма дозировок, л/га",
    "emergence_actual_pct": "Фактические всходы, %",
    "soil_moisture_pct": "Влажность почвы, %",
    "soil_temperature_c": "Температура почвы, °C",
    "irrigation_mm": "Полив за сезон, мм",
    "planting_depth_cm": "Глубина посадки, см",
}

LABEL_TO_FEATURE = {label: name for name, label in FEATURE_LABELS.items()}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name)
