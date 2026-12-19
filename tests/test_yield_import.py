from __future__ import annotations

from io import BytesIO

import pandas as pd

from melagro.yield_import import parse_actual_yields


def test_bulk_actual_yield_calculates_missing_yield():
    stream = BytesIO()
    pd.DataFrame(
        [{"Поле": "Поле 10", "Сезон": 2026, "Сорт": "ВР", "Убрано, га": 50, "Валовой сбор, т": 1500}]
    ).to_excel(stream, index=False, engine="openpyxl")
    records, errors = parse_actual_yields("факт.xlsx", stream.getvalue(), {"10"})
    assert errors == []
    assert records[0]["yield_t_ha"] == 30
