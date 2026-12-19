from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd


TEMPLATE_COLUMNS = [
    "Поле",
    "Сезон",
    "Сорт",
    "Убрано, га",
    "Валовой сбор, т",
    "Урожайность, т/га",
]


def template_csv() -> bytes:
    example = pd.DataFrame(
        [["10", 2026, "ВР 808", 53.3, 0, 0]],
        columns=TEMPLATE_COLUMNS,
    )
    return example.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")


def _normal(value: Any) -> str:
    return re.sub(r"[^а-яa-z0-9/]+", "", str(value).strip().lower().replace("ё", "е"))


def _number(value: Any) -> float | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    try:
        return float(str(value).replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def _column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> Any | None:
    normalized = {_normal(column): column for column in frame.columns}
    for alias in aliases:
        if _normal(alias) in normalized:
            return normalized[_normal(alias)]
    return None


def parse_actual_yields(name: str, data: bytes, valid_field_ids: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
    suffix = Path(name).suffix.lower()
    if suffix == ".xlsx":
        frame = pd.read_excel(BytesIO(data), engine="openpyxl")
    elif suffix == ".csv":
        frame = pd.read_csv(BytesIO(data), sep=None, engine="python")
    else:
        raise ValueError("Поддерживаются только CSV и XLSX.")

    columns = {
        "field_id": _column(frame, ("Поле", "Номер поля", "field_id")),
        "season": _column(frame, ("Сезон", "Год", "season")),
        "variety": _column(frame, ("Сорт", "variety")),
        "area": _column(frame, ("Убрано, га", "Убранная площадь, га", "Площадь, га")),
        "gross": _column(frame, ("Валовой сбор, т", "Валовой сбор, тонн", "gross_tonnes")),
        "yield": _column(frame, ("Урожайность, т/га", "Урожайность", "yield_t_ha")),
    }
    required = [name for name in ("field_id", "season", "area") if columns[name] is None]
    if columns["gross"] is None and columns["yield"] is None:
        required.append("валовой сбор или урожайность")
    if required:
        raise ValueError("Не найдены обязательные столбцы: " + ", ".join(required) + ".")

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, row in frame.iterrows():
        raw_field = str(row[columns["field_id"]]).strip()
        field_match = re.search(r"\d+(?:/\d+)?", raw_field)
        field_id = field_match.group(0) if field_match else raw_field
        try:
            season = int(float(str(row[columns["season"]]).replace(",", ".")))
        except (TypeError, ValueError):
            errors.append(f"Строка {index + 2}: неверный сезон.")
            continue
        area = _number(row[columns["area"]])
        gross = _number(row[columns["gross"]]) if columns["gross"] is not None else None
        yield_value = _number(row[columns["yield"]]) if columns["yield"] is not None else None
        if field_id not in valid_field_ids:
            errors.append(f"Строка {index + 2}: поле «{raw_field}» отсутствует в справочнике.")
            continue
        if not area or area <= 0:
            errors.append(f"Строка {index + 2}: убранная площадь должна быть больше нуля.")
            continue
        if (gross is None or gross <= 0) and (yield_value is None or yield_value <= 0):
            errors.append(f"Строка {index + 2}: укажите валовой сбор или урожайность.")
            continue
        if yield_value is None or yield_value <= 0:
            yield_value = float(gross) / area
        if gross is None or gross <= 0:
            gross = yield_value * area
        variety = str(row[columns["variety"]]).strip() if columns["variety"] is not None else ""
        records.append(
            {
                "field_id": field_id,
                "season": season,
                "variety": variety,
                "harvested_area_ha": float(area),
                "gross_tonnes": float(gross),
                "yield_t_ha": float(yield_value),
            }
        )
    return records, errors
