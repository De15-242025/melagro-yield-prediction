from __future__ import annotations

import math
import re
import tempfile
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Sequence

from .models import NdviObservation


class NdviError(ValueError):
    """Raised when an NDVI upload is incomplete or inconsistent."""


def _number(value: Any, label: str) -> float:
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError) as exc:
        raise NdviError(f"Поле {label} содержит нечисловое значение: {value!r}") from exc


def calculate_nested_zones(zone_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Convert cumulative nested zones into disjoint areas and a weighted NDVI."""

    rows = sorted(zone_rows, key=lambda item: int(item["zone"]))
    if not rows:
        raise NdviError("В Shapefile не найдено ни одной зоны NDVI.")

    warnings: list[str] = []
    result_zones: list[dict[str, Any]] = []
    weighted_sum = 0.0

    for index, row in enumerate(rows):
        zone = int(row["zone"])
        cumulative_area = float(row["cumulative_area_ha"])
        next_area = float(rows[index + 1]["cumulative_area_ha"]) if index + 1 < len(rows) else 0.0
        delta = cumulative_area - next_area
        tolerance = max(cumulative_area * 0.001, 0.01)
        if delta < -tolerance:
            raise NdviError(
                f"Площади вложенных зон нарушены: зона {zone} меньше следующей зоны."
            )
        if delta < 0:
            warnings.append(f"Небольшая погрешность площади зоны {zone} была округлена до нуля.")
        effective_area = max(delta, 0.0)
        ndvi = float(row["ndvi"])
        weighted_sum += effective_area * ndvi
        result_zones.append(
            {
                "zone": zone,
                "cumulative_area_ha": round(cumulative_area, 4),
                "effective_area_ha": round(effective_area, 4),
                "ndvi": round(ndvi, 6),
                "feature_count": int(row.get("feature_count", 0)),
            }
        )

    field_area = float(rows[0]["cumulative_area_ha"])
    if field_area <= 0:
        raise NdviError("Расчётная площадь поля равна нулю.")

    mean_ndvi = weighted_sum / field_area
    low_area = sum(item["effective_area_ha"] for item in result_zones if item["zone"] <= 2)
    return {
        "field_area_ha": field_area,
        "mean_ndvi": mean_ndvi,
        "low_zone_share": low_area / field_area,
        "zones": result_zones,
        "warnings": warnings,
    }


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for item in archive.infolist():
        target = (destination / item.filename).resolve()
        if root != target and root not in target.parents:
            raise NdviError("ZIP содержит небезопасный путь.")
        if not item.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("wb") as output:
                output.write(source.read())


def _upload_name(upload: Any) -> str:
    name = getattr(upload, "name", "upload.bin")
    return Path(str(name)).name


def _upload_bytes(upload: Any) -> bytes:
    if hasattr(upload, "getvalue"):
        return bytes(upload.getvalue())
    data = upload.read()
    return bytes(data)


def _materialize_uploads(uploads: Sequence[Any], destination: Path) -> None:
    if not uploads:
        raise NdviError("Загрузите ZIP либо комплект .shp, .shx, .dbf и .prj.")

    if len(uploads) == 1 and _upload_name(uploads[0]).lower().endswith(".zip"):
        archive_path = destination / "ndvi.zip"
        archive_path.write_bytes(_upload_bytes(uploads[0]))
        try:
            with zipfile.ZipFile(archive_path) as archive:
                _safe_extract(archive, destination)
        except zipfile.BadZipFile as exc:
            raise NdviError("Файл не является корректным ZIP-архивом.") from exc
        return

    for upload in uploads:
        name = _upload_name(upload)
        if not re.fullmatch(r"[\w .()\-]+", name, re.UNICODE):
            raise NdviError(f"Недопустимое имя файла: {name}")
        (destination / name).write_bytes(_upload_bytes(upload))


def _find_shapefile(root: Path) -> tuple[Path, Path, Path, Path]:
    shapefiles = sorted(root.rglob("*.shp"))
    if not shapefiles:
        raise NdviError("Не найден файл .shp.")
    if len(shapefiles) > 1:
        named = [item for item in shapefiles if item.stem.lower() == "ndvi"]
        if len(named) != 1:
            raise NdviError("В загрузке найдено несколько Shapefile. Загружайте одну дату за раз.")
        shp_path = named[0]
    else:
        shp_path = shapefiles[0]

    components = []
    for suffix in (".dbf", ".shx", ".prj"):
        candidate = shp_path.with_suffix(suffix)
        if not candidate.exists():
            alternatives = list(shp_path.parent.glob(f"*{suffix}"))
            if len(alternatives) == 1:
                candidate = alternatives[0]
            else:
                raise NdviError(f"Не найден обязательный файл {suffix}.")
        components.append(candidate)
    return shp_path, components[0], components[1], components[2]


def _area_transformer(source_crs: Any, bounds: tuple[float, float, float, float]) -> tuple[Any, Any]:
    from pyproj import CRS, Transformer

    if source_crs.is_geographic:
        longitude = (bounds[0] + bounds[2]) / 2
        latitude = (bounds[1] + bounds[3]) / 2
        zone = max(1, min(60, int(math.floor((longitude + 180) / 6) + 1)))
        epsg = (32600 if latitude >= 0 else 32700) + zone
        target_crs = CRS.from_epsg(epsg)
    else:
        target_crs = source_crs
    return Transformer.from_crs(source_crs, target_crs, always_xy=True), target_crs


def analyze_ndvi_upload(
    uploads: Sequence[Any],
    field_id: str,
    observed_on: date,
    expected_area_ha: float | None = None,
) -> NdviObservation:
    import shapefile
    from pyproj import CRS
    from shapely.geometry import shape as shapely_shape
    from shapely.ops import transform as shapely_transform

    with tempfile.TemporaryDirectory(prefix="melagro_ndvi_") as temporary:
        root = Path(temporary)
        _materialize_uploads(uploads, root)
        shp_path, _dbf_path, _shx_path, prj_path = _find_shapefile(root)

        try:
            source_crs = CRS.from_wkt(prj_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise NdviError("Не удалось прочитать систему координат из .prj.") from exc

        try:
            reader = shapefile.Reader(str(shp_path), encoding="cp1251")
        except Exception as exc:
            raise NdviError(f"Не удалось открыть Shapefile: {exc}") from exc

        field_names = [item[0] for item in reader.fields[1:]]
        lookup = {name.upper(): name for name in field_names}
        if "ZONE" not in lookup or "NDVI" not in lookup:
            reader.close()
            raise NdviError("В DBF должны присутствовать столбцы ZONE и NDVI.")

        bounds = tuple(float(value) for value in reader.bbox)
        transformer, area_crs = _area_transformer(source_crs, bounds)
        grouped: dict[int, dict[str, float | int]] = defaultdict(
            lambda: {"area": 0.0, "weighted": 0.0, "count": 0}
        )
        invalid_count = 0

        try:
            for shape_record in reader.iterShapeRecords():
                record = dict(zip(field_names, list(shape_record.record), strict=True))
                zone = int(_number(record[lookup["ZONE"]], "ZONE"))
                ndvi = _number(record[lookup["NDVI"]], "NDVI")
                geometry = shapely_shape(shape_record.shape.__geo_interface__)
                if not geometry.is_valid:
                    geometry = geometry.buffer(0)
                    invalid_count += 1
                projected = shapely_transform(transformer.transform, geometry)
                area_ha = projected.area / 10_000.0
                stats = grouped[zone]
                stats["area"] = float(stats["area"]) + area_ha
                stats["weighted"] = float(stats["weighted"]) + area_ha * ndvi
                stats["count"] = int(stats["count"]) + 1
            record_count = len(reader)
        finally:
            reader.close()

        zone_rows = []
        for zone, stats in grouped.items():
            area = float(stats["area"])
            if area <= 0:
                continue
            zone_rows.append(
                {
                    "zone": zone,
                    "cumulative_area_ha": area,
                    "ndvi": float(stats["weighted"]) / area,
                    "feature_count": int(stats["count"]),
                }
            )

        calculated = calculate_nested_zones(zone_rows)
        warnings = list(calculated["warnings"])
        if invalid_count:
            warnings.append(f"Исправлено некорректных геометрий: {invalid_count}.")
        if expected_area_ha:
            difference = abs(calculated["field_area_ha"] - expected_area_ha) / expected_area_ha
            if difference > 0.05:
                warnings.append(
                    "Площадь NDVI-контура отличается от площади выбранного поля более чем на 5%."
                )

        return NdviObservation(
            field_id=str(field_id),
            observed_on=observed_on,
            field_area_ha=round(calculated["field_area_ha"], 4),
            mean_ndvi=round(calculated["mean_ndvi"], 6),
            low_zone_share=round(calculated["low_zone_share"], 6),
            zones=calculated["zones"],
            crs=f"{source_crs.to_string()} → {area_crs.to_string()}",
            bbox=bounds,
            record_count=record_count,
            warnings=warnings,
        )
