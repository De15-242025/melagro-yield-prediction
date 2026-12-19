from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import ForecastResult, NdviObservation


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _nullable_float(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(str(value).replace(",", "."))


class Repository:
    def __init__(self, db_path: Path, seed_dir: Path):
        self.db_path = Path(db_path)
        self.seed_dir = Path(seed_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()
        self._seed()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _create_schema(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS fields (
                    field_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    farm TEXT,
                    district TEXT,
                    settlement TEXT,
                    latitude REAL,
                    longitude REAL,
                    ndvi_area_ha REAL,
                    planted_area_ha REAL,
                    azimuth_deg REAL,
                    crop TEXT,
                    variety TEXT,
                    seed_category TEXT,
                    seed_origin TEXT,
                    seed_year INTEGER,
                    planting_date TEXT,
                    seeding_rate_kg_ha REAL,
                    seed_volume_kg REAL,
                    planting_depth_cm TEXT,
                    plant_spacing_m TEXT,
                    irrigation_summary TEXT,
                    previous_2025 TEXT,
                    previous_2024 TEXT,
                    previous_2023 TEXT,
                    reference_yield_t_ha REAL,
                    reference_yield_status TEXT
                );

                CREATE TABLE IF NOT EXISTS soil (
                    field_id TEXT PRIMARY KEY,
                    sampled_on TEXT,
                    ph REAL,
                    humus_pct REAL,
                    phosphorus_mg_kg REAL,
                    potassium_mg_kg REAL,
                    calcium REAL,
                    magnesium REAL,
                    sulfur REAL,
                    source_note TEXT,
                    FOREIGN KEY(field_id) REFERENCES fields(field_id)
                );

                CREATE TABLE IF NOT EXISTS ndvi_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_id TEXT NOT NULL,
                    observed_on TEXT NOT NULL,
                    source TEXT NOT NULL,
                    field_area_ha REAL NOT NULL,
                    mean_ndvi REAL NOT NULL,
                    low_zone_share REAL,
                    zones_json TEXT,
                    crs TEXT,
                    bbox_json TEXT,
                    record_count INTEGER,
                    warnings_json TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(field_id, observed_on, source),
                    FOREIGN KEY(field_id) REFERENCES fields(field_id)
                );

                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_id TEXT NOT NULL,
                    observed_on TEXT NOT NULL,
                    estimate_t_ha REAL NOT NULL,
                    lower_t_ha REAL NOT NULL,
                    upper_t_ha REAL NOT NULL,
                    baseline_t_ha REAL NOT NULL,
                    observed_ndvi REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(field_id) REFERENCES fields(field_id)
                );

                CREATE TABLE IF NOT EXISTS actual_yields (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_id TEXT NOT NULL,
                    season INTEGER NOT NULL,
                    variety TEXT,
                    harvested_area_ha REAL NOT NULL,
                    gross_tonnes REAL NOT NULL,
                    yield_t_ha REAL NOT NULL,
                    harvest_start TEXT,
                    harvest_end TEXT,
                    note TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(field_id, season, variety),
                    FOREIGN KEY(field_id) REFERENCES fields(field_id)
                );

                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_id TEXT,
                    season INTEGER,
                    original_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    stored_path TEXT,
                    summary_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    field_id TEXT NOT NULL,
                    season INTEGER NOT NULL,
                    feature_name TEXT NOT NULL,
                    feature_value REAL NOT NULL,
                    source_category TEXT NOT NULL,
                    source_upload_id INTEGER,
                    created_at TEXT NOT NULL,
                    UNIQUE(field_id, season, feature_name, source_upload_id),
                    FOREIGN KEY(field_id) REFERENCES fields(field_id),
                    FOREIGN KEY(source_upload_id) REFERENCES uploads(id)
                );

                CREATE INDEX IF NOT EXISTS idx_model_features_field_season
                ON model_features(field_id, season);

                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_name TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    field_count INTEGER NOT NULL,
                    season_count INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    validated INTEGER NOT NULL DEFAULT 0,
                    note TEXT,
                    created_at TEXT NOT NULL,
                    activated_at TEXT
                );
                """
            )

    def _seed(self) -> None:
        with self.connect() as connection:
            if connection.execute("SELECT COUNT(*) FROM fields").fetchone()[0] == 0:
                with (self.seed_dir / "fields.csv").open(encoding="utf-8-sig", newline="") as source:
                    for row in csv.DictReader(source):
                        connection.execute(
                            """
                            INSERT INTO fields VALUES (
                                :field_id, :display_name, :farm, :district, :settlement,
                                :latitude, :longitude, :ndvi_area_ha, :planted_area_ha,
                                :azimuth_deg, :crop, :variety, :seed_category, :seed_origin,
                                :seed_year, :planting_date, :seeding_rate_kg_ha,
                                :seed_volume_kg, :planting_depth_cm, :plant_spacing_m,
                                :irrigation_summary, :previous_2025, :previous_2024,
                                :previous_2023, :reference_yield_t_ha, :reference_yield_status
                            )
                            """,
                            {
                                **row,
                                "latitude": _nullable_float(row["latitude"]),
                                "longitude": _nullable_float(row["longitude"]),
                                "ndvi_area_ha": _nullable_float(row["ndvi_area_ha"]),
                                "planted_area_ha": _nullable_float(row["planted_area_ha"]),
                                "azimuth_deg": _nullable_float(row["azimuth_deg"]),
                                "seed_year": int(row["seed_year"]) if row["seed_year"] else None,
                                "seeding_rate_kg_ha": _nullable_float(row["seeding_rate_kg_ha"]),
                                "seed_volume_kg": _nullable_float(row["seed_volume_kg"]),
                                "reference_yield_t_ha": _nullable_float(row["reference_yield_t_ha"]),
                            },
                        )

            if connection.execute("SELECT COUNT(*) FROM soil").fetchone()[0] == 0:
                with (self.seed_dir / "soil.csv").open(encoding="utf-8-sig", newline="") as source:
                    for row in csv.DictReader(source):
                        connection.execute(
                            """
                            INSERT INTO soil VALUES (
                                :field_id, :sampled_on, :ph, :humus_pct,
                                :phosphorus_mg_kg, :potassium_mg_kg, :calcium,
                                :magnesium, :sulfur, :source_note
                            )
                            """,
                            {
                                **row,
                                **{
                                    key: _nullable_float(row[key])
                                    for key in (
                                        "ph", "humus_pct", "phosphorus_mg_kg",
                                        "potassium_mg_kg", "calcium", "magnesium", "sulfur"
                                    )
                                },
                            },
                        )

            if connection.execute("SELECT COUNT(*) FROM ndvi_observations").fetchone()[0] == 0:
                with (self.seed_dir / "ndvi_history.csv").open(encoding="utf-8-sig", newline="") as source:
                    for row in csv.DictReader(source):
                        connection.execute(
                            """
                            INSERT INTO ndvi_observations (
                                field_id, observed_on, source, field_area_ha, mean_ndvi,
                                low_zone_share, zones_json, crs, bbox_json, record_count,
                                warnings_json, created_at
                            ) VALUES (?, ?, 'initial_audit', ?, ?, NULL, '[]',
                                      'WGS84', '[]', NULL, '[]', ?)
                            """,
                            (
                                row["field_id"], row["observed_on"],
                                float(row["field_area_ha"]), float(row["mean_ndvi"]), _utc_now()
                            ),
                        )

    def fields(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM fields ORDER BY CAST(field_id AS INTEGER)").fetchall()
        return [dict(row) for row in rows]

    def field(self, field_id: str) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM fields WHERE field_id = ?", (str(field_id),)).fetchone()
        if row is None:
            raise KeyError(field_id)
        return dict(row)

    def soil(self, field_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM soil WHERE field_id = ?", (str(field_id),)).fetchone()
        return dict(row) if row else None

    def ndvi(self, field_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM ndvi_observations"
        parameters: tuple[Any, ...] = ()
        if field_id is not None:
            query += " WHERE field_id = ?"
            parameters = (str(field_id),)
        query += " ORDER BY observed_on"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def save_ndvi(self, observation: NdviObservation) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO ndvi_observations (
                    field_id, observed_on, source, field_area_ha, mean_ndvi,
                    low_zone_share, zones_json, crs, bbox_json, record_count,
                    warnings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(field_id, observed_on, source) DO UPDATE SET
                    field_area_ha=excluded.field_area_ha,
                    mean_ndvi=excluded.mean_ndvi,
                    low_zone_share=excluded.low_zone_share,
                    zones_json=excluded.zones_json,
                    crs=excluded.crs,
                    bbox_json=excluded.bbox_json,
                    record_count=excluded.record_count,
                    warnings_json=excluded.warnings_json,
                    created_at=excluded.created_at
                """,
                (
                    observation.field_id, observation.observed_on.isoformat(), observation.source,
                    observation.field_area_ha, observation.mean_ndvi, observation.low_zone_share,
                    json.dumps(observation.zones, ensure_ascii=False), observation.crs,
                    json.dumps(observation.bbox), observation.record_count,
                    json.dumps(observation.warnings, ensure_ascii=False), _utc_now(),
                ),
            )

    def save_forecast(self, field_id: str, observed_on: date, result: ForecastResult) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO forecasts (
                    field_id, observed_on, estimate_t_ha, lower_t_ha, upper_t_ha,
                    baseline_t_ha, observed_ndvi, model_version, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(field_id), observed_on.isoformat(), result.estimate_t_ha,
                    result.lower_t_ha, result.upper_t_ha, result.baseline_t_ha,
                    result.observed_ndvi, result.model_version,
                    json.dumps(result.as_dict(), ensure_ascii=False), _utc_now(),
                ),
            )

    def forecasts(self, field_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM forecasts"
        parameters: tuple[Any, ...] = ()
        if field_id:
            query += " WHERE field_id = ?"
            parameters = (str(field_id),)
        query += " ORDER BY created_at DESC"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def add_actual_yield(
        self,
        *,
        field_id: str,
        season: int,
        variety: str,
        harvested_area_ha: float,
        gross_tonnes: float,
        yield_t_ha: float,
        harvest_start: date | None,
        harvest_end: date | None,
        note: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO actual_yields (
                    field_id, season, variety, harvested_area_ha, gross_tonnes,
                    yield_t_ha, harvest_start, harvest_end, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(field_id, season, variety) DO UPDATE SET
                    harvested_area_ha=excluded.harvested_area_ha,
                    gross_tonnes=excluded.gross_tonnes,
                    yield_t_ha=excluded.yield_t_ha,
                    harvest_start=excluded.harvest_start,
                    harvest_end=excluded.harvest_end,
                    note=excluded.note,
                    created_at=excluded.created_at
                """,
                (
                    str(field_id), int(season), variety, harvested_area_ha, gross_tonnes,
                    yield_t_ha, harvest_start.isoformat() if harvest_start else None,
                    harvest_end.isoformat() if harvest_end else None, note, _utc_now(),
                ),
            )

    def actual_yields(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM actual_yields ORDER BY season DESC, field_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def log_upload(
        self,
        *,
        field_id: str | None,
        season: int | None,
        original_name: str,
        category: str,
        byte_size: int,
        stored_path: str | None,
        summary: dict[str, Any],
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO uploads (
                    field_id, season, original_name, category, byte_size,
                    stored_path, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    field_id, season, original_name, category, byte_size, stored_path,
                    json.dumps(summary, ensure_ascii=False, default=str), _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def uploads(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM uploads ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

    def save_model_features(
        self,
        *,
        field_id: str,
        season: int,
        features: dict[str, float],
        source_category: str,
        source_upload_id: int | None,
    ) -> None:
        with self.connect() as connection:
            for feature_name, feature_value in features.items():
                connection.execute(
                    """
                    INSERT INTO model_features (
                        field_id, season, feature_name, feature_value,
                        source_category, source_upload_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(field_id, season, feature_name, source_upload_id) DO UPDATE SET
                        feature_value=excluded.feature_value,
                        source_category=excluded.source_category,
                        created_at=excluded.created_at
                    """,
                    (
                        str(field_id), int(season), feature_name, float(feature_value),
                        source_category, source_upload_id, _utc_now(),
                    ),
                )

    def model_features(
        self,
        field_id: str | None = None,
        season: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if field_id is not None:
            clauses.append("field_id = ?")
            parameters.append(str(field_id))
        if season is not None:
            clauses.append("season = ?")
            parameters.append(int(season))
        query = "SELECT * FROM model_features"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY season DESC, field_id, feature_name, created_at"
        with self.connect() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [dict(row) for row in rows]

    def add_model_version(
        self,
        *,
        version_name: str,
        status: str,
        algorithm: str,
        sample_count: int,
        field_count: int,
        season_count: int,
        metrics: dict[str, Any],
        feature_names: list[str],
        artifact_path: str,
        validated: bool,
        note: str = "",
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO model_versions (
                    version_name, status, algorithm, sample_count, field_count,
                    season_count, metrics_json, feature_names_json, artifact_path,
                    validated, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_name, status, algorithm, int(sample_count), int(field_count),
                    int(season_count), json.dumps(metrics, ensure_ascii=False),
                    json.dumps(feature_names, ensure_ascii=False), artifact_path,
                    1 if validated else 0, note, _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def model_versions(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM model_versions ORDER BY created_at DESC, id DESC"
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            item["feature_names"] = json.loads(item.pop("feature_names_json"))
            item["validated"] = bool(item["validated"])
            result.append(item)
        return result

    def activate_model(self, model_id: int) -> None:
        with self.connect() as connection:
            model = connection.execute(
                "SELECT validated FROM model_versions WHERE id = ?", (int(model_id),)
            ).fetchone()
            if model is None:
                raise KeyError(model_id)
            if not bool(model["validated"]):
                raise ValueError("Активировать можно только проверенную модель.")
            connection.execute("UPDATE model_versions SET status = 'archived', activated_at = NULL WHERE status = 'active'")
            connection.execute(
                "UPDATE model_versions SET status = 'active', activated_at = ? WHERE id = ?",
                (_utc_now(), int(model_id)),
            )

    def active_model(self) -> dict[str, Any] | None:
        return next((item for item in self.model_versions() if item["status"] == "active"), None)
