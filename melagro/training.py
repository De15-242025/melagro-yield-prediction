from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .storage import Repository


TARGET_COLUMN = "yield_t_ha"
IDENTIFIER_COLUMNS = {"field_id", "season", TARGET_COLUMN}
CATEGORICAL_COLUMNS = [
    "crop",
    "variety",
    "seed_category",
    "seed_origin",
    "previous_crop",
]


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _seasonal_ndvi(rows: list[dict[str, Any]], season: int) -> dict[str, float]:
    selected = sorted(
        (row for row in rows if str(row.get("observed_on", "")).startswith(str(season))),
        key=lambda row: row["observed_on"],
    )
    values = [_finite(row.get("mean_ndvi")) for row in selected]
    values = [value for value in values if value is not None]
    if not values:
        return {}
    result = {
        "ndvi_observation_count": float(len(values)),
        "ndvi_mean": float(sum(values) / len(values)),
        "ndvi_min": float(min(values)),
        "ndvi_max": float(max(values)),
        "ndvi_last": float(values[-1]),
        "ndvi_change": float(values[-1] - values[0]) if len(values) > 1 else 0.0,
    }
    low_shares = [_finite(row.get("low_zone_share")) for row in selected]
    low_shares = [value for value in low_shares if value is not None]
    if low_shares:
        result["ndvi_low_zone_share_mean"] = float(sum(low_shares) / len(low_shares))
    return result


def _previous_crop(field: dict[str, Any], season: int) -> str:
    value = field.get(f"previous_{season - 1}")
    return str(value or "не указано")


def build_feature_row(repo: Repository, field_id: str, season: int) -> dict[str, Any]:
    field = repo.field(field_id)
    soil = repo.soil(field_id) or {}
    row: dict[str, Any] = {
        "field_id": str(field_id),
        "season": int(season),
        "crop": field.get("crop") or "не указано",
        "variety": field.get("variety") or "не указано",
        "seed_category": field.get("seed_category") or "не указано",
        "seed_origin": field.get("seed_origin") or "не указано",
        "previous_crop": _previous_crop(field, season),
        "planted_area_ha": _finite(field.get("planted_area_ha")),
        "ndvi_area_ha": _finite(field.get("ndvi_area_ha")),
        "seeding_rate_kg_ha": _finite(field.get("seeding_rate_kg_ha")),
        "seed_volume_kg": _finite(field.get("seed_volume_kg")),
        "soil_ph": _finite(soil.get("ph")),
        "soil_humus_pct": _finite(soil.get("humus_pct")),
        "soil_phosphorus_mg_kg": _finite(soil.get("phosphorus_mg_kg")),
        "soil_potassium_mg_kg": _finite(soil.get("potassium_mg_kg")),
        "soil_calcium": _finite(soil.get("calcium")),
        "soil_magnesium": _finite(soil.get("magnesium")),
        "soil_sulfur": _finite(soil.get("sulfur")),
    }
    row.update(_seasonal_ndvi(repo.ndvi(field_id), int(season)))
    # If several documents contain the same indicator, the most recently confirmed value wins.
    for feature in repo.model_features(field_id, season):
        row[feature["feature_name"]] = _finite(feature["feature_value"])
    return row


def build_training_records(repo: Repository) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for actual in repo.actual_yields():
        row = build_feature_row(repo, actual["field_id"], int(actual["season"]))
        row[TARGET_COLUMN] = float(actual[TARGET_COLUMN])
        records.append(row)
    return records


def dataset_overview(repo: Repository) -> list[dict[str, Any]]:
    keys: set[tuple[str, int]] = set()
    for row in repo.ndvi():
        try:
            keys.add((str(row["field_id"]), int(str(row["observed_on"])[:4])))
        except (TypeError, ValueError):
            continue
    for row in repo.uploads():
        if row.get("field_id") and row.get("season"):
            keys.add((str(row["field_id"]), int(row["season"])))
    actual_by_key = {
        (str(row["field_id"]), int(row["season"])): row for row in repo.actual_yields()
    }
    keys.update(actual_by_key)
    names = {str(field["field_id"]): field["display_name"] for field in repo.fields()}
    uploads = repo.uploads()
    features = repo.model_features()
    result: list[dict[str, Any]] = []
    for field_id, season in sorted(keys, key=lambda item: (-item[1], int(item[0]))):
        ndvi_count = sum(
            1
            for row in repo.ndvi(field_id)
            if str(row.get("observed_on", "")).startswith(str(season))
        )
        upload_count = sum(
            1 for row in uploads if str(row.get("field_id")) == field_id and row.get("season") == season
        )
        feature_count = len(
            {row["feature_name"] for row in features if str(row["field_id"]) == field_id and row["season"] == season}
        )
        actual = actual_by_key.get((field_id, season))
        result.append(
            {
                "field_id": field_id,
                "field_name": names.get(field_id, field_id),
                "season": season,
                "ndvi_count": ndvi_count,
                "upload_count": upload_count,
                "feature_count": feature_count,
                "actual_yield_t_ha": actual["yield_t_ha"] if actual else None,
                "ready_for_training": actual is not None and (ndvi_count > 0 or feature_count > 0),
            }
        )
    return result


def training_readiness(records: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {str(row["field_id"]) for row in records}
    seasons = {int(row["season"]) for row in records}
    experimental = len(records) >= 8 and len(fields) >= 2 and len(seasons) >= 2
    enough_for_activation = len(records) >= 30 and len(fields) >= 4 and len(seasons) >= 3
    if experimental:
        message = "Можно обучить экспериментальную версию и сравнить её с простым базовым прогнозом."
    else:
        missing = []
        if len(records) < 8:
            missing.append(f"ещё {8 - len(records)} подтверждённых урожаев")
        if len(fields) < 2:
            missing.append("данные минимум по 2 полям")
        if len(seasons) < 2:
            missing.append("данные минимум за 2 сезона")
        message = "Для первого честного теста нужны: " + ", ".join(missing) + "."
    return {
        "sample_count": len(records),
        "field_count": len(fields),
        "season_count": len(seasons),
        "experimental_ready": experimental,
        "activation_size_ready": enough_for_activation,
        "message": message,
    }


def train_candidate(records: list[dict[str, Any]], model_dir: Path) -> dict[str, Any]:
    readiness = training_readiness(records)
    if not readiness["experimental_ready"]:
        raise ValueError(readiness["message"])

    import joblib
    import sklearn
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    frame = pd.DataFrame(records)
    y = frame[TARGET_COLUMN].astype(float)
    groups = frame["season"].astype(int)
    feature_names = [
        column
        for column in frame.columns
        if column not in IDENTIFIER_COLUMNS and not frame[column].isna().all()
    ]
    categorical = [column for column in CATEGORICAL_COLUMNS if column in feature_names]
    numeric = [column for column in feature_names if column not in categorical]

    def preprocessor(scale: bool) -> ColumnTransformer:
        numeric_steps: list[tuple[str, Any]] = [("missing", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scale", StandardScaler()))
        return ColumnTransformer(
            [
                ("numeric", Pipeline(numeric_steps), numeric),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("missing", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
        )

    candidates = {
        "Линейная регрессия Ridge": Pipeline(
            [("prepare", preprocessor(True)), ("model", Ridge(alpha=1.0))]
        ),
        "Случайный лес": Pipeline(
            [
                ("prepare", preprocessor(False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }
    cv = GroupKFold(n_splits=min(3, int(groups.nunique())))
    X = frame[feature_names]

    baseline_predictions = pd.Series(index=frame.index, dtype=float)
    for train_indices, test_indices in cv.split(X, y, groups):
        baseline_predictions.iloc[test_indices] = float(y.iloc[train_indices].mean())
    baseline_mae = float(mean_absolute_error(y, baseline_predictions))

    evaluations: dict[str, dict[str, float]] = {}
    best_name = ""
    best_mae = float("inf")
    for name, pipeline in candidates.items():
        predictions = cross_val_predict(pipeline, X, y, cv=cv, groups=groups, n_jobs=1)
        mae = float(mean_absolute_error(y, predictions))
        evaluations[name] = {
            "mae_t_ha": mae,
            "rmse_t_ha": float(mean_squared_error(y, predictions) ** 0.5),
            "r2": float(r2_score(y, predictions)) if len(y) > 1 else 0.0,
        }
        if mae < best_mae:
            best_name, best_mae = name, mae

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X, y)
    validated = bool(readiness["activation_size_ready"] and best_mae < baseline_mae)
    now = datetime.now(timezone.utc)
    version_name = f"yield_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{version_name}.joblib"
    artifact = {
        "pipeline": best_pipeline,
        "feature_names": feature_names,
        "version_name": version_name,
        "trained_at": now.isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(artifact, artifact_path)
    return {
        "version_name": version_name,
        "status": "validated" if validated else "experimental",
        "algorithm": best_name,
        "sample_count": readiness["sample_count"],
        "field_count": readiness["field_count"],
        "season_count": readiness["season_count"],
        "metrics": {
            "baseline_mae_t_ha": baseline_mae,
            "best_mae_t_ha": best_mae,
            "models": evaluations,
        },
        "feature_names": feature_names,
        "artifact_path": str(artifact_path),
        "validated": validated,
        "note": (
            "Проверка пройдена: данных достаточно, ошибка ниже базового прогноза."
            if validated
            else "Эксперимент: модель не активируется, пока мало данных или она не лучше базового прогноза."
        ),
    }


def predict_saved_model(artifact_path: str | Path, row: dict[str, Any]) -> float:
    import joblib

    artifact = joblib.load(Path(artifact_path))
    feature_names = artifact["feature_names"]
    frame = pd.DataFrame([{name: row.get(name) for name in feature_names}])
    return float(artifact["pipeline"].predict(frame)[0])
