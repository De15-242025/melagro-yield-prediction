from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from melagro.storage import Repository
from melagro.training import (
    build_training_records,
    dataset_overview,
    predict_saved_model,
    train_candidate,
    training_readiness,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def repository(tmp_path: Path) -> Repository:
    return Repository(tmp_path / "melagro.db", DATA_DIR)


def test_confirmed_features_and_versions_are_persisted(tmp_path: Path):
    repo = repository(tmp_path)
    upload_id = repo.log_upload(
        field_id="10",
        season=2026,
        original_name="почва.xlsx",
        category="soil",
        byte_size=100,
        stored_path=None,
        summary={},
    )
    repo.save_model_features(
        field_id="10",
        season=2026,
        features={"soil_ph": 5.4},
        source_category="soil",
        source_upload_id=upload_id,
    )
    assert repo.model_features("10", 2026)[0]["feature_value"] == 5.4

    model_id = repo.add_model_version(
        version_name="test-v1",
        status="validated",
        algorithm="test",
        sample_count=30,
        field_count=4,
        season_count=3,
        metrics={"best_mae_t_ha": 1.0},
        feature_names=["soil_ph"],
        artifact_path="model.joblib",
        validated=True,
    )
    repo.activate_model(model_id)
    assert repo.active_model()["version_name"] == "test-v1"


def test_experimental_training_cycle(tmp_path: Path):
    pytest.importorskip("sklearn")
    repo = repository(tmp_path)
    field_ids = [row["field_id"] for row in repo.fields()]
    for season_index, season in enumerate((2024, 2025)):
        for field_index, field_id in enumerate(field_ids):
            field = repo.field(field_id)
            yield_value = 28 + field_index * 2 + season_index
            repo.add_actual_yield(
                field_id=field_id,
                season=season,
                variety=field["variety"],
                harvested_area_ha=float(field["planted_area_ha"]),
                gross_tonnes=yield_value * float(field["planted_area_ha"]),
                yield_t_ha=yield_value,
                harvest_start=date(season, 9, 1),
                harvest_end=date(season, 10, 1),
                note="test",
            )

    records = build_training_records(repo)
    readiness = training_readiness(records)
    assert readiness["experimental_ready"] is True
    result = train_candidate(records, tmp_path / "models")
    assert Path(result["artifact_path"]).exists()
    prediction = predict_saved_model(result["artifact_path"], records[0])
    assert 10 < prediction < 60
    assert dataset_overview(repo)
