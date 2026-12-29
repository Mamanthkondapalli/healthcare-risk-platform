"""Prediction provenance from real inference to the database and UI."""

from datetime import datetime
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from flask_migrate import upgrade

from app import create_app
from app.extensions import db
from app.models.prediction import Prediction
from app.repositories.prediction_repository import PredictionRepository
from app.services.prediction_service import PredictionService
from database import seed
from database.schema import prepare_schema
from ml.inference import predictor as inference
from ml.inference.predictor import PredictionResult
from ml.inference.release_manifest import check_release_bundle
from ml.preprocessing import schema
from tests.conftest import PATIENT_PAYLOAD

BASE_REVISION = "c413b7e91a42"
HEAD_REVISION = "8bd031f11a27"


def _snapshot(table):
    with db.engine.connect() as connection:
        reflected = sa.Table(table, sa.MetaData(), autoload_with=connection)
        return [dict(row) for row in connection.execute(sa.select(reflected)).mappings()]


def _insert_legacy_rows():
    # Reflect the pre-upgrade schema rather than using the new ORM model.
    with db.engine.begin() as connection:
        metadata = sa.MetaData()
        patients = sa.Table("patients", metadata, autoload_with=connection)
        predictions = sa.Table("predictions", metadata, autoload_with=connection)
        now = datetime(2026, 1, 1, 12, 0)
        connection.execute(patients.insert(), {
            **PATIENT_PAYLOAD, "id": 42, "bmi": 31.0,
            "created_at": now, "updated_at": now,
        })
        connection.execute(predictions.insert(), {
            "id": 17, "patient_id": 42, "prediction_date": now,
            "disease": "diabetes", "risk_probability": 0.42, "risk_level": "Medium",
            "top_features": [{"feature": "bmi", "contribution": 0.1}],
            "clinical_adjustments": ["synthetic fixture"],
        })


@pytest.mark.parametrize("versioned", [False, True], ids=["legacy-seed", "alembic"])
def test_seed_upgrades_populated_old_schema_without_backfill(versioned, monkeypatch):
    app = create_app("testing")
    with app.app_context():
        upgrade(revision=BASE_REVISION)
        if not versioned:
            # The initial revision and old create_all() have the same tables.
            # Remove only the test DB's revision marker to model old seed setup.
            with db.engine.begin() as connection:
                connection.execute(sa.text("DROP TABLE alembic_version"))
        _insert_legacy_rows()
        before_patient = _snapshot("patients")
        before_prediction = _snapshot("predictions")
        monkeypatch.setattr(seed, "create_app", lambda: app)
        monkeypatch.setattr("sys.argv", ["seed", "--patients", "0"])
        seed.main()
        seed.main()  # rerunning the real seed entry point is a no-op for existing data
        assert _snapshot("patients") == before_patient
        assert _snapshot("predictions") == [
            dict(before_prediction[0], model_release_id=None)
        ]
        assert db.session.get(Prediction, 17).to_dict()["model_release_id"] is None
        assert sa.inspect(db.engine).has_table("alembic_version") is versioned
        if versioned:
            assert _snapshot("alembic_version") == [{"version_num": HEAD_REVISION}]
        columns = [col for col in sa.inspect(db.engine).get_columns("predictions")
                   if col["name"] == "model_release_id"]
        assert len(columns) == 1 and columns[0]["nullable"]
        assert columns[0]["default"] is None


def test_clean_seed_path_creates_nullable_release_column():
    app = create_app("testing")
    with app.app_context():
        prepare_schema()
        prepare_schema()
        assert not sa.inspect(db.engine).has_table("alembic_version")
        assert _snapshot("predictions") == []
        assert Prediction.__table__.c.model_release_id.nullable


def test_clean_alembic_upgrade_creates_release_column():
    app = create_app("testing")
    with app.app_context():
        upgrade()
        upgrade()
        assert _snapshot("alembic_version") == [{"version_num": HEAD_REVISION}]
        columns = {col["name"]: col for col in sa.inspect(db.engine).get_columns("predictions")}
        assert columns["model_release_id"]["nullable"]
        assert columns["model_release_id"]["default"] is None


@pytest.mark.parametrize("column_definition", [
    "VARCHAR(4)", "VARCHAR(64) DEFAULT 'unknown'", "VARCHAR(64) NOT NULL",
])
def test_unexpected_legacy_column_is_not_silently_accepted(column_definition):
    app = create_app("testing")
    with app.app_context():
        upgrade(revision=BASE_REVISION)
        with db.engine.begin() as connection:
            connection.execute(sa.text("DROP TABLE alembic_version"))
            connection.execute(sa.text(f"ALTER TABLE predictions ADD model_release_id {column_definition}"))
        with pytest.raises(RuntimeError, match="Unexpected predictions.model_release_id schema"):
            prepare_schema()


def test_real_prediction_results_history_and_api_share_release_id(
    app_with_models, provider_client, patient, predictor, trained_artifacts, monkeypatch,
):
    expected_id = check_release_bundle(trained_artifacts)["release_id"]
    # A previously stored prediction does not gain today's model's identity.
    db.session.add(Prediction(
        patient_id=patient.id, disease="diabetes", risk_probability=0.42, risk_level="Medium",
    ))
    db.session.commit()
    patient_id = patient.id

    checks = []
    original = inference.check_release_bundle

    def verify(path):
        checks.append(path)
        return original(path)

    monkeypatch.setattr(inference, "check_release_bundle", verify)
    result = predictor.predict(
        PredictionService.patient_to_input(patient), schema.Disease.DIABETES,
    )
    assert result.model_release_id == expected_id
    assert result.to_dict()["model_release_id"] == expected_id
    assert len(checks) == 1

    # An incoming extra model_release_id is ignored: only the predictor can
    # identify the verified release that produced the result.
    api = provider_client.post("/api/v1/predict", json={
        "patient_id": patient_id, "model_release_id": "f" * 64,
    })
    assert api.status_code == 200
    assert {item["model_release_id"] for item in api.get_json()["predictions"]} == {expected_id}
    assert len(checks) == 2  # one verification per run, no later manifest lookup
    history = PredictionRepository.for_patient(patient_id)
    assert len(history) == 3
    assert [row.model_release_id for row in history].count(expected_id) == 2
    assert [row.model_release_id for row in history].count(None) == 1

    browser = provider_client.post(f"/predictions/{patient_id}/run")
    assert browser.status_code == 200
    assert browser.get_data(as_text=True).count(expected_id) == 2
    assert len(checks) == 3
    history = PredictionRepository.for_patient(patient_id)
    assert len(history) == 5
    assert [row.model_release_id for row in history].count(expected_id) == 4
    assert [row.model_release_id for row in history].count(None) == 1
    assert [row.to_dict()["model_release_id"] for row in history].count(None) == 1

    detail = provider_client.get(f"/patients/{patient_id}")
    assert detail.status_code == 200
    html = detail.get_data(as_text=True)
    assert html.count(expected_id) == 4
    assert "Unknown (legacy)" in html
    assert len(checks) == 3  # history uses persisted identifiers, no model lookup


@pytest.mark.parametrize("release_ids", [
    (None, "a" * 64),
    ("invalid", "a" * 64),
    ("a" * 64, "b" * 64),
    ("a" * 64,),
])
def test_missing_or_inconsistent_provenance_blocks_whole_write(
    release_ids, provider_client, patient, monkeypatch,
):
    results = [
        PredictionResult(disease=disease.value, probability=0.42, risk_level="Medium",
                         model_risk_level="Medium", model_release_id=release_id)
        for disease, release_id in zip(schema.Disease, release_ids)
    ]
    monkeypatch.setattr(
        "app.services.prediction_service.get_predictor",
        lambda: SimpleNamespace(predict_all=lambda _: results),
    )
    response = provider_client.post("/api/v1/predict", json={"patient_id": patient.id})
    assert response.status_code == 503
    assert "provenance unavailable" in response.get_json()["error"]
    browser = provider_client.post(f"/predictions/{patient.id}/run")
    assert browser.status_code == 302
    assert PredictionRepository.count() == 0
