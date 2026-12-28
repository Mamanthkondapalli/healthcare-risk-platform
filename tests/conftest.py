"""Shared fixtures.

The ML fixtures train tiny real models on synthetic data into a temp
directory, so inference tests exercise the genuine artifact path
without network access or the production artifacts.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import create_app
from app.extensions import db as _db
from app.security import Role
from app.services.auth_service import AuthService
from app.services.patient_service import PatientService


@pytest.fixture()
def app():
    app = create_app("testing")
    with app.app_context():
        _db.create_all()
        yield app
        _db.session.remove()
        _db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def users(app):
    return {
        "admin": AuthService.create_user("admin", "adminpass", Role.ADMIN),
        "provider": AuthService.create_user("provider", "providerpass", Role.PROVIDER),
    }


def login(client, username: str, password: str):
    return client.post(
        "/login", data={"username": username, "password": password},
        follow_redirects=True,
    )


@pytest.fixture()
def provider_client(client, users):
    login(client, "provider", "providerpass")
    return client


@pytest.fixture()
def admin_client(client, users):
    login(client, "admin", "adminpass")
    return client


PATIENT_PAYLOAD = {
    "name": "Test Patient",
    "age": 55,
    "gender": "Male",
    "height_cm": 175.0,
    "weight_kg": 95.0,
    "systolic_bp": 145,
    "diastolic_bp": 92,
    "glucose": 160.0,
    "cholesterol": 250.0,
    "smoking": True,
    "physical_activity": False,
    "family_history": True,
}


@pytest.fixture()
def patient(app):
    return PatientService.create(dict(PATIENT_PAYLOAD))


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory) -> Path:
    """Train small real models on synthetic data once per test session."""
    import ml.training.train as train_module
    from ml.training.data_loader import generate_synthetic_cohort

    smoke_dir = tmp_path_factory.mktemp("synthetic-run")
    frame = generate_synthetic_cohort(3000)
    # Exercise the real training entry point, including complete release
    # publication, but use a small deterministic cohort and temp output.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train_module, "SMOKE_DIR", smoke_dir)
        patch.setattr(
            train_module.data_loader, "load_dataset", lambda **_: (frame, "synthetic"),
        )
        train_module.main(["--synthetic", "--sample-size", "0"])
    return smoke_dir / "artifacts"


@pytest.fixture()
def predictor(trained_artifacts):
    from ml.inference.predictor import RiskPredictor

    return RiskPredictor(artifact_dir=trained_artifacts)


@pytest.fixture()
def app_with_models(app, predictor, monkeypatch):
    """App whose prediction service uses the session-scoped test models."""
    import app.services.prediction_service as service_module

    monkeypatch.setattr(service_module, "get_predictor", lambda: predictor)
    return app
