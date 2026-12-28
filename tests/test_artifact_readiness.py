"""Offline bundle readiness, Flask health semantics and fail-closed serving."""

from __future__ import annotations

import json

import pytest

from app.repositories.prediction_repository import PredictionRepository
from ml.inference.artifact_check import check_artifact_bundle, main
from ml.inference.predictor import RiskPredictor
from ml.inference.release_manifest import publish_manifest
from ml.preprocessing import schema


@pytest.fixture
def bundle(tmp_path):
    """Non-executable sentinel files: structural preflight must never load them."""
    for disease in schema.Disease:
        for suffix in ("model.joblib", "explainer_model.joblib", "background.joblib"):
            (tmp_path / f"{disease.value}_{suffix}").write_bytes(b"not a pickle")
        (tmp_path / f"{disease.value}_metrics.json").write_text(
            json.dumps({"disease": disease.value, "positive_rate": 0.12}),
            encoding="utf-8",
        )
    return tmp_path


def _issue(disease, component, reason):
    return {"disease": disease, "component": component, "reason": reason}


def _assert_report(path, issues):
    report = check_artifact_bundle(path)
    assert report == {
        "check": "artifact_bundle",
        "status": "not_ready" if issues else "ready",
        "issues": issues,
    }


def test_complete_legacy_bundle_does_not_deserialize(bundle, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Readiness must not deserialize artifacts")

    monkeypatch.setattr("ml.inference.predictor.joblib.load", unexpected)
    _assert_report(bundle, [])


@pytest.mark.parametrize("component,suffix", [
    ("model", "model.joblib"),
    ("explainer", "explainer_model.joblib"),
    ("background", "background.joblib"),
    ("metrics", "metrics.json"),
])
@pytest.mark.parametrize("disease", ["diabetes", "heart_disease"])
def test_each_missing_component_blocks(bundle, disease, component, suffix):
    (bundle / f"{disease}_{suffix}").unlink()
    _assert_report(bundle, [_issue(disease, component, "missing_file")])


def test_empty_and_nonregular_components_accumulate_in_stable_order(bundle):
    (bundle / "diabetes_model.joblib").write_bytes(b"")
    path = bundle / "heart_disease_background.joblib"
    path.unlink()
    path.mkdir()
    _assert_report(bundle, [
        _issue("diabetes", "model", "empty_file"),
        _issue("heart_disease", "background", "not_regular_file"),
    ])


@pytest.mark.parametrize("payload,reason", [
    (b"", "empty_file"),
    (b"\xff", "invalid_metrics_json"),
    (b"[1]", "invalid_metrics_json"),
    (b"{broken", "invalid_metrics_json"),
    (b"\xef\xbb\xbf" + b'{"disease":"diabetes","positive_rate":0.2}', "invalid_metrics_json"),
    ('{"disease":"diabetes","positive_rate":0.2}'.encode("utf-16"), "invalid_metrics_json"),
    (b'{"disease":"heart_disease","positive_rate":0.2}', "metrics_disease_mismatch"),
    (b'{"disease":"diabetes"}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":null}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":true}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":"0.2"}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":0}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":1}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":NaN}', "invalid_positive_rate"),
    (b'{"disease":"diabetes","positive_rate":1e309}', "invalid_positive_rate"),
])
def test_invalid_metrics_block(bundle, payload, reason):
    (bundle / "diabetes_metrics.json").write_bytes(payload)
    _assert_report(bundle, [_issue("diabetes", "metrics", reason)])


def test_local_cli_exit_codes_match_report(bundle, capsys):
    assert main(["--artifact-dir", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out) == check_artifact_bundle(bundle)
    (bundle / "heart_disease_explainer_model.joblib").unlink()
    assert main(["--artifact-dir", str(bundle)]) == 2
    assert json.loads(capsys.readouterr().out) == check_artifact_bundle(bundle)


@pytest.mark.parametrize("failure", ["missing_explainer", "malformed_metrics"])
def test_readiness_and_api_block_partial_bundle(
    bundle, app, provider_client, patient, monkeypatch, failure,
):
    # A separate unauthenticated client inspects deployment probes.
    client = app.test_client()
    publish_manifest(bundle)
    predictor = RiskPredictor(bundle)
    monkeypatch.setattr("app.services.prediction_service.get_predictor", lambda: predictor)
    monkeypatch.setattr(
        "ml.inference.predictor.joblib.load",
        lambda *args: pytest.fail("Known-invalid bundle must not be loaded"),
    )
    patient_id = patient.id
    # Shared app fixture keeps a request-independent app context alive.
    # Use a fresh g so Flask-Login's provider cache does not leak into
    # this anonymous probe; this does not change the application.
    with app.app_context():
        assert client.post(
            "/api/v1/predict", json={"patient_id": patient_id},
        ).status_code in (302, 401)
        assert client.get("/health").get_json() == {"status": "ok"}
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.get_json() == {"status": "ready", "check": "artifact_bundle"}

    if failure == "missing_explainer":
        (bundle / "heart_disease_explainer_model.joblib").unlink()
    else:
        (bundle / "heart_disease_metrics.json").write_bytes(b"{")

    with app.app_context():
        assert client.get("/health").status_code == 200
        blocked = client.get("/ready")
        assert blocked.status_code == 503
        assert blocked.get_json() == {"status": "not_ready", "check": "artifact_bundle"}
    before = PredictionRepository.count()
    response = provider_client.post("/api/v1/predict", json={"patient_id": patient.id})
    assert response.status_code == 503
    assert response.get_json() == {
        "error": "Model artifact bundle incomplete or invalid — contact the operator",
    }
    assert PredictionRepository.count() == before

    # The existing browser prediction route still provides its recoverable error.
    response = provider_client.post(f"/predictions/{patient.id}/run")
    assert response.status_code == 302
    assert response.location.endswith(f"/patients/{patient.id}")
    assert PredictionRepository.count() == before


def test_real_generated_bundle_and_prediction_remain_ready(
    trained_artifacts, predictor, app_with_models, provider_client, patient,
):
    _assert_report(trained_artifacts, [])
    assert predictor.is_ready()
    assert provider_client.get("/ready").status_code == 200
    response = provider_client.post("/api/v1/predict", json={"patient_id": patient.id})
    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 2
    assert PredictionRepository.count() == 2
