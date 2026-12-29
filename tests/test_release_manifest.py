"""Trusted-release identity checks; no pickle is loaded by the verifier."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from app.repositories.prediction_repository import PredictionRepository
from ml.inference.artifact_check import check_artifact_bundle
from ml.inference import release_manifest as release
from ml.inference.predictor import PatientInput, RiskPredictor
from ml.preprocessing import schema


@pytest.fixture()
def bundle(tmp_path):
    """Structural fixtures only; not executable models."""
    for name in release.ARTIFACT_NAMES:
        path = tmp_path / name
        if name.endswith(".json"):
            disease = name.removesuffix("_metrics.json")
            path.write_text(
                json.dumps({"disease": disease, "positive_rate": 0.12}), encoding="utf-8",
            )
        else:
            path.write_bytes(b"opaque artifact bytes")
    return tmp_path


def _reasons(bundle):
    return [issue["reason"] for issue in release.check_release_bundle(bundle)["issues"]]


def _rewrite_manifest(bundle, mutate, *, recompute=True):
    path = bundle / release.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutate(manifest)
    if recompute:
        payload = {key: value for key, value in manifest.items() if key != "release_id"}
        manifest["release_id"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_legacy_structural_bundle_cannot_serve_without_marker(bundle):
    assert check_artifact_bundle(bundle)["status"] == "ready"
    assert _reasons(bundle) == ["missing_manifest"]
    assert not RiskPredictor(bundle).is_ready()


def test_deterministic_release_id_and_read_only_cli(bundle, capsys, monkeypatch):
    monkeypatch.setattr(
        "ml.inference.predictor.joblib.load",
        lambda *_: pytest.fail("A release verifier must not load pickle files"),
    )
    release_id = release.publish_manifest(bundle)
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    assert release.publish_manifest(bundle) == release_id
    assert release.main(["--artifact-dir", str(bundle)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "check": "release_bundle", "status": "ready",
        "release_id": release_id, "issues": [],
    }
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before
    assert RiskPredictor(bundle).is_ready()


@pytest.mark.parametrize("name", release.ARTIFACT_NAMES)
def test_each_component_digest_blocks_changed_bytes(bundle, name):
    release.publish_manifest(bundle)
    path = bundle / name
    previous = path.read_bytes()
    candidate = previous.replace(b"0.12", b"0.13") if name.endswith(".json") else previous.replace(b"opaque", b"mixed!")
    assert len(previous) == len(candidate) and previous != candidate
    path.write_bytes(candidate)
    assert check_artifact_bundle(bundle)["status"] == "ready"
    assert release.check_release_bundle(bundle)["issues"] == [
        {"component": name, "reason": "artifact_digest_mismatch"},
    ]
    assert not RiskPredictor(bundle).is_ready()


@pytest.mark.parametrize("payload", [b"{", b"\xff", b"[]", b'{"release_id":"x","release_id":"y"}'])
def test_invalid_manifest_fails_closed(bundle, payload):
    release.publish_manifest(bundle)
    (bundle / release.MANIFEST_NAME).write_bytes(payload)
    assert _reasons(bundle) == ["invalid_manifest"]


@pytest.mark.parametrize("mutate", [
    lambda manifest: manifest["artifacts"].pop("heart_disease_background.joblib"),
    lambda manifest: manifest["artifacts"].update({"../outside": {"bytes": 8, "sha256": "1" * 64}}),
    lambda manifest: manifest["artifacts"]["diabetes_model.joblib"].update(bytes=True),
    lambda manifest: manifest.update(manifest_version=True),
    lambda manifest: manifest.update(manifest_version=2),
    lambda manifest: manifest.update(unknown="extra"),
])
def test_strict_manifest_contract(bundle, mutate):
    release.publish_manifest(bundle)
    _rewrite_manifest(bundle, mutate)
    assert _reasons(bundle) == ["invalid_manifest"]


def test_manifest_id_schema_and_runtime_checks(bundle):
    release.publish_manifest(bundle)
    _rewrite_manifest(bundle, lambda m: m.update(release_id="a" * 64), recompute=False)
    assert _reasons(bundle) == ["release_id_mismatch"]
    release.publish_manifest(bundle)
    _rewrite_manifest(bundle, lambda m: m["model_features"].reverse())
    assert _reasons(bundle) == ["feature_schema_mismatch"]
    release.publish_manifest(bundle)
    _rewrite_manifest(bundle, lambda m: m["runtime_versions"].update({"scikit-learn": "unsupported"}))
    assert _reasons(bundle) == ["runtime_version_mismatch"]


def test_missing_marker_never_reverts_to_structural_mode(bundle, capsys):
    release.publish_manifest(bundle)
    predictor = RiskPredictor(bundle)
    assert predictor.is_ready()
    release.invalidate_manifest(bundle)
    assert release.main(["--artifact-dir", str(bundle)]) == 2
    assert json.loads(capsys.readouterr().out)["issues"] == [
        {"component": "manifest", "reason": "missing_manifest"},
    ]
    assert not predictor.is_ready()


def test_training_failure_invalidates_old_release_before_any_fit(bundle, monkeypatch):
    from ml.training import train

    release.publish_manifest(bundle)
    monkeypatch.setattr(train, "ARTIFACT_DIR", bundle)
    monkeypatch.setattr(train.data_loader, "load_dataset", lambda **_: ([0], "brfss_cache"))
    calls = []

    def fit(*args, **kwargs):
        assert not (bundle / release.MANIFEST_NAME).exists()
        calls.append(args[1])
        if args[1] is schema.Disease.HEART_DISEASE:
            raise RuntimeError("simulated interrupted training")
        return {}

    monkeypatch.setattr(train, "train_disease_model", fit)
    with pytest.raises(RuntimeError, match="interrupted"):
        train.main(["--no-download"])
    assert calls == list(schema.Disease)
    assert _reasons(bundle) == ["missing_manifest"]


def test_failed_source_does_not_remove_previous_marker(bundle, monkeypatch):
    from ml.training import train

    release.publish_manifest(bundle)
    previous = (bundle / release.MANIFEST_NAME).read_bytes()
    monkeypatch.setattr(train, "ARTIFACT_DIR", bundle)

    def fail(**_):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(train.data_loader, "load_dataset", fail)
    with pytest.raises(SystemExit) as exc:
        train.main(["--no-download"])
    assert exc.value.code == 2
    assert (bundle / release.MANIFEST_NAME).read_bytes() == previous


def test_post_cache_tamper_and_valid_replacement_need_safe_restart(
    trained_artifacts, tmp_path, app, provider_client, patient, monkeypatch,
):
    bundle = tmp_path / "release"
    shutil.copytree(trained_artifacts, bundle)
    predictor = RiskPredictor(bundle)
    monkeypatch.setattr("app.services.prediction_service.get_predictor", lambda: predictor)
    patient_id = patient.id
    first = provider_client.post("/api/v1/predict", json={"patient_id": patient_id})
    assert first.status_code == 200
    assert PredictionRepository.count() == 2
    initial_id = release.check_release_bundle(bundle)["release_id"]
    assert {item["model_release_id"] for item in first.get_json()["predictions"]} == {initial_id}
    original_rows = {row.id: row.to_dict() for row in PredictionRepository.for_patient(patient_id)}
    assert len(original_rows) == 2
    assert {row["model_release_id"] for row in original_rows.values()} == {initial_id}

    metrics = bundle / "diabetes_metrics.json"
    original = metrics.read_bytes()
    parsed = json.loads(original)
    previous = parsed["positive_rate"]
    parsed["positive_rate"] = 0.13 if previous != 0.13 else 0.14
    metrics.write_text(json.dumps(parsed), encoding="utf-8")
    assert check_artifact_bundle(bundle)["status"] == "ready"

    def blocked():
        assert provider_client.get("/health").status_code == 200
        assert provider_client.get("/ready").status_code == 503
        assert provider_client.post("/api/v1/predict", json={"patient_id": patient_id}).status_code == 503
        assert provider_client.post(f"/predictions/{patient_id}/run").status_code == 302
        assert PredictionRepository.count() == 2
        assert {row.id: row.to_dict() for row in PredictionRepository.for_patient(patient_id)} == original_rows

    assert _reasons(bundle) == ["artifact_digest_mismatch"]
    blocked()
    metrics.write_bytes(original)
    assert provider_client.get("/ready").status_code == 200

    # Simulate a complete replacement manifest from a different training run.
    # No claim of hot reload: this process must keep rejecting it until restart.
    metrics.write_text(json.dumps(parsed), encoding="utf-8")
    replacement_id = release.publish_manifest(bundle)
    assert replacement_id != initial_id
    assert release.check_release_bundle(bundle)["status"] == "ready"
    blocked()
    monkeypatch.setattr("app.services.prediction_service.get_predictor", lambda: RiskPredictor(bundle))
    assert provider_client.get("/ready").status_code == 200
    fresh = provider_client.post("/api/v1/predict", json={"patient_id": patient_id})
    assert fresh.status_code == 200
    assert {item["model_release_id"] for item in fresh.get_json()["predictions"]} == {replacement_id}
    assert PredictionRepository.count() == 4
    persisted = {row.id: row.to_dict() for row in PredictionRepository.for_patient(patient_id)}
    assert {row_id: persisted[row_id] for row_id in original_rows} == original_rows
    assert {row["model_release_id"] for row_id, row in persisted.items() if row_id not in original_rows} == {replacement_id}


def test_direct_inference_also_blocks_missing_marker(bundle, monkeypatch):
    monkeypatch.setattr("ml.inference.predictor.joblib.load", lambda *_: pytest.fail("Must not load"))
    predictor = RiskPredictor(bundle)
    patient = PatientInput(45, "Female", 165, 60, 115, 75, 85, 170, False, True, False)
    with pytest.raises(RuntimeError, match="bundle incomplete or invalid"):
        predictor.predict(patient, schema.Disease.DIABETES)
    with pytest.raises(RuntimeError, match="bundle incomplete or invalid"):
        predictor.predict_all(patient)
