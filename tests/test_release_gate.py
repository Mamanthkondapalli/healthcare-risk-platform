"""Offline model-release regression tests; no patient data or network."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from ml import release_gate as gate
from ml.inference.release_manifest import publish_manifest
from ml.preprocessing import schema
from ml.training import train
from ml.training.data_loader import generate_synthetic_cohort


def _hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.iterdir() if p.is_file()}


def _cli(baseline, candidate, *, trust=True):
    args = [sys.executable, "-m", "ml.release_gate", "--baseline", str(baseline),
            "--candidate", str(candidate)]
    if trust:
        args.append("--trust-local-artifacts")
    return subprocess.run(args, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def weak_candidate(trained_artifacts, tmp_path_factory):
    root = tmp_path_factory.mktemp("weak-release")
    candidate = root / "artifacts"
    shutil.copytree(trained_artifacts, candidate)
    # A deliberate test-only challenger trained through the actual pipeline:
    # diabetes uses a calibrated constant-prior classifier, heart is unchanged.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "candidate_specs", lambda _: [
            train.CandidateSpec("dummy_prior", DummyClassifier(), {"classifier__strategy": ["prior"]}),
        ])
        train.train_disease_model(
            generate_synthetic_cohort(3000, seed=44), schema.Disease.DIABETES, None,
            dataset_source="synthetic", artifact_dir=candidate, plot_dir=root / "plots",
        )
    publish_manifest(candidate)
    return candidate


def test_cli_same_model_passes_and_is_deterministic(trained_artifacts):
    before = _hashes(trained_artifacts)
    first = _cli(trained_artifacts, trained_artifacts)
    second = _cli(trained_artifacts, trained_artifacts)
    assert first.returncode == second.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert report["status"] == "pass" and not report["issues"]
    assert report["release_ids"]["baseline"] == report["release_ids"]["candidate"]
    assert report["cohort"] == {"seed": 20261231, "rows": 2000, "min_per_class": 50}
    for result in report["diseases"].values():
        assert result["rows"] == 2000 and result["positive_labels"] >= 50
        assert result["metrics"]["baseline"] == result["metrics"]["candidate"]
        assert result["status"] == "pass"
        assert all(r["delta"] == 0 and not r["blocked"] for r in result["regressions"].values())
    assert _hashes(trained_artifacts) == before


def test_cli_blocks_real_weak_challenger_and_preserves_both_bundles(trained_artifacts, weak_candidate):
    before = [_hashes(path) for path in (trained_artifacts, weak_candidate)]
    result = _cli(trained_artifacts, weak_candidate)
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "blocked" and not report["issues"]
    assert report["release_ids"]["baseline"] != report["release_ids"]["candidate"]
    diabetes = report["diseases"]["diabetes"]
    heart = report["diseases"]["heart_disease"]
    assert diabetes["status"] == "blocked" and heart["status"] == "pass"
    assert diabetes["metrics"]["candidate"]["roc_auc"] == .5
    assert diabetes["regressions"]["roc_auc_drop"]["blocked"]
    baseline_rate = json.loads((trained_artifacts / "diabetes_metrics.json").read_text())["positive_rate"]
    candidate_rate = json.loads((weak_candidate / "diabetes_metrics.json").read_text())["positive_rate"]
    assert baseline_rate != candidate_rate
    assert diabetes["threshold"] == baseline_rate
    assert diabetes["candidate_training_positive_rate"] == candidate_rate
    assert heart["metrics"]["baseline"] == heart["metrics"]["candidate"]
    # Independently score the actual saved challenger at the baseline threshold,
    # not its own training prevalence.
    from ml.preprocessing.feature_engineering import engineer_features
    import joblib
    frame = generate_synthetic_cohort(2000, seed=20261231)
    y = frame[schema.TARGET_COLUMNS[schema.Disease.DIABETES]].to_numpy()
    X = engineer_features(frame)[schema.MODEL_FEATURES]
    p = joblib.load(weak_candidate / "diabetes_model.joblib").predict_proba(X)[:, 1]
    assert diabetes["metrics"]["candidate"]["recall"] == np.mean(p[y == 1] >= baseline_rate)
    assert diabetes["metrics"]["candidate"]["brier"] == pytest.approx(np.mean((p-y)**2))
    assert [_hashes(path) for path in (trained_artifacts, weak_candidate)] == before


def test_cli_requires_explicit_trust(trained_artifacts):
    result = _cli(trained_artifacts, trained_artifacts, trust=False)
    assert result.returncode == 2 and not result.stdout
    assert "--trust-local-artifacts is required" in result.stderr


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_invalid_manifest_blocks_before_any_model_load(trained_artifacts, tmp_path, monkeypatch, side):
    broken = tmp_path / "incomplete"
    shutil.copytree(trained_artifacts, broken)
    (broken / "diabetes_model.joblib").write_bytes(b"corrupt")
    monkeypatch.setattr(gate.joblib, "load", lambda *_: pytest.fail("must not deserialize"))
    paths = dict.fromkeys(("baseline", "candidate"), trained_artifacts)
    paths[side] = broken
    result = gate.compare_releases(**paths)
    assert result["status"] == "unavailable" and not result["diseases"]
    assert result["issues"] == [{"reason": "release_not_ready", "side": side}]
    assert result["release_ids"][side] is None
    cli = _cli(paths["baseline"], paths["candidate"])
    assert cli.returncode == 2 and json.loads(cli.stdout) == result


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("dataset_source", "brfss_cache", "synthetic_release_required"),
    ("preprocessing_version", "legacy", "preprocessing_version_mismatch"),
])
def test_non_matching_metadata_blocks_even_with_valid_manifest(
    trained_artifacts, tmp_path, monkeypatch, field, value, reason,
):
    candidate = tmp_path / "bad-metadata"
    shutil.copytree(trained_artifacts, candidate)
    # Fault in the second disease must also prevent any model deserialization.
    path = candidate / "heart_disease_metrics.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    candidate_id = publish_manifest(candidate)
    monkeypatch.setattr(gate.joblib, "load", lambda *_: pytest.fail("must not deserialize"))
    result = gate.compare_releases(trained_artifacts, candidate)
    assert result["status"] == "unavailable" and not result["diseases"]
    assert result["release_ids"]["candidate"] == candidate_id
    assert result["issues"] == [{"reason": reason, "side": "candidate", "disease": "heart_disease"}]


def test_duplicate_metadata_cannot_pass(trained_artifacts, tmp_path, monkeypatch):
    candidate = tmp_path / "duplicate"
    shutil.copytree(trained_artifacts, candidate)
    path = candidate / "diabetes_metrics.json"
    raw = path.read_text()
    path.write_text(raw.replace('"dataset_source":', '"dataset_source":"synthetic","dataset_source":', 1))
    publish_manifest(candidate)
    monkeypatch.setattr(gate.joblib, "load", lambda *_: pytest.fail("must not deserialize"))
    report = gate.compare_releases(trained_artifacts, candidate)
    assert report["issues"] == [{"reason": "metadata_invalid", "side": "candidate", "disease": "diabetes"}]


@pytest.mark.parametrize("fault", ["empty", "one_class", "unknown_label"])
def test_insufficient_or_invalid_cohort_fails_before_load(trained_artifacts, monkeypatch, fault):
    frame = generate_synthetic_cohort(2000, seed=20261231)
    target = schema.TARGET_COLUMNS[schema.Disease.DIABETES]
    if fault == "empty":
        frame = frame.iloc[:0]
    elif fault == "one_class":
        frame[target] = 0
    else:
        frame.loc[0, target] = 2
    monkeypatch.setattr(gate, "generate_synthetic_cohort", lambda *a, **kw: frame)
    monkeypatch.setattr(gate.joblib, "load", lambda *_: pytest.fail("must not deserialize"))
    report = gate.compare_releases(trained_artifacts, trained_artifacts)
    assert report["status"] == "unavailable" and not report["diseases"]
    assert report["issues"][0]["reason"] == ("cohort_insufficient" if fault == "one_class" else "cohort_invalid")


def test_valid_manifest_cannot_turn_invalid_pickle_into_quality_pass(trained_artifacts, tmp_path):
    candidate = tmp_path / "broken-model"
    shutil.copytree(trained_artifacts, candidate)
    (candidate / "diabetes_model.joblib").write_bytes(b"not a pickle")
    publish_manifest(candidate)
    result = _cli(trained_artifacts, candidate)
    assert result.returncode == 2, result.stderr
    report = json.loads(result.stdout)
    assert report["issues"] == [
        {"reason": "model_load_failed", "side": "candidate", "disease": "diabetes"},
    ]
    assert not report["diseases"] and str(candidate) not in result.stdout


@pytest.mark.parametrize("fault", ["shape", "nan", "negative", "not_normalized", "classes", "string"])
def test_malformed_model_probabilities_are_not_quality_pass(trained_artifacts, monkeypatch, fault):
    class InvalidOutput:
        classes_ = np.array([0, 2] if fault == "classes" else [0, 1])

        def predict_proba(self, X):
            values = np.tile([.75, .25], (len(X), 1))
            if fault == "shape":
                return values[:-1]
            if fault == "string":
                return values.astype(str)
            if fault == "nan":
                values[0, 0] = np.nan
            if fault == "negative":
                values[0] = [-.1, 1.1]
            if fault == "not_normalized":
                values[0] = [.2, .2]
            return values

    monkeypatch.setattr(gate.joblib, "load", lambda *_: InvalidOutput())
    report = gate.compare_releases(trained_artifacts, trained_artifacts)
    assert report["status"] == "unavailable" and not report["diseases"]
    assert report["issues"] == [
        {"reason": "model_output_invalid", "side": "baseline", "disease": "diabetes"},
    ]


def test_reordered_classes_select_positive_column(trained_artifacts, monkeypatch):
    original_load = gate.joblib.load

    class Reordered:
        classes_ = np.array([1, 0])

        def __init__(self, model):
            self._model = model

        def predict_proba(self, X):
            return self._model.predict_proba(X)[:, ::-1]

    expected = gate.compare_releases(trained_artifacts, trained_artifacts)
    monkeypatch.setattr(gate.joblib, "load", lambda *a: Reordered(original_load(*a)))
    assert gate.compare_releases(trained_artifacts, trained_artifacts) == expected


def test_release_edit_during_comparison_discards_partial_metrics(trained_artifacts, tmp_path, monkeypatch):
    candidate = tmp_path / "changed"
    shutil.copytree(trained_artifacts, candidate)
    original_load = gate.joblib.load
    calls = []

    def edit_after_read(path):
        calls.append(path)
        model = original_load(path)
        (candidate / "heart_disease_model.joblib").write_bytes(b"replaced")
        return model

    monkeypatch.setattr(gate.joblib, "load", edit_after_read)
    report = gate.compare_releases(trained_artifacts, candidate)
    assert report["status"] == "unavailable" and not report["diseases"]
    assert report["issues"] == [{"reason": "release_changed", "side": "candidate"}]
    assert len(calls) == 1


def test_operational_threshold_boundaries_are_inclusive():
    baseline = {"roc_auc": .8, "brier": .2, "recall": .7}
    boundary = {"roc_auc": .79, "brier": .21, "recall": .65}
    worse = {"roc_auc": .789999, "brier": .210001, "recall": .649999}
    improved = {"roc_auc": .81, "brier": .19, "recall": .71}
    assert not any(r["blocked"] for r in gate._regressions(baseline, boundary).values())
    assert all(r["blocked"] for r in gate._regressions(baseline, worse).values())
    assert not any(r["blocked"] for r in gate._regressions(baseline, improved).values())
