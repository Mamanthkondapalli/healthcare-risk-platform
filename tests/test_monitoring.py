"""Synthetic release diagnostics: training-only reference, fixed bins and CLI."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ml import monitoring as m
from ml.inference.release_manifest import publish_manifest, check_release_bundle
from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import engineer_features
from ml.training import train
from ml.training.data_loader import generate_synthetic_cohort


def frame(n=100, seed=42):
    return engineer_features(generate_synthetic_cohort(n, seed))[schema.MODEL_FEATURES].copy()


def test_same_window_has_zero_psi_without_json_nonfinite():
    original = frame()
    reference = m.build_reference(original)
    report = m.score_window(reference, original)
    assert report["status"] == "stable"
    assert report["feature_status_counts"]["stable"] == len(schema.MODEL_FEATURES)
    for feature in report["features"].values():
        assert feature["psi"] == pytest.approx(0)
        assert sum(feature["window_counts"]) == 100
        assert feature["window_unbinned_valid"] == 0
    json.dumps(report, allow_nan=False)


def test_fixed_numeric_bin_edges_and_constant_reference():
    original = frame()
    original["bmi"] = 25.0
    reference = m.build_reference(original)
    assert reference["features"]["bmi"]["edges"] == [25.0]
    assert reference["features"]["bmi"]["counts"] == [0, 100, 0]
    shifted = original.copy()
    shifted.loc[:24, "bmi"] = 24.0
    shifted.loc[75:, "bmi"] = 25.1
    result = m.score_window(reference, shifted)["features"]["bmi"]
    assert result["window_counts"] == [25, 50, 25]
    assert result["window_outside_reference"] == 50
    assert result["outside_reference_rate"] == .5
    assert result["status"] == "alert"
    assert result["psi"] > .25


def test_exact_quantile_boundary_and_empty_bucket():
    original = frame()
    original["bmi"] = np.arange(100, dtype=float)
    ref = m.build_reference(original)
    edges = ref["features"]["bmi"]["edges"]
    assert len(edges) == 11
    window = original.copy()
    window["bmi"] = edges[1]
    window.loc[0, "bmi"] = edges[0]
    window.loc[1, "bmi"] = edges[-1]
    window.loc[2, "bmi"] = -1.0
    window.loc[3, "bmi"] = 100.0
    report = m.score_window(ref, window)["features"]["bmi"]
    counts = report["window_counts"]
    assert counts[0] == counts[-1] == 1
    assert counts[1] == counts[-2] == 1
    assert counts[2] == 96
    assert sum(counts) == 100
    assert np.isfinite(report["psi"])


def test_missing_invalid_and_unknown_are_distinct_denominator():
    original = frame()
    window = original.copy()
    window["bmi"] = window["bmi"].astype(object)
    window.loc[:11, "bmi"] = None
    window.loc[12:21, "bmi"] = float("inf")
    window.loc[22:31, "bmi"] = "invalid"
    window.loc[:19, "bmi_category"] = "unknown"
    window.loc[:19, "smoker"] = 2.0
    report = m.score_window(m.build_reference(original), window)
    bmi = report["features"]["bmi"]
    assert (bmi["window_missing"], bmi["window_invalid"], bmi["window_valid"]) == (12, 20, 68)
    assert bmi["window_missing_rate"] == .12
    assert bmi["window_invalid_rate"] == .2
    assert bmi["status"] == "alert"
    for name in ("bmi_category", "smoker"):
        assert report["features"][name]["window_invalid"] == 20
        assert report["features"][name]["status"] == "alert"


def test_all_missing_large_window_is_quality_alert_no_psi():
    original = frame()
    window = original.copy()
    window["bmi"] = np.nan
    result = m.score_window(m.build_reference(original), window)
    assert result["status"] == "alert"
    assert result["features"]["bmi"]["psi"] is None
    assert result["features"]["bmi"]["window_missing_rate"] == 1.0


@pytest.mark.parametrize("rows", [0, 20, 49])
def test_small_total_window_is_insufficient(rows):
    original = frame()
    window = original.iloc[:rows].copy()
    window["bmi"] = np.nan
    report = m.score_window(m.build_reference(original), window)
    assert report["status"] == "insufficient"
    assert report["features"]["bmi"]["psi"] is None
    assert report["features"]["bmi"]["outside_reference_rate"] == (0.0 if rows else None)
    json.dumps(report, allow_nan=False)


def test_empty_numeric_reference_cannot_score_window():
    original = frame()
    original["bmi"] = np.nan
    window = frame()
    report = m.score_window(m.build_reference(original), window)
    bmi = report["features"]["bmi"]
    assert bmi["status"] == "insufficient"
    assert bmi["reference_valid"] == 0
    assert bmi["window_unbinned_valid"] == 100
    assert bmi["psi"] is None and bmi["outside_reference_rate"] is None


def test_reference_does_not_change_with_valid_holdout_shift():
    raw = generate_synthetic_cohort(400)
    X_train, holdout, y_train, _ = train.split_labeled_features(raw, schema.Disease.DIABETES)
    shifted = raw.copy()
    shifted.loc[holdout.index, "bmi"] = 69.0
    shifted.loc[holdout.index, "age_years"] = 99.0
    alternate, _, y_alternate, _ = train.split_labeled_features(shifted, schema.Disease.DIABETES)
    first, _, _, _ = train_test_split(X_train, y_train, train_size=150, stratify=y_train, random_state=train.RANDOM_STATE)
    second, _, _, _ = train_test_split(alternate, y_alternate, train_size=150, stratify=y_alternate, random_state=train.RANDOM_STATE)
    assert m.build_reference(first) == m.build_reference(second)
    assert m.build_reference(first)["rows"] == 150


def test_reference_matches_exact_real_training_rows(trained_artifacts):
    raw = generate_synthetic_cohort(3000)
    for disease in schema.Disease:
        X_train, _, _, _ = train.split_labeled_features(raw, disease)
        metadata = json.loads((trained_artifacts / f"{disease.value}_metrics.json").read_text())
        assert metadata[m.REFERENCE_KEY] == m.build_reference(X_train, disease=disease)
        assert metadata["training_rows"] == metadata[m.REFERENCE_KEY]["rows"] == 2400


def test_train_cap_reference_and_survey_absence(tmp_path, monkeypatch):
    raw = generate_synthetic_cohort(400)
    X_train, _, y_train, _ = train.split_labeled_features(raw, schema.Disease.DIABETES)
    capped, _, _, _ = train_test_split(X_train, y_train, train_size=150, stratify=y_train, random_state=train.RANDOM_STATE)
    from sklearn.linear_model import LogisticRegression
    monkeypatch.setattr(train, "candidate_specs", lambda _: [
        train.CandidateSpec("lr", LogisticRegression(max_iter=2000), {"classifier__C": [1.0]})
    ])
    monkeypatch.setattr(train.evaluate, "save_diagnostic_plots", lambda *a, **k: None)
    # Exercise the real cap and persistence path; no need for a second full search.
    for source in ("synthetic", "brfss_cache"):
        dest = tmp_path / source
        train.train_disease_model(raw, schema.Disease.DIABETES, 150,
                                  dataset_source=source, artifact_dir=dest, plot_dir=dest)
        metadata = json.loads((dest / "diabetes_metrics.json").read_text())
        assert metadata["training_rows"] == 150
        if source == "synthetic":
            assert metadata[m.REFERENCE_KEY] == m.build_reference(capped, disease=schema.Disease.DIABETES)
        else:
            assert m.REFERENCE_KEY not in metadata


def run_cli(bundle, scenario="baseline", disease="diabetes"):
    proc = subprocess.run([sys.executable, "-m", "ml.monitoring", "--artifact-dir", str(bundle),
                           "--scenario", scenario, "--disease", disease], capture_output=True, text=True)
    return proc.returncode, json.loads(proc.stdout), proc.stdout


def test_actual_cli_synthetic_scenarios_and_readonly(trained_artifacts):
    before = {p.name: p.read_bytes() for p in trained_artifacts.iterdir() if p.is_file()}
    release = check_release_bundle(trained_artifacts)["release_id"]
    for disease in ("diabetes", "heart_disease"):
        code, baseline, raw = run_cli(trained_artifacts, disease=disease)
        assert code == 0 and baseline["status"] == "stable"
        assert baseline["release_id"] == release
        assert baseline["window_rows"] == 2000 and baseline["reference_rows"] == 2400
        assert run_cli(trained_artifacts, disease=disease)[2] == raw
        code, shifted, _ = run_cli(trained_artifacts, "shifted", disease)
        assert code == 1 and shifted["status"] == "alert"
        assert shifted["features"]["bmi"]["outside_reference_rate"] >= .12
        assert shifted["features"]["age_years"]["window_missing_rate"] == .125
        code, tiny, _ = run_cli(trained_artifacts, "small", disease)
        assert code == 2 and tiny["status"] == "insufficient"
        assert tiny["window_rows"] == 20
    assert before == {p.name: p.read_bytes() for p in trained_artifacts.iterdir() if p.is_file()}


@pytest.mark.parametrize(("operation", "reason"), [
    ("remove", "reference_missing"),
    ("invalid_counts", "reference_invalid"),
    ("wrong_rows", "reference_invalid"),
    ("wrong_disease", "reference_invalid"),
    ("not_synthetic", "synthetic_reference_required"),
    ("tamper", "release_not_ready"),
])
def test_verified_release_reference_failure(trained_artifacts, tmp_path, operation, reason):
    shutil.copytree(trained_artifacts, tmp_path / "bundle")
    bundle = tmp_path / "bundle"
    path = bundle / "diabetes_metrics.json"
    metadata = json.loads(path.read_text())
    if operation == "remove":
        del metadata[m.REFERENCE_KEY]
    elif operation == "invalid_counts":
        metadata[m.REFERENCE_KEY]["features"]["bmi"]["counts"][1] += 1
    elif operation == "wrong_rows":
        metadata["training_rows"] += 1
    elif operation == "wrong_disease":
        metadata[m.REFERENCE_KEY]["disease"] = "heart_disease"
    elif operation == "not_synthetic":
        metadata["dataset_source"] = "brfss_cache"
    elif operation == "tamper":
        metadata[m.REFERENCE_KEY]["features"]["bmi"]["counts"][1] += 1
    path.write_text(json.dumps(metadata))
    if operation != "tamper":
        publish_manifest(bundle)
        assert check_release_bundle(bundle)["status"] == "ready"  # optional monitor only
    code, report, _ = run_cli(bundle)
    assert code == 2 and report["status"] == "unavailable" and report["reason"] == reason
    assert "features" not in report


def test_reference_rejects_huge_count_and_wrong_feature_schema():
    reference = m.build_reference(frame())
    reference["rows"] = 2**100
    reference["features"]["bmi"]["counts"][1] = 2**100
    with pytest.raises(ValueError, match="invalid reference"):
        m.score_window(reference, frame())
    with pytest.raises(ValueError, match="canonical"):
        m.build_reference(frame().drop(columns="bmi"))


@pytest.mark.parametrize(("missing_count", "expected"), [(24, "stable"), (25, "watch"), (30, "alert")])
def test_exact_percentage_point_quality_thresholds(missing_count, expected):
    original = frame()
    original["bmi"] = 25.0
    original.loc[:19, "bmi"] = np.nan
    window = original.copy()
    window.loc[:missing_count-1, "bmi"] = np.nan
    result = m.score_window(m.build_reference(original), window)["features"]["bmi"]
    assert result["psi"] == pytest.approx(0)
    assert result["status"] == expected
