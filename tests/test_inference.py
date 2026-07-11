"""Tests for the inference service: predictions, adjustments, explanations."""

import pytest

from ml.inference.predictor import PatientInput
from ml.preprocessing import schema


def _patient(**overrides) -> PatientInput:
    values = dict(
        age=45.0, gender="Female", height_cm=165.0, weight_kg=60.0,
        systolic_bp=115.0, diastolic_bp=75.0, glucose_mgdl=85.0,
        cholesterol_mgdl=170.0, smoking=False, physical_activity=True,
        family_history=False,
    )
    values.update(overrides)
    return PatientInput(**values)


def test_predict_returns_valid_probability_and_level(predictor):
    result = predictor.predict(_patient(), schema.Disease.DIABETES)
    assert 0.0 <= result.probability <= 1.0
    assert result.risk_level in {"Low", "Medium", "High"}
    assert result.disease == "diabetes"


def test_predict_all_covers_both_diseases(predictor):
    results = predictor.predict_all(_patient())
    assert {result.disease for result in results} == {"diabetes", "heart_disease"}


def test_high_risk_profile_scores_higher_than_healthy(predictor):
    healthy = predictor.predict(_patient(), schema.Disease.DIABETES)
    risky = predictor.predict(
        _patient(age=68.0, weight_kg=110.0, systolic_bp=160.0, diastolic_bp=100.0,
                 cholesterol_mgdl=280.0, smoking=True, physical_activity=False),
        schema.Disease.DIABETES,
    )
    assert risky.probability > healthy.probability


def test_diabetic_glucose_escalates_to_high(predictor):
    result = predictor.predict(_patient(glucose_mgdl=140.0), schema.Disease.DIABETES)
    assert result.risk_level == "High"
    assert any("diabetic range" in adj for adj in result.adjustments)


def test_prediabetic_glucose_escalates_one_band(predictor):
    baseline = predictor.predict(_patient(), schema.Disease.DIABETES)
    escalated = predictor.predict(_patient(glucose_mgdl=110.0), schema.Disease.DIABETES)
    order = ["Low", "Medium", "High"]
    assert order.index(escalated.risk_level) >= order.index(baseline.model_risk_level)
    assert any("prediabetic" in adj for adj in escalated.adjustments)


def test_stage2_bp_escalates_heart_risk(predictor):
    result = predictor.predict(
        _patient(systolic_bp=165.0, diastolic_bp=100.0), schema.Disease.HEART_DISEASE
    )
    assert any("Stage 2" in adj for adj in result.adjustments)


def test_family_history_adds_adjustment(predictor):
    result = predictor.predict(_patient(family_history=True), schema.Disease.DIABETES)
    assert any("Family history" in adj for adj in result.adjustments)


def test_top_features_present_and_ordered(predictor):
    result = predictor.predict(_patient(smoking=True), schema.Disease.HEART_DISEASE)
    assert 1 <= len(result.top_features) <= 5
    magnitudes = [abs(feature["contribution"]) for feature in result.top_features]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for feature in result.top_features:
        assert feature["direction"] in {"increases", "decreases"}


def test_bmi_computed_from_height_weight():
    patient = _patient(height_cm=180.0, weight_kg=81.0)
    assert patient.bmi == pytest.approx(25.0, abs=0.1)


def test_metrics_loadable(predictor):
    metrics = predictor.metrics(schema.Disease.DIABETES)
    assert metrics is not None
    assert "calibrated_test_metrics" in metrics
