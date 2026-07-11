"""Service-layer unit tests."""

import pytest

from app.services.patient_service import PatientService
from app.services.recommendation_service import RecommendationService
from ml.inference.predictor import PredictionResult
from tests.conftest import PATIENT_PAYLOAD


def test_patient_create_computes_bmi(app):
    patient = PatientService.create(dict(PATIENT_PAYLOAD))
    assert patient.bmi == pytest.approx(31.0, abs=0.1)  # 95kg @ 175cm
    assert patient.bmi_category == "Obese"
    assert patient.blood_pressure == "145/92"
    assert patient.bp_category == "Stage 2 Hypertension"


def test_patient_update_recomputes_bmi(app, patient):
    PatientService.update(patient, {"weight_kg": 70.0})
    assert patient.bmi == pytest.approx(22.9, abs=0.1)


def test_patient_search(app):
    PatientService.create({**PATIENT_PAYLOAD, "name": "Alice Zephyr"})
    PatientService.create({**PATIENT_PAYLOAD, "name": "Bob Yonder"})
    results = PatientService.list_all(search="zephyr")
    assert [p.name for p in results] == ["Alice Zephyr"]


def _result(level: str) -> PredictionResult:
    return PredictionResult(
        disease="diabetes", probability=0.5, risk_level=level, model_risk_level=level
    )


def test_recommendations_cover_risk_factors(app, patient):
    recommendations = RecommendationService.for_prediction(patient, _result("High"))
    text = " ".join(recommendations)
    assert "physical activity" in text
    assert "Weight management" in text
    assert "glucose monitoring" in text.lower() or "glucose" in text
    assert "Blood pressure monitoring" in text
    assert "cholesterol" in text.lower()
    assert "Smoking cessation" in text
    assert "screening" in text.lower()
    assert "Family history" in text


def test_healthy_patient_gets_few_recommendations(app):
    healthy = PatientService.create(
        {
            "name": "Healthy Person", "age": 30, "gender": "Female",
            "height_cm": 168.0, "weight_kg": 60.0, "systolic_bp": 112,
            "diastolic_bp": 72, "glucose": 85.0, "cholesterol": 165.0,
            "smoking": False, "physical_activity": True, "family_history": False,
        }
    )
    recommendations = RecommendationService.for_prediction(healthy, _result("Low"))
    assert recommendations == []
