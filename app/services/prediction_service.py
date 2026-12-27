"""Runs risk predictions for patients and persists the results."""

from __future__ import annotations

import logging

from app.models.patient import Patient
from app.models.prediction import Prediction
from app.repositories.prediction_repository import PredictionRepository
from app.services.recommendation_service import RecommendationService
from ml.inference.predictor import PatientInput, PredictionResult, get_predictor

logger = logging.getLogger(__name__)


class PredictionService:
    @staticmethod
    def models_ready() -> bool:
        """Structural model-bundle readiness, not full application health."""
        return get_predictor().is_ready()

    @staticmethod
    def patient_to_input(patient: Patient) -> PatientInput:
        """Map an ORM patient onto the ML input contract."""
        return PatientInput(
            age=float(patient.age),
            gender=patient.gender,
            height_cm=float(patient.height_cm),
            weight_kg=float(patient.weight_kg),
            systolic_bp=float(patient.systolic_bp),
            diastolic_bp=float(patient.diastolic_bp),
            glucose_mgdl=float(patient.glucose),
            cholesterol_mgdl=float(patient.cholesterol),
            smoking=bool(patient.smoking),
            physical_activity=bool(patient.physical_activity),
            family_history=bool(patient.family_history),
        )

    @classmethod
    def predict_and_store(cls, patient: Patient) -> list[dict]:
        """Predict both diseases, persist rows, return enriched results.

        Each returned dict is a ``PredictionResult`` plus generated
        recommendations, ready for the template or JSON response.
        """
        predictor = get_predictor()
        if not predictor.is_ready():
            raise RuntimeError(
                "Model artifact bundle incomplete or invalid — contact the operator"
            )

        results: list[PredictionResult] = predictor.predict_all(
            cls.patient_to_input(patient)
        )
        rows = [
            Prediction(
                patient_id=patient.id,
                disease=result.disease,
                risk_probability=result.probability,
                risk_level=result.risk_level,
                top_features=result.top_features,
                clinical_adjustments=result.adjustments,
            )
            for result in results
        ]
        PredictionRepository.add_all(rows)
        logger.info(
            "Stored %d predictions for patient id=%d", len(rows), patient.id
        )

        enriched = []
        for result in results:
            payload = result.to_dict()
            payload["recommendations"] = RecommendationService.for_prediction(
                patient, result
            )
            enriched.append(payload)
        return enriched

    @staticmethod
    def history_for(patient: Patient) -> list[Prediction]:
        return PredictionRepository.for_patient(patient.id)
