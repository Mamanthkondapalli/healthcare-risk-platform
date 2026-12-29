"""Runs risk predictions for patients and persists the results."""

from __future__ import annotations

import logging
import re

from app.models.patient import Patient
from app.models.prediction import Prediction
from app.repositories.prediction_repository import PredictionRepository
from app.services.recommendation_service import RecommendationService
from ml.inference.predictor import PatientInput, PredictionResult, get_predictor
from ml.preprocessing import schema

logger = logging.getLogger(__name__)


class PredictionService:
    @staticmethod
    def models_ready() -> bool:
        """Verified model-release readiness, not full application health."""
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
        results: list[PredictionResult] = predictor.predict_all(
            cls.patient_to_input(patient)
        )
        # Trust the release attached to the actual result, never a later
        # filesystem read or client-supplied field. Fail closed on inconsistent
        # provenance before saving either disease.
        release_ids = [result.model_release_id for result in results]
        expected_diseases = {disease.value for disease in schema.Disease}
        if (
            len(results) != len(expected_diseases)
            or {result.disease for result in results} != expected_diseases
            or any(
                not isinstance(release_id, str)
                or not re.fullmatch(r"[0-9a-f]{64}", release_id)
                for release_id in release_ids
            )
            or len(set(release_ids)) != 1
        ):
            raise RuntimeError(
                "Prediction model release provenance unavailable — contact the operator"
            )
        rows = [
            Prediction(
                patient_id=patient.id,
                disease=result.disease,
                risk_probability=result.probability,
                risk_level=result.risk_level,
                top_features=result.top_features,
                clinical_adjustments=result.adjustments,
                model_release_id=result.model_release_id,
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
