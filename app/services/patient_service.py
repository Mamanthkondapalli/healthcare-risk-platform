"""Patient CRUD business logic."""

from __future__ import annotations

import logging

from app.models.patient import Patient
from app.repositories.patient_repository import PatientRepository

logger = logging.getLogger(__name__)

# Fields accepted from forms and the API, in one place.
PATIENT_FIELDS = (
    "name", "age", "gender", "height_cm", "weight_kg", "systolic_bp",
    "diastolic_bp", "glucose", "cholesterol", "smoking",
    "physical_activity", "family_history",
)


class PatientService:
    @staticmethod
    def _compute_bmi(height_cm: float, weight_kg: float) -> float:
        return round(weight_kg / (height_cm / 100) ** 2, 1)

    @classmethod
    def create(cls, data: dict) -> Patient:
        patient = Patient(**{field: data[field] for field in PATIENT_FIELDS})
        patient.bmi = cls._compute_bmi(patient.height_cm, patient.weight_kg)
        logger.info("Creating patient %r", patient.name)
        return PatientRepository.add(patient)

    @classmethod
    def update(cls, patient: Patient, data: dict) -> Patient:
        for field in PATIENT_FIELDS:
            if field in data:
                setattr(patient, field, data[field])
        patient.bmi = cls._compute_bmi(patient.height_cm, patient.weight_kg)
        PatientRepository.update()
        return patient

    @staticmethod
    def delete(patient: Patient) -> None:
        logger.info("Deleting patient id=%d", patient.id)
        PatientRepository.delete(patient)

    @staticmethod
    def get_or_404(patient_id: int) -> Patient:
        from flask import abort

        patient = PatientRepository.get(patient_id)
        if patient is None:
            abort(404)
        return patient

    @staticmethod
    def list_all(search: str | None = None) -> list[Patient]:
        return PatientRepository.list_all(search)
