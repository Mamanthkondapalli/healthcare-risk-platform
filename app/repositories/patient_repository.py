"""Data access for :class:`~app.models.patient.Patient`."""

from __future__ import annotations

from sqlalchemy import func, select

from app.extensions import db
from app.models.patient import Patient


class PatientRepository:
    """CRUD and aggregate queries over patients."""

    @staticmethod
    def get(patient_id: int) -> Patient | None:
        return db.session.get(Patient, patient_id)

    @staticmethod
    def list_all(search: str | None = None) -> list[Patient]:
        query = select(Patient).order_by(Patient.name)
        if search:
            query = query.where(Patient.name.ilike(f"%{search}%"))
        return list(db.session.scalars(query))

    @staticmethod
    def add(patient: Patient) -> Patient:
        db.session.add(patient)
        db.session.commit()
        return patient

    @staticmethod
    def update() -> None:
        db.session.commit()

    @staticmethod
    def delete(patient: Patient) -> None:
        db.session.delete(patient)
        db.session.commit()

    @staticmethod
    def count() -> int:
        return db.session.scalar(select(func.count(Patient.id))) or 0

    @staticmethod
    def age_values() -> list[int]:
        return list(db.session.scalars(select(Patient.age)))

    @staticmethod
    def bmi_values() -> list[float]:
        return list(db.session.scalars(select(Patient.bmi)))

    @staticmethod
    def gender_counts() -> dict[str, int]:
        rows = db.session.execute(
            select(Patient.gender, func.count(Patient.id)).group_by(Patient.gender)
        )
        return {gender: count for gender, count in rows}
