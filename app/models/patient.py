"""Patient record.

Blood pressure is stored as separate systolic/diastolic integers
rather than a single "120/80" string: a composite value would violate
first normal form and make range queries (e.g. "all Stage 2 patients")
impossible in SQL. A ``blood_pressure`` display property preserves the
familiar reading.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.extensions import db
from ml.preprocessing.feature_engineering import bmi_category, bp_category


class Patient(db.Model):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(db.String(120), index=True)
    age: Mapped[int] = mapped_column(db.Integer)
    gender: Mapped[str] = mapped_column(db.String(10))
    height_cm: Mapped[float] = mapped_column(db.Float)
    weight_kg: Mapped[float] = mapped_column(db.Float)
    bmi: Mapped[float] = mapped_column(db.Float)
    systolic_bp: Mapped[int] = mapped_column(db.Integer)
    diastolic_bp: Mapped[int] = mapped_column(db.Integer)
    glucose: Mapped[float] = mapped_column(db.Float)
    cholesterol: Mapped[float] = mapped_column(db.Float)
    smoking: Mapped[bool] = mapped_column(db.Boolean, default=False)
    physical_activity: Mapped[bool] = mapped_column(db.Boolean, default=True)
    family_history: Mapped[bool] = mapped_column(db.Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    predictions: Mapped[list["Prediction"]] = relationship(  # noqa: F821
        back_populates="patient", cascade="all, delete-orphan", lazy="selectin"
    )

    @property
    def blood_pressure(self) -> str:
        return f"{self.systolic_bp}/{self.diastolic_bp}"

    @property
    def bmi_category(self) -> str:
        return bmi_category(self.bmi)

    @property
    def bp_category(self) -> str:
        return bp_category(self.systolic_bp, self.diastolic_bp)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "age": self.age,
            "gender": self.gender,
            "height_cm": self.height_cm,
            "weight_kg": self.weight_kg,
            "bmi": self.bmi,
            "bmi_category": self.bmi_category,
            "blood_pressure": self.blood_pressure,
            "bp_category": self.bp_category,
            "glucose": self.glucose,
            "cholesterol": self.cholesterol,
            "smoking": self.smoking,
            "physical_activity": self.physical_activity,
            "family_history": self.family_history,
        }

    def __repr__(self) -> str:
        return f"<Patient {self.id} {self.name}>"
