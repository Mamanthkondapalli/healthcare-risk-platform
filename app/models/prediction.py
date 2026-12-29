"""Stored prediction: one row per (patient, disease, run)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.extensions import db


class Prediction(db.Model):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(
        db.ForeignKey("patients.id", ondelete="CASCADE"), index=True
    )
    prediction_date: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc), index=True
    )
    disease: Mapped[str] = mapped_column(db.String(30), index=True)
    risk_probability: Mapped[float] = mapped_column(db.Float)
    risk_level: Mapped[str] = mapped_column(db.String(10))
    # JSON keeps the variable-length attribution list queryable without
    # an extra table; it is written once and never updated in place.
    top_features: Mapped[list] = mapped_column(db.JSON, default=list)
    clinical_adjustments: Mapped[list] = mapped_column(db.JSON, default=list)
    # Legacy rows predate verified model releases: NULL means unknown, never backfilled.
    model_release_id: Mapped[str | None] = mapped_column(db.String(64), nullable=True)

    patient: Mapped["Patient"] = relationship(back_populates="predictions")  # noqa: F821

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "prediction_date": self.prediction_date.isoformat(),
            "disease": self.disease,
            "risk_probability": self.risk_probability,
            "risk_level": self.risk_level,
            "top_features": self.top_features,
            "clinical_adjustments": self.clinical_adjustments,
            "model_release_id": self.model_release_id,
        }

    def __repr__(self) -> str:
        return f"<Prediction {self.disease} p={self.risk_probability:.2f} {self.risk_level}>"
