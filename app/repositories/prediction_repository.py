"""Data access for :class:`~app.models.prediction.Prediction`."""

from __future__ import annotations

from sqlalchemy import func, select

from app.extensions import db
from app.models.prediction import Prediction


class PredictionRepository:
    """Persistence and aggregate queries over stored predictions."""

    @staticmethod
    def add_all(predictions: list[Prediction]) -> None:
        db.session.add_all(predictions)
        db.session.commit()

    @staticmethod
    def for_patient(patient_id: int) -> list[Prediction]:
        return list(
            db.session.scalars(
                select(Prediction)
                .where(Prediction.patient_id == patient_id)
                .order_by(Prediction.prediction_date.desc())
            )
        )

    @staticmethod
    def count() -> int:
        return db.session.scalar(select(func.count(Prediction.id))) or 0

    @staticmethod
    def risk_level_counts(disease: str | None = None) -> dict[str, int]:
        query = select(Prediction.risk_level, func.count(Prediction.id)).group_by(
            Prediction.risk_level
        )
        if disease:
            query = query.where(Prediction.disease == disease)
        return {level: count for level, count in db.session.execute(query)}

    @staticmethod
    def disease_counts() -> dict[str, int]:
        rows = db.session.execute(
            select(Prediction.disease, func.count(Prediction.id)).group_by(
                Prediction.disease
            )
        )
        return {disease: count for disease, count in rows}

    @staticmethod
    def probabilities(disease: str) -> list[float]:
        return list(
            db.session.scalars(
                select(Prediction.risk_probability).where(Prediction.disease == disease)
            )
        )

    @staticmethod
    def monthly_counts() -> list[tuple[str, int]]:
        """(YYYY-MM, count) pairs for the prediction-trend chart.

        Bucketing is done in Python so it works identically on SQLite
        (dev/tests) and PostgreSQL (production).
        """
        dates = db.session.scalars(select(Prediction.prediction_date))
        buckets: dict[str, int] = {}
        for date in dates:
            key = date.strftime("%Y-%m")
            buckets[key] = buckets.get(key, 0) + 1
        return sorted(buckets.items())
