"""Aggregations backing the analytics dashboard and /analytics API."""

from __future__ import annotations

import numpy as np

from app.repositories.patient_repository import PatientRepository
from app.repositories.prediction_repository import PredictionRepository
from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import bmi_category


class AnalyticsService:
    @staticmethod
    def summary() -> dict:
        """Everything the analytics dashboard charts need, in one payload."""
        ages = PatientRepository.age_values()
        bmis = PatientRepository.bmi_values()

        return {
            "totals": {
                "patients": PatientRepository.count(),
                "predictions": PredictionRepository.count(),
            },
            "risk_distribution": {
                disease.value: PredictionRepository.risk_level_counts(disease.value)
                for disease in schema.Disease
            },
            "disease_counts": PredictionRepository.disease_counts(),
            "prediction_trends": [
                {"month": month, "count": count}
                for month, count in PredictionRepository.monthly_counts()
            ],
            "age_distribution": _histogram(ages, bins=[18, 30, 40, 50, 60, 70, 80, 100]),
            "gender_distribution": PatientRepository.gender_counts(),
            "bmi_distribution": _category_counts(bmis),
            "probability_histograms": {
                disease.value: _histogram(
                    PredictionRepository.probabilities(disease.value),
                    bins=list(np.linspace(0, 1, 11)),
                )
                for disease in schema.Disease
            },
        }


def _histogram(values: list[float], bins: list[float]) -> dict:
    counts, edges = np.histogram(values, bins=bins) if values else (
        np.zeros(len(bins) - 1, dtype=int), np.asarray(bins)
    )
    labels = [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    return {"labels": labels, "counts": counts.tolist()}


def _category_counts(bmis: list[float]) -> dict[str, int]:
    counts = {label: 0 for _, label in schema.BMI_CATEGORIES}
    for value in bmis:
        counts[bmi_category(value)] += 1
    return counts
