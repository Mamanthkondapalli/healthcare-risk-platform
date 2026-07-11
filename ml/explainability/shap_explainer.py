"""Per-prediction explanations via SHAP, with a graceful fallback.

Explanations run against the *uncalibrated* best pipeline (persisted
alongside the calibrated one): probability calibration is monotonic,
so feature-attribution rankings on the base model remain valid, and
tree/linear explainers cannot see through ``CalibratedClassifierCV``.

If SHAP is unavailable at runtime the explainer degrades to global
model importances so the product keeps working.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.preprocessing import schema
from ml.preprocessing.pipeline import output_feature_names

logger = logging.getLogger(__name__)

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover — exercised only without shap installed
    SHAP_AVAILABLE = False

# Human-readable names for the UI.
FEATURE_LABELS: dict[str, str] = {
    "age_years": "Age",
    "bmi": "BMI",
    "sex": "Sex",
    "high_bp": "High blood pressure",
    "high_chol": "High cholesterol",
    "smoker": "Smoking",
    "phys_activity": "Physical activity",
    "lifestyle_risk_score": "Lifestyle risk score",
    "metabolic_risk_index": "Metabolic risk index",
    "smoking_risk": "Smoking risk",
    "exercise_score": "Exercise score",
}


def _label(raw_name: str) -> str:
    base, _, category = raw_name.partition("=")
    if category:
        return f"{base.replace('_', ' ').title()}: {category}"
    return FEATURE_LABELS.get(base, base.replace("_", " ").title())


class PredictionExplainer:
    """Explains individual predictions of a fitted model pipeline."""

    def __init__(self, model_pipeline: Pipeline, background: pd.DataFrame) -> None:
        self._pipeline = model_pipeline
        self._preprocessor = model_pipeline.named_steps["preprocess"]
        self._classifier = model_pipeline.named_steps["classifier"]
        self._feature_names = output_feature_names(self._preprocessor)
        self._background = self._preprocessor.transform(background[schema.MODEL_FEATURES])
        self._shap_explainer = self._build_shap_explainer() if SHAP_AVAILABLE else None

    def _build_shap_explainer(self):
        """Pick the fastest exact explainer for the classifier family."""
        background = self._dense(self._background)
        try:
            classifier_name = type(self._classifier).__name__
            if hasattr(self._classifier, "feature_importances_") or "XGB" in classifier_name:
                return shap.TreeExplainer(self._classifier)
            if hasattr(self._classifier, "coef_"):
                masker = shap.maskers.Independent(background, max_samples=100)
                return shap.LinearExplainer(self._classifier, masker)
        except Exception:  # noqa: BLE001
            logger.exception("SHAP explainer construction failed; using fallback")
        return None

    @staticmethod
    def _dense(matrix) -> np.ndarray:
        return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)

    def top_features(self, row: pd.DataFrame, k: int = 5) -> list[dict]:
        """Top-k contributing features for one canonical+engineered row.

        Returns ``[{"feature", "contribution", "direction"}]`` sorted by
        absolute contribution. Positive contributions increase risk.
        """
        transformed = self._dense(self._preprocessor.transform(row[schema.MODEL_FEATURES]))
        if self._shap_explainer is not None:
            values = self._shap_explainer.shap_values(transformed)
            if isinstance(values, list):  # some explainers return per-class lists
                values = values[-1]
            values = np.asarray(values)
            if values.ndim == 3:  # (rows, features, classes)
                values = values[:, :, -1]
            contributions = values[0]
        else:
            contributions = self._fallback_contributions(transformed[0])

        order = np.argsort(np.abs(contributions))[::-1][:k]
        return [
            {
                "feature": _label(self._feature_names[i]),
                "contribution": round(float(contributions[i]), 4),
                "direction": "increases" if contributions[i] > 0 else "decreases",
            }
            for i in order
            if abs(contributions[i]) > 1e-9
        ]

    def _fallback_contributions(self, transformed_row: np.ndarray) -> np.ndarray:
        """Global-importance approximation when SHAP is unavailable."""
        if hasattr(self._classifier, "coef_"):
            return self._classifier.coef_[0] * transformed_row
        if hasattr(self._classifier, "feature_importances_"):
            centered = transformed_row - self._dense(self._background).mean(axis=0)
            return self._classifier.feature_importances_ * np.sign(centered)
        return np.zeros_like(transformed_row)

    def global_importances(self) -> list[tuple[str, float]]:
        """Model-level feature importances for the performance dashboard."""
        if hasattr(self._classifier, "feature_importances_"):
            values = self._classifier.feature_importances_
        elif hasattr(self._classifier, "coef_"):
            values = np.abs(self._classifier.coef_[0])
        else:
            return []
        pairs = sorted(zip(self._feature_names, values), key=lambda p: p[1], reverse=True)
        return [(_label(name), round(float(value), 4)) for name, value in pairs]
