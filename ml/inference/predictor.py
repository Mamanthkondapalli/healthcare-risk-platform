"""Risk prediction service used by the web application.

Wraps the persisted calibrated models with:

* patient-record → canonical-feature mapping,
* the rule-based clinical adjustment layer (fasting glucose, family
  history and Stage-2 hypertension are absent from the training data,
  so they adjust the discrete risk band — with explicit reasons —
  rather than being fed silently into the statistical model),
* SHAP-based top-feature attribution.

Artifacts are loaded lazily and cached per process.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from ml.explainability.shap_explainer import PredictionExplainer
from ml.inference.artifact_check import ARTIFACT_DIR
from ml.inference.release_manifest import check_release_bundle
from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import bp_category, engineer_features

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class PatientInput:
    """Validated clinical inputs for one prediction."""

    age: float
    gender: str  # "Male" | "Female"
    height_cm: float
    weight_kg: float
    systolic_bp: float
    diastolic_bp: float
    glucose_mgdl: float
    cholesterol_mgdl: float
    smoking: bool
    physical_activity: bool
    family_history: bool

    @property
    def bmi(self) -> float:
        return round(self.weight_kg / (self.height_cm / 100) ** 2, 1)


@dataclass
class PredictionResult:
    """Everything the UI and API need to render one prediction."""

    disease: str
    probability: float
    risk_level: str
    model_risk_level: str
    adjustments: list[str] = field(default_factory=list)
    top_features: list[dict] = field(default_factory=list)
    # None is only for manually constructed/legacy results; serving pins a release.
    model_release_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "disease": self.disease,
            "risk_probability": self.probability,
            "risk_level": self.risk_level,
            "model_risk_level": self.model_risk_level,
            "clinical_adjustments": self.adjustments,
            "top_features": self.top_features,
            "model_release_id": self.model_release_id,
        }


_RISK_ORDER = [schema.RiskLevel.LOW, schema.RiskLevel.MEDIUM, schema.RiskLevel.HIGH]


def _escalate(level: schema.RiskLevel) -> schema.RiskLevel:
    index = min(_RISK_ORDER.index(level) + 1, len(_RISK_ORDER) - 1)
    return _RISK_ORDER[index]


class RiskPredictor:
    """Loads persisted artifacts and produces explained predictions."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        self._artifact_dir = artifact_dir
        self._models: dict[schema.Disease, object] = {}
        self._explainers: dict[schema.Disease, PredictionExplainer] = {}
        self._lock = threading.Lock()
        self._release_id: str | None = None

    # -- artifact access ----------------------------------------------------

    def is_ready(self) -> bool:
        """Require a verified release and pin its identity for this process."""
        with self._lock:
            report = check_release_bundle(self._artifact_dir)
            if report["status"] != "ready":
                return False
            if self._release_id is None:
                self._release_id = report["release_id"]
            return self._release_id == report["release_id"]

    def _require_ready(self) -> str:
        if not self.is_ready() or self._release_id is None:
            raise RuntimeError(
                "Model artifact bundle incomplete or invalid — contact the operator"
            )
        # Once verified, the process pin is never reassigned. Carry that pin
        # into each result instead of consulting a potentially changed manifest.
        return self._release_id

    def _model(self, disease: schema.Disease):
        with self._lock:
            if disease not in self._models:
                path = self._artifact_dir / f"{disease.value}_model.joblib"
                logger.info("Loading model artifact %s", path)
                self._models[disease] = joblib.load(path)
            return self._models[disease]

    def _explainer(self, disease: schema.Disease) -> PredictionExplainer:
        with self._lock:
            if disease not in self._explainers:
                pipeline = joblib.load(
                    self._artifact_dir / f"{disease.value}_explainer_model.joblib"
                )
                background = joblib.load(
                    self._artifact_dir / f"{disease.value}_background.joblib"
                )
                self._explainers[disease] = PredictionExplainer(pipeline, background)
            return self._explainers[disease]

    def metrics(self, disease: schema.Disease) -> dict | None:
        path = self._artifact_dir / f"{disease.value}_metrics.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _baseline_rate(self, disease: schema.Disease) -> float | None:
        """Training-set prevalence, used for prevalence-relative risk bands."""
        metrics = self.metrics(disease)
        return metrics.get("positive_rate") if metrics else None

    # -- prediction ---------------------------------------------------------

    def predict(self, patient: PatientInput, disease: schema.Disease) -> PredictionResult:
        """Calibrated probability + adjusted risk band + top features."""
        release_id = self._require_ready()
        return self._predict(patient, disease, release_id)

    def _predict(
        self, patient: PatientInput, disease: schema.Disease, release_id: str,
    ) -> PredictionResult:
        row = engineer_features(self._to_canonical(patient))
        probability = float(
            self._model(disease).predict_proba(row[schema.MODEL_FEATURES])[0, 1]
        )
        model_level = schema.risk_level_for(probability, self._baseline_rate(disease))
        adjusted_level, adjustments = self._apply_clinical_rules(
            patient, disease, model_level
        )
        top = self._explainer(disease).top_features(row)

        return PredictionResult(
            disease=disease.value,
            probability=round(probability, 4),
            risk_level=adjusted_level.value,
            model_risk_level=model_level.value,
            adjustments=adjustments,
            top_features=top,
            model_release_id=release_id,
        )

    def predict_all(self, patient: PatientInput) -> list[PredictionResult]:
        release_id = self._require_ready()
        return [self._predict(patient, disease, release_id) for disease in schema.Disease]

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _to_canonical(patient: PatientInput) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "age_years": float(patient.age),
                    "bmi": patient.bmi,
                    "sex": 1.0 if patient.gender.lower() == "male" else 0.0,
                    "high_bp": 1.0
                    if patient.systolic_bp >= schema.HIGH_BP_SYSTOLIC
                    or patient.diastolic_bp >= 80
                    else 0.0,
                    "high_chol": 1.0
                    if patient.cholesterol_mgdl >= schema.HIGH_CHOLESTEROL_MGDL
                    else 0.0,
                    "smoker": 1.0 if patient.smoking else 0.0,
                    "phys_activity": 1.0 if patient.physical_activity else 0.0,
                }
            ]
        )

    @staticmethod
    def _apply_clinical_rules(
        patient: PatientInput, disease: schema.Disease, level: schema.RiskLevel
    ) -> tuple[schema.RiskLevel, list[str]]:
        """Documented escalation rules for inputs the model cannot see."""
        adjustments: list[str] = []

        if disease is schema.Disease.DIABETES:
            if patient.glucose_mgdl >= schema.GLUCOSE_DIABETES:
                level = schema.RiskLevel.HIGH
                adjustments.append(
                    f"Fasting glucose {patient.glucose_mgdl:.0f} mg/dL is in the "
                    "diabetic range (≥126) — risk escalated to High"
                )
            elif patient.glucose_mgdl >= schema.GLUCOSE_PREDIABETES:
                level = _escalate(level)
                adjustments.append(
                    f"Fasting glucose {patient.glucose_mgdl:.0f} mg/dL is in the "
                    "prediabetic range (100-125) — risk escalated one band"
                )

        if disease is schema.Disease.HEART_DISEASE:
            category = bp_category(patient.systolic_bp, patient.diastolic_bp)
            if category == "Stage 2 Hypertension":
                level = _escalate(level)
                adjustments.append(
                    "Blood pressure is Stage 2 Hypertension — risk escalated one band"
                )

        if patient.family_history:
            level = _escalate(level)
            adjustments.append(
                "Family history of chronic disease — risk escalated one band"
            )

        return level, adjustments


# Process-wide singleton: model artifacts are large and immutable.
_predictor: RiskPredictor | None = None
_singleton_lock = threading.Lock()


def get_predictor() -> RiskPredictor:
    global _predictor
    with _singleton_lock:
        if _predictor is None:
            _predictor = RiskPredictor()
        return _predictor
