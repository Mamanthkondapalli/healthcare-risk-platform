"""Canonical feature schema — the single source of truth for model inputs.

Both the training pipeline and the inference service import these
definitions, which prevents train/serve skew: a feature cannot exist
in training without the serving layer knowing how to produce it.

The models are trained on the CDC BRFSS health-indicators dataset.
Clinical measurements the dataset lacks (fasting glucose, family
history, exact blood-pressure readings) are handled by a documented
rule-based clinical adjustment layer on top of the model output —
see ``ml.inference.predictor`` — never fed silently into the model.
"""

from __future__ import annotations

from enum import Enum

# ---------------------------------------------------------------------------
# Diseases
# ---------------------------------------------------------------------------


class Disease(str, Enum):
    DIABETES = "diabetes"
    HEART_DISEASE = "heart_disease"


# BRFSS target column per disease.
TARGET_COLUMNS: dict[Disease, str] = {
    Disease.DIABETES: "Diabetes_binary",
    Disease.HEART_DISEASE: "HeartDiseaseorAttack",
}

# ---------------------------------------------------------------------------
# Canonical model inputs
# ---------------------------------------------------------------------------

# Raw features every caller must supply (dataset rows and live patients
# are both mapped onto exactly these columns).
RAW_NUMERIC: list[str] = ["age_years", "bmi"]
RAW_BINARY: list[str] = ["sex", "high_bp", "high_chol", "smoker", "phys_activity"]

# Engineered features, produced by ``feature_engineering.engineer_features``.
ENGINEERED_NUMERIC: list[str] = [
    "lifestyle_risk_score",
    "metabolic_risk_index",
    "smoking_risk",
    "exercise_score",
]
ENGINEERED_CATEGORICAL: list[str] = ["bmi_category", "age_group"]

NUMERIC_FEATURES: list[str] = RAW_NUMERIC + ENGINEERED_NUMERIC
BINARY_FEATURES: list[str] = list(RAW_BINARY)
CATEGORICAL_FEATURES: list[str] = list(ENGINEERED_CATEGORICAL)

MODEL_FEATURES: list[str] = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Clinical category definitions (used for engineering and for the UI)
# ---------------------------------------------------------------------------

BMI_CATEGORIES: list[tuple[float, str]] = [
    (18.5, "Underweight"),
    (25.0, "Normal"),
    (30.0, "Overweight"),
    (float("inf"), "Obese"),
]

# ACC/AHA blood-pressure categories keyed on (systolic, diastolic) mmHg.
BP_CATEGORIES: list[tuple[float, float, str]] = [
    (120, 80, "Normal"),
    (130, 80, "Elevated"),
    (140, 90, "Stage 1 Hypertension"),
    (float("inf"), float("inf"), "Stage 2 Hypertension"),
]

AGE_GROUP_BOUNDS: list[float] = [35, 50, 65]  # <35, 35-49, 50-64, 65+
AGE_GROUP_LABELS: list[str] = ["Under 35", "35-49", "50-64", "65+"]

# Total-cholesterol threshold (mg/dL) for the high_chol binary flag.
HIGH_CHOLESTEROL_MGDL: float = 240.0
# Systolic threshold for the high_bp binary flag (ACC/AHA stage 1).
HIGH_BP_SYSTOLIC: float = 130.0

# Fasting-glucose thresholds (mg/dL) used by the clinical adjustment layer.
GLUCOSE_PREDIABETES: float = 100.0
GLUCOSE_DIABETES: float = 126.0

# ---------------------------------------------------------------------------
# Risk levels
# ---------------------------------------------------------------------------


class RiskLevel(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


# Risk bands are *relative to disease prevalence*: a calibrated
# probability of 0.30 is unremarkable for a 25%-prevalence condition
# but a strong signal for a 9%-prevalence one. Medium starts at 1.5×
# the population baseline, High at 3× — mirroring how relative risk is
# communicated clinically. Fixed fallbacks apply when no baseline is
# available.
RISK_MULTIPLIER_MEDIUM: float = 1.5
RISK_MULTIPLIER_HIGH: float = 3.0
FALLBACK_THRESHOLDS: tuple[float, float] = (0.35, 0.65)


def risk_level_for(probability: float, baseline_rate: float | None = None) -> RiskLevel:
    """Map a calibrated probability to a discrete risk band.

    ``baseline_rate`` is the disease's population prevalence in the
    training data; bands are multiples of it (see module comment).
    """
    if baseline_rate is not None and 0 < baseline_rate < 1:
        medium = min(RISK_MULTIPLIER_MEDIUM * baseline_rate, 0.9)
        high = min(RISK_MULTIPLIER_HIGH * baseline_rate, 0.95)
    else:
        medium, high = FALLBACK_THRESHOLDS
    if probability < medium:
        return RiskLevel.LOW
    if probability < high:
        return RiskLevel.MEDIUM
    return RiskLevel.HIGH


# ---------------------------------------------------------------------------
# BRFSS dataset mapping
# ---------------------------------------------------------------------------

# BRFSS 13-level age category -> representative age in years (bucket midpoint).
BRFSS_AGE_MIDPOINTS: dict[int, float] = {
    1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52,
    8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 85,
}

# BRFSS source column -> canonical raw column.
BRFSS_COLUMN_MAP: dict[str, str] = {
    "HighBP": "high_bp",
    "HighChol": "high_chol",
    "BMI": "bmi",
    "Smoker": "smoker",
    "PhysActivity": "phys_activity",
    "Sex": "sex",
}
