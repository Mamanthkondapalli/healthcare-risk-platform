"""Clinically meaningful feature engineering.

Operates on the canonical raw columns defined in ``schema`` and adds
the engineered columns. Used identically at training and inference
time — the function is deterministic and row-wise, so it is safe to
apply outside the fitted sklearn pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.preprocessing import schema


def bmi_category(bmi: float) -> str:
    """WHO BMI category label."""
    for upper, label in schema.BMI_CATEGORIES:
        if bmi < upper:
            return label
    return schema.BMI_CATEGORIES[-1][1]


def bp_category(systolic: float, diastolic: float) -> str:
    """ACC/AHA blood-pressure category from a systolic/diastolic reading."""
    if systolic < 120 and diastolic < 80:
        return "Normal"
    if systolic < 130 and diastolic < 80:
        return "Elevated"
    if systolic < 140 and diastolic < 90:
        return "Stage 1 Hypertension"
    return "Stage 2 Hypertension"


def age_group(age_years: float) -> str:
    """Coarse age band used as a categorical model feature."""
    for bound, label in zip(schema.AGE_GROUP_BOUNDS, schema.AGE_GROUP_LABELS):
        if age_years < bound:
            return label
    return schema.AGE_GROUP_LABELS[-1]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered feature columns to a canonical raw frame.

    Expects the columns in ``schema.RAW_NUMERIC + schema.RAW_BINARY``;
    returns a copy with ``schema.ENGINEERED_*`` columns added.
    """
    df = df.copy()

    # Missing inputs must not turn into the highest category.
    df["bmi_category"] = df["bmi"].map(bmi_category, na_action="ignore").astype(object)
    df["age_group"] = df["age_years"].map(age_group, na_action="ignore").astype(object)
    for column in schema.CATEGORICAL_FEATURES:
        df[column] = df[column].where(df[column].notna(), np.nan)

    # Smoking risk: smoking compounds with age.
    age_scale = np.clip((df["age_years"] - 30) / 40, 0, 1)
    df["smoking_risk"] = df["smoker"] * (1.0 + age_scale)

    # Exercise score: protective effect of regular physical activity.
    df["exercise_score"] = df["phys_activity"].astype(float)

    # Lifestyle risk score: additive burden of modifiable risk factors.
    obese = (df["bmi"] >= 30).astype(float).where(df["bmi"].notna())
    df["lifestyle_risk_score"] = (
        2.0 * df["smoker"] + 1.5 * (1 - df["phys_activity"]) + 1.0 * obese
    )

    # Metabolic risk index: combined metabolic-syndrome burden.
    bmi_excess = np.clip(df["bmi"] - 25, 0, 15) / 15
    df["metabolic_risk_index"] = (
        df["high_bp"] + df["high_chol"] + 2.0 * bmi_excess
    )

    return df
