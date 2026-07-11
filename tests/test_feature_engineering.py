"""Unit tests for clinical feature engineering."""

import pandas as pd
import pytest

from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import (
    age_group,
    bmi_category,
    bp_category,
    engineer_features,
)


@pytest.mark.parametrize(
    ("bmi", "expected"),
    [(17.0, "Underweight"), (22.0, "Normal"), (27.5, "Overweight"), (33.0, "Obese")],
)
def test_bmi_category(bmi, expected):
    assert bmi_category(bmi) == expected


@pytest.mark.parametrize(
    ("systolic", "diastolic", "expected"),
    [
        (115, 75, "Normal"),
        (125, 78, "Elevated"),
        (135, 85, "Stage 1 Hypertension"),
        (150, 95, "Stage 2 Hypertension"),
        (118, 92, "Stage 2 Hypertension"),  # diastolic alone can escalate
    ],
)
def test_bp_category(systolic, diastolic, expected):
    assert bp_category(systolic, diastolic) == expected


@pytest.mark.parametrize(
    ("age", "expected"),
    [(25, "Under 35"), (40, "35-49"), (55, "50-64"), (70, "65+")],
)
def test_age_group(age, expected):
    assert age_group(age) == expected


def _canonical_row(**overrides) -> pd.DataFrame:
    row = {
        "age_years": 50.0, "bmi": 27.0, "sex": 1.0, "high_bp": 0.0,
        "high_chol": 0.0, "smoker": 0.0, "phys_activity": 1.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_engineer_features_adds_all_model_columns():
    engineered = engineer_features(_canonical_row())
    for column in schema.MODEL_FEATURES:
        assert column in engineered.columns, column


def test_lifestyle_score_increases_with_risk_factors():
    healthy = engineer_features(_canonical_row())
    risky = engineer_features(
        _canonical_row(smoker=1.0, phys_activity=0.0, bmi=34.0)
    )
    assert (
        risky["lifestyle_risk_score"].iloc[0] > healthy["lifestyle_risk_score"].iloc[0]
    )


def test_metabolic_index_reflects_metabolic_burden():
    low = engineer_features(_canonical_row(bmi=22.0))
    high = engineer_features(_canonical_row(bmi=38.0, high_bp=1.0, high_chol=1.0))
    assert high["metabolic_risk_index"].iloc[0] > low["metabolic_risk_index"].iloc[0]


def test_smoking_risk_compounds_with_age():
    young = engineer_features(_canonical_row(smoker=1.0, age_years=30.0))
    old = engineer_features(_canonical_row(smoker=1.0, age_years=70.0))
    assert old["smoking_risk"].iloc[0] > young["smoking_risk"].iloc[0]
    non_smoker = engineer_features(_canonical_row(smoker=0.0, age_years=70.0))
    assert non_smoker["smoking_risk"].iloc[0] == 0.0
