"""Integration tests for the training pipeline and data loading."""

import json

import numpy as np

from ml.preprocessing import schema
from ml.preprocessing.cleaning import clean_training_frame, impute_missing, remove_outliers
from ml.training.data_loader import brfss_to_canonical, generate_synthetic_cohort


def test_synthetic_cohort_shape_and_columns():
    frame = generate_synthetic_cohort(500)
    assert len(frame) == 500
    expected = set(schema.RAW_NUMERIC + schema.RAW_BINARY) | set(
        schema.TARGET_COLUMNS.values()
    )
    assert expected.issubset(frame.columns)
    for target in schema.TARGET_COLUMNS.values():
        assert 0 < frame[target].mean() < 1  # both classes present


def test_synthetic_cohort_is_deterministic():
    a = generate_synthetic_cohort(100, seed=1)
    b = generate_synthetic_cohort(100, seed=1)
    assert a.equals(b)


def test_impute_missing_fills_all_nans():
    frame = generate_synthetic_cohort(200)
    frame.loc[frame.index[:20], "bmi"] = np.nan
    assert not impute_missing(frame).isna().any().any()


def test_remove_outliers_drops_implausible_rows():
    frame = generate_synthetic_cohort(200)
    frame.loc[frame.index[0], "bmi"] = 500.0
    frame.loc[frame.index[1], "age_years"] = 5.0
    cleaned = remove_outliers(frame)
    assert len(cleaned) <= 198
    assert cleaned["bmi"].max() < 500


def test_brfss_mapping_produces_canonical_columns():
    import pandas as pd

    raw = pd.DataFrame(
        {
            "HighBP": [1], "HighChol": [0], "BMI": [31.2], "Smoker": [1],
            "PhysActivity": [0], "Sex": [1], "Age": [9],
            "Diabetes_binary": [1], "HeartDiseaseorAttack": [0],
        }
    )
    canonical = brfss_to_canonical(raw)
    assert canonical["age_years"].iloc[0] == 62  # category 9 midpoint
    assert canonical["high_bp"].iloc[0] == 1.0
    assert canonical["Diabetes_binary"].iloc[0] == 1


def test_training_produces_artifacts_and_metrics(trained_artifacts):
    for disease in schema.Disease:
        assert (trained_artifacts / f"{disease.value}_model.joblib").exists()
        assert (trained_artifacts / f"{disease.value}_explainer_model.joblib").exists()
        metrics = json.loads(
            (trained_artifacts / f"{disease.value}_metrics.json").read_text()
        )
        assert metrics["dataset_source"] == "synthetic"
        assert metrics["preprocessing_version"] == "fixed_bounds_fold_local_v1"
        assert metrics["best_model"] in {
            "logistic_regression", "random_forest", "gradient_boosting", "xgboost",
        }
        # Synthetic data has genuine signal — a trained model must beat chance.
        assert metrics["calibrated_test_metrics"]["roc_auc"] > 0.6
        assert len(metrics["model_comparison"]) >= 3


def test_risk_bands_scale_with_prevalence():
    # 9% baseline: 0.20 is >2× baseline (Medium), 0.30 is >3× (High).
    assert schema.risk_level_for(0.05, baseline_rate=0.09) is schema.RiskLevel.LOW
    assert schema.risk_level_for(0.20, baseline_rate=0.09) is schema.RiskLevel.MEDIUM
    assert schema.risk_level_for(0.30, baseline_rate=0.09) is schema.RiskLevel.HIGH
    # Without a baseline the fixed fallback bands apply.
    assert schema.risk_level_for(0.30) is schema.RiskLevel.LOW
    assert schema.risk_level_for(0.50) is schema.RiskLevel.MEDIUM
    assert schema.risk_level_for(0.70) is schema.RiskLevel.HIGH


def test_clean_training_frame_end_to_end():
    frame = generate_synthetic_cohort(300)
    cleaned = clean_training_frame(frame)
    assert not cleaned.isna().any().any()
    assert len(cleaned) > 250
