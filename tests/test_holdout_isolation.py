"""Regression tests for holdout isolation and missing predictor handling."""
import unittest

import numpy as np
import pandas as pd

from ml.preprocessing import schema
from ml.preprocessing.cleaning import clean_training_frame
from ml.preprocessing.feature_engineering import engineer_features
from ml.preprocessing.pipeline import build_preprocessor, output_feature_names
from ml.training.data_loader import generate_synthetic_cohort
from ml.training.train import split_labeled_features


class HoldoutIsolationTest(unittest.TestCase):
    def test_fixed_training_rows_survive_shifted_holdout(self):
        # Previously the pooled 3-IQR upper fences were 27.75 and 99.75:
        # the same valid training row at BMI 45 could vanish in one run.
        train = pd.DataFrame({"bmi": [20., 21., 22., 23., 45.]}, index=range(5))
        a = pd.DataFrame({"bmi": [22., 23., 24.]}, index=range(5, 8))
        b = pd.DataFrame({"bmi": [40., 41., 42.]}, index=range(5, 8))
        for holdout in (a, b):
            cleaned = clean_training_frame(pd.concat([train, holdout]))
            pd.testing.assert_frame_equal(cleaned.loc[train.index], train)

    def test_actual_split_training_features_and_fit_are_holdout_independent(self):
        frame = generate_synthetic_cohort(200)
        disease = schema.Disease.DIABETES
        X_train, X_test, _, _ = split_labeled_features(frame, disease)
        # Include a missing predictor on a training row, then shift only
        # holdout age/BMI. No training-side value, row, or fitted statistic
        # should change, even when some training inputs need imputation.
        frame.loc[X_train.index[0], "bmi"] = np.nan
        original = frame.copy()
        shifted = frame.copy()
        shifted.loc[X_test.index, "bmi"] = 69.0
        shifted.loc[X_test.index, "age_years"] = 99.0
        first, _, labels, _ = split_labeled_features(original, disease)
        second, _, labels_shifted, _ = split_labeled_features(shifted, disease)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_series_equal(labels, labels_shifted)
        self.assertTrue(pd.isna(first.loc[X_train.index[0], "bmi"]))
        first_fit = build_preprocessor().fit(first)
        second_fit = build_preprocessor().fit(second)
        np.testing.assert_allclose(
            first_fit.transform(first), second_fit.transform(second)
        )
        self.assertEqual(output_feature_names(first_fit), output_feature_names(second_fit))

    def test_missing_predictors_keep_missing_dependent_features(self):
        raw = generate_synthetic_cohort(12)
        raw.loc[0, "age_years"] = np.nan
        raw.loc[1, "bmi"] = np.nan
        raw.loc[2, "bmi"] = 500.0
        cleaned = clean_training_frame(raw)
        self.assertIn(0, cleaned.index)
        self.assertIn(1, cleaned.index)
        self.assertNotIn(2, cleaned.index)
        engineered = engineer_features(cleaned)
        for row, columns in ((0, ("age_group", "smoking_risk")),
                             (1, ("bmi_category", "lifestyle_risk_score", "metabolic_risk_index"))):
            for col in columns:
                self.assertTrue(pd.isna(engineered.loc[row, col]), col)

    def test_empty_feature_fold_keeps_explainer_dimensions(self):
        raw = generate_synthetic_cohort(30)
        raw.loc[:19, ["bmi", "smoker"]] = np.nan
        features = engineer_features(raw)[schema.MODEL_FEATURES]
        prep = build_preprocessor().fit(features.iloc[:20])
        matrix = prep.transform(features)
        self.assertEqual(matrix.shape[1], len(output_feature_names(prep)))
        self.assertTrue(np.isfinite(matrix).all())

    def test_invalid_and_missing_labels_are_not_imputed(self):
        frame = generate_synthetic_cohort(200)
        disease = schema.Disease.DIABETES
        target = schema.TARGET_COLUMNS[disease]
        frame[target] = frame[target].astype(float)
        frame.loc[0, target] = np.nan
        frame.loc[1, target] = 2.0
        X_train, X_test, y_train, y_test = split_labeled_features(frame, disease)
        observed = set(X_train.index) | set(X_test.index)
        self.assertEqual(observed, set(range(2, 200)))
        self.assertEqual(set(y_train) | set(y_test), {0, 1})


if __name__ == "__main__":
    unittest.main()
