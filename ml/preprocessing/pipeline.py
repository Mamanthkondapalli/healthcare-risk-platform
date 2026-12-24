"""Sklearn preprocessing pipeline construction.

The ColumnTransformer handles imputation, scaling and one-hot
encoding. It is always fitted *inside* the model pipeline so that
cross-validation and calibration never leak statistics from
validation folds.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing import schema


def build_preprocessor() -> ColumnTransformer:
    """Build the shared preprocessing transformer over the canonical schema."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    binary = Pipeline(
        [("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True))]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(
                strategy="constant", fill_value="Unknown", keep_empty_features=True
            )),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, schema.NUMERIC_FEATURES),
            ("binary", binary, schema.BINARY_FEATURES),
            ("categorical", categorical, schema.CATEGORICAL_FEATURES),
        ]
    )


def output_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable feature names after transformation (for SHAP plots)."""
    names: list[str] = list(schema.NUMERIC_FEATURES) + list(schema.BINARY_FEATURES)
    onehot: OneHotEncoder = preprocessor.named_transformers_["categorical"]["onehot"]
    for feature, cats in zip(schema.CATEGORICAL_FEATURES, onehot.categories_):
        names.extend(f"{feature}={cat}" for cat in cats)
    return names
