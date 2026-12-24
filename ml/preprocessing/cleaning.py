"""Row-local validity checks for training data.

Only fixed bounds may be applied before the train/test split. Missing
predictors remain missing until an imputer fitted on a training fold
handles them. No pooled statistics may influence row eligibility.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Physiologically plausible bounds; values outside are treated as data errors.
PLAUSIBLE_BOUNDS: dict[str, tuple[float, float]] = {
    "age_years": (18, 100),
    "bmi": (12, 70),
}


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Standalone descriptive-data imputation; never use before evaluation.

    The model training path uses fold-local sklearn imputers instead.
    """
    df = df.copy()
    for column in df.columns:
        if df[column].isna().any():
            if df[column].dtype.kind in "fc":
                fill = df[column].median()
            else:
                fill = df[column].mode().iloc[0]
            n_missing = int(df[column].isna().sum())
            df[column] = df[column].fillna(fill)
            logger.info("Imputed %d missing values in %s with %s", n_missing, column, fill)
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop out-of-bounds measurements using fixed validity limits.

    Missing values are retained for fold-local imputation. Preserve the
    original index so evaluation can audit which source rows survived.
    """
    df = df.copy()
    before = len(df)

    for column, (lower, upper) in PLAUSIBLE_BOUNDS.items():
        if column in df.columns:
            values = df[column]
            df = df[values.isna() | values.between(lower, upper)]

    logger.info("Outlier removal dropped %d of %d rows", before - len(df), before)
    return df


def clean_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply only row-local checks; never learn from the combined frame."""
    return remove_outliers(df)
