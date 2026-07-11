"""Training-time data cleaning: missing values and outlier removal.

Row-dropping operations live here (outside the sklearn pipeline)
because a fitted pipeline must never drop rows at inference time.
Value-level imputation is *also* built into the sklearn pipeline as a
safety net for unseen data.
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
    """Impute missing values: median for numeric, mode for binary columns."""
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
    """Drop rows with physiologically implausible values, then IQR-trim BMI.

    The IQR fence uses 3×IQR (extreme outliers only) so legitimate
    clinical extremes are kept.
    """
    df = df.copy()
    before = len(df)

    for column, (lower, upper) in PLAUSIBLE_BOUNDS.items():
        if column in df.columns:
            df = df[(df[column] >= lower) & (df[column] <= upper)]

    if "bmi" in df.columns:
        q1, q3 = df["bmi"].quantile([0.25, 0.75])
        iqr = q3 - q1
        df = df[(df["bmi"] >= q1 - 3 * iqr) & (df["bmi"] <= q3 + 3 * iqr)]

    logger.info("Outlier removal dropped %d of %d rows", before - len(df), before)
    return df.reset_index(drop=True)


def clean_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Full training-time cleaning: imputation followed by outlier removal."""
    return remove_outliers(impute_missing(df))
