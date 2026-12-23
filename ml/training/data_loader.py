"""Acquisition for explicit survey and synthetic training modes.

The survey path uses a schema-valid local cache or a UCI download; it
never substitutes generated data. Synthetic data is opt-in.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ml.preprocessing import schema

logger = logging.getLogger(__name__)

UCI_CSV_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
DOWNLOAD_TIMEOUT_SECONDS = 30

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
CACHE_PATH = DATA_DIR / "cdc_brfss.csv"

REQUIRED_COLUMNS = set(schema.BRFSS_COLUMN_MAP) | {"Age"} | set(schema.TARGET_COLUMNS.values())


def load_dataset(
    allow_download: bool = True, synthetic_rows: int = 20_000, *,
    synthetic: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Return canonical data and its acquisition source, without fallback."""
    if synthetic:
        return generate_synthetic_cohort(synthetic_rows), "synthetic"

    raw = _load_cached()
    if raw is not None:
        return brfss_to_canonical(raw), "brfss_cache"
    if allow_download:
        raw = _download_uci()
        if raw is not None:
            return brfss_to_canonical(raw), "brfss_uci_download"
    raise RuntimeError(
        "No valid BRFSS dataset available. Provide a valid cached CSV or "
        "allow a UCI download. For offline testing, explicitly use --synthetic."
    )


def _validate_survey(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Empty survey or missing columns: {sorted(missing)}")
    for column in schema.TARGET_COLUMNS.values():
        if not frame[column].isin([0, 1]).all() or frame[column].nunique() != 2:
            raise ValueError(f"Invalid binary target: {column}")
    if not frame["Age"].isin(schema.BRFSS_AGE_MIDPOINTS).all():
        raise ValueError("Invalid survey age category")
    # Check numeric conversion before returning/caching an unusable frame.
    brfss_to_canonical(frame)


def _load_cached() -> pd.DataFrame | None:
    if not CACHE_PATH.exists():
        return None
    try:
        logger.info("Loading cached dataset from %s", CACHE_PATH)
        frame = pd.read_csv(CACHE_PATH)
        _validate_survey(frame)
        return frame
    except (OSError, ValueError, TypeError):
        logger.exception("Cached survey CSV is invalid")
        return None


def _download_uci() -> pd.DataFrame | None:
    """Download and cache the UCI CSV (dataset 891 ``data_url``)."""
    import io

    import requests

    try:
        logger.info("Downloading dataset from %s", UCI_CSV_URL)
        response = requests.get(UCI_CSV_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        frame = pd.read_csv(io.BytesIO(response.content))
        _validate_survey(frame)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(CACHE_PATH, index=False)
        logger.info("Cached %d rows to %s", len(frame), CACHE_PATH)
        return frame
    except Exception:  # noqa: BLE001 — any network failure falls through
        logger.exception("Dataset download failed")
    return None


def brfss_to_canonical(raw: pd.DataFrame) -> pd.DataFrame:
    """Map BRFSS survey columns onto the canonical feature schema."""
    frame = pd.DataFrame()
    for source, target in schema.BRFSS_COLUMN_MAP.items():
        frame[target] = raw[source].astype(float)
    frame["age_years"] = raw["Age"].map(schema.BRFSS_AGE_MIDPOINTS).astype(float)
    for disease, column in schema.TARGET_COLUMNS.items():
        frame[column] = raw[column].astype(int)
    return frame


def generate_synthetic_cohort(n_rows: int, seed: int = 42) -> pd.DataFrame:
    """Generate a clinically realistic cohort in canonical form.

    Risk factors follow published prevalences and the targets are drawn
    from logistic models over the risk factors, so trained models find
    genuine (if simplified) signal.
    """
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 90, n_rows)
    sex = rng.integers(0, 2, n_rows).astype(float)
    bmi = np.clip(rng.normal(28.5, 6.0, n_rows), 15, 60)
    age_norm = (age - 18) / 72

    high_bp = rng.binomial(1, _sigmoid(-2.0 + 3.0 * age_norm + 0.08 * (bmi - 25)))
    high_chol = rng.binomial(1, _sigmoid(-1.8 + 2.5 * age_norm + 0.05 * (bmi - 25)))
    smoker = rng.binomial(1, 0.42, n_rows)
    phys_activity = rng.binomial(1, np.clip(0.85 - 0.3 * age_norm, 0.1, 0.95))

    diabetes_logit = (
        -4.2 + 2.2 * age_norm + 0.13 * (bmi - 25) + 0.9 * high_bp
        + 0.55 * high_chol + 0.25 * smoker - 0.45 * phys_activity
    )
    heart_logit = (
        -5.0 + 3.4 * age_norm + 0.06 * (bmi - 25) + 1.0 * high_bp
        + 0.8 * high_chol + 0.85 * smoker - 0.5 * phys_activity + 0.5 * sex
    )

    return pd.DataFrame(
        {
            "age_years": age,
            "bmi": bmi,
            "sex": sex,
            "high_bp": high_bp.astype(float),
            "high_chol": high_chol.astype(float),
            "smoker": smoker.astype(float),
            "phys_activity": phys_activity.astype(float),
            schema.TARGET_COLUMNS[schema.Disease.DIABETES]: rng.binomial(
                1, _sigmoid(diabetes_logit)
            ),
            schema.TARGET_COLUMNS[schema.Disease.HEART_DISEASE]: rng.binomial(
                1, _sigmoid(heart_logit)
            ),
        }
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
