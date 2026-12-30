"""Model training pipeline.

For each disease: load → clean → engineer → split → tune four model
families with cross-validated search → select the best by CV ROC AUC →
calibrate its probabilities → persist artifacts, metrics and plots.

Run:  python -m ml.training.train [--sample-size 60000] [--no-download | --synthetic]
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from ml.inference.release_manifest import invalidate_manifest, publish_manifest
from ml.monitoring import REFERENCE_KEY, build_reference
from ml.preprocessing import schema
from ml.preprocessing.cleaning import clean_training_frame
from ml.preprocessing.feature_engineering import engineer_features
from ml.preprocessing.pipeline import build_preprocessor
from ml.training import data_loader, evaluate

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "models" / "artifacts"
PLOT_DIR = Path(__file__).resolve().parents[2] / "app" / "static" / "img" / "model_plots"

SMOKE_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic_runs"

RANDOM_STATE = 42
SEARCH_ITERATIONS = 8
CV_FOLDS = 3


@dataclass
class CandidateSpec:
    """A model family plus its hyperparameter search space."""

    name: str
    estimator: Any
    param_distributions: dict[str, list]


def candidate_specs(positive_rate: float) -> list[CandidateSpec]:
    """The model families to compare (XGBoost included when installed)."""
    scale_pos_weight = (1 - positive_rate) / max(positive_rate, 1e-6)
    specs = [
        CandidateSpec(
            "logistic_regression",
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        CandidateSpec(
            "random_forest",
            RandomForestClassifier(
                random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
            ),
            {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [8, 12, None],
                "classifier__min_samples_leaf": [2, 5, 10],
            },
        ),
        CandidateSpec(
            "gradient_boosting",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3, 4],
            },
        ),
    ]
    try:
        from xgboost import XGBClassifier

        specs.append(
            CandidateSpec(
                "xgboost",
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    n_jobs=-1,
                ),
                {
                    "classifier__n_estimators": [150, 300],
                    "classifier__max_depth": [3, 5, 7],
                    "classifier__learning_rate": [0.05, 0.1],
                    "classifier__subsample": [0.8, 1.0],
                },
            )
        )
    except ImportError:
        logger.warning("xgboost not installed — comparing three model families")
    return specs


def split_labeled_features(frame: pd.DataFrame, disease: schema.Disease):
    """Build a holdout without learning any statistics from either split."""
    target = schema.TARGET_COLUMNS[disease]
    # Labels are never imputed; retain only known binary outcomes.
    frame = clean_training_frame(frame[frame[target].isin([0, 1])])
    features = engineer_features(frame)
    X = features[schema.MODEL_FEATURES]
    y = features[target].astype(int)
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def train_disease_model(
    frame: pd.DataFrame, disease: schema.Disease, sample_size: int | None, *,
    dataset_source: str, artifact_dir: Path, plot_dir: Path,
) -> dict:
    """Train, select, calibrate and persist the model for one disease."""
    X_train, X_test, y_train, y_test = split_labeled_features(frame, disease)

    # Cap the tuning set so hyperparameter search stays tractable on the
    # 253k-row BRFSS frame; the winning configuration is refit on the cap.
    if sample_size and len(X_train) > sample_size:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=sample_size, stratify=y_train,
            random_state=RANDOM_STATE,
        )

    # The optional synthetic monitor fingerprints the exact capped training
    # features before fitting; neither held-out rows nor imputed values enter it.
    feature_reference = (build_reference(X_train, disease=disease)
                         if dataset_source == "synthetic" else None)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    positive_rate = float(y_train.mean())
    comparison: dict[str, dict] = {}
    best_name, best_cv_auc, best_pipeline = "", -np.inf, None

    for spec in candidate_specs(positive_rate):
        logger.info("[%s] tuning %s", disease.value, spec.name)
        pipeline = Pipeline(
            [("preprocess", build_preprocessor()), ("classifier", spec.estimator)]
        )
        n_combos = int(np.prod([len(v) for v in spec.param_distributions.values()]))
        search = RandomizedSearchCV(
            pipeline,
            spec.param_distributions,
            n_iter=min(SEARCH_ITERATIONS, n_combos),
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        y_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        metrics = evaluate.compute_metrics(y_test.to_numpy(), y_prob, positive_rate)
        comparison[spec.name] = {
            "cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": {
                k.removeprefix("classifier__"): v for k, v in search.best_params_.items()
            },
            "test_metrics": metrics,
        }
        logger.info(
            "[%s] %s: CV AUC %.4f, test AUC %.4f",
            disease.value, spec.name, search.best_score_, metrics["roc_auc"],
        )
        if search.best_score_ > best_cv_auc:
            best_name, best_cv_auc = spec.name, search.best_score_
            best_pipeline = search.best_estimator_

    assert best_pipeline is not None

    # Calibrate the winner's probabilities (selection used CV AUC only,
    # so the test set remains untouched by model choice).
    logger.info("[%s] calibrating %s", disease.value, best_name)
    calibrated = CalibratedClassifierCV(best_pipeline, method="isotonic", cv=CV_FOLDS)
    calibrated.fit(X_train, y_train)
    y_prob_calibrated = calibrated.predict_proba(X_test)[:, 1]
    # Operating threshold = population prevalence: the clinically
    # meaningful cut-point for a low-prevalence risk model.
    calibrated_metrics = evaluate.compute_metrics(
        y_test.to_numpy(), y_prob_calibrated, positive_rate
    )

    _persist(disease, calibrated, best_pipeline, X_train, {
        "disease": disease.value,
        "dataset_source": dataset_source,
        "preprocessing_version": "fixed_bounds_fold_local_v1",
        "best_model": best_name,
        "selected_by": "cross-validated ROC AUC",
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(positive_rate, 4),
        "model_comparison": comparison,
        "calibrated_test_metrics": calibrated_metrics,
        **({REFERENCE_KEY: feature_reference} if feature_reference is not None else {}),
    }, artifact_dir=artifact_dir)

    from ml.explainability.shap_explainer import PredictionExplainer

    explainer = PredictionExplainer(
        best_pipeline, X_train.sample(min(200, len(X_train)), random_state=RANDOM_STATE)
    )
    evaluate.save_diagnostic_plots(
        disease.value, y_test.to_numpy(), y_prob_calibrated,
        explainer.global_importances(), plot_dir, threshold=positive_rate,
    )
    return calibrated_metrics


def _persist(
    disease: schema.Disease,
    calibrated: CalibratedClassifierCV,
    base_pipeline: Pipeline,
    X_train: pd.DataFrame,
    metrics: dict, *, artifact_dir: Path,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    invalidate_manifest(artifact_dir)
    joblib.dump(calibrated, artifact_dir / f"{disease.value}_model.joblib")
    joblib.dump(base_pipeline, artifact_dir / f"{disease.value}_explainer_model.joblib")
    background = X_train.sample(min(200, len(X_train)), random_state=RANDOM_STATE)
    joblib.dump(background, artifact_dir / f"{disease.value}_background.joblib")
    with open(artifact_dir / f"{disease.value}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("[%s] artifacts written to %s", disease.value, artifact_dir)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train chronic-disease risk models")
    parser.add_argument("--sample-size", type=int, default=60_000,
                        help="cap on tuning rows (0 = use everything)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--no-download", action="store_true",
                        help="require a valid cached survey; never use synthetic data")
    source.add_argument("--synthetic", action="store_true",
                        help="explicit offline training with isolated smoke artifacts")
    args = parser.parse_args(argv)

    try:
        frame, dataset_source = data_loader.load_dataset(
            allow_download=not args.no_download, synthetic=args.synthetic,
        )
    except RuntimeError as exc:
        parser.error(str(exc))

    artifact_dir, plot_dir = ARTIFACT_DIR, PLOT_DIR
    if dataset_source == "synthetic":
        artifact_dir, plot_dir = SMOKE_DIR / "artifacts", SMOKE_DIR / "plots"
    logger.info("Dataset source: %s; outputs: %s, %s",
                dataset_source, artifact_dir, plot_dir)
    logger.info("Input frame: %d rows", len(frame))

    # Do not serve a previous completion marker while training in place.
    invalidate_manifest(artifact_dir)
    for disease in schema.Disease:
        metrics = train_disease_model(
            frame, disease, args.sample_size or None, dataset_source=dataset_source,
            artifact_dir=artifact_dir, plot_dir=plot_dir,
        )
        logger.info("[%s] final calibrated test metrics: %s", disease.value, metrics)
    logger.info("Published model release %s", publish_manifest(artifact_dir))


if __name__ == "__main__":
    main()
