"""Read-only regression gate for trusted local synthetic model releases.

Uses actual calibrated model probabilities on one fixed labeled synthetic
cohort. Never run on downloaded/untrusted joblib files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss, recall_score, roc_auc_score

from ml.inference.release_manifest import check_release_bundle
from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import engineer_features
from ml.training.data_loader import generate_synthetic_cohort

COHORT_SEED = 20261231
COHORT_ROWS = 2000
MIN_PER_CLASS = 50
POLICY = {"roc_auc_drop": .01, "brier_increase": .01, "recall_drop": .05}
PREPROCESSING_VERSION = "fixed_bounds_fold_local_v1"


class GateUnavailable(Exception):
    def __init__(self, reason: str, *, side: str | None = None, disease: str | None = None):
        self.issue = {"reason": reason}
        if side is not None:
            self.issue["side"] = side
        if disease is not None:
            self.issue["disease"] = disease


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate metadata key")
        result[key] = value
    return result


def _metadata(directory: Path, side: str) -> dict:
    rates = {}
    for disease in schema.Disease:
        try:
            record = json.loads(
                (directory / f"{disease.value}_metrics.json").read_text(encoding="utf-8"),
                object_pairs_hook=_unique_object,
            )
        except (OSError, ValueError, UnicodeError, RecursionError) as exc:
            raise GateUnavailable("metadata_invalid", side=side, disease=disease.value) from exc
        if not isinstance(record, dict) or record.get("disease") != disease.value:
            raise GateUnavailable("metadata_invalid", side=side, disease=disease.value)
        if record.get("dataset_source") != "synthetic":
            raise GateUnavailable("synthetic_release_required", side=side, disease=disease.value)
        if record.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise GateUnavailable("preprocessing_version_mismatch", side=side, disease=disease.value)
        rate = record.get("positive_rate")
        if type(rate) not in (int, float) or not 0 < rate < 1 or not math.isfinite(rate):
            raise GateUnavailable("metadata_invalid", side=side, disease=disease.value)
        rates[disease] = float(rate)
    return rates


def _check_unchanged(directories: dict, verified: dict) -> None:
    for side, directory in directories.items():
        if check_release_bundle(directory) != verified[side]:
            raise GateUnavailable("release_changed", side=side)


def _cohort():
    frame = generate_synthetic_cohort(COHORT_ROWS, seed=COHORT_SEED)
    try:
        X = engineer_features(frame)[schema.MODEL_FEATURES]
        labels = {d: frame[schema.TARGET_COLUMNS[d]].to_numpy() for d in schema.Disease}
    except (KeyError, ValueError, TypeError) as exc:
        raise GateUnavailable("cohort_invalid") from exc
    if len(X) != COHORT_ROWS or not X.index.equals(frame.index) or not X.index.is_unique:
        raise GateUnavailable("cohort_invalid")
    for disease, y in labels.items():
        if y.ndim != 1 or len(y) != COHORT_ROWS or not np.isin(y, [0, 1]).all():
            raise GateUnavailable("cohort_invalid", disease=disease.value)
        if min(np.count_nonzero(y == 0), np.count_nonzero(y == 1)) < MIN_PER_CLASS:
            raise GateUnavailable("cohort_insufficient", disease=disease.value)
    return X, labels


def _probabilities(directory: Path, side: str, disease: schema.Disease, X) -> np.ndarray:
    try:
        model = joblib.load(directory / f"{disease.value}_model.joblib")
    except Exception as exc:  # trusted local pickle may still fail to deserialize
        raise GateUnavailable("model_load_failed", side=side, disease=disease.value) from exc
    try:
        classes = np.asarray(model.classes_)
        if (classes.shape != (2,) or not np.issubdtype(classes.dtype, np.number)
                or set(classes.tolist()) != {0, 1}):
            raise ValueError("expected binary class labels")
        values = np.asarray(model.predict_proba(X.copy(deep=True)))
        if (values.shape != (len(X), 2) or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()
                or not np.allclose(values.sum(axis=1), 1, atol=1e-7, rtol=0)):
            raise ValueError("invalid binary probability matrix")
        return values[:, np.flatnonzero(classes == 1)[0]]
    except Exception as exc:
        raise GateUnavailable("model_output_invalid", side=side, disease=disease.value) from exc


def _metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "recall": float(recall_score(y, probabilities >= threshold)),
    }


def _regressions(baseline: dict, candidate: dict) -> dict:
    # Positive deltas are adverse. Use unrounded metrics; 1e-12 absorbs
    # binary floating-point noise at an exactly equal tolerance.
    adverse = {
        "roc_auc_drop": baseline["roc_auc"] - candidate["roc_auc"],
        "brier_increase": candidate["brier"] - baseline["brier"],
        "recall_drop": baseline["recall"] - candidate["recall"],
    }
    return {
        name: {
            "delta": delta,
            "limit": POLICY[name],
            "blocked": delta > POLICY[name] + 1e-12,
        }
        for name, delta in adverse.items()
    }


def compare_releases(baseline: Path, candidate: Path) -> dict:
    """Compare only user-trusted immutable synthetic bundles; no writes.

    The manifest is not a signature, a safe-pickle check or a proof that
    an arbitrary training job excluded the fixed evaluation cohort.
    """
    directories = {"baseline": baseline, "candidate": candidate}
    report = {
        "check": "synthetic_model_release_gate_v1",
        "status": "unavailable",
        "release_ids": {side: None for side in directories},
        "cohort": {"seed": COHORT_SEED, "rows": COHORT_ROWS, "min_per_class": MIN_PER_CLASS},
        "policy": dict(POLICY),
        "diseases": {},
        "issues": [],
    }
    try:
        verified = {side: check_release_bundle(directory) for side, directory in directories.items()}
        for side, result in verified.items():
            if result["status"] == "ready":
                report["release_ids"][side] = result["release_id"]
        for side, result in verified.items():
            if result["status"] != "ready":
                raise GateUnavailable("release_not_ready", side=side)

        # Validate both diseases in both releases before loading any pickle.
        rates = {side: _metadata(path, side) for side, path in directories.items()}
        X, labels = _cohort()
        _check_unchanged(directories, verified)
        diseases = {}
        for disease in schema.Disease:
            y = labels[disease]
            threshold = rates["baseline"][disease]
            scores = {}
            for side, path in directories.items():
                _check_unchanged(directories, verified)
                scores[side] = _metrics(y, _probabilities(path, side, disease, X), threshold)
            regressions = _regressions(scores["baseline"], scores["candidate"])
            diseases[disease.value] = {
                "rows": len(y),
                "positive_labels": int(np.count_nonzero(y == 1)),
                "threshold": threshold,
                "candidate_training_positive_rate": rates["candidate"][disease],
                "metrics": scores,
                "regressions": regressions,
                "status": ("blocked" if any(r["blocked"] for r in regressions.values()) else "pass"),
            }
        _check_unchanged(directories, verified)
    except GateUnavailable as exc:
        report["issues"].append(exc.issue)
        return report
    report["diseases"] = diseases
    report["status"] = ("blocked" if any(d["status"] == "blocked" for d in diseases.values()) else "pass")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--trust-local-artifacts", action="store_true",
                        help="acknowledge both directories contain trusted locally trained joblib files")
    args = parser.parse_args(argv)
    if not args.trust_local_artifacts:
        parser.error("--trust-local-artifacts is required; never load untrusted joblib files")
    report = compare_releases(args.baseline, args.candidate)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"pass": 0, "blocked": 1, "unavailable": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
