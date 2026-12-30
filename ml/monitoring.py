"""Aggregate feature drift diagnostics for an explicitly synthetic model release.

No model is loaded, patient data is read or inference behavior is changed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.inference.release_manifest import check_release_bundle
from ml.preprocessing import schema
from ml.preprocessing.feature_engineering import engineer_features

REFERENCE_VERSION = 1
REFERENCE_KEY = "synthetic_feature_reference"
MIN_ROWS = 50
EPSILON = 1e-6
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic_runs" / "artifacts"
_CATEGORIES = {
    "bmi_category": [label for _, label in schema.BMI_CATEGORIES],
    "age_group": list(schema.AGE_GROUP_LABELS),
}


def _check_frame(frame: pd.DataFrame) -> None:
    if not frame.columns.is_unique or set(frame.columns) != set(schema.MODEL_FEATURES):
        raise ValueError("expected canonical model features exactly once")


def _kind(feature: str) -> str:
    if feature in schema.NUMERIC_FEATURES:
        return "numeric"
    if feature in schema.BINARY_FEATURES:
        return "binary"
    return "categorical"


def _values(series: pd.Series, feature: str) -> tuple[np.ndarray, int, int]:
    """Preserve input row denominator; invalid and missing are different."""
    missing = series.isna()
    if _kind(feature) == "categorical":
        valid = series.isin(_CATEGORIES[feature])
        observed = series.loc[valid].to_numpy()
    else:
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(numeric)
        if _kind(feature) == "binary":
            valid &= np.isin(numeric, [0, 1])
        observed = numeric[valid]
    missing_count = int(missing.sum())
    return observed, missing_count, len(series) - missing_count - len(observed)


def _bins(feature: str, values: np.ndarray, edges: list[float]) -> list[int]:
    kind = _kind(feature)
    if kind == "binary":
        return [int(np.count_nonzero(values == code)) for code in (0, 1)]
    if kind == "categorical":
        return [int(np.count_nonzero(values == code)) for code in _CATEGORIES[feature]]
    if not edges:
        return []
    # First/last buckets capture support excursions; each interior quantile
    # is left closed, except the observed maximum belongs to the final body bin.
    body = np.searchsorted(edges[1:-1], values, side="right") + 1
    count = max(1, len(edges)-1) + 2
    body[values < edges[0]] = 0
    body[values > edges[-1]] = count - 1
    return np.bincount(body, minlength=count).tolist()


def build_reference(training: pd.DataFrame, *, disease: schema.Disease | None = None) -> dict:
    """Summarize the exact pre-imputation training features (not holdout)."""
    _check_frame(training)
    if training.empty:
        raise ValueError("empty training reference")
    features = {}
    for feature in schema.MODEL_FEATURES:
        observed, missing, invalid = _values(training[feature], feature)
        edges = []
        if _kind(feature) == "numeric" and len(observed):
            # Duplicate quantiles collapse, including constant distributions.
            edges = np.unique(np.quantile(observed, np.linspace(0, 1, 11))).tolist()
        features[feature] = {
            "kind": _kind(feature),
            "edges": edges,
            "counts": _bins(feature, observed, edges),
            "missing": missing,
            "invalid": invalid,
        }
    return {
        "version": REFERENCE_VERSION, "disease": disease.value if disease is not None else None,
        "rows": len(training), "features": features,
    }


def _nonnegative_int(value) -> bool:
    return type(value) is int and 0 <= value <= 2**53 - 1


def _valid_edge(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_reference(reference: dict) -> None:
    if (
        not isinstance(reference, dict)
        or set(reference) != {"version", "disease", "rows", "features"}
        or reference["disease"] not in [None, *(d.value for d in schema.Disease)]
        or type(reference["version"]) is not int
        or reference["version"] != REFERENCE_VERSION
        or not _nonnegative_int(reference["rows"])
        or reference["rows"] <= 0
        or not isinstance(reference["features"], dict)
        or set(reference["features"]) != set(schema.MODEL_FEATURES)
    ):
        raise ValueError("invalid reference")
    for feature, record in reference["features"].items():
        if (
            not isinstance(record, dict)
            or set(record) != {"kind", "edges", "counts", "missing", "invalid"}
            or record["kind"] != _kind(feature)
            or not isinstance(record["edges"], list)
            or not isinstance(record["counts"], list)
            or not all(_nonnegative_int(x) for x in
                       [record["missing"], record["invalid"], *record["counts"]])
            or sum(record["counts"]) + record["missing"] + record["invalid"] != reference["rows"]
        ):
            raise ValueError("invalid reference feature")
        edges = record["edges"]
        counts = record["counts"]
        if record["kind"] == "numeric":
            if (
                len(edges) > 11
                or not all(_valid_edge(edge) for edge in edges)
                or any(a >= b for a, b in zip(edges, edges[1:]))
                or (not edges and counts)
                or (edges and (len(counts) != max(1, len(edges)-1)+2
                               or sum(counts) == 0 or counts[0] or counts[-1]))
            ):
                raise ValueError("invalid numeric bins")
        elif edges or len(counts) != (2 if record["kind"] == "binary" else len(_CATEGORIES[feature])):
            raise ValueError("invalid fixed bins")


def _psi(reference: list[int], window: list[int]) -> float:
    p = np.asarray(reference, dtype=float)
    q = np.asarray(window, dtype=float)
    # Smooth empty cells, then renormalize. Both vectors sum to one.
    p = p / p.sum() + EPSILON
    q = q / q.sum() + EPSILON
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q-p) * np.log(q/p)))


def score_window(reference: dict, window: pd.DataFrame) -> dict:
    """Read-only fixed-bin comparison, with separate coverage/quality signals."""
    _validate_reference(reference)
    _check_frame(window)
    total = len(window)
    reference_total = reference["rows"]
    details = {}
    for feature in schema.MODEL_FEATURES:
        saved = reference["features"][feature]
        observed, missing, invalid = _values(window[feature], feature)
        valid = len(observed)
        reference_valid = sum(saved["counts"])
        counts = _bins(feature, observed, saved["edges"])
        outside = None
        if saved["kind"] == "numeric" and saved["edges"]:
            outside = counts[0] + counts[-1]
        ref_missing_rate = saved["missing"] / reference_total
        ref_invalid_rate = saved["invalid"] / reference_total
        miss_rate = missing / total if total else None
        invalid_rate = invalid / total if total else None
        outside_rate = outside / total if outside is not None and total else None
        enough = min(total, reference_total) >= MIN_ROWS
        psi = (_psi(saved["counts"], counts)
               if min(valid, reference_valid) >= MIN_ROWS else None)
        # Compare quality deltas as exact counts so a 20% -> 30%
        # increase is not rounded below the documented 10-point threshold.
        quality_numerator = max(
            0,
            missing * reference_total - saved["missing"] * total,
            invalid * reference_total - saved["invalid"] * total,
            (outside or 0) * reference_total,
        )
        quality_alert = enough and 100 * quality_numerator >= 10 * total * reference_total
        quality_watch = enough and 100 * quality_numerator >= 5 * total * reference_total
        if enough and (quality_alert or (psi is not None and psi >= .25)):
            status = "alert"
        elif not enough or psi is None:
            status = "insufficient"
        elif quality_watch or psi >= .10:
            status = "watch"
        else:
            status = "stable"
        details[feature] = {
            "status": status,
            "psi": psi,
            "reference_valid": reference_valid,
            "window_valid": valid,
            "reference_counts": saved["counts"],
            "window_counts": counts,
            "window_unbinned_valid": valid - sum(counts),
            "reference_missing": saved["missing"],
            "reference_invalid": saved["invalid"],
            "window_missing": missing,
            "window_invalid": invalid,
            "window_outside_reference": outside,
            "reference_missing_rate": ref_missing_rate,
            "window_missing_rate": miss_rate,
            "reference_invalid_rate": ref_invalid_rate,
            "window_invalid_rate": invalid_rate,
            "outside_reference_rate": outside_rate,
        }
    order = ("alert", "insufficient", "watch", "stable")
    totals = {status: sum(x["status"] == status for x in details.values()) for status in order}
    return {
        "status": next(status for status in order if totals[status]),
        "reference_rows": reference_total,
        "window_rows": total,
        "feature_status_counts": totals,
        "features": details,
    }


def _unique_object(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def _load_verified_reference(artifact_dir: Path, disease: schema.Disease):
    # Verify the manifest before reading the already-hashed metrics. Like
    # serving, this assumes trusted immutable bytes and a stopped writer.
    verified = check_release_bundle(artifact_dir)
    if verified["status"] != "ready":
        return None, verified["release_id"], "release_not_ready"
    try:
        metadata = json.loads(
            (artifact_dir / f"{disease.value}_metrics.json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
        )
        if metadata.get("dataset_source") != "synthetic":
            return None, verified["release_id"], "synthetic_reference_required"
        if REFERENCE_KEY not in metadata:
            return None, verified["release_id"], "reference_missing"
        reference = metadata[REFERENCE_KEY]
        _validate_reference(reference)
        if (reference["disease"] != disease.value
                or type(metadata.get("training_rows")) is not int
                or reference["rows"] != metadata["training_rows"]):
            raise ValueError("reference row mismatch")
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
        return None, verified["release_id"], "reference_invalid"
    # Never score a newly replaced release using an older reference.
    if check_release_bundle(artifact_dir) != verified:
        return None, verified["release_id"], "release_changed"
    return reference, verified["release_id"], None


def synthetic_window(scenario: str) -> pd.DataFrame:
    """Independent deterministic synthetic window; no disk data or labels used."""
    from ml.training.data_loader import generate_synthetic_cohort

    raw = generate_synthetic_cohort(20 if scenario == "small" else 2000, seed=43)
    if scenario == "shifted":
        raw["bmi"] += 8.0
        raw.loc[:249, "age_years"] = np.nan
        raw.loc[:239, "bmi"] = 80.0
    return engineer_features(raw)[schema.MODEL_FEATURES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--disease", choices=[d.value for d in schema.Disease], default="diabetes")
    parser.add_argument("--scenario", choices=["baseline", "shifted", "small"], required=True)
    args = parser.parse_args(argv)
    reference, release_id, issue = _load_verified_reference(args.artifact_dir, schema.Disease(args.disease))
    report = {
        "check": "synthetic_feature_drift", "disease": args.disease,
        "release_id": release_id, "scenario": args.scenario,
        "minimum_rows": MIN_ROWS, "psi_epsilon": EPSILON,
    }
    if issue:
        report.update(status="unavailable", reason=issue)
    else:
        report.update(score_window(reference, synthetic_window(args.scenario)))
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"stable": 0, "watch": 1, "alert": 1, "insufficient": 2, "unavailable": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
