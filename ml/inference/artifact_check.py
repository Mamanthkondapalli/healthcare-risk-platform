"""Read-only structural preflight for the on-disk serving artifact bundle.

This does not deserialize joblib files or assess model quality, integrity,
compatibility, or trust. Use trusted, immutable bundles and restart serving
processes after replacing artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import stat
from pathlib import Path

from ml.preprocessing import schema

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "models" / "artifacts"

_COMPONENTS = {
    "model": "model.joblib",
    "explainer": "explainer_model.joblib",
    "background": "background.joblib",
    "metrics": "metrics.json",
}


def _read_component(path: Path, *, metrics: bool) -> tuple[str | None, bytes]:
    """Check regular, readable, non-empty files without loading any pickle."""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return "not_regular_file", b""
        with path.open("rb") as stream:
            payload = stream.read() if metrics else stream.read(1)
        if not payload:
            return "empty_file", b""
        return None, payload
    except FileNotFoundError:
        return "missing_file", b""
    except OSError:
        return "unreadable_file", b""


def _metrics_issue(payload: bytes, disease: schema.Disease) -> str | None:
    try:
        metadata = json.loads(payload.decode('utf-8'))
    except (ValueError, UnicodeError, RecursionError):
        return "invalid_metrics_json"
    if not isinstance(metadata, dict):
        return "invalid_metrics_json"
    if metadata.get("disease") != disease.value:
        return "metrics_disease_mismatch"
    rate = metadata.get("positive_rate")
    # Checking the range first also rejects arbitrary-sized JSON integers
    # without converting them to float; bool is an int subclass.
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not 0 < rate < 1
        or not math.isfinite(rate)
    ):
        return "invalid_positive_rate"
    return None


def check_artifact_bundle(artifact_dir: Path = ARTIFACT_DIR) -> dict:
    """Return a deterministic report containing component/reason codes only."""
    issues = []
    for disease in schema.Disease:
        for component, suffix in _COMPONENTS.items():
            issue, payload = _read_component(
                artifact_dir / f"{disease.value}_{suffix}",
                metrics=component == "metrics",
            )
            if issue is None and component == "metrics":
                issue = _metrics_issue(payload, disease)
            if issue:
                issues.append({
                    "disease": disease.value,
                    "component": component,
                    "reason": issue,
                })
    return {
        "check": "artifact_bundle",
        "status": "not_ready" if issues else "ready",
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args(argv)
    report = check_artifact_bundle(args.artifact_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
