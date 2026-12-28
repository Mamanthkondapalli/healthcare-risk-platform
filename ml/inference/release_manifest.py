"""Read-only identity/compatibility check for trusted, immutable model bundles.

A digest detects mixed or changed files relative to the published manifest.
It is not a signature, a proof of data provenance, or safe-pickle validation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

from ml.inference.artifact_check import ARTIFACT_DIR, check_artifact_bundle
from ml.preprocessing import schema

MANIFEST_NAME = "release_manifest.json"
MANIFEST_VERSION = 1
ARTIFACT_NAMES = tuple(
    f"{disease.value}_{suffix}"
    for disease in schema.Disease
    for suffix in ("model.joblib", "explainer_model.joblib", "background.joblib", "metrics.json")
)
_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "xgboost")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _runtime_versions() -> dict:
    versions = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for package in _PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _canonical_digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fingerprint(path: Path) -> dict:
    if not stat.S_ISREG(path.stat().st_mode):
        raise OSError("Not a regular artifact file")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def invalidate_manifest(artifact_dir: Path) -> None:
    """Remove the completion marker before starting in-place training."""
    (artifact_dir / MANIFEST_NAME).unlink(missing_ok=True)


def publish_manifest(artifact_dir: Path) -> str:
    """Publish a completion marker after both diseases' artifacts are written.

    Call only in the trusted, single-writer training process. Never use this
    to certify an arbitrary downloaded or legacy bundle.
    """
    if check_artifact_bundle(artifact_dir)["status"] != "ready":
        raise RuntimeError("Cannot publish an incomplete serving artifact bundle")
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "model_features": list(schema.MODEL_FEATURES),
        "runtime_versions": _runtime_versions(),
        "artifacts": {name: _fingerprint(artifact_dir / name) for name in ARTIFACT_NAMES},
    }
    release_id = _canonical_digest(payload)
    manifest = {**payload, "release_id": release_id}
    # A reader sees a complete marker or no marker, never half a JSON write.
    # This is not atomic publication of the entire directory.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=artifact_dir, prefix=".release-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, artifact_dir / MANIFEST_NAME)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return release_id


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _valid_digest(value) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _valid_manifest(manifest) -> bool:
    if not isinstance(manifest, dict) or set(manifest) != {
        "manifest_version", "model_features", "runtime_versions", "artifacts", "release_id",
    }:
        return False
    if type(manifest["manifest_version"]) is not int or manifest["manifest_version"] != MANIFEST_VERSION:
        return False
    features = manifest["model_features"]
    runtime = manifest["runtime_versions"]
    artifacts = manifest["artifacts"]
    if (
        not isinstance(features, list)
        or any(not isinstance(feature, str) for feature in features)
        or not isinstance(runtime, dict)
        or set(runtime) != {"python", *_PACKAGES}
        or any(value is not None and not isinstance(value, str) for value in runtime.values())
        or not isinstance(artifacts, dict)
        or set(artifacts) != set(ARTIFACT_NAMES)
        or not _valid_digest(manifest["release_id"])
    ):
        return False
    for fingerprint in artifacts.values():
        if (
            not isinstance(fingerprint, dict)
            or set(fingerprint) != {"bytes", "sha256"}
            or type(fingerprint["bytes"]) is not int
            or fingerprint["bytes"] <= 0
            or not _valid_digest(fingerprint["sha256"])
        ):
            return False
    return True


def check_release_bundle(artifact_dir: Path = ARTIFACT_DIR) -> dict:
    """Verify exact required component bytes and current runtime, without loading joblib."""
    issues = []
    release_id = None
    path = artifact_dir / MANIFEST_NAME
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("Not a regular manifest")
        manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except FileNotFoundError:
        issues.append({"component": "manifest", "reason": "missing_manifest"})
    except OSError:
        issues.append({"component": "manifest", "reason": "unreadable_manifest"})
    except (ValueError, UnicodeError, RecursionError):
        issues.append({"component": "manifest", "reason": "invalid_manifest"})
    else:
        if not _valid_manifest(manifest):
            issues.append({"component": "manifest", "reason": "invalid_manifest"})
        else:
            payload = {k: v for k, v in manifest.items() if k != "release_id"}
            if _canonical_digest(payload) != manifest["release_id"]:
                issues.append({"component": "manifest", "reason": "release_id_mismatch"})
            else:
                release_id = manifest["release_id"]
                if manifest["model_features"] != list(schema.MODEL_FEATURES):
                    issues.append({"component": "manifest", "reason": "feature_schema_mismatch"})
                if manifest["runtime_versions"] != _runtime_versions():
                    issues.append({"component": "manifest", "reason": "runtime_version_mismatch"})

    structural = check_artifact_bundle(artifact_dir)
    issues.extend(structural["issues"])
    # Do not hash invalid or structurally incomplete bundles. For complete
    # bundles, compare every named file, including metadata/explainer/background.
    if release_id is not None and structural["status"] == "ready":
        for name in ARTIFACT_NAMES:
            try:
                actual = _fingerprint(artifact_dir / name)
            except OSError:
                issues.append({"component": name, "reason": "unreadable_artifact"})
                continue
            if actual != manifest["artifacts"][name]:
                issues.append({"component": name, "reason": "artifact_digest_mismatch"})

    return {
        "check": "release_bundle",
        "status": "not_ready" if issues else "ready",
        "release_id": release_id,
        "issues": issues,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args(argv)
    report = check_release_bundle(args.artifact_dir)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
