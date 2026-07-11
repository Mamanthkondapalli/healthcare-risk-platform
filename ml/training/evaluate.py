"""Model evaluation: metrics and diagnostic plots.

Plots are written to ``app/static/img/model_plots`` so the Model
Performance dashboard can serve them directly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering — must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict:
    """Headline classification metrics at the given operating threshold.

    For low-prevalence diseases the clinically useful threshold is the
    population baseline rate, not 0.5 — calibrated probabilities on a
    9%-prevalence outcome almost never exceed 0.5, which would make
    recall meaningless.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_diagnostic_plots(
    disease: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    feature_importances: list[tuple[str, float]],
    plot_dir: Path,
    threshold: float = 0.5,
) -> None:
    """Write ROC, PR, calibration, confusion-matrix and importance plots."""
    plot_dir.mkdir(parents=True, exist_ok=True)

    _plot_roc(disease, y_true, y_prob, plot_dir)
    _plot_precision_recall(disease, y_true, y_prob, plot_dir)
    _plot_calibration(disease, y_true, y_prob, plot_dir)
    _plot_confusion(disease, y_true, y_prob, plot_dir, threshold)
    _plot_importances(disease, feature_importances, plot_dir)
    logger.info("Diagnostic plots for %s written to %s", disease, plot_dir)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_roc(disease: str, y_true, y_prob, plot_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"ROC Curve — {disease}")
    ax.legend()
    _save(fig, plot_dir / f"{disease}_roc.png")


def _plot_precision_recall(disease: str, y_true, y_prob, plot_dir: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(recall, precision)
    ax.set(xlabel="Recall", ylabel="Precision",
           title=f"Precision-Recall Curve — {disease}")
    _save(fig, plot_dir / f"{disease}_pr.png")


def _plot_calibration(disease: str, y_true, y_prob, plot_dir: Path) -> None:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(mean_pred, frac_pos, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency",
           title=f"Calibration Curve — {disease}")
    ax.legend()
    _save(fig, plot_dir / f"{disease}_calibration.png")


def _plot_confusion(disease: str, y_true, y_prob, plot_dir: Path, threshold: float) -> None:
    matrix = confusion_matrix(y_true, (y_prob >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
           xlabel="Predicted", ylabel="Actual",
           title=f"Confusion Matrix — {disease} (threshold {threshold:.2f})")
    _save(fig, plot_dir / f"{disease}_confusion.png")


def _plot_importances(disease: str, importances: list[tuple[str, float]], plot_dir: Path) -> None:
    if not importances:
        return
    top = importances[:12][::-1]
    names = [name for name, _ in top]
    values = [value for _, value in top]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(names, values, color="#2c7fb8")
    ax.set(xlabel="Importance", title=f"Feature Importance — {disease}")
    _save(fig, plot_dir / f"{disease}_importance.png")
