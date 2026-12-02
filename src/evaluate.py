"""Model evaluation for the Bank Marketing pipeline.

Computes classification metrics, plots ROC / precision-recall / confusion
matrix / calibration curves, and writes a JSON report + figures to ``artifacts/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .preprocessing import load_preprocessor, transform_preprocessor


def _save_json(obj: Dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    preprocessor_path: str | Path = "models/preprocessor.pkl",
    artifacts_dir: str | Path = "artifacts",
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate a trained model and persist metrics + plots."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Transform test data with the fitted preprocessor
    preprocessor = load_preprocessor(preprocessor_path)
    X_test_t = transform_preprocessor(preprocessor, X_test)
    selected_path = Path("artifacts/selected_features.json")
    if selected_path.exists():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        X_test_t = X_test_t[selected]

    y_proba = model.predict_proba(X_test_t)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # Core metrics
    auc = float(roc_auc_score(y_test, y_proba))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "roc_auc": auc,
        "accuracy": float(report["accuracy"]),
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1": float(report["1"]["f1-score"]),
        "support": int(report["1"]["support"]),
        "threshold": threshold,
    }
    _save_json(metrics, artifacts_dir / "metrics.json")

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=["no", "yes"],
        yticklabels=["no", "yes"],
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # Precision-Recall curve
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # Calibration curve
    frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=10)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mean_pred, frac_pos, marker="o")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    fig.tight_layout()
    fig.savefig(artifacts_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    print(f"[evaluate] ROC-AUC = {auc:.4f}")
    print(f"[evaluate] Precision = {metrics['precision']:.4f} | Recall = {metrics['recall']:.4f} | F1 = {metrics['f1']:.4f}")
    print(f"[evaluate] Report & plots written to {artifacts_dir}")

    return metrics