"""Evaluate Week 12 Keras models using the validation split only.

Expected arrays (created by src.data_nn):
  experiments/week12/data/X_validation.npy
  experiments/week12/data/y_validation.npy

Outputs are written to evaluation/week12/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report,
)

DEFAULT_MODELS = {
    "shallow_adam_1e3": "Nadine_Evaluation_GitHub_Patch/models/week12/shallow_adam_1e3.keras",
    "deep_adam_1e3": "Nadine_Evaluation_GitHub_Patch/models/week12/deep_adam_1e3.keras",
    "deep_adam_1e4": "Nadine_Evaluation_GitHub_Patch/models/week12/deep_adam_1e4.keras",
}

def evaluate_one(name: str, model_path: Path, X: np.ndarray, y_true: np.ndarray,
                 output_dir: Path, threshold: float) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[-1] != X.shape[1]:
        raise ValueError(
            f"{name}: model expects {model.input_shape[-1]} features, "
            f"but validation array has {X.shape[1]}."
        )

    probabilities = np.asarray(model.predict(X, verbose=0)).reshape(-1)
    if len(probabilities) != len(y_true):
        raise ValueError(f"{name}: prediction count does not match validation labels.")
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "threshold": float(threshold),
        "validation_rows": int(len(y_true)),
    }

    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})

    pd.DataFrame([metrics]).to_csv(model_dir / "metrics.csv", index=False)
    pd.DataFrame({
        "y_true": y_true.astype(int),
        "cancellation_probability": probabilities,
        "y_pred": predictions,
    }).to_csv(model_dir / "validation_predictions.csv", index=False)
    (model_dir / "classification_report.json").write_text(
        json.dumps(classification_report(
            y_true, predictions, labels=[0, 1],
            target_names=["not_canceled", "canceled"],
            output_dict=True, zero_division=0
        ), indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], ["Not canceled (0)", "Canceled (1)"], rotation=12)
    ax.set_yticks([0, 1], ["Not canceled (0)", "Canceled (1)"])
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(model_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_title(f"ROC Curve — {name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(model_dir / "roc_curve.png", dpi=160)
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only evaluation for Week 12 models.")
    parser.add_argument("--data-dir", default="experiments/week12/data")
    parser.add_argument("--models-dir", default="models/week12")
    parser.add_argument("--output-dir", default="evaluation/week12")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    X_path, y_path = data_dir / "X_validation.npy", data_dir / "y_validation.npy"
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            "Validation arrays not found. First run:\n"
            "python -m src.data_nn --data data/raw/hotel_bookings.csv "
            "--output experiments/week12/data"
        )
    X = np.load(X_path).astype(np.float32)
    y = np.load(y_path).reshape(-1).astype(int)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Invalid validation arrays: X must be 2-D and match y length.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Validation labels must contain both binary classes 0 and 1.")
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be between 0 and 1.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, relative_path in DEFAULT_MODELS.items():
        model_path = Path(args.models_dir) / Path(relative_path).name
        print(f"Evaluating {name} on validation set...")
        results.append(evaluate_one(name, model_path, X, y, output_dir, args.threshold))

    results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)
    best = results_df.iloc[0].to_dict()
    summary = {
        "evaluation_split": "validation",
        "selection_metric": "F1-score for positive class (is_canceled=1)",
        "decision_threshold": args.threshold,
        "best_model_by_validation_f1": str(best["model"]),
        "best_model_metrics": {k: (int(v) if isinstance(v, (np.integer,)) else
                                   float(v) if isinstance(v, (np.floating,)) else v)
                               for k, v in best.items()},
        "warning": "Validation metrics are for model comparison; do not report them as test-set performance."
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nValidation comparison:")
    print(results_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))
    print(f"\nBest model by validation F1: {best['model']}")
    print(f"Saved evaluation artifacts to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
