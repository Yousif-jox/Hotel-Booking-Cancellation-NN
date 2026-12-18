"""One-time test-set evaluation for the frozen Week 12 final model and Week 10 baselines.

Loads experiments/week12/data/X_test.npy and y_test.npy (never used before this
stage), scores the frozen deep_adam_1e4 checkpoint, and refits the two Week 10
baselines exactly as in src/baselines.py on the training split before scoring
them on the same test split. Outputs go to evaluation/test/ (not committed).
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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline

from src.baselines import evaluate_binary_classifier
from src.data import (
    build_preprocessor, create_stratified_splits,
    load_hotel_bookings, separate_features_target,
)

FINAL_MODEL = "deep_adam_1e4"


def score_predictions(y_true: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_canceled": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "recall_canceled": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "f1_canceled": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def save_model_artifacts(name: str, y_true: np.ndarray, probabilities: np.ndarray,
                         predictions: np.ndarray, metrics: dict, output_dir: Path) -> None:
    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y_true": y_true.astype(int), "cancellation_probability": probabilities,
                  "y_pred": predictions.astype(int)}).to_csv(model_dir / "test_predictions.csv", index=False)
    (model_dir / "classification_report.json").write_text(
        json.dumps(classification_report(
            y_true, predictions, labels=[0, 1],
            target_names=["not_canceled", "canceled"], output_dict=True, zero_division=0,
        ), indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Test Confusion Matrix — {name}")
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
    ax.set_title(f"Test ROC Curve — {name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(model_dir / "roc_curve.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time test-set evaluation for the frozen final model and baselines.")
    parser.add_argument("--data-dir", default="experiments/week12/data")
    parser.add_argument("--models-dir", default="models/week12")
    parser.add_argument("--raw-data", default="data/raw/hotel_bookings.csv")
    parser.add_argument("--output-dir", default="evaluation/test")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    X_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(data_dir / "y_test.npy").reshape(-1).astype(int)
    if X_test.shape != (17909, 869) or len(y_test) != 17909:
        raise ValueError(f"Unexpected test shapes: {X_test.shape}, {y_test.shape}")

    raw = load_hotel_bookings(args.raw_data)
    X_raw, y_raw = separate_features_target(raw)
    splits = create_stratified_splits(X_raw, y_raw, random_state=42)
    if not np.array_equal(y_test, splits.y_test.to_numpy().reshape(-1)):
        raise ValueError("Test arrays do not align with the Week 10 split.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    model_path = Path(args.models_dir) / f"{FINAL_MODEL}.keras"
    model = tf.keras.models.load_model(model_path, compile=False)
    probabilities = np.asarray(model.predict(X_test, verbose=0)).reshape(-1)
    predictions = (probabilities >= args.threshold).astype(int)
    metrics = {"model": FINAL_MODEL, **score_predictions(y_test, predictions, probabilities), "threshold": args.threshold}
    save_model_artifacts(FINAL_MODEL, y_test, probabilities, predictions, metrics, output_dir)
    rows.append(metrics)

    baselines = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression_balanced": LogisticRegression(
            class_weight="balanced", max_iter=1000, solver="liblinear", random_state=42),
    }
    for name, classifier in baselines.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor(splits.X_train)),
            ("classifier", classifier),
        ])
        pipeline.fit(splits.X_train, splits.y_train)
        baseline_metrics, report = evaluate_binary_classifier(pipeline, splits.X_test, splits.y_test)
        baseline_predictions = pipeline.predict(splits.X_test)
        baseline_probabilities = pipeline.predict_proba(splits.X_test)[:, list(pipeline.classes_).index(1)]
        metrics = {"model": name, **baseline_metrics, "threshold": args.threshold}
        save_model_artifacts(name, y_test, baseline_probabilities, baseline_predictions, metrics, output_dir)
        rows.append(metrics)

    comparison = pd.DataFrame(rows).sort_values("f1_canceled", ascending=False)
    comparison.to_csv(output_dir / "test_model_comparison.csv", index=False)
    summary = {
        "evaluation_split": "test",
        "evaluation_used_once": True,
        "threshold": args.threshold,
        "test_rows": int(len(y_test)),
        "final_model": FINAL_MODEL,
        "metrics": comparison.to_dict(orient="records"),
    }
    (output_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Test-set comparison (evaluated once on the frozen model):")
    print(comparison[["model", "accuracy", "precision_canceled", "recall_canceled",
                      "f1_canceled", "macro_f1", "roc_auc"]].round(4).to_string(index=False))
    print(f"Saved test evaluation artifacts to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
