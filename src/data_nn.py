"""Build dense neural-network arrays from the Week 10 preprocessing pipeline.

This module reuses the leakage-safe loading, splitting, and preprocessing in
``src/data.py``. It fits the preprocessor on the training split only and writes
float32 feature arrays, float32 labels, the fitted preprocessor, and a manifest
that records shapes, class weights, versions, and SHA-256 checksums.
"""

from __future__ import annotations


import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.class_weight import compute_class_weight

from .data import (
    LEAKAGE_COLUMNS,
    build_preprocessor,
    create_stratified_splits,
    infer_feature_columns,
    load_hotel_bookings,
    separate_features_target,
    split_class_distribution,
)

SCHEMA_VERSION = 1
DEFAULT_DATA_PATH = "data/raw/hotel_bookings.csv"
DEFAULT_OUTPUT_DIR = "experiments/week12/data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dense_float32(matrix: Any, split_name: str) -> np.ndarray:
    """Convert a sparse or dense transformer output to a finite float32 matrix."""

    if hasattr(matrix, "toarray"):
        array = matrix.astype(np.float32).toarray()
    else:
        array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{split_name} features must be 2-D; got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{split_name} features contain NaN or Inf")
    return array


def _labels(target: pd.Series) -> np.ndarray:
    """Return binary labels as float32 with shape (n, 1) to match the sigmoid output."""

    labels = target.to_numpy(dtype=np.float32).reshape(-1, 1)
    if not np.isfinite(labels).all():
        raise ValueError("labels contain NaN or Inf")
    return labels


def prepare_nn_data(
    csv_path: str | Path,
    output_directory: str | Path,
    *,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create and save the neural-network-ready dataset and manifest."""

    dataframe = load_hotel_bookings(csv_path)
    X, y = separate_features_target(dataframe)
    splits = create_stratified_splits(X, y, random_state=random_state)

    preprocessor = build_preprocessor(splits.X_train)
    X_train = _dense_float32(preprocessor.fit_transform(splits.X_train), "train")
    X_validation = _dense_float32(preprocessor.transform(splits.X_validation), "validation")
    X_test = _dense_float32(preprocessor.transform(splits.X_test), "test")

    if not X_train.shape[1] == X_validation.shape[1] == X_test.shape[1]:
        raise AssertionError(
            f"Feature counts differ across splits: {X_train.shape[1]}, "
            f"{X_validation.shape[1]}, {X_test.shape[1]}"
        )

    arrays = {
        "X_train": X_train,
        "y_train": _labels(splits.y_train),
        "X_validation": X_validation,
        "y_validation": _labels(splits.y_validation),
        "X_test": X_test,
        "y_test": _labels(splits.y_test),
    }

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, dict[str, Any]] = {}
    for name, array in arrays.items():
        file_path = output_path / f"{name}.npy"
        np.save(file_path, array)
        artifacts[name] = {
            "file": file_path.name,
            "bytes": file_path.stat().st_size,
            "sha256": _sha256(file_path),
        }

    preprocessor_path = output_path / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    artifacts["preprocessor"] = {
        "file": preprocessor_path.name,
        "bytes": preprocessor_path.stat().st_size,
        "sha256": _sha256(preprocessor_path),
    }

    numeric_columns, categorical_columns = infer_feature_columns(splits.X_train)
    split_stats = {row["split"]: row for row in split_class_distribution(splits).to_dict(orient="records")}
    splits_section: dict[str, dict[str, Any]] = {}
    for name in ("train", "validation", "test"):
        stats = split_stats[name]
        splits_section[name] = {
            "rows": int(stats["rows"]),
            "canceled_count": int(stats["canceled_count"]),
            "canceled_rate": float(stats["canceled_rate"]),
            "feature_shape": list(arrays[f"X_{name}"].shape),
            "label_shape": list(arrays[f"y_{name}"].shape),
            "dtype": str(arrays[f"X_{name}"].dtype),
        }

    class_weight_values = compute_class_weight(
        "balanced",
        classes=np.array([0, 1]),
        y=splits.y_train.to_numpy(),
    )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(csv_path),
        "target": "is_canceled",
        "random_state": random_state,
        "feature_count": int(X_train.shape[1]),
        "numeric_feature_count": len(numeric_columns),
        "categorical_feature_count": len(categorical_columns),
        "feature_names": [str(name) for name in preprocessor.get_feature_names_out()],
        "excluded_columns": list(LEAKAGE_COLUMNS),
        "class_weights": {
            "0": float(class_weight_values[0]),
            "1": float(class_weight_values[1]),
        },
        "class_weight_note": "Computed with sklearn balanced weights on the training split only; JSON keys are strings.",
        "preprocessing": {
            "numerical_imputation": "median (fit on train only)",
            "numerical_scaling": "StandardScaler (fit on train only)",
            "categorical_imputation": "__MISSING__ (fit on train only)",
            "categorical_encoding": "OneHotEncoder(handle_unknown='ignore')",
            "identifier_columns": ["agent", "company"],
        },
        "splits": splits_section,
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    manifest_path = output_path / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare NN-ready hotel-cancellation arrays.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to hotel_bookings.csv")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Directory for arrays and manifest")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_nn_data(args.data, args.output)
    print("NN-ready dataset created")
    print(f"Feature count: {manifest['feature_count']}")
    for name, stats in manifest["splits"].items():
        print(
            f"{name}: features={tuple(stats['feature_shape'])} "
            f"labels={tuple(stats['label_shape'])} dtype={stats['dtype']} "
            f"canceled_rate={stats['canceled_rate']:.4f}"
        )
    print(f"Class weights (train only): {manifest['class_weights']}")
    print(f"Manifest: {Path(args.output) / 'data_manifest.json'}")


if __name__ == "__main__":
    main()
