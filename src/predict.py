"""Single inference entry point for raw hotel-booking rows.

Example:
  python -m src.predict --input app/samples/unseen_success.csv
  python -m src.predict --input app/samples/failure_case.csv --output predictions.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference import HotelCancellationPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict cancellation for raw booking rows.")
    parser.add_argument("--input", required=True, help="CSV file with raw booking feature columns")
    parser.add_argument("--model", default="models/week12/deep_adam_1e4.keras")
    parser.add_argument("--preprocessor", default="experiments/week12/data/preprocessor.joblib")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None, help="Optional CSV path for the predictions")
    args = parser.parse_args()

    bookings = pd.read_csv(args.input)
    predictor = HotelCancellationPredictor(
        model_path=args.model, preprocessor_path=args.preprocessor, threshold=args.threshold)
    result = predictor.predict(bookings)
    probability = result["cancellation_probability"].to_numpy()
    label = result["predicted_is_canceled"].to_numpy()
    result["confidence"] = np.where(label == 1, probability, 1.0 - probability)
    result.insert(0, "row", np.arange(len(result)))
    print(result.round(4).to_string(index=False))
    if args.output:
        result.to_csv(Path(args.output), index=False)
        print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
