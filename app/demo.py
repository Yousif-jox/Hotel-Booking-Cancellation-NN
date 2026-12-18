"""Clean command-line demo for the frozen final model (Week 13).

Usage:
  python app/demo.py --input app/samples/unseen_success.csv
  python app/demo.py --input app/samples/failure_case.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import HotelCancellationPredictor

CONTEXT_COLUMNS = ["hotel", "lead_time", "deposit_type", "market_segment", "adr"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hotel booking cancellation demo.")
    parser.add_argument("--input", default="app/samples/unseen_success.csv")
    parser.add_argument("--model", default="models/week12/deep_adam_1e4.keras")
    parser.add_argument("--preprocessor", default="experiments/week12/data/preprocessor.joblib")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--benchmark", type=int, default=50, help="Number of single-row calls for timing")
    args = parser.parse_args()

    predictor = HotelCancellationPredictor(
        model_path=args.model, preprocessor_path=args.preprocessor, threshold=args.threshold)
    bookings = pd.read_csv(args.input)
    result = predictor.predict(bookings)
    probability = result["cancellation_probability"].to_numpy()
    label = result["predicted_is_canceled"].to_numpy()
    result["confidence"] = np.where(label == 1, probability, 1.0 - probability)

    table = pd.concat(
        [bookings[[c for c in CONTEXT_COLUMNS if c in bookings.columns]].reset_index(drop=True),
         result[["predicted_label", "cancellation_probability", "confidence"]].round(4)],
        axis=1,
    )
    print(f"Input: {args.input} ({len(bookings)} booking rows)")
    print(table.to_string(index=False))

    predictor.predict(bookings.iloc[[0]])  # warm-up
    times_ms = []
    sample = bookings.iloc[[-1]]
    for _ in range(args.benchmark):
        start = time.perf_counter()
        predictor.predict(sample)
        times_ms.append((time.perf_counter() - start) * 1000.0)
    model_size_mb = Path(args.model).stat().st_size / (1024 * 1024)
    print(f"\nModel size on disk: {model_size_mb:.2f} MB ({Path(args.model).stat().st_size:,} bytes)")
    print(f"Inference time per sample: median {np.median(times_ms):.1f} ms, mean {np.mean(times_ms):.1f} ms "
          f"(over {args.benchmark} single-row calls)")


if __name__ == "__main__":
    main()
