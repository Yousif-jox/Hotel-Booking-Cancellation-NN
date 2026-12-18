"""Reusable inference pipeline for a new hotel-booking DataFrame.

The fitted preprocessor must be the same artifact produced by src.data_nn.
Input columns must be raw model features (not is_canceled or leakage columns).
"""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

LEAKAGE_COLUMNS = {
    "is_canceled", "reservation_status", "reservation_status_date",
    "assigned_room_type", "booking_changes", "days_in_waiting_list",
    "required_car_parking_spaces", "total_of_special_requests",
}

class HotelCancellationPredictor:
    def __init__(
        self,
        model_path: str | Path = "models/week12/deep_adam_1e4.keras",
        preprocessor_path: str | Path = "experiments/week12/data/preprocessor.joblib",
        threshold: float = 0.5,
    ):
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.preprocessor = joblib.load(preprocessor_path)
        self.threshold = float(threshold)
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")

    def predict(self, bookings: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(bookings, pd.DataFrame) or bookings.empty:
            raise ValueError("bookings must be a non-empty pandas DataFrame")
        forbidden = LEAKAGE_COLUMNS.intersection(bookings.columns)
        if forbidden:
            raise ValueError(f"Remove target/leakage columns from input: {sorted(forbidden)}")

        expected = list(self.preprocessor.feature_names_in_)
        missing = sorted(set(expected) - set(bookings.columns))
        extra = sorted(set(bookings.columns) - set(expected))
        if missing:
            raise ValueError(f"Missing required input features: {missing}")
        if extra:
            raise ValueError(f"Unexpected input features: {extra}")

        # CSV files parse agent/company as numbers, but training kept them as
        # string categories ("38"), so normalize identifiers before transforming.
        bookings = bookings[expected].copy()
        for column in ("agent", "company"):
            if column in bookings.columns:
                bookings[column] = bookings[column].map(
                    lambda value: str(int(value)) if pd.notna(value) else np.nan
                )

        # Preserve the training feature order before applying the fitted transformer.
        X = self.preprocessor.transform(bookings)
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        probabilities = self.model.predict(X, verbose=0).reshape(-1)
        labels = (probabilities >= self.threshold).astype(int)
        return pd.DataFrame({
            "cancellation_probability": probabilities,
            "predicted_is_canceled": labels,
            "predicted_label": np.where(labels == 1, "canceled", "not_canceled"),
        })
