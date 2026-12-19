"""Unit tests verifying leakage policy, model architectures, and tracked deliverables.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestDataLeakagePolicy(unittest.TestCase):
    def test_required_leakage_columns_excluded(self) -> None:
        from src.data import LEAKAGE_COLUMNS, TARGET_COLUMN, separate_features_target

        cols = [
            "hotel", "lead_time", "arrival_date_year", "arrival_date_month",
            "arrival_date_week_number", "arrival_date_day_of_month",
            "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "children", "babies", "meal", "country", "market_segment",
            "distribution_channel", "is_repeated_guest", "previous_cancellations",
            "previous_bookings_not_canceled", "reserved_room_type",
            "deposit_type", "agent", "company", "customer_type", "adr",
            TARGET_COLUMN, *LEAKAGE_COLUMNS,
        ]
        sample = pd.DataFrame([
            {
                "hotel": "City Hotel", "lead_time": 10, "arrival_date_year": 2016,
                "arrival_date_month": "May", "arrival_date_week_number": 20,
                "arrival_date_day_of_month": 12, "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2, "adults": 2, "children": 0.0, "babies": 0,
                "meal": "BB", "country": "PRT", "market_segment": "Online TA",
                "distribution_channel": "TA/TO", "is_repeated_guest": 0,
                "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
                "reserved_room_type": "A", "deposit_type": "No Deposit",
                "agent": 9.0, "company": np.nan, "customer_type": "Transient",
                "adr": 100.0, TARGET_COLUMN: 1,
                "reservation_status": "Canceled",
                "reservation_status_date": "2016-05-01",
                "assigned_room_type": "A", "booking_changes": 0,
                "days_in_waiting_list": 0, "required_car_parking_spaces": 0,
                "total_of_special_requests": 0,
            }
        ], columns=cols)

        X, y = separate_features_target(sample)
        self.assertEqual(len(X.columns), 24)
        self.assertNotIn(TARGET_COLUMN, X.columns)
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, X.columns)
        # Numeric identifier columns must be converted to strings
        self.assertEqual(X["agent"].iloc[0], "9")
        self.assertTrue(pd.isna(X["company"].iloc[0]))
        self.assertEqual(int(y.iloc[0]), 1)

    def test_stratified_split_proportions(self) -> None:
        from src.data import create_stratified_splits

        n = 100
        X = pd.DataFrame({"x": np.arange(n, dtype=float)})
        y = pd.Series([0] * 60 + [1] * 40)
        splits = create_stratified_splits(X, y, random_state=42)
        self.assertEqual(len(splits.X_train), 70)
        self.assertEqual(len(splits.X_validation), 15)
        self.assertEqual(len(splits.X_test), 15)
        # No index overlap across splits
        idx_train = set(splits.X_train.index)
        idx_val = set(splits.X_validation.index)
        idx_test = set(splits.X_test.index)
        self.assertFalse(idx_train & idx_val)
        self.assertFalse(idx_train & idx_test)
        self.assertFalse(idx_val & idx_test)


class TestArchitecturesAndParameterCounts(unittest.TestCase):
    def test_parameter_counts_match_hand_calculations(self) -> None:
        from src.models import (
            build_deep_mlp,
            build_shallow_mlp,
            build_tuned_mlp,
        )

        shallow = build_shallow_mlp(869)
        self.assertEqual(shallow.count_params(), 27_873)

        deep_cfg = json.loads((ROOT / "configs" / "week12_deep.json").read_text(encoding="utf-8"))
        deep = build_deep_mlp(
            869,
            dropout=deep_cfg["dropout"],
            l2=deep_cfg["l2"],
            use_batchnorm=deep_cfg["use_batchnorm"],
        )
        self.assertEqual(deep.count_params(), 122_625)
        trainable = sum(int(np.prod(w.shape)) for w in deep.trainable_weights)
        self.assertEqual(trainable, 122_177)
        self.assertEqual(deep.count_params() - trainable, 448)

        tuned_cfg = json.loads((ROOT / "configs" / "week12_tuned.json").read_text(encoding="utf-8"))
        tuned = build_tuned_mlp(869, tuned_cfg)
        self.assertEqual(tuned.count_params(), 122_625)


class TestTrackedDeliverables(unittest.TestCase):
    def test_experiment_logs_consistent(self) -> None:
        with (ROOT / "experiments" / "week12" / "results.csv").open(encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        with (ROOT / "experiments" / "week13" / "experiment_index.csv").open(encoding="utf-8") as f:
            index = list(csv.DictReader(f))
        self.assertEqual(len(results), 17)
        self.assertEqual(len(index), 17)
        self.assertEqual({r["run_id"] for r in results}, {r["run_id"] for r in index})

    def test_three_seed_and_error_analysis_artifacts(self) -> None:
        with (ROOT / "experiments" / "week13" / "seeds_summary.csv").open(encoding="utf-8") as f:
            seeds = list(csv.DictReader(f))
        self.assertEqual(len(seeds), 5)  # 3 seeds + mean + std_sample

        with (ROOT / "experiments" / "week13" / "error_analysis_samples.csv").open(encoding="utf-8") as f:
            errors = list(csv.DictReader(f))
        self.assertGreaterEqual(len(errors), 20)

    def test_final_report_and_slides_present(self) -> None:
        pdf = ROOT / "report" / "AIE231_Final_Technical_Report.pdf"
        pptx = ROOT / "report" / "AIE231_Final_Presentation.pptx"
        self.assertTrue(pdf.exists() and pdf.stat().st_size > 100_000)
        self.assertTrue(pptx.exists() and pptx.stat().st_size > 100_000)

    def test_sample_csv_files_contain_no_leakage_columns(self) -> None:
        from src.data import LEAKAGE_COLUMNS, TARGET_COLUMN

        forbidden = {TARGET_COLUMN, *LEAKAGE_COLUMNS}
        for name in ("unseen_success.csv", "failure_case.csv"):
            df = pd.read_csv(ROOT / "app" / "samples" / name)
            self.assertFalse(forbidden.intersection(df.columns))
            self.assertEqual(len(df.columns), 24)


if __name__ == "__main__":
    unittest.main()
