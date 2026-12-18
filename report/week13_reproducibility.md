# Week 13 - Reproducibility Record

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Date:** 2026-12-18

## Environment

Install the pinned packages listed in `requirements.txt` in a Python 3.12 environment. Download the Kaggle CSV to `data/raw/hotel_bookings.csv`. Generated arrays, checkpoints, and the one-time test artifacts are deliberately ignored by Git and must be regenerated or retained locally before running model evaluation.

## Data regeneration check

```bash
python -m src.data_nn --data data/raw/hotel_bookings.csv --output C:/tmp/week13_data_check
```

Observed output from the recorded clean regeneration check:

```text
Feature count: 869
train: features=(83573, 869) labels=(83573, 1) dtype=float32 canceled_rate=0.3704
validation: features=(17908, 869) labels=(17908, 1) dtype=float32 canceled_rate=0.3704
test: features=(17909, 869) labels=(17909, 1) dtype=float32 canceled_rate=0.3704
Class weights (train only): {'0': 0.7941785768587502, '1': 1.349823949349097}
```

The arrays match the tracked data manifest checksums. The serialized preprocessor differs in raw bytes because joblib serialization is not byte-stable, while its feature names and transformed values match exactly; details are in `week13_data_note.md`.

## Final test evaluation

The sealed test evaluation was intentionally run once after the final model freeze:

```bash
python -m src.evaluate_test
```

Recorded exit status: `0`. The command produced the following test-set comparison at threshold 0.5:

```text
model                         accuracy  precision_canceled  recall_canceled  f1_canceled  macro_f1  roc_auc
deep_adam_1e4                 0.8366    0.7441              0.8518           0.7943       0.8294    0.9298
logistic_regression_balanced  0.7850    0.6938              0.7513           0.7214       0.7732    0.8767
dummy_most_frequent           0.6296    0.0000              0.0000           0.0000       0.3863    0.5000
```

Do not rerun this command to tune the model, threshold, or preprocessing. It exists to reproduce the already frozen final evaluation when the same local generated checkpoint and arrays are present.

## Inference and demo

```bash
python -m src.predict --input app/samples/unseen_success.csv
python app/demo.py --input app/samples/failure_case.csv --benchmark 100
```

The first command returns `predicted_is_canceled`, cancellation probability, and confidence. The second demonstrates an intentionally difficult unseen booking and reports median single-row inference time plus model size.

## Repository hygiene check

```bash
git check-ignore data/raw/hotel_bookings.csv models/week12/deep_adam_1e4.keras evaluation/test/test_summary.json
```

Expected result: all three paths are ignored. Only source code, configurations, compact run metadata/history, result summaries, figures, notebooks, and final documentation belong in Git.
