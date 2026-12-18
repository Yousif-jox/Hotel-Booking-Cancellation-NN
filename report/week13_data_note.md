# Week 13 — Data Pipeline Verification Note

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 – Neural Networks, Alamein International University
**Owner:** Judy Mohammed — Data Engineer (verification executed by Tech Lead as lead support; Judy to review)
**Date:** 2026-12-17

## 1. Download instructions

`data/README.md` states the source link (Kaggle Hotel Booking Demand dataset), the exact target path `data/raw/hotel_bookings.csv`, and the dataset contract (119,390 rows, target `is_canceled`, required exclusions). The raw file is not committed.

## 2. Regeneration check

Command (output written to a temporary directory so the tracked manifest is not touched):

```bash
python -m src.data_nn --data data/raw/hotel_bookings.csv --output C:/tmp/week13_data_check
```

Exit status: `0`

```text
NN-ready dataset created
Feature count: 869
train: features=(83573, 869) labels=(83573, 1) dtype=float32 canceled_rate=0.3704
validation: features=(17908, 869) labels=(17908, 1) dtype=float32 canceled_rate=0.3704
test: features=(17909, 869) labels=(17909, 1) dtype=float32 canceled_rate=0.3704
Class weights (train only): {'0': 0.7941785768587502, '1': 1.349823949349097}
```

## 3. Manifest comparison

Compared `C:/tmp/week13_data_check/data_manifest.json` with the tracked `experiments/week12/data/data_manifest.json`:

| Artifact | SHA-256 match |
|---|---|
| `X_train`, `y_train` | exact match |
| `X_validation`, `y_validation` | exact match |
| `X_test`, `y_test` | exact match |
| `preprocessor` (`preprocessor.joblib`) | bytes differ (joblib serialization is not byte-stable) |

- Class weights equal: `{'0': 0.7941785768587502, '1': 1.349823949349097}`.
- `random_state` = 42 and `feature_count` = 869 in both manifests.
- Split sizes: 83,573 / 17,908 / 17,909 with canceled counts 30,957 / 6,633 / 6,634.

To rule out a semantic preprocessing difference, both `preprocessor.joblib` files were loaded and compared:

```text
ColumnTransformer ColumnTransformer
feature names equal: True (869)
transform allclose: True, max diff 0.0 on 500 validation rows
```

The regenerated preprocessor produces the same 869 columns and bit-identical transforms; only the serialized bytes differ. No tracked file was overwritten.

## 4. Class-weight ablation

Everything is identical to the final configuration (`deep_adam_1e4`: deep MLP, Adam, learning rate 1e-4, batch 256, dropout 0.3, L2 1e-4, early stopping on validation loss, seed 42) except `use_class_weights`, which is set to `false` in `configs/week13_deep_no_class_weights.json`. Run tag: `week13_deep_no_class_weights` (validation split only, 17,908 rows, threshold 0.5).

| Model | Class weights | Accuracy | Precision (canceled) | Recall (canceled) | F1 (canceled) | Macro F1 | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `deep_adam_1e4` | balanced (0.794 / 1.350) | 0.8347 | 0.7436 | 0.8449 | **0.7910** | 0.8271 | 0.9288 | 9,343 / 1,932 / 1,029 / 5,604 |
| `week13_deep_no_class_weights` | none | 0.8453 | 0.8138 | 0.7552 | 0.7834 | 0.8316 | 0.9293 | 10,129 / 1,146 / 1,624 / 5,009 |

Per-class validation report without class weights:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Not canceled (0) | 0.8618 | 0.8984 | 0.8797 | 11,275 |
| Canceled (1) | 0.8138 | 0.7552 | 0.7834 | 6,633 |

**Interpretation.** Removing the class weights raises canceled-class precision from 0.7436 to 0.8138 (+0.0702) and lowers recall from 0.8449 to 0.7552 (−0.0897), so the model misses 595 more cancellations (1,624 FN vs 1,029) and produces 786 fewer false alarms (1,146 FP vs 1,932). Under the frozen selection rule (F1 for `is_canceled = 1`), the weighted model wins (0.7910 vs 0.7834). The unweighted model has slightly higher accuracy (+0.0107), macro F1 (+0.0044), and ROC-AUC (+0.0006), so if the business cost of a missed cancellation were lower than the cost of a false alarm, the unweighted variant would be a reasonable alternative. The weights are therefore kept in the final model.
