# Week 12 — Consolidated Neural Network Development Report

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 — Neural Networks, Alamein International University
**Documentation & Reproducibility QA:** Sama Islam Mohamed H
**Integration branch:** `week12` (`b583aa9`)
**Date:** 2026-12-11

## 1. Executive summary

Week 12 implements shallow and deep multilayer perceptrons (MLPs) for predicting hotel booking cancellation (`is_canceled = 1`) and runs a fixed 12-experiment matrix. The experiment ledger contains 11 seed-42 runs and one seed-123 stability run. Model selection uses validation F1 for the canceled class, with ROC-AUC as tie-break.

The selected configuration is **`deep_adam_1e4`**: a three-hidden-layer MLP (128-64-32) with dropout 0.3, L2 1e-4, BatchNormalization, Adam at learning rate 1e-4, batch size 256, and early stopping. Its recorded validation metrics are:

| Metric | Validation |
|---|---:|
| Accuracy | 0.8347 |
| Precision, canceled | 0.7436 |
| Recall, canceled | 0.8449 |
| F1, canceled | 0.7910 |
| Macro F1 | 0.8271 |
| ROC-AUC | 0.9288 |

Against the Week 10 Logistic Regression validation F1 of 0.7281, the selected network improves F1 by **0.0630 absolute (6.30 percentage points)** and ROC-AUC by 0.0474. These are validation results, not test-set results.

## 2. Protocol

- Reuse the Week 10 stratified 70/15/15 split with `random_state=42`.
- Keep the test set sealed; all model decisions use validation data only.
- Primary metric: F1 for `is_canceled = 1`; tie-break: ROC-AUC.
- Exclude `reservation_status`, `reservation_status_date`, and the conservative booking-time leakage columns defined in `LEAKAGE_COLUMNS`.
- Compute class weights from the training split only.
- Fix and record a seed for every run.

The NN-ready manifest records 83,573 training rows, 17,908 validation rows, 17,909 test rows, 869 transformed features, and class weights 0.794179 (class 0) and 1.349824 (class 1).

## 3. Architectures

`src/models.py` defines three builders:

1. **Shallow MLP:** one hidden dense layer with 32 ReLU units and a sigmoid output — 27,873 parameters.
2. **Deep MLP:** hidden layers 128-64-32 with configurable dropout, L2 regularization, and BatchNormalization — 122,625 parameters (448 non-trainable).
3. **Tuned MLP:** the final configuration, now set to the selected `deep_adam_1e4` run (learning rate 1e-4) — 122,625 parameters.

## 4. Experiment matrix

| Run | Variation | Validation F1 | Validation ROC-AUC |
|---|---|---:|---:|
| `shallow_adam_1e3` | Shallow, Adam 1e-3 | 0.7730 | 0.9169 |
| `shallow_sgd_1e2` | Shallow, SGD 1e-2 | 0.7557 | 0.9050 |
| `shallow_momentum_1e2` | Shallow, SGD momentum 0.9 | 0.7654 | 0.9148 |
| `deep_adam_1e3` | Deep, Adam 1e-3 | 0.7782 | 0.9246 |
| `deep_adam_1e4` | Deep, Adam 1e-4 | **0.7910** | **0.9288** |
| `deep_momentum_1e2` | Deep, SGD momentum 0.9 | 0.7871 | 0.9275 |
| `deep_batch64` | Deep, batch size 64 | 0.7845 | 0.9259 |
| `deep_no_dropout` | Dropout ablation (0) | 0.7834 | 0.9238 |
| `deep_dropout05` | Dropout 0.5 | 0.7842 | 0.9247 |
| `deep_no_l2` | L2 ablation (0) | 0.7872 | 0.9266 |
| `deep_no_earlystop` | Early-stopping ablation | 0.7782 | 0.9246 |
| `best_seed123` | Selected configuration, seed 123 | 0.7857 | 0.9279 |

The seed-123 row is a stability check, not a winner-selection run. Its F1 is 0.0053 below the seed-42 selected run, below the 0.01 escalation threshold.

`deep_no_earlystop` records the same validation metrics as `deep_adam_1e3` because every run loads the checkpoint with the minimum validation loss; disabling early termination only trained longer (100 epochs instead of 20) before that checkpoint was used. The ablation therefore shows the time saving, not a metric difference.

## 5. Selected run

Confusion matrix for `deep_adam_1e4` at threshold 0.5:

| | Predicted not canceled | Predicted canceled |
|---|---:|---:|
| Actual not canceled | 9,343 | 1,932 |
| Actual canceled | 1,029 | 5,604 |

The model recovers 84.5% of canceled bookings while keeping precision at 74.4%.

## 6. Evaluation run

The evaluation scripts were executed on the validation split on 2026-12-11:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `deep_adam_1e4` | 0.8347 | 0.7436 | 0.8449 | 0.7910 | 0.9288 |
| `deep_adam_1e3` | 0.8325 | 0.7635 | 0.7936 | 0.7782 | 0.9246 |
| `shallow_adam_1e3` | 0.8256 | 0.7461 | 0.8019 | 0.7730 | 0.9169 |

The evaluator reproduces the stored experiment rows exactly and selects `deep_adam_1e4`, consistent with `selection.md`. Evaluation artifacts (metrics CSV, classification reports, confusion-matrix and ROC plots) are generated locally and are not committed. The full comparison and segment error analysis are documented in `report/week12_evaluation.md` and executed in `notebooks/02_week12_evaluation.ipynb`.

## 7. Reproducibility

Four independent checks were executed from `week12` at `b583aa9` on 2026-12-11:

1. **Data:** `src.data_nn` regenerates 869 features with the expected shapes and matching checksums.
2. **Models:** all three builders compile at `input_dim = 869` with the expected parameter counts.
3. **Training:** rerunning `shallow_adam_1e3` with seed 42 reproduces the stored row exactly (F1 difference 0.0).
4. **Evaluation:** the evaluator reproduces the stored metrics for all three checkpoints.

Full commands, exit status, and observed output are in `report/week12_reproducibility.md`.

## 8. Baseline comparison

| Model | Validation F1 (canceled) | Validation ROC-AUC |
|---|---:|---:|
| Week 10 Logistic Regression | 0.7281 | 0.8814 |
| Week 12 `deep_adam_1e4` | **0.7910** | **0.9288** |
| Difference | **+0.0630** | **+0.0474** |

## 8. Error analysis

Error analysis on the validation split (full tables in `report/week12_evaluation.md`) shows:

- Lead time is the dominant error factor: bookings made 0–7 days ahead have F1 0.403 and 71.8% missed cancellations, while bookings made more than 180 days ahead exceed F1 0.90.
- `deposit_type` separates easy and hard cases: Non Refund bookings are predicted almost perfectly (F1 0.999), while No Deposit bookings — 15,705 validation rows — have F1 0.700 and 23.0% missed cancellations.
- Online TA is the largest weak market segment (F1 0.689, 19.5% missed); Groups and Offline TA/TO exceed F1 0.91. Direct bookings cancel rarely and are the hardest to catch (73.5% missed).
- One previous cancellation is strongly predictive (F1 0.991); guests with no prior cancellations carry most false negatives.

## 9. Limitations

1. All reported figures are validation metrics; the test set remains sealed.
2. Checkpoints are generated locally by `src.run_grid` and are not stored in the repository.
3. Segment analysis uses a fixed 0.5 threshold; no threshold tuning was performed beyond model selection.
4. `deep_no_earlystop` does not isolate the effect of early stopping because the best-validation checkpoint is always used.
5. `deep_adam_1e4` and `deep_momentum_1e2` differ in both optimizer and learning rate; that comparison is joint, not isolated.

## 10. Outstanding actions

| Owner | Action |
|---|---|
| Nadine | Review `report/week12_evaluation.md` and `notebooks/02_week12_evaluation.ipynb` against `src/evaluate.py` and `src/inference.py`. |
| Sama | Review this consolidated report and the reproducibility audit against the final repository state. |
| Yousif | Final `week12` → `main` sync and sign-off. |
| Team | Run the sealed test-set evaluation in the final evaluation stage only. |

## 11. Conclusion

The Week 12 experiment ledger identifies `deep_adam_1e4` as the strongest recorded run, with validation F1 0.7910 and ROC-AUC 0.9288, improving F1 over the Week 10 Logistic Regression baseline by 0.0630. The data pipeline, model builders, training rerun, evaluation, and segment error analysis were independently reproduced from the `week12` branch. The remaining work is the sealed test-set evaluation at the final stage of the project.
