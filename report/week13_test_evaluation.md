# Week 13 — Final Test-Set Evaluation and Error Analysis

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 — Neural Networks, Alamein International University
**Owner:** Nadine Mohamed — Evaluation & Deployment Engineer
**Frozen model:** `deep_adam_1e4` (selected on validation in Week 12 before the test set was opened)
**Date:** 2026-12-17

This deliverable belongs to Nadine's work package and was completed by the Tech Lead as lead support for the Week 13 integration. Nadine is the owner and should review it.

## 1. Protocol

- Evaluation split: test (`X_test.npy`, `y_test.npy`; 17,909 rows, 6,634 canceled, positive class `is_canceled = 1`).
- The test split was sealed until the model was frozen. It was opened exactly once by `python -m src.evaluate_test` at threshold 0.5, for the frozen `deep_adam_1e4` checkpoint and the two Week 10 baselines refit on the training split with the same code as `src/baselines.py`.
- No test result was used to change the architecture, hyperparameters, threshold, or preprocessing. The proposed fix in Section 6 was checked on the validation split only.
- Outputs are written to `evaluation/test/` (generated, not committed). The summary is reproduced here and in `notebooks/02_results.ipynb`.

Command (run once):

```bash
python -m src.evaluate_test
```

## 2. Test results — final model vs. baselines

| Model | Accuracy | Precision (canceled) | Recall (canceled) | F1 (canceled) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `deep_adam_1e4` (final) | **0.8366** | **0.7441** | **0.8518** | **0.7943** | **0.8294** | **0.9298** |
| Logistic Regression (balanced) | 0.7850 | 0.6938 | 0.7513 | 0.7214 | 0.7732 | 0.8767 |
| Dummy (most frequent) | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.3863 | 0.5000 |

The final neural network beats the Logistic Regression baseline by +0.0729 F1, +0.0531 ROC-AUC, +0.0516 accuracy, and +0.0562 macro F1 on the test set. The dummy baseline only predicts the majority class.

### Final model — test confusion matrix (threshold 0.5)

| | Predicted not canceled | Predicted canceled |
|---|---:|---:|
| Actual not canceled | 9,332 (TN) | 1,943 (FP) |
| Actual canceled | 983 (FN) | 5,651 (TP) |

### Final model — per-class test report

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Not canceled (0) | 0.9047 | 0.8277 | 0.8645 | 11,275 |
| Canceled (1) | 0.7441 | 0.8518 | 0.7943 | 6,634 |
| Macro average | 0.8244 | 0.8397 | 0.8294 | 17,909 |
| Weighted average | 0.8452 | 0.8366 | 0.8385 | 17,909 |

Figures: `report/figures/test_confusion_matrix_deep_adam_1e4.png`, `report/figures/test_roc_curve_deep_adam_1e4.png`.

### Validation vs. test (selected model)

| Metric | Validation (17,908 rows) | Test (17,909 rows) | Difference |
|---|---:|---:|---:|
| Accuracy | 0.8347 | 0.8366 | +0.0020 |
| Precision (canceled) | 0.7436 | 0.7441 | +0.0005 |
| Recall (canceled) | 0.8449 | 0.8518 | +0.0070 |
| F1 (canceled) | 0.7910 | 0.7943 | +0.0033 |
| Macro F1 | 0.8271 | 0.8294 | +0.0023 |
| ROC-AUC | 0.9288 | 0.9298 | +0.0011 |

The test metrics are within 0.01 of the validation metrics, so the validation-based model selection generalizes and shows no sign of validation overfitting.

## 3. Error overview

Out of 17,909 test rows, **2,926 (16.34%)** are misclassified:

| Error type | Count | Share of errors | Rate within true class |
|---|---:|---:|---:|
| False positive (predicted canceled, actually stayed) | 1,943 | 66.4% | 17.23% of true 0 |
| False negative (predicted stayed, actually canceled) | 983 | 33.6% | 14.82% of true 1 |

False positives are the larger error type: the class-weighted training and the 0.5 threshold favor catching cancellations, which costs precision on non-canceled bookings.

## 4. Error analysis by segment

Full segment tables are saved in `experiments/week13/test_error_segments.json`.

### Lead time

| Lead time (days) | Rows | Canceled | FP | FN | Share of all FP | Share of all FN | FP rate | FN rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–7 | 2,957 | 277 | 35 | 195 | 1.8% | 19.8% | 1.31% | 70.40% |
| 8–30 | 2,826 | 777 | 278 | 313 | 14.3% | 31.8% | 13.57% | 40.28% |
| 31–90 | 4,466 | 1,716 | 711 | 257 | 36.6% | 26.1% | 25.85% | 14.98% |
| 91–180 | 3,874 | 1,673 | 599 | 144 | 30.8% | 14.7% | 27.21% | 8.61% |
| 181–365 | 3,286 | 1,841 | 318 | 73 | 16.4% | 7.4% | 22.01% | 3.97% |
| 365+ | 500 | 350 | 2 | 1 | 0.1% | 0.1% | 1.33% | 0.29% |

### Deposit type

| Segment | Rows | Canceled | FP | FN | FP rate | FN rate |
|---|---:|---:|---:|---:|---:|---:|
| No Deposit | 15,725 | 4,481 | 1,939 | 981 | 17.24% | 21.89% |
| Non Refund | 2,163 | 2,148 | 4 | 1 | 26.67% | 0.05% |
| Refundable | 21 | 5 | 0 | 1 | 0.00% | 20.00% |

### Market segment

| Segment | Rows | Canceled | FP | FN | Share of all FP | Share of all FN | FP rate | FN rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Online TA | 8,403 | 3,093 | 1,675 | 539 | 86.2% | 54.8% | 31.54% | 17.43% |
| Offline TA/TO | 3,675 | 1,261 | 123 | 98 | 6.3% | 10.0% | 5.10% | 7.77% |
| Groups | 2,939 | 1,797 | 57 | 52 | 2.9% | 5.3% | 4.99% | 2.89% |
| Direct | 1,961 | 313 | 56 | 227 | 2.9% | 23.1% | 3.40% | 72.52% |
| Corporate | 786 | 152 | 24 | 52 | 1.2% | 5.3% | 3.79% | 34.21% |
| Complementary | 114 | 11 | 6 | 11 | 0.3% | 1.1% | 5.83% | 100.00% |
| Aviation | 31 | 7 | 2 | 4 | 0.1% | 0.4% | 8.33% | 57.14% |

### Hotel and customer type

| Segment | Rows | Canceled | FP | FN | FP rate | FN rate |
|---|---:|---:|---:|---:|---:|---:|
| City Hotel | 11,835 | 5,011 | 1,405 | 681 | 20.59% | 13.59% |
| Resort Hotel | 6,074 | 1,623 | 538 | 302 | 12.09% | 18.61% |
| Transient | 13,423 | 5,475 | 1,807 | 835 | 22.74% | 15.25% |
| Transient-Party | 3,724 | 935 | 120 | 133 | 4.30% | 14.22% |
| Contract | 649 | 214 | 14 | 13 | 3.22% | 6.07% |
| Group | 113 | 10 | 2 | 2 | 1.94% | 20.00% |

## 5. Misclassified samples (24 examples)

Saved as `experiments/week13/error_analysis_samples.csv` (12 highest-confidence false positives and 12 lowest-probability false negatives).

| Test index | True | Pred | Prob. | Type | Hotel | Lead | Deposit | Market | Customer | ADR | Prev. cancels |
|---:|---:|---:|---:|---|---|---:|---|---|---|---:|---:|
| 12144 | 0 | 1 | 0.9908 | FP | Resort | 45 | No Deposit | Groups | Transient-Party | 68.00 | 0 |
| 6367 | 0 | 1 | 0.9833 | FP | City | 349 | No Deposit | Offline TA/TO | Transient-Party | 130.00 | 0 |
| 2951 | 0 | 1 | 0.9795 | FP | Resort | 314 | No Deposit | Online TA | Transient | 161.00 | 0 |
| 4751 | 0 | 1 | 0.9774 | FP | Resort | 220 | No Deposit | Online TA | Transient | 171.50 | 0 |
| 12793 | 0 | 1 | 0.9771 | FP | City | 102 | Non Refund | Online TA | Transient-Party | 173.95 | 0 |
| 13480 | 0 | 1 | 0.9746 | FP | Resort | 83 | No Deposit | Groups | Transient-Party | 144.00 | 0 |
| 1001 | 0 | 1 | 0.9738 | FP | City | 1 | No Deposit | Offline TA/TO | Transient | 105.00 | 1 |
| 6749 | 0 | 1 | 0.9672 | FP | City | 283 | No Deposit | Online TA | Transient | 72.25 | 0 |
| 4890 | 0 | 1 | 0.9656 | FP | Resort | 2 | No Deposit | Corporate | Transient | 80.00 | 1 |
| 3741 | 0 | 1 | 0.9615 | FP | Resort | 144 | No Deposit | Offline TA/TO | Transient | 95.60 | 0 |
| 9221 | 0 | 1 | 0.9610 | FP | City | 82 | No Deposit | Online TA | Transient | 74.80 | 0 |
| 867 | 0 | 1 | 0.9606 | FP | Resort | 32 | No Deposit | Online TA | Transient | 226.33 | 0 |
| 16261 | 1 | 0 | 0.0007 | FN | City | 83 | No Deposit | Offline TA/TO | Transient-Party | 112.20 | 0 |
| 8839 | 1 | 0 | 0.0022 | FN | City | 178 | No Deposit | Offline TA/TO | Transient | 117.60 | 0 |
| 10579 | 1 | 0 | 0.0023 | FN | City | 22 | No Deposit | Offline TA/TO | Transient | 99.00 | 0 |
| 8967 | 1 | 0 | 0.0026 | FN | Resort | 6 | No Deposit | Online TA | Transient | 58.00 | 0 |
| 7542 | 1 | 0 | 0.0039 | FN | City | 97 | No Deposit | Online TA | Transient | 79.00 | 0 |
| 6802 | 1 | 0 | 0.0048 | FN | Resort | 7 | No Deposit | Corporate | Transient-Party | 0.00 | 0 |
| 16094 | 1 | 0 | 0.0069 | FN | City | 3 | No Deposit | Offline TA/TO | Transient | 70.00 | 0 |
| 3231 | 1 | 0 | 0.0077 | FN | City | 43 | No Deposit | Online TA | Transient | 103.84 | 0 |
| 6302 | 1 | 0 | 0.0086 | FN | Resort | 179 | No Deposit | Direct | Transient | 111.00 | 0 |
| 4958 | 1 | 0 | 0.0087 | FN | Resort | 4 | No Deposit | Groups | Transient-Party | 57.00 | 0 |
| 17405 | 1 | 0 | 0.0092 | FN | City | 27 | No Deposit | Corporate | Transient | 110.00 | 0 |
| 7069 | 1 | 0 | 0.0097 | FN | City | 68 | No Deposit | Online TA | Transient | 89.53 | 0 |

### Failure categories

1. **Short-lead, low-cancellation-rate bookings → false negatives.** Bookings made 0–7 days ahead cancel only 9.4% of the time (277 / 2,957), yet they produce 195 of the 983 false negatives (70.4% FN rate in that bin). The 8–30 day bin adds 313 more FN. The model sees little behavioural signal in a last-minute booking and predicts "not canceled".
2. **Direct and Corporate bookings → false negatives.** Direct bookings cancel 16.0% of the time and are missed 72.5% of the time (227 FN); Corporate are missed 34.2% of the time (52 FN). Complementary (11/11 missed) and Aviation (4/7 missed) are too small to matter overall.
3. **Long-lead Online TA / No Deposit bookings → false positives.** 31–180 day bookings produce 1,310 of the 1,943 false positives (67.4%). Online TA alone produces 1,675 FP (86.2% of all FP, 31.5% FP rate). These bookings resemble the many long-lead Online TA bookings that really do cancel, so the model over-predicts cancellation.
4. **`deposit_type` separation.** Non Refund bookings are almost solved (1 FN out of 2,148 cancellations, 4 FP). No Deposit bookings contain 99.8% of all errors (1,939 FP + 981 FN); they are 87.8% of the test set and cancel at 28.5%.
5. **Previous cancellations.** Guests with 0 previous cancellations account for 1,928 FP and 971 FN (99% of all errors), simply because they are 94.4% of the test rows. Guests with 1 previous cancellation are nearly always correctly predicted (9 FP, 8 FN out of 937 rows).

**Most common confusion:** false positives in No Deposit, Online TA, 31–180-day lead-time bookings — 1,675 of the 1,943 FP belong to Online TA and 1,310 to the 31–180-day bins. The most common false-negative pattern is a short-lead (≤30 days) No Deposit booking that is genuinely canceled.

## 6. Proposed fix and validation-only test

The error analysis suggests a **segment-aware decision threshold**: lower the threshold below 0.5 for short-lead or Direct bookings (where recall is low) so the model catches more cancellations in those groups.

This was tested on the **validation split only**, using the saved validation probabilities of `deep_adam_1e4` and raw validation features. Nothing was re-trained or re-selected.

| Rule (other rows keep threshold 0.5) | Validation F1 | Precision | Recall |
|---|---:|---:|---:|
| Baseline threshold 0.5 | 0.7910 | 0.7436 | 0.8449 |
| lead ≤ 7 days, threshold 0.4 | 0.7908 | 0.7413 | 0.8474 |
| lead ≤ 7 days, threshold 0.3 | 0.7897 | 0.7362 | 0.8515 |
| Direct segment, threshold 0.4 | 0.7894 | 0.7368 | 0.8500 |
| Direct segment, threshold 0.3 | 0.7866 | 0.7266 | 0.8574 |
| Direct or lead ≤ 7 days, threshold 0.4 | 0.7890 | 0.7346 | 0.8521 |

**Result: the fix does not improve validation F1.** Lowering the threshold raises recall as expected, but the added false positives cost more F1 than the recovered cancellations gain. The honest decision is to **keep threshold 0.5** and not ship the segment rule. For future work, a cost-sensitive threshold (if the hotel defines the cost of a wasted retention offer vs. a lost booking) and post-booking features (e.g., changes or waiting-list data, which are excluded here as unavailable at booking creation) are the more promising directions.

## 7. Inference entry point, demo, inference time, and model size

- Entry point: `python -m src.predict --input app/samples/failure_case.csv` (uses `src/inference.py`).
- Demo CLI: `python app/demo.py --input app/samples/unseen_success.csv` and `python app/demo.py --input app/samples/failure_case.csv`.
- Samples: `app/samples/unseen_success.csv` (3 test rows predicted correctly) and `app/samples/failure_case.csv` (the highest-confidence FP, test index 12144, and a high-confidence FN, test index 16261).
- Model size on disk: **1.46 MB** (1,528,184 bytes).
- Inference time per single-row call: **median 175–188 ms** (mean 179–193 ms) over 50 calls on CPU after a warm-up call. The time is dominated by TensorFlow's per-call `predict` overhead, not the model arithmetic.
- Verified outputs match the test predictions exactly: sample probabilities 0.0076, 0.9989, 0.9992 (success file) and 0.9908, 0.0007 (failure file).
- Note: CSV input parses `agent` and `company` as numbers while training stores them as string categories; `src/inference.py` now normalizes those two identifier columns before transforming so CLI predictions match the evaluation outputs.

Demo output for the failure case:

```text
Input: app/samples/failure_case.csv (2 booking rows)
       hotel  lead_time deposit_type market_segment   adr predicted_label  cancellation_probability  confidence
Resort Hotel         45   No Deposit         Groups  68.0        canceled                    0.9908      0.9908
  City Hotel         83   No Deposit  Offline TA/TO 112.2    not_canceled                    0.0007      0.9993
```

## 8. Limitations

- Test metrics are from a single threshold (0.5) chosen during validation in Week 12.
- The model relies only on booking-creation features; the excluded fields (room assignment, booking changes, waiting list, parking, special requests) might reduce the short-lead and Direct false negatives, but they are not reliably available at creation.
- The inference timing includes TensorFlow call overhead on this machine and is not a server benchmark.
- `app/samples/failure_case.csv` contains raw feature columns of two test bookings; no personal identifiers are present in the dataset features.
