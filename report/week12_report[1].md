# Week 12 — Consolidated Neural Network Development Report

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Course:** AIE231 — Neural Networks, Alamein International University  
**Documentation & Reproducibility QA:** Sama Islam Mohamed H  
**Integration branch:** `week12`  
**Report status:** Draft based on the supplied repository snapshot and team handoff artifacts. Runtime checks not independently reproduced in this audit.

## 1. Executive summary

Week 12 implements and experiments with shallow and deep multilayer perceptrons (MLPs) for predicting hotel booking cancellation (`is_canceled = 1`). The recorded experiment ledger contains 11 seed-42 runs and one seed-123 stability run. Sara's selection report identifies **`deep_adam_1e4`** as the best recorded configuration based on validation F1 for the canceled class, using ROC-AUC as the tie-break metric.

The selected run records validation F1 **0.7910**, ROC-AUC **0.9288**, and accuracy **0.8347**. Compared with the Week 10 Logistic Regression validation F1 of **0.7281**, the recorded improvement is **0.0630 absolute F1** (approximately 6.30 percentage points). These are validation results, not test-set results.

This report is a consolidated summary of supplied artifacts. It does not claim an independent rerun or completed Nadine evaluation because the raw data, generated arrays, TensorFlow runtime, and evaluation outputs were not available in the audit environment.

## 2. Experimental protocol

The Week 12 task specification fixes the following rules:

- Reuse the Week 10 stratified 70/15/15 split with `random_state=42`.
- Keep the test set sealed; make model decisions using validation data only.
- Primary metric: F1 for the canceled class (`is_canceled = 1`); tie-break: ROC-AUC.
- Exclude `reservation_status`, `reservation_status_date`, and the conservative booking-time leakage columns defined in `LEAKAGE_COLUMNS`.
- Compute class weights from the training split only.
- Fix and record a seed for every run.

The manifest records 83,573 training rows, 17,908 validation rows, 17,909 test rows, and 869 transformed features. The recorded feature arrays are specified as `float32`. Recorded class weights are 0.79418 for class 0 and 1.34982 for class 1.

## 3. Model architectures

The supplied `src/models.py` defines:

1. **Shallow MLP:** one hidden dense layer with 32 ReLU units, followed by a sigmoid output.
2. **Deep MLP:** three hidden dense layers with 128, 64, and 32 units, with configurable Dropout, L2 regularization, and optional BatchNormalization.
3. **Tuned MLP:** configurable architecture intended to represent the selected experiment.

Recorded parameter-count files report 27,873 parameters for the shallow model and 122,625 for the deep model. The tuned configuration file remains marked as a placeholder in the supplied snapshot and should be updated by its owner to match the selected run.

## 4. Experimentation and model selection

The experiment ledger contains the following 12 recorded runs:

| Run | Main variation | Validation F1 (canceled) | Validation ROC-AUC |
|---|---|---:|---:|
| `shallow_adam_1e3` | Shallow, Adam, LR 1e-3 | 0.7730 | 0.9169 |
| `shallow_sgd_1e2` | Shallow, SGD, LR 1e-2 | 0.7557 | 0.9050 |
| `shallow_momentum_1e2` | Shallow, SGD momentum 0.9 | 0.7654 | 0.9148 |
| `deep_adam_1e3` | Deep, Adam, LR 1e-3 | 0.7782 | 0.9246 |
| `deep_adam_1e4` | Deep, Adam, LR 1e-4 | **0.7910** | **0.9288** |
| `deep_momentum_1e2` | Deep, SGD momentum 0.9 | 0.7871 | 0.9275 |
| `deep_batch64` | Deep, batch size 64 | 0.7845 | 0.9259 |
| `deep_no_dropout` | Dropout ablation (0) | 0.7834 | 0.9238 |
| `deep_dropout05` | Dropout 0.5 | 0.7842 | 0.9247 |
| `deep_no_l2` | L2 ablation (0) | 0.7872 | 0.9266 |
| `deep_no_earlystop` | Early-stopping ablation | 0.7782 | 0.9246 |
| `best_seed123` | Selected configuration, seed 123 | 0.7857 | 0.9279 |

Sara's selection rule chooses the highest validation canceled-class F1, with ROC-AUC as tie-break. On the supplied result table, `deep_adam_1e4` is the winner among the seed-42 model-selection runs. The seed-123 row is a stability check, not the winner-selection run.

### Selected run metrics

| Metric | Validation result |
|---|---:|
| Accuracy | 0.8347 |
| Precision, canceled | 0.7436 |
| Recall, canceled | 0.8449 |
| F1, canceled | 0.7910 |
| Macro F1 | 0.8271 |
| ROC-AUC | 0.9288 |

Confusion matrix counts recorded by Sara:

| | Predicted not canceled | Predicted canceled |
|---|---:|---:|
| Actual not canceled | 9,343 | 1,932 |
| Actual canceled | 1,029 | 5,604 |

The seed-123 stability run records F1 0.7857 and ROC-AUC 0.9279. Its F1 is approximately 0.0053 below the seed-42 selected run, a difference below the task's 0.01 escalation threshold. This is a comparison of recorded rows, not an independent reproduction.

## 5. Comparison with Week 10 baseline

The Week 10 Logistic Regression validation F1 for the canceled class is recorded as **0.7281**, with ROC-AUC **0.8814**. The selected Week 12 run records F1 **0.7910** and ROC-AUC **0.9288**.

- Absolute F1 difference: approximately **+0.0630**.
- Absolute ROC-AUC difference: approximately **+0.0474**.

The comparison uses the validation figures stated in the Week 10 task reference and Sara's Week 12 selection artifacts. It should not be interpreted as test-set performance.

## 6. Reproducibility and quality assurance

Static inspection confirms that the supplied training runner records run configurations, history, metadata, parameter counts, and results. Metadata records TensorFlow 2.19.1, NumPy 2.1.3, and fixed seeds. The training runner source loads training and validation arrays; the supplied Nadine evaluator loads validation arrays only.

The independent audit could not complete runtime checks because:

- The project archive does not include the raw `hotel_bookings.csv`.
- The archive contains the manifest but not the generated `.npy` arrays or `preprocessor.joblib`.
- TensorFlow is not installed in the audit environment.
- The Nadine patch supplies evaluation code and model checkpoints but not generated evaluation outputs, the evaluation notebook, or the written evaluation report.

Therefore, the reported experiment results are transcribed from the team's recorded artifacts. No claim is made that the same-seed run, data checksums, model builders, or evaluation outputs were independently reproduced in this audit.

## 7. Evaluation handoff and limitations

The separate Nadine handoff includes `src/evaluate.py`, `src/inference.py`, and three Keras checkpoints. Its README reports the selected `deep_adam_1e4` validation F1 as 79.10%, accuracy as 83.47%, and ROC-AUC as 92.88%, while explicitly identifying those figures as handoff-reported rather than independently recalculated by that contribution.

The following deliverables remain unverified or absent from the supplied materials:

- `notebooks/02_week12_evaluation.ipynb`
- `report/week12_evaluation.md`
- Generated per-model metrics and classification reports
- Confusion-matrix and ROC-curve output files
- Error analysis by `hotel`, `deposit_type`, `lead_time` bins, `market_segment`, and `previous_cancellations`

Consequently, the model comparison and error-analysis portion should be considered pending Nadine's completed evaluation run.

## 8. Limitations

1. All model-selection figures in this report are validation metrics. There is no test-set performance claim.
2. Independent reproducibility has not been established in this audit; the raw data and generated training artifacts were not present.
3. The tuned configuration is still marked as a placeholder in the repository snapshot.
4. Nadine's evaluation code/checkpoints are supplied as a separate patch and must be integrated/reviewed by the team.
5. Error-pattern conclusions are not included because the required evaluation analysis artifacts were not supplied. No qualitative error findings have been invented.

## 9. Outstanding actions before final sign-off

| Owner | Required action |
|---|---|
| Judy | Supply raw data and regenerate arrays/preprocessor; independently verify shapes, finite values, checksums, and train-only class weights. |
| Ahmed | Finalize `configs/week12_tuned.json` from the selected `deep_adam_1e4` configuration and confirm architecture details. |
| Sara | Perform the independent same-seed rerun and document the metric difference. |
| Nadine | Run validation evaluation; add notebook, metrics, plots, comparison, error analysis, and `report/week12_evaluation.md`. |
| Sama | Update this report and the audit after the missing checks are completed; reconcile README metrics against verified outputs. |
| Yousif (Tech Lead) | Review PRs, confirm test-set isolation, approve the README draft, and provide final sign-off. |

## 10. Conclusion

The supplied experiment ledger identifies `deep_adam_1e4` as the strongest recorded Week 12 run, with validation canceled-class F1 of 0.7910 and ROC-AUC of 0.9288. This exceeds the recorded Week 10 Logistic Regression validation F1 of 0.7281. The result is promising, but the Week 12 work is not ready for an unconditional reproducibility sign-off: data regeneration, independent same-seed reproduction, Nadine's full evaluation and error analysis, and the tuned configuration still require completion.
