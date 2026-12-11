## Week 12 — Neural Network Development & Experimentation

Week 12 develops and compares shallow and deep multilayer perceptrons for predicting `is_canceled`. The project uses the fixed Week 10 stratified split (70/15/15, `random_state=42`) and selects models using validation F1 for the canceled class, with ROC-AUC as the tie-break. The test set remains sealed for model selection.

### Data and preprocessing

The supplied Week 12 manifest records 83,573 training rows, 17,908 validation rows, 17,909 test rows, and 869 transformed features. Feature arrays are specified as `float32`. Class weights recorded from the training split are:

- Class 0: `0.7941785769`
- Class 1: `1.3498239493`

The preprocessing pipeline reuses the Week 10 data functions and fits preprocessing on the training split only. Leakage exclusions remain governed by `LEAKAGE_COLUMNS`, including `reservation_status` and `reservation_status_date`.

### Neural-network experiments

The experiment ledger records 12 runs: shallow and deep architectures, optimizer and learning-rate comparisons, batch-size changes, Dropout and L2 ablations, an early-stopping ablation, and a seed-123 stability run.

The best recorded seed-42 run is **`deep_adam_1e4`**:

| Validation metric | Result |
|---|---:|
| Accuracy | 0.8347 |
| Precision (canceled) | 0.7436 |
| Recall (canceled) | 0.8449 |
| F1 (canceled) | 0.7910 |
| Macro F1 | 0.8271 |
| ROC-AUC | 0.9288 |

The Week 10 Logistic Regression validation F1 reference is 0.7281. The recorded Week 12 improvement is approximately 0.0630 absolute F1. These are validation results, not test-set results.

### Reproduction

From the repository root, install dependencies and prepare the NN data:

```bash
pip install -r requirements.txt
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
```

Run the selected configuration with a fixed seed:

```bash
PYTHONHASHSEED=42 python -m src.train --config experiments/week12/deep_adam_1e4/config.json --tag deep_adam_1e4_repro --seed 42
```

`configs/week12_deep.json` is the learning-rate 1e-3 run, not the selected 1e-4 run. Once Ahmed finalizes `configs/week12_tuned.json` to the selected configuration, that file may be used instead. The selected run configuration and result are recorded under `experiments/week12/`. Use the validation split for model selection. Do not load or evaluate the test split during Week 12 model development.

### Status and limitations

The metrics above are transcribed from the supplied experiment results and selection report. Independent same-seed reproduction and Nadine's complete evaluation/error-analysis outputs remain pending in the supplied handoff. Nadine's current evaluator writes `evaluation/week12/<model>/metrics.csv`, not the task-specified `experiments/week12/evaluation/<tag>/metrics.json`, so the README numbers still need reconciliation with the final evaluation artifact. This section is a draft for Tech Lead review; update it only after the final artifacts have been verified and approved.
