# Nadine — Evaluation & Deployment (Week 10)

This contribution evaluates the three supplied Week 12 checkpoints and provides a reusable inference interface for new booking records.

## Evaluation protocol

- **Evaluation split:** validation only (`X_validation.npy`, `y_validation.npy`).
- **Positive class:** `is_canceled = 1`.
- **Decision threshold:** 0.50 by default.
- **Model-selection metric:** positive-class F1-score.
- Reports: Accuracy, Precision, Recall, positive-class F1, Macro F1, ROC-AUC, confusion matrix, ROC curve, and row-level validation predictions.
- The test split is never loaded by the evaluation script.

The repository's preprocessing pipeline fits its transformer on training data and applies it to validation data. Do not fit a new scaler/encoder on validation or incoming records.

## Files to add to the repository

Copy:
- `src/evaluate.py`
- `src/inference.py`
- the three `.keras` files from `models/week12/` (if the team has not already committed them)

## 1. Install dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

## 2. Download / place the original dataset

Place the Kaggle file at:

```text
data/raw/hotel_bookings.csv
```

The file name must be `hotel_bookings.csv`.

## 3. Generate the NN-ready arrays and fitted preprocessor

Run once from the repository root:

```bash
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
```

This creates the train, validation and test arrays and the fitted `preprocessor.joblib`. Evaluation uses only the validation arrays. The test arrays are not read.

## 4. Place the models

Expected paths:

```text
models/week12/shallow_adam_1e3.keras
models/week12/deep_adam_1e3.keras
models/week12/deep_adam_1e4.keras
```

## 5. Run evaluation

```bash
python -m src.evaluate
```

Optional custom paths / threshold:

```bash
python -m src.evaluate --data-dir experiments/week12/data --models-dir models/week12 --output-dir evaluation/week12 --threshold 0.5
```

## 6. Evaluation outputs

```text
evaluation/week12/
├── model_comparison.csv
├── evaluation_summary.json
├── shallow_adam_1e3/
│   ├── metrics.csv
│   ├── validation_predictions.csv
│   ├── classification_report.json
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── deep_adam_1e3/
│   └── ...
└── deep_adam_1e4/
    └── ...
```

`model_comparison.csv` sorts the three models by validation F1-score. Each confusion matrix uses rows=true labels and columns=predicted labels:

```text
                 Predicted 0   Predicted 1
Actual 0             TN            FP
Actual 1             FN            TP
```

ROC-AUC is computed from predicted probabilities, not thresholded labels.

## 7. Use the selected model for new bookings

Create a DataFrame containing the original feature columns used by the training pipeline (without `is_canceled` and the excluded leakage columns). Example:

```python
import pandas as pd
from src.inference import HotelCancellationPredictor

new_bookings = pd.DataFrame([
    {
        # Add every input feature expected by the fitted preprocessor.
        # Use values in the same raw format as the original dataset.
    }
])

predictor = HotelCancellationPredictor()
predictions = predictor.predict(new_bookings)
print(predictions)
```

The inference class reuses the saved fitted preprocessor, preserves feature order, checks missing/extra columns, and returns a cancellation probability plus a 0/1 label. It does not train or refit anything.

## Metric definitions

For the canceled class (`is_canceled = 1`):

- Accuracy = `(TP + TN) / (TP + TN + FP + FN)`
- Precision = `TP / (TP + FP)`
- Recall = `TP / (TP + FN)`
- F1 = `2 * Precision * Recall / (Precision + Recall)`
- ROC-AUC measures ranking/separation across thresholds using probabilities.

## Reported result from the Week 12 experiment handoff

The experiment owner reported the following for `deep_adam_1e4`:

- F1: 79.10%
- Accuracy: 83.47%
- ROC-AUC: 92.88%

These are handoff-reported validation results, not numbers recalculated by this contribution. Run `python -m src.evaluate` to produce the complete side-by-side validation report for all three supplied checkpoints.
