# Hotel Booking Cancellation Prediction Using Neural Networks

**Course:** AIE231 – Neural Networks  
**University:** Alamein International University (AIU)  
**Faculty:** Faculty of Computer Science & Engineering

---

## 1. Project Overview

This project develops and evaluates neural-network models to predict whether a hotel reservation will be canceled before the guest arrives. Accurate cancellation predictions can help hotels improve inventory planning, reduce revenue loss, and make more informed operational decisions.

The project uses the [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand/data) and frames the task as a binary-classification problem.

### Project Objectives

- Analyze hotel booking data and identify patterns related to cancellations.
- Build a reliable data preprocessing pipeline.
- Prevent data leakage during data preparation and model evaluation.
- Establish machine learning baseline models.
- Develop and compare neural-network architectures in the later project stages.
- Evaluate model performance using appropriate classification metrics.

---

## 2. Problem Statement

Hotel cancellations create uncertainty in room availability, staffing, and revenue management. The goal is to build a model that estimates the likelihood that a booking will be canceled using reservation, guest, and booking-history information available before the booking outcome is known.

The target variable is `is_canceled`:

| Value | Meaning |
|---|---|
| `0` | The booking was not canceled. |
| `1` | The booking was canceled. |

This is a binary-classification task. The model's predictions can support targeted retention actions and more reliable room-demand planning.

### Business Impact

Accurate cancellation prediction can help hotels:

- Improve room inventory management.
- Make better booking and operational decisions.
- Identify bookings with a higher cancellation risk.
- Improve revenue planning and resource allocation.

Two types of prediction errors are important:

- **False Negative:** An actually canceled booking is predicted as not canceled. This may prevent the hotel from anticipating a cancellation.
- **False Positive:** A booking that is not canceled is incorrectly predicted as canceled. This may lead to unnecessary retention actions.

Both error types should be considered when evaluating the model.

---

## 3. Dataset Description

**Dataset Name:** Hotel Booking Demand

**Source:** Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand/data

The dataset contains hotel-booking records for resort and city hotels. It combines numerical and categorical information about guests, reservation timing, stay characteristics, market segments, and previous cancellations.

### 3.1 Dataset Information

| Property | Description |
|---|---|
| Number of records | 119,390 |
| Total columns | 32 |
| Target variable | `is_canceled` |
| Problem type | Binary classification |
| Data types | Numerical and categorical |
| Hotel types | Resort hotel and city hotel |

### 3.2 Dataset Eligibility

The dataset satisfies the project's numerical size requirements:

- It contains 119,390 records, exceeding the minimum requirement of 10,000 records.
- It contains 32 columns, including the target variable, providing more than 10 potential input features.
- It represents a real-world hotel booking classification problem.
- It includes both numerical and categorical features.

The dataset's license and permitted academic usage should be checked on the original Kaggle dataset page before making any licensing claims.

### 3.3 Target Distribution

The target variable is `is_canceled`.

| Class | Number of Records | Percentage |
|---|---:|---:|
| Not Canceled (0) | 75,166 | 62.96% |
| Canceled (1) | 44,224 | 37.04% |
| **Total** | **119,390** | **100%** |

The target distribution indicates a moderate class imbalance. Therefore, accuracy alone is not sufficient to evaluate model performance.

### 3.4 Data Leakage Consideration

To ensure predictions use only information available before the booking outcome, the following columns are excluded from modeling:

- `reservation_status`
- `reservation_status_date`

Both fields reveal information about the final reservation outcome and would cause target leakage.

The implemented preprocessing pipeline also excludes additional conservative lifecycle or conditional fields for a booking-creation prediction setting. These exclusions are described in Section 6.

### 3.5 Dataset Challenges

- Class imbalance between canceled and non-canceled bookings.
- Missing values in selected guest and agent/company fields.
- Mixed numerical and categorical features.
- Categorical values with many unique levels.
- Different numerical feature scales.
- Potential leakage from outcome-related columns.

---

## 4. Project Objectives

1. Understand and analyze the Hotel Booking Demand dataset.
2. Perform exploratory data analysis (EDA).
3. Clean and preprocess numerical and categorical features.
4. Exclude leakage-prone reservation-status fields.
5. Build simple baseline classification models.
6. Develop and compare neural-network architectures using TensorFlow/Keras.
7. Experiment with optimizers, regularization, and hyperparameters.
8. Evaluate models with metrics appropriate for cancellation prediction.
9. Analyze incorrect predictions and model limitations.
10. Deliver a reproducible inference pipeline for new booking records.

---

## 5. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing and baseline models |
| TensorFlow / Keras | Neural-network development |
| Git & GitHub | Version control and collaboration |

---

## 6. Methodology

### Stage 1: Exploratory Data Analysis

- Inspect dataset structure, data types, and missing values.
- Analyze the distribution of `is_canceled`.
- Examine booking patterns by hotel type, lead time, market segment, deposit type, and customer history.
- Identify outliers and high-cardinality categorical features.
- Investigate correlations and cancellation rates across categorical features.

### Stage 2: Data Preprocessing

- Remove `reservation_status` and `reservation_status_date` before modeling.
- Handle missing values and inconsistent categories.
- Encode categorical features and scale numerical features.
- Split data into training, validation, and test sets.
- Build preprocessing steps that are fitted only on the training data.

### Stage 3: Baseline Models

Neural-network models will be compared with simple baselines:

- Majority-class classifier.
- Logistic regression.

### Stage 4: Neural-Network Development

At least three neural-network models will be developed:

1. Shallow multi-layer perceptron (MLP).
2. Deeper MLP with regularization.
3. Best-performing MLP after hyperparameter tuning.

### Stage 5: Model Experimentation

- Compare SGD, SGD with momentum, and Adam optimizers.
- Experiment with learning rates, batch sizes, and architectures.
- Apply dropout, early stopping, and other regularization techniques.
- Conduct ablation studies to measure the contribution of key components.

### Stage 6: Model Evaluation

Evaluate all models on the same held-out test set and analyze common error patterns.

### Stage 7: Inference and Deployment

Create a prediction pipeline that accepts a new booking record and returns a cancellation prediction and probability.

---

## 7. Evaluation Metrics

Since cancellation and non-cancellation classes may be imbalanced, accuracy alone is insufficient.

### Primary Evaluation Metric

**F1-score for the canceled class (`is_canceled = 1`).**

F1-score balances precision and recall, helping assess how effectively the model identifies bookings that are likely to be canceled.

The formula is:

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

### Additional Evaluation Metrics

- Accuracy
- Precision
- Recall
- Macro F1-score
- ROC-AUC
- Confusion matrix

These metrics provide a broader view of model performance, including the model's ability to identify canceled bookings and its overall classification behavior.

---

## 8. Week 10: EDA, Preprocessing, and Baselines

**Status: Completed**

The hotel EDA is available in `notebooks/01_eda.ipynb` and includes data-quality checks, class-balance analysis, distributions, IQR outlier flags, correlations, cancellation-rate comparisons, and a feature-availability audit.

### 8.1 Data Quality Findings

The EDA identified the following missing values:

| Feature | Missing Values |
|---|---:|
| company | 112,593 |
| agent | 16,340 |
| country | 488 |
| children | 4 |

The remaining inspected columns did not show missing values in the notebook's reported missing-value analysis.

### 8.2 Duplicate Records

The dataset contains **31,994 exact duplicate rows**.

These records were retained during the current analysis because the dataset does not provide a unique booking identifier that would allow us to distinguish legitimate identical bookings from accidental duplicate records.

This decision is documented and should be reconsidered if additional booking identifiers or source information become available.

### 8.3 EDA Analysis and Findings

The EDA notebook includes:

- Target distribution analysis.
- Numerical feature distributions.
- IQR-based outlier investigation.
- Correlation analysis.
- Categorical cancellation-rate comparisons.
- High-cardinality feature investigation.
- Missing-value and duplicate-record analysis.
- Feature-availability and leakage investigation.

These analyses informed the preprocessing and feature-selection decisions used in the baseline pipeline.

### 8.4 Leakage-Free Preprocessing

`src/data.py` implements the reusable data workflow:

- Separates `is_canceled` from model features.
- Always excludes `reservation_status` and `reservation_status_date`.
- Conservatively excludes `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, and `total_of_special_requests` for a booking-creation prediction setting.
- Imputes numerical features with the training-set median, then standardizes them.
- Imputes categorical features with `__MISSING__` and one-hot encodes them with unknown-category protection.
- Treats `agent` and `company` as categorical identifiers rather than continuous values.
- Creates stratified 70% / 15% / 15% train, validation, and test splits.

### 8.5 Data Splitting

The dataset was divided using stratified splitting:

| Dataset | Percentage | Number of Records |
|---|---:|---:|
| Training | 70% | 83,573 |
| Validation | 15% | 17,908 |
| Testing | 15% | 17,909 |
| **Total** | **100%** | **119,390** |

The cancellation rates were:

| Dataset | Cancellation Rate |
|---|---:|
| Training | 37.0419% |
| Validation | 37.0393% |
| Testing | 37.0428% |

Stratification preserves approximately the same target distribution across the three subsets.

### 8.6 Train-Only Preprocessing and Leakage Prevention

To prevent information leakage:

- The preprocessing pipeline is fitted using training data only.
- Validation data is transformed using the fitted training pipeline.
- Test data is transformed using the same fitted pipeline.
- Validation and test data are not used to fit preprocessing parameters.
- The test set is not used for model selection.

### 8.7 Validation Baselines

Two baseline models were implemented:

**1. Majority Classifier**

`DummyClassifier(strategy="most_frequent")`

This model always predicts the most frequent class and provides a simple reference point.

**2. Logistic Regression**

`LogisticRegression(class_weight="balanced", solver="liblinear")`

The balanced class-weight option helps account for the difference in class frequencies.

Both models were fitted on the training split and evaluated on the same validation split containing 17,908 rows, including 6,633 canceled bookings.

F1-score for `is_canceled = 1` is the primary metric.

### 8.8 Baseline Results

| Model | Accuracy | Precision (Canceled) | Recall (Canceled) | F1 (Canceled) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority Classifier | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.3864 | 0.5000 |
| Logistic Regression | 0.7911 | 0.7030 | 0.7550 | 0.7281 | 0.7792 | 0.8814 |

### 8.9 Confusion Matrices

The confusion matrices use the following layout:

- Rows represent actual classes.
- Columns represent predicted classes.

**Majority Classifier**

| | Predicted Not Canceled | Predicted Canceled |
|---|---:|---:|
| Actual Not Canceled | 11,275 | 0 |
| Actual Canceled | 6,633 | 0 |

**Logistic Regression**

| | Predicted Not Canceled | Predicted Canceled |
|---|---:|---:|
| Actual Not Canceled | 9,159 | 2,116 |
| Actual Canceled | 1,625 | 5,008 |

### 8.10 Baseline Interpretation

The Majority Classifier achieved 62.96% accuracy because it always predicted the majority class.

However, it failed to identify any canceled bookings, resulting in zero precision, recall, and F1-score for the canceled class.

Logistic Regression achieved:

- 79.11% accuracy.
- 70.30% precision for canceled bookings.
- 75.50% recall for canceled bookings.
- 72.81% F1-score for canceled bookings.
- 0.8814 ROC-AUC.

These results demonstrate that Logistic Regression provides a substantially stronger baseline than the majority-class prediction strategy.

It identifies a meaningful proportion of canceled bookings while maintaining a balance between precision and recall.

The test set was kept separate and was not used for baseline selection.

### 8.11 Reproduction

From the project root directory:

1. Download the Kaggle CSV to `data/raw/hotel_bookings.csv` as described in `data/README.md`.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the baseline pipeline:

```bash
python -m src.baselines --data data/raw/hotel_bookings.csv --output-dir experiments
```

4. Open the EDA notebook:

```bash
jupyter notebook
```

Then open `notebooks/01_eda.ipynb` and execute its cells.

The commands assume that the dependencies are installed and the dataset is available at the expected path.

---

## 9. Week 12: Neural-Network Development and Experimentation

**Status: Neural-network development, experimentation, validation evaluation, and error analysis completed. Test-set evaluation remains open for the final stage.**

### 9.1 NN-Ready Data

`src/data_nn.py` converts the Week 10 preprocessing pipeline into dense `float32` arrays and a serialized preprocessor:

| Split | Rows | Features |
|---|---:|---:|
| Training | 83,573 | 869 |
| Validation | 17,908 | 869 |
| Testing | 17,909 | 869 |

Train-only class weights are 0.794179 for class 0 and 1.349824 for class 1. `data_manifest.json` records shapes, dtypes, class rates, checksums, and library versions.

### 9.2 Architectures

`src/models.py` implements three MLPs:

| Model | Hidden layers | Parameters |
|---|---|---:|
| Shallow | 32 | 27,873 |
| Deep | 128-64-32 with dropout, L2, and BatchNormalization | 122,625 (448 non-trainable) |
| Tuned | Final configuration of the selected run | 122,625 |

### 9.3 Experiments

`src/train.py` and `src/run_grid.py` run the fixed matrix of 11 seed-42 configurations plus a seed-123 stability check. Early stopping, best-validation checkpointing, and CSV logging are enabled for every run; class weights come from the training split.

| Run | Validation F1 (canceled) | Validation ROC-AUC |
|---|---:|---:|
| `deep_adam_1e4` (selected) | **0.7910** | **0.9288** |
| `deep_momentum_1e2` | 0.7871 | 0.9275 |
| `deep_no_l2` | 0.7872 | 0.9266 |
| `deep_batch64` | 0.7845 | 0.9259 |
| `deep_dropout05` | 0.7842 | 0.9247 |
| `deep_no_dropout` | 0.7834 | 0.9238 |
| `deep_adam_1e3` | 0.7782 | 0.9246 |
| `shallow_adam_1e3` | 0.7730 | 0.9169 |
| `shallow_momentum_1e2` | 0.7654 | 0.9148 |
| `shallow_sgd_1e2` | 0.7557 | 0.9050 |

Model selection uses validation F1 with ROC-AUC as tie-break (`experiments/week12/selection.md`). The test split was not used for training or selection.

### 9.4 Selected Model

The selected run is `deep_adam_1e4`:

| Metric | Validation |
|---|---:|
| Accuracy | 0.8347 |
| Precision, canceled | 0.7436 |
| Recall, canceled | 0.8449 |
| F1, canceled | 0.7910 |
| Macro F1 | 0.8271 |
| ROC-AUC | 0.9288 |

Compared with the Week 10 Logistic Regression baseline (F1 0.7281, ROC-AUC 0.8814), the network improves F1 by 0.0630 and ROC-AUC by 0.0474 on the same validation split.

### 9.5 Evaluation and Reproducibility

- `src/evaluate.py` evaluates the three supplied checkpoints on the validation split only and reproduces the stored metrics exactly.
- `notebooks/02_week12_evaluation.ipynb` contains the model comparison, confusion matrix, ROC curve, classification report, and segment error analysis.
- Error analysis by hotel, deposit type, lead-time bins, market segment, and previous cancellations is documented in `report/week12_evaluation.md`.
- The same-seed rerun of `shallow_adam_1e3` reproduces the `results.csv` row exactly.
- Full commands and observed outputs are in `report/week12_reproducibility.md`; the consolidated report is `report/week12_report.md`.
- `src/inference.py` provides a reusable predictor for new booking records.

### 9.6 Reproduction

From the project root, with the dataset at `data/raw/hotel_bookings.csv`:

```bash
pip install -r requirements.txt
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
python -m src.run_grid
```

Training all 12 runs takes several minutes on CPU. To evaluate the checkpoints on the validation split:

```bash
python -m src.evaluate
```

This writes metrics, classification reports, confusion matrices, ROC curves, and the model comparison to `evaluation/week12/` (generated, not committed).

Generated arrays, checkpoints, and evaluation outputs are not committed to the repository.

---

## 10. Team Members and Responsibilities

| No. | Team Member | Role | Main Responsibilities |
|---|---|---|---|
| 1 | Yousif Emad Hassan | Tech Lead + EDA & Baselines | Project coordination, repository management, EDA, and baseline models |
| 2 | Judy Mohammed | Data Engineer | Data cleaning, preprocessing, encoding, and scaling |
| 3 | Ahmed Walid | Model Architect | Neural-network architecture design and implementation |
| 4 | Sara Saeed | Experimentation Engineer | Hyperparameter tuning, optimizer comparison, and ablation studies |
| 5 | Nadine Mohamed | Evaluation & Deployment Engineer | Model evaluation, error analysis, and inference pipeline |
| 6 | Sama Islam Mohamed H | Documentation & Reproducibility QA Engineer | Progress log, reproducibility audit, and consolidated Week 12 report |

All team members are expected to contribute to neural-network experimentation, documentation, and GitHub collaboration.

### Shared Responsibilities

- Commit individual contributions using personal GitHub accounts and feature branches.
- Submit changes through pull requests for review by another team member.
- Understand the complete project pipeline.
- Contribute to the final report and presentation.
- Explain technical decisions during the final discussion.

---

## 11. Project Structure

The active project repository is organized into the following main components:

```text
Hotel-Booking-Cancellation-NN/
├── .gitignore
├── README.md
├── requirements.txt                # Pinned versions (Python 3.12, TF 2.19.1)
│
├── app/
│   ├── demo.py                     # CLI demo with benchmarking & failure case
│   ├── streamlit_app.py            # Interactive live web demo (defense-ready)
│   └── samples/
│       ├── unseen_success.csv
│       └── failure_case.csv
│
├── configs/
│   ├── week12_shallow.json
│   ├── week12_deep.json
│   ├── week12_tuned.json
│   ├── week12_grid.json
│   └── week13_*.json               # LR 5e-4, batch 128, no-class-weights, ES ablation
│
├── data/
│   ├── README.md
│   └── raw/
│       └── hotel_bookings.csv      # Download separately; not committed
│
├── evaluation/                     # Generated outputs; not committed
│
├── experiments/
│   ├── baseline_results.csv
│   ├── baseline_details.json
│   ├── baseline_report.md
│   ├── week12/
│   │   ├── data/data_manifest.json
│   │   ├── results.csv             # Append-only log (17 executed runs)
│   │   ├── selection.md
│   │   └── <run_id>/config.json, history.csv, run_metadata.json
│   ├── week13/
│   │   ├── experiment_index.csv    # Complete 17-run index (date, author, params, train/val loss)
│   │   ├── seeds_summary.csv       # 3-seed validation mean ± sample std
│   │   ├── error_analysis_samples.csv
│   │   └── test_error_segments.json
│   └── week14/
│       └── optimization_benchmark.json  # Measured Keras vs @tf.function vs TFLite benchmark
│
├── tests/
│   └── test_pipeline.py            # Unit tests (leakage, params, artifacts; 7/7 pass)
│
├── models/                         # Generated checkpoints; not committed
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_week12_evaluation.ipynb
│   ├── 02_results.ipynb            # Final test evaluation & error analysis notebook
│   └── legacy/
│       ├── README.md
│       └── bank_marketing_eda.ipynb
│
├── report/
│   ├── AIE231_Final_Technical_Report.pdf   # 8-page IEEE-style final report
│   ├── AIE231_Final_Presentation.pptx      # 12-slide (10-min) team presentation
│   ├── architecture_details.md
│   ├── figures/                    # Learning curves, GradientTape, test & error plots
│   ├── week12_*.md
│   ├── week13_data_note.md
│   ├── week13_tuning.md
│   ├── week13_test_evaluation.md
│   ├── week13_final_report.md
│   ├── week13_progress.md
│   ├── week13_reproducibility.md
│   ├── week13_tasks.md
│   ├── week14_tasks.md
│   ├── week14_progress.md          # Final Week 14 submission & readiness audit
│   ├── week14_defense_guide.md     # 10-min speaking script & full Q&A bank
│   └── week14_optimization_benchmark.md  # Bonus: size & speed optimization results
│
└── src/
    ├── __init__.py
    ├── data.py
    ├── data_nn.py
    ├── models.py
    ├── train.py
    ├── run_grid.py
    ├── gradient_tape_demo.py       # Manual tf.GradientTape training-step check
    ├── evaluate.py                 # Validation-only evaluation
    ├── evaluate_test.py            # Single sealed test-set evaluation
    ├── inference.py                # Reusable predictor with ID normalization
    ├── predict.py                  # Single CLI inference entry point
    └── baselines.py
```

The active project uses `notebooks/01_eda.ipynb`. The prior Bank Marketing EDA is retained only as an archived reference under `notebooks/legacy/`.

The raw dataset is not committed to the repository.

---

## 12. Project Milestones and Progress

The project follows the suggested course timeline.

### Milestone 1 – Topic Settled (End of Week 9)

| Requirement | Status |
|---|---|
| Select a suitable real-world classification problem | Completed |
| Select the dataset | Completed |
| Review dataset size and features | Completed |
| Define the prediction target | Completed |
| Select the primary evaluation metric | Completed |
| Assign team responsibilities | Completed |
| Establish the GitHub repository | Completed |

### Milestone 2 – Baselines Ready (End of Week 10)

| Requirement | Status |
|---|---|
| Exploratory Data Analysis | Completed |
| Data quality investigation | Completed |
| Preprocessing pipeline | Completed |
| Stratified train/validation/test split | Completed |
| Leakage prevention | Completed |
| Majority Classifier baseline | Completed |
| Logistic Regression baseline | Completed |
| Validation evaluation | Completed |
| Baseline comparison and documentation | Completed |

### Milestone 3 – Week 12: Neural-Network Development (End of Week 12)

| Requirement | Status |
|---|---|
| NN-ready arrays, class weights, serialized preprocessor | Completed |
| Three MLP architectures and configurations | Completed |
| Fixed 12-experiment matrix | Completed |
| Validation-based model selection | Completed |
| Independent reproducibility audit | Completed |
| Validation evaluation of supplied checkpoints | Completed |
| Evaluation notebook and written error analysis | Completed |

### Milestone 4 – Week 13: Results Frozen, Final Evaluation, Demo & Report

| Requirement | Status |
|---|---|
| Tuning gaps closed (LR ×3, batch ×3, optimizers ×3, shallow vs deep) | Completed |
| Class-weight ablation & clean data regeneration check | Completed |
| Manual `tf.GradientTape` demo, hand parameter counts & ES ablation | Completed |
| Final model frozen (`deep_adam_1e4`) + 3-seed validation mean ± std | Completed |
| One-time sealed test-set evaluation (final model + both baselines) | Completed |
| 24-sample error analysis + validation-only segment-threshold check | Completed |
| `src/predict.py` CLI, `app/demo.py` live demo, latency & model size | Completed |
| Final technical report PDF (8 pp.), slides (12 slides) & repro audit | Completed |

### Final Results Summary (Threshold 0.5)

#### Three-Seed Validation Stability (`deep_adam_1e4`, n = 17,908)

| Run / Summary | Seed | Val Accuracy | Val F1 (canceled) | Val ROC-AUC | Val Macro F1 |
|---|---:|---:|---:|---:|---:|
| `deep_adam_1e4` (frozen) | 42 | 0.8347 | 0.7910 | 0.9288 | 0.8271 |
| `best_seed123` | 123 | 0.8259 | 0.7857 | 0.9279 | 0.8195 |
| `week13_final_seed2024` | 2024 | 0.8319 | 0.7910 | 0.9279 | 0.8252 |
| **Mean ± Sample Std** | — | **0.8308 ± 0.0045** | **0.7892 ± 0.0031** | **0.9282 ± 0.0005** | **0.8240 ± 0.0039** |

#### Sealed Test-Set Evaluation (Opened Once, n = 17,909)

| Model | Accuracy | Precision (canceled) | Recall (canceled) | F1 (canceled) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **`deep_adam_1e4` (final)** | **0.8366** | **0.7441** | **0.8518** | **0.7943** | **0.8294** | **0.9298** |
| Logistic Regression (balanced) | 0.7850 | 0.6938 | 0.7513 | 0.7214 | 0.7732 | 0.8767 |
| Dummy (most frequent) | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.3863 | 0.5000 |

- **Final test confusion matrix (`deep_adam_1e4`):** TN = 9,332, FP = 1,943, FN = 983, TP = 5,651
- **Model size on disk:** 1.46 MB (1,528,184 bytes)
- **Inference time (single-row CPU, warm):** median 175–188 ms
- **Final deliverables:** [AIE231_Final_Technical_Report.pdf](report/AIE231_Final_Technical_Report.pdf) (8-page IEEE format) & [AIE231_Final_Presentation.pptx](report/AIE231_Final_Presentation.pptx) (12 slides, 10 min)

### Quickstart Commands

```bash
# 1. Install pinned environment (Python 3.12 recommended)
pip install -r requirements.txt

# 2. Place Kaggle CSV at data/raw/hotel_bookings.csv, then build NN arrays
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data

# 3. Verify manual GradientTape training step
python -m src.gradient_tape_demo

# 4. Run validation baselines or train a specific config
python -m src.baselines --data data/raw/hotel_bookings.csv --output-dir experiments
python -m src.train --config configs/week12_tuned.json --tag my_run --seed 42

# 5. Evaluate sealed test set (already executed once for frozen model)
python -m src.evaluate_test

# 6. Run live web demo (Streamlit) for the defense, or CLI fallback
pip install streamlit               # if not already installed
streamlit run app/streamlit_app.py  # interactive unseen samples, failure case & custom form

# CLI inference & benchmark fallback
python -m src.predict --input app/samples/unseen_success.csv
python app/demo.py --input app/samples/failure_case.csv --benchmark 100

# 7. Run unit tests & bonus optimization benchmark (validation only)
python -m unittest discover -s tests -v
python -m src.benchmark_optimization
```

---

## 13. Expected Outcomes

- Develop multiple neural-network models for hotel-booking cancellation prediction.
- Compare neural networks with traditional baseline models.
- Identify effective preprocessing, architecture, and training choices.
- Measure the impact of regularization and optimization techniques.
- Deliver a reproducible pipeline for predicting booking cancellations.

---

## 14. References

1. [Hotel Booking Demand dataset on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand/data)
2. Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49.
3. [TensorFlow Documentation](https://www.tensorflow.org/)
4. [Scikit-learn Documentation](https://scikit-learn.org/)
5. [DummyClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html)
6. [LogisticRegression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

---

## 15. Project Status

**Current Phase:** Week 13 Complete (Milestone 4 – Results Frozen & Final Deliverables Ready)

### Completed Activities

- [x] Project topic, dataset, problem statement, team roles, and GitHub repository established.
- [x] Hotel booking EDA, leakage-aware preprocessing pipeline, and stratified 70/15/15 split completed.
- [x] Majority-class and balanced Logistic Regression baselines implemented and evaluated.
- [x] NN-ready arrays (`869` features), class weights, and serialized preprocessor created and SHA-256 verified.
- [x] Shallow (27,873 params) and deep/tuned (122,625 params; 448 non-trainable) MLPs verified by hand.
- [x] 17-run append-only experiment log (LR ×3, batch ×3, optimizers ×3, dropout, L2, class weights, ES ablation).
- [x] Manual `tf.GradientTape` training step verified with decreasing loss curve.
- [x] Final model frozen (`deep_adam_1e4`) with 3-seed validation mean ± std (`0.7892 ± 0.0031` F1).
- [x] Sealed test-set evaluation executed once (test F1 `0.7943`, ROC-AUC `0.9298`, accuracy `0.8366`).
- [x] 24-sample error analysis, failure categories, and validation-only segment-threshold check documented.
- [x] `src/predict.py` CLI, `app/demo.py` live demo (with failure case), latency & model size reported.
- [x] 8-page IEEE-style PDF report (`report/AIE231_Final_Technical_Report.pdf`) and 12-slide presentation (`report/AIE231_Final_Presentation.pptx`) created.
- [x] Pinned `requirements.txt`, reproducibility audit, and `.gitignore` hygiene check completed.

### Final Submission Step (Week 14)

- [x] Week 14 defense guide (`report/week14_defense_guide.md`), progress audit (`report/week14_progress.md`), unit tests (`tests/test_pipeline.py`), and TFLite/`@tf.function` optimization benchmark (`report/week14_optimization_benchmark.md`) completed and pushed.
- [ ] Team actions outside automation: Judy/Ahmed meaningful commits from own accounts (if needed), timed 10-minute rehearsal, Canvas check, and final submission link (`v1.0`).

---

**Course:** AIE231 – Neural Networks  
**University:** Alamein International University (AIU)  
**Project:** Hotel Booking Cancellation Prediction Using Neural Networks

**Repository:**  
https://github.com/Yousif-jox/Hotel-Booking-Cancellation-NN
