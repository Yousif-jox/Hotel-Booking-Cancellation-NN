# Hotel Booking Cancellation Prediction Using Neural Networks

**AIE231 - Neural Networks, Alamein International University**  
**Final technical report - Week 13**  
**Date:** 2026-12-18

## Abstract

Hotels lose planning certainty when reservations cancel. This project predicts `is_canceled` for the Hotel Booking Demand dataset using leakage-aware preprocessing, classical baselines, and multilayer perceptrons. The dataset has 119,390 booking records. The final network uses a 128-64-32 architecture with BatchNormalization, dropout 0.3, L2 regularization 1e-4, Adam at 1e-4, batch size 256, and training-set class weights. Across three validation seeds, it achieved F1 0.7892 +/- 0.0031 and ROC-AUC 0.9282 +/- 0.0005 for canceled bookings. After the configuration was frozen, a one-time sealed test evaluation achieved F1 0.7943, ROC-AUC 0.9298, and accuracy 0.8366. The final network outperformed balanced Logistic Regression by 0.0729 test F1.

## 1. Introduction and problem statement

Hotel cancellations affect room inventory, staffing, and expected revenue. The task predicts whether a booking will be canceled before the stay. The target is `is_canceled`, where 1 means canceled and 0 means not canceled. F1 for class 1 is the primary selection metric, with ROC-AUC as a tie-break. Accuracy alone cannot describe how well a model identifies cancellations.

The decision point is booking creation. `reservation_status` and `reservation_status_date` are direct outcome leakage and are excluded. Assigned room type, booking changes, and days in waiting list are excluded because they can become known after booking creation. Parking spaces and special requests are also excluded from the primary model because the data does not prove they were frozen at booking creation.

## 2. Dataset and EDA

The Hotel Booking Demand dataset contains 119,390 rows and 32 columns across city and resort hotels. The cancellation rate is 37.04%: 44,224 canceled and 75,166 not canceled. Missing values occur in `company` (112,593), `agent` (16,340), `country` (488), and `children` (4). The data includes 31,994 exact duplicates. They remain because the dataset has no booking identifier that proves an identical row is an error.

Lead time, deposit type, hotel type, market segment, repeat-guest status, and booking history are informative. `company` and `agent` are categorical identifiers, not ordered numerical quantities. Numerical missing values use training-median imputation. Categorical values use a training-fitted `__MISSING__` category.

**Figure 1.** The final test confusion matrix, `figures/test_confusion_matrix_deep_adam_1e4.png`, summarizes 9,332 true negatives, 1,943 false positives, 983 false negatives, and 5,651 true positives.

## 3. Methodology

### 3.1 Preprocessing and split

The Week 10 pipeline separates features and target, enforces leakage exclusions, one-hot encodes categorical variables, and standardizes numerical variables. All imputation, encoding, and scaling are fitted only on the training split. The fixed stratified split uses random state 42: 83,573 training rows, 17,908 validation rows, and 17,909 test rows. The neural-network matrix has 869 features. Training-set balanced weights are 0.794179 for class 0 and 1.349824 for class 1.

### 3.2 Baselines and architectures

The baselines are `DummyClassifier(strategy="most_frequent")` and balanced Logistic Regression. The shallow MLP has one 32-unit ReLU layer and a sigmoid output, totaling 27,873 parameters. The deep and tuned models use 128, 64, and 32 ReLU units, BatchNormalization, dropout, and a sigmoid output. They total 122,625 parameters: 122,177 trainable plus 448 non-trainable BatchNormalization statistics. `architecture_details.md` records every layer shape and hand calculation.

## 4. Experiments and ablations

All model decisions used validation data only. The tuning matrix covers Adam learning rates 1e-3, 5e-4, and 1e-4; batch sizes 64, 128, and 256; Adam, SGD, and SGD with momentum; shallow versus deep architecture; and dropout, L2, class-weight, and early-stopping ablations.

The frozen configuration is `deep_adam_1e4`: deep 128-64-32 MLP, BatchNormalization, dropout 0.3, L2 1e-4, Adam at 1e-4, batch size 256, class weights enabled, early stopping, and threshold 0.5. A 5e-4 Adam run reached F1 0.7902, below seed 42 at 0.7910. Batch size 128 reached 0.7866. Removing class weights raised accuracy to 0.8453 but reduced canceled-class recall from 0.8449 to 0.7552 and F1 from 0.7910 to 0.7834.

**Figure 2.** `figures/learning_curves_final_seeds.svg` shows loss and reconstructed validation F1 across the three final seeds. **Figure 3.** `figures/learning_curves_key_ablations.svg` compares the reference with no-class-weights and early-stopping ablation histories.

## 5. Results and test evaluation

### 5.1 Validation stability

| Seed | Accuracy | F1 canceled | ROC-AUC | Macro F1 |
|---:|---:|---:|---:|---:|
| 42 | 0.8347 | 0.7910 | 0.9288 | 0.8271 |
| 123 | 0.8259 | 0.7857 | 0.9279 | 0.8195 |
| 2024 | 0.8319 | 0.7910 | 0.9279 | 0.8252 |
| Mean +/- sample std | 0.8308 +/- 0.0045 | 0.7892 +/- 0.0031 | 0.9282 +/- 0.0005 | 0.8240 +/- 0.0039 |

The small seed variation supports the stability of the frozen configuration. Seed 42 remains the final checkpoint selected before test evaluation.

### 5.2 Sealed test comparison

| Model | Accuracy | Precision canceled | Recall canceled | F1 canceled | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Final deep MLP | **0.8366** | **0.7441** | **0.8518** | **0.7943** | **0.8294** | **0.9298** |
| Logistic Regression balanced | 0.7850 | 0.6938 | 0.7513 | 0.7214 | 0.7732 | 0.8767 |
| Dummy most frequent | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.3863 | 0.5000 |

The final network improves test F1 by 0.0729 and ROC-AUC by 0.0531 over Logistic Regression. Test F1 is 0.0033 above the selected validation F1, supporting the validation-based model selection procedure. **Figure 4.** `figures/test_roc_curve_deep_adam_1e4.png` shows the final model ROC curve.

### 5.3 Error analysis

The final model makes 2,926 test errors: 1,943 false positives and 983 false negatives. Online TA accounts for 86.2% of false positives. Direct bookings account for 23.1% of false negatives and have a 72.5% false-negative rate within that segment. Bookings made 0-7 days ahead account for 19.8% of false negatives despite a low 9.4% cancellation rate. The evaluation report inspects 24 individual mistakes: 12 high-confidence false positives and 12 low-probability false negatives.

The proposed improvement is to select a cost-sensitive threshold on validation data only after probability calibration. The test set cannot select that threshold. Segment-level calibration needs careful validation because Direct and complementary segments have small or unusual samples.

## 6. Deployment

`src.predict` accepts raw booking rows and returns a prediction, cancellation probability, and confidence. `app/demo.py` runs a CLI demonstration with unseen samples and a predefined difficult case. Both use the saved final checkpoint and training preprocessor. The demo reports warmed-up single-row inference time and model size, which should be measured on the target hardware.

## 7. Limitations, ethics, and future work

The data represent two hotel types and historical booking behavior. Results may not transfer to another hotel chain, pricing policy, or time period. Agent and company identifiers can encode relationships that change over time. Protected personal attributes are not explicitly modeled, but country and market segment can act as proxies. A deployment should monitor calibration, drift, and segment-level errors, and should support staff rather than automatically deny a reservation or apply unequal treatment.

Future work can evaluate time-aware validation, calibrated probabilities, validation-selected cost thresholds, and categorical models that avoid large one-hot representations. Any revision must preserve the booking-time feature availability policy.

## 8. Team contributions

| Member | Work package | Main evidence |
|---|---|---|
| Yousif Emad Hassan | Tech lead, EDA, baselines, final model freeze | `README.md`, `experiments/week13/seeds_summary.csv` |
| Judy Mohammed | Data pipeline and class-weight study | `report/week13_data_note.md` |
| Ahmed Walid | Architecture, GradientTape, parameter calculations | `src/gradient_tape_demo.py`, `report/architecture_details.md` |
| Sara Saeed | Tuning, ablations, learning curves | `report/week13_tuning.md` |
| Nadine Mohamed | Test evaluation, error analysis, inference, demo | `src/evaluate_test.py`, `src/predict.py`, `app/demo.py` |
| Sama Islam Mohamed H | Documentation and reproducibility QA | `report/week13_progress.md`, `report/week13_reproducibility.md` |

## 9. AI-assistant disclosure

The team used an AI coding assistant to help organize code, produce documentation drafts, and run repository checks under human review. Team members reviewed the experiment protocol, source code, metrics, tables, and final wording. All reported numerical results come from executed repository artifacts, not generated estimates.

## References

1. N. Antonio, A. de Almeida, and L. Nunes, "Hotel booking demand datasets," *Data in Brief*, vol. 22, pp. 41-49, 2019.
2. Kaggle, "Hotel Booking Demand," https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand/data.
3. TensorFlow, "TensorFlow documentation," https://www.tensorflow.org/.
4. scikit-learn, "scikit-learn documentation," https://scikit-learn.org/.
