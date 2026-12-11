# Week 12 Progress Log

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Owner:** Sama Islam Mohamed H — Documentation & Reproducibility QA Engineer  
**Branch:** `week12/sama-docs`  
**Basis of this log:** repository snapshot and supplied Nadine handoff inspected for this documentation pass. The archive does not include commit timestamps or dated daily updates; therefore, Day 1–4 entries below are reconstructed from available artifacts, not presented as contemporaneous time-stamped updates.

## Day 1 — Data preparation (Judy)

**Status: Implementation artifacts present; runtime acceptance not independently verified.**

- `src/data_nn.py` is present and reuses the Week 10 data functions.
- `experiments/week12/data/data_manifest.json` is present.
- Manifest records the expected split sizes: 83,573 train, 17,908 validation, and 17,909 test rows; 869 transformed features; `float32` features.
- Training-only class weights in the manifest: class 0 = `0.7941785769`, class 1 = `1.3498239493`.
- The archive does not contain the generated `.npy` arrays or `preprocessor.joblib`, nor the raw CSV. Consequently, the data-generation command and checksum verification could not be rerun from this snapshot.

**Blocker:** provide the raw dataset and generated artifacts (or rerun Judy's command) to complete independent verification.

## Day 2 — Model architecture (Ahmed)

**Status: Source and configuration artifacts present; live smoke test not run in this environment.**

- `src/models.py` defines shallow, deep, and tuned builders and compilation support for Adam, SGD, and SGD with momentum.
- Shallow and deep configurations are present.
- Parameter-count records in the experiment folders show 27,873 parameters for the shallow model and 122,625 for the deep model.
- The tuned configuration remains marked `placeholder`, with `selected_run: null`; it has not been finalized to the winning experiment in the supplied repository snapshot.
- TensorFlow is not installed in the current audit environment, so builders could not be imported and smoke-tested here.

## Day 3 — Experiments and selection (Sara)

**Status: Experiment records present.**

- `experiments/week12/results.csv` contains 12 recorded runs, including the seed-123 stability run.
- `experiments/week12/selection.md` selects `deep_adam_1e4` using validation canceled-class F1, with ROC-AUC as tie-break.
- Winning recorded validation metrics: F1 = `0.7910226551`, ROC-AUC = `0.9287607117`, accuracy = `0.8346549028`.
- Seed-123 stability record: F1 = `0.7857044674`, ROC-AUC = `0.9278595590`.
- Run metadata records TensorFlow `2.19.1`, NumPy `2.1.3`, seeds, and a manifest hash.
- The independent same-seed rerun required by Sama's audit was not completed because the NN arrays are absent and TensorFlow is unavailable in this environment.

## Day 4 — Evaluation and consolidated reporting (Nadine / Sama)

**Status: Nadine handoff code and checkpoints supplied separately; evaluation acceptance remains pending.**

- The separate `Nadine_Evaluation_GitHub_Patch.zip` contains `src/evaluate.py`, `src/inference.py`, and three Keras checkpoints.
- Its handoff README reports `deep_adam_1e4` validation F1 = 79.10%, accuracy = 83.47%, and ROC-AUC = 92.88%, and explicitly labels these as handoff-reported rather than recalculated by that contribution.
- The patch does not contain generated evaluation output files or `notebooks/02_week12_evaluation.ipynb` / `report/week12_evaluation.md`.
- The main repository archive also lacks the validation arrays needed to run the evaluator. Nadine's complete evaluation and error-analysis acceptance criteria are therefore not verified.
- Sama's reproducibility and consolidated reports are drafted from the supplied artifacts. The README section is supplied as a separate draft and must be reviewed by the Tech Lead before insertion.

## Current blockers and next actions

1. Judy: provide `data/raw/hotel_bookings.csv` and regenerate/retain `X_train.npy`, `y_train.npy`, `X_validation.npy`, `y_validation.npy`, `X_test.npy`, `y_test.npy`, and `preprocessor.joblib`; then rerun checksum and shape checks.
2. Ahmed: update `configs/week12_tuned.json` from placeholder to the selected `deep_adam_1e4` configuration after confirming the final architecture/configuration mapping.
3. Sara: rerun one selected configuration with the same seed and compare the complete metrics row; document any F1 difference greater than 0.01.
4. Nadine: integrate the supplied evaluator/checkpoints as appropriate, generate the validation evaluation outputs, notebook, comparison and error analysis, and the written evaluation report.
5. Tech Lead: review the evidence, approve the README draft, and sign off before merge to `main`.

**Test-set policy:** this documentation does not use test-set results. The training runner source loads train and validation arrays only. Judy's data-preparation pipeline creates a test split as required, but the test split must remain sealed for all Week 12 model selection and evaluation.
