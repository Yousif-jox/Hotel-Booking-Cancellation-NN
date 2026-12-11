# Week 12 Progress Log

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Owner:** Sama Islam Mohamed H — Documentation & Reproducibility QA Engineer
**Integration branch:** `week12`

This log records what each member finished, the runs that were executed, blockers, and decisions. Entries are based on the merged pull requests and the reproducibility audit performed on 2026-12-11; they were not written as contemporaneous daily notes.

## Day 1 — Data preparation (Judy)

**Status: Completed and verified.**

- `src/data_nn.py` reuses the Week 10 functions from `src/data.py`; preprocessing is fitted on the training split only and serialized to `preprocessor.joblib`.
- `experiments/week12/data/data_manifest.json` records 83,573 / 17,908 / 17,909 rows, 869 features, `float32`, class weights 0.794179 / 1.349824, checksums, and library versions.
- Merged in PR #6.
- Verified in the audit: regenerated arrays match the manifest shapes and checksums, contain no NaN or Inf, and the class weights match a recomputation from `y_train`.

**Blocker resolved:** raw data and generated arrays were not available to the documentation owner; the audit was executed in the lead's environment on 2026-12-11.

## Day 2 — Model architecture (Ahmed)

**Status: Completed and verified.**

- `src/models.py` provides shallow, deep, and tuned MLP builders plus compilation for Adam, SGD, and SGD with momentum.
- `configs/week12_shallow.json`, `week12_deep.json`, and `week12_tuned.json` are present.
- Merged in PR #4.
- Verified in the audit: shallow builds with 27,873 parameters; deep builds with 122,625 (448 non-trainable); all three compile with `input_dim = 869`.

**Decision:** `configs/week12_tuned.json` was finalized to the selected run `deep_adam_1e4` (learning rate 1e-4); it is no longer a placeholder.

## Day 3 — Experiments and selection (Sara)

**Status: Completed and verified.**

- `src/train.py` and `src/run_grid.py` implement seeded training, class weights, early stopping, checkpointing, and validation-only evaluation.
- `experiments/week12/results.csv` records 12 runs: the 11-run grid at seed 42 plus the seed-123 stability check of the winning configuration.
- `experiments/week12/selection.md` selects `deep_adam_1e4` by validation F1 with ROC-AUC as tie-break.
- Winning validation metrics: F1 0.7910, ROC-AUC 0.9288, accuracy 0.8347. Seed-123 stability: F1 0.7857.
- Merged in PR #8.
- Verified in the audit: rerunning `shallow_adam_1e3` with seed 42 reproduces the stored row exactly (F1 difference 0.0).

**Decision:** selection uses validation data only; the test split stays sealed.

## Day 4 — Evaluation and documentation (Nadine, Sama)

**Status: Completed.**

- Nadine's `evaluate.py` and `inference.py` are integrated into `src/`; the three `.keras` checkpoints were moved out of version control to `models/week12/` (generated artifacts).
- The evaluator reproduces the stored metrics exactly and selects `deep_adam_1e4` with F1 0.7910 and ROC-AUC 0.9288.
- `notebooks/02_week12_evaluation.ipynb` was executed: it contains the model comparison, confusion matrix, ROC curve, classification report, and segment error analysis.
- `report/week12_evaluation.md`, `report/week12_reproducibility.md`, `report/week12_report.md`, and the README Week 12 section are delivered in this pull request.
- Error analysis covers hotel type, deposit type, lead-time bins, market segment, and previous cancellations (see `report/week12_evaluation.md`).

**Decision:** validation metrics are used for comparison only; test-set evaluation remains scheduled for the final stage.
