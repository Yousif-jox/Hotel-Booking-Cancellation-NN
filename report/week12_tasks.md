# Week 12 — Neural Network Development & Experimentation

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 – Neural Networks, Alamein International University
**Prepared by:** Yousif Emad Hassan — Tech Lead
**Status:** Task distribution for the team (work not started yet)

---

## 0) Scope and fixed rules

Week 12 covers Stage 4 (Neural-Network Development) and Stage 5 (Model Experimentation) from the project plan:

- Shallow MLP.
- Deeper MLP with regularization.
- Best MLP after tuning.
- Optimizer / learning-rate / batch-size / architecture experiments.
- Dropout, early stopping, L2, and ablation studies.

These rules are non-negotiable for every member:

1. Use the exact Week 10 splits from `src/data.py`: 70/15/15, `random_state=42`. No re-splitting.
2. The **test set stays sealed**. Every decision in Week 12 is made on the **validation set only**.
3. Primary metric: **F1 for the canceled class (`is_canceled = 1`)**. Tie-break: ROC-AUC.
4. Keep the leakage policy unchanged: `reservation_status` and `reservation_status_date` are excluded, plus the conservative booking-time exclusions already in `LEAKAGE_COLUMNS`.
5. Class weights must be computed from the training split only.
6. Every run must have a fixed seed and a recorded result.
7. **Do not modify:** `src/data.py`, `src/baselines.py`, `experiments/baseline_results.csv`, `experiments/baseline_details.json`, `experiments/baseline_report.md`, `notebooks/01_eda.ipynb`.
8. Shared files — `README.md`, `requirements.txt`, `.gitignore` — are edited only by their assigned owner and only after the Tech Lead approves.

Reference values from the verified Week 10 run:

- Train / validation / test rows: 83,573 / 17,908 / 17,909.
- Transformed feature count: 869.
- Expected train class weights: approximately `{0: 0.794, 1: 1.350}` (must be recomputed, not copied).
- Week 10 Logistic Regression validation F1 (canceled): 0.7281, ROC-AUC: 0.8814. This is the number the neural networks must beat on the same validation split.

---

## 1) Task distribution at a glance

| Member | Role | Branch | Main deliverable |
|---|---|---|---|
| Judy Mohammed | Data Engineer | `week12/judy-data` | NN-ready arrays, class weights, serialized preprocessor, data manifest |
| Ahmed Walid | Model Architect | `week12/ahmed-models` | `src/models.py` + three model configs |
| Sara Saeed | Experimentation Engineer | `week12/sara-experiments` | `src/train.py`, experiment matrix, `results.csv`, best-model selection |
| Nadine Mohamed | Evaluation & Deployment Engineer | `week12/nadine-evaluation` | `src/evaluate.py`, evaluation notebook, comparison and error analysis |
| Sama Islam Mohamed H (24100563) | Documentation & Reproducibility QA Engineer | `week12/sama-docs` | Progress log, independent reproducibility audit, consolidated Week 12 report |
| Yousif Emad Hassan | Tech Lead (leader only) | — | Review, approval, merging, sign-off. No coding task. |

Merge order: **Judy → Ahmed → Sara → Nadine → Sama**. Each PR goes into the integration branch `week12`, and Yousif merges `week12` into `main` after sign-off.

---

## 2) Judy Mohammed — Data Engineer

**Goal:** convert the Week 10 preprocessing output into neural-network-ready artifacts, with a serialized preprocessor that can be reused for inference later.

### Tasks

1. Create `src/data_nn.py` with `prepare_nn_data(csv_path, output_dir)`:
   - Reuse `load_hotel_bookings`, `separate_features_target`, `create_stratified_splits`, `build_preprocessor` from `src/data.py` — do not duplicate the logic.
   - Fit the preprocessor on `X_train` only.
   - Transform train / validation / test into dense `float32` arrays.
   - Assert there is no NaN and no Inf in any array.
   - Save to `experiments/week12/data/`:
     - `X_train.npy`, `y_train.npy`
     - `X_validation.npy`, `y_validation.npy`
     - `X_test.npy`, `y_test.npy`
     - `preprocessor.joblib`
   - Compute class weights from `y_train` only using `sklearn.utils.class_weight.compute_class_weight("balanced", ...)`; store as a JSON dict.
   - Write `data_manifest.json` containing: array shapes, dtypes, feature count, class counts and rates per split, class weights, excluded columns, scikit-learn version, and a SHA-256 checksum for each saved file.

2. CLI entry point:

   ```bash
   python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
   ```

3. Add `tensorflow>=2.16,<2.20` to `requirements.txt` (verify it installs on Python 3.12 first).

4. Add ignore rules for generated artifacts to `.gitignore`:
   - `experiments/week12/data/*.npy`
   - `experiments/week12/data/*.joblib`
   - `models/week12/`

### Files

- Owns: `src/data_nn.py`, `experiments/week12/data/data_manifest.json`, `requirements.txt`, `.gitignore`
- Read-only: `src/data.py`
- Must not touch: `src/baselines.py`, `notebooks/`

### Acceptance criteria

- Shapes are exactly `(83573, 869)`, `(17908, 869)`, `(17909, 869)` with `float32` dtype.
- No NaN / Inf.
- `data_manifest.json` contains every field listed above.
- Class weights computed from train only and match a documented recomputation.
- `preprocessor.joblib` loads and produces the same 869 columns.
- The command runs from the project root without path edits.
- PR description includes the command output (shapes + class weights).

**Blocking:** yes — Ahmed and Sara cannot finish until the arrays exist.
**Target:** Day 1.

---

## 3) Ahmed Walid — Model Architect

**Goal:** implement the three required neural-network architectures and their configuration files.

### Tasks

1. Create `src/models.py`:
   - `build_shallow_mlp(input_dim)` — one hidden layer: `Dense(32, relu)` → `Dense(1, sigmoid)`.
   - `build_deep_mlp(input_dim, dropout, l2, use_batchnorm)` — three hidden layers: `128 → 64 → 32`, with Dropout, L2 regularization, and optional BatchNormalization.
   - `build_tuned_mlp(input_dim, config)` — the final architecture selected after Sara's experiments.
   - `compile_model(model, optimizer, learning_rate)` — supports `sgd`, `sgd` + momentum 0.9, and `adam`; binary cross-entropy loss; metrics: AUC, Precision, Recall.
   - `count_parameters(model)` — prints the real parameter count.

2. Create configuration files:
   - `configs/week12_shallow.json`
   - `configs/week12_deep.json`
   - `configs/week12_tuned.json` (filled after Sara selects the best run)

   Every config must include: `input_dim`, layer sizes, `dropout`, `l2`, `use_batchnorm`, `optimizer`, `learning_rate`, `batch_size`, `epochs`, and `early_stopping` settings.

3. Do **not** implement data loading (Judy's job), the training loop (Sara's job), or evaluation (Nadine's job).

### Files

- Owns: `src/models.py`, `configs/week12_shallow.json`, `configs/week12_deep.json`, `configs/week12_tuned.json`

### Acceptance criteria

- All three builders work with `input_dim=869`.
- `compile_model` runs with all three optimizers.
- Parameter counts are printed and recorded in the PR.
- JSON configs are valid and complete.
- No dataset paths or data loading inside `src/models.py`.

**Depends on:** the `input_dim = 869` contract (already known from Week 10, so work can start on Day 1).
**Target:** Day 2.

---

## 4) Sara Saeed — Experimentation Engineer

**Goal:** build the training runner, execute the experiment matrix, and select the best model on validation.

### Tasks

1. Create `src/train.py`:

   ```bash
   python -m src.train --config configs/week12_deep.json --tag deep_adam_1e3 --seed 42
   ```

   - Load arrays and manifest from `experiments/week12/data/`.
   - Set all seeds: `tf.keras.utils.set_random_seed(seed)`, NumPy, and Python hash seed.
   - Build `tf.data` pipelines: shuffle + batch + prefetch for train; batch + prefetch only for validation.
   - Apply class weights from the manifest.
   - Callbacks: `EarlyStopping(monitor="val_loss", patience=..., restore_best_weights=True)`, `ModelCheckpoint(..., save_best_only=True)`, `CSVLogger`.
   - Evaluate on validation only after training and write one row to `experiments/week12/results.csv`.

2. Minimum experiment matrix (12 runs). Keep everything else fixed while varying one factor:

| # | Architecture | Optimizer | LR | Batch | Dropout | L2 | Early stop | Purpose |
|---|---|---|---|---|---|---|---|---|
| 1 | Shallow | Adam | 1e-3 | 256 | 0 | 0 | Yes | Baseline NN |
| 2 | Shallow | SGD | 1e-2 | 256 | 0 | 0 | Yes | Optimizer comparison |
| 3 | Shallow | SGD + momentum 0.9 | 1e-2 | 256 | 0 | 0 | Yes | Momentum effect |
| 4 | Deep | Adam | 1e-3 | 256 | 0.3 | 1e-4 | Yes | Main candidate |
| 5 | Deep | Adam | 1e-4 | 256 | 0.3 | 1e-4 | Yes | Learning-rate effect |
| 6 | Deep | SGD + momentum 0.9 | 1e-2 | 256 | 0.3 | 1e-4 | Yes | Optimizer comparison |
| 7 | Deep | Adam | 1e-3 | 64 | 0.3 | 1e-4 | Yes | Batch-size effect |
| 8 | Deep | Adam | 1e-3 | 256 | 0 | 1e-4 | Yes | Dropout ablation |
| 9 | Deep | Adam | 1e-3 | 256 | 0.5 | 1e-4 | Yes | Dropout strength |
| 10 | Deep | Adam | 1e-3 | 256 | 0.3 | 0 | Yes | L2 ablation |
| 11 | Deep | Adam | 1e-3 | 256 | 0.3 | 1e-4 | No | Early-stopping ablation (fixed epochs) |
| 12 | Best config | Best | Best | Best | Best | Best | Yes | Seed 123 stability check |

3. Write `configs/week12_grid.json` describing these runs.

4. Select the best model by validation `f1_canceled`, tie-break `roc_auc`. Document the decision with numbers in `experiments/week12/selection.md`.

5. Record in `results.csv`: `run_id, architecture, optimizer, learning_rate, batch_size, dropout, l2, early_stopping, epochs_trained, best_val_loss, val_accuracy, val_precision_canceled, val_recall_canceled, val_f1_canceled, val_macro_f1, val_roc_auc, true_negatives, false_positives, false_negatives, true_positives, duration_seconds, seed`.

### Files

- Owns: `src/train.py`, `configs/week12_grid.json`, `experiments/week12/results.csv`, `experiments/week12/selection.md`, `experiments/week12/<tag>/history.csv`
- Generated and ignored: `models/week12/*.keras`

### Acceptance criteria

- Any run can be reproduced with the same seed and config.
- `results.csv` is complete for all executed runs.
- The test set is never loaded.
- `selection.md` states the winning run and its validation metrics.
- PR lists the exact commands used.

**Depends on:** Judy's arrays and Ahmed's models.
**Target:** Day 3.

---

## 5) Nadine Mohamed — Evaluation & Deployment Engineer

**Goal:** evaluate the Week 12 models on the validation set, compare them with the Week 10 baselines, and document common error patterns.

### Tasks

1. Create `src/evaluate.py`:

   ```bash
   python -m src.evaluate --run-dir experiments/week12/<tag> --split validation
   ```

   - Load `preprocessor.joblib` and the saved `.keras` model.
   - Compute the same metric definitions used in Week 10: accuracy, precision (canceled), recall (canceled), F1 (canceled), macro F1, ROC-AUC, and the confusion matrix.
   - Write `experiments/week12/evaluation/<tag>/metrics.json`, `classification_report.json`, `confusion_matrix.png`, `roc_curve.png`.

2. Create and execute `notebooks/02_week12_evaluation.ipynb`:
   - Comparison table: Dummy, Logistic Regression (from `experiments/baseline_results.csv`), Shallow MLP, Deep MLP, Tuned MLP.
   - Confusion matrices and ROC curves.
   - Error analysis: false positives vs false negatives by `hotel`, `deposit_type`, `lead_time` bins, `market_segment`, and `previous_cancellations`.
   - Written findings affecting preprocessing or future model choices.

3. Write `report/week12_evaluation.md` with the actual numbers, written conclusions, and limitations.

### Files

- Owns: `src/evaluate.py`, `notebooks/02_week12_evaluation.ipynb`, `experiments/week12/evaluation/**`, `report/week12_evaluation.md`, `report/figures/week12/**`

### Acceptance criteria

- Every number comes from an actual execution.
- The notebook runs end-to-end with no errors.
- The comparison includes both Week 10 baselines.
- All seven metrics and confusion matrices are present.
- The test set is not touched.

**Depends on:** Sara's best checkpoint and Judy's manifest.
**Target:** Day 4.

---

## 6) Sama Islam Mohamed H (24100563) — Documentation & Reproducibility QA Engineer

**Goal:** keep Week 12 documented and independently reproducible, without changing anyone's code or results.

### Tasks

1. `report/week12_progress.md` — daily status log for Day 1–4: what each member finished, runs completed, blockers, and decisions. Updated every day, not written at the end.

2. `report/week12_reproducibility.md` — independent verification after each merge into `week12`:
   - Run Judy's command and confirm the manifest shapes and checksums match.
   - Smoke-test Ahmed's three builders with `input_dim=869` and record the parameter counts.
   - Re-run one Sara config with the same seed and compare its `results.csv` row; record any difference and flag it to the Lead if F1 (canceled) differs by more than 0.01.
   - Run Nadine's evaluation on the selected run and compare with `metrics.json`.
   - Record the exact command, exit status, and observed output for every check.

3. After Nadine delivers the evaluation: draft the README Week 12 section (status, best model, validation metrics, reproduction commands) in a separate PR for the Lead's approval.

4. Compile `report/week12_report.md` — the consolidated Week 12 report for the supervisor, combining Sara's `selection.md`, Nadine's evaluation, and the reproducibility results. She compiles and verifies; she does not re-author the analysis.

### Files

- Owns: `report/week12_progress.md`, `report/week12_reproducibility.md`, `report/week12_report.md`, README Week 12 section (draft, Lead approval)
- Read-only: everything else

### Acceptance criteria

- Progress log reflects every day of Week 12 with real status.
- Reproducibility report contains exact commands and real outputs, not summaries.
- Any mismatch is reported honestly, not hidden.
- README draft numbers match `experiments/week12/results.csv` and `experiments/week12/evaluation/*/metrics.json`.
- No code changes and no edits to other members' deliverables.

**Depends on:** each member's merge (audits run after merges); final report after Nadine.
**Target:** progress log daily; reproducibility audit Day 2–4; consolidated report Day 4.

---

## 7) Yousif Emad Hassan — Tech Lead (leader only)

No coding deliverable. Responsibilities:

1. **Kickoff:** create the `week12` integration branch, create the five member branches, and post this document to the team.
2. **Review every PR** against this checklist:
   - No changes to Week 10 files or logic.
   - No test-set access.
   - Validation-only model selection.
   - Seeds present; commands reproduced.
   - Leakage policy preserved.
   - Results are real execution output, not hand-written.
3. **Merge order:** Judy → Ahmed → Sara → Nadine → Sama into `week12`.
4. **Sign-off:** verify the Definition of Done below, then merge `week12` into `main`.
5. **Supervisor report:** review Sama's consolidated `report/week12_report.md` and send it.

He does not write code, does not run experiments, and does not edit member deliverables.

---

## 8) File ownership map

| Path | Owner | Action |
|---|---|---|
| `src/data_nn.py` | Judy | create |
| `experiments/week12/data/data_manifest.json` | Judy | create |
| `requirements.txt` | Judy | edit (TF dependency), Lead approval |
| `.gitignore` | Judy | edit (generated artifacts), Lead approval |
| `src/models.py` | Ahmed | create |
| `configs/week12_shallow.json` | Ahmed | create |
| `configs/week12_deep.json` | Ahmed | create |
| `configs/week12_tuned.json` | Ahmed | create (Day 3) |
| `src/train.py` | Sara | create |
| `configs/week12_grid.json` | Sara | create |
| `experiments/week12/results.csv` | Sara | create |
| `experiments/week12/selection.md` | Sara | create |
| `experiments/week12/<tag>/history.csv` | Sara | create |
| `models/week12/*.keras` | Sara | generated, git-ignored |
| `src/evaluate.py` | Nadine | create |
| `notebooks/02_week12_evaluation.ipynb` | Nadine | create |
| `experiments/week12/evaluation/**` | Nadine | create |
| `report/week12_evaluation.md` | Nadine | create |
| `report/figures/week12/**` | Nadine | create |
| `report/week12_progress.md` | Sama | create |
| `report/week12_reproducibility.md` | Sama | create |
| `report/week12_report.md` | Sama | create |
| `README.md` (Week 12 section) | Sama | draft, Lead approval |
| `src/data.py`, `src/baselines.py`, `experiments/baseline_*`, `notebooks/01_eda.ipynb` | — | **read-only for everyone** |

---

## 9) Definition of Done (Week 12)

- [ ] Arrays and manifest produced and verified (Judy).
- [ ] Three architectures implemented and compiling (Ahmed).
- [ ] All 12 experiment runs executed and logged (Sara).
- [ ] Best model selected on validation only, documented (Sara).
- [ ] Evaluation metrics and comparison with baselines produced (Nadine).
- [ ] Error analysis written (Nadine).
- [ ] Progress log and independent reproducibility audit complete (Sama).
- [ ] Consolidated `report/week12_report.md` ready for the supervisor (Sama).
- [ ] No test-set usage anywhere.
- [ ] All commands reproduce from the project root.
- [ ] PRs reviewed and merged by the Tech Lead.

---

## 10) Risks and mitigations

| Risk | Mitigation |
|---|---|
| Memory pressure from 869 dense features | `float32` arrays, `tf.data` batching, do not keep duplicate copies in memory |
| TensorFlow install issues on Python 3.12 | Judy verifies installation before adding the pin |
| Long experiment runtime | Run on GPU if available; early stopping; start with the 12-run matrix only |
| Class imbalance | Class weights from train; monitor F1 (canceled), not accuracy |
| Overfitting | Dropout, L2, early stopping, ablations 8–11 |
| Documentation lagging behind the actual work | Sama updates the progress log daily; README and final report use only verified numbers |
| Members changing shared Week 10 files | Ownership map + Lead review |

---

## 11) Message to send to the team

> Team, Week 12 is Neural Network Development + Experimentation. Test set stays sealed; everything is evaluated on validation only. Branches are `week12/judy-data`, `week12/ahmed-models`, `week12/sara-experiments`, `week12/nadine-evaluation`, `week12/sama-docs`. Judy delivers the arrays first (Day 1), then Ahmed's models and Sara's runner, then Sara runs the 12 experiments, then Nadine evaluates, and Sama audits reproducibility and compiles the weekly report. Do not touch `src/data.py`, `src/baselines.py`, the baseline result files, or `notebooks/01_eda.ipynb`. Full details and acceptance criteria are in `report/week12_tasks.md`. PRs go to `week12` and I will review and merge.
