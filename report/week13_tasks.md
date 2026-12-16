# Week 13 — Results Freeze, Final Evaluation, Demo, and Report

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 – Neural Networks, Alamein International University
**Prepared by:** Yousif Emad Hassan — Tech Lead
**Status:** Task distribution for the team (work not started yet)

---

## 0) Scope and fixed rules

Week 13 covers Milestone 4 ("Results frozen", end of Week 13) and prepares the Week 14 final submission. By the end of the week the team must have:

- closed the remaining tuning and ablation gaps from Week 12,
- frozen the final model using validation data only,
- run the final configuration with 3 seeds and reported mean ± std,
- evaluated the final model and the two baselines on the sealed test set (once),
- inspected at least 20 misclassified test samples with failure categories and one proposed fix,
- shipped the inference entry point and a live demo with inference time and model size,
- drafted the technical report PDF and the presentation slides.

These rules are non-negotiable for every member:

1. The **test set stays sealed** until the final model is frozen. After that, only Nadine opens it, exactly once, for the final model and the two baselines. No tuning, model selection, or threshold choice from test results.
2. Model selection still uses **validation F1 for the canceled class (`is_canceled = 1`)**, with ROC-AUC as tie-break — the same rule as Week 12.
3. Splits are unchanged: Week 10 stratified 70/15/15, `random_state=42` → 83,573 / 17,908 / 17,909 rows, 869 transformed features. Do not re-split.
4. **Do not modify** `src/data.py`, `src/baselines.py`, `experiments/baseline_results.csv`, `experiments/baseline_details.json`, `experiments/baseline_report.md`, `notebooks/01_eda.ipynb`, or any existing Week 12 result rows. The experiment log is append-only.
5. Do not commit generated artifacts: `data/raw/`, `experiments/week12/data/*.npy`, `*.joblib`, `models/`, `evaluation/`.
6. Every run has a fixed seed and is recorded in the experiment log with validation metrics.
7. Each member works on their own branch from their own GitHub account and opens a PR to `week13`. Shared files (`README.md`, `requirements.txt`, `.gitignore`) change only after Tech Lead approval.
8. Every number in the report must come from an executed run and match the repository.

Reference state at the start of Week 13:

- Selected model: `deep_adam_1e4` — validation F1 0.791023, ROC-AUC 0.928761, accuracy 0.834655, macro F1 0.8271; confusion matrix TN 9,343 / FP 1,932 / FN 1,029 / TP 5,604.
- Seed-123 stability run (`best_seed123`): validation F1 0.7857, ROC-AUC 0.9279.
- Week 10 baselines (validation): Dummy accuracy 0.6296, F1 0.0000; Logistic Regression (balanced) accuracy 0.7911, F1 0.7281, macro F1 0.7792, ROC-AUC 0.8814.
- Existing code: `src/data_nn.py`, `src/models.py`, `src/train.py`, `src/run_grid.py`, `src/evaluate.py` (validation only), `src/inference.py`, `notebooks/02_week12_evaluation.ipynb`, `report/week12_evaluation.md`.
- Existing runs: 12 rows in `experiments/week12/results.csv`.

---

## 1) Task distribution at a glance

| Member | Role | Branch | Main deliverable |
|---|---|---|---|
| Judy Mohammed | Data Engineer | `week13/judy-data` | Class-weight imbalance ablation, data download/verification check |
| Ahmed Walid | Model Architect | `week13/ahmed-arch` | GradientTape manual step, per-layer hand parameter counts and shapes, corrected early-stopping ablation |
| Sara Saeed | Experimentation Engineer | `week13/sara-tuning` | Remaining tuning runs (LR ×3, batch ×3), learning-curve plots, experiment log completion |
| Yousif Emad Hassan | Tech Lead | `week13/final-seeds` | Final model frozen, 3-seed run and mean ± std table, final results table, merges, sign-off |
| Nadine Mohamed | Evaluation & Deployment Engineer | `week13/nadine-eval` | Test-set evaluation (once), ≥20 sample error analysis, `src/predict.py`, demo app, inference time and model size |
| Sama Islam Mohamed H | Documentation & Reproducibility QA | `week13/sama-report` | Final report PDF, slides, final README, progress log, reproducibility check |

Merge order: **Judy → Ahmed → Sara → Yousif → Nadine → Sama**. Each PR targets `week13`. Yousif merges `week13` into `main` at the end of the week and tags `v1.0` at the Week 14 submission.

---

## 2) Judy Mohammed — Data Engineer

**Goal:** close the imbalance-handling evidence gap and confirm the data pipeline is reproducible from a clean checkout.

### Tasks

1. **Class-weight ablation** (with vs without class weights), using the final deep architecture and seed 42:
   - Add an optional config key `use_class_weights` (default `true`) to the deep config and coordinate with Sara for the small `src/train.py` change so existing runs behave exactly as before.
   - Run the final configuration twice with everything identical except class weights: with weights (existing `deep_adam_1e4` row) and without weights (new tag, e.g. `week13_deep_no_class_weights`).
   - Record the run in the experiment log and report the effect on per-class recall and precision (the canceled class is the one that should drop without weights).
2. **Data download check:**
   - Make sure `data/README.md` contains the exact download instructions/link and the expected file name `data/raw/hotel_bookings.csv` (do not commit the raw file).
   - Verify `python -m src.data_nn --data data/raw/hotel_bookings.csv --output <temporary dir>` reproduces the shapes, checksums, and class weights recorded in `experiments/week12/data/data_manifest.json` (compare, do not overwrite the existing manifest).
   - Write a short note of the verification output for Sama's report.

### Files

- Owns: new config(s) for the ablation, `data/README.md`, `report/week13_data_note.md` (short)
- Coordinates with: Sara on the `src/train.py` config flag
- Must not touch: `src/data.py`, `src/baselines.py`, Week 10 baseline files, existing `experiments/week12/results.csv` rows

### Acceptance criteria

- New no-class-weights run exists in the experiment log with the same config as `deep_adam_1e4` except class weights off.
- Per-class precision/recall compared side by side, with a short interpretation (why the weights matter for the canceled class).
- Data regeneration check output recorded; nothing overwritten or committed from generated files.

**Blocking:** no (runs in parallel with Sara/Ahmed).
**Target:** Days 1–2.

---

## 3) Ahmed Walid — Model Architect

**Goal:** supply the missing technical-depth evidence for the defense and the methodology section.

### Tasks

1. **Manual training step with `tf.GradientTape`:**
   - Add `src/gradient_tape_demo.py` (or an equivalent small script) that loads the training arrays from `experiments/week12/data/`, builds the final deep architecture, and performs a manual forward pass, loss, `GradientTape` gradients, and optimizer update steps on a small number of training batches.
   - Print/record the training loss before and after the steps and show that it decreases; save a small loss curve to `report/figures/` (or `experiments/week13/`).
   - Document the exact command in the PR and in the script docstring.
2. **Per-layer architecture, output shapes, and hand parameter counts:**
   - For shallow, deep, and tuned models, write a table with every layer: output shape, parameter formula, hand-calculated count, and the value shown by `model.summary()`.
   - Remember BatchNorm parameters (2 × units, 448 non-trainable total for the deep model). Totals must match 27,873 (shallow) and 122,625 (deep/tuned).
   - Save as `report/architecture_details.md` (with a small reproducible check command) for Sama to embed in the final report.
3. **Corrected early-stopping ablation:**
   - The Week 12 run `deep_no_earlystop` equals `deep_adam_1e3` because `ModelCheckpoint` always keeps the minimum-validation-loss weights. Redesign one clean ablation that isolates early stopping (for example, compare best-checkpoint weights vs final-epoch weights with early stopping disabled), record the run(s), and report the honest result.
   - If a code change in `src/train.py` is needed, coordinate with Sara so existing Week 12 runs are unaffected.

### Files

- Owns: `src/gradient_tape_demo.py`, `report/architecture_details.md`, `report/figures/` for GradientTape plot, new ablation configs
- Coordinates with: Sara on `src/train.py` changes
- Must not touch: existing Week 12 results rows, `src/models.py` architecture logic without Tech Lead approval

### Acceptance criteria

- GradientTape script runs from the project root and the loss decreases (output saved in PR).
- Layer-by-layer table matches `model.summary()` for all three models, with formulas shown.
- One clean early-stopping ablation recorded in the experiment log and explained honestly.

**Blocking:** no (runs in parallel with Sara/Judy).
**Target:** Days 1–2.

---

## 4) Sara Saeed — Experimentation Engineer

**Goal:** complete the tuning coverage required by the specification and produce the learning-curve evidence.

### Tasks

1. **Close the tuning matrix gaps** (one factor at a time from the fixed reference `deep_adam_1e3`):
   - Learning rate: 3 values for Adam (currently 1e-3 and 1e-4; add a third, e.g. 1e-5 or 5e-4, justified from the curves).
   - Batch size: 3 values (currently 256 and 64; add 128 with the reference learning rate).
   - Optimizer: already 3 values (Adam, SGD, SGD + momentum).
   - Architecture factor: already covered by shallow vs deep (state it explicitly in the report).
   - Use new config files/tags (e.g. `configs/week13_*.json`, tags `week13_*`), append rows to the experiment log; do not edit existing rows.
2. **Experiment log fields:** make sure each new run records author and date alongside the existing hyperparameters, seed, duration, and parameters (add columns or a sidecar index if changing the CSV header breaks existing rows — coordinate with Yousif).
3. **Learning-curve plots:**
   - Plot training/validation loss and validation F1 curves for the important runs (final config seeds, shallow vs deep, key ablations).
   - Save plots to `report/figures/` and write 3–5 sentences identifying overfitting/underfitting and why.
4. **Final-config recommendation:** after the new runs, confirm the winning validation configuration (or report if a new run beats `deep_adam_1e4`); send Yousif the exact config for the 3-seed final run.

### Files

- Owns: `configs/week13_*.json`, new run folders under `experiments/week12/<tag>/`, `report/week13_tuning.md`, `report/figures/` curves
- Coordinates with: Judy/Ahmed on the small `src/train.py` flags, Yousif on the final config
- Must not touch: existing Week 12 result rows, `configs/week12_tuned.json` without Ahmed/Yousif approval

### Acceptance criteria

- Tuning coverage: LR ×3, batch size ×3, optimizers ×3, one architecture factor — all in the log with validation metrics.
- At least 4 ablations documented (dropout, L2, early stopping, class weights).
- Curves saved and interpreted; final config recommendation sent to Yousif before Day 3.

**Blocking:** yes — Yousif's 3-seed run starts after this.
**Target:** Days 1–2.

---

## 5) Yousif Emad Hassan — Tech Lead

**Goal:** freeze the final model, own the final results table, and integrate everything into `main`.

### Tasks

1. **Integration branch:** create and maintain `week13` from `main`; review and merge PRs in order: Judy → Ahmed → Sara → you → Nadine → Sama.
2. **Freeze the final model:** after Sara's recommendation, confirm the final configuration on validation only and record the decision (keep `deep_adam_1e4` unless a new run wins on validation).
3. **3-seed final run:**
   - The final configuration already has seed 42 (`deep_adam_1e4`) and seed 123 (`best_seed123`). Run at least one more seed (e.g. 2024) with the same config and tag `week13_final_seed2024`; re-check that seeds 42 and 123 use the exact final config.
   - Compute mean ± standard deviation across the 3 seeds for validation F1, ROC-AUC, and accuracy; write `experiments/week13/seeds_summary.csv` with per-seed rows plus mean and std.
   - Record the seed runs (append-only) in the experiment log.
4. **Final results table:** update the README final results table (validation 3-seed mean ± std + test results from Nadine + baselines) and approve Sama's README edits.
5. **Sign-off:** confirm test-set evaluation was run once on the frozen checkpoint, review the final report PDF and slides, merge `week13` into `main`, and tag `v1.0` at the Week 14 submission.

### Files

- Owns: `experiments/week13/seeds_summary.csv`, README final results table (after Sama's draft), `week13` → `main` merge, tag `v1.0`
- Must not touch: Week 12 verified results

### Acceptance criteria

- 3 seeds of the final configuration recorded with mean ± std.
- `week13` merged into `main` with all PRs reviewed; tag `v1.0` created before submission.
- README final results table matches the repository numbers exactly.

**Blocking:** yes — Nadine's test evaluation starts after the final model is frozen.
**Target:** Day 3.

---

## 6) Nadine Mohamed — Evaluation & Deployment Engineer

**Goal:** run the single sealed test-set evaluation, deliver the sample-level error analysis, and ship the inference entry point and live demo.

### Tasks

1. **Test-set evaluation (once, after Yousif freezes the final model):**
   - Keep `src/evaluate.py` validation-only and untouched; add `src/evaluate_test.py` that loads `X_test.npy` / `y_test.npy` and the frozen final checkpoint (`models/week12/deep_adam_1e4.keras`).
   - Evaluate the final model **and both Week 10 baselines** (Dummy most_frequent, Logistic Regression balanced — refit with the exact same code/settings from `src/baselines.py` on the train split, then score the test split).
   - Metrics for each: accuracy, confusion matrix, per-class precision/recall/F1, macro-F1, ROC curve + AUC. Save outputs under `evaluation/test/` (gitignored) and commit the summary in `report/week13_test_evaluation.md` + plots in `report/figures/`.
   - Do not use test results to change the model, threshold, or configuration.
2. **Sample-level error analysis:**
   - Inspect at least 20 misclassified or worst-predicted test samples (e.g. highest-confidence false positives and false negatives) with their predicted probabilities.
   - Group them into failure categories (e.g. short lead time, No Deposit, Direct bookings, unusual patterns), show concrete examples, and explain why the model failed.
   - Identify the most common confusion and propose one concrete fix; if tested, test it on the validation split only.
3. **Inference entry point and demo:**
   - Provide `src/predict.py` as the single entry point (CLI wrapper around `src/inference.py` or a function) that takes a raw CSV row, applies the saved preprocessor, and returns prediction + confidence.
   - Build the live demo in `app/` (Streamlit or Gradio, or a clean CLI if unavailable) on top of it; it must run on unseen input and demonstrate a failure case.
   - Measure and report **inference time per sample** and **model size on disk** (e.g. median over 100 predictions excluding startup).
4. **Final results notebook:** add an executed `notebooks/02_results.ipynb` (or extend the evaluation notebook) with the test comparison, confusion matrix, ROC, error-analysis examples, and demo notes.

### Files

- Owns: `src/evaluate_test.py`, `src/predict.py`, `app/`, `notebooks/02_results.ipynb`, `report/week13_test_evaluation.md`, `report/figures/` test plots
- Read-only: `src/evaluate.py`, `src/inference.py`, `src/data_nn.py`
- Must not touch: Week 12 result rows, `src/train.py`, `src/models.py`

### Acceptance criteria

- Test evaluation executed once on the frozen checkpoint; final model + both baselines reported with the full metric set and plots.
- ≥20 misclassified samples with probabilities, failure categories, common confusion, and one proposed fix.
- `python -m src.predict` works on a raw sample and returns prediction + confidence with clear instructions in README.
- Demo app runs on unseen input and shows a failure case; inference time and model size reported.

**Blocking:** yes — starts after Yousif's 3-seed freeze.
**Target:** Days 3–4.

---

## 7) Sama Islam Mohamed H — Documentation & Reproducibility QA

**Goal:** deliver the technical report and slides, keep the repository documentation final and reproducible.

### Tasks

1. **Technical report PDF (8–10 pages, IEEE conference format or equivalent), placed in `report/`:**
   - Sections: Abstract; Introduction and problem statement; Dataset and EDA; Methodology (preprocessing, baselines, architectures with hand parameter counts, justifications); Experiments (setup, hyperparameter studies, ablations); Results, test-set evaluation, and error analysis; Deployment (inference pipeline, demo, inference time, model size); Limitations, ethical considerations, and future work; Team contributions table; References.
   - Collect each member's short section draft for their work package; verify every number against the repository; number and discuss all figures and tables.
   - Include the contribution table (member, work package, files, experiments run) and the AI-assistant disclosure note required by the course rules.
2. **Presentation slides (10 minutes, every member speaks), placed in `report/`:** problem, data, approach, key experiments, results (validation + test), failures found in error analysis, demo + failure case, lessons learned.
3. **Final README:**
   - Final results table (validation 3-seed mean ± std, test metrics for final model + baselines), exact install/train/evaluate/demo commands, updated project structure (`app/`, `src/predict.py`, report PDF/slides).
   - Check `requirements.txt` uses pinned versions and README commands work from a clean checkout.
4. **Progress and reproducibility:**
   - Write `report/week13_progress.md` (status per member, outputs, blockers).
   - Verify one command reproduces the final model's test metrics; record the command, exit status, and observed output in `report/week13_reproducibility.md` (or extend the existing audit).
   - Confirm no generated artifacts or raw data are committed.

### Files

- Owns: final report PDF, slides, `README.md` (with Tech Lead approval), `requirements.txt` (pinned), `report/week13_progress.md`, `report/week13_reproducibility.md`
- Must not touch: verified Week 12 reports/results

### Acceptance criteria

- Report PDF within 8–10 pages with all required sections, numbered figures/tables, contribution table, and AI-tool disclosure.
- Slides ready; every member has a speaking part.
- README final results table and commands verified.
- Reproducibility check recorded with real command output.

**Blocking:** no to start (draft early), yes for final text — waits for Nadine's results.
**Target:** Days 2–5.

---

## 8) Definition of Done (Week 13 / Milestone 4)

- [ ] Tuning coverage complete: LR ×3, batch size ×3, optimizers ×3, one architecture factor.
- [ ] At least 4 ablations documented, including a clean early-stopping ablation and class-weight ablation.
- [ ] GradientTape manual training step exists and shows the loss decreasing.
- [ ] Per-layer output shapes and hand parameter counts match `model.summary()` for all models.
- [ ] Final model frozen on validation; 3-seed mean ± std recorded.
- [ ] Test-set evaluation run once: final model + both baselines with full metrics, confusion matrix, and ROC.
- [ ] ≥20 misclassified test samples analyzed with probabilities, failure categories, common confusion, and one proposed fix.
- [ ] `python -m src.predict` and the demo app work on unseen input (including a failure case); inference time and model size reported.
- [ ] Report PDF + slides in `report/`, README final, reproducibility commands recorded.
- [ ] No generated artifacts or raw data committed; each member's commits are on their own GitHub account.
- [ ] `week13` merged into `main`; tag `v1.0` at submission.

---

## 9) Suggested timeline

| Day | Members | Work |
|---|---|---|
| Day 1 | Sara, Ahmed, Judy, Nadine | Sara adds remaining tuning runs; Ahmed starts GradientTape + parameter tables; Judy runs class-weight ablation; Nadine builds `src/predict.py`, demo app, and `src/evaluate_test.py` (do not run test yet) |
| Day 2 | All (validation only) | Finish runs and merge PRs (Judy → Ahmed → Sara); curves and tuning report; final configuration frozen |
| Day 3 | Yousif, Nadine, Sama | Yousif runs the third seed and writes `seeds_summary.csv`; Nadine runs the single test evaluation; Sama starts report and slides |
| Day 4 | Nadine, Sama | Nadine completes sample error analysis, demo run, inference time/model size; Sama compiles report and README |
| Day 5 | Yousif + all | Review, merge `week13` → `main`, final checks, sign-off; tag `v1.0` at Week 14 submission |

---

## 10) Risks and reminders

| Risk | Mitigation |
|---|---|
| Test set used for tuning or threshold choice | Only Nadine opens it, once, after Yousif freezes the model; record the run in the report |
| Week 12 results or logic changed | Append-only log; do not edit existing rows or shared Week 10/12 code |
| Missing member commits | Each member commits on their own branch from their own account |
| Generated files committed | Check `.gitignore` before every PR; report only metrics/plots/notebooks |
| Demo fails on unseen input | Test with a real raw row before the Canvas recording and keep one failure example ready |
