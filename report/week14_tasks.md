# Week 14 — Final Submission, Presentation, and Defense

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 – Neural Networks, Alamein International University
**Prepared by:** Yousif Emad Hassan — Tech Lead
**Status:** Task distribution for the team (preparation; depends on Week 13 completion)

---

## 0) Scope and hard rules

Week 14 is the **final discussion week**. There is no new development work: the whole project is submitted once and examined in the final discussion. Work pushed after that is not graded.

Three deliverables are graded:

1. **GitHub repository** — final commit tagged `v1.0`, clean commit history, working README.
2. **Technical report** — PDF of 8–10 pages in IEEE conference format (or equivalent), excluding references and appendix.
3. **Final presentation and live demo** — 10-minute pitch where every member speaks, a live demo reviewed on Canvas, and 10 minutes of individual defense questions per member.

Hard rules:

1. **Freeze before tagging.** Everything from Week 13 (`report/week13_tasks.md`) must be merged and verified first. After the `v1.0` tag, no code, result, or report changes.
2. The report PDF and the slides must be **inside `report/`** in the tagged commit.
3. Submission is **one link to the repository**; the tag identifies the graded snapshot.
4. The test set was evaluated once on the frozen model; no further tuning or threshold changes from test data.
5. No raw data or generated artifacts in the repository (`data/raw/`, `*.npy`, `*.joblib`, `*.keras`, `evaluation/`).
6. Every number in the report and slides must match the repository and come from an executed run.
7. Every member speaks in the pitch and is examined individually on their own work package and on the whole pipeline.

---

## 1) Deliverables at a glance

| Deliverable | Location | Owner | Status (start of Week 14) |
|---|---|---|---|
| Final repository + tag `v1.0` | GitHub `main` tag | Yousif | Not started (blocked on Week 13) |
| Technical report PDF (8–10 pages) | `report/` | Sama (compilation) + every member (their section) | Not started |
| Presentation slides (10 minutes) | `report/` | Sama (design) + every member (their slides) | Not started |
| Live demo video on Canvas | Canvas + `app/` | Nadine | Not started |
| Final README (results table, commands) | `README.md` | Sama, approved by Yousif | Not started |
| Contribution table + AI disclosure | inside report | Sama | Not started |
| Timed rehearsal | team meeting | all (Yousif runs the timer) | Not started |

---

## 2) Readiness check — current repository state (2026-12-17)

Verified against the repository before starting Week 14:

| Check | Result |
|---|---|
| Week 12 deliverables merged into `main` | Done |
| Week 13 plan committed on `week13` (`3bf53db`) | Done |
| Week 13 work (tuning gaps, GradientTape, parameter tables, class-weight ablation, third seed, test evaluation, sample error analysis, `src/predict.py`, `app/` demo, report/slides) | **Not started** — files do not exist yet |
| Test-set evaluation outputs | Not present (`src/evaluate_test.py` does not exist) |
| Final report PDF / slides in `report/` | Not present (no `.pdf`/`.pptx` tracked) |
| Tag `v1.0` | Not created |
| `week13` merged into `main` | Not yet |

**Conclusion:** Week 14 is currently **blocked on Week 13**. The team must finish the Week 13 checklist first; the Week 14-prep tasks below can start in parallel (slide template, report skeleton, defense preparation).

---

## 3) Per-member tasks

### Yousif Emad Hassan — Tech Lead

**Tasks**

1. **Pre-submission gate:** confirm every Week 13 Definition of Done item is merged into `week13` and that README commands work. Do not tag while any item is missing.
2. **Merge and tag** after sign-off:

   ```bash
   git checkout main
   git pull origin main
   git merge --no-ff week13
   git push origin main
   git tag -a v1.0 -m "AIE231 final submission"
   git push origin v1.0
   ```

3. **Verify the tag content:** the `v1.0` tree contains the report PDF and slides in `report/`, the final README, and no raw data or generated artifacts.
4. **Submit the repository link** and confirm Nadine uploaded the demo video to Canvas.
5. **Presentation part:** opening (problem, dataset, metric) and closing (final results table, conclusion, future work); owns defense questions on integration, final model selection, and the 3-seed results.
6. **Run the timed rehearsal** (10 minutes, stopwatch) and cut anything that overruns.

**Acceptance:** tag `v1.0` on `main` matches the graded snapshot; repository link submitted; rehearsal ≤ 10 minutes with every member speaking.

---

### Judy Mohammed — Data Engineer

**Tasks**

1. **Slides (~1 minute):** dataset, 70/15/15 stratified split (83,573 / 17,908 / 17,909), 869 features, leakage exclusions, class weights, class-weight ablation result.
2. **Verify before submission:** data download instructions in `data/README.md` work; manifest checksums match; no raw data committed.
3. **Defense preparation:** be ready to explain `src/data.py` and `src/data_nn.py`: why the conservative leakage columns are excluded, why stratification, how class weights are computed from the training split only, missing-value and categorical encoding choices.

**Acceptance:** data section in the report and slides matches the repository; can run the data pipeline command during defense if asked.

---

### Ahmed Walid — Model Architect

**Tasks**

1. **Slides (~1.5 minutes):** shallow, deep, and tuned architectures, layer output shapes, hand parameter counts (27,873 / 122,625; 448 non-trainable), Dropout + L2 + BatchNormalization + early stopping choices, GradientTape manual training step.
2. **Verify before submission:** `report/architecture_details.md` numbers match `model.summary()` for all three models; `src/gradient_tape_demo.py` runs and shows the loss decreasing.
3. **Defense preparation:** explain why sigmoid + binary cross-entropy, why 128→64→32, why Dropout 0.3 and L2 1e-4, what BatchNorm does, how each parameter formula is derived, and walk through the GradientTape steps (forward, loss, gradients, update).

**Acceptance:** parameter tables and GradientTape output are inside the report; every count can be reproduced in front of the examiner.

---

### Sara Saeed — Experimentation Engineer

**Tasks**

1. **Slides (~2 minutes):** experiment matrix, learning-rate / batch-size / optimizer tuning, ablations (dropout, L2, early stopping, class weights), learning curves with overfitting/underfitting reading, selection of `deep_adam_1e4` (validation F1 0.7910, ROC-AUC 0.9288).
2. **Verify before submission:** `experiments/week12/results.csv` and `selection.md` are consistent; final 3-seed summary (`experiments/week13/seeds_summary.csv`) is complete; curves saved in `report/figures/`.
3. **Defense preparation:** explain one-factor-at-a-time tuning from a fixed reference, why F1 (canceled) is the primary metric and ROC-AUC the tie-break, what the seed-123 check showed, and the honest caveat about the `deep_no_earlystop` run.

**Acceptance:** every run shown in the slides exists in the experiment log with the same numbers; can explain any row in the tuning table.

---

### Nadine Mohamed — Evaluation & Deployment Engineer

**Tasks**

1. **Slides (~2 minutes):** test-set results for the final model and both baselines (accuracy, confusion matrix, per-class precision/recall/F1, macro-F1, ROC + AUC), sample error analysis categories, most common confusion, proposed fix.
2. **Live demo:** run the app on unseen input and show a **failure case**; record the demo video and **upload it to Canvas**; keep a CLI fallback (`python -m src.predict`) in case the app fails during recording.
3. **Verify before submission:** `src/evaluate_test.py` outputs match `report/week13_test_evaluation.md`; demo runs from the README instructions; inference time per sample and model size on disk are reported.
4. **Defense preparation:** explain the test-set discipline (opened once on the frozen model), why threshold 0.5, how the baselines were refit on train, how the preprocessor is reused in inference, and the error-analysis findings.

**Acceptance:** demo video on Canvas; test numbers in report/slides match the saved outputs; live demo ready to show failure case.

---

### Sama Islam Mohamed H — Documentation & Reproducibility QA

**Tasks**

1. **Technical report PDF (8–10 pages, IEEE conference format)** in `report/`:
   - Sections: Abstract; Introduction and problem statement; Dataset and EDA; Methodology (preprocessing, baselines, architectures with hand parameter counts and justifications); Experiments (setup, hyperparameter studies, ablation studies); Results, test-set evaluation, and error analysis; Deployment (inference pipeline, demo, inference time, model size); Limitations, ethical considerations, and future work; Team contributions table; References.
   - Number and discuss every figure and table; include the contribution table and the AI-assistant disclosure note.
2. **Slides** (10 minutes, every member speaks) in `report/`, matching the presentation plan in Section 4.
3. **Final README:** final results table (validation 3-seed mean ± std + test results + baselines), exact install/train/evaluate/demo commands, updated project structure, pinned `requirements.txt`.
4. **Progress and reproducibility:** write `report/week14_progress.md`, verify that the documented commands reproduce the final test metrics, and confirm no generated files are committed.
5. **Defense preparation:** explain report structure, contribution table, and how every number was verified.

**Acceptance:** PDF within 8–10 pages excluding references and appendix; slides ready; README verified; report numbers match the repository.

---

## 4) Presentation plan (10 minutes, every member speaks)

| Time | Content | Speaker |
|---|---|---|
| 0:00–1:00 | Problem statement, dataset, target, primary metric | Yousif |
| 1:00–2:00 | Data, splits, leakage exclusions, class weights | Judy |
| 2:00–3:30 | Architecture (A/B/C), regularization, GradientTape | Ahmed |
| 3:30–5:30 | Experiments, tuning, ablations, model selection | Sara |
| 5:30–7:30 | Final results: validation 3-seed mean ± std, test results vs baselines, error analysis | Nadine |
| 7:30–8:30 | Live demo and failure case | Nadine |
| 8:30–9:30 | Limitations, ethics, lessons learned, future work | Sama |
| 9:30–10:00 | Conclusion and final results summary | Yousif |

The pitch is 10 minutes and every member speaks. The live demo video is reviewed on Canvas; keep the live demo short in the pitch. Rehearse with a timer at least twice.

---

## 5) Key numbers to know for the defense

| Item | Value |
|---|---|
| Dataset rows / canceled rate | 119,390 / 37.04% |
| Split (train / validation / test) | 83,573 / 17,908 / 17,909 (70/15/15, `random_state=42`) |
| Transformed features | 869 |
| Class weights (train only) | 0.79418 (class 0), 1.34982 (class 1) |
| Parameters | Shallow 27,873; Deep 122,625 (448 non-trainable) |
| Dummy baseline (validation) | Accuracy 0.6296, F1 0.0000 |
| Logistic Regression baseline (validation) | Accuracy 0.7911, F1 0.7281, macro F1 0.7792, ROC-AUC 0.8814 |
| Selected model `deep_adam_1e4` (validation) | Accuracy 0.8347, Precision 0.7436, Recall 0.8449, F1 0.7910, Macro F1 0.8271, ROC-AUC 0.9288 |
| Selected model confusion matrix | TN 9,343 / FP 1,932 / FN 1,029 / TP 5,604 |
| Seed-123 stability check | F1 0.7857, ROC-AUC 0.9279 |
| 3-seed mean ± std + test metrics | From Week 13 outputs (`seeds_summary.csv`, `report/week13_test_evaluation.md`) |

---

## 6) Defense question bank (per member)

- **All members:** walk through the full pipeline from raw CSV to prediction; where can leakage happen and how was it prevented; what is the primary metric and why; what are the model's weakest segments and why.
- **Judy:** why these leakage columns; why stratified split; why class weights from train only; how missing values and categorical features are handled.
- **Ahmed:** derive the parameter count of any layer by hand; why sigmoid + BCE; why BatchNorm helps; explain one manual GradientTape step.
- **Sara:** why one factor at a time; why Adam 1e-4 won; what an ablation isolates; how to read a learning curve; what the seed-123 run tells us.
- **Nadine:** how the test set was kept sealed; how baselines were evaluated on test; why threshold 0.5; what the failure categories are; how inference preprocesses a raw row; how inference time and model size were measured.
- **Sama:** report structure; contribution table; how reproducibility was verified; where AI tools were used.
- **Yousif:** final model selection decision; 3-seed result; repository structure and integration; limitations and future work.

---

## 7) Submission checklist (hard gate)

- [ ] All Week 13 Definition of Done items completed and merged into `week13`.
- [ ] `week13` merged into `main` (merge commit).
- [ ] Report PDF (8–10 pages, IEEE format) inside `report/`, all sections, numbered figures/tables, contribution table, AI disclosure.
- [ ] Presentation slides inside `report/`.
- [ ] Live demo video uploaded to Canvas (unseen input + failure case).
- [ ] README final results table and exact commands work from a clean checkout.
- [ ] `requirements.txt` pinned.
- [ ] No raw data or generated artifacts committed.
- [ ] Tag `v1.0` pushed on the final `main` commit.
- [ ] Timed rehearsal ≤ 10 minutes, every member speaks.
- [ ] Repository link submitted.

---

## 8) Suggested Week 14 timeline

| Day | Members | Work |
|---|---|---|
| Day 1 | All | Close and merge remaining Week 13 items; freeze final numbers |
| Day 2 | Nadine, Sama | Record demo video and upload to Canvas; collect section drafts and figures |
| Day 3 | Sama, all | Report PDF draft and slides; each member writes and checks their slides |
| Day 4 | All | Timed rehearsal; fix gaps; defense question practice per member |
| Day 5 | Yousif, Sama | Final checks, merge `week13` → `main`, tag `v1.0`, submit repository link |

---

## 9) Risks and reminders

| Risk | Mitigation |
|---|---|
| Week 13 work unfinished | Do not tag `v1.0` until the Week 13 checklist is complete; Week 14 deliverables need real test results |
| Numbers in report/slides do not match the repository | Cross-check every table against the saved outputs before tagging |
| Demo fails during recording | Keep the CLI fallback (`python -m src.predict`) and a pre-tested failure case |
| Pitch runs over 10 minutes | Timed rehearsal with a stopwatch; move extra details to backup slides |
| Member cannot explain their part in the defense | Each member rehearses their own section and the whole pipeline |
