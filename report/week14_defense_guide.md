# Week 14 — Presentation Script & Individual Defense Guide

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Course:** AIE231 – Neural Networks, Alamein International University (AIU)  
**Slides:** `report/AIE231_Final_Presentation.pptx` (12 slides, 10 minutes total)  
**Report:** `report/AIE231_Final_Technical_Report.pdf` (10 pages, `Segoe UI`)  
**Release:** `v1.0` on `main`

---

## 1. Timed 10-Minute Speaking Plan (Every Member Speaks)

| Slot | Duration | Slide(s) | Speaker | Key Points to Hit |
|---|---:|---|---|---|
| `0:00–1:00` | 1:00 | 1–2 | **Yousif Emad Hassan** | Business problem (unexpected cancellations), 119,390 records, 37.04% imbalance → why accuracy fails (Dummy = 62.96% acc, 0.00 F1), primary metric = **F1 (canceled)** with ROC-AUC tie-break, sealed-test rule. |
| `1:00–2:00` | 1:00 | 3 | **Judy Mohammed** | Stratified 70/15/15 split (`83,573 / 17,908 / 17,909`, `random_state=42`), 869 features, 7 excluded leakage columns, SHA-256 clean regeneration check, class-weight ablation (`0.7910` vs `0.7834` F1; removing weights misses **595 more cancellations**). |
| `2:00–3:30` | 1:30 | 4–5 | **Ahmed Walid** | Shallow (`27,873` params) vs Deep/Tuned (`122,625` total = `122,177` trainable + `448` BatchNorm non-trainable), hand formulas matching `model.summary()`, ReLU / sigmoid+BCE / Dropout 0.3 / L2 `1e-4` / BN / early stopping, manual 4-step `tf.GradientTape` verification curve. |
| `3:30–5:30` | 2:00 | 6–7 | **Sara Saeed** | 17 append-only logged runs, one-factor-at-a-time coverage (LR ×3, batch ×3, optimizers ×3, architecture ×2, 4+ ablations), why `deep_adam_1e4` beat `5e-4` (`0.7902`) and batch `128` (`0.7866`), honest caveat on Week 12 `deep_no_earlystop` vs Week 13 best-ckpt/epoch-100 ablation, reading the learning curves (no severe overfitting; shallow underfits). |
| `5:30–7:30` | 2:00 | 8–9 | **Nadine Mohamed** | 3-seed stability (`0.7892 ± 0.0031` val F1, `0.9282 ± 0.0005` AUC), one-time sealed test results vs Dummy & balanced LogReg (**F1 `0.7943`, AUC `0.9298`, Acc `0.8366`**; `+0.0729` F1 over LogReg), CM (`9,332 TN / 1,943 FP / 983 FN / 5,651 TP`), 24 extreme error samples (Online TA FP, short-lead/Direct FN), honest rejection of segment-threshold fix on validation. |
| `7:30–8:30` | 1:00 | 10 | **Nadine Mohamed** | **Live Demo** (`streamlit run app/streamlit_app.py --server.port 8502` or CLI `python app/demo.py`): show `unseen_success.csv`, show `failure_case.csv` (row `12144` FP `0.9908`, row `16261` FN `0.0007`), explain `agent`/`company` string normalization fix, mention size (`1.46 MB`) and latency. |
| `8:30–9:30` | 1:00 | 11 | **Sama Islam Mohamed H** | Limitations (2 Portuguese hotels 2015–2017, random vs temporal split, creation-time boundary), ethics (proxy bias in `country`/`segment`, human-in-the-loop only), pinned reproducibility, AI disclosure, future work (temporal split, calibration, entity embeddings, LightGBM). |
| `9:30–10:00` | 0:30 | 12 | **Yousif Emad Hassan** | Headline numbers recap, team contributions, invite examiner questions. |

> **Rehearsal tip:** Practice with a stopwatch at least twice. If running over 10:00, trim slide-transition filler words—never skip the **failure case**, **honest early-stopping caveat**, or **3-seed stability** numbers.

---

## 2. Key Numbers Cheat-Sheet (Memorize These)

| Item | Verified Value |
|---|---|
| Dataset size / canceled rate | `119,390` rows / `37.04%` (`44,224` canceled, `75,166` not canceled) |
| Stratified split (`random_state=42`) | Train `83,573` / Val `17,908` / Test `17,909` |
| Transformed features | `869` (`13` numeric + `11` categorical one-hot encoded) |
| Excluded columns (7) | `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, `total_of_special_requests` |
| Balanced class weights (train only) | Class 0: `0.79418` · Class 1: `1.34982` |
| Parameters | Shallow `27,873` · Deep/Tuned `122,625` (`122,177` trainable + `448` non-trainable) |
| Dummy baseline (val / test) | Val Acc `0.6296`, F1 `0.0000` · Test Acc `0.6296`, F1 `0.0000`, AUC `0.5000` |
| Logistic Regression (val / test) | Val F1 `0.7281`, AUC `0.8814` · Test F1 `0.7214`, Acc `0.7850`, AUC `0.8767` |
| Frozen `deep_adam_1e4` (val, seed 42) | Acc `0.8347`, Prec `0.7436`, Rec `0.8449`, F1 `0.7910`, Macro F1 `0.8271`, AUC `0.9288` |
| 3-seed validation mean ± std | F1 `0.7892 ± 0.0031`, AUC `0.9282 ± 0.0005`, Acc `0.8308 ± 0.0045` |
| Sealed test (`deep_adam_1e4`) | Acc `0.8366`, Prec `0.7441`, Rec `0.8518`, **F1 `0.7943`**, Macro F1 `0.8294`, **AUC `0.9298`** |
| Test confusion matrix (threshold 0.5) | TN `9,332` · FP `1,943` · FN `983` · TP `5,651` (`2,926` total errors = `16.34%`) |

---

## 3. Defense Q&A Bank (Concise Model Answers)

### All Members (Whole Pipeline)
- **Walk through raw CSV → prediction:** Load CSV → drop `is_canceled` + 7 leakage cols → cast `agent`/`company` to strings → apply saved `ColumnTransformer` (median + StandardScaler for numeric; `__MISSING__` + OneHotEncoder for categorical → 869 float32 features) → forward pass through frozen 128–64–32 MLP → sigmoid probability → threshold at `0.5`.
- **Where can leakage happen and how did we stop it?** (1) Post-outcome/mutable columns dropped before splitting; (2) imputers, scalers, encoders, and class weights fit on **training split only**; (3) test split sealed until final freeze and opened once.
- **Why F1 (canceled) instead of accuracy?** Moderate imbalance (`37.04%` canceled): a trivial majority model scores `62.96%` accuracy while missing 100% of cancellations. F1 balances precision (avoiding wasted retention outreach) and recall (avoiding unplanned empty rooms).
- **Weakest segments?** Online TA & 31–180-day No Deposit bookings drive FP (`1,675` = `86.2%` of all FP); short-lead `0–7` day (`70.4%` FN rate) and Direct bookings (`72.5%` FN rate) drive FN.

### Yousif Emad Hassan (Tech Lead / EDA / Baselines)
- **Why freeze `deep_adam_1e4`?** It achieved the highest validation F1 (`0.7910`) and ROC-AUC (`0.9288`) among all 17 runs (beating `week13_deep_adam_5e4` at `0.7902` and `week13_deep_batch128` at `0.7866`).
- **What did the 3-seed check prove?** Small sample standard deviation across seeds `42`, `123`, `2024`: F1 `±0.0031`, AUC `±0.0005` — confirming the gain is stable, not a lucky seed.
- **Why keep duplicates (`31,994` rows)?** The dataset lacks a booking ID, so identical rows can be legitimate group/multi-room reservations; dropping them could distort real demand frequencies.

### Judy Mohammed (Data Engineer)
- **Why treat `agent` and `company` as strings?** They are nominal IDs (e.g., agency `9` is not numerically larger than agency `1`). Treating them as floats would imply false ordering.
- **Why did `preprocessor.joblib` SHA-256 differ on regeneration?** Joblib pickles internal object metadata that is not byte-stable; semantically, all 869 feature names and transformed values match with **max abs diff `0.0`** on 500 validation rows, and all six `.npy` arrays match SHA-256 identically.
- **Effect of class weights?** Removing weights shifts precision up (`0.7436 → 0.8138`) but slashes recall (`0.8449 → 0.7552`), missing **595 more cancellations** and lowering F1 (`0.7910 → 0.7834`).

### Ahmed Walid (Model Architect)
- **Derive `dense_1` and `batchnorm_1` by hand:** `dense_1`: `869 × 128 + 128 = 111,360` trainable. `batchnorm_1`: `2 × 128 = 256` trainable (`γ, β`) + `2 × 128 = 256` non-trainable (moving mean & variance) = `512` total.
- **Why `448` non-trainable params in Deep MLP?** Sum of moving mean + variance across the 3 hidden layers: `256 + 128 + 64 = 448`.
- **Walk through `tf.GradientTape`:** Inside `with tf.GradientTape() as tape:`, run `preds = model(xb, training=True)` and `loss = bce(yb, preds, sample_weight=wb)`. Call `grads = tape.gradient(loss, model.trainable_variables)`, then `optimizer.apply_gradients(zip(grads, model.trainable_variables))`.

### Sara Saeed (Experimentation Engineer)
- **Why one factor at a time?** Changing one hyperparameter from a fixed reference (`deep_adam_1e3`) isolates that factor's effect instead of confounding changes.
- **What was the honest caveat on `deep_no_earlystop`?** In Week 12, `ModelCheckpoint(save_best_only=True)` loaded the lowest `val_loss` checkpoint even when early stopping was off, making it identical to `deep_adam_1e3`. Week 13 added `evaluate_final_weights=true` to compare best checkpoint (`F1 0.7891, val_loss 0.3387`) vs final epoch 100 (`F1 0.7912, val_loss 0.3455`) honestly.
- **Underfitting vs overfitting?** Shallow MLP (`1×32`) plateaus lower (`F1 0.7730`, modest underfitting). Deep MLP with dropout `0.3` + L2 `1e-4` converges smoothly without sharp `val_loss` divergence.

### Nadine Mohamed (Evaluation & Deployment Engineer)
- **Why threshold `0.5`?** Fixed before test evaluation. Lowering it on short-lead or Direct bookings (tested on **validation only**) increased recall slightly but increased FP more, dropping validation F1 — so we honestly rejected the heuristic.
- **What bug did you catch in CLI inference?** Pandas parsed `agent`/`company` from raw CSVs as floats/ints while training stored them as string categories; normalizing them inside `src/inference.py` made CLI predictions match `evaluate_test.py` exactly (`0.9908`, `0.0007`, etc.).
- **Why was single-row Keras latency ~140–188 ms?** Dominated by eager TensorFlow `model.predict()` Python wrapper overhead, not the 122k-parameter matrix math — verified by the Week 14 optimization benchmark (`report/week14_optimization_benchmark.md`).

### Sama Islam Mohamed H (Documentation & Reproducibility QA)
- **How were report numbers verified?** Every metric in `AIE231_Final_Technical_Report.pdf` and `AIE231_Final_Presentation.pptx` is generated programmatically from the tracked CSV/JSON files (`results.csv`, `seeds_summary.csv`, `test_model_comparison.csv`, `error_analysis_samples.csv`).
- **How was AI tool usage disclosed?** Section X of the final report explicitly states where an AI assistant helped (scaffolding, formatting, hygiene checks) and confirms human oversight and executed repository evidence for every number.
