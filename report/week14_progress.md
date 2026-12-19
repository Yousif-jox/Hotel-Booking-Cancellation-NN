# Week 14 — Final Submission Readiness & Progress Audit

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Course:** AIE231 – Neural Networks, Alamein International University (AIU)  
**Branch / Release:** `main` (synced with `week13` & `week14`), tagged **`v1.0`**  
**Audit date:** 2026-12-19

---

## 1. Repository Deliverables Status (COMPLETE)

| Deliverable | Location | Status |
|---|---|---|
| Clean modular repository (`src/`, `configs/`, `experiments/`, `notebooks/`, `app/`, `report/`, `tests/`) | Root | ✅ Complete |
| Final README (results table, quickstart, live demo, tests, structure) | `README.md` | ✅ Complete |
| Pinned dependencies (Python 3.12, TF 2.19.1, sklearn 1.6.1, etc.) | `requirements.txt` | ✅ Complete |
| Complete 17-run experiment log + index (incl. `date`, `author`, `parameter_count`, `final_train_loss`) | `experiments/week12/results.csv`, `experiments/week13/experiment_index.csv` | ✅ Complete |
| 3-seed validation summary (`0.7892 ± 0.0031` F1, `0.9282 ± 0.0005` AUC) | `experiments/week13/seeds_summary.csv` | ✅ Complete |
| One-time sealed test evaluation + 24-sample error analysis | `report/week13_test_evaluation.md`, `experiments/week13/` | ✅ Complete |
| Technical report PDF (10 pages, clear `Segoe UI` typography, all required sections) | `report/AIE231_Final_Technical_Report.pdf` | ✅ Complete |
| Presentation slides (12 slides, 10-min speaking plan, speaker notes) | `report/AIE231_Final_Presentation.pptx` | ✅ Complete |
| Live interactive web demo + CLI fallback | `app/streamlit_app.py`, `app/demo.py`, `src/predict.py` | ✅ Complete |
| **Week 14:** 10-min speaking script & full defense Q&A bank | `report/week14_defense_guide.md` | ✅ Complete |
| **Week 14 (Bonus):** Automated unit tests (7/7 passing) | `tests/test_pipeline.py` | ✅ Complete |
| **Week 14 (Bonus):** Model-size & speed optimization benchmark (TFLite `−68%` / `−91.6%`, `6,148×` faster) | `src/benchmark_optimization.py`, `experiments/week14/optimization_benchmark.json`, `report/week14_optimization_benchmark.md` | ✅ Complete |
| Git hygiene (no raw CSV, `.npy`, `.joblib`, `.keras`, `.tflite`, `evaluation/`, or `~$*`) | `.gitignore` | ✅ Verified |

---

## 2. Automated Verification Run (2026-12-19)

Command:

```bash
python -m unittest discover -s tests -v
```

Result: **`Ran 7 tests — OK`** (leakage exclusions, stratified split independence, hand parameter counts `27,873` / `122,625` / `448` non-trainable, `results.csv` ↔ `experiment_index.csv` consistency, 3-seed & ≥20 error-analysis artifacts, PDF/PPTX presence, and leak-free demo samples).

---

## 3. Remaining Non-GitHub Actions Before Final Defense (Team Action Required)

These items **cannot** be completed automatically inside this repository and require team action before the Week 14 discussion:

- [ ] **Member commit depth check (Spec Section 7 Individual Adjustment):**
  - Every team member now has at least one commit on `main`: `Yousif-jox`, `samagomail-ux` (Sama), `Sara`, `nadineelkabary` (Nadine), `A7meddfayadd` (Ahmed, 1 commit), and `judy mohamed` (Judy, 1 commit: `b4ebd10`). *(Plus `acwadtec-glitch` for earlier integration commits.)*
  - Recommendation: if time allows before the defense, `Judy` and `Ahmed` may each push one substantive review/test commit on their own work packages (`report/week13_data_note.md`, `report/architecture_details.md`) so the grader sees deeper individual commit evidence.
- [ ] **Timed rehearsal (≤ 10 minutes):** Practice twice with a stopwatch using `report/week14_defense_guide.md` so every member hits their speaking slot.
- [ ] **Live demo dry-run + Canvas check:** Run `streamlit run app/streamlit_app.py --server.port 8502` on the presentation laptop **before** walking into the defense (keep `python app/demo.py` as backup). Confirm on Canvas whether the doctor also expects a demo video or separate PDF upload.
- [ ] **Optional GitHub Actions CI:** If you want automatic green-check CI on GitHub, grant the `workflow` scope (`gh auth refresh -s workflow`) and add a workflow running `python -m unittest discover -s tests -v`.
- [ ] **Submit the repository link:** Share `https://github.com/Yousif-jox/Hotel-Booking-Cancellation-NN` (tagged **`v1.0`**) and **do not push further changes** after your graded Week 14 discussion.
