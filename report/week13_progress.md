# Week 13 - Progress and Integration Log

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Integration branch:** `week13`  
**Status date:** 2026-12-18

| Member | Role | Delivered work | Evidence | Status |
|---|---|---|---|---|
| Yousif Emad Hassan | Tech Lead + EDA & Baselines | Frozen final configuration, seed-2024 run, three-seed summary, integration sign-off | `experiments/week13/seeds_summary.csv` | Complete |
| Judy Mohammed | Data Engineer | Data regeneration check and class-weight ablation | `report/week13_data_note.md`, `configs/week13_deep_no_class_weights.json` | Complete |
| Ahmed Walid | Model Architect | GradientTape demonstration, architecture table, corrected early-stopping ablation | `src/gradient_tape_demo.py`, `report/architecture_details.md` | Complete |
| Sara Saeed | Experimentation Engineer | Learning-rate and batch-size coverage, ablation interpretation, freeze recommendation | `report/week13_tuning.md`, `configs/week13_*.json` | Complete |
| Nadine Mohamed | Evaluation & Deployment Engineer | One-time test evaluation, test error analysis, prediction CLI, demo and results notebook | `src/evaluate_test.py`, `src/predict.py`, `app/demo.py`, `report/week13_test_evaluation.md`, `notebooks/02_results.ipynb` | Complete |
| Sama Islam Mohamed H | Documentation & Reproducibility QA Engineer | Final documentation, reproducibility record, 8-page IEEE technical report PDF and 12-slide deck | `report/week13_reproducibility.md`, `report/AIE231_Final_Technical_Report.pdf`, `report/AIE231_Final_Presentation.pptx` | Complete |

## Closed items

- Final configuration was frozen on validation data before test evaluation.
- The three validation seeds are recorded with mean and sample standard deviation.
- Test evaluation compares the frozen network and both baselines at threshold 0.5.
- Error analysis contains 24 high-confidence or low-probability misclassifications, exceeding the 20-sample minimum.
- The raw dataset, array files, serialized preprocessor, model checkpoints, and generated `evaluation/` directory remain ignored by Git.

## Remaining administrative action

The project can be merged from `week13` to `main` and tagged `v1.0` at the Week 14 submission after the team reviews the generated report and slide deck. This integration does not change any Week 10 or Week 12 verified result row.
