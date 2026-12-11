# Week 12 Reproducibility Audit — Partial / Blocked

> **Status: PARTIAL / BLOCKED — this is not a completed reproducibility audit.**
>
> The four runtime checks required by the task were **not executed**. This document records static artifact inspection only. No command exit status, observed output, checksum revalidation, same-seed metric, or evaluation comparison is available. Do not treat this report as reproducibility sign-off.

**Owner:** Sama Islam Mohamed H — Documentation & Reproducibility QA Engineer  
**Branch:** `week12/sama-docs`  
**Audit basis:** supplied project archive plus `Nadine_Evaluation_GitHub_Patch.zip`.  
**Audit limitation:** this container does not have TensorFlow installed; the repository archive does not include the raw hotel CSV, generated NumPy arrays, or serialized preprocessor. Results below distinguish static artifact inspection from commands actually executed.

## 1. Audit summary

**Runtime checks executed: 0 of 4. Reproducibility sign-off: withheld.**

| Area | Evidence found | Audit status |
|---|---|---|
| Judy data pipeline | `src/data_nn.py`, `data_manifest.json` | **BLOCKED (static only)** — command and checksum comparison not run |
| Ahmed architectures | `src/models.py`, shallow/deep/tuned configs, parameter-count text files | **BLOCKED (static only)** — TensorFlow smoke test not run |
| Sara experiment matrix | `results.csv`, per-run configs/history/metadata, `selection.md` | **BLOCKED (static only)** — 12 rows present; same-seed rerun not run |
| Nadine evaluation | separate patch contains evaluator, inference module, and three checkpoints | **BLOCKED (static only)** — evaluation not run; metrics/plots/notebook/report not supplied |
| Test-set isolation | `src/train.py` loads train and validation arrays only; evaluator loads validation arrays only | **STATIC ONLY** — source inspection supports validation-only use; runtime not executed |

## 2. Judy — data manifest and data-generation command

**Command specified by the project:**

```bash
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
```

**Static manifest observations:**

- `random_state`: `42`
- `feature_count`: `869`
- Split feature shapes: train `(83573, 869)`, validation `(17908, 869)`, test `(17909, 869)`
- Feature dtype: `float32`
- Train-only class weights: class `0` = `0.7941785768587502`; class `1` = `1.349823949349097`
- SHA-256 entries are present for all six NumPy arrays and `preprocessor.joblib`.
- The manifest records `reservation_status`, `reservation_status_date`, and the additional `LEAKAGE_COLUMNS` exclusions.

**Command result in this audit:** NOT RUN. The raw CSV and generated `.npy` / `.joblib` files are absent from the supplied project archive. Therefore the recorded checksums, shapes, absence of NaN/Inf, and serialized-preprocessor behavior were not independently reproduced.

## 3. Ahmed — architecture smoke test and parameter counts

**Intended smoke-test command (run from repository root after installing requirements):**

```bash
python -c "from src.models import build_shallow_mlp, build_deep_mlp, build_tuned_mlp, compile_model, count_parameters; a=build_shallow_mlp(869); b=build_deep_mlp(869, dropout=0.3, l2=1e-4, use_batchnorm=True); c=build_tuned_mlp(869, {'hidden_units':[128,64,32], 'dropout':0.3, 'l2':1e-4, 'use_batchnorm':True}); [print(m.name, count_parameters(m)) for m in (a,b,c)]; [compile_model(build_shallow_mlp(869), opt, 1e-3) for opt in ('adam','sgd','sgd_momentum')]"
```

**Recorded parameter-count artifacts:**

- Shallow: `27,873`
- Deep: `122,625`

The values are consistent with the declared dense-layer widths and input dimension 869. All 12 run folders have parameter-count text files: shallow runs record 27,873 and deep runs record 122,625.

**Command result in this audit:** NOT RUN. TensorFlow is not installed in this environment (`importlib.util.find_spec('tensorflow')` returned `None`). Static inspection confirms the builder and optimizer functions exist. `configs/week12_tuned.json` is still marked `placeholder` and has `selected_run: null`, so tuned-config completion remains open.

## 4. Sara — independent same-seed reproduction

**Recorded experiment evidence:**

- `experiments/week12/results.csv` contains 12 rows: 11 matrix runs plus the seed-123 stability run.
- Per-run directories contain `config.json`, `run_metadata.json`, `parameter_count.txt`, and `history.csv`.
- Run metadata records TensorFlow `2.19.1`, NumPy `2.1.3`, and seed values.
- All seed-42 runs record the same manifest SHA-256: `572db4a3c4adc5c47d4b8e0b3f18362173ef9d006316b0f3bf7d6a4d2ce665b1`.

**Selected run in Sara's `selection.md`:** `deep_adam_1e4` (seed 42).

| Metric | Recorded validation result |
|---|---:|
| F1, canceled class | 0.7910226551 |
| ROC-AUC | 0.9287607117 |
| Accuracy | 0.8346549028 |
| Precision, canceled | 0.7436305732 |
| Recall, canceled | 0.8448665762 |
| Macro F1 | 0.8271184787 |

**Seed-123 stability run:** F1 = `0.7857044674`; ROC-AUC = `0.9278595590`.

**Same-seed reproduction command template:**

```bash
PYTHONHASHSEED=42 python -m src.train --config experiments/week12/deep_adam_1e4/config.json --tag sama_repro_deep_adam_1e4 --seed 42
```

This should be run only after restoring the data artifacts and TensorFlow environment. The exact command above was NOT RUN in this audit. No reproducibility delta can be claimed. Per the task rule, if the reproduced canceled-class F1 differs by more than `0.01`, flag it to the Tech Lead.

## 5. Nadine — evaluation verification

**Command specified in the task:**

```bash
python -m src.evaluate --run-dir experiments/week12/deep_adam_1e4 --split validation
```

The separate Nadine handoff supplies an evaluator with validation-only inputs, three model checkpoints, and an alternate invocation:

```bash
python -m src.evaluate
```

The task command is not implemented by the supplied evaluator: it has no `--run-dir` or `--split` flags, and it writes `evaluation/week12/<model>/metrics.csv` instead of `experiments/week12/evaluation/<tag>/metrics.json`. This CLI/output mismatch is an integration blocker and must be resolved before the evaluation comparison can be performed.

The handoff README reports for `deep_adam_1e4`: F1 `79.10%`, accuracy `83.47%`, ROC-AUC `92.88%`. The README explicitly identifies these as handoff-reported values, not independently recalculated values.

**Command result in this audit:** NOT RUN. Validation arrays are absent, TensorFlow is unavailable, and no generated metrics JSON/CSV, confusion matrix, ROC curve, evaluation notebook, or `report/week12_evaluation.md` was present in the supplied handoff. Evaluation and error-analysis acceptance criteria remain unverified.

## 6. Leakage and test-set safeguards

- Week 12 task rules require the exact Week 10 split (`70/15/15`, `random_state=42`) and validation-only model selection.
- `src/train.py` loads `X_train`, `y_train`, `X_validation`, and `y_validation`; it does not load test arrays.
- The supplied Nadine evaluator loads `X_validation.npy` and `y_validation.npy` only.
- The manifest documents the test split because Judy's preprocessing deliverable must generate it; its existence is not permission to use it for model selection.
- No test metrics are included in this audit.

## 7. Final audit disposition

**Status: PARTIAL / BLOCKED. Reproducibility is not signed off.**

| Required runtime check | Result |
|---|---|
| Judy data command and checksum verification | **NOT RUN** — raw CSV, generated arrays, and `preprocessor.joblib` absent |
| Ahmed builder smoke test and parameter counts | **NOT RUN** — TensorFlow unavailable |
| Sara same-seed rerun and results-row comparison | **NOT RUN** — arrays and TensorFlow unavailable |
| Nadine validation evaluation and metrics comparison | **NOT RUN** — validation arrays, TensorFlow, and generated evaluation outputs absent |

Because none of the required runtime checks was executed, this report does not satisfy the task acceptance criterion requiring exact commands, exit statuses, and observed outputs. It must remain marked partial/blocked until the prerequisites below are supplied and all four checks are rerun.

**Prerequisites to unblock:**

1. Judy provides `data/raw/hotel_bookings.csv` and regenerates `X_train.npy`, `y_train.npy`, `X_validation.npy`, `y_validation.npy`, `X_test.npy`, `y_test.npy`, and `preprocessor.joblib`.
2. The audit environment installs the pinned TensorFlow version and confirms the arrays load with the expected shapes and dtypes.
3. Sara reruns `deep_adam_1e4` with seed 42 and records the full metric row and any F1 delta.
4. Nadine resolves the evaluator CLI/output mismatch and generates the validation metrics, plots, notebook, and evaluation report.
5. Sama reruns the four checks and records each exact command, exit status, and observed output before requesting final sign-off.
