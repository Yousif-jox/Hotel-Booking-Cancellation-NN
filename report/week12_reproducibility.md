# Week 12 Reproducibility Audit

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 — Neural Networks, Alamein International University
**Audited commit:** `week12` at `b583aa9`
**Audit date:** 2026-12-11

Every check below was executed from a checkout of `week12` at the commit above. Commands, exit status, and observed output are recorded as produced. Generated artifacts were removed or restored after each check, so no training output is committed to the repository.

## Environment

| Component | Version |
|---|---|
| Python | 3.12.14 |
| TensorFlow | 2.19.1 |
| NumPy | 2.1.3 |
| pandas | 3.1.1 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.10.9 |

## Check 1 — Data pipeline (Judy)

```bash
python -m src.data_nn --data data/raw/hotel_bookings.csv --output experiments/week12/data
```

Exit status: `0`

```text
NN-ready dataset created
Feature count: 869
train: features=(83573, 869) labels=(83573, 1) dtype=float32 canceled_rate=0.3704
validation: features=(17908, 869) labels=(17908, 1) dtype=float32 canceled_rate=0.3704
test: features=(17909, 869) labels=(17909, 1) dtype=float32 canceled_rate=0.3704
Class weights (train only): {'0': 0.7941785768587502, '1': 1.349823949349097}
```

Additional verification (`exit 0`): every artifact SHA-256 matches the regenerated manifest, all six arrays have the expected shape, dtype `float32`, and contain no NaN or Inf.

The regenerated `data_manifest.json` was restored to the committed version afterward. It matches the regenerated arrays because the pipeline is deterministic for `random_state=42`.

## Check 2 — Model builders (Ahmed)

```bash
python - <<'PY'
import json
from src.models import build_model_from_config, compile_model, count_parameters
for p in ("configs/week12_shallow.json", "configs/week12_deep.json", "configs/week12_tuned.json"):
    cfg = json.load(open(p))
    m = compile_model(build_model_from_config(cfg), cfg["optimizer"], cfg["learning_rate"])
    print(p, count_parameters(m))
PY
```

Exit status: `0`

```text
configs/week12_shallow.json params = 27873 | input_dim = 869
configs/week12_deep.json params = 122625 | input_dim = 869
configs/week12_tuned.json params = 122625 | input_dim = 869
```

The shallow builder reports 27,873 trainable parameters. The deep and tuned builders report 122,177 trainable and 448 non-trainable parameters (BatchNormalization statistics), for 122,625 total. All three compile with `input_dim = 869`.

## Check 3 — Same-seed rerun (Sara)

```bash
PYTHONHASHSEED=42 python -m src.train \
  --config experiments/week12/run_configs/shallow_adam_1e3.json \
  --tag sama_rerun_check --seed 42
```

Exit status: `0`, 26 epochs, 49.9 s.

Comparison with the stored `shallow_adam_1e3` row:

| Metric | Stored run | Rerun | Difference |
|---|---:|---:|---:|
| F1, canceled | 0.772998110739718 | 0.772998110739718 | 0.000000000000000 |
| ROC-AUC | 0.9168856048989749 | 0.9168856048989749 | 0.000000000000000 |
| Accuracy | 0.8255528255528255 | 0.8255528255528255 | 0.000000000000000 |
| Precision, canceled | 0.746107448449993 | 0.746107448449993 | 0.000000000000000 |
| Recall, canceled | 0.8018995929443691 | 0.8018995929443691 | 0.000000000000000 |
| Epochs trained | 26 | 26 | 0 |
| Confusion (TN/FP/FN/TP) | 9465/1810/1314/5319 | 9465/1810/1314/5319 | identical |

The rerun reproduces the stored row exactly. The F1 difference is 0.0000, well below the 0.01 escalation threshold. Only wall-clock duration differs (49.9 s vs 52.0 s on the original machine).

The appended `results.csv` row and the generated `experiments/week12/sama_rerun_check/` directory and checkpoint were removed afterward.

## Check 4 — Validation evaluation (Nadine)

```bash
python Nadine_Evaluation_GitHub_Patch/src/evaluate.py \
  --data-dir experiments/week12/data \
  --models-dir Nadine_Evaluation_GitHub_Patch/models/week12 \
  --output-dir evaluation/week12
```

Exit status: `0`, 28.7 s.

```text
           model  accuracy  precision   recall       f1  roc_auc
   deep_adam_1e4  0.834655   0.743631 0.844867 0.791023 0.928761
   deep_adam_1e3  0.832477   0.763452 0.793608 0.778238 0.924622
 shallow_adam_1e3  0.825553   0.746107 0.801900 0.772998 0.916886
Best model by validation F1: deep_adam_1e4
```

The evaluator reproduces Sara's stored validation metrics exactly for all three checkpoints and selects `deep_adam_1e4`, matching `experiments/week12/selection.md`. The evaluation scripts load the validation split only; the test arrays are never read.

Evaluation outputs (metrics, classification reports, plots) were written locally to `evaluation/week12/` and removed afterward. They are generated artifacts and are not part of this commit.

## Outcome

| Check | Result |
|---|---|
| Data pipeline and manifest | Passed |
| Model builders and parameter counts | Passed |
| Same-seed training rerun | Passed (exact match) |
| Validation evaluation of three checkpoints | Passed (exact match) |

No escalation to the Lead was required for metric drift. Validation-only decisions and test-set isolation were confirmed in both the training runner and the evaluator.

## Remaining gaps

- Nadine's evaluation notebook and written error analysis are not present in the repository.
- The evaluation code and checkpoints currently live inside `Nadine_Evaluation_GitHub_Patch/` rather than `src/`; the commands above account for that path.
- Test-set evaluation remains sealed until the final evaluation stage.
