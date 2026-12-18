# Week 13 — Architecture Details and Hand Parameter Counts

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks
**Course:** AIE231 – Neural Networks, Alamein International University
**Owner:** Ahmed Walid — Model Architect (completed by Tech Lead as lead support; Ahmed to review)
**Date:** 2026-12-17

All values below come from the actual Keras models built by `src/models.py` (`build_shallow_mlp`, `build_deep_mlp`, `build_tuned_mlp` with the final config). The right-hand columns are the hand calculations using the course formulas:

- Dense = inputs × units + units
- BatchNormalization = 2 × units trainable (gamma, beta) + 2 × units non-trainable (moving mean, moving variance)

## 1. Shallow MLP (`build_shallow_mlp(869)`)

| Layer | Output shape | Hand count | `model.summary()` | Trainable | Non-trainable |
|---|---|---:|---:|---:|---:|
| Input (`features`) | (None, 869) | 0 | 0 | 0 | 0 |
| Dense 1, ReLU (`dense_1`) | (None, 32) | 869 × 32 + 32 = 27,840 | 27,840 | 27,840 | 0 |
| Output Dense, sigmoid (`cancellation_probability`) | (None, 1) | 32 × 1 + 1 = 33 | 33 | 33 | 0 |
| **Total** | | **27,873** | **27,873** | **27,873** | **0** |

## 2. Deep MLP (`build_deep_mlp(869, dropout=0.3, l2=1e-4, use_batchnorm=True)`)

| Layer | Output shape | Hand count | `model.summary()` | Trainable | Non-trainable |
|---|---|---:|---:|---:|---:|
| Input (`features`) | (None, 869) | 0 | 0 | 0 | 0 |
| Dense 1, ReLU (`dense_1`) | (None, 128) | 869 × 128 + 128 = 111,360 | 111,360 | 111,360 | 0 |
| BatchNorm 1 (`batchnorm_1`) | (None, 128) | 2 × 128 = 256 (+ 256 moving) | 512 | 256 | 256 |
| Dropout 1 (`dropout_1`) | (None, 128) | 0 | 0 | 0 | 0 |
| Dense 2, ReLU (`dense_2`) | (None, 64) | 128 × 64 + 64 = 8,256 | 8,256 | 8,256 | 0 |
| BatchNorm 2 (`batchnorm_2`) | (None, 64) | 2 × 64 = 128 (+ 128 moving) | 256 | 128 | 128 |
| Dropout 2 (`dropout_2`) | (None, 64) | 0 | 0 | 0 | 0 |
| Dense 3, ReLU (`dense_3`) | (None, 32) | 64 × 32 + 32 = 2,080 | 2,080 | 2,080 | 0 |
| BatchNorm 3 (`batchnorm_3`) | (None, 32) | 2 × 32 = 64 (+ 64 moving) | 128 | 64 | 64 |
| Dropout 3 (`dropout_3`) | (None, 32) | 0 | 0 | 0 | 0 |
| Output Dense, sigmoid (`cancellation_probability`) | (None, 1) | 32 × 1 + 1 = 33 | 33 | 33 | 0 |
| **Total** | | **122,625** | **122,625** | **122,177** | **448** |

Totals check:

- Trainable: 111,360 + 256 + 8,256 + 128 + 2,080 + 64 + 33 = **122,177**
- Non-trainable: 256 + 128 + 64 = **448** (BatchNorm moving statistics)
- Total: 122,177 + 448 = **122,625**

## 3. Tuned MLP (`build_tuned_mlp(869, configs/week12_tuned.json)`)

`configs/week12_tuned.json` selects the winning `deep_adam_1e4` setting: `architecture = "tuned"`, `hidden_units = [128, 64, 32]`, `dropout = 0.3`, `l2 = 0.0001`, `use_batchnorm = true`. The resulting layer graph, output shapes, and parameter counts are identical to the deep MLP: **122,625 total (122,177 trainable + 448 non-trainable)**.

## 4. Design choices and justifications

- **Hidden activation ReLU:** avoids vanishing gradients in the deep stack and is the standard choice for tabular MLPs.
- **Output sigmoid + binary cross-entropy:** the task is binary (`is_canceled`), so the model outputs one probability.
- **Widths 128 → 64 → 32:** progressively compress the 869 transformed features while keeping enough capacity; the shallow model keeps one 32-unit layer as the simple reference.
- **Dropout 0.3 after each hidden block:** reduces co-adaptation on the 83,573-row training split; the Week 12 ablations verified that removing it or raising it to 0.5 does not improve validation F1.
- **L2 1e-4 on Dense kernels:** small weight decay; removing it did not improve validation F1 beyond the reference at the same learning rate (`deep_no_l2` 0.7872 vs `deep_adam_1e3` 0.7782 at LR 1e-3).
- **BatchNormalization:** stabilizes training of the deeper network; adds 448 non-trainable moving statistics.
- **Early stopping on validation loss + best-checkpoint:** the checkpoint is always the minimum-validation-loss epoch (see the early-stopping ablation added in Week 13).

## 5. Verification

Command (run from the project root, with `PYTHONPATH` pointing to the TensorFlow environment used for Week 12):

```bash
python - <<'EOF'
import json
from src.models import build_shallow_mlp, build_deep_mlp, build_tuned_mlp, count_parameters
deep = json.loads(open("configs/week12_deep.json").read())
tuned = json.loads(open("configs/week12_tuned.json").read())
count_parameters(build_shallow_mlp(869))
count_parameters(build_deep_mlp(869, dropout=deep["dropout"], l2=deep["l2"], use_batchnorm=deep["use_batchnorm"]))
count_parameters(build_tuned_mlp(869, tuned))
EOF
```

Observed output:

```text
shallow_mlp: 27,873 parameters (27,873 trainable, 0 non-trainable)
deep_mlp: 122,625 parameters (122,177 trainable, 448 non-trainable)
week12_tuned: 122,625 parameters (122,177 trainable, 448 non-trainable)
```
