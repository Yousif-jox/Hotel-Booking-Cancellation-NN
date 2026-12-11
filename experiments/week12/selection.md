# Week 12 model selection

Selection uses validation F1 for class 1, with ROC-AUC as tie-break. Test data was not loaded.

Winning run (seed 42): **deep_adam_1e4**

| Metric | Validation |
|---|---:|
| F1 canceled | 0.7910226550921025 |
| ROC-AUC | 0.928760711660404 |
| Accuracy | 0.8346549028367211 |
| Precision canceled | 0.7436305732484076 |
| Recall canceled | 0.8448665762098598 |
| Macro F1 | 0.8271184786524401 |

Difference from Week 10 logistic regression F1: +0.062957.

Stability check (seed 123) repeats deep_adam_1e4 with early stopping enabled, as required by the matrix. F1: 0.7857044673539519; AUC: 0.9278595599573857. Seed 123 is not used to choose the winner.

The optimizer comparisons with different learning rates are joint comparisons, not isolated optimizer effects. All runs use the minimum validation-loss checkpoint; run 11 disables early termination.

Checkpoint: `models/week12/deep_adam_1e4.keras`. Ahmed owns the tuned config.
