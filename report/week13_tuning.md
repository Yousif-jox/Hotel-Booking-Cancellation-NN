# Week 13 - Tuning, Ablations, and Final-Model Freeze

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Course:** AIE231 - Neural Networks, Alamein International University  
**Owner:** Sara Saeed - Experimentation Engineer  
**Integration date:** 2026-12-18

## Coverage completed

All experiments used the unchanged Week 10 split, the training-set class weights unless stated otherwise, and validation-only selection. The test set was not loaded for any decision in this report.

| Factor | Values evaluated | Evidence |
|---|---|---|
| Optimizer | Adam, SGD, SGD with momentum | `shallow_adam_1e3`, `shallow_sgd_1e2`, `shallow_momentum_1e2`, `deep_adam_1e3`, `deep_momentum_1e2` |
| Adam learning rate | 1e-3, 5e-4, 1e-4 | `deep_adam_1e3`, `week13_deep_adam_5e4`, `deep_adam_1e4` |
| Batch size | 64, 128, 256 | `deep_batch64`, `week13_deep_batch128`, `deep_adam_1e3` |
| Architecture | Shallow 32-unit MLP, deep 128-64-32 MLP | Week 12 run matrix |
| Dropout | 0.0, 0.3, 0.5 | `deep_no_dropout`, `deep_adam_1e3`, `deep_dropout05` |
| L2 | 0, 1e-4 | `deep_no_l2`, `deep_adam_1e3` |
| Class weights | enabled, disabled | `deep_adam_1e4`, `week13_deep_no_class_weights` |
| Early-stopping checkpoint policy | best validation-loss checkpoint, final epoch without early stopping | `week13_deep_es_ablation` |

## New Week 13 validation runs

| Run | Change from reference | Accuracy | F1 canceled | ROC-AUC |
|---|---|---:|---:|---:|
| `week13_deep_adam_5e4` | Adam learning rate 5e-4 | 0.8367 | 0.7902 | 0.9275 |
| `week13_deep_batch128` | Batch size 128 | 0.8366 | 0.7866 | 0.9271 |
| `week13_deep_no_class_weights` | Class weights disabled | 0.8453 | 0.7834 | 0.9293 |
| `week13_deep_es_ablation` | 100 epochs, early stopping disabled | 0.8345 | 0.7891 | 0.9275 |
| `week13_final_seed2024` | Frozen configuration, seed 2024 | 0.8319 | 0.7910 | 0.9279 |

The 5e-4 run came close but did not beat the selected seed-42 run under the frozen selection rule. Batch size 128 reduced F1. Removing class weights increased accuracy and precision but reduced canceled-class recall and F1, so the final model retains the weights.

## Corrected early-stopping ablation

The prior Week 12 `deep_no_earlystop` run did not isolate early stopping because evaluation always loaded the best validation-loss checkpoint. The Week 13 ablation therefore trained 100 epochs with early stopping disabled and additionally measured the final-epoch weights before loading the checkpoint.

| Weights evaluated | Accuracy | F1 canceled | ROC-AUC |
|---|---:|---:|---:|
| Best validation-loss checkpoint | 0.8345 | 0.7891 | 0.9275 |
| Final epoch after 100 epochs | 0.8341 | 0.7912 | 0.9295 |

The final epoch performed similarly on this run. This does not justify selecting a final epoch from validation data after observing it. The frozen procedure keeps best-validation-loss checkpointing and early stopping because it limits unnecessary training and gives a pre-specified selection rule.

## Learning curves

Figures `figures/learning_curves_final_seeds.svg` and `figures/learning_curves_key_ablations.svg` show training and validation loss plus validation F1 reconstructed from the recorded precision and recall histories. The selected runs converge quickly in training and reach their lowest validation loss later, supporting the checkpoint policy. The no-class-weights run improves precision at the cost of recall, which lowers the primary F1 measure. No curve motivated a change after test evaluation.

## Freeze decision

The final model remains **`deep_adam_1e4`**: deep 128-64-32 MLP, BatchNormalization, dropout 0.3, L2 1e-4, Adam learning rate 1e-4, batch size 256, balanced class weights, threshold 0.5, and early stopping on validation loss. The decision was made using validation F1 for `is_canceled = 1`, with ROC-AUC as the tie-break, before the test split was opened.
