# Week 14 — Model-Size & Inference-Speed Optimization Benchmark (Bonus)

**Project:** Hotel Booking Cancellation Prediction Using Neural Networks  
**Course:** AIE231 – Neural Networks, Alamein International University  
**Model:** Frozen `deep_adam_1e4` (`models/week12/deep_adam_1e4.keras`)  
**Split used for fidelity check:** **Validation only** (`X_validation.npy`, `y_validation.npy`; test set remained sealed)  
**Raw results:** `experiments/week14/optimization_benchmark.json`  
**Script:** `python -m src.benchmark_optimization`

---

## 1. Why benchmark?

Single-row `model.predict()` latency on CPU (~140–188 ms) is dominated by TensorFlow's eager Python wrapper overhead rather than the 122,625-parameter forward pass. To demonstrate measurable **model-size and speed optimization** (Project Specification Section 7, Bonus), we compared five serving strategies on the identical frozen model without retraining.

---

## 2. Measured Results (CPU)

![Model-size and inference-speed optimization benchmark](figures/optimization_benchmark.png)

| Variant | Size on Disk | Size Reduction | Median Latency | Mean Latency | Speedup vs. Eager | Max Abs Diff (2,000 val rows) | F1 (first 2,000 val) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keras eager `model.predict()` (1 row) | `1,492.4 KB` (`1,528,184 B`) | — | `159.226 ms` | `159.566 ms` | `1.0×` | `0.0` | `0.779306` |
| Keras `@tf.function` call (1 row) | `1,492.4 KB` (`1,528,184 B`) | `0.0%` | `1.093 ms` | `1.118 ms` | **`145.7×`** | `0.0` | `0.779306` |
| **TFLite float32 (1 row)** | **`478.0 KB` (`489,504 B`)** | **`−68.0%`** | **`0.026 ms`** | `0.027 ms` | **`6,147.8×`** | **`4.8e-07`** | **`0.779306`** |
| **TFLite dynamic-range quant (1 row)** | **`124.9 KB` (`127,888 B`)** | **`−91.6%`** | **`0.026 ms`** | `0.030 ms` | **`6,031.3×`** | `0.070618` | `0.779085` |
| Keras batched `predict()` (`batch=256`, 2,048 rows) | `1,492.4 KB` (`1,528,184 B`) | `0.0%` | `0.0707 ms/row` | `0.0707 ms/row` | **`2,251.0×`** | `0.0` | `0.779306` |

*(Reference full validation split: F1 = `0.791023`, ROC-AUC = `0.928761`. Exported `.tflite` binaries are written to `evaluation/optimization/`, which is gitignored.)*

---

## 3. Takeaways

- **Zero-accuracy-loss winner: TFLite float32.** Cuts disk size by **68.0%** (`1.46 MB → 478 KB`), reduces single-row CPU latency from **159.2 ms to 0.026 ms (~6,148× faster)**, and preserves F1 identically (`0.779306`, max prob diff `4.8e-7`).
- **Smallest footprint: TFLite dynamic-range quantization.** Cuts disk size by **91.6%** (`1.46 MB → 124.9 KB`) with only a `−0.000221` F1 change on the 2,000-row validation subset (max single-row diff `0.0706`).
- **Simplest Keras-only fix: `@tf.function`.** Removes eager wrapper overhead for a **145.7× speedup** (`159.2 ms → 1.09 ms`) with bit-identical outputs and zero export step.
