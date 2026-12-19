"""Measure model-size and inference-speed optimization on the validation split only.

Compares:
  1. Keras eager model.predict() (single-row baseline)
  2. Keras compiled @tf.function call (single-row)
  3. TFLite float32 (single-row)
  4. TFLite dynamic-range quantized (single-row)
  5. Batched Keras predict() (throughput per sample across 1,024 validation rows)

All accuracy/F1 fidelity checks use the VALIDATION split only (test set stays sealed).
Temporary exported TFLite binaries are saved under evaluation/optimization/ (gitignored).

Usage:
    python -m src.benchmark_optimization
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "week12" / "deep_adam_1e4.keras"
X_VAL_PATH = ROOT / "experiments" / "week12" / "data" / "X_validation.npy"
Y_VAL_PATH = ROOT / "experiments" / "week12" / "data" / "y_validation.npy"
OUT_DIR = ROOT / "evaluation" / "optimization"
OUT_JSON = ROOT / "experiments" / "week14" / "optimization_benchmark.json"


def _time_single(fn, n_warmup: int = 10, n_runs: int = 100) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    latencies_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(latencies_ms)), float(np.mean(latencies_ms))


def _eval_tflite(interpreter: tf.lite.Interpreter, X_val: np.ndarray) -> np.ndarray:
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    preds = np.empty(len(X_val), dtype=np.float32)
    for i in range(len(X_val)):
        interpreter.set_tensor(inp["index"], X_val[i : i + 1])
        interpreter.invoke()
        preds[i] = float(interpreter.get_tensor(out["index"])[0, 0])
    return preds


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    X_val = np.load(X_VAL_PATH).astype(np.float32)
    y_val = np.load(Y_VAL_PATH).reshape(-1).astype(int)
    sample = X_val[0:1]

    # Baseline predictions on full validation split (for fidelity comparison)
    ref_probs = model.predict(X_val, batch_size=256, verbose=0).reshape(-1)
    ref_f1 = float(f1_score(y_val, (ref_probs >= 0.5).astype(int)))
    ref_auc = float(roc_auc_score(y_val, ref_probs))
    keras_bytes = MODEL_PATH.stat().st_size

    # 1. Keras eager model.predict() single row
    eager_med, eager_mean = _time_single(lambda: model.predict(sample, verbose=0), n_warmup=5, n_runs=50)

    # 2. @tf.function single row
    @tf.function
    def fast_call(x: tf.Tensor) -> tf.Tensor:
        return model(x, training=False)

    tf_sample = tf.constant(sample)
    fast_med, fast_mean = _time_single(lambda: fast_call(tf_sample).numpy(), n_warmup=15, n_runs=150)

    # 3. Batched Keras predict (2,048 rows -> ms/sample)
    batch_x = X_val[:2048]
    _ = model.predict(batch_x, batch_size=256, verbose=0)
    t0 = time.perf_counter()
    _ = model.predict(batch_x, batch_size=256, verbose=0)
    batch_ms_per_row = (time.perf_counter() - t0) * 1000.0 / len(batch_x)

    # 4. TFLite float32 conversion
    converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32_bytes = converter_fp32.convert()
    fp32_path = OUT_DIR / "deep_adam_1e4_fp32.tflite"
    fp32_path.write_bytes(tflite_fp32_bytes)

    interp_fp32 = tf.lite.Interpreter(model_path=str(fp32_path))
    interp_fp32.allocate_tensors()
    in_fp32 = interp_fp32.get_input_details()[0]["index"]
    out_fp32 = interp_fp32.get_output_details()[0]["index"]

    def run_fp32() -> None:
        interp_fp32.set_tensor(in_fp32, sample)
        interp_fp32.invoke()
        _ = interp_fp32.get_tensor(out_fp32)

    fp32_med, fp32_mean = _time_single(run_fp32, n_warmup=15, n_runs=200)
    # Check fidelity on 2,000 validation rows (fast & exact)
    sub_n = 2000
    fp32_sub = _eval_tflite(interp_fp32, X_val[:sub_n])
    fp32_max_diff = float(np.max(np.abs(fp32_sub - ref_probs[:sub_n])))
    fp32_f1 = float(f1_score(y_val[:sub_n], (fp32_sub >= 0.5).astype(int)))
    ref_sub_f1 = float(f1_score(y_val[:sub_n], (ref_probs[:sub_n] >= 0.5).astype(int)))

    # 5. TFLite dynamic-range quantized conversion
    converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_q_bytes = converter_q.convert()
    q_path = OUT_DIR / "deep_adam_1e4_dynamic_quant.tflite"
    q_path.write_bytes(tflite_q_bytes)

    interp_q = tf.lite.Interpreter(model_path=str(q_path))
    interp_q.allocate_tensors()
    in_q = interp_q.get_input_details()[0]["index"]
    out_q = interp_q.get_output_details()[0]["index"]

    def run_q() -> None:
        interp_q.set_tensor(in_q, sample)
        interp_q.invoke()
        _ = interp_q.get_tensor(out_q)

    q_med, q_mean = _time_single(run_q, n_warmup=15, n_runs=200)
    q_sub = _eval_tflite(interp_q, X_val[:sub_n])
    q_max_diff = float(np.max(np.abs(q_sub - ref_probs[:sub_n])))
    q_f1 = float(f1_score(y_val[:sub_n], (q_sub >= 0.5).astype(int)))

    summary = {
        "split_used": "validation (test set sealed)",
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "keras_reference": {
            "size_bytes": keras_bytes,
            "size_kb": round(keras_bytes / 1024, 1),
            "val_f1_full": round(ref_f1, 6),
            "val_auc_full": round(ref_auc, 6),
            "val_f1_first_2000": round(ref_sub_f1, 6),
        },
        "benchmarks": [
            {
                "variant": "Keras eager model.predict() (1 row)",
                "size_bytes": keras_bytes,
                "size_kb": round(keras_bytes / 1024, 1),
                "size_reduction_pct": 0.0,
                "median_ms": round(eager_med, 3),
                "mean_ms": round(eager_mean, 3),
                "speedup_vs_eager": 1.0,
                "max_abs_diff_2000": 0.0,
                "f1_first_2000": round(ref_sub_f1, 6),
            },
            {
                "variant": "Keras @tf.function call (1 row)",
                "size_bytes": keras_bytes,
                "size_kb": round(keras_bytes / 1024, 1),
                "size_reduction_pct": 0.0,
                "median_ms": round(fast_med, 3),
                "mean_ms": round(fast_mean, 3),
                "speedup_vs_eager": round(eager_med / fast_med, 1),
                "max_abs_diff_2000": 0.0,
                "f1_first_2000": round(ref_sub_f1, 6),
            },
            {
                "variant": "TFLite float32 (1 row)",
                "size_bytes": len(tflite_fp32_bytes),
                "size_kb": round(len(tflite_fp32_bytes) / 1024, 1),
                "size_reduction_pct": round(100 * (1 - len(tflite_fp32_bytes) / keras_bytes), 1),
                "median_ms": round(fp32_med, 3),
                "mean_ms": round(fp32_mean, 3),
                "speedup_vs_eager": round(eager_med / fp32_med, 1),
                "max_abs_diff_2000": round(fp32_max_diff, 8),
                "f1_first_2000": round(fp32_f1, 6),
            },
            {
                "variant": "TFLite dynamic-range quant (1 row)",
                "size_bytes": len(tflite_q_bytes),
                "size_kb": round(len(tflite_q_bytes) / 1024, 1),
                "size_reduction_pct": round(100 * (1 - len(tflite_q_bytes) / keras_bytes), 1),
                "median_ms": round(q_med, 3),
                "mean_ms": round(q_mean, 3),
                "speedup_vs_eager": round(eager_med / q_med, 1),
                "max_abs_diff_2000": round(q_max_diff, 6),
                "f1_first_2000": round(q_f1, 6),
            },
            {
                "variant": "Keras batched predict (batch 256, 2048 rows)",
                "size_bytes": keras_bytes,
                "size_kb": round(keras_bytes / 1024, 1),
                "size_reduction_pct": 0.0,
                "median_ms": round(batch_ms_per_row, 4),
                "mean_ms": round(batch_ms_per_row, 4),
                "speedup_vs_eager": round(eager_med / batch_ms_per_row, 1),
                "max_abs_diff_2000": 0.0,
                "f1_first_2000": round(ref_sub_f1, 6),
            },
        ],
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
