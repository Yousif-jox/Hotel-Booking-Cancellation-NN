"""Manual training step with tf.GradientTape on the final deep architecture.

Runs a few manual forward/loss/gradient/update steps on a subset of the
training arrays and shows the binary cross-entropy loss decreasing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.models import build_model_from_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual GradientTape training step demo.")
    parser.add_argument("--config", default="experiments/week12/run_configs/deep_adam_1e4.json")
    parser.add_argument("--data-dir", default="experiments/week12/data")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--output", default="report/figures/gradient_tape_loss.png")
    args = parser.parse_args()

    seed = 42
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    X = np.load(Path(args.data_dir) / "X_train.npy").astype(np.float32)[: args.samples]
    y = np.load(Path(args.data_dir) / "y_train.npy").reshape(-1).astype(np.float32)[: args.samples]

    model = build_model_from_config(config)
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate=config["learning_rate"])

    fixed_x = tf.constant(X[: args.batch_size])
    fixed_y = tf.constant(y[: args.batch_size])
    initial_loss = float(loss_fn(fixed_y, model(fixed_x, training=False)).numpy())

    losses = []
    for step in range(args.steps):
        start = (step * args.batch_size) % (len(X) - args.batch_size)
        x_batch = tf.constant(X[start:start + args.batch_size])
        y_batch = tf.constant(y[start:start + args.batch_size])
        with tf.GradientTape() as tape:
            predictions = tf.squeeze(model(x_batch, training=True), axis=-1)
            loss = loss_fn(y_batch, predictions)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        losses.append(float(loss.numpy()))

    final_loss = float(loss_fn(fixed_y, model(fixed_x, training=False)).numpy())
    print(f"Training samples used: {len(X)} | batch size: {args.batch_size} | manual steps: {args.steps}")
    print(f"Loss on fixed batch before training: {initial_loss:.4f}")
    print(f"Loss on fixed batch after {args.steps} manual steps: {final_loss:.4f}")
    print(f"Last mini-batch loss: {losses[-1]:.4f}")
    print(f"Number of trainable tensors updated: {len(model.trainable_variables)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3, linewidth=1)
    ax.set_title("Manual tf.GradientTape training — mini-batch loss")
    ax.set_xlabel("Manual step")
    ax.set_ylabel("Binary cross-entropy loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved loss curve to {output}")


if __name__ == "__main__":
    main()
