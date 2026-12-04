"""Keras neural-network architectures for hotel-booking cancellation prediction.

This module defines architectures and compilation only. Data loading,
training loops, and evaluation are handled by ``src/data_nn.py``,
``src/train.py``, and ``src/evaluate.py``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from tensorflow import keras
from tensorflow.keras import layers, regularizers


SHALLOW_HIDDEN_UNITS = (32,)
DEEP_HIDDEN_UNITS = (128, 64, 32)
SGD_MOMENTUM = 0.9
SUPPORTED_OPTIMIZERS = ("adam", "sgd", "sgd_momentum")


def _validate_input_dim(input_dim: int) -> int:
    if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim <= 0:
        raise ValueError(f"input_dim must be a positive integer; got {input_dim!r}")
    return input_dim


def _validate_regularization(dropout: float, l2: float) -> None:
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"dropout must be in [0, 1); got {dropout!r}")
    if float(l2) < 0.0:
        raise ValueError(f"l2 must be non-negative; got {l2!r}")


def _build_mlp(
    *,
    name: str,
    input_dim: int,
    hidden_units: Sequence[int],
    dropout: float,
    l2: float,
    use_batchnorm: bool,
) -> keras.Model:
    _validate_input_dim(input_dim)
    _validate_regularization(dropout, l2)
    if not hidden_units or any(int(units) <= 0 for units in hidden_units):
        raise ValueError(f"hidden_units must be positive; got {hidden_units!r}")

    kernel_regularizer = regularizers.l2(float(l2)) if l2 > 0 else None

    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for index, units in enumerate(hidden_units, start=1):
        x = layers.Dense(
            int(units),
            activation="relu",
            kernel_regularizer=kernel_regularizer,
            name=f"dense_{index}",
        )(x)
        if use_batchnorm:
            x = layers.BatchNormalization(name=f"batchnorm_{index}")(x)
        if dropout > 0:
            x = layers.Dropout(float(dropout), name=f"dropout_{index}")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="cancellation_probability")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_shallow_mlp(input_dim: int) -> keras.Model:
    """One hidden layer: Dense(32, relu) -> Dense(1, sigmoid)."""

    return _build_mlp(
        name="shallow_mlp",
        input_dim=input_dim,
        hidden_units=SHALLOW_HIDDEN_UNITS,
        dropout=0.0,
        l2=0.0,
        use_batchnorm=False,
    )


def build_deep_mlp(
    input_dim: int,
    dropout: float = 0.3,
    l2: float = 1e-4,
    use_batchnorm: bool = False,
) -> keras.Model:
    """Three hidden layers (128 -> 64 -> 32) with optional regularization."""

    return _build_mlp(
        name="deep_mlp",
        input_dim=input_dim,
        hidden_units=DEEP_HIDDEN_UNITS,
        dropout=dropout,
        l2=l2,
        use_batchnorm=use_batchnorm,
    )


def build_tuned_mlp(input_dim: int, config: Mapping[str, Any]) -> keras.Model:
    """Build the architecture described by the tuned configuration.

    Supported keys: ``hidden_units``, ``dropout``, ``l2``, ``use_batchnorm``.
    """

    hidden_units = config.get("hidden_units", DEEP_HIDDEN_UNITS)
    return _build_mlp(
        name=str(config.get("name", "tuned_mlp")),
        input_dim=input_dim,
        hidden_units=hidden_units,
        dropout=float(config.get("dropout", 0.0)),
        l2=float(config.get("l2", 0.0)),
        use_batchnorm=bool(config.get("use_batchnorm", False)),
    )


def build_model_from_config(config: Mapping[str, Any]) -> keras.Model:
    """Dispatch to the builder named by ``config["architecture"]``."""

    architecture = str(config.get("architecture", "")).strip().lower()
    input_dim = config.get("input_dim")

    if architecture == "shallow":
        return build_shallow_mlp(input_dim)
    if architecture == "deep":
        return build_deep_mlp(
            input_dim,
            dropout=float(config.get("dropout", 0.3)),
            l2=float(config.get("l2", 1e-4)),
            use_batchnorm=bool(config.get("use_batchnorm", False)),
        )
    if architecture == "tuned":
        return build_tuned_mlp(input_dim, config)
    raise ValueError(
        f"Unknown architecture {architecture!r}; expected one of "
        "'shallow', 'deep', 'tuned'."
    )


def _make_optimizer(optimizer: str, learning_rate: float) -> keras.optimizers.Optimizer:
    key = str(optimizer).strip().lower().replace("+", "_").replace(" ", "_")
    if key == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    if key == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate)
    if key in {"sgd_momentum", "sgd_momentum_0.9", "momentum_sgd"}:
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=SGD_MOMENTUM)
    raise ValueError(
        f"Unsupported optimizer {optimizer!r}; expected one of "
        f"{SUPPORTED_OPTIMIZERS} (momentum is fixed at {SGD_MOMENTUM})."
    )


def compile_model(
    model: keras.Model,
    optimizer: str = "adam",
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Compile for binary cancellation prediction.

    ``optimizer`` accepts ``"adam"``, ``"sgd"``, or ``"sgd_momentum"``
    (SGD with momentum 0.9).
    """

    if float(learning_rate) <= 0:
        raise ValueError(f"learning_rate must be positive; got {learning_rate!r}")

    model.compile(
        optimizer=_make_optimizer(optimizer, float(learning_rate)),
        loss=keras.losses.BinaryCrossentropy(name="binary_crossentropy"),
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def count_parameters(model: keras.Model) -> int:
    """Print and return the total (trainable + non-trainable) parameter count."""

    total = int(model.count_params())
    trainable = sum(math.prod(weight.shape) for weight in model.trainable_weights)
    print(
        f"{model.name}: {total:,} parameters "
        f"({trainable:,} trainable, {total - trainable:,} non-trainable)"
    )
    return total
