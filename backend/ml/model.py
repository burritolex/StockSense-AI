"""Per-stock TensorFlow/Keras LSTM regression architecture for StockSense AI."""

from __future__ import annotations

import random

import numpy as np

from backend.ml.config import LSTMModelConfig
from backend.ml.exceptions import MLConfigurationError


def set_reproducible_seeds(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow/Keras seeds for reproducible CPU runs."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise MLConfigurationError("random_seed must be an integer >= 0.")

    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_lstm_model(
    sequence_length: int,
    num_features: int,
    config: LSTMModelConfig | None = None,
):
    """Build and compile an LSTM next-day closing-price regression model.

    Supports arbitrary positive lookback windows (e.g., 90 or 60 trading days) and
    ordered feature dimensions without hardcoding sequence lengths.
    """
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
        raise MLConfigurationError("sequence_length must be an integer >= 1.")
    if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features < 1:
        raise MLConfigurationError("num_features must be an integer >= 1.")

    cfg = config or LSTMModelConfig()

    import keras
    from keras import layers, optimizers

    inputs = keras.Input(shape=(sequence_length, num_features), name="market_sequence")
    has_second_lstm = cfg.lstm_units_second is not None

    x = layers.LSTM(
        units=cfg.lstm_units_first,
        return_sequences=has_second_lstm,
        name="lstm_1",
    )(inputs)

    if cfg.dropout_rate > 0.0:
        x = layers.Dropout(rate=float(cfg.dropout_rate), name="dropout_1")(x)

    if cfg.lstm_units_second is not None:
        x = layers.LSTM(
            units=cfg.lstm_units_second,
            return_sequences=False,
            name="lstm_2",
        )(x)
        if cfg.dropout_rate > 0.0:
            x = layers.Dropout(rate=float(cfg.dropout_rate), name="dropout_2")(x)

    outputs = layers.Dense(units=1, activation="linear", name="next_close_prediction")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="stocksense_lstm")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=float(cfg.learning_rate)),
        loss="mse",
        metrics=["mae"],
    )
    return model
