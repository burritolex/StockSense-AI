"""Deterministic chronological sliding-window sequence generation for LSTM datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as DateType

import numpy as np

from backend.ml.exceptions import InsufficientHistoricalDataError, MLDataValidationError


@dataclass(frozen=True)
class SequenceBundle:
    """Chronologically ordered input windows ``X`` and next-day target vector ``y``."""

    X: np.ndarray
    y: np.ndarray
    origin_dates: tuple[DateType, ...]
    target_dates: tuple[DateType, ...]


def generate_time_series_sequences(
    feature_matrix: np.ndarray,
    target_series: np.ndarray,
    dates: Sequence[DateType],
    *,
    sequence_length: int,
) -> SequenceBundle:
    """Build causal sliding windows mapping [t - L + 1 .. t] features to close[t + 1].

    Each sample ``k`` pairs:
    - ``X[k]`` = feature rows ``[k .. k + sequence_length - 1]`` with origin date ``dates[k + sequence_length - 1]``
    - ``y[k]`` = target observation at ``k + sequence_length`` (strictly next chronological trading day)
    """
    if (
        isinstance(sequence_length, bool)
        or not isinstance(sequence_length, int)
        or sequence_length < 1
    ):
        raise MLDataValidationError("sequence_length must be an integer >= 1.")

    features = np.asarray(feature_matrix, dtype=np.float64)
    targets = np.asarray(target_series, dtype=np.float64)

    if features.ndim != 2:
        raise MLDataValidationError("feature_matrix must be a 2D array (rows, features).")
    if targets.ndim != 1:
        raise MLDataValidationError("target_series must be a 1D array (rows,).")

    n_rows, n_features = features.shape
    if n_features < 1:
        raise MLDataValidationError("feature_matrix must contain at least one feature.")
    if targets.shape[0] != n_rows or len(dates) != n_rows:
        raise MLDataValidationError(
            "feature_matrix, target_series, and dates must have identical lengths."
        )
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise MLDataValidationError("Sequence inputs cannot contain NaN or infinite values.")

    date_list = tuple(dates)
    for idx in range(len(date_list) - 1):
        if date_list[idx] >= date_list[idx + 1]:
            raise MLDataValidationError("Dates must be strictly increasing chronologically.")

    if n_rows <= sequence_length:
        raise InsufficientHistoricalDataError(
            f"Need at least {sequence_length + 1} post-warmup trading days to build 1 sequence of length {sequence_length}; got {n_rows}."
        )

    n_samples = n_rows - sequence_length
    # View features[:-1] through sliding_window_view so sample k contains [k : k + L]
    window_view = np.lib.stride_tricks.sliding_window_view(
        features[:-1],
        window_shape=sequence_length,
        axis=0,
    )
    # sliding_window_view appends window axis at the end -> transpose to (samples, L, features)
    X = np.ascontiguousarray(np.swapaxes(window_view, 1, 2), dtype=np.float64)
    y = np.ascontiguousarray(targets[sequence_length:], dtype=np.float64)

    origin_dates = date_list[sequence_length - 1 : n_rows - 1]
    target_dates = date_list[sequence_length:]

    assert X.shape == (n_samples, sequence_length, n_features)
    assert y.shape == (n_samples,)
    assert len(origin_dates) == n_samples and len(target_dates) == n_samples

    return SequenceBundle(
        X=X,
        y=y,
        origin_dates=origin_dates,
        target_dates=target_dates,
    )
