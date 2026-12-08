"""OHLCV validation, Phase 3 feature preparation, and stock-isolated scalers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backend.data.exceptions import DataValidationError
from backend.indicators import compute_technical_indicators
from backend.ml.config import MARKET_FEATURE_COLUMNS, MLDatasetConfig, StockIdentity
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLDataValidationError,
    ScalerUsageError,
)

_REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ("date", *MARKET_FEATURE_COLUMNS)


def _contains_booleans(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_bool_dtype(series)
        or series.map(lambda value: isinstance(value, (bool, np.bool_))).any()
    )


def _coerce_numeric_series(series: pd.Series, column_name: str) -> pd.Series:
    """Validate and convert a Series to finite float64, rejecting booleans and NaNs."""
    if _contains_booleans(series):
        raise MLDataValidationError(f"Column '{column_name}' cannot contain boolean values.")

    try:
        numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    except (TypeError, ValueError) as exc:
        raise MLDataValidationError(
            f"Column '{column_name}' must contain numeric values."
        ) from exc

    if numeric.isna().any():
        raise MLDataValidationError(
            f"Column '{column_name}' contains missing or non-numeric values."
        )
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        raise MLDataValidationError(f"Column '{column_name}' contains infinite values.")
    return numeric


def _coerce_finite_numeric_array(
    values: np.ndarray,
    *,
    expected_ndim: int,
    expected_cols: int | None,
    allow_1d_for_single_col: bool = False,
    context: str,
) -> tuple[np.ndarray, bool]:
    """Validate finite numeric NumPy arrays without booleans or NaN/Inf values."""
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in arr.flat)
    ):
        raise MLDataValidationError(f"{context} cannot contain boolean values.")

    try:
        float_arr = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise MLDataValidationError(f"{context} must contain numeric values.") from exc

    was_1d = float_arr.ndim == 1
    if was_1d and allow_1d_for_single_col and expected_cols == 1:
        float_arr = float_arr.reshape(-1, 1)
    elif float_arr.ndim != expected_ndim:
        raise MLDataValidationError(
            f"{context} must have {expected_ndim} dimensions (got {float_arr.ndim})."
        )

    if float_arr.shape[0] == 0:
        raise MLDataValidationError(f"{context} cannot be empty.")

    if expected_cols is not None and float_arr.shape[1] != expected_cols:
        raise MLDataValidationError(
            f"{context} expected {expected_cols} feature column(s), got {float_arr.shape[1]}."
        )

    if not np.isfinite(float_arr).all():
        raise MLDataValidationError(f"{context} contains NaN or infinite values.")

    return float_arr, was_1d


@dataclass
class StockMinMaxScaler:
    """Leakage-safe Min-Max scaler strictly bound to one StockIdentity and role.

    Follows scikit-learn ``MinMaxScaler`` mathematics (`X_scaled = X * scale_ + min_`),
    refuses refitting once fitted on training observations, and refuses application to a
    mismatched stock identity.
    """

    identity: StockIdentity
    role: str
    feature_names: tuple[str, ...]
    feature_range: tuple[float, float] = (0.0, 1.0)
    is_fitted: bool = field(default=False, init=False)
    data_min_: np.ndarray | None = field(default=None, init=False)
    data_max_: np.ndarray | None = field(default=None, init=False)
    data_range_: np.ndarray | None = field(default=None, init=False)
    scale_: np.ndarray | None = field(default=None, init=False)
    min_: np.ndarray | None = field(default=None, init=False)
    n_samples_seen_: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.role not in {"feature", "target"}:
            raise MLDataValidationError("Scaler role must be 'feature' or 'target'.")
        if not self.feature_names:
            raise MLDataValidationError("Scaler feature_names cannot be empty.")

    def _assert_identity_match(self, identity: StockIdentity | None) -> None:
        if identity is not None and identity.model_key != self.identity.model_key:
            raise ScalerUsageError(
                f"Scaler belongs to '{self.identity.model_key}' and cannot be used for '{identity.model_key}'."
            )

    def fit(
        self,
        values: np.ndarray,
        *,
        identity: StockIdentity | None = None,
    ) -> StockMinMaxScaler:
        """Fit min/max bounds exclusively on training observations (one-shot lock)."""
        if self.is_fitted:
            raise ScalerUsageError(
                f"{self.role.capitalize()} scaler for '{self.identity.model_key}' is already fitted and cannot be refitted."
            )
        self._assert_identity_match(identity)

        arr, _ = _coerce_finite_numeric_array(
            values,
            expected_ndim=2,
            expected_cols=len(self.feature_names),
            context=f"{self.role} fit array",
        )

        data_min = arr.min(axis=0)
        data_max = arr.max(axis=0)
        data_range = data_max - data_min
        safe_range = np.where(data_range == 0.0, 1.0, data_range)

        range_min, range_max = float(self.feature_range[0]), float(self.feature_range[1])
        scale = (range_max - range_min) / safe_range
        min_offset = range_min - data_min * scale

        self.data_min_ = data_min
        self.data_max_ = data_max
        self.data_range_ = data_range
        self.scale_ = scale
        self.min_ = min_offset
        self.n_samples_seen_ = int(arr.shape[0])
        self.is_fitted = True
        return self

    def transform(
        self,
        values: np.ndarray,
        *,
        identity: StockIdentity | None = None,
    ) -> np.ndarray:
        """Transform feature or target observations using training-fitted parameters."""
        if not self.is_fitted or self.scale_ is None or self.min_ is None:
            raise ScalerUsageError(
                f"{self.role.capitalize()} scaler for '{self.identity.model_key}' must be fitted before calling transform()."
            )
        self._assert_identity_match(identity)

        arr, _ = _coerce_finite_numeric_array(
            values,
            expected_ndim=2,
            expected_cols=len(self.feature_names),
            context=f"{self.role} transform array",
        )
        return (arr * self.scale_ + self.min_).astype(np.float64)

    def inverse_transform(
        self,
        scaled_values: np.ndarray,
        *,
        identity: StockIdentity | None = None,
    ) -> np.ndarray:
        """Map scaled predictions or targets back to original INR price scale."""
        if not self.is_fitted or self.scale_ is None or self.min_ is None:
            raise ScalerUsageError(
                f"{self.role.capitalize()} scaler for '{self.identity.model_key}' must be fitted before calling inverse_transform()."
            )
        self._assert_identity_match(identity)

        arr, was_1d = _coerce_finite_numeric_array(
            scaled_values,
            expected_ndim=2,
            expected_cols=len(self.feature_names),
            allow_1d_for_single_col=True,
            context=f"{self.role} inverse_transform array",
        )
        inverted = ((arr - self.min_) / self.scale_).astype(np.float64)
        return inverted.ravel() if was_1d else inverted

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler state as JSON-safe metadata for future model artifacts."""
        if not self.is_fitted:
            raise ScalerUsageError("Cannot serialize an unfitted scaler.")
        return {
            "model_key": self.identity.model_key,
            "exchange": self.identity.exchange,
            "symbol": self.identity.symbol,
            "yahoo_symbol": self.identity.yahoo_symbol,
            "role": self.role,
            "feature_names": list(self.feature_names),
            "feature_range": [float(self.feature_range[0]), float(self.feature_range[1])],
            "n_samples_seen": self.n_samples_seen_,
            "data_min": self.data_min_.tolist() if self.data_min_ is not None else [],
            "data_max": self.data_max_.tolist() if self.data_max_ is not None else [],
            "data_range": self.data_range_.tolist() if self.data_range_ is not None else [],
            "scale": self.scale_.tolist() if self.scale_ is not None else [],
            "min": self.min_.tolist() if self.min_ is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StockMinMaxScaler:
        """Restore a fitted StockMinMaxScaler from serialized metadata."""
        identity = StockIdentity(
            exchange=str(payload["exchange"]),
            symbol=str(payload["symbol"]),
            yahoo_symbol=str(payload["yahoo_symbol"]),
        )
        scaler = cls(
            identity=identity,
            role=str(payload["role"]),
            feature_names=tuple(payload["feature_names"]),
            feature_range=(float(payload["feature_range"][0]), float(payload["feature_range"][1])),
        )
        scaler.n_samples_seen_ = int(payload["n_samples_seen"])
        scaler.data_min_ = np.asarray(payload["data_min"], dtype=np.float64)
        scaler.data_max_ = np.asarray(payload["data_max"], dtype=np.float64)
        scaler.data_range_ = np.asarray(payload["data_range"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        scaler.min_ = np.asarray(payload["min"], dtype=np.float64)
        scaler.is_fitted = True
        return scaler


def validate_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and chronologically sort raw OHLCV data without repairing/interpolating prices."""
    if not isinstance(df, pd.DataFrame):
        raise MLDataValidationError("Input market data must be a pandas DataFrame.")
    if df.empty:
        raise MLDataValidationError("Input market DataFrame cannot be empty.")

    missing_cols = [col for col in _REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise MLDataValidationError(
            f"Missing required OHLCV column(s): {', '.join(missing_cols)}."
        )

    working = df.copy()
    parsed_dates = pd.to_datetime(working["date"], errors="coerce", format="mixed")
    if parsed_dates.isna().any():
        raise MLDataValidationError("Market data contains invalid or missing dates.")
    if parsed_dates.duplicated().any():
        raise MLDataValidationError("Market data contains duplicate trading dates.")
    working["date"] = parsed_dates

    for price_col in ("open", "high", "low", "close"):
        numeric = _coerce_numeric_series(working[price_col], price_col)
        if (numeric <= 0.0).any():
            raise MLDataValidationError(f"Column '{price_col}' must contain strictly positive prices.")
        working[price_col] = numeric

    volume_numeric = _coerce_numeric_series(working["volume"], "volume")
    if (volume_numeric < 0.0).any():
        raise MLDataValidationError("Column 'volume' cannot contain negative values.")
    working["volume"] = volume_numeric

    invalid_envelope = (
        (working["high"] < working["low"])
        | (working["high"] < working["open"])
        | (working["high"] < working["close"])
        | (working["low"] > working["open"])
        | (working["low"] > working["close"])
    )
    if invalid_envelope.any():
        raise MLDataValidationError(
            "Market data violates OHLC envelope invariants (high >= max(open, close) >= low)."
        )

    return working.sort_values("date", kind="mergesort").reset_index(drop=True)


def prepare_feature_dataframe(
    df: pd.DataFrame,
    *,
    config: MLDatasetConfig,
) -> tuple[pd.DataFrame, int, int]:
    """Compute Phase 3 indicators and explicitly strip leading warm-up rows.

    Returns ``(usable_df, raw_row_count, warmup_rows_dropped)``. Never interpolates or
    fabricates missing values.
    """
    validated = validate_ohlcv_dataframe(df)
    raw_row_count = len(validated)

    try:
        enriched = compute_technical_indicators(validated)
    except DataValidationError as exc:
        raise MLDataValidationError(str(exc)) from exc

    missing_features = [col for col in config.feature_columns if col not in enriched.columns]
    if missing_features:
        raise MLDataValidationError(
            f"Missing required feature column(s): {', '.join(missing_features)}."
        )

    feature_frame = enriched[list(config.feature_columns)]
    complete_mask = feature_frame.notna().all(axis=1)
    if not complete_mask.any():
        raise InsufficientHistoricalDataError(
            f"Insufficient historical data ({raw_row_count} row(s)): unable to complete technical indicator warm-up."
        )

    first_valid_pos = int(np.flatnonzero(complete_mask.to_numpy())[0])
    usable = enriched.iloc[first_valid_pos:].reset_index(drop=True)
    warmup_rows_dropped = first_valid_pos

    usable_matrix = usable[list(config.feature_columns)].to_numpy(dtype=np.float64)
    if not np.isfinite(usable_matrix).all():
        raise MLDataValidationError(
            "Post-warmup feature matrix contains missing (NaN) or infinite indicator/price values."
        )

    return usable, raw_row_count, warmup_rows_dropped


def compute_next_day_pct_returns(close_values: np.ndarray) -> np.ndarray:
    """Compute consecutive simple percentage returns ``(Close(t) - Close(t-1)) / Close(t-1)``.

    Index ``0`` has no prior denominator and is set to ``0.0`` (never selected as a sequence target
    because sequences require ``sequence_length >= 1``). All denominators must be strictly positive.
    """
    arr, _ = _coerce_finite_numeric_array(
        close_values,
        expected_ndim=1,
        expected_cols=None,
        context="close_values",
    )
    if arr.shape[0] < 2:
        raise MLDataValidationError("close_values must contain at least 2 observations.")
    if np.any(arr[:-1] <= 0.0):
        raise MLDataValidationError(
            "Cannot compute percentage returns with zero or negative prior closing prices."
        )

    returns = np.zeros(arr.shape[0], dtype=np.float64)
    returns[1:] = (arr[1:] - arr[:-1]) / arr[:-1]
    if not np.isfinite(returns).all():
        raise MLDataValidationError("Computed percentage returns contain NaN or infinite values.")
    return returns


def reconstruct_close_from_pct_return(
    last_close: np.ndarray,
    pct_return: np.ndarray,
) -> np.ndarray:
    """Reconstruct INR closing prices using ``Close(t) * (1 + Predicted_Return(t+1))``."""
    base, _ = _coerce_finite_numeric_array(
        last_close,
        expected_ndim=1,
        expected_cols=None,
        context="last_close",
    )
    ret, _ = _coerce_finite_numeric_array(
        pct_return,
        expected_ndim=1,
        expected_cols=None,
        context="pct_return",
    )
    if base.shape != ret.shape:
        raise MLDataValidationError(
            f"last_close shape {base.shape} must match pct_return shape {ret.shape}."
        )
    if np.any(base <= 0.0):
        raise MLDataValidationError("last_close must contain strictly positive prices.")

    reconstructed = (base * (1.0 + ret)).astype(np.float64)
    if not np.isfinite(reconstructed).all():
        raise MLDataValidationError("Reconstructed closing prices contain NaN or infinite values.")
    return reconstructed
