"""Stock-agnostic, scale-invariant feature pipeline for shared multi-stock LSTM research (Phase 6.2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as DateType

import numpy as np
import pandas as pd

from backend.data.exceptions import DataValidationError
from backend.indicators import compute_technical_indicators
from backend.ml.config import DEFAULT_SEQUENCE_LENGTH, StockIdentity
from backend.ml.exceptions import (
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
)
from backend.ml.preprocessing import (
    _coerce_numeric_series,
    compute_next_day_pct_returns,
    validate_ohlcv_dataframe,
)
from backend.ml.sequences import generate_time_series_sequences

VOLUME_BASELINE_WINDOW = 20

SCALE_INVARIANT_FEATURE_COLUMNS: tuple[str, ...] = (
    "pct_return_1d",
    "open_gap_return",
    "intraday_range_rel",
    "open_close_rel",
    "close_to_sma20_rel",
    "close_to_sma50_rel",
    "rsi_14_norm",
    "macd_rel",
    "macd_signal_rel",
    "macd_hist_rel",
    "rel_log_volume_20",
)

_ALLOWED_SCALE_INVARIANT_SET: frozenset[str] = frozenset(SCALE_INVARIANT_FEATURE_COLUMNS)


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MLConfigurationError(f"{name} must be an integer >= 1.")
    return value


@dataclass(frozen=True)
class SharedFeatureConfig:
    """Configuration for stock-agnostic scale-invariant feature and sequence construction."""

    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    feature_columns: tuple[str, ...] = SCALE_INVARIANT_FEATURE_COLUMNS
    volume_window: int = VOLUME_BASELINE_WINDOW

    def __post_init__(self) -> None:
        _validate_positive_int(self.sequence_length, "sequence_length")
        _validate_positive_int(self.volume_window, "volume_window")
        if not self.feature_columns:
            raise MLConfigurationError("feature_columns cannot be empty.")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise MLConfigurationError("feature_columns cannot contain duplicate feature names.")
        unsupported = [
            col for col in self.feature_columns if col not in _ALLOWED_SCALE_INVARIANT_SET
        ]
        if unsupported:
            raise MLConfigurationError(
                "SharedFeatureConfig only allows scale-invariant features; "
                f"unsupported column(s): {', '.join(unsupported)}."
            )


@dataclass(frozen=True)
class StockScaleInvariantSequences:
    """Isolated scale-invariant sequence bundle for one equity with origin-close metadata."""

    stock_key: str
    issuer_symbol: str
    exchange: str
    feature_columns: tuple[str, ...]
    sequence_length: int
    X: np.ndarray
    y: np.ndarray
    origin_closes: np.ndarray
    origin_dates: tuple[DateType, ...]
    target_dates: tuple[DateType, ...]
    raw_row_count: int
    warmup_rows_dropped: int
    usable_row_count: int

    @property
    def sample_count(self) -> int:
        return int(self.y.shape[0])


@dataclass(frozen=True)
class MultiStockSequencePanel:
    """Pooled multi-stock sequences concatenated strictly after per-stock window generation."""

    feature_columns: tuple[str, ...]
    sequence_length: int
    X: np.ndarray
    y: np.ndarray
    origin_closes: np.ndarray
    origin_dates: tuple[DateType, ...]
    target_dates: tuple[DateType, ...]
    stock_keys: tuple[str, ...]
    issuer_symbols: tuple[str, ...]
    exchanges: tuple[str, ...]
    included_stock_keys: tuple[str, ...]
    skipped_stocks: dict[str, str]

    @property
    def sample_count(self) -> int:
        return int(self.y.shape[0])


def compute_relative_log_volume(
    volume: pd.Series,
    window: int = VOLUME_BASELINE_WINDOW,
) -> pd.Series:
    """Compute a causal, strictly scale-invariant relative log-volume ratio.

    For each row ``t >= window - 1``:
    - Let ``pos_mean_t`` be the arithmetic mean of strictly positive volumes (``V > 0``)
      in the causal rolling window ``[t - window + 1 .. t]``.
    - If ``V_t == 0`` (or no positive volume exists in the window), return ``0.0``.
    - Otherwise return ``ln(V_t / pos_mean_t)``.

    Because any positive constant scale factor ``gamma > 0`` cancels identically in
    ``(gamma * V_t) / (gamma * pos_mean_t)`` while zero values remain ``0``, this feature is
    exact under arbitrary positive volume scaling.
    """
    _validate_positive_int(window, "window")
    if not isinstance(volume, pd.Series):
        raise MLDataValidationError("Volume input must be a pandas Series.")
    if volume.empty:
        raise MLDataValidationError("Volume series cannot be empty.")

    numeric = _coerce_numeric_series(volume, "volume")
    if (numeric < 0.0).any():
        raise MLDataValidationError("Column 'volume' cannot contain negative values.")

    arr = numeric.to_numpy(dtype=np.float64)
    result = pd.Series(float("nan"), index=volume.index, dtype="float64")
    if len(arr) < window:
        return result

    pos_values = np.where(arr > 0.0, arr, 0.0)
    pos_counts = (arr > 0.0).astype(np.float64)

    pos_sum_roll = (
        pd.Series(pos_values, index=volume.index, dtype="float64")
        .rolling(window=window, min_periods=window)
        .sum()
        .to_numpy(dtype=np.float64)
    )
    pos_count_roll = (
        pd.Series(pos_counts, index=volume.index, dtype="float64")
        .rolling(window=window, min_periods=window)
        .sum()
        .to_numpy(dtype=np.float64)
    )

    out_vals = np.full(len(arr), float("nan"), dtype=np.float64)
    valid_window = np.arange(len(arr)) >= (window - 1)
    out_vals[valid_window & (arr == 0.0)] = 0.0

    active = valid_window & (arr > 0.0) & (pos_count_roll > 0.0) & (pos_sum_roll > 0.0)
    pos_mean = np.empty_like(arr)
    pos_mean[active] = pos_sum_roll[active] / pos_count_roll[active]
    out_vals[active] = np.log(arr[active] / pos_mean[active])

    result.iloc[:] = out_vals
    return result


def compute_scale_invariant_features(
    df: pd.DataFrame,
    *,
    config: SharedFeatureConfig | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Validate single-stock OHLCV, compute causal scale-invariant features, and trim warm-up rows.

    Returns ``(usable_df, raw_row_count, warmup_rows_dropped)``. ``usable_df`` retains ``date``
    and ``close`` (exclusively for next-day return targets and ``origin_closes`` extraction)
    alongside all requested scale-invariant columns.
    """
    cfg = config or SharedFeatureConfig()
    validated = validate_ohlcv_dataframe(df)
    raw_row_count = len(validated)

    try:
        enriched = compute_technical_indicators(validated)
    except DataValidationError as exc:
        raise MLDataValidationError(str(exc)) from exc

    open_s = enriched["open"].astype("float64")
    high_s = enriched["high"].astype("float64")
    low_s = enriched["low"].astype("float64")
    close_s = enriched["close"].astype("float64")
    prev_close_s = close_s.shift(1)

    feature_data: dict[str, pd.Series] = {
        "pct_return_1d": (close_s - prev_close_s) / prev_close_s,
        "open_gap_return": (open_s - prev_close_s) / prev_close_s,
        "intraday_range_rel": (high_s - low_s) / close_s,
        "open_close_rel": (close_s - open_s) / open_s,
        "close_to_sma20_rel": (close_s - enriched["sma_20"].astype("float64"))
        / enriched["sma_20"].astype("float64"),
        "close_to_sma50_rel": (close_s - enriched["sma_50"].astype("float64"))
        / enriched["sma_50"].astype("float64"),
        "rsi_14_norm": enriched["rsi_14"].astype("float64") / 100.0,
        "macd_rel": enriched["macd"].astype("float64") / close_s,
        "macd_signal_rel": enriched["macd_signal"].astype("float64") / close_s,
        "macd_hist_rel": enriched["macd_histogram"].astype("float64") / close_s,
        "rel_log_volume_20": compute_relative_log_volume(
            enriched["volume"], window=cfg.volume_window
        ),
    }

    out_frame = pd.DataFrame(
        {"date": enriched["date"], "close": close_s},
        index=enriched.index,
    )
    for col in cfg.feature_columns:
        out_frame[col] = feature_data[col]

    complete_mask = out_frame[list(cfg.feature_columns)].notna().all(axis=1)
    if not complete_mask.any():
        raise InsufficientHistoricalDataError(
            f"Insufficient historical data ({raw_row_count} row(s)): unable to complete "
            "scale-invariant feature warm-up."
        )

    first_valid_pos = int(np.flatnonzero(complete_mask.to_numpy())[0])
    usable = out_frame.iloc[first_valid_pos:].reset_index(drop=True)
    warmup_rows_dropped = first_valid_pos

    feature_matrix = usable[list(cfg.feature_columns)].to_numpy(dtype=np.float64)
    close_values = usable["close"].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_matrix).all() or not np.isfinite(close_values).all():
        raise MLDataValidationError(
            "Post-warmup scale-invariant feature matrix contains NaN or infinite values."
        )

    return usable, raw_row_count, warmup_rows_dropped


def build_stock_scale_invariant_sequences(
    df: pd.DataFrame,
    *,
    symbol: str,
    exchange: str | None = None,
    config: SharedFeatureConfig | None = None,
) -> StockScaleInvariantSequences:
    """Build causal scale-invariant LSTM sequences and origin-close metadata for one stock."""
    cfg = config or SharedFeatureConfig()
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)

    usable_df, raw_row_count, warmup_dropped = compute_scale_invariant_features(df, config=cfg)
    usable_rows = len(usable_df)
    dates = tuple(pd.Timestamp(d).date() for d in usable_df["date"])
    raw_close = usable_df["close"].to_numpy(dtype=np.float64)
    targets = compute_next_day_pct_returns(raw_close)
    feature_matrix = usable_df[list(cfg.feature_columns)].to_numpy(dtype=np.float64)

    bundle = generate_time_series_sequences(
        feature_matrix,
        targets,
        dates,
        sequence_length=cfg.sequence_length,
    )
    origin_closes = np.ascontiguousarray(
        raw_close[cfg.sequence_length - 1 : usable_rows - 1],
        dtype=np.float64,
    )

    if origin_closes.shape != bundle.y.shape or not np.isfinite(origin_closes).all():
        raise MLDataValidationError(
            f"Origin close metadata invalid or misaligned for '{identity.model_key}'."
        )

    return StockScaleInvariantSequences(
        stock_key=identity.model_key,
        issuer_symbol=identity.symbol,
        exchange=identity.exchange,
        feature_columns=cfg.feature_columns,
        sequence_length=cfg.sequence_length,
        X=bundle.X,
        y=bundle.y,
        origin_closes=origin_closes,
        origin_dates=bundle.origin_dates,
        target_dates=bundle.target_dates,
        raw_row_count=raw_row_count,
        warmup_rows_dropped=warmup_dropped,
        usable_row_count=usable_rows,
    )


def build_multi_stock_sequence_panel(
    stock_frames: Sequence[tuple[str, str | None, pd.DataFrame]],
    *,
    config: SharedFeatureConfig | None = None,
    skip_insufficient: bool = False,
) -> MultiStockSequencePanel:
    """Build and pool sequences across multiple stocks without crossing stock boundaries.

    Each entry in ``stock_frames`` is ``(symbol, exchange, ohlcv_df)``. Features, warm-up
    trimming, and sliding windows are computed per stock before concatenation.
    """
    if not stock_frames:
        raise MLDataValidationError("stock_frames cannot be empty.")

    cfg = config or SharedFeatureConfig()
    per_stock_bundles: list[StockScaleInvariantSequences] = []
    seen_keys: set[str] = set()
    skipped_stocks: dict[str, str] = {}

    for symbol, exchange, df in stock_frames:
        identity = StockIdentity.from_symbol(symbol, exchange=exchange)
        if identity.model_key in seen_keys:
            raise MLDataValidationError(
                f"Duplicate stock entry '{identity.model_key}' in stock_frames."
            )
        seen_keys.add(identity.model_key)

        try:
            seq_bundle = build_stock_scale_invariant_sequences(
                df,
                symbol=identity.symbol,
                exchange=identity.exchange,
                config=cfg,
            )
        except InsufficientHistoricalDataError as exc:
            if not skip_insufficient:
                raise
            skipped_stocks[identity.model_key] = str(exc)
            continue

        per_stock_bundles.append(seq_bundle)

    if not per_stock_bundles:
        raise InsufficientHistoricalDataError(
            "No stocks produced valid scale-invariant sequences."
        )

    X_all = np.ascontiguousarray(
        np.concatenate([b.X for b in per_stock_bundles], axis=0), dtype=np.float64
    )
    y_all = np.ascontiguousarray(
        np.concatenate([b.y for b in per_stock_bundles], axis=0), dtype=np.float64
    )
    origin_closes_all = np.ascontiguousarray(
        np.concatenate([b.origin_closes for b in per_stock_bundles], axis=0),
        dtype=np.float64,
    )

    origin_dates_all = tuple(d for b in per_stock_bundles for d in b.origin_dates)
    target_dates_all = tuple(d for b in per_stock_bundles for d in b.target_dates)
    stock_keys_all = tuple(b.stock_key for b in per_stock_bundles for _ in range(b.sample_count))
    issuer_symbols_all = tuple(
        b.issuer_symbol for b in per_stock_bundles for _ in range(b.sample_count)
    )
    exchanges_all = tuple(b.exchange for b in per_stock_bundles for _ in range(b.sample_count))
    included_keys = tuple(b.stock_key for b in per_stock_bundles)

    return MultiStockSequencePanel(
        feature_columns=cfg.feature_columns,
        sequence_length=cfg.sequence_length,
        X=X_all,
        y=y_all,
        origin_closes=origin_closes_all,
        origin_dates=origin_dates_all,
        target_dates=target_dates_all,
        stock_keys=stock_keys_all,
        issuer_symbols=issuer_symbols_all,
        exchanges=exchanges_all,
        included_stock_keys=included_keys,
        skipped_stocks=skipped_stocks,
    )
