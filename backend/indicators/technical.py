"""Technical indicator calculations for StockSense AI (Phase 3).

Methodology & Warm-Up Behavior
------------------------------
All indicators operate strictly causally on chronologically ordered daily closing
prices (zero look-ahead bias) and preserve full floating-point precision at the
calculation layer, leaving insufficient warm-up rows as ``NaN`` (never zero-filled):

- **SMA (20, 50):** Arithmetic rolling mean over ``window`` closing prices
  (first ``window - 1`` rows are ``NaN``).
- **EMA (12, 26):** Causal exponential moving average with ``alpha = 2 / (span + 1)``,
  seeded at index ``span - 1`` with the initial ``span``-period SMA and updated via
  ``ewm(span=span, adjust=False)`` (first ``span - 1`` rows are ``NaN``).
- **RSI (14):** Wilder's smoothing (``alpha = 1 / period``) applied to positive/negative
  close-to-close deltas after seeding at index ``period`` with the arithmetic average
  of the first ``period`` gains and losses (first ``period`` rows are ``NaN``).
  Zero average loss with positive gain yields ``100.0``; zero average gain with
  positive loss yields ``0.0``; zero gain and zero loss yields ``50.0``.
- **MACD (12, 26, 9):**
  - ``macd`` = ``EMA(12) - EMA(26)`` (valid from index ``slow_span - 1`` = 25).
  - ``macd_signal`` = SMA-seeded ``EMA(9)`` of the valid ``macd`` series (valid from
    index ``slow_span + signal_span - 2`` = 33).
  - ``macd_histogram`` = ``macd - macd_signal`` (valid from index 33).
"""

from __future__ import annotations

import math

import pandas as pd

from backend.data.exceptions import DataValidationError

SMA_SHORT_WINDOW = 20
SMA_LONG_WINDOW = 50
EMA_FAST_SPAN = 12
EMA_SLOW_SPAN = 26
RSI_PERIOD = 14
MACD_FAST_SPAN = 12
MACD_SLOW_SPAN = 26
MACD_SIGNAL_SPAN = 9

INDICATOR_COLUMNS: tuple[str, ...] = (
    "sma_20",
    "sma_50",
    "ema_12",
    "ema_26",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_histogram",
)


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DataValidationError(f"{name} must be an integer >= {minimum}.")
    return value


def _validate_close_series(close: pd.Series) -> pd.Series:
    """Validate and coerce close prices to finite positive float64 Series."""
    if not isinstance(close, pd.Series):
        raise DataValidationError("Close price input must be a pandas Series.")
    if close.empty:
        raise DataValidationError("Close price series cannot be empty.")
    if pd.api.types.is_bool_dtype(close) or close.map(lambda v: isinstance(v, bool)).any():
        raise DataValidationError("Close prices cannot contain boolean values.")

    try:
        numeric = pd.to_numeric(close, errors="coerce").astype("float64")
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Close prices must contain numeric values.") from exc

    if numeric.isna().any():
        raise DataValidationError("Close prices contain missing or non-numeric values.")
    if not numeric.map(math.isfinite).all():
        raise DataValidationError("Close prices must contain only finite values.")
    if (numeric <= 0.0).any():
        raise DataValidationError("Close prices must be strictly positive.")
    return numeric


def _compute_sma_seeded_ema(series: pd.Series, span: int) -> pd.Series:
    """Compute a causal SMA-seeded EMA for any finite float64 series (allows <= 0 values)."""
    result = pd.Series(float("nan"), index=series.index, dtype="float64")
    if len(series) < span:
        return result

    seed = float(series.iloc[:span].mean())
    tail = pd.concat(
        [
            pd.Series([seed], index=[series.index[span - 1]], dtype="float64"),
            series.iloc[span:].astype("float64"),
        ]
    )
    ema_tail = tail.ewm(span=span, adjust=False).mean().astype("float64")
    result.iloc[span - 1 :] = ema_tail.to_numpy()
    return result


def calculate_sma(close: pd.Series, window: int) -> pd.Series:
    """Calculate Simple Moving Average over ``window`` closing prices."""
    _validate_positive_int(window, "window", minimum=1)
    series = _validate_close_series(close)
    return series.rolling(window=window, min_periods=window).mean().astype("float64")


def calculate_ema(close: pd.Series, span: int) -> pd.Series:
    """Calculate causal SMA-seeded Exponential Moving Average over ``span`` closing prices."""
    _validate_positive_int(span, "span", minimum=1)
    series = _validate_close_series(close)
    return _compute_sma_seeded_ema(series, span)


def calculate_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Calculate Wilder's Relative Strength Index (RSI) within [0.0, 100.0]."""
    _validate_positive_int(period, "period", minimum=1)
    series = _validate_close_series(close)

    result = pd.Series(float("nan"), index=series.index, dtype="float64")
    if len(series) <= period:
        return result

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    seed_gain = float(gain.iloc[1 : period + 1].mean())
    seed_loss = float(loss.iloc[1 : period + 1].mean())

    gain_tail = pd.concat(
        [
            pd.Series([seed_gain], index=[series.index[period]], dtype="float64"),
            gain.iloc[period + 1 :].astype("float64"),
        ]
    )
    loss_tail = pd.concat(
        [
            pd.Series([seed_loss], index=[series.index[period]], dtype="float64"),
            loss.iloc[period + 1 :].astype("float64"),
        ]
    )

    avg_gain = gain_tail.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss_tail.ewm(alpha=1.0 / period, adjust=False).mean()

    rsi_values: list[float] = []
    for g, l in zip(avg_gain.tolist(), avg_loss.tolist()):
        if g == 0.0 and l == 0.0:
            rsi_values.append(50.0)
        elif l == 0.0:
            rsi_values.append(100.0)
        elif g == 0.0:
            rsi_values.append(0.0)
        else:
            rs = g / l
            val = 100.0 - (100.0 / (1.0 + rs))
            rsi_values.append(min(100.0, max(0.0, val)))

    result.iloc[period:] = rsi_values
    return result


def calculate_macd(
    close: pd.Series,
    fast_span: int = MACD_FAST_SPAN,
    slow_span: int = MACD_SLOW_SPAN,
    signal_span: int = MACD_SIGNAL_SPAN,
) -> pd.DataFrame:
    """Calculate MACD line, signal line, and histogram without look-ahead bias."""
    _validate_positive_int(fast_span, "fast_span", minimum=1)
    _validate_positive_int(slow_span, "slow_span", minimum=1)
    _validate_positive_int(signal_span, "signal_span", minimum=1)
    if slow_span <= fast_span:
        raise DataValidationError("slow_span must be greater than fast_span.")

    series = _validate_close_series(close)
    ema_fast = _compute_sma_seeded_ema(series, fast_span)
    ema_slow = _compute_sma_seeded_ema(series, slow_span)
    macd_line = (ema_fast - ema_slow).astype("float64")

    signal_line = pd.Series(float("nan"), index=series.index, dtype="float64")
    if len(series) >= slow_span + signal_span - 1:
        valid_macd = macd_line.iloc[slow_span - 1 :].astype("float64")
        signal_tail = _compute_sma_seeded_ema(valid_macd, signal_span)
        signal_line.iloc[slow_span - 1 :] = signal_tail.to_numpy()

    histogram = (macd_line - signal_line).astype("float64")
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_histogram": histogram,
        },
        index=series.index,
    )


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Sort OHLCV rows chronologically and compute Phase 3 technical indicators.

    Requires columns ``date`` and ``close``; preserves any additional OHLCV columns
    (e.g. ``open``, ``high``, ``low``, ``adj_close``, ``volume``) without mutating ``df``.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input market data must be a pandas DataFrame.")
    if df.empty:
        raise DataValidationError("Input market DataFrame cannot be empty.")

    required = {"date", "close"}
    missing = required - set(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise DataValidationError(f"Missing required column(s) for indicators: {missing_str}.")

    working = df.copy()
    parsed_dates = pd.to_datetime(working["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise DataValidationError("Input market data contains invalid or missing dates.")
    if parsed_dates.duplicated().any():
        raise DataValidationError("Input market data contains duplicate dates.")

    working["date"] = parsed_dates
    working["close"] = _validate_close_series(working["close"])

    working = working.sort_values("date", kind="mergesort").reset_index(drop=True)
    close_series = working["close"]

    working["sma_20"] = calculate_sma(close_series, SMA_SHORT_WINDOW)
    working["sma_50"] = calculate_sma(close_series, SMA_LONG_WINDOW)
    working["ema_12"] = calculate_ema(close_series, EMA_FAST_SPAN)
    working["ema_26"] = calculate_ema(close_series, EMA_SLOW_SPAN)
    working["rsi_14"] = calculate_rsi(close_series, RSI_PERIOD)

    macd_df = calculate_macd(
        close_series,
        fast_span=MACD_FAST_SPAN,
        slow_span=MACD_SLOW_SPAN,
        signal_span=MACD_SIGNAL_SPAN,
    )
    working["macd"] = macd_df["macd"]
    working["macd_signal"] = macd_df["macd_signal"]
    working["macd_histogram"] = macd_df["macd_histogram"]
    return working
