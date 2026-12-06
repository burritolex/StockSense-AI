"""Normalization and validation of Yahoo Finance historical OHLCV DataFrames."""

from __future__ import annotations

import pandas as pd

from backend.data.exceptions import DataValidationError

_FIELD_ALIASES: dict[str, str] = {
    "date": "date",
    "datetime": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "volume": "volume",
}

_KNOWN_PRICE_FIELDS = {"open", "high", "low", "close", "adj close", "adj_close", "adjclose", "volume"}
_REQUIRED_CORE_COLUMNS = ("date", "open", "high", "low", "close", "volume")
_PRICE_COLUMNS = ("open", "high", "low", "close")
_ORDERED_OUTPUT_COLUMNS = ("date", "open", "high", "low", "close", "adj_close", "volume")


def _flatten_columns(df: pd.DataFrame, expected_yahoo_symbol: str | None = None) -> pd.DataFrame:
    """Flatten single- or multi-index yfinance columns into canonical snake_case names."""
    if not isinstance(df.columns, pd.MultiIndex):
        renamed = [_FIELD_ALIASES.get(str(col).strip().lower(), str(col).strip().lower()) for col in df.columns]
        result = df.copy()
        result.columns = renamed
        return result

    # Identify which MultiIndex level holds OHLCV field names.
    field_level: int | None = None
    for level_idx in range(df.columns.nlevels):
        level_vals = {str(val).strip().lower() for val in df.columns.get_level_values(level_idx)}
        if len(level_vals & _KNOWN_PRICE_FIELDS) >= 4:
            field_level = level_idx
            break

    if field_level is None:
        raise DataValidationError(
            "Unable to locate OHLCV price columns in MultiIndex DataFrame."
        )

    result = df.copy()
    if expected_yahoo_symbol is not None and df.columns.nlevels > 1:
        ticker_upper = expected_yahoo_symbol.strip().upper()
        other_levels = [idx for idx in range(df.columns.nlevels) if idx != field_level]
        for other_idx in other_levels:
            other_vals = [str(val).strip().upper() for val in result.columns.get_level_values(other_idx)]
            if ticker_upper in other_vals:
                mask = [val == ticker_upper for val in other_vals]
                result = result.loc[:, mask]
                break

    extracted_cols = [
        _FIELD_ALIASES.get(str(val).strip().lower(), str(val).strip().lower())
        for val in result.columns.get_level_values(field_level)
    ]
    if len(set(extracted_cols)) != len(extracted_cols):
        raise DataValidationError(
            "Ambiguous duplicate price columns encountered while flattening MultiIndex DataFrame."
        )

    result.columns = extracted_cols
    return result


def normalize_and_validate_ohlcv(
    raw_df: pd.DataFrame,
    expected_yahoo_symbol: str | None = None,
) -> pd.DataFrame:
    """Normalize raw yfinance DataFrame into a validated ascending OHLCV DataFrame.

    Output columns:
    - date (datetime64, ascending, deduplicated)
    - open, high, low, close (float64, strictly positive)
    - adj_close (float64, included when available with valid values)
    - volume (int64 when integral, non-negative)
    """
    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise DataValidationError("Historical dataset is empty.")

    df = _flatten_columns(raw_df, expected_yahoo_symbol=expected_yahoo_symbol)

    if "date" not in df.columns:
        index_name = str(df.index.name).strip().lower() if df.index.name is not None else "date"
        df = df.reset_index()
        if "date" not in df.columns:
            if index_name in ("date", "datetime", "index") and index_name in df.columns:
                df = df.rename(columns={index_name: "date"})
            elif "index" in df.columns:
                df = df.rename(columns={"index": "date"})
            elif len(df.columns) > 0 and isinstance(raw_df.index, pd.DatetimeIndex):
                df = df.rename(columns={df.columns[0]: "date"})

    missing_core = [col for col in _REQUIRED_CORE_COLUMNS if col not in df.columns]
    if missing_core:
        raise DataValidationError(
            f"Historical dataset is missing required columns: {', '.join(missing_core)}."
        )

    has_adj_close = "adj_close" in df.columns
    selected_cols = list(_ORDERED_OUTPUT_COLUMNS if has_adj_close else _REQUIRED_CORE_COLUMNS)
    df = df[selected_cols].copy()

    # Parse dates, preserving the exchange calendar date without inventing timestamps.
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if getattr(parsed_dates.dt, "tz", None) is not None:
        parsed_dates = parsed_dates.dt.tz_localize(None)
    df["date"] = parsed_dates.dt.normalize()

    for col in _PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if has_adj_close:
        df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce").astype("float64")
        if df["adj_close"].isna().all():
            df = df.drop(columns=["adj_close"])
            has_adj_close = False

    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    # Drop rows with missing core values rather than fabricating prices.
    df = df.dropna(subset=list(_REQUIRED_CORE_COLUMNS))
    if df.empty:
        raise DataValidationError(
            "Historical dataset contains no usable rows after removing missing values."
        )

    # Filter out corrupted non-positive prices, negative volume, or invalid OHLC envelopes.
    valid_mask = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["volume"] >= 0)
        & (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
    )
    df = df.loc[valid_mask].copy()
    if df.empty:
        raise DataValidationError(
            "Historical dataset contains no valid OHLCV market rows after validation."
        )

    # Sort ascending and remove duplicate dates cleanly.
    df = df.sort_values("date", ascending=True, kind="mergesort")
    df = df.drop_duplicates(subset=["date"], keep="last")

    # Preserve integral volume dtype cleanly when possible.
    if (df["volume"] % 1 == 0).all():
        df["volume"] = df["volume"].astype("int64")
    else:
        df["volume"] = df["volume"].astype("float64")

    df = df.reset_index(drop=True)
    return df
