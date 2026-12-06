"""Comprehensive offline tests for Phase 3 technical indicator calculations."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from backend.data.exceptions import DataValidationError
from backend.indicators import (
    INDICATOR_COLUMNS,
    calculate_ema,
    calculate_macd,
    calculate_rsi,
    calculate_sma,
    compute_technical_indicators,
)


def _reference_ema_values(closes: list[float], span: int) -> list[float | None]:
    if len(closes) < span:
        return [None] * len(closes)
    out: list[float | None] = [None] * (span - 1)
    alpha = 2.0 / (span + 1.0)
    prev = sum(closes[:span]) / span
    out.append(prev)
    for price in closes[span:]:
        prev = price * alpha + prev * (1.0 - alpha)
        out.append(prev)
    return out


def _reference_wilder_rsi_values(closes: list[float], period: int = 14) -> list[float | None]:
    if len(closes) <= period:
        return [None] * len(closes)
    out: list[float | None] = [None] * period
    gains: list[float] = []
    losses: list[float] = []
    for idx in range(1, len(closes)):
        diff = closes[idx] - closes[idx - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def _to_rsi(g: float, l: float) -> float:
        if g == 0.0 and l == 0.0:
            return 50.0
        if l == 0.0:
            return 100.0
        if g == 0.0:
            return 0.0
        rs = g / l
        return 100.0 - (100.0 / (1.0 + rs))

    out.append(_to_rsi(avg_gain, avg_loss))
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = ((avg_gain * (period - 1)) + g) / period
        avg_loss = ((avg_loss * (period - 1)) + l) / period
        out.append(_to_rsi(avg_gain, avg_loss))
    return out


def test_sma_20_and_50_against_known_values() -> None:
    closes = [float(100 + i) for i in range(60)]
    series = pd.Series(closes, dtype="float64")

    sma_20 = calculate_sma(series, 20)
    assert sma_20.iloc[:19].isna().all()
    assert sma_20.iloc[19] == pytest.approx(sum(closes[:20]) / 20.0)
    assert sma_20.iloc[25] == pytest.approx(sum(closes[6:26]) / 20.0)
    assert sma_20.iloc[-1] == pytest.approx(sum(closes[40:60]) / 20.0)

    sma_50 = calculate_sma(series, 50)
    assert sma_50.iloc[:49].isna().all()
    assert sma_50.iloc[49] == pytest.approx(sum(closes[:50]) / 50.0)
    assert sma_50.iloc[59] == pytest.approx(sum(closes[10:60]) / 50.0)


def test_ema_12_and_26_against_known_values() -> None:
    closes = [100.0 + ((i * 3) % 11) + (i * 0.5) for i in range(40)]
    series = pd.Series(closes, dtype="float64")

    ema_12 = calculate_ema(series, 12)
    expected_12 = _reference_ema_values(closes, 12)
    assert ema_12.iloc[:11].isna().all()
    for idx in range(11, len(closes)):
        assert ema_12.iloc[idx] == pytest.approx(expected_12[idx], rel=1e-12, abs=1e-12)

    ema_26 = calculate_ema(series, 26)
    expected_26 = _reference_ema_values(closes, 26)
    assert ema_26.iloc[:25].isna().all()
    for idx in range(25, len(closes)):
        assert ema_26.iloc[idx] == pytest.approx(expected_26[idx], rel=1e-12, abs=1e-12)


def test_rsi_14_wilder_smoothing_against_known_values() -> None:
    closes = [
        44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
        45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
        46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
    ]
    series = pd.Series(closes, dtype="float64")
    rsi = calculate_rsi(series, 14)
    expected = _reference_wilder_rsi_values(closes, 14)

    assert rsi.iloc[:14].isna().all()
    for idx in range(14, len(closes)):
        assert rsi.iloc[idx] == pytest.approx(expected[idx], rel=1e-12, abs=1e-12)
    # Exact hand-calculated first 14 changes: total gain = 3.34, total loss = 1.40 -> 70.464135...
    assert rsi.iloc[14] == pytest.approx((3.34 / 4.74) * 100.0, rel=1e-12)
    assert ((rsi.dropna() >= 0.0) & (rsi.dropna() <= 100.0)).all()


def test_rsi_boundaries_and_edge_cases() -> None:
    # Continuous gains -> RSI 100.0
    rising = pd.Series([float(100 + i) for i in range(20)], dtype="float64")
    rsi_rising = calculate_rsi(rising, 14)
    assert rsi_rising.iloc[:14].isna().all()
    assert (rsi_rising.iloc[14:] == 100.0).all()

    # Continuous losses -> RSI 0.0
    falling = pd.Series([float(200 - i) for i in range(20)], dtype="float64")
    rsi_falling = calculate_rsi(falling, 14)
    assert rsi_falling.iloc[:14].isna().all()
    assert (rsi_falling.iloc[14:] == 0.0).all()

    # Unchanged / flat prices -> RSI 50.0
    flat = pd.Series([1500.0] * 20, dtype="float64")
    rsi_flat = calculate_rsi(flat, 14)
    assert rsi_flat.iloc[:14].isna().all()
    assert (rsi_flat.iloc[14:] == 50.0).all()

    # Insufficient observations (<= 14) -> all NaN
    short = pd.Series([float(100 + i) for i in range(14)], dtype="float64")
    rsi_short = calculate_rsi(short, 14)
    assert rsi_short.isna().all()


def test_macd_signal_line_and_histogram_calculations() -> None:
    # Include downtrend then uptrend so MACD crosses zero and tests negative + positive signal values
    closes = [200.0 - i * 1.5 for i in range(25)] + [162.5 + i * 2.0 for i in range(30)]
    series = pd.Series(closes, dtype="float64")
    macd_df = calculate_macd(series)

    ema_12 = _reference_ema_values(closes, 12)
    ema_26 = _reference_ema_values(closes, 26)
    expected_macd: list[float | None] = [
        None if (ema_12[i] is None or ema_26[i] is None) else (ema_12[i] - ema_26[i])  # type: ignore[operator]
        for i in range(len(closes))
    ]
    valid_macd = [val for val in expected_macd[25:] if val is not None]
    signal_tail = _reference_ema_values(valid_macd, 9)
    expected_signal: list[float | None] = [None] * 25 + signal_tail

    assert macd_df["macd"].iloc[:25].isna().all()
    assert macd_df["macd_signal"].iloc[:33].isna().all()
    assert macd_df["macd_histogram"].iloc[:33].isna().all()

    # Confirm negative MACD values exist in this synthetic trajectory and are handled properly
    assert macd_df["macd"].iloc[25] < 0.0

    for idx in range(25, len(closes)):
        assert macd_df["macd"].iloc[idx] == pytest.approx(expected_macd[idx], rel=1e-12, abs=1e-12)
    for idx in range(33, len(closes)):
        assert macd_df["macd_signal"].iloc[idx] == pytest.approx(
            expected_signal[idx], rel=1e-12, abs=1e-12
        )
        assert macd_df["macd_histogram"].iloc[idx] == pytest.approx(
            expected_macd[idx] - expected_signal[idx],  # type: ignore[operator]
            rel=1e-12,
            abs=1e-12,
        )


def test_compute_indicators_sorts_shuffled_input_and_preserves_original_df() -> None:
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    closes = [1000.0 + i * 3.5 + ((i % 5) - 2) * 4.0 for i in range(60)]
    sorted_df = pd.DataFrame(
        {
            "date": dates,
            "open": [c - 2.0 for c in closes],
            "high": [c + 5.0 for c in closes],
            "low": [c - 5.0 for c in closes],
            "close": closes,
            "volume": [100000 + i for i in range(60)],
        }
    )
    shuffled_df = sorted_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuffled_snapshot = shuffled_df.copy(deep=True)

    expected_result = compute_technical_indicators(sorted_df)
    shuffled_result = compute_technical_indicators(shuffled_df)

    # Original caller DataFrame must remain untouched
    pd.testing.assert_frame_equal(shuffled_df, shuffled_snapshot)
    assert expected_result["date"].is_monotonic_increasing
    pd.testing.assert_frame_equal(shuffled_result, expected_result)


@pytest.mark.parametrize(
    "bad_df",
    [
        pd.DataFrame(),
        pd.DataFrame({"date": ["2025-01-02"], "open": [100.0]}),
        pd.DataFrame({"close": [100.0]}),
        pd.DataFrame({"date": ["not-a-date"], "close": [100.0]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-02"], "close": [100.0, 101.0]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [100.0, "abc"]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [100.0, float("nan")]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [100.0, math.inf]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [100.0, 0.0]}),
        pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [100.0, -25.0]}),
    ],
)
def test_compute_indicators_rejects_missing_invalid_and_non_numeric_inputs(
    bad_df: pd.DataFrame,
) -> None:
    with pytest.raises(DataValidationError):
        compute_technical_indicators(bad_df)


def test_insufficient_history_keeps_nan_instead_of_zero() -> None:
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    df = pd.DataFrame({"date": dates, "close": [500.0 + i for i in range(10)]})
    result = compute_technical_indicators(df)

    for col in INDICATOR_COLUMNS:
        assert result[col].isna().all()


def test_no_look_ahead_bias_when_future_prices_change() -> None:
    dates = pd.date_range("2025-01-01", periods=70, freq="B")
    closes_base = [1200.0 + i * 2.0 + ((i * 7) % 13) for i in range(70)]
    closes_future_shock = closes_base[:55] + [c * 3.0 for c in closes_base[55:]]

    df_base = pd.DataFrame({"date": dates, "close": closes_base})
    df_shock = pd.DataFrame({"date": dates, "close": closes_future_shock})

    ind_base = compute_technical_indicators(df_base)
    ind_shock = compute_technical_indicators(df_shock)

    prefix_cols = ["date", "close", *INDICATOR_COLUMNS]
    pd.testing.assert_frame_equal(
        ind_base.iloc[:55][prefix_cols],
        ind_shock.iloc[:55][prefix_cols],
    )


def test_invalid_indicator_parameters_rejected() -> None:
    series = pd.Series([100.0 + i for i in range(60)], dtype="float64")

    with pytest.raises(DataValidationError):
        calculate_sma(series, 0)
    with pytest.raises(DataValidationError):
        calculate_ema(series, 0)
    with pytest.raises(DataValidationError):
        calculate_rsi(series, 0)
    with pytest.raises(DataValidationError):
        calculate_macd(series, fast_span=12, slow_span=12)
    with pytest.raises(DataValidationError):
        calculate_macd(series, fast_span=26, slow_span=12)


def test_boolean_and_mixed_boolean_close_prices_rejected() -> None:
    bool_series = pd.Series([True, True, True])
    mixed_series = pd.Series([100.0, True, 102.0], dtype=object)
    bool_df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=3, freq="B"),
            "close": bool_series,
        }
    )

    with pytest.raises(DataValidationError):
        calculate_sma(bool_series, 2)
    with pytest.raises(DataValidationError):
        calculate_ema(mixed_series, 2)
    with pytest.raises(DataValidationError):
        calculate_rsi(mixed_series, 2)
    with pytest.raises(DataValidationError):
        calculate_macd(bool_series)
    with pytest.raises(DataValidationError):
        compute_technical_indicators(bool_df)
