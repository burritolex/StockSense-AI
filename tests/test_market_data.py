"""Automated tests for Phase 2.1 Indian stock market historical data collection."""

from __future__ import annotations

import json
import threading
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yfinance as yf
from curl_cffi.requests.exceptions import HTTPError as CurlHTTPError
from requests.exceptions import HTTPError as RequestsHTTPError
from yfinance.exceptions import (
    YFDataException,
    YFInvalidPeriodError,
    YFPricesMissingError,
    YFRateLimitError,
    YFTzMissingError,
)

from backend.data import (
    DataValidationError,
    IndianExchange,
    InvalidDateRangeError,
    InvalidIntervalError,
    InvalidSymbolError,
    NoHistoricalDataError,
    SymbolNotFoundError,
    UnsupportedExchangeError,
    UpstreamDataError,
    fetch_historical_data,
    normalize_and_validate_ohlcv,
    normalize_indian_symbol,
)
from backend.data.yahoo_service import _yfinance_raise_exceptions


def _sample_single_index_df() -> pd.DataFrame:
    dates = pd.to_datetime(["2025-01-03", "2025-01-01", "2025-01-02"])
    return pd.DataFrame(
        {
            "Open": [2510.0, 2480.0, 2495.5],
            "High": [2530.0, 2500.0, 2515.0],
            "Low": [2490.0, 2470.0, 2488.0],
            "Close": [2522.4, 2492.1, 2508.7],
            "Adj Close": [2520.0, 2490.0, 2506.5],
            "Volume": [5400100, 4100200, 4800300],
        },
        index=pd.Index(dates, name="Date"),
    )


def _sample_multi_index_df(ticker: str = "RELIANCE.NS", field_first: bool = True) -> pd.DataFrame:
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if field_first:
        columns = pd.MultiIndex.from_tuples([(f, ticker) for f in fields], names=["Price", "Ticker"])
    else:
        columns = pd.MultiIndex.from_tuples([(ticker, f) for f in fields], names=["Ticker", "Price"])
    data = [
        [2495.5, 2515.0, 2488.0, 2508.7, 2506.5, 4800300],
        [2510.0, 2530.0, 2490.0, 2522.4, 2520.0, 5400100],
    ]
    return pd.DataFrame(data, index=pd.Index(dates, name="Date"), columns=columns)


def test_normalize_indian_symbol_nse_and_bse() -> None:
    nse_bare = normalize_indian_symbol("reliance", exchange="NSE")
    assert nse_bare.base_symbol == "RELIANCE"
    assert nse_bare.exchange == IndianExchange.NSE
    assert nse_bare.yahoo_symbol == "RELIANCE.NS"

    nse_suffixed = normalize_indian_symbol("RELIANCE.NS")
    assert nse_suffixed.exchange == IndianExchange.NSE
    assert nse_suffixed.yahoo_symbol == "RELIANCE.NS"

    bse_code = normalize_indian_symbol("500325", exchange="bse")
    assert bse_code.exchange == IndianExchange.BSE
    assert bse_code.yahoo_symbol == "500325.BO"

    bse_suffixed = normalize_indian_symbol("tcs.bo", exchange=IndianExchange.BSE)
    assert bse_suffixed.base_symbol == "TCS"
    assert bse_suffixed.yahoo_symbol == "TCS.BO"

    special_nse = normalize_indian_symbol("M&M", exchange="NSE")
    assert special_nse.yahoo_symbol == "M&M.NS"
    hyphen_nse = normalize_indian_symbol("BAJAJ-AUTO", exchange="NSE")
    assert hyphen_nse.yahoo_symbol == "BAJAJ-AUTO.NS"


@pytest.mark.parametrize(
    ("symbol", "exchange", "expected_exc"),
    [
        ("", "NSE", InvalidSymbolError),
        ("   ", "NSE", InvalidSymbolError),
        ("REL IANCE", "NSE", InvalidSymbolError),
        ("RELIANCE..NS", None, InvalidSymbolError),
        (".NS", None, InvalidSymbolError),
        ("RELIANCE", None, InvalidSymbolError),
        ("RELIANCE.NS", "BSE", InvalidSymbolError),
        ("RELIANCE.BO", "NSE", InvalidSymbolError),
        ("TCS.BO", "NSE", InvalidSymbolError),
        ("AAPL", "NASDAQ", UnsupportedExchangeError),
        ("AAPL.US", None, UnsupportedExchangeError),
        ("VOD.L", None, UnsupportedExchangeError),
        ("RELIANCE", "NYSE", UnsupportedExchangeError),
        ("$BAD!", "NSE", InvalidSymbolError),
    ],
)
def test_normalize_indian_symbol_rejects_invalid_and_non_indian(
    symbol: str,
    exchange: str | None,
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc):
        normalize_indian_symbol(symbol, exchange=exchange)


def test_validation_sorts_deduplicates_and_drops_missing_without_fabricating() -> None:
    raw = pd.DataFrame(
        {
            "Open": [105.0, 100.0, np.nan, 101.0],
            "High": [108.0, 102.0, 103.0, 104.0],
            "Low": [104.0, 99.0, 98.0, 100.0],
            "Close": [107.0, 101.0, 100.5, 103.0],
            "Adj Close": [106.5, 100.5, 100.0, 102.5],
            "Volume": [2000, 1000, 1500, 1200],
        },
        index=pd.Index(
            pd.to_datetime(["2025-01-05", "2025-01-02", "2025-01-03", "2025-01-02"]),
            name="Date",
        ),
    )

    cleaned = normalize_and_validate_ohlcv(raw)
    assert list(cleaned.columns) == ["date", "open", "high", "low", "close", "adj_close", "volume"]
    # 2025-01-03 dropped (NaN Open), duplicate 2025-01-02 kept last (Close=103.0), sorted ascending
    assert len(cleaned) == 2
    assert list(cleaned["date"]) == list(pd.to_datetime(["2025-01-02", "2025-01-05"]))
    assert cleaned.loc[0, "close"] == pytest.approx(103.0)
    assert cleaned.loc[1, "close"] == pytest.approx(107.0)
    assert pd.api.types.is_float_dtype(cleaned["close"])
    assert pd.api.types.is_integer_dtype(cleaned["volume"])


def test_validation_timezone_aware_ist_dates_preserve_calendar_date() -> None:
    raw = pd.DataFrame(
        {
            "Open": [2500.0, 2510.0],
            "High": [2520.0, 2530.0],
            "Low": [2490.0, 2500.0],
            "Close": [2515.0, 2525.0],
            "Volume": [1000, 2000],
        },
        index=pd.DatetimeIndex(
            ["2025-01-02 00:00:00+05:30", "2025-01-03 09:15:00+05:30"],
            name="Date",
        ),
    )

    cleaned = normalize_and_validate_ohlcv(raw)
    assert cleaned["date"].dt.tz is None
    assert list(cleaned["date"].dt.strftime("%Y-%m-%d")) == ["2025-01-02", "2025-01-03"]


def test_validation_valid_ohlc_and_zero_volume_accepted() -> None:
    raw = pd.DataFrame(
        {
            "Open": [100.0, 102.0],
            "High": [105.0, 102.0],
            "Low": [98.0, 102.0],
            "Close": [104.0, 102.0],
            "Volume": [1250, 0],
        },
        index=pd.Index(pd.to_datetime(["2025-01-02", "2025-01-03"]), name="Date"),
    )

    cleaned = normalize_and_validate_ohlcv(raw)
    assert len(cleaned) == 2
    assert list(cleaned["volume"]) == [1250, 0]
    assert pd.api.types.is_integer_dtype(cleaned["volume"])


@pytest.mark.parametrize(
    ("open_p", "high_p", "low_p", "close_p", "volume"),
    [
        (110.0, 105.0, 95.0, 100.0, 100),  # open > high
        (100.0, 105.0, 95.0, 110.0, 100),  # close > high
        (90.0, 105.0, 95.0, 100.0, 100),   # open < low
        (100.0, 105.0, 95.0, 90.0, 100),   # close < low
        (100.0, 95.0, 98.0, 96.0, 100),    # high < low
        (100.0, 105.0, 95.0, 100.0, -1),   # negative volume
    ],
)
def test_validation_rejects_invalid_ohlc_envelope_and_negative_volume(
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    volume: int,
) -> None:
    single_invalid = pd.DataFrame(
        {
            "Open": [open_p],
            "High": [high_p],
            "Low": [low_p],
            "Close": [close_p],
            "Volume": [volume],
        },
        index=pd.Index(pd.to_datetime(["2025-01-02"]), name="Date"),
    )
    with pytest.raises(DataValidationError):
        normalize_and_validate_ohlcv(single_invalid)

    # In a mixed dataset, invalid candle is dropped without altering the valid candle
    mixed = pd.DataFrame(
        {
            "Open": [open_p, 200.0],
            "High": [high_p, 205.0],
            "Low": [low_p, 198.0],
            "Close": [close_p, 202.0],
            "Volume": [volume, 500],
        },
        index=pd.Index(pd.to_datetime(["2025-01-02", "2025-01-03"]), name="Date"),
    )
    cleaned = normalize_and_validate_ohlcv(mixed)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "date"] == pd.Timestamp("2025-01-03")
    assert cleaned.loc[0, "close"] == pytest.approx(202.0)


def test_validation_handles_multiindex_both_orientations_and_optional_adj_close() -> None:
    df_field_first = normalize_and_validate_ohlcv(
        _sample_multi_index_df("RELIANCE.NS", field_first=True),
        expected_yahoo_symbol="RELIANCE.NS",
    )
    df_ticker_first = normalize_and_validate_ohlcv(
        _sample_multi_index_df("RELIANCE.NS", field_first=False),
        expected_yahoo_symbol="RELIANCE.NS",
    )
    pd.testing.assert_frame_equal(df_field_first, df_ticker_first)

    # Without Adj Close column
    no_adj = _sample_single_index_df().drop(columns=["Adj Close"])
    cleaned_no_adj = normalize_and_validate_ohlcv(no_adj)
    assert list(cleaned_no_adj.columns) == ["date", "open", "high", "low", "close", "volume"]

    # With all-NaN Adj Close column
    nan_adj = _sample_single_index_df()
    nan_adj["Adj Close"] = np.nan
    cleaned_nan_adj = normalize_and_validate_ohlcv(nan_adj)
    assert list(cleaned_nan_adj.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_validation_rejects_unusable_datasets() -> None:
    with pytest.raises(DataValidationError):
        normalize_and_validate_ohlcv(pd.DataFrame())

    missing_cols = pd.DataFrame({"Open": [100.0]}, index=pd.to_datetime(["2025-01-02"]))
    with pytest.raises(DataValidationError):
        normalize_and_validate_ohlcv(missing_cols)

    all_negative = pd.DataFrame(
        {
            "Open": [-10.0],
            "High": [10.0],
            "Low": [-12.0],
            "Close": [-9.0],
            "Volume": [100],
        },
        index=pd.to_datetime(["2025-01-02"]),
    )
    with pytest.raises(DataValidationError):
        normalize_and_validate_ohlcv(all_negative)


def test_fetch_historical_data_reliance_nse_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    initial_hide = yf.config.debug.hide_exceptions

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            captured["ticker"] = symbol

        def history(self, **kwargs: Any) -> pd.DataFrame:
            captured["kwargs"] = kwargs
            captured["hide_exceptions_during_call"] = yf.config.debug.hide_exceptions
            return _sample_multi_index_df("RELIANCE.NS", field_first=True)

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    df = fetch_historical_data(
        "RELIANCE",
        exchange="NSE",
        start_date="2025-01-01",
        end_date=date(2025, 1, 10),
        timeout=20.0,
    )

    assert captured["ticker"] == "RELIANCE.NS"
    assert captured["hide_exceptions_during_call"] is False
    assert yf.config.debug.hide_exceptions == initial_hide
    assert captured["kwargs"]["start"] == "2025-01-01"
    assert captured["kwargs"]["end"] == "2025-01-10"
    assert captured["kwargs"]["interval"] == "1d"
    assert captured["kwargs"]["auto_adjust"] is False
    assert captured["kwargs"]["actions"] is False
    assert captured["kwargs"]["timeout"] == 20.0

    assert list(df.columns) == ["date", "open", "high", "low", "close", "adj_close", "volume"]
    assert df["date"].is_monotonic_increasing
    assert df.attrs["symbol"] == "RELIANCE.NS"
    assert df.attrs["exchange"] == "NSE"
    assert df.attrs["source"] == "yfinance"


@pytest.mark.parametrize(
    "exc_to_raise",
    [
        YFPricesMissingError(
            "NOTREAL999.NS",
            " (period=1y)",
            yahoo_reason="Quote not found for ticker symbol: NOTREAL999.NS",
        ),
        YFPricesMissingError(
            "NOTREAL999.NS",
            " (period=1y)",
            yahoo_reason="No data found, symbol may be delisted",
        ),
        YFPricesMissingError(
            "NOTREAL999.NS",
            " (period=1y)(Yahoo status_code = 404)",
        ),
    ],
)
def test_fetch_historical_data_unavailable_symbol_raises_not_found(
    monkeypatch: pytest.MonkeyPatch,
    exc_to_raise: Exception,
) -> None:
    class _MissingTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            raise exc_to_raise

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _MissingTicker)
    with pytest.raises(SymbolNotFoundError):
        fetch_historical_data("NOTREAL999.NS")


@pytest.mark.parametrize(
    "exc_to_raise",
    [
        YFPricesMissingError(
            "RELIANCE.NS",
            " (1d 2025-01-04 -> 2025-01-05)",
            yahoo_reason="Data doesn't exist for startDate = 1735948800, endDate = 1736035200",
        ),
        YFPricesMissingError(
            "RELIANCE.NS",
            " (1d 2025-01-04 -> 2025-01-05)",
        ),
    ],
)
def test_fetch_historical_data_valid_ticker_empty_period_raises_no_historical_data(
    monkeypatch: pytest.MonkeyPatch,
    exc_to_raise: Exception,
) -> None:
    class _EmptyPeriodTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            raise exc_to_raise

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _EmptyPeriodTicker)
    with pytest.raises(NoHistoricalDataError):
        fetch_historical_data(
            "RELIANCE",
            exchange="NSE",
            start_date="2025-01-04",
            end_date="2025-01-05",
        )


@pytest.mark.parametrize(
    ("symbol", "exchange", "exc_to_raise"),
    [
        ("RELIANCE", "NSE", ConnectionError("Connection reset by peer")),
        ("RELIANCE", "NSE", TimeoutError("Read timed out")),
        ("RELIANCE", "NSE", json.JSONDecodeError("Expecting value", "", 0)),
        ("RELIANCE", "NSE", YFRateLimitError()),
        ("RELIANCE", "NSE", YFTzMissingError("RELIANCE.NS")),
        ("RELIANCE", "NSE", YFDataException("*** YAHOO! FINANCE IS CURRENTLY DOWN! ***")),
        (
            "RELIANCE",
            "NSE",
            YFPricesMissingError("RELIANCE.NS", " (period=1y)(Yahoo status_code = 403)"),
        ),
        (
            "RELIANCE",
            "NSE",
            YFPricesMissingError("RELIANCE.NS", " (period=1y)(Yahoo status_code = 503)"),
        ),
        ("TCS", "BSE", RuntimeError("Unexpected upstream error")),
        (
            "RELIANCE",
            "NSE",
            CurlHTTPError("HTTP Error 403: Forbidden", response=type("R", (), {"status_code": 403})()),
        ),
        (
            "RELIANCE",
            "NSE",
            CurlHTTPError("HTTP Error 429: Too Many Requests", response=type("R", (), {"status_code": 429})()),
        ),
        (
            "RELIANCE",
            "NSE",
            CurlHTTPError("HTTP Error 500: Internal Server Error", response=type("R", (), {"status_code": 500})()),
        ),
        (
            "RELIANCE",
            "NSE",
            CurlHTTPError("HTTP Error 503: Service Unavailable", response=type("R", (), {"status_code": 503})()),
        ),
        ("RELIANCE", "NSE", OSError("HTTP Error 404: local socket error")),
    ],
)
def test_fetch_historical_data_upstream_failures_raise_upstream_error(
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    exchange: str,
    exc_to_raise: Exception,
) -> None:
    class _FailingTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            raise exc_to_raise

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FailingTicker)
    with pytest.raises(UpstreamDataError):
        fetch_historical_data(symbol, exchange=exchange)


def test_yfinance_raise_exceptions_concurrent_refcounting() -> None:
    initial_hide = yf.config.debug.hide_exceptions
    t1_entered = threading.Event()
    t2_entered = threading.Event()
    t1_exited = threading.Event()
    observed: dict[str, Any] = {}

    def _worker_1() -> None:
        try:
            with _yfinance_raise_exceptions():
                t1_entered.set()
                assert t2_entered.wait(timeout=5)
                raise RuntimeError("simulated error")
        except RuntimeError:
            pass
        finally:
            t1_exited.set()

    def _worker_2() -> None:
        assert t1_entered.wait(timeout=5)
        with _yfinance_raise_exceptions():
            t2_entered.set()
            assert t1_exited.wait(timeout=5)
            observed["hide_while_t2_active"] = yf.config.debug.hide_exceptions

    th1 = threading.Thread(target=_worker_1)
    th2 = threading.Thread(target=_worker_2)
    th1.start()
    th2.start()
    th1.join(timeout=5)
    th2.join(timeout=5)

    assert not th1.is_alive()
    assert not th2.is_alive()
    assert observed["hide_while_t2_active"] is False
    assert yf.config.debug.hide_exceptions == initial_hide


def test_fetch_historical_data_ambiguous_empty_df_raises_upstream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _EmptyTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame()

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _EmptyTicker)
    with pytest.raises(UpstreamDataError):
        fetch_historical_data("RELIANCE", exchange="NSE")


def test_fetch_historical_data_invalid_period_from_yfinance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BadPeriodTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            raise YFInvalidPeriodError("RELIANCE.NS", "99y", "1d, 5d, 1mo, 1y")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _BadPeriodTicker)
    with pytest.raises(InvalidDateRangeError):
        fetch_historical_data("RELIANCE.NS", period="99y")


def test_fetch_historical_data_date_and_interval_validation() -> None:
    with pytest.raises(InvalidDateRangeError):
        fetch_historical_data("RELIANCE.NS", start_date="2025-02-01", end_date="2025-01-01")

    with pytest.raises(InvalidDateRangeError):
        fetch_historical_data("RELIANCE.NS", end_date="2025-01-10")

    with pytest.raises(InvalidDateRangeError):
        fetch_historical_data("RELIANCE.NS", start_date="2025-01-01", period="1y")

    with pytest.raises(InvalidDateRangeError):
        fetch_historical_data("RELIANCE.NS", start_date="01-01-2025")

    with pytest.raises(InvalidIntervalError):
        fetch_historical_data("RELIANCE.NS", interval="1h")


@pytest.mark.parametrize(
    "http_404_exc",
    [
        CurlHTTPError("HTTP Error 404: ", response=type("R", (), {"status_code": 404})()),
        CurlHTTPError("HTTP Error 404: "),
        RequestsHTTPError("404 Client Error: Not Found", response=type("R", (), {"status_code": 404})()),
    ],
)
def test_fetch_historical_data_http_404_raises_symbol_not_found(
    monkeypatch: pytest.MonkeyPatch,
    http_404_exc: Exception,
) -> None:
    class _NotFoundTicker:
        def __init__(self, _symbol: str) -> None:
            pass

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            raise http_404_exc

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _NotFoundTicker)
    with pytest.raises(SymbolNotFoundError):
        fetch_historical_data("NONEXISTENT9999", exchange="NSE")
