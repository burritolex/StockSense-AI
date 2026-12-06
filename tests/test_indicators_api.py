"""Offline API tests for Phase 3 technical indicators endpoint."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import SentEmailCapture

TEST_PASSWORD = "IndicatorsPass!2026"


def _login_verified_user(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    email: str = "indicator.user@example.com",
) -> str:
    reg = client.post(
        "/auth/register",
        json={
            "email": email,
            "password": TEST_PASSWORD,
            "confirm_password": TEST_PASSWORD,
        },
    )
    assert reg.status_code == 201
    _, raw_token = mock_smtp.verification[-1]
    assert client.get("/auth/verify-email", params={"token": raw_token}).status_code == 200

    login_resp = client.post(
        "/auth/login",
        json={"email": email, "password": TEST_PASSWORD},
    )
    assert login_resp.status_code == 200
    return str(login_resp.json()["csrf_token"])


def _seed_yahoo_df(ticker: str, num_days: int = 60, base_price: float = 2000.0) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=num_days, freq="B")
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    columns = pd.MultiIndex.from_tuples([(f, ticker) for f in fields], names=["Price", "Ticker"])
    rows = []
    for idx in range(num_days):
        close = base_price + idx * 4.5 + ((idx % 4) - 1.5) * 3.0
        rows.append([close - 3.0, close + 6.0, close - 6.0, close, close - 0.5, 1000000 + idx * 500])
    return pd.DataFrame(rows, index=pd.Index(dates, name="Date"), columns=columns)


def test_indicators_endpoint_requires_authentication(client: TestClient) -> None:
    resp = client.get("/market/stocks/RELIANCE/indicators", params={"exchange": "NSE"})
    assert resp.status_code == 401


def test_indicators_endpoint_404_when_missing_and_never_calls_yahoo(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _login_verified_user(client, mock_smtp)

    def _forbidden_yahoo(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Indicators endpoint must not call Yahoo Finance.")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _forbidden_yahoo)

    missing_resp = client.get("/market/stocks/TCS/indicators", params={"exchange": "NSE"})
    assert missing_resp.status_code == 404


def test_indicators_endpoint_schema_warmup_nulls_and_precision(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)
    yahoo_df = _seed_yahoo_df("RELIANCE.NS", num_days=60, base_price=2400.0)

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            assert symbol == "RELIANCE.NS"

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            return yahoo_df

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    fetch_resp = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "RELIANCE", "exchange": "NSE", "period": "3mo"},
    )
    assert fetch_resp.status_code == 200

    # Ensure indicators endpoint never touches Yahoo Finance
    def _forbidden_yahoo(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("GET /indicators must read stored DB records only.")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _forbidden_yahoo)

    resp = client.get("/market/stocks/RELIANCE/indicators", params={"exchange": "NSE"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["stock"]["yahoo_symbol"] == "RELIANCE.NS"
    assert body["stock"]["currency"] == "INR"
    assert body["total_records"] == 60
    assert body["earliest_date"] == yahoo_df.index[0].date().isoformat()
    assert body["latest_date"] == yahoo_df.index[-1].date().isoformat()

    records = body["records"]
    assert len(records) == 60

    # Warm-up periods produce None (JSON null) rather than 0.0
    assert all(r["sma_20"] is None for r in records[:19])
    assert records[19]["sma_20"] is not None

    assert all(r["sma_50"] is None for r in records[:49])
    assert records[49]["sma_50"] is not None

    assert all(r["ema_12"] is None for r in records[:11])
    assert records[11]["ema_12"] is not None

    assert all(r["ema_26"] is None for r in records[:25])
    assert records[25]["ema_26"] is not None

    assert all(r["rsi_14"] is None for r in records[:14])
    assert records[14]["rsi_14"] is not None
    assert 0.0 <= records[14]["rsi_14"] <= 100.0

    assert all(r["macd"] is None for r in records[:25])
    assert records[25]["macd"] is not None

    assert all(r["macd_signal"] is None for r in records[:33])
    assert all(r["macd_histogram"] is None for r in records[:33])
    assert records[33]["macd_signal"] is not None
    assert records[33]["macd_histogram"] is not None

    last = records[-1]
    assert set(last.keys()) == {
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "sma_20",
        "sma_50",
        "ema_12",
        "ema_26",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_histogram",
    }


def test_indicators_endpoint_date_filters_preserve_warmup_and_validate_ranges(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)
    yahoo_df = _seed_yahoo_df("TCS.NS", num_days=60, base_price=3800.0)

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            assert symbol == "TCS.NS"

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            return yahoo_df

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "TCS", "exchange": "NSE", "period": "3mo"},
        ).status_code
        == 200
    )

    full_resp = client.get("/market/stocks/TCS.NS/indicators")
    assert full_resp.status_code == 200
    full_records = full_resp.json()["records"]

    # Filter last 10 trading days: warm-up from earlier stored bars must keep identical values
    start_str = full_records[50]["date"]
    end_str = full_records[59]["date"]
    filtered_resp = client.get(
        "/market/stocks/TCS/indicators",
        params={"exchange": "NSE", "start_date": start_str, "end_date": end_str},
    )
    assert filtered_resp.status_code == 200
    filtered_body = filtered_resp.json()
    assert filtered_body["total_records"] == 10
    assert filtered_body["earliest_date"] == start_str
    assert filtered_body["latest_date"] == end_str
    assert filtered_body["records"] == full_records[50:60]

    # Empty date window within an existing stock returns 404
    empty_window = client.get(
        "/market/stocks/TCS/indicators",
        params={"exchange": "NSE", "start_date": "2024-01-01", "end_date": "2024-01-10"},
    )
    assert empty_window.status_code == 404

    # Invalid date ranges and non-Indian symbols return 400
    tomorrow = (date.today() + timedelta(days=3)).isoformat()
    assert (
        client.get(
            "/market/stocks/TCS/indicators",
            params={"exchange": "NSE", "start_date": "2025-03-10", "end_date": "2025-03-01"},
        ).status_code
        == 400
    )
    assert (
        client.get(
            "/market/stocks/TCS/indicators",
            params={"exchange": "NSE", "end_date": "2025-03-01"},
        ).status_code
        == 400
    )
    assert (
        client.get(
            "/market/stocks/TCS/indicators",
            params={"exchange": "NSE", "start_date": "2025-01-01", "end_date": tomorrow},
        ).status_code
        == 400
    )
    assert (
        client.get(
            "/market/stocks/AAPL/indicators",
            params={"exchange": "NASDAQ"},
        ).status_code
        == 400
    )


def test_indicators_endpoint_nse_bse_separation(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            base = 2500.0 if self.symbol == "RELIANCE.NS" else 2505.0
            return _seed_yahoo_df(self.symbol, num_days=25, base_price=base)

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    for exchange in ("NSE", "BSE"):
        assert (
            client.post(
                "/market/stocks/fetch",
                headers={"X-CSRF-Token": csrf},
                json={"symbol": "RELIANCE", "exchange": exchange, "period": "3mo"},
            ).status_code
            == 200
        )

    nse_resp = client.get("/market/stocks/RELIANCE/indicators", params={"exchange": "NSE"})
    bse_resp = client.get("/market/stocks/RELIANCE/indicators", params={"exchange": "BSE"})
    assert nse_resp.status_code == 200
    assert bse_resp.status_code == 200
    assert nse_resp.json()["stock"]["yahoo_symbol"] == "RELIANCE.NS"
    assert bse_resp.json()["stock"]["yahoo_symbol"] == "RELIANCE.BO"
    assert nse_resp.json()["records"][-1]["sma_20"] != bse_resp.json()["records"][-1]["sma_20"]


def test_indicators_endpoint_end_date_causality_single_day_weekend_and_insufficient_history(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)

    reliance_df = _seed_yahoo_df("RELIANCE.NS", num_days=60, base_price=2400.0)
    infy_short_df = _seed_yahoo_df("INFY.NS", num_days=10, base_price=1800.0)
    reliance_dates = [ts.date().isoformat() for ts in reliance_df.index]
    shocked_future_phase = False

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            if self.symbol == "INFY.NS":
                return infy_short_df
            if shocked_future_phase:
                mutated = reliance_df.copy()
                # Multiply prices strictly after day index 40 (kept untouched up to index 40)
                mutated.iloc[41:, :] = mutated.iloc[41:, :] * 4.0
                return mutated
            return reliance_df

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE", "period": "3mo"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "INFY", "exchange": "NSE", "period": "1mo"},
        ).status_code
        == 200
    )

    # Refresh RELIANCE with mutated future bars (> day 40) later, first snapshot days 30..40
    start_window = reliance_dates[30]
    end_window = reliance_dates[40]
    before_shock = client.get(
        "/market/stocks/RELIANCE/indicators",
        params={"exchange": "NSE", "start_date": start_window, "end_date": end_window},
    )
    assert before_shock.status_code == 200

    shocked_future_phase = True
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE", "period": "3mo", "refresh": True},
        ).status_code
        == 200
    )

    # Forbid Yahoo calls for all indicator requests below
    def _forbidden_yahoo(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("GET /indicators must never invoke Yahoo Finance.")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _forbidden_yahoo)

    # 1. End-date causality: mutating future stored bars (> end_date) leaves response unchanged
    after_shock = client.get(
        "/market/stocks/RELIANCE/indicators",
        params={"exchange": "NSE", "start_date": start_window, "end_date": end_window},
    )
    assert after_shock.status_code == 200
    assert after_shock.json()["records"] == before_shock.json()["records"]

    # 2. Single-day range (start_date == end_date)
    day_50 = reliance_dates[50]
    single_day = client.get(
        "/market/stocks/RELIANCE/indicators",
        params={"exchange": "NSE", "start_date": day_50, "end_date": day_50},
    )
    assert single_day.status_code == 200
    assert single_day.json()["total_records"] == 1
    assert single_day.json()["records"][0]["date"] == day_50
    assert single_day.json()["records"][0]["sma_50"] is not None

    # 3. Weekend-only range returns 404
    weekend_resp = client.get(
        "/market/stocks/RELIANCE/indicators",
        params={"exchange": "NSE", "start_date": "2025-01-04", "end_date": "2025-01-05"},
    )
    assert weekend_resp.status_code == 404

    # 4. Insufficient stored history (< 15 bars) returns 200 with JSON null (never NaN or 0)
    short_resp = client.get("/market/stocks/INFY/indicators", params={"exchange": "NSE"})
    assert short_resp.status_code == 200
    assert "NaN" not in short_resp.text
    assert '"sma_20":null' in short_resp.text
    assert short_resp.json()["total_records"] == 10
    for rec in short_resp.json()["records"]:
        for key in (
            "sma_20",
            "sma_50",
            "ema_12",
            "ema_26",
            "rsi_14",
            "macd",
            "macd_signal",
            "macd_histogram",
        ):
            assert rec[key] is None
