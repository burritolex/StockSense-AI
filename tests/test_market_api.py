"""Offline tests for Phase 2.2 FastAPI market data endpoints and Yahoo-to-DB integration."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.data.exceptions import (
    DatabasePersistenceError,
    DataValidationError,
    NoHistoricalDataError,
    SymbolNotFoundError,
    UpstreamDataError,
)
from tests.conftest import SentEmailCapture

TEST_PASSWORD = "MarketPass!2026Strong"


def _login_verified_user(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    email: str = "trader@example.com",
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


def _yahoo_multiindex_df(ticker: str, dates: list[str], closes: list[float]) -> pd.DataFrame:
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    columns = pd.MultiIndex.from_tuples([(f, ticker) for f in fields], names=["Price", "Ticker"])
    rows = [
        [c - 4.0, c + 8.0, c - 8.0, c, c - 1.0, 1500000 + idx * 1000]
        for idx, c in enumerate(closes)
    ]
    return pd.DataFrame(rows, index=pd.Index(pd.to_datetime(dates), name="Date"), columns=columns)


def test_market_endpoints_require_authentication_and_csrf(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    assert client.get("/market/stocks").status_code == 401
    assert client.get("/market/stocks/RELIANCE/prices", params={"exchange": "NSE"}).status_code == 401
    assert (
        client.post(
            "/market/stocks/fetch",
            json={"symbol": "RELIANCE", "exchange": "NSE"},
        ).status_code
        == 401
    )

    _login_verified_user(client, mock_smtp)
    # Authenticated POST without, empty, forged, or cross-user CSRF token must be rejected with 403
    no_csrf = client.post(
        "/market/stocks/fetch",
        json={"symbol": "RELIANCE", "exchange": "NSE"},
    )
    assert no_csrf.status_code == 403

    empty_csrf = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": ""},
        json={"symbol": "RELIANCE", "exchange": "NSE"},
    )
    assert empty_csrf.status_code == 403

    forged_csrf = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": "forged-invalid-csrf-token"},
        json={"symbol": "RELIANCE", "exchange": "NSE"},
    )
    assert forged_csrf.status_code == 403

    with TestClient(client.app) as second_client:
        second_user_csrf = _login_verified_user(
            second_client, mock_smtp, email="other.trader@example.com"
        )
        first_user_csrf = _login_verified_user(
            client, mock_smtp, email="primary.trader@example.com"
        )
        cross_user_csrf = client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": second_user_csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE"},
        )
        assert cross_user_csrf.status_code == 403

    # After logout, session cookie is invalidated and all market endpoints reject with 401
    assert client.post("/auth/logout", headers={"X-CSRF-Token": first_user_csrf}).status_code == 200
    assert client.get("/market/stocks").status_code == 401
    assert client.get("/market/stocks/RELIANCE/prices", params={"exchange": "NSE"}).status_code == 401
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": first_user_csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE"},
        ).status_code
        == 401
    )


def test_fetch_persist_cache_hit_and_explicit_refresh_flow(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)
    call_count = 0
    closes_to_return = [2500.0, 2520.0]

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            assert symbol == "RELIANCE.NS"

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            nonlocal call_count
            call_count += 1
            return _yahoo_multiindex_df(
                "RELIANCE.NS",
                ["2025-01-02", "2025-01-03"],
                closes_to_return,
            )

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    # 1. Initial fetch hits Yahoo and persists 2 records
    first = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={
            "symbol": "RELIANCE",
            "exchange": "NSE",
            "start_date": "2025-01-02",
            "end_date": "2025-01-04",
        },
    )
    assert first.status_code == 200
    body1 = first.json()
    assert call_count == 1
    assert body1["fetched_from_yahoo"] is True
    assert body1["records_inserted"] == 2
    assert body1["records_updated"] == 0
    assert body1["total_records"] == 2
    assert body1["stock"]["yahoo_symbol"] == "RELIANCE.NS"
    assert body1["stock"]["currency"] == "INR"
    assert body1["records"][1]["close"] == pytest.approx(2520.0)

    # 2. Second request for the same completed range with refresh=False uses SQLite cache
    second = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={
            "symbol": "RELIANCE.NS",
            "start_date": "2025-01-02",
            "end_date": "2025-01-04",
            "refresh": False,
        },
    )
    assert second.status_code == 200
    body2 = second.json()
    assert call_count == 1
    assert body2["fetched_from_yahoo"] is False
    assert body2["records_inserted"] == 0
    assert body2["records_updated"] == 0
    assert body2["total_records"] == 2

    # 3. Explicit refresh=True re-fetches from Yahoo and updates persisted values
    closes_to_return = [2500.0, 2545.5]
    third = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={
            "symbol": "RELIANCE",
            "exchange": "NSE",
            "start_date": "2025-01-02",
            "end_date": "2025-01-04",
            "refresh": True,
        },
    )
    assert third.status_code == 200
    body3 = third.json()
    assert call_count == 2
    assert body3["fetched_from_yahoo"] is True
    assert body3["records_inserted"] == 0
    assert body3["records_updated"] == 2
    assert body3["records"][1]["close"] == pytest.approx(2545.5)


def test_cache_hit_rejects_partial_ranges_missing_trading_days_and_handles_weekends_and_holidays(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)
    calls: list[tuple[str | None, str | None]] = []
    bars_by_call: list[tuple[list[str], list[float]]] = [
        # 1. Weekend-bounded request [2025-01-04 Sat, 2025-01-12 Sun) -> Mon..Fri 2025-01-06..10
        (["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"], [2500.0, 2505.0, 2510.0, 2515.0, 2520.0]),
        # 2. Partial range seed: only 2025-01-15 fetched for INFY.NS
        (["2025-01-15"], [1850.0]),
        # 3. Subsequent [2025-01-13, 2025-01-18) fetch misses cache and returns missing Mon, Tue, Thu, Fri (gapped Wed excluded to test next case too)
        (["2025-01-13", "2025-01-14", "2025-01-16", "2025-01-17"], [1830.0, 1840.0, 1860.0, 1870.0]),
        # 4. Seed TCS.NS with an interior gap (missing Wed 2025-01-08)
        (["2025-01-06", "2025-01-07", "2025-01-09", "2025-01-10"], [4000.0, 4010.0, 4030.0, 4040.0]),
        # 5. Re-fetching [2025-01-06, 2025-01-11) detects missing Wed 2025-01-08 -> cache MISS, fills gap cleanly
        (["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"], [4000.0, 4010.0, 4020.0, 4030.0, 4040.0]),
        # 6. Range containing NSE/BSE holiday (Fri 2025-08-15 Independence Day has no trading bar)
        (["2025-08-14", "2025-08-18"], [3100.0, 3120.0]),
        # 7. Conservative holiday repeat fetch hits Yahoo and upserts with zero duplicates
        (["2025-08-14", "2025-08-18"], [3100.0, 3120.0]),
    ]

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **kwargs: Any) -> pd.DataFrame:
            idx = len(calls)
            calls.append((kwargs.get("start"), kwargs.get("end")))
            dates, closes = bars_by_call[idx]
            return _yahoo_multiindex_df(self.symbol, dates, closes)

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    # Weekend-bounded complete range -> initial fetch, then cache HIT
    w1 = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "RELIANCE", "exchange": "NSE", "start_date": "2025-01-04", "end_date": "2025-01-12"},
    )
    assert w1.status_code == 200
    assert w1.json()["fetched_from_yahoo"] is True
    assert w1.json()["total_records"] == 5

    w2 = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "RELIANCE", "exchange": "NSE", "start_date": "2025-01-04", "end_date": "2025-01-12"},
    )
    assert w2.status_code == 200
    assert w2.json()["fetched_from_yahoo"] is False
    assert w2.json()["total_records"] == 5
    assert len(calls) == 1

    # Partial 1-day cache cannot satisfy full Mon-Fri range -> cache MISS
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "INFY", "exchange": "NSE", "start_date": "2025-01-15", "end_date": "2025-01-16"},
        ).status_code
        == 200
    )
    partial_miss = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "INFY", "exchange": "NSE", "start_date": "2025-01-13", "end_date": "2025-01-18"},
    )
    assert partial_miss.status_code == 200
    assert partial_miss.json()["fetched_from_yahoo"] is True
    assert partial_miss.json()["records_inserted"] == 4
    assert partial_miss.json()["total_records"] == 5

    # Missing interior trading day -> cache MISS, fills gap without duplicating existing days
    tcs_seed = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "TCS", "exchange": "NSE", "period": "1mo"},
    )
    assert tcs_seed.status_code == 200
    tcs_fill = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "TCS", "exchange": "NSE", "start_date": "2025-01-06", "end_date": "2025-01-11"},
    )
    assert tcs_fill.status_code == 200
    tcs_body = tcs_fill.json()
    assert tcs_body["fetched_from_yahoo"] is True
    assert tcs_body["records_inserted"] == 1
    assert tcs_body["records_updated"] == 4
    assert tcs_body["total_records"] == 5

    # Exchange holiday missing a weekday bar (2025-08-15) -> conservatively misses cache and upserts cleanly
    hol_1 = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "HDFCBANK", "exchange": "NSE", "start_date": "2025-08-14", "end_date": "2025-08-19"},
    )
    assert hol_1.status_code == 200
    assert hol_1.json()["fetched_from_yahoo"] is True
    assert hol_1.json()["records_inserted"] == 2

    hol_2 = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "HDFCBANK", "exchange": "NSE", "start_date": "2025-08-14", "end_date": "2025-08-19"},
    )
    assert hol_2.status_code == 200
    hol_2_body = hol_2.json()
    assert hol_2_body["fetched_from_yahoo"] is True
    assert hol_2_body["records_inserted"] == 0
    assert hol_2_body["records_updated"] == 2
    assert hol_2_body["total_records"] == 2


def test_list_stocks_and_retrieve_stored_prices_with_nse_bse_and_filters(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            if self.symbol == "RELIANCE.NS":
                return _yahoo_multiindex_df(
                    "RELIANCE.NS",
                    ["2025-01-02", "2025-01-03", "2025-01-06"],
                    [2500.0, 2510.0, 2525.0],
                )
            return _yahoo_multiindex_df(
                "RELIANCE.BO",
                ["2025-01-02"],
                [2498.0],
            )

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)

    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE", "period": "1mo"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "RELIANCE", "exchange": "BSE", "period": "1mo"},
        ).status_code
        == 200
    )

    list_all = client.get("/market/stocks")
    assert list_all.status_code == 200
    assert list_all.json()["total_stocks"] == 2

    list_bse = client.get("/market/stocks", params={"exchange": "BSE"})
    assert list_bse.status_code == 200
    assert list_bse.json()["total_stocks"] == 1
    assert list_bse.json()["stocks"][0]["yahoo_symbol"] == "RELIANCE.BO"
    assert list_bse.json()["stocks"][0]["record_count"] == 1

    stored_nse = client.get(
        "/market/stocks/RELIANCE/prices",
        params={"exchange": "NSE", "start_date": "2025-01-03", "end_date": "2025-01-06"},
    )
    assert stored_nse.status_code == 200
    payload = stored_nse.json()
    assert payload["stock"]["yahoo_symbol"] == "RELIANCE.NS"
    assert payload["total_records"] == 2
    assert [r["date"] for r in payload["records"]] == ["2025-01-03", "2025-01-06"]

    # Unstored symbol returns 404
    missing = client.get("/market/stocks/INFY.NS/prices")
    assert missing.status_code == 404


def test_fetch_endpoint_request_validation_and_future_dates(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)
    tomorrow = (date.today() + timedelta(days=5)).isoformat()

    invalid_payloads = [
        {"symbol": "AAPL", "exchange": "NASDAQ"},
        {"symbol": "AAPL.US"},
        {"symbol": "RELIANCE"},
        {"symbol": "RELIANCE", "exchange": "NSE", "start_date": "2025-02-01", "end_date": "2025-01-01"},
        {"symbol": "RELIANCE", "exchange": "NSE", "start_date": "2025-01-01", "end_date": tomorrow},
        {"symbol": "RELIANCE", "exchange": "NSE", "start_date": "2025-01-01", "period": "1y"},
    ]
    for payload in invalid_payloads:
        resp = client.post(
            "/market/stocks/fetch",
            headers={"X-CSRF-Token": csrf},
            json=payload,
        )
        assert resp.status_code == 400


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (SymbolNotFoundError("Symbol 'UNKNOWN.NS' not found."), 404),
        (NoHistoricalDataError("No candles in requested range."), 404),
        (DataValidationError("No valid OHLCV rows."), 422),
        (UpstreamDataError("Yahoo Finance returned HTTP 503."), 502),
        (DatabasePersistenceError("SQLite internal constraint detail leaked?"), 500),
    ],
)
def test_fetch_endpoint_maps_domain_and_db_errors_safely(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_status: int,
) -> None:
    csrf = _login_verified_user(client, mock_smtp)

    def _raise_error(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    monkeypatch.setattr(
        "backend.market.routes.fetch_and_store_historical_data",
        _raise_error,
    )

    resp = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "RELIANCE", "exchange": "NSE"},
    )
    assert resp.status_code == expected_status
    if expected_status == 500:
        assert "SQLite internal" not in resp.json()["detail"]
