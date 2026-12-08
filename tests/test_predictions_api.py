"""Comprehensive offline tests for Phase 4.3 Prediction Service & FastAPI endpoints."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.data.repository import get_or_create_stock, upsert_historical_prices
from backend.ml import (
    ALTERNATIVE_SEQUENCE_LENGTH,
    DEFAULT_SEQUENCE_LENGTH,
    EXPERIMENTAL_DISCLAIMER,
    FEATURE_COLUMNS,
    MLDatasetConfig,
    StockIdentity,
    TrainingConfig,
    load_stock_model_artifact,
    prepare_feature_dataframe,
    prepare_stock_dataset_from_dataframe,
    train_stock_lstm_model,
)
from database.models import UserSession, utc_now
from tests.conftest import SentEmailCapture

TEST_PASSWORD = "PredictPass!2026Strong"
_IST_OFFSET = timezone(timedelta(hours=5, minutes=30))


def _today_ist() -> date:
    return datetime.now(_IST_OFFSET).date()


def _login_verified_user(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    email: str = "predictor@example.com",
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


def _fresh_yahoo_multiindex_df(
    ticker: str,
    *,
    num_days: int = 180,
    base_price: float = 2400.0,
    slope: float = 3.0,
    end_date: date | None = None,
) -> pd.DataFrame:
    anchor = end_date if end_date is not None else _today_ist()
    dates = pd.bdate_range(end=anchor, periods=num_days)
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    columns = pd.MultiIndex.from_tuples([(f, ticker) for f in fields], names=["Price", "Ticker"])
    rows = []
    for idx in range(num_days):
        close = base_price + idx * slope + math.sin(idx * 0.25) * 12.0
        rows.append([close - 3.0, close + 6.0, close - 6.0, close, close - 0.5, 950000 + idx * 1000])
    return pd.DataFrame(rows, index=pd.Index(dates, name="Date"), columns=columns)


def _seed_market_stock_via_api(
    client: TestClient,
    csrf: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    symbol: str,
    exchange: str,
    yahoo_df: pd.DataFrame,
) -> None:
    expected_ticker = f"{symbol}.NS" if exchange == "NSE" else f"{symbol}.BO"

    class _FakeTicker:
        def __init__(self, ticker_sym: str) -> None:
            assert ticker_sym == expected_ticker

        def history(self, **_kwargs: Any) -> pd.DataFrame:
            return yahoo_df

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _FakeTicker)
    resp = client.post(
        "/market/stocks/fetch",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": symbol, "exchange": exchange, "period": "1y"},
    )
    assert resp.status_code == 200


def _yahoo_to_raw_ohlcv(yahoo_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": yahoo_df.index,
            "open": yahoo_df.iloc[:, 0].to_numpy(),
            "high": yahoo_df.iloc[:, 1].to_numpy(),
            "low": yahoo_df.iloc[:, 2].to_numpy(),
            "close": yahoo_df.iloc[:, 3].to_numpy(),
            "volume": yahoo_df.iloc[:, 5].to_numpy(),
        }
    )


def _train_small_synthetic_model(
    *,
    symbol: str,
    exchange: str,
    yahoo_df: pd.DataFrame,
    artifact_root: Path,
    sequence_length: int,
    model_version: str = "test-v1",
) -> None:
    raw_df = _yahoo_to_raw_ohlcv(yahoo_df)
    ds = prepare_stock_dataset_from_dataframe(
        raw_df,
        symbol=symbol,
        exchange=exchange,
        config=MLDatasetConfig(sequence_length=sequence_length),
    )
    train_stock_lstm_model(
        ds,
        config=TrainingConfig(
            epochs=2,
            batch_size=16,
            learning_rate=0.01,
            lstm_units_first=8,
            lstm_units_second=4,
            dropout_rate=0.0,
            early_stopping_patience=2,
            sequence_length=sequence_length,
            random_seed=42,
            artifact_root=artifact_root,
            model_version=model_version,
        ),
    )


def test_prediction_endpoints_require_authentication_and_csrf(
    client: TestClient,
    mock_smtp: SentEmailCapture,
) -> None:
    assert client.get("/predictions/availability/RELIANCE", params={"exchange": "NSE"}).status_code == 401
    assert client.post("/predictions", json={"symbol": "RELIANCE", "exchange": "NSE"}).status_code == 401

    csrf = _login_verified_user(client, mock_smtp)
    assert client.post("/predictions", json={"symbol": "RELIANCE", "exchange": "NSE"}).status_code == 403
    assert (
        client.post(
            "/predictions",
            headers={"X-CSRF-Token": "invalid-forged-token"},
            json={"symbol": "RELIANCE", "exchange": "NSE"},
        ).status_code
        == 403
    )

    assert client.post("/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.get("/predictions/availability/RELIANCE", params={"exchange": "NSE"}).status_code == 401
    assert (
        client.post(
            "/predictions",
            headers={"X-CSRF-Token": csrf},
            json={"symbol": "RELIANCE", "exchange": "NSE"},
        ).status_code
        == 401
    )


@pytest.mark.parametrize("seq_len", [DEFAULT_SEQUENCE_LENGTH, ALTERNATIVE_SEQUENCE_LENGTH])
def test_successful_prediction_60_and_90_day_without_yahoo_or_retraining(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    seq_len: int,
) -> None:
    monkeypatch.setenv("MODEL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("PREDICTION_MAX_DATA_AGE_DAYS", "5")
    get_settings.cache_clear()

    csrf = _login_verified_user(client, mock_smtp)
    yahoo_df = _fresh_yahoo_multiindex_df("RELIANCE.NS", num_days=190, base_price=2450.0, slope=3.5)
    _seed_market_stock_via_api(
        client, csrf, monkeypatch, symbol="RELIANCE", exchange="NSE", yahoo_df=yahoo_df
    )
    _train_small_synthetic_model(
        symbol="RELIANCE",
        exchange="NSE",
        yahoo_df=yahoo_df,
        artifact_root=tmp_path,
        sequence_length=seq_len,
        model_version=f"lstm-{seq_len}",
    )

    # Prediction endpoints must NEVER invoke Yahoo Finance or model training
    def _forbidden_yahoo(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Prediction must not call Yahoo Finance.")

    def _forbidden_train(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Prediction must not auto-train models.")

    monkeypatch.setattr("backend.data.yahoo_service.yf.Ticker", _forbidden_yahoo)
    monkeypatch.setattr("backend.ml.trainer.train_stock_lstm_model", _forbidden_train)

    avail = client.get("/predictions/availability/RELIANCE", params={"exchange": "NSE"})
    assert avail.status_code == 200
    avail_body = avail.json()
    assert avail_body["status"] == "ready"
    assert avail_body["prediction_available"] is True
    assert avail_body["model_available"] is True
    assert avail_body["stock_in_database"] is True
    assert avail_body["data_fresh"] is True
    assert avail_body["lookback_window"] == seq_len
    assert avail_body["model_version"] == f"lstm-{seq_len}"

    pred_resp = client.post(
        "/predictions",
        headers={"X-CSRF-Token": csrf},
        json={"symbol": "RELIANCE", "exchange": "NSE"},
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()

    assert body["exchange"] == "NSE"
    assert body["symbol"] == "RELIANCE"
    assert body["yahoo_symbol"] == "RELIANCE.NS"
    assert body["currency"] == "INR"
    assert body["lookback_window"] == seq_len
    assert body["model_version"] == f"lstm-{seq_len}"
    assert body["data_freshness_status"] == "fresh"
    assert body["disclaimer"] == EXPERIMENTAL_DISCLAIMER
    assert body["last_available_date"] == yahoo_df.index[-1].date().isoformat()

    # Independently verify inverse-transformed INR prediction against loaded artifact
    loaded = load_stock_model_artifact(
        avail_identity := __import__("backend.ml", fromlist=["StockIdentity"]).StockIdentity.from_symbol(
            "RELIANCE", exchange="NSE"
        ),
        artifact_root=tmp_path,
    )
    usable_df, _, _ = prepare_feature_dataframe(
        _yahoo_to_raw_ohlcv(yahoo_df),
        config=MLDatasetConfig(sequence_length=seq_len, feature_columns=FEATURE_COLUMNS),
    )
    raw_seq = usable_df.iloc[-seq_len:][list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    scaled_seq = loaded.feature_scaler.transform(raw_seq, identity=avail_identity).reshape(
        1, seq_len, len(FEATURE_COLUMNS)
    )
    manual_scaled = loaded.model.predict(scaled_seq, verbose=0).reshape(-1)
    manual_inr = float(loaded.target_scaler.inverse_transform(manual_scaled, identity=avail_identity)[0])
    assert body["predicted_close_inr"] == pytest.approx(round(manual_inr, 4), rel=1e-6, abs=1e-4)


def test_prediction_nse_bse_isolation(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODEL_ARTIFACT_ROOT", str(tmp_path))
    get_settings.cache_clear()

    csrf = _login_verified_user(client, mock_smtp)
    nse_df = _fresh_yahoo_multiindex_df("RELIANCE.NS", num_days=170, base_price=2500.0, slope=4.0)
    bse_df = _fresh_yahoo_multiindex_df("RELIANCE.BO", num_days=170, base_price=1800.0, slope=2.0)

    _seed_market_stock_via_api(client, csrf, monkeypatch, symbol="RELIANCE", exchange="NSE", yahoo_df=nse_df)
    _seed_market_stock_via_api(client, csrf, monkeypatch, symbol="RELIANCE", exchange="BSE", yahoo_df=bse_df)
    _train_small_synthetic_model(
        symbol="RELIANCE", exchange="NSE", yahoo_df=nse_df, artifact_root=tmp_path, sequence_length=60, model_version="nse-v1"
    )
    _train_small_synthetic_model(
        symbol="RELIANCE", exchange="BSE", yahoo_df=bse_df, artifact_root=tmp_path, sequence_length=60, model_version="bse-v1"
    )

    nse_pred = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "RELIANCE", "exchange": "NSE"}
    )
    bse_pred = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "RELIANCE", "exchange": "BSE"}
    )
    assert nse_pred.status_code == 200 and bse_pred.status_code == 200
    assert nse_pred.json()["yahoo_symbol"] == "RELIANCE.NS"
    assert bse_pred.json()["yahoo_symbol"] == "RELIANCE.BO"
    assert nse_pred.json()["model_version"] == "nse-v1"
    assert bse_pred.json()["model_version"] == "bse-v1"
    assert nse_pred.json()["predicted_close_inr"] != bse_pred.json()["predicted_close_inr"]


def test_prediction_handles_missing_corrupt_insufficient_stale_and_invalid_states(
    client: TestClient,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODEL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("PREDICTION_MAX_DATA_AGE_DAYS", "5")
    get_settings.cache_clear()

    csrf = _login_verified_user(client, mock_smtp)

    # 1. Invalid / non-Indian symbol -> 400
    assert (
        client.get("/predictions/availability/AAPL", params={"exchange": "NASDAQ"}).status_code
        == 400
    )
    assert (
        client.post(
            "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "RELIANCE"}
        ).status_code
        == 400
    )

    # 2. Missing stock in database -> availability=stock_not_found, POST -> 404
    avail_missing_stock = client.get("/predictions/availability/TCS", params={"exchange": "NSE"})
    assert avail_missing_stock.status_code == 200
    assert avail_missing_stock.json()["status"] == "stock_not_found"
    assert avail_missing_stock.json()["prediction_available"] is False
    assert (
        client.post(
            "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "TCS", "exchange": "NSE"}
        ).status_code
        == 404
    )

    # 3. Stock in DB with no trained model -> availability=model_not_trained, POST -> 404
    tcs_df = _fresh_yahoo_multiindex_df("TCS.NS", num_days=160, base_price=3800.0)
    _seed_market_stock_via_api(client, csrf, monkeypatch, symbol="TCS", exchange="NSE", yahoo_df=tcs_df)

    avail_no_model = client.get("/predictions/availability/TCS", params={"exchange": "NSE"})
    assert avail_no_model.status_code == 200
    assert avail_no_model.json()["status"] == "model_not_trained"
    assert avail_no_model.json()["stock_in_database"] is True
    assert avail_no_model.json()["model_available"] is False
    assert (
        client.post(
            "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "TCS", "exchange": "NSE"}
        ).status_code
        == 404
    )

    # 4. Corrupt / mismatched artifact (including feature-order mismatch) -> 500 without leaking path
    _train_small_synthetic_model(
        symbol="TCS", exchange="NSE", yahoo_df=tcs_df, artifact_root=tmp_path, sequence_length=60
    )
    meta_file = tmp_path / "NSE" / "TCS" / "metadata.json"
    tampered = json.loads(meta_file.read_text(encoding="utf-8"))
    tampered["feature_columns"] = list(reversed(tampered["feature_columns"]))
    meta_file.write_text(json.dumps(tampered), encoding="utf-8")

    # Feature-order mismatch fails safely on POST /predictions (500) without exposing tmp_path
    bad_order_resp = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "TCS", "exchange": "NSE"}
    )
    assert bad_order_resp.status_code == 500
    assert str(tmp_path) not in bad_order_resp.json()["detail"]

    # Corrupt model key also fails availability and POST cleanly without path leaks
    tampered["model_key"] = "BSE__TCS"
    meta_file.write_text(json.dumps(tampered), encoding="utf-8")
    avail_corrupt = client.get("/predictions/availability/TCS", params={"exchange": "NSE"})
    assert avail_corrupt.status_code == 200
    assert avail_corrupt.json()["status"] == "artifact_corrupted"
    assert str(tmp_path) not in avail_corrupt.json()["detail"]

    corrupt_post = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "TCS", "exchange": "NSE"}
    )
    assert corrupt_post.status_code == 500
    assert str(tmp_path) not in corrupt_post.json()["detail"]

    # 5. Insufficient history for trained model's 60-day lookback -> availability=insufficient_history, POST -> 422
    infy_full = _fresh_yahoo_multiindex_df("INFY.NS", num_days=160, base_price=1800.0)
    _train_small_synthetic_model(
        symbol="INFY", exchange="NSE", yahoo_df=infy_full, artifact_root=tmp_path, sequence_length=60
    )
    infy_short = _fresh_yahoo_multiindex_df("INFY.NS", num_days=70, base_price=1800.0)
    _seed_market_stock_via_api(client, csrf, monkeypatch, symbol="INFY", exchange="NSE", yahoo_df=infy_short)

    avail_short = client.get("/predictions/availability/INFY", params={"exchange": "NSE"})
    assert avail_short.status_code == 200
    assert avail_short.json()["status"] == "insufficient_history"
    assert (
        client.post(
            "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "INFY", "exchange": "NSE"}
        ).status_code
        == 422
    )

    # 6. Stale market data -> availability=data_stale, POST -> 409 (respects PREDICTION_MAX_DATA_AGE_DAYS)
    old_end = _today_ist() - timedelta(days=12)
    sbin_stale = _fresh_yahoo_multiindex_df("SBIN.NS", num_days=160, base_price=800.0, end_date=old_end)
    _seed_market_stock_via_api(client, csrf, monkeypatch, symbol="SBIN", exchange="NSE", yahoo_df=sbin_stale)
    _train_small_synthetic_model(
        symbol="SBIN", exchange="NSE", yahoo_df=sbin_stale, artifact_root=tmp_path, sequence_length=60
    )

    avail_stale = client.get("/predictions/availability/SBIN", params={"exchange": "NSE"})
    assert avail_stale.status_code == 200
    assert avail_stale.json()["status"] == "data_stale"
    assert avail_stale.json()["data_fresh"] is False
    assert (
        client.post(
            "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "SBIN", "exchange": "NSE"}
        ).status_code
        == 409
    )

    # Raising PREDICTION_MAX_DATA_AGE_DAYS allows prediction without retraining
    monkeypatch.setenv("PREDICTION_MAX_DATA_AGE_DAYS", "30")
    get_settings.cache_clear()
    now_ok = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "SBIN", "exchange": "NSE"}
    )
    assert now_ok.status_code == 200
    assert now_ok.json()["max_data_age_days"] == 30


def test_future_dated_historical_records_rejected_by_freshness_validation(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODEL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("PREDICTION_MAX_DATA_AGE_DAYS", "5")
    get_settings.cache_clear()

    csrf = _login_verified_user(client, mock_smtp)
    future_end = _today_ist() + timedelta(days=3)
    future_df = _fresh_yahoo_multiindex_df("HDFCBANK.NS", num_days=160, base_price=1700.0, end_date=future_end)
    _train_small_synthetic_model(
        symbol="HDFCBANK", exchange="NSE", yahoo_df=future_df, artifact_root=tmp_path, sequence_length=60
    )

    stock, _ = get_or_create_stock(db_session, "HDFCBANK", exchange="NSE")
    upsert_historical_prices(db_session, stock, future_df)

    avail = client.get("/predictions/availability/HDFCBANK", params={"exchange": "NSE"})
    assert avail.status_code == 200
    avail_body = avail.json()
    assert avail_body["status"] == "invalid_market_data"
    assert avail_body["prediction_available"] is False
    assert avail_body["data_fresh"] is False
    assert avail_body["data_age_days"] is not None and avail_body["data_age_days"] < 0

    pred = client.post(
        "/predictions", headers={"X-CSRF-Token": csrf}, json={"symbol": "HDFCBANK", "exchange": "NSE"}
    )
    assert pred.status_code == 422


def test_streamlit_api_client_prediction_flow_and_expired_session_handling(
    client: TestClient,
    db_session: Session,
    mock_smtp: SentEmailCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from frontend import api_client

    monkeypatch.setenv("MODEL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("PREDICTION_MAX_DATA_AGE_DAYS", "5")
    get_settings.cache_clear()

    # Seed verified user via auth endpoint first, then authenticate strictly via frontend.api_client
    reg = client.post(
        "/auth/register",
        json={
            "email": "streamlit.user@example.com",
            "password": TEST_PASSWORD,
            "confirm_password": TEST_PASSWORD,
        },
    )
    assert reg.status_code == 201
    _, raw_token = mock_smtp.verification[-1]
    assert client.get("/auth/verify-email", params={"token": raw_token}).status_code == 200

    # Prepare one ready stock (RELIANCE NSE), one untrained BSE stock (RELIANCE BSE), and one stale NSE stock (SBIN)
    rel_nse_df = _fresh_yahoo_multiindex_df("RELIANCE.NS", num_days=160, base_price=2500.0)
    rel_bse_df = _fresh_yahoo_multiindex_df("RELIANCE.BO", num_days=160, base_price=2490.0)
    sbin_stale_df = _fresh_yahoo_multiindex_df(
        "SBIN.NS", num_days=160, base_price=800.0, end_date=_today_ist() - timedelta(days=10)
    )
    _train_small_synthetic_model(
        symbol="RELIANCE", exchange="NSE", yahoo_df=rel_nse_df, artifact_root=tmp_path, sequence_length=60
    )
    _train_small_synthetic_model(
        symbol="SBIN", exchange="NSE", yahoo_df=sbin_stale_df, artifact_root=tmp_path, sequence_length=60
    )

    for sym, ex, df_vals in (
        ("RELIANCE", "NSE", rel_nse_df),
        ("RELIANCE", "BSE", rel_bse_df),
        ("SBIN", "NSE", sbin_stale_df),
    ):
        st_obj, _ = get_or_create_stock(db_session, sym, exchange=ex)
        upsert_historical_prices(db_session, st_obj, df_vals)

    # Wire frontend.api_client to an isolated TestClient (httpx.Client subclass) + st.session_state dict
    with TestClient(client.app) as st_http:
        fake_state: dict[str, Any] = {"api_http_client": st_http}
        monkeypatch.setattr(api_client.st, "session_state", fake_state)

        login_res = api_client.login_user("streamlit.user@example.com", TEST_PASSWORD)
        assert login_res.ok is True
        assert fake_state.get("authenticated") is True
        assert fake_state.get("csrf_token")

        # 1. Availability & successful prediction for NSE RELIANCE
        avail_nse = api_client.get_prediction_availability("RELIANCE", exchange="NSE")
        assert avail_nse.ok and avail_nse.data["status"] == "ready"
        pred_nse = api_client.request_stock_prediction("RELIANCE", exchange="NSE")
        assert pred_nse.ok and pred_nse.data["yahoo_symbol"] == "RELIANCE.NS"

        # 2. BSE RELIANCE is separate (untrained -> model_not_trained / 404); suffix/exchange conflict -> 400
        avail_bse = api_client.get_prediction_availability("RELIANCE", exchange="BSE")
        assert avail_bse.ok and avail_bse.data["status"] == "model_not_trained"
        pred_bse = api_client.request_stock_prediction("RELIANCE", exchange="BSE")
        assert pred_bse.ok is False and pred_bse.status_code == 404
        conflict = api_client.request_stock_prediction("RELIANCE.BO", exchange="NSE")
        assert conflict.ok is False and conflict.status_code == 400

        # 3. Stale data handling -> data_stale / 409
        avail_sbin = api_client.get_prediction_availability("SBIN", exchange="NSE")
        assert avail_sbin.ok and avail_sbin.data["status"] == "data_stale"
        pred_sbin = api_client.request_stock_prediction("SBIN", exchange="NSE")
        assert pred_sbin.ok is False and pred_sbin.status_code == 409

        # 4. Expired session handling -> 401 and refresh_current_user clears auth state
        db_session.execute(
            update(UserSession).values(expires_at=utc_now() - timedelta(minutes=5))
        )
        db_session.commit()

        expired_avail = api_client.get_prediction_availability("RELIANCE", exchange="NSE")
        assert expired_avail.ok is False and expired_avail.status_code == 401
        expired_pred = api_client.request_stock_prediction("RELIANCE", exchange="NSE")
        assert expired_pred.ok is False and expired_pred.status_code == 401

        assert api_client.refresh_current_user() is False
        assert fake_state.get("authenticated") is False
        assert fake_state.get("csrf_token") is None
