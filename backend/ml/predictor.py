"""Inference, availability, and freshness validation for per-stock NSE/BSE LSTM models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date as DateType
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.data.repository import get_historical_prices, get_stock
from backend.ml.artifacts import inspect_stock_model_artifact, load_stock_model_artifact
from backend.ml.config import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_SEQUENCE_LENGTH,
    MLDatasetConfig,
    StockIdentity,
)
from backend.ml.exceptions import (
    ArtifactPersistenceError,
    InsufficientHistoricalDataError,
    MLDataPreparationError,
    MLDataValidationError,
    ModelNotFoundError,
    PredictionError,
    StaleMarketDataError,
    StockNotFoundForMLError,
)
from backend.ml.preprocessing import StockMinMaxScaler, prepare_feature_dataframe

_IST_OFFSET = timezone(timedelta(hours=5, minutes=30))
DEFAULT_MAX_DATA_AGE_DAYS = 5

EXPERIMENTAL_DISCLAIMER = (
    "Experimental Machine Learning Forecast: Predictions are generated from historical OHLCV "
    "and technical indicators for educational/research use only, may be inaccurate, and must "
    "not be treated as financial advice or a guarantee of future returns."
)
NEXT_SESSION_NOTE = (
    "Forecast targets the next chronological NSE/BSE trading session closing price after "
    "the last available historical bar (weekends and exchange holidays are not trading days)."
)


def _today_ist() -> DateType:
    """Return today's calendar date in Asia/Kolkata (IST)."""
    return datetime.now(_IST_OFFSET).date()


@dataclass(frozen=True)
class PredictionAvailabilityResult:
    """Detailed readiness report covering database coverage, artifact validity, and freshness."""

    identity: StockIdentity
    status: str
    prediction_available: bool
    model_available: bool
    stock_in_database: bool
    data_fresh: bool
    stored_record_count: int
    last_available_date: DateType | None
    data_age_days: int | None
    max_data_age_days: int
    model_version: str | None
    model_trained_at_utc: str | None
    lookback_window: int | None
    detail: str


@dataclass(frozen=True)
class PredictionResult:
    """Next-trading-session closing price prediction output in INR."""

    identity: StockIdentity
    currency: str
    predicted_close_inr: float
    last_available_close_inr: float
    last_available_date: DateType
    predicted_change_inr: float
    predicted_change_percent: float | None
    model_version: str
    model_trained_at_utc: str
    lookback_window: int
    generated_at_utc: str
    data_freshness_status: str
    data_age_days: int
    max_data_age_days: int
    target_session_note: str
    disclaimer: str


def _rows_to_ohlcv_dataframe(rows: list[Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": row.date,
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": int(row.volume),
            }
            for row in rows
        ]
    )


def _extract_model_spec(
    metadata: dict[str, Any],
    feature_scaler: StockMinMaxScaler,
    target_scaler: StockMinMaxScaler,
    identity: StockIdentity,
) -> tuple[int, tuple[str, ...], str, str, str]:
    raw_seq_len = metadata.get("sequence_length")
    if isinstance(raw_seq_len, bool) or not isinstance(raw_seq_len, int) or raw_seq_len < 1:
        raise ArtifactPersistenceError(
            f"Invalid sequence_length in model metadata for '{identity.model_key}'."
        )

    raw_features = metadata.get("feature_columns")
    if not isinstance(raw_features, list) or not all(isinstance(col, str) for col in raw_features):
        raise ArtifactPersistenceError(
            f"Invalid feature_columns in model metadata for '{identity.model_key}'."
        )
    feature_columns = tuple(raw_features)
    if feature_columns != feature_scaler.feature_names:
        raise ArtifactPersistenceError(
            f"Model feature_columns mismatch with persisted feature scaler for '{identity.model_key}'."
        )

    target_col = metadata.get("target_column")
    if not isinstance(target_col, str) or (target_col,) != target_scaler.feature_names:
        raise ArtifactPersistenceError(
            f"Model target_column mismatch with persisted target scaler for '{identity.model_key}'."
        )
    if target_col not in feature_columns:
        raise ArtifactPersistenceError(
            f"Target column '{target_col}' is missing from feature_columns for '{identity.model_key}'."
        )

    model_version = str(metadata.get("model_version") or "unknown")
    trained_at_utc = str(metadata.get("trained_at_utc") or "")
    return raw_seq_len, feature_columns, target_col, model_version, trained_at_utc


def _validate_freshness(
    latest_date: DateType,
    *,
    max_data_age_days: int,
    reference_date: DateType | None = None,
) -> int:
    ref_date = reference_date if reference_date is not None else _today_ist()
    age_days = (ref_date - latest_date).days
    if age_days < 0:
        raise MLDataValidationError(
            f"Latest stored market data ({latest_date.isoformat()}) is in the future relative to {ref_date.isoformat()}."
        )
    if age_days > max_data_age_days:
        raise StaleMarketDataError(
            f"Latest stored market data ({latest_date.isoformat()}) is {age_days} calendar day(s) old, "
            f"exceeding the allowed freshness threshold of {max_data_age_days} day(s). "
            "Refresh market data via /market/stocks/fetch before requesting a prediction."
        )
    return age_days


def check_prediction_availability(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    artifact_root: Path | str = DEFAULT_ARTIFACT_ROOT,
    max_data_age_days: int = DEFAULT_MAX_DATA_AGE_DAYS,
    reference_date: DateType | None = None,
) -> PredictionAvailabilityResult:
    """Inspect DB coverage, artifact integrity, and freshness without fetching or training."""
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    root_path = Path(artifact_root)
    ref_date = reference_date if reference_date is not None else _today_ist()

    stock = get_stock(db, identity.yahoo_symbol)
    rows = get_historical_prices(db, stock.id) if stock is not None else []
    stored_count = len(rows)
    last_date: DateType | None = rows[-1].date if rows else None
    age_days: int | None = (ref_date - last_date).days if last_date is not None else None
    is_fresh = age_days is not None and 0 <= age_days <= max_data_age_days

    model_available = False
    artifact_corrupted = False
    artifact_error_detail: str | None = None
    model_version: str | None = None
    trained_at_utc: str | None = None
    lookback_window: int | None = None
    meta_dict: dict[str, Any] | None = None

    try:
        meta_dict = inspect_stock_model_artifact(identity, artifact_root=root_path)
        seq_len_val = meta_dict.get("sequence_length")
        lookback_window = (
            int(seq_len_val)
            if isinstance(seq_len_val, int) and not isinstance(seq_len_val, bool)
            else None
        )
        model_version = str(meta_dict.get("model_version") or "unknown")
        trained_at_utc = str(meta_dict.get("trained_at_utc") or "")
        model_available = True
    except ModelNotFoundError as exc:
        artifact_error_detail = str(exc)
    except ArtifactPersistenceError as exc:
        artifact_corrupted = True
        artifact_error_detail = str(exc)

    if stock is None:
        return PredictionAvailabilityResult(
            identity=identity,
            status="stock_not_found",
            prediction_available=False,
            model_available=model_available,
            stock_in_database=False,
            data_fresh=False,
            stored_record_count=0,
            last_available_date=None,
            data_age_days=None,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=f"No historical records exist for '{identity.yahoo_symbol}' in the database.",
        )

    if artifact_corrupted:
        return PredictionAvailabilityResult(
            identity=identity,
            status="artifact_corrupted",
            prediction_available=False,
            model_available=False,
            stock_in_database=True,
            data_fresh=is_fresh,
            stored_record_count=stored_count,
            last_available_date=last_date,
            data_age_days=age_days,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=artifact_error_detail or "Saved model artifact is corrupted or incompatible.",
        )

    if not model_available or meta_dict is None:
        return PredictionAvailabilityResult(
            identity=identity,
            status="model_not_trained",
            prediction_available=False,
            model_available=False,
            stock_in_database=True,
            data_fresh=is_fresh,
            stored_record_count=stored_count,
            last_available_date=last_date,
            data_age_days=age_days,
            max_data_age_days=max_data_age_days,
            model_version=None,
            model_trained_at_utc=None,
            lookback_window=None,
            detail=artifact_error_detail
            or f"No trained LSTM model exists yet for '{identity.model_key}'.",
        )

    if not rows or last_date is None or age_days is None:
        return PredictionAvailabilityResult(
            identity=identity,
            status="insufficient_history",
            prediction_available=False,
            model_available=True,
            stock_in_database=True,
            data_fresh=False,
            stored_record_count=0,
            last_available_date=None,
            data_age_days=None,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=f"Stock '{identity.yahoo_symbol}' has no stored historical prices.",
        )

    if age_days < 0:
        return PredictionAvailabilityResult(
            identity=identity,
            status="invalid_market_data",
            prediction_available=False,
            model_available=True,
            stock_in_database=True,
            data_fresh=False,
            stored_record_count=stored_count,
            last_available_date=last_date,
            data_age_days=age_days,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=(
                f"Latest stored price ({last_date.isoformat()}) is in the future relative to {ref_date.isoformat()}."
            ),
        )

    if not is_fresh:
        return PredictionAvailabilityResult(
            identity=identity,
            status="data_stale",
            prediction_available=False,
            model_available=True,
            stock_in_database=True,
            data_fresh=False,
            stored_record_count=stored_count,
            last_available_date=last_date,
            data_age_days=age_days,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=(
                f"Latest stored price ({last_date.isoformat()}) is {age_days} day(s) old "
                f"(max {max_data_age_days} day(s)). Refresh historical data first."
            ),
        )

    effective_seq_len = lookback_window or DEFAULT_SEQUENCE_LENGTH
    try:
        feat_cols = tuple(meta_dict.get("feature_columns", []))
        target_col = str(meta_dict.get("target_column", "close"))
        cfg = MLDatasetConfig(
            sequence_length=effective_seq_len,
            feature_columns=feat_cols,
            target_column=target_col,
        )
        usable_df, _, _ = prepare_feature_dataframe(_rows_to_ohlcv_dataframe(rows), config=cfg)
        if len(usable_df) < effective_seq_len:
            raise InsufficientHistoricalDataError(
                f"Only {len(usable_df)} post-warmup rows available; need at least {effective_seq_len}."
            )
    except MLDataPreparationError as exc:
        return PredictionAvailabilityResult(
            identity=identity,
            status="insufficient_history",
            prediction_available=False,
            model_available=True,
            stock_in_database=True,
            data_fresh=True,
            stored_record_count=stored_count,
            last_available_date=last_date,
            data_age_days=age_days,
            max_data_age_days=max_data_age_days,
            model_version=model_version,
            model_trained_at_utc=trained_at_utc,
            lookback_window=lookback_window,
            detail=str(exc),
        )

    return PredictionAvailabilityResult(
        identity=identity,
        status="ready",
        prediction_available=True,
        model_available=True,
        stock_in_database=True,
        data_fresh=True,
        stored_record_count=stored_count,
        last_available_date=last_date,
        data_age_days=age_days,
        max_data_age_days=max_data_age_days,
        model_version=model_version,
        model_trained_at_utc=trained_at_utc,
        lookback_window=lookback_window,
        detail="Trained model and fresh historical market data are ready for prediction.",
    )


def predict_next_close(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    artifact_root: Path | str = DEFAULT_ARTIFACT_ROOT,
    max_data_age_days: int = DEFAULT_MAX_DATA_AGE_DAYS,
    reference_date: DateType | None = None,
) -> PredictionResult:
    """Generate one next-trading-session closing price forecast from DB data + saved LSTM.

    Never refits scalers, never trains/retrains models, and never fetches from Yahoo Finance.
    """
    identity = StockIdentity.from_symbol(symbol, exchange=exchange)
    root_path = Path(artifact_root)

    stock = get_stock(db, identity.yahoo_symbol)
    if stock is None:
        raise StockNotFoundForMLError(
            f"Stock '{identity.yahoo_symbol}' is not stored in the database. Fetch historical prices first."
        )

    artifact = load_stock_model_artifact(identity, artifact_root=root_path)
    (
        sequence_length,
        feature_columns,
        target_column,
        model_version,
        trained_at_utc,
    ) = _extract_model_spec(
        artifact.metadata,
        artifact.feature_scaler,
        artifact.target_scaler,
        identity,
    )

    rows = get_historical_prices(db, stock.id)
    if not rows:
        raise InsufficientHistoricalDataError(
            f"Stock '{identity.yahoo_symbol}' has no stored historical price records."
        )

    age_days = _validate_freshness(
        rows[-1].date,
        max_data_age_days=max_data_age_days,
        reference_date=reference_date,
    )

    cfg = MLDatasetConfig(
        sequence_length=sequence_length,
        feature_columns=feature_columns,
        target_column=target_column,
    )
    usable_df, _, _ = prepare_feature_dataframe(_rows_to_ohlcv_dataframe(rows), config=cfg)
    if len(usable_df) < sequence_length:
        raise InsufficientHistoricalDataError(
            f"Stock '{identity.yahoo_symbol}' has {len(usable_df)} post-warmup trading day(s), "
            f"insufficient for lookback window of {sequence_length} trading days."
        )

    latest_window_df = usable_df.iloc[-sequence_length:]
    raw_window = latest_window_df[list(feature_columns)].to_numpy(dtype=np.float64)
    scaled_window = artifact.feature_scaler.transform(
        raw_window,
        identity=identity,
    ).reshape(1, sequence_length, len(feature_columns))

    try:
        raw_output = artifact.model.predict(scaled_window, verbose=0)
    except Exception as exc:
        raise PredictionError(
            f"LSTM inference failed for '{identity.model_key}'."
        ) from exc

    scaled_pred = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    if scaled_pred.shape != (1,) or not np.isfinite(scaled_pred).all():
        raise PredictionError(
            f"Model produced an invalid or non-finite prediction for '{identity.model_key}'."
        )

    predicted_inr_arr = artifact.target_scaler.inverse_transform(
        scaled_pred,
        identity=identity,
    )
    predicted_close_inr = float(predicted_inr_arr[0])
    if not math.isfinite(predicted_close_inr):
        raise PredictionError(
            f"Inverse-transformed prediction is non-finite for '{identity.model_key}'."
        )

    last_close_inr = float(latest_window_df["close"].iloc[-1])
    last_date = pd.Timestamp(latest_window_df["date"].iloc[-1]).date()
    change_inr = predicted_close_inr - last_close_inr
    change_pct = (change_inr / last_close_inr) * 100.0 if last_close_inr > 0.0 else None
    generated_at_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    return PredictionResult(
        identity=identity,
        currency=stock.currency or "INR",
        predicted_close_inr=predicted_close_inr,
        last_available_close_inr=last_close_inr,
        last_available_date=last_date,
        predicted_change_inr=change_inr,
        predicted_change_percent=change_pct,
        model_version=model_version,
        model_trained_at_utc=trained_at_utc,
        lookback_window=sequence_length,
        generated_at_utc=generated_at_utc,
        data_freshness_status="fresh",
        data_age_days=age_days,
        max_data_age_days=max_data_age_days,
        target_session_note=NEXT_SESSION_NOTE,
        disclaimer=EXPERIMENTAL_DISCLAIMER,
    )
