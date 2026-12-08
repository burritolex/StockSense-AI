"""Protected FastAPI router for Phase 4.3 Indian stock LSTM prediction endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.auth.dependencies import get_current_user, require_csrf
from backend.config import get_settings
from backend.data.exceptions import (
    DatabasePersistenceError,
    DataValidationError,
    InvalidSymbolError,
    UnsupportedExchangeError,
)
from backend.ml.exceptions import (
    ArtifactPersistenceError,
    InsufficientHistoricalDataError,
    MLConfigurationError,
    MLDataValidationError,
    ModelNotFoundError,
    PredictionError,
    ScalerUsageError,
    StaleMarketDataError,
    StockNotFoundForMLError,
)
from backend.ml.predictor import check_prediction_availability, predict_next_close
from backend.predictions.schemas import (
    PredictionAvailabilityResponse,
    PredictionRequest,
    PredictionResponse,
)
from database.database import get_db
from database.models import User, UserSession

router = APIRouter(prefix="/predictions", tags=["Predictions"])


def _raise_prediction_http_error(exc: Exception) -> None:
    """Map prediction and validation errors to safe HTTP responses without leaking paths."""
    if isinstance(exc, (InvalidSymbolError, UnsupportedExchangeError, MLConfigurationError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, (StockNotFoundForMLError, ModelNotFoundError)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, StaleMarketDataError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if isinstance(
        exc,
        (InsufficientHistoricalDataError, MLDataValidationError, DataValidationError),
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if isinstance(
        exc,
        (ArtifactPersistenceError, ScalerUsageError, PredictionError, DatabasePersistenceError),
    ):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Trained model artifact or inference verification failed; prediction could not be completed.",
        ) from exc
    raise exc


@router.get(
    "/availability/{symbol}",
    response_model=PredictionAvailabilityResponse,
    status_code=status.HTTP_200_OK,
)
def get_stock_prediction_availability(
    symbol: str,
    exchange: str | None = Query(default=None, max_length=16),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PredictionAvailabilityResponse:
    """Check whether an NSE/BSE stock has a valid trained LSTM model and fresh DB data."""
    settings = get_settings()
    try:
        result = check_prediction_availability(
            db,
            symbol=symbol,
            exchange=exchange,
            artifact_root=settings.MODEL_ARTIFACT_ROOT,
            max_data_age_days=settings.PREDICTION_MAX_DATA_AGE_DAYS,
        )
    except Exception as exc:
        _raise_prediction_http_error(exc)

    return PredictionAvailabilityResponse(
        exchange=result.identity.exchange,
        symbol=result.identity.symbol,
        yahoo_symbol=result.identity.yahoo_symbol,
        status=result.status,
        prediction_available=result.prediction_available,
        model_available=result.model_available,
        stock_in_database=result.stock_in_database,
        data_fresh=result.data_fresh,
        stored_record_count=result.stored_record_count,
        last_available_date=result.last_available_date,
        data_age_days=result.data_age_days,
        max_data_age_days=result.max_data_age_days,
        model_version=result.model_version,
        model_trained_at_utc=result.model_trained_at_utc,
        lookback_window=result.lookback_window,
        detail=result.detail,
    )


@router.post(
    "",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def generate_stock_prediction(
    payload: PredictionRequest,
    _current_session: UserSession = Depends(require_csrf),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Generate a next-trading-session closing price prediction for one NSE/BSE stock."""
    settings = get_settings()
    try:
        result = predict_next_close(
            db,
            symbol=payload.symbol,
            exchange=payload.exchange,
            artifact_root=settings.MODEL_ARTIFACT_ROOT,
            max_data_age_days=settings.PREDICTION_MAX_DATA_AGE_DAYS,
        )
    except Exception as exc:
        _raise_prediction_http_error(exc)

    return PredictionResponse(
        exchange=result.identity.exchange,
        symbol=result.identity.symbol,
        yahoo_symbol=result.identity.yahoo_symbol,
        currency=result.currency,
        predicted_close_inr=round(result.predicted_close_inr, 4),
        last_available_close_inr=round(result.last_available_close_inr, 4),
        last_available_date=result.last_available_date,
        predicted_change_inr=round(result.predicted_change_inr, 4),
        predicted_change_percent=(
            round(result.predicted_change_percent, 4)
            if result.predicted_change_percent is not None
            else None
        ),
        model_version=result.model_version,
        model_trained_at_utc=result.model_trained_at_utc,
        lookback_window=result.lookback_window,
        generated_at_utc=result.generated_at_utc,
        data_freshness_status=result.data_freshness_status,
        data_age_days=result.data_age_days,
        max_data_age_days=result.max_data_age_days,
        target_session_note=result.target_session_note,
        disclaimer=result.disclaimer,
    )
