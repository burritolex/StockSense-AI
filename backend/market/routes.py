"""FastAPI router exposing Phase 2.2 Indian stock market data endpoints."""

from __future__ import annotations

from datetime import date as DateType

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.auth.dependencies import get_current_user, require_csrf
from backend.data.exceptions import (
    DatabasePersistenceError,
    DataValidationError,
    InvalidDateRangeError,
    InvalidIntervalError,
    InvalidSymbolError,
    NoHistoricalDataError,
    SymbolNotFoundError,
    UnsupportedExchangeError,
    UpstreamDataError,
)
from backend.market.schemas import (
    FetchHistoricalDataRequest,
    FetchHistoricalDataResponse,
    HistoricalPriceResponse,
    StockListResponse,
    StockMetadataResponse,
    StockSummaryResponse,
    StoredHistoricalDataResponse,
    TechnicalIndicatorRecordResponse,
    TechnicalIndicatorsResponse,
)
from backend.market.service import (
    fetch_and_store_historical_data,
    list_stored_stocks,
    retrieve_stored_historical_data,
    retrieve_stored_technical_indicators,
)
from database.database import get_db
from database.models import User, UserSession

router = APIRouter(prefix="/market", tags=["Market Data"])


def _raise_market_http_error(exc: Exception) -> None:
    """Map market domain exceptions to safe HTTP responses without leaking traces."""
    if isinstance(
        exc,
        (InvalidSymbolError, UnsupportedExchangeError, InvalidDateRangeError, InvalidIntervalError),
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if isinstance(exc, (SymbolNotFoundError, NoHistoricalDataError)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, DataValidationError):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    if isinstance(exc, UpstreamDataError):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    if isinstance(exc, DatabasePersistenceError):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="A database error occurred while processing market data.",
        ) from exc
    raise exc


@router.post(
    "/stocks/fetch",
    response_model=FetchHistoricalDataResponse,
    status_code=status.HTTP_200_OK,
)
def fetch_and_persist_stock_prices(
    payload: FetchHistoricalDataRequest,
    _current_session: UserSession = Depends(require_csrf),
    db: Session = Depends(get_db),
) -> FetchHistoricalDataResponse:
    """Fetch historical daily prices for an Indian stock via Yahoo Finance and store in SQLite."""
    try:
        result = fetch_and_store_historical_data(
            db,
            symbol=payload.symbol,
            exchange=payload.exchange,
            start_date=payload.start_date,
            end_date=payload.end_date,
            period=payload.period,
            refresh=payload.refresh,
        )
    except Exception as exc:
        _raise_market_http_error(exc)

    return FetchHistoricalDataResponse(
        stock=StockMetadataResponse.model_validate(result.stock),
        fetched_from_yahoo=result.fetched_from_yahoo,
        records_inserted=result.records_inserted,
        records_updated=result.records_updated,
        total_records=len(result.records),
        records=[HistoricalPriceResponse.model_validate(row) for row in result.records],
    )


@router.get(
    "/stocks",
    response_model=StockListResponse,
    status_code=status.HTTP_200_OK,
)
def list_persisted_stocks(
    exchange: str | None = Query(default=None, max_length=16),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StockListResponse:
    """List stored Indian equities (NSE/BSE) along with record counts and date bounds."""
    try:
        rows = list_stored_stocks(db, exchange=exchange)
    except Exception as exc:
        _raise_market_http_error(exc)

    summaries = [
        StockSummaryResponse(
            id=stock.id,
            symbol=stock.symbol,
            exchange=stock.exchange,
            yahoo_symbol=stock.yahoo_symbol,
            currency=stock.currency,
            created_at=stock.created_at,
            updated_at=stock.updated_at,
            record_count=count,
            earliest_date=earliest,
            latest_date=latest,
        )
        for stock, count, earliest, latest in rows
    ]
    return StockListResponse(total_stocks=len(summaries), stocks=summaries)


@router.get(
    "/stocks/{symbol}/prices",
    response_model=StoredHistoricalDataResponse,
    status_code=status.HTTP_200_OK,
)
def get_stored_stock_prices(
    symbol: str,
    exchange: str | None = Query(default=None, max_length=16),
    start_date: DateType | None = Query(default=None),
    end_date: DateType | None = Query(default=None),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StoredHistoricalDataResponse:
    """Retrieve stored historical daily OHLCV prices for an Indian stock."""
    try:
        stock, records = retrieve_stored_historical_data(
            db,
            symbol=symbol,
            exchange=exchange,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        _raise_market_http_error(exc)

    earliest = records[0].date if records else None
    latest = records[-1].date if records else None
    return StoredHistoricalDataResponse(
        stock=StockMetadataResponse.model_validate(stock),
        total_records=len(records),
        earliest_date=earliest,
        latest_date=latest,
        records=[HistoricalPriceResponse.model_validate(row) for row in records],
    )


def _round_optional_indicator(value: object) -> float | None:
    """Round computed indicator values to 4 decimals at serialization, preserving None/NaN."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), 4)


@router.get(
    "/stocks/{symbol}/indicators",
    response_model=TechnicalIndicatorsResponse,
    status_code=status.HTTP_200_OK,
)
def get_stock_technical_indicators(
    symbol: str,
    exchange: str | None = Query(default=None, max_length=16),
    start_date: DateType | None = Query(default=None),
    end_date: DateType | None = Query(default=None),
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TechnicalIndicatorsResponse:
    """Calculate and return technical indicators from stored OHLCV data for an Indian stock."""
    try:
        stock, indicator_df = retrieve_stored_technical_indicators(
            db,
            symbol=symbol,
            exchange=exchange,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        _raise_market_http_error(exc)

    serialized_records = [
        TechnicalIndicatorRecordResponse(
            date=pd.Timestamp(row.date).date(),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            adj_close=None if pd.isna(row.adj_close) else float(row.adj_close),
            volume=int(row.volume),
            sma_20=_round_optional_indicator(row.sma_20),
            sma_50=_round_optional_indicator(row.sma_50),
            ema_12=_round_optional_indicator(row.ema_12),
            ema_26=_round_optional_indicator(row.ema_26),
            rsi_14=_round_optional_indicator(row.rsi_14),
            macd=_round_optional_indicator(row.macd),
            macd_signal=_round_optional_indicator(row.macd_signal),
            macd_histogram=_round_optional_indicator(row.macd_histogram),
        )
        for row in indicator_df.itertuples(index=False)
    ]
    earliest = serialized_records[0].date if serialized_records else None
    latest = serialized_records[-1].date if serialized_records else None
    return TechnicalIndicatorsResponse(
        stock=StockMetadataResponse.model_validate(stock),
        total_records=len(serialized_records),
        earliest_date=earliest,
        latest_date=latest,
        records=serialized_records,
    )
