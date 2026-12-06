"""Pydantic request and response schemas for Indian equity market data endpoints."""

from __future__ import annotations

from datetime import date as DateType
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class FetchHistoricalDataRequest(BaseModel):
    """Request payload to fetch and persist historical daily OHLCV data."""

    symbol: str = Field(..., min_length=1, max_length=40)
    exchange: str | None = Field(default=None, max_length=16)
    start_date: DateType | None = None
    end_date: DateType | None = None
    period: str | None = Field(default=None, max_length=16)
    refresh: bool = False


class StockMetadataResponse(BaseModel):
    """Metadata for a persisted NSE/BSE equity."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    symbol: str
    exchange: str
    yahoo_symbol: str
    currency: str
    created_at: datetime
    updated_at: datetime


class StockSummaryResponse(StockMetadataResponse):
    """Stored stock metadata including persisted candle count and date coverage."""

    record_count: int
    earliest_date: DateType | None
    latest_date: DateType | None


class StockListResponse(BaseModel):
    """Response listing all persisted Indian equities."""

    total_stocks: int
    stocks: list[StockSummaryResponse]


class HistoricalPriceResponse(BaseModel):
    """Single daily historical OHLCV candle."""

    model_config = ConfigDict(from_attributes=True)

    date: DateType
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None
    volume: int


class FetchHistoricalDataResponse(BaseModel):
    """Response for fetching/persisting or serving cached historical data."""

    stock: StockMetadataResponse
    fetched_from_yahoo: bool
    records_inserted: int
    records_updated: int
    total_records: int
    records: list[HistoricalPriceResponse]


class StoredHistoricalDataResponse(BaseModel):
    """Response for retrieving stored historical OHLCV records from SQLite."""

    stock: StockMetadataResponse
    total_records: int
    earliest_date: DateType | None
    latest_date: DateType | None
    records: list[HistoricalPriceResponse]


class TechnicalIndicatorRecordResponse(BaseModel):
    """Single daily OHLCV candle paired with calculated technical indicators."""

    date: DateType
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None
    volume: int
    sma_20: float | None
    sma_50: float | None
    ema_12: float | None
    ema_26: float | None
    rsi_14: float | None
    macd: float | None
    macd_signal: float | None
    macd_histogram: float | None


class TechnicalIndicatorsResponse(BaseModel):
    """Response returning stored OHLCV prices alongside computed technical indicators."""

    stock: StockMetadataResponse
    total_records: int
    earliest_date: DateType | None
    latest_date: DateType | None
    records: list[TechnicalIndicatorRecordResponse]
