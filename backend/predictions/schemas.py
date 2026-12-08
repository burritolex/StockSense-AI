"""Pydantic request and response schemas for Indian stock LSTM prediction endpoints."""

from __future__ import annotations

from datetime import date as DateType

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request payload to run next-trading-session LSTM closing price prediction."""

    symbol: str = Field(..., min_length=1, max_length=40)
    exchange: str | None = Field(default=None, max_length=16)


class PredictionResponse(BaseModel):
    """Structured INR next-trading-session LSTM forecast response."""

    exchange: str
    symbol: str
    yahoo_symbol: str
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


class PredictionAvailabilityResponse(BaseModel):
    """Availability, model artifact integrity, and freshness report for one stock."""

    exchange: str
    symbol: str
    yahoo_symbol: str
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
