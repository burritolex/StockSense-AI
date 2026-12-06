"""Orchestration service for Indian equity market fetching, caching, and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as DateType
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy.orm import Session

from backend.data.exceptions import InvalidDateRangeError, NoHistoricalDataError, SymbolNotFoundError
from backend.data.repository import (
    get_historical_prices,
    get_or_create_stock,
    get_stock,
    list_stocks,
    upsert_historical_prices,
)
from backend.data.symbols import normalize_indian_symbol
from backend.data.yahoo_service import fetch_historical_data
from backend.indicators import compute_technical_indicators
from database.models import HistoricalPrice, Stock

_IST_OFFSET = timezone(timedelta(hours=5, minutes=30))


def _expected_weekdays(start_date: DateType, end_date_inclusive: DateType) -> set[DateType]:
    """Return all Monday-Friday dates in the closed interval [start_date, end_date_inclusive]."""
    if start_date > end_date_inclusive:
        return set()
    total_days = (end_date_inclusive - start_date).days + 1
    return {
        day
        for offset in range(total_days)
        if (day := start_date + timedelta(days=offset)).weekday() < 5
    }


def _is_cached_range_complete(
    cached: list[HistoricalPrice],
    start_date: DateType,
    end_date: DateType,
) -> bool:
    """Return True only when cached bars cover every weekday in [start_date, end_date).

    Weekends are ignored as non-trading days, while any missing weekday (whether a missing
    trading day or an exchange holiday, since no NSE/BSE holiday calendar is bundled) is
    conservatively treated as a cache miss so partial or gapped ranges are never served
    as complete.
    """
    if not cached:
        return False
    effective_end = end_date - timedelta(days=1)
    expected = _expected_weekdays(start_date, effective_end)
    if not expected:
        return False
    cached_dates = {row.date for row in cached}
    return expected.issubset(cached_dates)


def _today_ist() -> DateType:
    """Return today's calendar date in Asia/Kolkata (IST)."""
    return datetime.now(_IST_OFFSET).date()


def _validate_date_range(
    start_date: DateType | None,
    end_date: DateType | None,
    *,
    period: str | None = None,
    allow_equal_bounds: bool = False,
) -> None:
    """Validate requested historical date range and reject future dates."""
    today_ist = _today_ist()

    if period is not None and (start_date is not None or end_date is not None):
        raise InvalidDateRangeError("Specify either start_date/end_date or period, not both.")

    if end_date is not None and start_date is None:
        raise InvalidDateRangeError("start_date is required when end_date is specified.")

    if start_date is not None and start_date > today_ist:
        raise InvalidDateRangeError("start_date cannot be in the future.")

    if end_date is not None and end_date > today_ist:
        raise InvalidDateRangeError("end_date cannot be in the future.")

    if start_date is not None and end_date is not None:
        if allow_equal_bounds:
            if start_date > end_date:
                raise InvalidDateRangeError("start_date cannot be later than end_date.")
        elif start_date >= end_date:
            raise InvalidDateRangeError("start_date must be strictly earlier than end_date.")


@dataclass(frozen=True)
class FetchAndStoreResult:
    stock: Stock
    fetched_from_yahoo: bool
    records_inserted: int
    records_updated: int
    records: list[HistoricalPrice]


def fetch_and_store_historical_data(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
    period: str | None = None,
    refresh: bool = False,
) -> FetchAndStoreResult:
    """Fetch Indian equity historical prices (or return completed cache) and persist them."""
    normalized = normalize_indian_symbol(symbol, exchange=exchange)
    _validate_date_range(start_date, end_date, period=period, allow_equal_bounds=False)

    today_ist = _today_ist()
    if (
        not refresh
        and period is None
        and start_date is not None
        and end_date is not None
        and end_date < today_ist
    ):
        existing_stock = get_stock(db, normalized.yahoo_symbol)
        if existing_stock is not None:
            effective_end = end_date - timedelta(days=1)
            cached = get_historical_prices(
                db,
                existing_stock.id,
                start_date=start_date,
                end_date=effective_end,
            )
            if _is_cached_range_complete(cached, start_date, end_date):
                return FetchAndStoreResult(
                    stock=existing_stock,
                    fetched_from_yahoo=False,
                    records_inserted=0,
                    records_updated=0,
                    records=cached,
                )

    df = fetch_historical_data(
        normalized.yahoo_symbol,
        start_date=start_date,
        end_date=end_date,
        period=period,
    )
    stock, _created = get_or_create_stock(db, normalized.yahoo_symbol)
    inserted, updated = upsert_historical_prices(db, stock, df)

    query_start = start_date if start_date is not None else pd.Timestamp(df["date"].min()).date()
    query_end = (
        end_date - timedelta(days=1)
        if end_date is not None
        else pd.Timestamp(df["date"].max()).date()
    )
    stored_records = get_historical_prices(
        db,
        stock.id,
        start_date=query_start,
        end_date=query_end,
    )

    return FetchAndStoreResult(
        stock=stock,
        fetched_from_yahoo=True,
        records_inserted=inserted,
        records_updated=updated,
        records=stored_records,
    )


def retrieve_stored_historical_data(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
) -> tuple[Stock, list[HistoricalPrice]]:
    """Retrieve stored historical prices for a persisted NSE/BSE equity."""
    normalized = normalize_indian_symbol(symbol, exchange=exchange)
    _validate_date_range(start_date, end_date, period=None, allow_equal_bounds=True)

    stock = get_stock(db, normalized.yahoo_symbol)
    if stock is None:
        raise SymbolNotFoundError(
            f"No stored historical data found for '{normalized.yahoo_symbol}'. Fetch historical data first."
        )

    records = get_historical_prices(
        db,
        stock.id,
        start_date=start_date,
        end_date=end_date,
    )
    return stock, records


def list_stored_stocks(
    db: Session,
    *,
    exchange: str | None = None,
) -> list[tuple[Stock, int, DateType | None, DateType | None]]:
    """List persisted NSE/BSE stocks with record counts and date coverage."""
    return list_stocks(db, exchange=exchange)


def retrieve_stored_technical_indicators(
    db: Session,
    *,
    symbol: str,
    exchange: str | None = None,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
) -> tuple[Stock, pd.DataFrame]:
    """Compute technical indicators dynamically from stored OHLCV data without fetching Yahoo."""
    normalized = normalize_indian_symbol(symbol, exchange=exchange)
    _validate_date_range(start_date, end_date, period=None, allow_equal_bounds=True)

    stock = get_stock(db, normalized.yahoo_symbol)
    if stock is None:
        raise SymbolNotFoundError(
            f"No stored historical data found for '{normalized.yahoo_symbol}'. Fetch historical data first."
        )

    # Fetch up to end_date (without start_date truncation yet) so earlier stored bars provide
    # causal warm-up history without any look-ahead from dates after end_date.
    rows = get_historical_prices(db, stock.id, start_date=None, end_date=end_date)
    if not rows:
        raise NoHistoricalDataError(
            f"No stored historical price data available for '{normalized.yahoo_symbol}' in the requested range."
        )

    df = pd.DataFrame(
        [
            {
                "date": row.date,
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "adj_close": float(row.adj_close) if row.adj_close is not None else None,
                "volume": int(row.volume),
            }
            for row in rows
        ]
    )
    indicator_df = compute_technical_indicators(df)

    if start_date is not None:
        indicator_df = indicator_df[indicator_df["date"].dt.date >= start_date].reset_index(
            drop=True
        )

    if indicator_df.empty:
        raise NoHistoricalDataError(
            f"No stored historical price data available for '{normalized.yahoo_symbol}' in the requested range."
        )

    return stock, indicator_df
