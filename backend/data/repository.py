"""SQLAlchemy persistence repository for Indian stocks and historical OHLCV prices."""

from __future__ import annotations

import logging
from datetime import date as DateType
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.data.exceptions import DatabasePersistenceError
from backend.data.symbols import (
    IndianExchange,
    normalize_exchange,
    normalize_indian_symbol,
)
from backend.data.validation import normalize_and_validate_ohlcv
from database.models import HistoricalPrice, Stock, utc_now

logger = logging.getLogger(__name__)


_PRICE_QUANTUM = Decimal("0.0001")


def _to_decimal(value: object) -> Decimal:
    """Convert numeric price values to 4-decimal-place Decimal for Numeric(14, 4)."""
    raw = Decimal(str(value)) if isinstance(value, (Decimal, int, str)) else Decimal(str(float(value)))
    return raw.quantize(_PRICE_QUANTUM, rounding=ROUND_HALF_UP)


def get_stock(
    db: Session,
    symbol: str,
    exchange: str | IndianExchange | None = None,
) -> Stock | None:
    """Retrieve a persisted Stock by normalized NSE/BSE identity, or None if not stored."""
    normalized = normalize_indian_symbol(symbol, exchange=exchange)
    try:
        return db.scalar(
            select(Stock).where(Stock.yahoo_symbol == normalized.yahoo_symbol)
        )
    except SQLAlchemyError as exc:
        logger.error("Database read failed for stock %s: %s", normalized.yahoo_symbol, type(exc).__name__)
        raise DatabasePersistenceError("Failed to query stock metadata from database.") from exc


def get_or_create_stock(
    db: Session,
    symbol: str,
    exchange: str | IndianExchange | None = None,
) -> tuple[Stock, bool]:
    """Retrieve an existing Stock or create it in INR currency. Returns (stock, created)."""
    normalized = normalize_indian_symbol(symbol, exchange=exchange)
    try:
        existing = db.scalar(
            select(Stock).where(Stock.yahoo_symbol == normalized.yahoo_symbol)
        )
        if existing is not None:
            return existing, False

        now = utc_now()
        stock = Stock(
            symbol=normalized.base_symbol,
            exchange=normalized.exchange.value,
            yahoo_symbol=normalized.yahoo_symbol,
            currency="INR",
            created_at=now,
            updated_at=now,
        )
        db.add(stock)
        db.commit()
        db.refresh(stock)
        return stock, True
    except IntegrityError as exc:
        db.rollback()
        try:
            existing = db.scalar(
                select(Stock).where(Stock.yahoo_symbol == normalized.yahoo_symbol)
            )
        except SQLAlchemyError as inner_exc:
            db.rollback()
            raise DatabasePersistenceError("Failed to persist stock metadata.") from inner_exc
        if existing is not None:
            return existing, False
        logger.error("Integrity error persisting stock %s: %s", normalized.yahoo_symbol, type(exc).__name__)
        raise DatabasePersistenceError("Failed to persist stock metadata.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error persisting stock %s: %s", normalized.yahoo_symbol, type(exc).__name__)
        raise DatabasePersistenceError("Failed to persist stock metadata.") from exc


def list_stocks(
    db: Session,
    exchange: str | IndianExchange | None = None,
) -> list[tuple[Stock, int, DateType | None, DateType | None]]:
    """Return stored Indian stocks with record count and earliest/latest candle dates."""
    target_exchange = normalize_exchange(exchange) if exchange is not None else None
    try:
        stmt = (
            select(
                Stock,
                func.count(HistoricalPrice.id),
                func.min(HistoricalPrice.date),
                func.max(HistoricalPrice.date),
            )
            .outerjoin(HistoricalPrice, HistoricalPrice.stock_id == Stock.id)
            .group_by(Stock.id)
            .order_by(Stock.exchange.asc(), Stock.symbol.asc())
        )
        if target_exchange is not None:
            stmt = stmt.where(Stock.exchange == target_exchange.value)

        rows = db.execute(stmt).all()
        return [
            (stock, int(count or 0), earliest, latest)
            for stock, count, earliest, latest in rows
        ]
    except SQLAlchemyError as exc:
        logger.error("Database error listing stocks: %s", type(exc).__name__)
        raise DatabasePersistenceError("Failed to list stored stocks from database.") from exc


def upsert_historical_prices(
    db: Session,
    stock: Stock,
    df: pd.DataFrame,
) -> tuple[int, int]:
    """Validate and upsert OHLCV records for a Stock. Returns (inserted_count, updated_count)."""
    validated = normalize_and_validate_ohlcv(df, expected_yahoo_symbol=stock.yahoo_symbol)
    has_adj_close = "adj_close" in validated.columns

    records_by_date: dict[DateType, dict[str, object]] = {}
    for row in validated.itertuples(index=False):
        candle_date = pd.Timestamp(row.date).date()
        adj_val = (
            _to_decimal(row.adj_close)
            if has_adj_close and not pd.isna(row.adj_close)
            else None
        )
        records_by_date[candle_date] = {
            "open": _to_decimal(row.open),
            "high": _to_decimal(row.high),
            "low": _to_decimal(row.low),
            "close": _to_decimal(row.close),
            "adj_close": adj_val,
            "volume": int(row.volume),
        }

    if not records_by_date:
        return 0, 0

    incoming_dates = list(records_by_date.keys())
    now = utc_now()
    inserted = 0
    updated = 0

    try:
        existing_rows = db.scalars(
            select(HistoricalPrice).where(
                HistoricalPrice.stock_id == stock.id,
                HistoricalPrice.date.in_(incoming_dates),
            )
        ).all()
        existing_by_date = {row.date: row for row in existing_rows}

        for candle_date, payload in records_by_date.items():
            existing_row = existing_by_date.get(candle_date)
            if existing_row is not None:
                existing_row.open = payload["open"]  # type: ignore[assignment]
                existing_row.high = payload["high"]  # type: ignore[assignment]
                existing_row.low = payload["low"]  # type: ignore[assignment]
                existing_row.close = payload["close"]  # type: ignore[assignment]
                existing_row.adj_close = payload["adj_close"]  # type: ignore[assignment]
                existing_row.volume = payload["volume"]  # type: ignore[assignment]
                existing_row.updated_at = now
                updated += 1
            else:
                db.add(
                    HistoricalPrice(
                        stock_id=stock.id,
                        date=candle_date,
                        open=payload["open"],  # type: ignore[arg-type]
                        high=payload["high"],  # type: ignore[arg-type]
                        low=payload["low"],  # type: ignore[arg-type]
                        close=payload["close"],  # type: ignore[arg-type]
                        adj_close=payload["adj_close"],  # type: ignore[arg-type]
                        volume=payload["volume"],  # type: ignore[arg-type]
                        created_at=now,
                        updated_at=now,
                    )
                )
                inserted += 1

        stock.updated_at = now
        db.add(stock)
        db.commit()
        return inserted, updated
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Database error upserting historical prices for %s: %s",
            stock.yahoo_symbol,
            type(exc).__name__,
        )
        raise DatabasePersistenceError(
            "Failed to persist historical price records in database."
        ) from exc


def get_historical_prices(
    db: Session,
    stock_id: int,
    *,
    start_date: DateType | None = None,
    end_date: DateType | None = None,
) -> list[HistoricalPrice]:
    """Retrieve stored historical price records sorted in ascending date order."""
    try:
        stmt = select(HistoricalPrice).where(HistoricalPrice.stock_id == stock_id)
        if start_date is not None:
            stmt = stmt.where(HistoricalPrice.date >= start_date)
        if end_date is not None:
            stmt = stmt.where(HistoricalPrice.date <= end_date)
        stmt = stmt.order_by(HistoricalPrice.date.asc())
        return list(db.scalars(stmt).all())
    except SQLAlchemyError as exc:
        logger.error(
            "Database error reading historical prices for stock_id=%s: %s",
            stock_id,
            type(exc).__name__,
        )
        raise DatabasePersistenceError(
            "Failed to retrieve historical price records from database."
        ) from exc
