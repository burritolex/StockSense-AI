"""Indian equity market historical data collection package (NSE/BSE via Yahoo Finance)."""

from backend.data.exceptions import (
    DataCollectionError,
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
from backend.data.repository import (
    get_historical_prices,
    get_or_create_stock,
    get_stock,
    list_stocks,
    upsert_historical_prices,
)
from backend.data.symbols import (
    EXCHANGE_SUFFIXES,
    IndianExchange,
    NormalizedSymbol,
    normalize_exchange,
    normalize_indian_symbol,
)
from backend.data.validation import normalize_and_validate_ohlcv
from backend.data.yahoo_service import fetch_historical_data

__all__ = [
    "DataCollectionError",
    "DatabasePersistenceError",
    "DataValidationError",
    "EXCHANGE_SUFFIXES",
    "IndianExchange",
    "InvalidDateRangeError",
    "InvalidIntervalError",
    "InvalidSymbolError",
    "NoHistoricalDataError",
    "NormalizedSymbol",
    "SymbolNotFoundError",
    "UnsupportedExchangeError",
    "UpstreamDataError",
    "fetch_historical_data",
    "get_historical_prices",
    "get_or_create_stock",
    "get_stock",
    "list_stocks",
    "normalize_and_validate_ohlcv",
    "normalize_exchange",
    "normalize_indian_symbol",
    "upsert_historical_prices",
]
