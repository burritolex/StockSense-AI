"""Domain exceptions for StockSense AI Indian equity market data collection."""

from __future__ import annotations


class DataCollectionError(Exception):
    """Base exception for market data collection, normalization, and validation errors."""


class InvalidSymbolError(DataCollectionError):
    """Raised when a ticker symbol is empty, malformed, or conflicts with exchange."""


class UnsupportedExchangeError(DataCollectionError):
    """Raised when a non-Indian or unsupported exchange/suffix is requested."""


class InvalidDateRangeError(DataCollectionError):
    """Raised when requested start/end dates or period parameters are invalid."""


class InvalidIntervalError(DataCollectionError):
    """Raised when an unsupported historical candle interval is requested."""


class SymbolNotFoundError(DataCollectionError):
    """Raised when Yahoo Finance indicates a symbol is unavailable or delisted."""


class NoHistoricalDataError(DataCollectionError):
    """Raised when Yahoo Finance returns no historical candles for the requested range/period."""


class UpstreamDataError(DataCollectionError):
    """Raised when Yahoo Finance communication fails due to network, timeout, or API error."""


class DataValidationError(DataCollectionError):
    """Raised when downloaded market data fails structural or numeric validation."""


class DatabasePersistenceError(DataCollectionError):
    """Raised when persisting or reading market data from the database fails."""
