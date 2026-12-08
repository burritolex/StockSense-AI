"""Yahoo Finance historical market data service for Indian equities (NSE/BSE)."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any

import pandas as pd
import yfinance as yf
from curl_cffi.requests.exceptions import HTTPError as CurlHTTPError
from requests.exceptions import HTTPError as RequestsHTTPError
from yfinance.exceptions import (
    YFDataException,
    YFInvalidPeriodError,
    YFPricesMissingError,
    YFRateLimitError,
    YFTickerMissingError,
    YFTzMissingError,
)

from backend.data.exceptions import (
    DataCollectionError,
    InvalidDateRangeError,
    InvalidIntervalError,
    NoHistoricalDataError,
    SymbolNotFoundError,
    UpstreamDataError,
)
from backend.data.symbols import IndianExchange, NormalizedSymbol, normalize_indian_symbol
from backend.data.validation import normalize_and_validate_ohlcv

logger = logging.getLogger(__name__)

_SUPPORTED_INTERVALS = {"1d"}
_DEFAULT_PERIOD = "1y"
_HTTP_STATUS_RE = re.compile(r"status_code\s*=\s*(\d{3})")
_HTTP_ERROR_MESSAGE_STATUS_RE = re.compile(
    r"\b(?:HTTP\s+Error\s+(\d{3})|(\d{3})\s+Client\s+Error)\b",
    re.IGNORECASE,
)
_HTTP_ERROR_TYPES: tuple[type[Exception], ...] = (CurlHTTPError, RequestsHTTPError)
_UNAVAILABLE_SYMBOL_PHRASES = (
    "delisted",
    "not found",
    "unknown symbol",
    "invalid ticker",
    "no such ticker",
)

_yf_config_lock = threading.Lock()
_active_yf_calls = 0
_saved_hide_exceptions: Any = True


@contextmanager
def _yfinance_raise_exceptions() -> Iterator[None]:
    """Ensure yfinance raises upstream exceptions instead of swallowing them."""
    global _active_yf_calls, _saved_hide_exceptions
    with _yf_config_lock:
        if _active_yf_calls == 0:
            _saved_hide_exceptions = yf.config.debug.hide_exceptions
        yf.config.debug.hide_exceptions = False
        _active_yf_calls += 1
    try:
        yield
    finally:
        with _yf_config_lock:
            _active_yf_calls -= 1
            if _active_yf_calls == 0:
                yf.config.debug.hide_exceptions = _saved_hide_exceptions


def _extract_http_error_status(exc: Exception) -> int | None:
    """Return HTTP status code from a concrete HTTPError instance, or None."""
    if not isinstance(exc, _HTTP_ERROR_TYPES):
        return None

    response = getattr(exc, "response", None)
    raw_status = getattr(response, "status_code", None)
    if isinstance(raw_status, int) and not isinstance(raw_status, bool):
        return raw_status

    match = _HTTP_ERROR_MESSAGE_STATUS_RE.search(str(exc))
    if match:
        code_str = match.group(1) or match.group(2)
        if code_str:
            return int(code_str)
    return None


def _classify_ticker_missing_error(
    exc: YFTickerMissingError,
    normalized: NormalizedSymbol,
) -> DataCollectionError:
    """Distinguish unavailable symbols, empty date ranges, and upstream HTTP failures."""
    if isinstance(exc, YFTzMissingError):
        logger.error(
            "Yahoo Finance missing timezone metadata for %s: %s",
            normalized.yahoo_symbol,
            type(exc).__name__,
        )
        return UpstreamDataError(
            f"Yahoo Finance did not provide timezone metadata for '{normalized.yahoo_symbol}'; "
            "unable to confirm whether the symbol is unavailable or an upstream metadata issue occurred."
        )

    if isinstance(exc, YFPricesMissingError):
        match = _HTTP_STATUS_RE.search(str(exc))
        if match:
            status_code = match.group(1)
            if status_code == "404":
                return SymbolNotFoundError(
                    f"Symbol '{normalized.yahoo_symbol}' was not found on Yahoo Finance (HTTP 404)."
                )
            logger.error(
                "Yahoo Finance upstream HTTP %s for %s: %s",
                status_code,
                normalized.yahoo_symbol,
                type(exc).__name__,
            )
            return UpstreamDataError(
                f"Yahoo Finance returned HTTP {status_code} while fetching '{normalized.yahoo_symbol}'."
            )

        if isinstance(exc.yahoo_reason, str) and exc.yahoo_reason.strip():
            reason_lower = exc.yahoo_reason.lower()
            if any(phrase in reason_lower for phrase in _UNAVAILABLE_SYMBOL_PHRASES):
                return SymbolNotFoundError(
                    f"Symbol '{normalized.yahoo_symbol}' is unavailable on {normalized.exchange.value}: {exc.yahoo_reason}"
                )
            return NoHistoricalDataError(
                f"No historical price data available from Yahoo Finance for '{normalized.yahoo_symbol}' in the requested range/period."
            )

        return NoHistoricalDataError(
            f"Yahoo Finance returned no historical price data for '{normalized.yahoo_symbol}' for the requested range/period (symbol availability could not be confirmed from this response)."
        )

    return NoHistoricalDataError(
        f"Yahoo Finance returned no historical price data for '{normalized.yahoo_symbol}' for the requested range/period."
    )


def _parse_date_input(value: date | datetime | str | None, field_name: str) -> date | None:
    """Parse date/datetime/YYYY-MM-DD string into a normalized date object."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise InvalidDateRangeError(f"{field_name} must not be empty.")
        try:
            return date.fromisoformat(cleaned)
        except ValueError as exc:
            raise InvalidDateRangeError(
                f"{field_name} must be in ISO YYYY-MM-DD format."
            ) from exc
    raise InvalidDateRangeError(f"Unsupported type for {field_name}.")


def fetch_historical_data(
    symbol: str,
    exchange: str | IndianExchange | None = None,
    *,
    start_date: date | datetime | str | None = None,
    end_date: date | datetime | str | None = None,
    period: str | None = None,
    interval: str = "1d",
    timeout: float = 15.0,
) -> pd.DataFrame:
    """Download, normalize, and validate daily historical data for an Indian stock.

    Args:
        symbol: Ticker symbol with or without .NS/.BO suffix (e.g. 'RELIANCE', 'RELIANCE.NS', '500325').
        exchange: 'NSE' or 'BSE' (required if `symbol` has no suffix).
        start_date: Inclusive start date (date, datetime, or 'YYYY-MM-DD').
        end_date: End date passed to Yahoo Finance (date, datetime, or 'YYYY-MM-DD').
        period: Yahoo Finance period string (e.g. '1y', '5y') when start/end dates are omitted.
        interval: Historical bar interval; currently only '1d' is supported.
        timeout: Network timeout in seconds passed to yfinance.

    Returns:
        Validated pandas DataFrame sorted ascending by `date` with columns
        `date`, `open`, `high`, `low`, `close`, optional `adj_close`, and `volume`.
    """
    normalized: NormalizedSymbol = normalize_indian_symbol(symbol, exchange=exchange)

    cleaned_interval = interval.strip().lower() if isinstance(interval, str) else ""
    if cleaned_interval not in _SUPPORTED_INTERVALS:
        raise InvalidIntervalError(
            f"Unsupported interval '{interval}'. Only daily ('1d') historical data is currently supported."
        )

    if timeout <= 0:
        raise InvalidDateRangeError("Timeout must be greater than zero.")

    parsed_start = _parse_date_input(start_date, "start_date")
    parsed_end = _parse_date_input(end_date, "end_date")

    if period is not None and (parsed_start is not None or parsed_end is not None):
        raise InvalidDateRangeError(
            "Specify either start_date/end_date or period, not both."
        )

    if parsed_start is not None and parsed_end is not None and parsed_start >= parsed_end:
        raise InvalidDateRangeError("start_date must be strictly earlier than end_date.")

    if parsed_end is not None and parsed_start is None:
        raise InvalidDateRangeError("start_date is required when end_date is specified.")

    history_kwargs: dict[str, Any] = {
        "interval": cleaned_interval,
        "auto_adjust": False,
        "actions": False,
        "timeout": timeout,
    }

    if parsed_start is not None:
        history_kwargs["start"] = parsed_start.isoformat()
        if parsed_end is not None:
            history_kwargs["end"] = parsed_end.isoformat()
    else:
        chosen_period = period.strip() if isinstance(period, str) and period.strip() else _DEFAULT_PERIOD
        history_kwargs["period"] = chosen_period

    try:
        with _yfinance_raise_exceptions():
            ticker = yf.Ticker(normalized.yahoo_symbol)
            raw_df = ticker.history(**history_kwargs)
    except YFInvalidPeriodError as exc:
        raise InvalidDateRangeError(
            f"Invalid historical period requested for '{normalized.yahoo_symbol}'."
        ) from exc
    except YFTickerMissingError as exc:
        raise _classify_ticker_missing_error(exc, normalized) from exc
    except _HTTP_ERROR_TYPES as exc:
        http_status = _extract_http_error_status(exc)
        if http_status == 404:
            raise SymbolNotFoundError(
                f"Symbol '{normalized.yahoo_symbol}' was not found on Yahoo Finance (HTTP 404)."
            ) from exc
        logger.error(
            "Yahoo Finance HTTP failure for %s (status=%s): %s",
            normalized.yahoo_symbol,
            http_status,
            type(exc).__name__,
        )
        status_note = f"HTTP {http_status}" if http_status is not None else type(exc).__name__
        raise UpstreamDataError(
            f"Failed to fetch market data from Yahoo Finance for '{normalized.yahoo_symbol}' ({status_note})."
        ) from exc
    except (
        YFRateLimitError,
        YFDataException,
        json.JSONDecodeError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.error(
            "Upstream Yahoo Finance failure for %s: %s",
            normalized.yahoo_symbol,
            type(exc).__name__,
        )
        raise UpstreamDataError(
            f"Failed to fetch market data from Yahoo Finance for '{normalized.yahoo_symbol}' ({type(exc).__name__})."
        ) from exc
    except Exception as exc:
        logger.error(
            "Unexpected Yahoo Finance error for %s: %s",
            normalized.yahoo_symbol,
            type(exc).__name__,
        )
        raise UpstreamDataError(
            f"Yahoo Finance failed to return data for '{normalized.yahoo_symbol}'."
        ) from exc

    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise UpstreamDataError(
            f"Yahoo Finance returned an empty response for '{normalized.yahoo_symbol}' without confirming symbol unavailability."
        )

    validated_df = normalize_and_validate_ohlcv(
        raw_df,
        expected_yahoo_symbol=normalized.yahoo_symbol,
    )
    validated_df.attrs["symbol"] = normalized.yahoo_symbol
    validated_df.attrs["base_symbol"] = normalized.base_symbol
    validated_df.attrs["exchange"] = normalized.exchange.value
    validated_df.attrs["interval"] = cleaned_interval
    validated_df.attrs["source"] = "yfinance"
    return validated_df
