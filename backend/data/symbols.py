"""Indian equity symbol normalization and validation for NSE and BSE."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from backend.data.exceptions import InvalidSymbolError, UnsupportedExchangeError

_BASE_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9&-]{0,23}$")


class IndianExchange(str, Enum):
    """Supported Indian stock exchanges."""

    NSE = "NSE"
    BSE = "BSE"


EXCHANGE_SUFFIXES: dict[IndianExchange, str] = {
    IndianExchange.NSE: ".NS",
    IndianExchange.BSE: ".BO",
}

SUFFIX_TO_EXCHANGE: dict[str, IndianExchange] = {
    ".NS": IndianExchange.NSE,
    ".BO": IndianExchange.BSE,
}


@dataclass(frozen=True)
class NormalizedSymbol:
    """Normalized Indian equity ticker ready for Yahoo Finance queries.

    Note: Passing syntactic normalization confirms only valid NSE/BSE ticker formatting;
    it does not guarantee that the security is actively listed on Yahoo Finance.
    """

    raw_symbol: str
    base_symbol: str
    exchange: IndianExchange
    yahoo_symbol: str


def normalize_exchange(exchange: str | IndianExchange) -> IndianExchange:
    """Validate and normalize an exchange identifier to NSE or BSE."""
    if isinstance(exchange, IndianExchange):
        return exchange
    if not isinstance(exchange, str) or not exchange.strip():
        raise UnsupportedExchangeError(
            "Exchange must be 'NSE' or 'BSE'. Only Indian equities are supported."
        )
    cleaned = exchange.strip().upper()
    try:
        return IndianExchange(cleaned)
    except ValueError as exc:
        raise UnsupportedExchangeError(
            f"Unsupported exchange '{exchange}'. Only Indian exchanges 'NSE' and 'BSE' are supported."
        ) from exc


def normalize_indian_symbol(
    symbol: str,
    exchange: str | IndianExchange | None = None,
) -> NormalizedSymbol:
    """Normalize and validate an Indian equity symbol for NSE (.NS) or BSE (.BO).

    Accepts symbols with or without their exchange suffix:
    - If a .NS or .BO suffix is present, it must match `exchange` when `exchange` is provided.
    - If no suffix is present, `exchange` ('NSE' or 'BSE') must be specified explicitly.
    - Rejects non-Indian exchange suffixes (e.g., .US, .L, .TO) and malformed tickers.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise InvalidSymbolError("Stock symbol must be a non-empty string.")

    cleaned = symbol.strip().upper()
    if any(ch.isspace() for ch in cleaned):
        raise InvalidSymbolError("Stock symbol must not contain whitespace.")

    target_exchange = normalize_exchange(exchange) if exchange is not None else None

    if "." in cleaned:
        if cleaned.count(".") > 1:
            raise InvalidSymbolError(f"Malformed stock symbol '{symbol}'.")
        base_symbol, suffix_body = cleaned.split(".", 1)
        suffix = f".{suffix_body}"
        if suffix not in SUFFIX_TO_EXCHANGE:
            raise UnsupportedExchangeError(
                f"Unsupported exchange suffix '{suffix}'. Only Indian equities on NSE (.NS) and BSE (.BO) are supported."
            )
        inferred_exchange = SUFFIX_TO_EXCHANGE[suffix]
        if target_exchange is not None and inferred_exchange != target_exchange:
            raise InvalidSymbolError(
                f"Symbol suffix '{suffix}' conflicts with selected exchange '{target_exchange.value}'."
            )
        resolved_exchange = inferred_exchange
    else:
        base_symbol = cleaned
        if target_exchange is None:
            raise InvalidSymbolError(
                "Exchange ('NSE' or 'BSE') must be specified when symbol has no '.NS' or '.BO' suffix."
            )
        resolved_exchange = target_exchange

    if not _BASE_SYMBOL_RE.match(base_symbol):
        raise InvalidSymbolError(
            f"Malformed Indian equity symbol '{symbol}'. Expected alphanumeric ticker (e.g., 'RELIANCE', 'M&M', '500325')."
        )

    yahoo_symbol = f"{base_symbol}{EXCHANGE_SUFFIXES[resolved_exchange]}"
    return NormalizedSymbol(
        raw_symbol=symbol.strip(),
        base_symbol=base_symbol,
        exchange=resolved_exchange,
        yahoo_symbol=yahoo_symbol,
    )
